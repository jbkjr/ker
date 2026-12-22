//! Ker v0.2b `Mir -> LIR` Perceus Ownership, FBIP Reuse & Safe Local-`Once` Tape Lowerer.
//!
//! Pipeline:
//!   `Mir` -> `verify_mir` -> `lower_mir_to_lir` (Type/Layout -> Effect/Once-Tape Analysis ->
//!   SSA CFG -> Perceus FBIP Reuse -> Perceus RC `Dup`/`Drop`/`FreeToken`) ->
//!   `verify_lir_for_emission` -> `emit_c11` -> native execution.

use crate::lir::*;
use crate::mir::*;
use crate::verify_lir::verify_lir_for_emission;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Lower verified high-level typed `Mir` into ownership-verified `Lir` ready for
/// `verify_lir_for_emission` and `emit_c11`.
pub fn lower_mir_to_lir(mir: &Mir) -> Result<Lir, Vec<String>> {
    verify_mir(mir)?;
    // Small helpers are copied into their callers so a caller's dead cell
    // can be rebuilt by the helper's constructor (`inline_small_helpers`).
    // That is an optimization only: a program whose lowering fails with
    // helper bodies copied in is lowered again without them, so it compiles
    // (or is rejected, with the same errors) exactly as it would without
    // the pass.
    let mut inlined_calls = 0;
    match lower_verified_mir(mir, true, &mut inlined_calls) {
        Err(first) if inlined_calls > 0 => match lower_verified_mir(mir, false, &mut inlined_calls) {
            Ok(lir) => Ok(lir),
            Err(_) => Err(first),
        },
        res => res,
    }
}

/// Lower `mir` (already verified) with or without small-helper inlining;
/// `inlined_calls` receives the number of calls replaced by their callee's body.
fn lower_verified_mir(mir: &Mir, inline_helpers: bool, inlined_calls: &mut usize) -> Result<Lir, Vec<String>> {
    *inlined_calls = 0;
    let mut ctx = LowerCtx::new(mir)?;
    ctx.inline_helpers = inline_helpers;
    ctx.analyze_effects_and_handlers()?;
    ctx.declare_all_defs_and_externs()?;
    let lowered = ctx.lower_all_defs();
    *inlined_calls = ctx.inlined_calls;
    lowered?;
    let inferred = std::mem::take(&mut ctx.unique_inferred);
    let mut lir = ctx.finish();
    // The inference above models what a return value is built from, not
    // every way the verifier can lose track of it on the way (lending a
    // value of unknown provenance to a retaining callee clears
    // `deep_unique` on whatever it may alias). Withhold any inferred
    // postcondition the verifier cannot prove rather than failing a sound
    // program with `E_INTERNAL_IR`.
    crate::verify_lir::withhold_unprovable_unique_results(&mut lir, &inferred);

    // Independent gate: every generated LIR module must pass verification.
    verify_lir_for_emission(&lir)?;
    Ok(lir)
}

// ============================================================================
// Type & Layout Lowering
// ============================================================================

#[derive(Debug, Clone)]
struct CtorInfo {
    layout: Layout,
    kind: LayoutKind,
    tag: u16,
    /// Maps MIR field index -> LIR field slot index (pointers-first permutation for Heap).
    field_map: Vec<u32>,
    mir_field_vals: Vec<Val>,
}

struct TypeEnv {
    layouts: Vec<LayoutDef>,
    type_vals: Vec<Val>,
    adt_layouts: BTreeMap<Sym, Layout>,
    ctors: BTreeMap<Sym, CtorInfo>,
    /// Single-variant / tuple / record MIR-index -> LIR-slot maps by Layout.
    layout_field_maps: BTreeMap<Layout, Vec<u32>>,
    /// Allocation class assignment by `(size, align)` so compatible heap cells share a class.
    alloc_classes: BTreeMap<(u32, u32), u32>,
    next_alloc_class: u32,
    /// Closure signatures interned while resolving `Ty::Fn` (become `Lir::sigs` prefix).
    sigs: Vec<Signature>,
}

impl TypeEnv {
    fn new(n_types: usize) -> Self {
        Self {
            layouts: Vec::new(),
            type_vals: vec![Val::copy(Rep::Unit); n_types],
            adt_layouts: BTreeMap::new(),
            ctors: BTreeMap::new(),
            layout_field_maps: BTreeMap::new(),
            alloc_classes: BTreeMap::new(),
            next_alloc_class: 1,
            sigs: Vec::new(),
        }
    }

    fn intern_sig(&mut self, sig: Signature) -> Sig {
        if let Some(i) = self.sigs.iter().position(|s| *s == sig) {
            return Sig(i as u32);
        }
        self.sigs.push(sig);
        Sig((self.sigs.len() - 1) as u32)
    }

    /// Canonical owned value of a runtime heap object kind (layout appended on demand).
    fn runtime_val(&mut self, obj: RtObj) -> Val {
        let l = match self
            .layouts
            .iter()
            .position(|d| d.kind == LayoutKind::Runtime(obj))
        {
            Some(i) => Layout(i as u32),
            None => {
                self.layouts.push(LayoutDef::runtime(obj));
                Layout((self.layouts.len() - 1) as u32)
            }
        };
        Val::owned(Rep::Ref(l))
    }

    fn alloc_class_for(&mut self, size: u32, align: u32) -> u32 {
        if let Some(&cls) = self.alloc_classes.get(&(size, align)) {
            return cls;
        }
        let cls = self.next_alloc_class;
        self.next_alloc_class += 1;
        self.alloc_classes.insert((size, align), cls);
        cls
    }

    fn size_align(&self, rep: Rep) -> (u32, u32) {
        match rep {
            Rep::Unit => (0, 1),
            Rep::Bool | Rep::U8 | Rep::I8 => (1, 1),
            Rep::I16 | Rep::U16 => (2, 2),
            Rep::I32 | Rep::F32 | Rep::U32 | Rep::Char => (4, 4),
            Rep::I64
            | Rep::U64
            | Rep::F64
            | Rep::Ref(_)
            | Rep::Evidence
            | Rep::Prompt
            | Rep::Token(_) => (8, 8),
            Rep::Erased => (16, 8),
            Rep::Pod(k) => {
                let d = &self.layouts[k.index()];
                (d.size, d.align)
            }
        }
    }

    fn align_up(v: u32, align: u32) -> u32 {
        let a = align.max(1);
        (v + (a - 1)) & !(a - 1)
    }

    /// A by-value (`Pod` or `Dual`) layout of `fields` in order, with the
    /// one tag `tag`.
    fn value_layout(&self, kind: LayoutKind, fields: Vec<Val>, tag: u16) -> LayoutDef {
        let mut offsets = Vec::with_capacity(fields.len());
        let mut cursor = 0u32;
        let mut max_align = 1u32;
        for f in &fields {
            let (sz, al) = self.size_align(f.rep);
            max_align = max_align.max(al);
            let off = Self::align_up(cursor, al);
            offsets.push(off);
            cursor = off + sz;
        }
        LayoutDef {
            kind,
            size: Self::align_up(cursor, max_align),
            align: max_align,
            tag_slots: LayoutDef::every_slot([tag], fields.len()),
            fields,
            offsets,
            allocation_class: 0,
        }
    }

    fn build_pod_layout(&mut self, fields: Vec<Val>, tag: u16) -> Layout {
        let id = Layout(self.layouts.len() as u32);
        self.layout_field_maps.insert(id, (0..fields.len() as u32).collect());
        let d = self.value_layout(LayoutKind::Pod, fields, tag);
        self.layouts.push(d);
        id
    }

    /// A heap layout with the one tag 0 holding `mir_fields`.
    fn build_heap_layout_from_fields(&mut self, mir_fields: &[Val]) -> (Layout, Vec<u32>) {
        // Pointers first (all Rep::Ref(_) before non-Ref fields).
        let mut ref_indices = Vec::new();
        let mut non_ref_indices = Vec::new();
        for (i, v) in mir_fields.iter().enumerate() {
            if matches!(v.rep, Rep::Ref(_)) {
                ref_indices.push(i);
            } else {
                non_ref_indices.push(i);
            }
        }
        let mut ordered = Vec::with_capacity(mir_fields.len());
        let mut mir_to_lir = vec![0u32; mir_fields.len()];
        for &mi in ref_indices.iter().chain(&non_ref_indices) {
            mir_to_lir[mi] = ordered.len() as u32;
            ordered.push(mir_fields[mi]);
        }

        let mut offsets = Vec::with_capacity(ordered.len());
        let mut cursor = 16u32; // KtHeader is 16 bytes.
        let mut max_align = 8u32;
        for f in &ordered {
            let (sz, al) = self.size_align(f.rep);
            max_align = max_align.max(al);
            let off = Self::align_up(cursor, al);
            offsets.push(off);
            cursor = off + sz;
        }
        let size = Self::align_up(cursor.max(16), max_align);
        let cls = self.alloc_class_for(size, max_align);
        let id = Layout(self.layouts.len() as u32);
        self.layouts.push(LayoutDef {
            kind: LayoutKind::Heap,
            size,
            align: max_align,
            tag_slots: LayoutDef::every_slot([0], ordered.len()),
            fields: ordered,
            offsets,
            allocation_class: cls,
        });
        self.layout_field_maps.insert(id, mir_to_lir.clone());
        (id, mir_to_lir)
    }

    fn build(mir: &Mir) -> Result<Self, Vec<String>> {
        let mut env = Self::new(mir.types.len());
        let mut errors = Vec::new();

        // Phase 1: Pre-reserve Layout slots for all declared ADTs so recursive ADTs resolve cleanly.
        for (adt_sym, adt) in &mir.adts {
            let layout_id = Layout(env.layouts.len() as u32);
            let placeholder_kind = match adt.repr {
                AdtRepr::Heap => LayoutKind::Heap,
                AdtRepr::Pod => LayoutKind::Pod,
                AdtRepr::Dual => LayoutKind::Dual,
            };
            env.layouts.push(LayoutDef {
                kind: placeholder_kind,
                size: if placeholder_kind == LayoutKind::Dual {
                    16
                } else {
                    16
                },
                align: 8,
                fields: vec![],
                offsets: vec![],
                tag_slots: adt.variants.iter().map(|v| (v.tag, Vec::new())).collect(),
                allocation_class: 0,
            });
            env.adt_layouts.insert(adt_sym.clone(), layout_id);
        }

        // Phase 2: Resolve types, finalizing Pod/Dual ADTs on demand in dependency order
        // before any embedding tuple, record, or outer Pod/Heap layout reads their size/align.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum VisitState {
            Unvisited,
            Visiting,
            Done,
        }

        let mut ty_state = vec![VisitState::Unvisited; mir.types.len()];
        let mut pod_adt_state = vec![VisitState::Unvisited; mir.adts.len()];

        fn finalize_pod_or_dual_adt(
            mir: &Mir,
            adt_sym: &Sym,
            env: &mut TypeEnv,
            ty_state: &mut [VisitState],
            pod_adt_state: &mut [VisitState],
            errors: &mut Vec<String>,
        ) {
            let layout_id = env.adt_layouts[adt_sym];
            match pod_adt_state[layout_id.index()] {
                VisitState::Done => return,
                VisitState::Visiting => {
                    errors.push(format!("cyclic Pod ADT {adt_sym:?}"));
                    return;
                }
                VisitState::Unvisited => {}
            }
            let adt = &mir.adts[adt_sym];
            let kind = match adt.repr {
                AdtRepr::Heap => return,
                AdtRepr::Dual => LayoutKind::Dual,
                AdtRepr::Pod => LayoutKind::Pod,
            };
            pod_adt_state[layout_id.index()] = VisitState::Visiting;
            if adt.variants.len() != 1 {
                errors.push(format!("{kind:?} ADT {adt_sym:?} must have exactly 1 variant"));
                pod_adt_state[layout_id.index()] = VisitState::Done;
                return;
            }
            let v0 = &adt.variants[0];
            let fvals: Vec<Val> = v0
                .fields
                .iter()
                .map(|&ft| resolve_ty(mir, ft, env, ty_state, pod_adt_state, errors))
                .collect();
            let dual = vec![Val::copy(Rep::F64), Val::copy(Rep::F64)];
            if kind == LayoutKind::Dual && fvals != dual {
                errors.push(format!("Dual ADT {adt_sym:?} fields must be (F64, F64), got {fvals:?}"));
            }
            if kind == LayoutKind::Pod && fvals.iter().any(|v| v.mode != Mode::Copy) {
                errors.push(format!("Pod ADT {adt_sym:?} cannot hold Owned fields"));
                pod_adt_state[layout_id.index()] = VisitState::Done;
                return;
            }
            let fields = if kind == LayoutKind::Dual { dual } else { fvals.clone() };
            let fmap: Vec<u32> = (0..fields.len() as u32).collect();
            env.layouts[layout_id.index()] = env.value_layout(kind, fields, v0.tag);
            env.layout_field_maps.insert(layout_id, fmap.clone());
            env.ctors.insert(
                v0.name.clone(),
                CtorInfo {
                    layout: layout_id,
                    kind,
                    tag: v0.tag,
                    field_map: fmap,
                    mir_field_vals: fvals,
                },
            );
            pod_adt_state[layout_id.index()] = VisitState::Done;
        }

        fn resolve_ty(
            mir: &Mir,
            t: T,
            env: &mut TypeEnv,
            ty_state: &mut [VisitState],
            pod_adt_state: &mut [VisitState],
            errors: &mut Vec<String>,
        ) -> Val {
            match ty_state[t.index()] {
                VisitState::Done => return env.type_vals[t.index()],
                VisitState::Visiting => {
                    errors.push(format!("cyclic type definition {t:?}"));
                    return Val::copy(Rep::Unit);
                }
                VisitState::Unvisited => {}
            }
            ty_state[t.index()] = VisitState::Visiting;
            let val = match &mir.types[t.index()] {
                Ty::Tuple(ts) if ts.is_empty() => Val::copy(Rep::Unit),
                Ty::Tuple(ts) => {
                    let fvals: Vec<Val> = ts
                        .iter()
                        .map(|&ft| resolve_ty(mir, ft, env, ty_state, pod_adt_state, errors))
                        .collect();
                    let unstorable = |v: &Val| {
                        v.rep == Rep::Erased
                            || matches!(v.rep, Rep::Ref(k) if env.layouts.get(k.index()).is_some_and(|d| d.kind == LayoutKind::Runtime(RtObj::Dir)))
                    };
                    if fvals.iter().any(unstorable) {
                        // (Likewise a directory capability, which is never stored.)
                        // Heap cells have no erased-value scanner: a tuple holding a
                        // `Value` is never materialized; it can only be destructured
                        // directly from a multi-result runtime op (`match rt(..) { (..) => }`).
                        Val::owned(Rep::Erased)
                    } else if fvals.iter().all(|v| v.mode == Mode::Copy) {
                        let l = env.build_pod_layout(fvals, 0);
                        Val::copy(Rep::Pod(l))
                    } else {
                        let (l, _) = env.build_heap_layout_from_fields(&fvals);
                        Val::owned(Rep::Ref(l))
                    }
                }
                Ty::Record((fields, tail)) => {
                    if tail.is_some() {
                        errors.push(format!(
                            "polymorphic open record type {t:?} cannot be lowered without monomorphization"
                        ));
                        Val::copy(Rep::Unit)
                    } else if fields.is_empty() {
                        Val::copy(Rep::Unit)
                    } else {
                        let mut sorted = fields.clone();
                        sorted.sort_by(|a, b| a.0.cmp(&b.0));
                        let fvals: Vec<Val> = sorted
                            .iter()
                            .map(|(_, ft)| resolve_ty(mir, *ft, env, ty_state, pod_adt_state, errors))
                            .collect();
                        if fvals.iter().all(|v| v.mode == Mode::Copy) {
                            let l = env.build_pod_layout(fvals, 0);
                            Val::copy(Rep::Pod(l))
                        } else {
                            let (l, _) =
                                env.build_heap_layout_from_fields(&fvals);
                            Val::owned(Rep::Ref(l))
                        }
                    }
                }
                Ty::App(sym, args)
                    if !env.adt_layouts.contains_key(sym) && runtime_nominal(sym, args).is_some() =>
                {
                    let obj = match runtime_nominal(sym, args) {
                        Some(Ok(o)) => o,
                        Some(Err(elem)) => {
                            match resolve_ty(mir, elem, env, ty_state, pod_adt_state, errors).rep {
                                Rep::F64 => RtObj::ArrayF64,
                                Rep::I64 => RtObj::ArrayI64,
                                _ => RtObj::ArrayVal,
                            }
                        }
                        None => RtObj::ArrayVal,
                    };
                    env.runtime_val(obj)
                }
                Ty::App(sym, args) => {
                    if let Some(&layout_id) = env.adt_layouts.get(sym) {
                        let repr = mir.adts[sym].repr;
                        match repr {
                            AdtRepr::Heap => Val::owned(Rep::Ref(layout_id)),
                            AdtRepr::Pod | AdtRepr::Dual => {
                                finalize_pod_or_dual_adt(
                                    mir,
                                    sym,
                                    env,
                                    ty_state,
                                    pod_adt_state,
                                    errors,
                                );
                                Val::copy(Rep::Pod(layout_id))
                            }
                        }
                    } else if args.is_empty() {
                        match sym.2.path.last().map(String::as_str) {
                            Some("Unit") => Val::copy(Rep::Unit),
                            Some("Int" | "I64") => Val::copy(Rep::I64),
                            Some("Float" | "F64") => Val::copy(Rep::F64),
                            Some("I32") => Val::copy(Rep::I32),
                            Some("F32") => Val::copy(Rep::F32),
                            Some("U8") => Val::copy(Rep::U8),
                            Some("Bool") => Val::copy(Rep::Bool),
                            Some("I8") => Val::copy(Rep::I8),
                            Some("I16") => Val::copy(Rep::I16),
                            Some("U16") => Val::copy(Rep::U16),
                            Some("U32") => Val::copy(Rep::U32),
                            Some("U64") => Val::copy(Rep::U64),
                            Some("Char") => Val::copy(Rep::Char),
                            Some("Value") => Val::owned(Rep::Erased),
                            _ => {
                                errors.push(format!("unknown nominal type {sym:?}"));
                                Val::copy(Rep::Unit)
                            }
                        }
                    } else {
                        errors.push(format!(
                            "unmonomorphized generic type application {sym:?}({args:?})"
                        ));
                        Val::copy(Rep::Unit)
                    }
                }
                Ty::Fn(ps, r, row) => {
                    // First-class function values use the uniform closure representation
                    // `Owned Ref(Runtime(Closure(sig)))`; effectful rows take evidence first.
                    let eff = row_has_non_diverge(row);
                    let mut params = Vec::with_capacity(ps.len() + usize::from(eff));
                    if eff {
                        params.push(Val::copy(Rep::Evidence));
                    }
                    for &p in ps {
                        params.push(resolve_ty(mir, p, env, ty_state, pod_adt_state, errors));
                    }
                    let ret = resolve_ty(mir, *r, env, ty_state, pod_adt_state, errors);
                    let mut sig = Signature::normal(params, ret);
                    if eff {
                        sig.status = Status::ABORT;
                    }
                    let sid = env.intern_sig(sig);
                    env.runtime_val(RtObj::Closure(sid))
                }
                Ty::Var(b) => {
                    errors.push(format!("unmonomorphized type variable {b:?}"));
                    Val::copy(Rep::Unit)
                }
                Ty::Assoc(s, _) => {
                    errors.push(format!("unresolved associated type {s:?}"));
                    Val::copy(Rep::Unit)
                }
                Ty::Cont(..) => {
                    errors.push(
                        "E_NATIVE_UNSUPPORTED: first-class continuation value type".to_string(),
                    );
                    Val::copy(Rep::Unit)
                }
            };
            env.type_vals[t.index()] = val;
            ty_state[t.index()] = VisitState::Done;
            val
        }

        for i in 0..mir.types.len() {
            if !matches!(mir.types[i], Ty::Fn(..)) {
                resolve_ty(
                    mir,
                    T(i as u32),
                    &mut env,
                    &mut ty_state,
                    &mut pod_adt_state,
                    &mut errors,
                );
            }
        }
        // Top-level function types (def signatures, lambdas, function-typed values):
        // a signature that cannot be lowered only matters if it is used as a value,
        // which then fails at the use site.
        for i in 0..mir.types.len() {
            if matches!(mir.types[i], Ty::Fn(..)) {
                let mut scratch = Vec::new();
                resolve_ty(
                    mir,
                    T(i as u32),
                    &mut env,
                    &mut ty_state,
                    &mut pod_adt_state,
                    &mut scratch,
                );
                if !scratch.is_empty() {
                    env.type_vals[i] = Val::copy(Rep::Unit);
                }
            }
        }

        // Phase 3a: Finalize any remaining Pod/Dual ADTs not reached from `mir.types`.
        for (adt_sym, adt) in &mir.adts {
            if matches!(adt.repr, AdtRepr::Pod | AdtRepr::Dual) {
                finalize_pod_or_dual_adt(
                    mir,
                    adt_sym,
                    &mut env,
                    &mut ty_state,
                    &mut pod_adt_state,
                    &mut errors,
                );
            }
        }

        // Phase 3b: Finalize Heap ADT LayoutDefs and constructor field maps.
        // All Pod/Dual ADTs and Tuple/Record layouts are finalized before this point.
        for (adt_sym, adt) in &mir.adts {
            if adt.repr != AdtRepr::Heap {
                continue;
            }
            let layout_id = env.adt_layouts[adt_sym];
            // Build unified pointers-first slot table across all variants of this ADT.
            // Strong Ref slots come first (0..n_refs), followed by non-Ref slots.
            let mut ref_slots: Vec<Val> = Vec::new();
            let mut nonref_slots: Vec<Val> = Vec::new();
            let mut variant_slot_assignments: Vec<Vec<(bool, usize)>> = Vec::new();

            for var in &adt.variants {
                let mut used_refs = vec![false; ref_slots.len()];
                let mut used_nonrefs = vec![false; nonref_slots.len()];
                let mut assign = Vec::with_capacity(var.fields.len());
                for &ft in &var.fields {
                    let fv = env.type_vals[ft.index()];
                    if matches!(fv.rep, Rep::Ref(_)) {
                        if let Some(slot) = ref_slots
                            .iter()
                            .enumerate()
                            .position(|(si, &sv)| !used_refs[si] && sv == fv)
                        {
                            used_refs[slot] = true;
                            assign.push((true, slot));
                        } else {
                            let slot = ref_slots.len();
                            ref_slots.push(fv);
                            used_refs.push(true);
                            assign.push((true, slot));
                        }
                    } else if let Some(slot) = nonref_slots
                        .iter()
                        .enumerate()
                        .position(|(si, &sv)| !used_nonrefs[si] && sv == fv)
                    {
                        used_nonrefs[slot] = true;
                        assign.push((false, slot));
                    } else {
                        let slot = nonref_slots.len();
                        nonref_slots.push(fv);
                        used_nonrefs.push(true);
                        assign.push((false, slot));
                    }
                }
                variant_slot_assignments.push(assign);
            }

            let n_refs = ref_slots.len();
            let mut ordered = ref_slots;
            ordered.extend(nonref_slots);
            let mut offsets = Vec::with_capacity(ordered.len());
            let mut cursor = 16u32;
            let mut max_align = 8u32;
            for f in &ordered {
                let (sz, al) = env.size_align(f.rep);
                max_align = max_align.max(al);
                let off = Self::align_up(cursor, al);
                offsets.push(off);
                cursor = off + sz;
            }
            let size = Self::align_up(cursor.max(16), max_align);
            let cls = env.alloc_class_for(size, max_align);
            let fmaps: Vec<Vec<u32>> = variant_slot_assignments
                .iter()
                .map(|assign| assign.iter().map(|&(is_ref, idx)| if is_ref { idx as u32 } else { (n_refs + idx) as u32 }).collect())
                .collect();
            let tag_slots = adt
                .variants
                .iter()
                .zip(&fmaps)
                .map(|(var, fmap)| {
                    let mut slots = fmap.clone();
                    slots.sort_unstable();
                    (var.tag, slots)
                })
                .collect();
            env.layouts[layout_id.index()] = LayoutDef {
                kind: LayoutKind::Heap,
                size,
                align: max_align,
                fields: ordered,
                offsets,
                tag_slots,
                allocation_class: cls,
            };

            for (var, fmap) in adt.variants.iter().zip(fmaps) {
                let fvals: Vec<Val> =
                    var.fields.iter().map(|t| env.type_vals[t.index()]).collect();
                if adt.variants.len() == 1 {
                    env.layout_field_maps.insert(layout_id, fmap.clone());
                }
                env.ctors.insert(
                    var.name.clone(),
                    CtorInfo {
                        layout: layout_id,
                        kind: LayoutKind::Heap,
                        tag: var.tag,
                        field_map: fmap,
                        mir_field_vals: fvals,
                    },
                );
            }
        }

        // (`verify_lir` checks every layout and accepts none with such a field.)
        let unknown = |d: &LayoutDef| d.fields.iter().any(|v| v.rep == Rep::Erased);
        if env.layouts.iter().any(unknown) {
            errors.push(format!("a record or a data type cannot hold {}", written_rep(Rep::Erased)));
        }

        if errors.is_empty() {
            Ok(env)
        } else {
            Err(errors)
        }
    }
}

// ============================================================================
// Effect & Safe Restricted Local-Once Tape Analysis
// ============================================================================

/// `ClausePlan::Never::packet_field_map` entry for an erased argument that is
/// not stored in the abort packet.
const NEVER_ARG_ERASED: u32 = u32::MAX;

#[derive(Debug, Clone)]
enum ClausePlan {
    Never {
        op_idx: u32,
        packet_layout: Option<Layout>,
        packet_field_map: Vec<u32>,
        /// The clause body runs at the perform site (as its own function,
        /// under the handler's outer evidence) before the continuation is
        /// unwound, so its effects precede inner finalizers as in the
        /// reference semantics; the packet then carries its result (one
        /// field, or none for `Unit`) instead of the operation's arguments.
        early: bool,
    },
    Tail {
        op_idx: u32,
        /// The clause performs effects (with the handler's outer evidence)
        /// before resuming; the prompt's state slot stays occupied while it
        /// does, so an abort out of the clause unwinds a well-formed prompt.
        effectful: bool,
    },
    LocalOnceTape {
        op_idx: u32,
        prelude: Vec<(Local, E)>,
        resume_val: E,
        resume_state: Option<E>,
        result_local: Local,
        postlude: E,
        cap_locals: Vec<Local>,
    },
    /// v0.3 general continuation: the perform yields to the handler, which
    /// claims the continuation (`ClaimYield`) and runs the clause at the
    /// handler site with `k` as a first-class closure (`multi`: Many).
    Yield { op_idx: u32, multi: bool },
}

impl ClausePlan {
    fn op_idx(&self) -> u32 {
        match self {
            ClausePlan::Never { op_idx, .. }
            | ClausePlan::Tail { op_idx, .. }
            | ClausePlan::LocalOnceTape { op_idx, .. }
            | ClausePlan::Yield { op_idx, .. } => *op_idx,
        }
    }
}

#[derive(Debug, Clone)]
struct HandlerPlan {
    has_tape_clauses: bool,
    clauses: Vec<ClausePlan>,
    /// Some clause captures its continuation: the handler is outlined into
    /// its own function and claims yields (v0.3).
    yields: bool,
}

fn is_diverge_label(lbl: &Label) -> bool {
    if !lbl.args.is_empty() {
        return false;
    }
    let Sym(pkg, mod_path, def) = &lbl.effect;
    if def.disambiguator != 0 || def.path.len() != 1 {
        return false;
    }
    if !matches!(def.path[0].as_str(), "Div" | "Diverge") {
        return false;
    }
    let builtin_pkg = pkg.is_empty()
        || matches!(pkg.as_str(), "std" | "core" | "ker")
        || pkg.starts_with("std@")
        || pkg.starts_with("core@")
        || pkg.starts_with("ker@");
    let builtin_mod = mod_path.is_empty()
        || matches!(
            mod_path.as_slice(),
            [m] if matches!(m.as_str(), "std" | "Std" | "core" | "Core" | "prelude" | "Prelude")
        );
    builtin_pkg && builtin_mod
}

/// Runtime-object nominal types: `String`, `Bytes`, `Array[T]` (by element:
/// `F64` -> ArrayF64, `I64` -> ArrayI64, otherwise ArrayVal), `ArrayF64`, `ArrayI64`,
/// `ArrayVal`, `Dict[..]`, `SortedDict[..]`, `Set[..]`, `Ord` and `Dir`.
/// (`Value` is the erased `KtValue` type; see `resolve_ty`.)
fn runtime_nominal(sym: &Sym, args: &[Arg]) -> Option<Result<RtObj, T>> {
    let name = sym.2.path.last().map(String::as_str)?;
    Some(Ok(match name {
        "String" | "Str" if args.is_empty() => RtObj::String,
        "Bytes" if args.is_empty() => RtObj::Bytes,
        "ArrayF64" | "FloatArray" if args.is_empty() => RtObj::ArrayF64,
        "ArrayI64" | "IntArray" if args.is_empty() => RtObj::ArrayI64,
        "ArrayVal" => RtObj::ArrayVal,
        "Array" => match args {
            [Arg::Type(t)] => return Some(Err(*t)),
            _ => RtObj::ArrayVal,
        },
        "Dict" => RtObj::Dict,
        "SortedDict" => RtObj::SortedDict,
        "Set" => RtObj::Set,
        "Ord" if args.is_empty() => RtObj::Ord,
        "Dir" if args.is_empty() => RtObj::Dir,
        "Tensor" if args.is_empty() => RtObj::Tensor,
        "DevBox" if args.is_empty() => RtObj::DevBox,
        "Foreign" if args.is_empty() => RtObj::Foreign,
        _ => return None,
    }))
}

fn row_has_non_diverge(row: &Row) -> bool {
    row.tail.is_some() || row.labels.iter().any(|l| !is_diverge_label(l))
}

/// The name of an effect as the program wrote it: its symbol without the
/// number (`#1`, `@1`) that tells its instances apart.
fn written_name(effect: &Sym) -> String {
    let p = effect.2.path.first().map_or("", String::as_str);
    p.split(['#', '@']).next().unwrap_or(p).to_string()
}

/// The name of an operation as the program wrote it (`Effect.op`).
fn written_op(op: &Sym) -> String {
    match op.2.path.as_slice() {
        [_, name] => format!("{}.{name}", written_name(op)),
        _ => written_name(op),
    }
}

/// What a value of representation `r` is, for a refusal.
fn written_rep(r: Rep) -> &'static str {
    match r {
        Rep::Unit => "a `Unit`",
        Rep::I64 => "an `Int`",
        Rep::F64 => "a `Float`",
        Rep::Bool => "a `Bool`",
        Rep::Char => "a `Char`",
        Rep::F32 | Rep::I8 | Rep::I16 | Rep::I32 | Rep::U8 | Rep::U16 | Rep::U32 | Rep::U64 => "a sized number",
        Rep::Pod(_) => "a value stored without a heap cell",
        Rep::Ref(_) => "a directory handle or a borrowed value",
        Rep::Erased => "a value whose type is not known here",
        Rep::Evidence | Rep::Prompt => "a handler's own record",
        Rep::Token(_) => "a cell kept for reuse",
    }
}

fn is_kt_value_marshalable(layouts: &[LayoutDef], rep: Rep) -> bool {
    match rep {
        Rep::Unit
        | Rep::I64
        | Rep::F64
        | Rep::I32
        | Rep::F32
        | Rep::U8
        | Rep::Bool
        | Rep::I8
        | Rep::I16
        | Rep::U16
        | Rep::U32
        | Rep::U64
        | Rep::Char
        | Rep::Erased => true,
        Rep::Ref(k) => layouts
            .get(k.index())
            .is_none_or(|d| d.kind != LayoutKind::Runtime(RtObj::Dir)),
        Rep::Pod(k) => layouts.get(k.index()).is_some_and(|d| d.align <= 64),
        Rep::Evidence | Rep::Prompt | Rep::Token(_) => false,
    }
}

fn collect_pattern_binds(p: &Pattern, out: &mut BTreeSet<Local>) {
    match p {
        Pattern::Bind(l) => {
            out.insert(*l);
        }
        Pattern::Construct(_, ps) | Pattern::Tuple(ps) => {
            for sp in ps {
                collect_pattern_binds(sp, out);
            }
        }
        Pattern::Wild | Pattern::Lit(_) => {}
    }
}

/// At a resuming clause's entry, load (and retain) each handler capture the
/// clause body mentions from its prompt into `cenv`.
#[allow(clippy::too_many_arguments)]
fn load_clause_captures(
    mir: &Mir,
    crf: &mut RawFun,
    b: B,
    hid: HandlerId,
    prompt_v: V,
    body: E,
    caps: &[(Local, Val)],
    cenv: &mut BTreeMap<Local, V>,
    span: SpanId,
) {
    for (idx, &(l, val)) in caps.iter().enumerate() {
        if !mentions_local(mir, body, l) {
            continue;
        }
        let v = crf.fresh_val(val);
        crf.emit(b, vec![v], RawOp::Lir(Op::PromptCap(hid, prompt_v, idx as u32)), span);
        cenv.insert(l, v);
    }
}

/// Collect all free local variables referenced in `e` that are not bound inside `e`.
fn collect_free_locals(mir: &Mir, e: E, bound: &mut BTreeSet<Local>, out: &mut BTreeSet<Local>) {
    // Let spines are walked iteratively (bounded stack for long straight-line code).
    if matches!(mir.exprs[e.index()].op, M::Let(..)) {
        let mut added = Vec::new();
        let mut cur = e;
        while let M::Let(l, a, b) = &mir.exprs[cur.index()].op {
            collect_free_locals(mir, *a, bound, out);
            if bound.insert(*l) {
                added.push(*l);
            }
            cur = *b;
        }
        collect_free_locals(mir, cur, bound, out);
        for l in added {
            bound.remove(&l);
        }
        return;
    }
    match &mir.exprs[e.index()].op {
        M::Lit(_) | M::GetGlobal(_) | M::Ref(..) => {}
        M::Var(l) => {
            if !bound.contains(l) {
                out.insert(*l);
            }
        }
        M::Let(l, a, b) => {
            collect_free_locals(mir, *a, bound, out);
            let inserted = bound.insert(*l);
            collect_free_locals(mir, *b, bound, out);
            if inserted {
                bound.remove(l);
            }
        }
        M::Lambda(ls, b) => {
            let mut added = Vec::new();
            for &l in ls {
                if bound.insert(l) {
                    added.push(l);
                }
            }
            collect_free_locals(mir, *b, bound, out);
            for l in added {
                bound.remove(&l);
            }
        }
        M::Call(f, args) => {
            collect_free_locals(mir, *f, bound, out);
            for &a in args {
                collect_free_locals(mir, a, bound, out);
            }
        }
        M::Prim(_, args)
        | M::Rt(_, args)
        | M::Construct(_, args)
        | M::CallExtern(_, args)
        | M::Continue(_, args) => {
            for &a in args {
                collect_free_locals(mir, a, bound, out);
            }
        }
        M::Perform(_, _, key, args) => {
            for &a in key.iter().chain(args) {
                collect_free_locals(mir, a, bound, out);
            }
        }
        M::Field(a, _) | M::Break(_, a) | M::Mask(_, _, a) | M::Reindex(_, _, _, a) => {
            collect_free_locals(mir, *a, bound, out);
        }
        M::Match(a, arms) => {
            collect_free_locals(mir, *a, bound, out);
            for (pat, body) in arms {
                let mut pbinds = BTreeSet::new();
                collect_pattern_binds(pat, &mut pbinds);
                let mut added = Vec::new();
                for l in pbinds {
                    if bound.insert(l) {
                        added.push(l);
                    }
                }
                collect_free_locals(mir, *body, bound, out);
                for l in added {
                    bound.remove(&l);
                }
            }
        }
        M::Loop(_, bs, body) => {
            let mut added = Vec::new();
            for &(l, a) in bs {
                collect_free_locals(mir, a, bound, out);
                if bound.insert(l) {
                    added.push(l);
                }
            }
            collect_free_locals(mir, *body, bound, out);
            for l in added {
                bound.remove(&l);
            }
        }
        M::Handle(h) => {
            let mut added = Vec::new();
            if let Some((l, init)) = h.state {
                collect_free_locals(mir, init, bound, out);
                if bound.insert(l) {
                    added.push(l);
                }
            }
            let key_added = h.fresh.filter(|&key| bound.insert(key));
            collect_free_locals(mir, h.body, bound, out);
            if let Some(key) = key_added {
                bound.remove(&key);
            }
            let r_added = bound.insert(h.ret.0);
            collect_free_locals(mir, h.ret.1, bound, out);
            if r_added {
                bound.remove(&h.ret.0);
            }
            for c in &h.clauses {
                let mut c_added = Vec::new();
                for &a in &c.args {
                    if bound.insert(a) {
                        c_added.push(a);
                    }
                }
                if let Some(k) = c.k {
                    if bound.insert(k) {
                        c_added.push(k);
                    }
                }
                collect_free_locals(mir, c.body, bound, out);
                for l in c_added {
                    bound.remove(&l);
                }
            }
            if let Some(f) = h.finally {
                collect_free_locals(mir, f, bound, out);
            }
            for l in added {
                bound.remove(&l);
            }
        }
        M::Resume(k, a, b) => {
            if !bound.contains(k) {
                out.insert(*k);
            }
            collect_free_locals(mir, *a, bound, out);
            if let Some(b) = b {
                collect_free_locals(mir, *b, bound, out);
            }
        }
        M::Check(c) => collect_free_locals(mir, c.pred, bound, out),
    }
}

fn mentions_local(mir: &Mir, e: E, target: Local) -> bool {
    let mut bound = BTreeSet::new();
    let mut free = BTreeSet::new();
    collect_free_locals(mir, e, &mut bound, &mut free);
    free.contains(&target)
}

/// Whether every local `pat` binds is in `within`.
fn pattern_binds_within(pat: &Pattern, within: &BTreeSet<Local>) -> bool {
    let mut binds = BTreeSet::new();
    collect_pattern_binds(pat, &mut binds);
    binds.is_subset(within)
}

/// The direct subexpressions of a MIR expression.
fn mir_children(op: &M) -> Vec<E> {
    match op {
        M::Lit(_) | M::Var(_) | M::Ref(..) | M::GetGlobal(_) => vec![],
        M::Let(_, a, b) => vec![*a, *b],
        M::Lambda(_, b) | M::Field(b, _) | M::Break(_, b) | M::Mask(_, _, b) | M::Reindex(_, _, _, b) => vec![*b],
        M::Call(f, args) => std::iter::once(*f).chain(args.iter().copied()).collect(),
        M::Prim(_, args)
        | M::Rt(_, args)
        | M::Construct(_, args)
        | M::CallExtern(_, args)
        | M::Continue(_, args) => args.clone(),
        M::Perform(_, _, key, args) => key.iter().chain(args).copied().collect(),
        M::Match(a, arms) => std::iter::once(*a).chain(arms.iter().map(|(_, b)| *b)).collect(),
        M::Loop(_, bs, b) => bs.iter().map(|(_, a)| *a).chain(std::iter::once(*b)).collect(),
        M::Handle(h) => h
            .state
            .iter()
            .map(|(_, i)| *i)
            .chain([h.body, h.ret.1])
            .chain(h.clauses.iter().map(|c| c.body))
            .chain(h.finally)
            .collect(),
        M::Resume(_, a, b) => std::iter::once(*a).chain(*b).collect(),
        M::Check(c) => vec![c.pred],
    }
}

/// Every expression under `e` (including `e`), iteratively.
fn mir_subexprs(mir: &Mir, e: E) -> Vec<E> {
    let mut out = Vec::new();
    let mut stack = vec![e];
    while let Some(x) = stack.pop() {
        out.push(x);
        stack.extend(mir_children(&mir.exprs[x.index()].op));
    }
    out
}

/// The direct calls in tail position of `body` (through `let` bodies and
/// `match` arms), with their arguments.
fn tail_direct_calls(mir: &Mir, body: E) -> Vec<(&Sym, &[E])> {
    let mut out = Vec::new();
    let mut stack = vec![body];
    while let Some(e) = stack.pop() {
        match &mir.exprs[e.index()].op {
            // `let r = g(..); r`
            M::Let(x, a, b) if matches!(mir.exprs[b.index()].op, M::Var(y) if y == *x) => stack.push(*a),
            M::Let(_, _, b) => stack.push(*b),
            M::Match(_, arms) => stack.extend(arms.iter().map(|(_, b)| *b)),
            M::Call(f, args) => {
                if let M::Ref(g, _) = &mir.exprs[f.index()].op {
                    if mir.defs.contains_key(g) {
                        out.push((g, args.as_slice()));
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// v0.3 borrow inference: whether `def`'s parameter `param` (a heap value)
/// is only inspected in `body`: every use of it, or of a value matched out
/// of it, is a `match` scrutinee, a `let` alias, or an argument to a
/// parameter assumed borrowed. Uses inside lambdas and handlers (which
/// capture) and any use whose value flows on (returned, stored, passed to
/// an owning parameter or a primitive) need ownership.
fn param_only_inspected(
    mir: &Mir,
    body: E,
    param: Local,
    assumed: &BTreeSet<(Sym, usize)>,
    managed: &dyn Fn(T) -> bool,
) -> Option<BTreeSet<Local>> {
    let var_of = |e: E| match &mir.exprs[e.index()].op {
        M::Var(l) => Some(*l),
        _ => None,
    };
    let mut aliases: BTreeSet<Local> = BTreeSet::from([param]);
    // (expression, whether a direct alias use here only inspects it)
    let mut stack: Vec<(E, bool)> = vec![(body, false)];
    while let Some((e, inspect)) = stack.pop() {
        let expr = &mir.exprs[e.index()];
        match &expr.op {
            M::Var(l) => {
                if aliases.contains(l) && managed(expr.ty) && !inspect {
                    return None;
                }
            }
            M::Lambda(..) | M::Handle(_) => {
                let mut bound = BTreeSet::new();
                let mut free = BTreeSet::new();
                collect_free_locals(mir, e, &mut bound, &mut free);
                if free.iter().any(|l| aliases.contains(l)) {
                    return None;
                }
            }
            M::Match(s, arms) => {
                let on_alias = var_of(*s).is_some_and(|l| aliases.contains(&l));
                if on_alias {
                    for (pat, _) in arms {
                        let mut binds = BTreeSet::new();
                        collect_pattern_binds(pat, &mut binds);
                        aliases.extend(binds);
                    }
                }
                stack.push((*s, on_alias));
                for (_, b) in arms {
                    stack.push((*b, false));
                }
            }
            M::Let(x, a, b) => {
                let on_alias = var_of(*a).is_some_and(|l| aliases.contains(&l));
                if on_alias {
                    aliases.insert(*x);
                }
                stack.push((*a, on_alias));
                stack.push((*b, false));
            }
            M::Call(f, args) => {
                let callee = match &mir.exprs[f.index()].op {
                    M::Ref(g, _) => Some(g),
                    _ => None,
                };
                stack.push((*f, false));
                for (i, &a) in args.iter().enumerate() {
                    let borrowed = callee.is_some_and(|g| assumed.contains(&(g.clone(), i)));
                    stack.push((a, borrowed));
                }
            }
            op => {
                for c in mir_children(op) {
                    stack.push((c, false));
                }
            }
        }
    }
    Some(aliases)
}

/// Which yielding effects an expression or definition may raise without
/// handling them itself.
#[derive(Clone, PartialEq, Eq)]
enum DefYield {
    /// Only operations of these effects (and without `Mask`/`Reindex` bypassing a
    /// local handler), each with the local that holds its handler's key.
    Effects(BTreeSet<(Sym, Option<Local>)>),
    /// An unknown yielding effect (closure/indirect call, continuation resume,
    /// `Mask`/`Reindex`, or open effect row).
    Any,
}

fn merge_yield(a: Option<DefYield>, b: Option<DefYield>) -> Option<DefYield> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(DefYield::Any), _) | (_, Some(DefYield::Any)) => Some(DefYield::Any),
        (Some(DefYield::Effects(mut x)), Some(DefYield::Effects(y))) => {
            x.extend(y);
            Some(DefYield::Effects(x))
        }
    }
}

/// What may yield (capture a continuation), for [`may_yield`].
struct YieldInfo<'a> {
    /// Operations whose clause captures its continuation somewhere (by
    /// effect and op).
    ops: &'a BTreeSet<(Sym, Sym)>,
    /// Effects with such a clause.
    effects: &'a BTreeSet<Sym>,
    /// Definitions whose body may yield, transitively, with the yielding
    /// effects they can let escape (rc2: a lowered call's row names only the
    /// synthetic effect label, so a direct call is judged by its callee
    /// instead).
    defs: &'a BTreeMap<Sym, DefYield>,
    /// rc3 (Fable M1): the function types of every value a call through a
    /// function value may reach that may yield when called: a lambda whose
    /// body may, a reference to a yielding definition, a continuation. A
    /// call of a function value yields only when its callee's type may be
    /// one of these, whatever its row says (a `cleanup: (Int) -> Unit ! e`
    /// in a `finally` cannot run a yielding `() -> a` body).
    sources: &'a BTreeSet<T>,
    /// rc4 (Fable H1): the continuation locals of captured-continuation
    /// (`Yield`) clauses. Resuming one re-enters its handled body, which may
    /// yield past the resume (into a `finally`, say). Continuations lower to
    /// plain function types (`lower_mir`), so a read of one makes its type a
    /// [`YieldInfo::sources`] entry, and a direct `resume` of one yields.
    conts: &'a BTreeSet<Local>,
}

/// The definitions of `mir` whose body may yield and the types of the
/// function values that may (see [`YieldInfo::sources`]): a fixpoint over
/// the call graph and the function values of the program, both growing.
fn yielding_defs(mir: &Mir, ops: &BTreeSet<(Sym, Sym)>, effects: &BTreeSet<Sym>, conts: &BTreeSet<Local>) -> (BTreeMap<Sym, DefYield>, BTreeSet<T>) {
    let mut defs: BTreeMap<Sym, DefYield> = BTreeMap::new();
    let mut sources = BTreeSet::new();
    if effects.is_empty() {
        return (defs, sources);
    }
    loop {
        let mut grew = false;
        for (s, d) in &mir.defs {
            if matches!(defs.get(s), Some(DefYield::Any)) {
                continue;
            }
            let y = may_yield_effects(mir, d.body, &YieldInfo { ops, effects, defs: &defs, sources: &sources, conts });
            let merged = merge_yield(defs.get(s).cloned(), y);
            if merged.as_ref() != defs.get(s) {
                if let Some(m) = merged {
                    defs.insert(s.clone(), m);
                    grew = true;
                }
            }
        }
        for x in &mir.exprs {
            if sources.contains(&x.ty) {
                continue;
            }
            let src = match &x.op {
                M::Lambda(_, body) => {
                    may_yield(mir, *body, &YieldInfo { ops, effects, defs: &defs, sources: &sources, conts })
                }
                M::Ref(s, _) if mir.externs.contains_key(s) => false,
                M::Ref(s, _) if mir.defs.contains_key(s) => defs.contains_key(s),
                M::Ref(..) => true,
                M::Var(l) => conts.contains(l),
                _ => false,
            };
            if src {
                sources.insert(x.ty);
                grew = true;
            }
        }
        if !grew {
            return (defs, sources);
        }
    }
}

fn var_of(mir: &Mir, e: E) -> Option<Local> {
    match mir.exprs[e.index()].op {
        M::Var(l) => Some(l),
        _ => None,
    }
}

/// Whether a value of function type `a` may be a value of type `b`: their
/// shapes agree wherever both are known (a type variable, an associated
/// type or a record matches anything; rows are ignored; a continuation is a
/// one-argument function).
fn fn_types_may_meet(mir: &Mir, a: T, b: T, depth: u32) -> bool {
    if a == b || depth > 16 {
        return true;
    }
    let fn_shape = |t: T| -> Option<(Vec<T>, T)> {
        match &mir.types[t.index()] {
            Ty::Fn(ps, r, _) => Some((ps.clone(), *r)),
            Ty::Cont(arg, r, ..) => Some((vec![*arg], *r)),
            _ => None,
        }
    };
    let pair = |x: &[T], y: &[T]| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| fn_types_may_meet(mir, *p, *q, depth + 1));
    match (&mir.types[a.index()], &mir.types[b.index()]) {
        (Ty::Var(_), _) | (_, Ty::Var(_)) | (Ty::Assoc(..), _) | (_, Ty::Assoc(..)) => true,
        (Ty::Record(_), Ty::Record(_)) => true,
        (Ty::Tuple(x), Ty::Tuple(y)) => pair(x, y),
        (Ty::App(s, xs), Ty::App(t, ys)) => {
            s == t
                && xs.len() == ys.len()
                && xs.iter().zip(ys).all(|(p, q)| match (p, q) {
                    (Arg::Type(p), Arg::Type(q)) => fn_types_may_meet(mir, *p, *q, depth + 1),
                    _ => true,
                })
        }
        _ => match (fn_shape(a), fn_shape(b)) {
            (Some((pa, ra)), Some((pb, rb))) => pair(&pa, &pb) && fn_types_may_meet(mir, ra, rb, depth + 1),
            _ => false,
        },
    }
}

/// What is left of `y`, raised by the body of `h`, once `h` claims its own
/// effect: with a key, only the operations that name this activation.
fn subtract_handled_effect(y: Option<DefYield>, h: &Handler) -> Option<DefYield> {
    match y {
        Some(DefYield::Effects(mut es)) => {
            es.remove(&(h.label.effect.clone(), h.fresh));
            if es.is_empty() { None } else { Some(DefYield::Effects(es)) }
        }
        other => other,
    }
}

/// v0.3: which yielding effects (if any) evaluating `e` may raise past `e`.
/// A direct `perform` yields its effect when its operation's clause is a
/// captured-continuation clause somewhere (`y.ops`); a direct call yields its
/// callee's escaping effects (`y.defs`); a local `M::Handle(h)` claims its own
/// effect from `h.body` whenever no `M::Mask`/`M::Reindex` (or unknown yield)
/// could bypass `h`; `M::Mask`/`M::Reindex` promote any inner yield to
/// `DefYield::Any` so enclosing handlers never subtract a masked effect.
fn may_yield_effects(mir: &Mir, e: E, y: &YieldInfo) -> Option<DefYield> {
    let rec = |x: E| may_yield_effects(mir, x, y);
    let expr = &mir.exprs[e.index()];
    let row_yields = |row: &Row| {
        row.tail.is_some() || row.labels.iter().any(|l| y.effects.contains(&l.effect))
    };
    let fold_args = |acc: Option<DefYield>, args: &[E]| -> Option<DefYield> {
        args.iter().fold(acc, |a, &x| merge_yield(a, rec(x)))
    };
    match &expr.op {
        M::Perform(l, op, key, args) => {
            let own = if y.ops.contains(&(l.effect.clone(), op.clone())) {
                Some(DefYield::Effects(BTreeSet::from([(l.effect.clone(), key.and_then(|k| var_of(mir, k)))])))
            } else {
                None
            };
            fold_args(own, args)
        }
        M::Call(f, args) => {
            let fx = &mir.exprs[f.index()];
            let callee = match &fx.op {
                M::Ref(s, _) if mir.defs.contains_key(s) => {
                    if row_yields(&expr.row) {
                        Some(DefYield::Any)
                    } else {
                        // A key the callee got as a parameter is this call's argument.
                        let arg_of = |k: Local| mir.defs[s].params.iter().position(|p| *p == k).map_or(Some(k), |i| var_of(mir, args[i]));
                        y.defs.get(s).cloned().map(|d| match d {
                            DefYield::Effects(es) => DefYield::Effects(es.into_iter().map(|(l, k)| (l, k.and_then(arg_of))).collect()),
                            DefYield::Any => DefYield::Any,
                        })
                    }
                }
                M::Ref(s, _) if mir.externs.contains_key(s) => {
                    row_yields(&expr.row).then_some(DefYield::Any)
                }
                // A lambda called in place runs its body here.
                M::Lambda(_, body) => rec(*body),
                // rc3 (Fable M1): a function value yields only when a value
                // that may yield can have its type (`YieldInfo::sources`).
                _ if matches!(mir.types[fx.ty.index()], Ty::Fn(..)) => y
                    .sources
                    .iter()
                    .any(|t| fn_types_may_meet(mir, *t, fx.ty, 0))
                    .then_some(DefYield::Any),
                _ => ((!y.effects.is_empty() && !expr.row.labels.is_empty())
                    || row_yields(&expr.row))
                    .then_some(DefYield::Any),
            };
            fold_args(merge_yield(callee, rec(*f)), args)
        }
        M::CallExtern(_, args) => {
            let own = row_yields(&expr.row).then_some(DefYield::Any);
            fold_args(own, args)
        }
        // A lambda's body runs where it is called (its row is the call's).
        M::Lit(_) | M::GetGlobal(_) | M::Var(_) | M::Ref(..) | M::Lambda(..) => None,
        M::Let(_, a, b) => merge_yield(rec(*a), rec(*b)),
        M::Field(b, _) | M::Break(_, b) => rec(*b),
        M::Mask(_, _, b) | M::Reindex(_, _, _, b) => rec(*b).map(|_| DefYield::Any),
        M::Prim(_, args) | M::Rt(_, args) | M::Construct(_, args) | M::Continue(_, args) => {
            fold_args(None, args)
        }
        M::Resume(k, v, st) => {
            let own = (y.conts.contains(k) || row_yields(&expr.row)).then_some(DefYield::Any);
            let acc = merge_yield(own, rec(*v));
            match st {
                Some(s) => merge_yield(acc, rec(*s)),
                None => acc,
            }
        }
        M::Match(a, arms) => arms.iter().fold(rec(*a), |acc, (_, b)| merge_yield(acc, rec(*b))),
        M::Loop(_, bs, b) => {
            let acc = bs.iter().fold(None, |a, (_, x)| merge_yield(a, rec(*x)));
            merge_yield(acc, rec(*b))
        }
        M::Handle(h) => {
            let mut acc = h.state.and_then(|(_, i)| rec(i));
            let body_y = subtract_handled_effect(rec(h.body), h);
            acc = merge_yield(acc, body_y);
            acc = merge_yield(acc, rec(h.ret.1));
            for c in &h.clauses {
                acc = merge_yield(acc, rec(c.body));
            }
            if let Some(f) = h.finally {
                acc = merge_yield(acc, rec(f));
            }
            acc
        }
        M::Check(c) => rec(c.pred),
    }
}

fn may_yield(mir: &Mir, e: E, y: &YieldInfo) -> bool {
    may_yield_effects(mir, e, y).is_some()
}

/// rc4 (Fable H1): may resuming a continuation captured by a clause of `h`
/// yield past the resume? Resuming re-enters `h`'s body under `h`, so the
/// body's own `h` operations are claimed there (unless it masks or
/// duplicates a label); then `h`'s clauses, return clause and `finally` run
/// as usual.
fn resumed_may_yield(mir: &Mir, h: &Handler, y: &YieldInfo) -> bool {
    let full = |x: E| may_yield(mir, x, y);
    if h.clauses.iter().any(|c| full(c.body)) || full(h.ret.1) || h.finally.is_some_and(full) {
        return true;
    }
    subtract_handled_effect(may_yield_effects(mir, h.body, y), h).is_some()
}

fn contains_any_resume(mir: &Mir, e: E) -> bool {
    let mut e = e;
    while let M::Let(_, a, b) = &mir.exprs[e.index()].op {
        if contains_any_resume(mir, *a) {
            return true;
        }
        e = *b;
    }
    match &mir.exprs[e.index()].op {
        M::Resume(..) => true,
        M::Lit(_) | M::GetGlobal(_) | M::Var(_) | M::Ref(..) => false,
        M::Let(_, a, b) => contains_any_resume(mir, *a) || contains_any_resume(mir, *b),
        M::Lambda(_, b) | M::Field(b, _) | M::Break(_, b) | M::Mask(_, _, b) | M::Reindex(_, _, _, b) => {
            contains_any_resume(mir, *b)
        }
        M::Call(f, args) => {
            contains_any_resume(mir, *f) || args.iter().any(|&a| contains_any_resume(mir, a))
        }
        M::Prim(_, args)
        | M::Rt(_, args)
        | M::Construct(_, args)
        | M::Perform(_, _, _, args)
        | M::CallExtern(_, args)
        | M::Continue(_, args) => args.iter().any(|&a| contains_any_resume(mir, a)),
        M::Match(a, arms) => {
            contains_any_resume(mir, *a)
                || arms.iter().any(|(_, b)| contains_any_resume(mir, *b))
        }
        M::Loop(_, bs, b) => {
            bs.iter().any(|(_, a)| contains_any_resume(mir, *a)) || contains_any_resume(mir, *b)
        }
        M::Handle(h) => {
            h.state.is_some_and(|(_, i)| contains_any_resume(mir, i))
                || contains_any_resume(mir, h.body)
                || contains_any_resume(mir, h.ret.1)
                || h.clauses.iter().any(|c| contains_any_resume(mir, c.body))
                || h.finally.is_some_and(|f| contains_any_resume(mir, f))
        }
        M::Check(c) => contains_any_resume(mir, c.pred),
    }
}

/// Is `e` a `perform` of an abortive operation (declared `-> Never`)?
fn is_abort_perform(mir: &Mir, e: E) -> bool {
    let M::Perform(l, op, ..) = &mir.exprs[e.index()].op else { return false };
    mir.effects.get(&l.effect).is_some_and(|d| d.ops.iter().any(|o| o.name == *op && o.abort))
}

/// v1.0-rc2 (Sol task 11): does evaluating `e` always end in an abortive
/// `perform` (so it never completes normally)? The `perform` itself, the
/// same under its `Mask`/`Reindex` evidence, a strict operation one of whose
/// operands never completes (the value cast of the `perform`'s result,
/// say: operands are evaluated first), or a `let` whose bound value or body
/// never completes.
fn never_completes(mir: &Mir, e: E) -> bool {
    match &mir.exprs[e.index()].op {
        M::Perform(..) => is_abort_perform(mir, e),
        M::Mask(_, _, b) | M::Reindex(_, _, _, b) => never_completes(mir, *b),
        M::Rt(_, args) | M::Prim(_, args) | M::Construct(_, args) => args.iter().any(|&a| never_completes(mir, a)),
        M::Let(_, a, b) => never_completes(mir, *a) || never_completes(mir, *b),
        _ => false,
    }
}

/// Verify that every normally completing path in a `Tail` clause ends in `M::Resume(k, v, st)`
/// with `k` occurring nowhere else.
fn verify_tail_clause_shape(
    mir: &Mir,
    e: E,
    k: Local,
    expect_state: bool,
) -> Result<(), String> {
    match &mir.exprs[e.index()].op {
        M::Resume(rk, v, st) => {
            if *rk != k {
                return Err("tail clause resumes a different continuation".into());
            }
            if st.is_some() != expect_state {
                return Err("resume state arity does not match handler state".into());
            }
            if mentions_local(mir, *v, k) || st.is_some_and(|s| mentions_local(mir, s, k)) {
                return Err("continuation passed as argument to resume".into());
            }
            Ok(())
        }
        // rc2 (Fable H4): a path ending in an abortive operation (`-> Never`,
        // such as `throw`) never completes normally; the clause's state
        // writes on it are never committed (only `resume` commits them).
        M::Perform(..) if is_abort_perform(mir, e) => {
            if mentions_local(mir, e, k) {
                return Err("continuation passed to an operation".into());
            }
            Ok(())
        }
        // The same under its `Mask`/`Reindex` evidence
        // or the value cast of its (never produced) result.
        M::Mask(..) | M::Reindex(..) | M::Rt(..) | M::Prim(..) | M::Construct(..) if never_completes(mir, e) => {
            if mentions_local(mir, e, k) {
                return Err("continuation passed to an operation".into());
            }
            Ok(())
        }
        M::Let(l, a, b) => {
            if mentions_local(mir, *a, k) {
                return Err("continuation used in non-tail let binding".into());
            }
            if *l == k {
                return Err("continuation shadowed".into());
            }
            if never_completes(mir, *a) {
                return Ok(());
            }
            verify_tail_clause_shape(mir, *b, k, expect_state)
        }
        M::Match(scrut, arms) => {
            if mentions_local(mir, *scrut, k) {
                return Err("continuation inspected in match".into());
            }
            for (_, body) in arms {
                verify_tail_clause_shape(mir, *body, k, expect_state)?;
            }
            Ok(())
        }
        _ => {
            if mentions_local(mir, e, k) {
                Err("continuation used outside tail resume".into())
            } else {
                Err("path in Tail clause finishes without tail resume".into())
            }
        }
    }
}

/// Check strict purity of a handler clause / postlude / return / finalizer expression.
/// A bare value (literal, variable, global, nested `let`s of such): it can
/// neither trap, diverge nor perform, so when it runs is unobservable.
fn is_trivial_value_expr(mir: &Mir, e: E) -> bool {
    let expr = &mir.exprs[e.index()];
    if row_has_non_diverge(&expr.row) {
        return false;
    }
    match &expr.op {
        M::Lit(_) | M::GetGlobal(_) | M::Var(_) => true,
        M::Let(_, a, b) => is_trivial_value_expr(mir, *a) && is_trivial_value_expr(mir, *b),
        _ => false,
    }
}

fn is_strictly_pure_expr(
    mir: &Mir,
    e: E,
    effectful_defs: &BTreeSet<Sym>,
) -> Result<(), String> {
    let mut e = e;
    while let M::Let(_, a, b) = &mir.exprs[e.index()].op {
        if row_has_non_diverge(&mir.exprs[e.index()].row) {
            return Err("expression has non-empty effect row".into());
        }
        is_strictly_pure_expr(mir, *a, effectful_defs)?;
        e = *b;
    }
    let expr = &mir.exprs[e.index()];
    if row_has_non_diverge(&expr.row) {
        return Err("expression has non-empty effect row".into());
    }
    match &expr.op {
        M::Lit(_) | M::GetGlobal(_) | M::Var(_) => Ok(()),
        M::Ref(sym, _) => {
            if effectful_defs.contains(sym) {
                Err(format!("expression references effectful def {sym:?}"))
            } else {
                Ok(())
            }
        }
        M::Let(_, a, b) => {
            is_strictly_pure_expr(mir, *a, effectful_defs)?;
            is_strictly_pure_expr(mir, *b, effectful_defs)
        }
        M::Lambda(_, b) | M::Field(b, _) | M::Break(_, b) => {
            is_strictly_pure_expr(mir, *b, effectful_defs)
        }
        M::Call(f, args) => {
            is_strictly_pure_expr(mir, *f, effectful_defs)?;
            for &a in args {
                is_strictly_pure_expr(mir, a, effectful_defs)?;
            }
            Ok(())
        }
        M::Prim(_, args) | M::Construct(_, args) | M::Continue(_, args) => {
            for &a in args {
                is_strictly_pure_expr(mir, a, effectful_defs)?;
            }
            Ok(())
        }
        M::Rt(op, args) => {
            if op.is_effectful() {
                return Err(format!("expression performs host runtime operation {op:?}"));
            }
            for &a in args {
                is_strictly_pure_expr(mir, a, effectful_defs)?;
            }
            Ok(())
        }
        M::Match(a, arms) => {
            is_strictly_pure_expr(mir, *a, effectful_defs)?;
            for (_, b) in arms {
                is_strictly_pure_expr(mir, *b, effectful_defs)?;
            }
            Ok(())
        }
        M::Loop(_, bs, b) => {
            for &(_, a) in bs {
                is_strictly_pure_expr(mir, a, effectful_defs)?;
            }
            is_strictly_pure_expr(mir, *b, effectful_defs)
        }
        M::Check(c) => is_strictly_pure_expr(mir, c.pred, effectful_defs),
        M::CallExtern(sym, args) => {
            let ext = &mir.externs[sym];
            if ext.pure_cert.is_none() {
                return Err(format!("expression calls uncertified extern {sym:?}"));
            }
            for &a in args {
                is_strictly_pure_expr(mir, a, effectful_defs)?;
            }
            Ok(())
        }
        M::Perform(..) => Err("expression performs an effect".into()),
        M::Handle(..) => Err("expression installs a handler".into()),
        M::Resume(..) => Err("expression invokes resume".into()),
        M::Mask(..) | M::Reindex(..) => Err("expression manipulates effect evidence".into()),
    }
}

/// Check strict purity of all non-resume sub-expressions inside a verified `Tail` clause.
fn verify_tail_clause_purity(
    mir: &Mir,
    e: E,
    effectful_defs: &BTreeSet<Sym>,
) -> Result<(), String> {
    let mut e = e;
    while let M::Let(_, a, b) = &mir.exprs[e.index()].op {
        if row_has_non_diverge(&mir.exprs[e.index()].row) {
            return Err("tail clause has non-empty effect row".into());
        }
        is_strictly_pure_expr(mir, *a, effectful_defs)?;
        e = *b;
    }
    let expr = &mir.exprs[e.index()];
    if row_has_non_diverge(&expr.row) {
        return Err("tail clause has non-empty effect row".into());
    }
    match &expr.op {
        M::Resume(_, v, st) => {
            is_strictly_pure_expr(mir, *v, effectful_defs)?;
            if let Some(s) = st {
                is_strictly_pure_expr(mir, *s, effectful_defs)?;
            }
            Ok(())
        }
        M::Let(_, a, b) => {
            is_strictly_pure_expr(mir, *a, effectful_defs)?;
            verify_tail_clause_purity(mir, *b, effectful_defs)
        }
        M::Match(scrut, arms) => {
            is_strictly_pure_expr(mir, *scrut, effectful_defs)?;
            for (_, body) in arms {
                verify_tail_clause_purity(mir, *body, effectful_defs)?;
            }
            Ok(())
        }
        _ => is_strictly_pure_expr(mir, e, effectful_defs),
    }
}

/// Check if an expression (or any reachable def it calls) crosses an inner `Handle` with `finally`.
fn expr_crosses_finalizer(mir: &Mir, e: E, def_has_finally: &BTreeSet<Sym>) -> bool {
    let mut e = e;
    while let M::Let(_, a, b) = &mir.exprs[e.index()].op {
        if expr_crosses_finalizer(mir, *a, def_has_finally) {
            return true;
        }
        e = *b;
    }
    match &mir.exprs[e.index()].op {
        M::Lit(_) | M::GetGlobal(_) | M::Var(_) => false,
        M::Ref(sym, _) => def_has_finally.contains(sym),
        M::Let(_, a, b) => {
            expr_crosses_finalizer(mir, *a, def_has_finally)
                || expr_crosses_finalizer(mir, *b, def_has_finally)
        }
        M::Lambda(_, b) | M::Field(b, _) | M::Break(_, b) | M::Mask(_, _, b) | M::Reindex(_, _, _, b) => {
            expr_crosses_finalizer(mir, *b, def_has_finally)
        }
        M::Call(f, args) => {
            // An indirect call may reach any function value, so it may cross
            // a finalizer whenever the program has one anywhere.
            let indirect = !matches!(mir.exprs[f.index()].op, M::Ref(..));
            (indirect && !def_has_finally.is_empty())
                || expr_crosses_finalizer(mir, *f, def_has_finally)
                || args
                    .iter()
                    .any(|&a| expr_crosses_finalizer(mir, a, def_has_finally))
        }
        M::Prim(_, args)
        | M::Rt(_, args)
        | M::Construct(_, args)
        | M::Perform(_, _, _, args)
        | M::CallExtern(_, args)
        | M::Continue(_, args) => args
            .iter()
            .any(|&a| expr_crosses_finalizer(mir, a, def_has_finally)),
        M::Match(a, arms) => {
            expr_crosses_finalizer(mir, *a, def_has_finally)
                || arms
                    .iter()
                    .any(|(_, b)| expr_crosses_finalizer(mir, *b, def_has_finally))
        }
        M::Loop(_, bs, b) => {
            bs.iter()
                .any(|(_, a)| expr_crosses_finalizer(mir, *a, def_has_finally))
                || expr_crosses_finalizer(mir, *b, def_has_finally)
        }
        M::Handle(h) => {
            h.finally.is_some()
                || h.state
                    .is_some_and(|(_, i)| expr_crosses_finalizer(mir, i, def_has_finally))
                || expr_crosses_finalizer(mir, h.body, def_has_finally)
                || expr_crosses_finalizer(mir, h.ret.1, def_has_finally)
                || h.clauses
                    .iter()
                    .any(|c| expr_crosses_finalizer(mir, c.body, def_has_finally))
        }
        M::Resume(_, a, b) => {
            expr_crosses_finalizer(mir, *a, def_has_finally)
                || b.is_some_and(|x| expr_crosses_finalizer(mir, x, def_has_finally))
        }
        M::Check(c) => expr_crosses_finalizer(mir, c.pred, def_has_finally),
    }
}

/// Parse the safe restricted local-`Once` clause shape:
///   `let p1 = e1; ...; let r = resume(v[, new_st]); pure_postlude(r, caps)`
/// (or degenerate tail `resume(v[, new_st])`).
fn match_safe_local_once_clause(
    mir: &Mir,
    body: E,
    k: Local,
    expect_state: bool,
    effectful_defs: &BTreeSet<Sym>,
) -> Result<Option<(Vec<(Local, E)>, E, Option<E>, Local, E)>, String> {
    let mut prelude = Vec::new();
    let mut cur = body;
    loop {
        let cur_expr = &mir.exprs[cur.index()];
        if row_has_non_diverge(&cur_expr.row) {
            return Err("clause body has non-empty effect row".into());
        }
        match &cur_expr.op {
            M::Resume(rk, v, st) if *rk == k => {
                if st.is_some() != expect_state {
                    return Err("resume state arity does not match handler state".into());
                }
                if mentions_local(mir, *v, k) || st.is_some_and(|s| mentions_local(mir, s, k)) {
                    return Err("continuation passed to itself in resume".into());
                }
                is_strictly_pure_expr(mir, *v, effectful_defs)?;
                if let Some(s) = st {
                    is_strictly_pure_expr(mir, *s, effectful_defs)?;
                }
                // Pure tail resume without postlude -> treat as Tail!
                return Ok(None);
            }
            M::Let(r, rhs, rest) => {
                let rhs_expr = &mir.exprs[rhs.index()];
                if let M::Resume(rk, v, st) = &rhs_expr.op {
                    if *rk != k {
                        return Err("resumes a different continuation".into());
                    }
                    if st.is_some() != expect_state {
                        return Err("resume state arity does not match handler state".into());
                    }
                    if mentions_local(mir, *v, k)
                        || st.is_some_and(|s| mentions_local(mir, s, k))
                    {
                        return Err("continuation passed as argument to resume".into());
                    }
                    if row_has_non_diverge(&rhs_expr.row) {
                        return Err("resume expression has non-empty effect row".into());
                    }
                    is_strictly_pure_expr(mir, *v, effectful_defs)?;
                    if let Some(s) = st {
                        is_strictly_pure_expr(mir, *s, effectful_defs)?;
                    }
                    if mentions_local(mir, *rest, k) || contains_any_resume(mir, *rest) {
                        return Err(
                            "continuation used again or nested resume inside postlude".into(),
                        );
                    }
                    is_strictly_pure_expr(mir, *rest, effectful_defs)?;
                    return Ok(Some((prelude, *v, *st, *r, *rest)));
                }
                if mentions_local(mir, *rhs, k) || contains_any_resume(mir, *rhs) {
                    return Err(
                        "continuation used or resumed in non-restricted binding shape".into(),
                    );
                }
                is_strictly_pure_expr(mir, *rhs, effectful_defs)?;
                prelude.push((*r, *rhs));
                cur = *rest;
            }
            _ => {
                return Err(
                    "clause body does not match `let r = resume(v); pure_postlude(r, caps)`".into(),
                );
            }
        }
    }
}

// ============================================================================
// Raw Pre-Perceus CFG Representation (for FBIP Reuse + Perceus RC Passes)
// ============================================================================

#[derive(Debug, Clone)]
enum RawOp {
    Lir(Op),
    /// Non-nullary Heap ADT construction prior to FBIP reuse matching.
    ConstructHeap {
        layout: Layout,
        tag: u16,
        fields: Vec<(u32, V)>,
    },
}

#[derive(Debug, Clone)]
struct RawBlock {
    params: Vec<V>,
    insts: Vec<(Vec<V>, RawOp, SpanId)>,
    end: Option<(Term, SpanId)>,
    cold: bool,
}

#[derive(Debug, Clone)]
struct RawFun {
    sig: Sig,
    entry: B,
    vals: Vec<Val>,
    blocks: Vec<RawBlock>,
    /// Tracks `Borrowed` field projections (`b_v -> owner_v`) for reuse & RC passes.
    borrow_owners: BTreeMap<V, V>,
    /// Tracks immortal singleton values (0-field `AllocTag`) so reuse never targets them.
    immortal_vals: BTreeSet<V>,
    /// The immortal closures of known functions (function, signature) made
    /// here: calling one is a direct call of the function. Read only while
    /// lowering, before any pass renumbers values.
    known_fns: BTreeMap<V, (Sym, Sig)>,
}

impl RawFun {
    fn new(sig: Sig) -> Self {
        Self {
            sig,
            entry: B(0),
            vals: Vec::new(),
            blocks: Vec::new(),
            borrow_owners: BTreeMap::new(),
            immortal_vals: BTreeSet::new(),
            known_fns: BTreeMap::new(),
        }
    }

    fn fresh_val(&mut self, val: Val) -> V {
        let v = V(self.vals.len() as u32);
        self.vals.push(val);
        v
    }

    fn new_block(&mut self, params: Vec<V>, cold: bool) -> B {
        let b = B(self.blocks.len() as u32);
        self.blocks.push(RawBlock {
            params,
            insts: Vec::new(),
            end: None,
            cold,
        });
        b
    }

    fn emit(&mut self, b: B, outs: Vec<V>, op: RawOp, span: SpanId) {
        self.blocks[b.index()].insts.push((outs, op, span));
    }

    fn terminate(&mut self, b: B, term: Term, span: SpanId) {
        debug_assert!(self.blocks[b.index()].end.is_none());
        self.blocks[b.index()].end = Some((term, span));
    }
}

// ============================================================================
// LowerCtx: Whole-Module Orchestration
// ============================================================================

struct LoopFrame {
    header: B,
    exit: B,
    exit_reached: bool,
}

struct LowerCtx<'a> {
    /// v0.3: immortal closures around known functions, by (function, closure layout).
    static_closures: BTreeMap<(Sym, Layout), (Layout, Sym)>,
    /// v0.3 borrow inference: per def, the locals matched out of (or
    /// aliasing) a parameter inferred `Borrowed`; they bind borrowed fields.
    inspect_by_def: BTreeMap<Sym, BTreeSet<Local>>,
    /// `inspect_by_def` of the def being lowered.
    inspect_locals: BTreeSet<Local>,
    /// v0.3: the loops `crate::tco::form_tail_loops` made.
    tail_loops: crate::tco::LoopReport,
    /// Functions whose `unique_result` / `unique_result_from` the lowering
    /// inferred (rather than a contract declaring it). The verifier gets the
    /// last word on them: see `verify_lir::withhold_unprovable_unique_results`.
    unique_inferred: BTreeSet<Sym>,
    mir: &'a Mir,
    ty_env: TypeEnv,
    sigs: Vec<Signature>,
    handlers: Vec<HandlerDesc>,
    externs: BTreeMap<Sym, Sig>,
    funcs: BTreeMap<Sym, Fun>,

    /// Effectful defs (take trailing/leading Evidence param unless `main` with 0 params).
    effectful_defs: BTreeSet<Sym>,
    /// Defs whose signature has `Status::ABORT`.
    abort_defs: BTreeSet<Sym>,
    /// Defs that transitively contain an inner `Handle` with `finally`.
    finally_defs: BTreeSet<Sym>,
    /// Def symbol -> LIR `Sig` and whether it takes a leading `Evidence` param.
    def_sigs: BTreeMap<Sym, (Sig, bool)>,
    /// Effect symbol -> map of op_sym -> canonical op_idx.
    effect_op_indices: BTreeMap<Sym, BTreeMap<Sym, u32>>,
    /// Effect symbol -> ordered list of op_syms.
    effect_ops: BTreeMap<Sym, Vec<Sym>>,
    /// Handler analysis plan keyed by `M::Handle` expression index `E`.
    handler_plans: BTreeMap<E, HandlerPlan>,

    /// Fresh synthetic function symbol counter.
    next_synth_id: u32,
    /// Copy small helpers into their callers (`inline_small_helpers`).
    inline_helpers: bool,
    /// Calls replaced by their callee's body in this lowering.
    inlined_calls: usize,
}

impl<'a> LowerCtx<'a> {
    /// Is `sym`'s lowered body a stand-in the emitter never writes out?
    /// `c_emit_v2` emits native `list::sort` itself and reads only the
    /// comparator's call out of the body, so the body is neither copied into
    /// callers nor changed.
    fn emitter_writes_body(&self, sym: &Sym) -> bool {
        self.mir.native_list_sorts.contains(sym)
    }

    fn new(mir: &'a Mir) -> Result<Self, Vec<String>> {
        let mut ty_env = TypeEnv::build(mir)?;
        let sigs = std::mem::take(&mut ty_env.sigs);
        Ok(Self {
            mir,
            ty_env,
            static_closures: BTreeMap::new(),
            inspect_by_def: BTreeMap::new(),
            inspect_locals: BTreeSet::new(),
            tail_loops: crate::tco::LoopReport::default(),
            unique_inferred: BTreeSet::new(),
            sigs,
            handlers: Vec::new(),
            externs: BTreeMap::new(),
            funcs: BTreeMap::new(),
            effectful_defs: BTreeSet::new(),
            abort_defs: BTreeSet::new(),
            finally_defs: BTreeSet::new(),
            def_sigs: BTreeMap::new(),
            effect_op_indices: BTreeMap::new(),
            effect_ops: BTreeMap::new(),
            handler_plans: BTreeMap::new(),
            next_synth_id: 0,
            inline_helpers: false,
            inlined_calls: 0,
        })
    }

    fn alloc_sig(&mut self, sig: Signature) -> Sig {
        let id = Sig(self.sigs.len() as u32);
        self.sigs.push(sig);
        id
    }

    /// Owned closure value whose signature is `sig` (interned).
    fn closure_val_for(&mut self, sig: Signature) -> Val {
        let sid = match self.sigs.iter().position(|s| *s == sig) {
            Some(i) => Sig(i as u32),
            None => self.alloc_sig(sig),
        };
        self.ty_env.runtime_val(RtObj::Closure(sid))
    }

    fn synth_sym(&mut self, prefix: &str) -> Sym {
        let id = self.next_synth_id;
        self.next_synth_id += 1;
        Sym(
            "lower@1".into(),
            vec!["Synth".into()],
            DefPath {
                namespace: "value".into(),
                path: vec![format!("{prefix}_{id}")],
                disambiguator: 0,
            },
        )
    }

    fn val_of_ty(&self, t: T) -> Val {
        self.ty_env.type_vals[t.index()]
    }

    fn analyze_effects_and_handlers(&mut self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();

        // 1. Register canonical effect op indices from mir.effects.
        for (eff_sym, eff) in &self.mir.effects {
            let mut map = BTreeMap::new();
            let mut order = Vec::new();
            for (idx, op) in eff.ops.iter().enumerate() {
                map.insert(op.name.clone(), idx as u32);
                order.push(op.name.clone());
            }
            self.effect_op_indices.insert(eff_sym.clone(), map);
            self.effect_ops.insert(eff_sym.clone(), order);
        }
        // Fallback: register any effect ops seen only in M::Handle clauses.
        for expr in &self.mir.exprs {
            if let M::Handle(h) = &expr.op {
                let map = self
                    .effect_op_indices
                    .entry(h.label.effect.clone())
                    .or_default();
                let order = self.effect_ops.entry(h.label.effect.clone()).or_default();
                for c in &h.clauses {
                    if !map.contains_key(&c.op) {
                        let idx = order.len() as u32;
                        map.insert(c.op.clone(), idx);
                        order.push(c.op.clone());
                    }
                }
            }
        }

        // 2. Fixed-point over call graph for:
        //    - effectful_defs (needs Evidence / non-pure)
        //    - abort_defs (may return K_ABORT to caller)
        //    - finally_defs (transitively crosses an active inner Handle with finally)
        fn scan_expr_effects(
            mir: &Mir,
            e: E,
            handled: &BTreeSet<Label>,
            direct_refs: &mut BTreeSet<Sym>,
            unhandled_perform: &mut bool,
            any_effect_op: &mut bool,
            has_finally: &mut bool,
        ) {
            let mut e = e;
            while let M::Let(_, a, b) = &mir.exprs[e.index()].op {
                scan_expr_effects(
                    mir,
                    *a,
                    handled,
                    direct_refs,
                    unhandled_perform,
                    any_effect_op,
                    has_finally,
                );
                e = *b;
            }
            let expr = &mir.exprs[e.index()];
            match &expr.op {
                M::Lit(_) | M::GetGlobal(_) | M::Var(_) => {}
                M::Ref(sym, _) => {
                    direct_refs.insert(sym.clone());
                }
                M::Let(_, a, b) => {
                    scan_expr_effects(
                        mir,
                        *a,
                        handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                    scan_expr_effects(
                        mir,
                        *b,
                        handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                }
                M::Lambda(_, b) | M::Field(b, _) | M::Break(_, b) => {
                    scan_expr_effects(
                        mir,
                        *b,
                        handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                }
                M::Mask(_, _, b) | M::Reindex(_, _, _, b) => {
                    *any_effect_op = true;
                    scan_expr_effects(
                        mir,
                        *b,
                        handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                }
                M::Call(f, args) => {
                    scan_expr_effects(
                        mir,
                        *f,
                        handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                    for &a in args {
                        scan_expr_effects(
                            mir,
                            a,
                            handled,
                            direct_refs,
                            unhandled_perform,
                            any_effect_op,
                            has_finally,
                        );
                    }
                }
                M::Prim(_, args)
                | M::Rt(_, args)
                | M::Construct(_, args)
                | M::CallExtern(_, args)
                | M::Continue(_, args) => {
                    for &a in args {
                        scan_expr_effects(
                            mir,
                            a,
                            handled,
                            direct_refs,
                            unhandled_perform,
                            any_effect_op,
                            has_finally,
                        );
                    }
                }
                M::Match(a, arms) => {
                    scan_expr_effects(
                        mir,
                        *a,
                        handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                    for (_, b) in arms {
                        scan_expr_effects(
                            mir,
                            *b,
                            handled,
                            direct_refs,
                            unhandled_perform,
                            any_effect_op,
                            has_finally,
                        );
                    }
                }
                M::Loop(_, bs, b) => {
                    for &(_, a) in bs {
                        scan_expr_effects(
                            mir,
                            a,
                            handled,
                            direct_refs,
                            unhandled_perform,
                            any_effect_op,
                            has_finally,
                        );
                    }
                    scan_expr_effects(
                        mir,
                        *b,
                        handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                }
                M::Perform(lbl, _, key, args) => {
                    *any_effect_op = true;
                    // With a key it never reaches a handler outside the
                    // program's own, so the definition's row says enough.
                    if key.is_none() && !handled.contains(lbl) {
                        *unhandled_perform = true;
                    }
                    for &a in args {
                        scan_expr_effects(
                            mir,
                            a,
                            handled,
                            direct_refs,
                            unhandled_perform,
                            any_effect_op,
                            has_finally,
                        );
                    }
                }
                M::Handle(h) => {
                    if h.finally.is_some() {
                        *has_finally = true;
                    }
                    if let Some((_, i)) = h.state {
                        scan_expr_effects(
                            mir,
                            i,
                            handled,
                            direct_refs,
                            unhandled_perform,
                            any_effect_op,
                            has_finally,
                        );
                    }
                    let mut inner_handled = handled.clone();
                    inner_handled.insert(h.label.clone());
                    scan_expr_effects(
                        mir,
                        h.body,
                        &inner_handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                    scan_expr_effects(
                        mir,
                        h.ret.1,
                        handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                    for c in &h.clauses {
                        scan_expr_effects(
                            mir,
                            c.body,
                            handled,
                            direct_refs,
                            unhandled_perform,
                            any_effect_op,
                            has_finally,
                        );
                    }
                    if let Some(f) = h.finally {
                        scan_expr_effects(
                            mir,
                            f,
                            handled,
                            direct_refs,
                            unhandled_perform,
                            any_effect_op,
                            has_finally,
                        );
                    }
                }
                M::Resume(_, a, b) => {
                    scan_expr_effects(
                        mir,
                        *a,
                        handled,
                        direct_refs,
                        unhandled_perform,
                        any_effect_op,
                        has_finally,
                    );
                    if let Some(b) = b {
                        scan_expr_effects(
                            mir,
                            *b,
                            handled,
                            direct_refs,
                            unhandled_perform,
                            any_effect_op,
                            has_finally,
                        );
                    }
                }
                M::Check(c) => scan_expr_effects(
                    mir,
                    c.pred,
                    handled,
                    direct_refs,
                    unhandled_perform,
                    any_effect_op,
                    has_finally,
                ),
            }
        }

        let mut def_refs: BTreeMap<Sym, BTreeSet<Sym>> = BTreeMap::new();
        for (sym, def) in &self.mir.defs {
            let mut refs = BTreeSet::new();
            let mut unhandled_perf = false;
            let mut any_eff = false;
            let mut has_fin = false;
            let empty_handled = BTreeSet::new();
            scan_expr_effects(
                self.mir,
                def.body,
                &empty_handled,
                &mut refs,
                &mut unhandled_perf,
                &mut any_eff,
                &mut has_fin,
            );
            let fn_row_eff = match &self.mir.types[def.sig.ty.index()] {
                Ty::Fn(_, _, r) => row_has_non_diverge(r),
                _ => row_has_non_diverge(&self.mir.exprs[def.body.index()].row),
            };
            if fn_row_eff || unhandled_perf {
                self.effectful_defs.insert(sym.clone());
                self.abort_defs.insert(sym.clone());
            }
            if has_fin {
                self.finally_defs.insert(sym.clone());
            }
            def_refs.insert(sym.clone(), refs);
        }

        loop {
            let old_eff = self.effectful_defs.len();
            let old_ab = self.abort_defs.len();
            let old_fin = self.finally_defs.len();
            for (sym, refs) in &def_refs {
                let def = &self.mir.defs[sym];
                let fn_row_eff = match &self.mir.types[def.sig.ty.index()] {
                    Ty::Fn(_, _, r) => row_has_non_diverge(r),
                    _ => false,
                };
                if refs.iter().any(|r| self.finally_defs.contains(r)) {
                    self.finally_defs.insert(sym.clone());
                }
                if fn_row_eff && refs.iter().any(|r| self.effectful_defs.contains(r)) {
                    self.effectful_defs.insert(sym.clone());
                }
                if fn_row_eff && refs.iter().any(|r| self.abort_defs.contains(r)) {
                    self.abort_defs.insert(sym.clone());
                }
            }
            if self.effectful_defs.len() == old_eff
                && self.abort_defs.len() == old_ab
                && self.finally_defs.len() == old_fin
            {
                break;
            }
        }

        // The typechecker keeps top-level `let`s pure, so a global initializer
        // with an effect row is an internal slip.
        for g in &self.mir.globals {
            if let Ty::Fn(_, _, r) = &self.mir.types[self.mir.defs[&g.init].sig.ty.index()] {
                if row_has_non_diverge(r) {
                    let name = g.init.2.path.last().map(String::as_str).unwrap_or("global");
                    errors.push(format!("global initializer `{name}` has effects"));
                }
            }
        }

        // 3. Validate every M::Handle in the module and build HandlerPlans.
        let n_exprs = self.mir.exprs.len();
        // Types of every local by its uses (locals are unique program-wide),
        // for outer locals a clause captures.
        let mut var_tys: BTreeMap<Local, T> = BTreeMap::new();
        for x in &self.mir.exprs {
            if let M::Var(l) = &x.op {
                var_tys.entry(*l).or_insert(x.ty);
            }
        }
        for ei in 0..n_exprs {
            let e = E(ei as u32);
            let M::Handle(h) = &self.mir.exprs[ei].op else {
                continue;
            };
            let op_map = self
                .effect_op_indices
                .get(&h.label.effect)
                .cloned()
                .unwrap_or_default();
            let expect_state = h.state.is_some();
            let handler_res_val = self.val_of_ty(self.mir.exprs[h.ret.1.index()].ty);
            let body_crosses_fin = expr_crosses_finalizer(self.mir, h.body, &self.finally_defs);

            // Track local types inside clauses so we can verify marshalability of captures & args.
            let mut local_tys: BTreeMap<Local, T> = BTreeMap::new();
            if let Some((st_l, init_e)) = h.state {
                local_tys.insert(st_l, self.mir.exprs[init_e.index()].ty);
            }
            // Collect effect op param types if declared.
            let eff_decl = self.mir.effects.get(&h.label.effect);

            // The return clause and `Never` clauses run inline at the handler
            // site under the saved outer evidence once the prompt is popped,
            // so they may perform effects like any other code there. (With
            // tape clauses the return clause runs before `PopPrompt`; it is
            // then lowered under evidence that masks this handler's label.)
            // An effectful (or state-reading) finalizer is armed with the
            // handler's outer evidence and prompt (`lower_finally_fn`).

            let mut clause_plans = Vec::with_capacity(h.clauses.len());
            let mut has_tape_clauses = false;

            for c in &h.clauses {
                let Some(&op_idx) = op_map.get(&c.op) else {
                    errors.push(format!("unknown effect op {:?} in handler", c.op));
                    continue;
                };
                // Record op arg types and enforce exact binding arity (never panic on mismatch).
                let mut arg_vals = Vec::with_capacity(c.args.len());
                if let Some(ed) = eff_decl {
                    let Some(op_decl) = ed.ops.get(op_idx as usize) else {
                        errors.push(format!(
                            "handler clause {:?} op index {} out of range for effect {:?}",
                            c.op, op_idx, h.label.effect
                        ));
                        continue;
                    };
                    if c.args.len() != op_decl.params.len() {
                        errors.push(format!(
                            "handler clause {:?} binding arity mismatch: got {}, expected {}",
                            c.op,
                            c.args.len(),
                            op_decl.params.len()
                        ));
                        continue;
                    }
                    for (&al, &pt) in c.args.iter().zip(&op_decl.params) {
                        local_tys.insert(al, pt);
                        arg_vals.push(self.val_of_ty(pt));
                    }
                } else if !c.args.is_empty() {
                    errors.push(format!(
                        "handler clause {:?} binds {} args for undeclared effect {:?}",
                        c.op,
                        c.args.len(),
                        h.label.effect
                    ));
                    continue;
                }
                // Also record any let-bound locals inside clause body for capture typing.
                collect_let_types(self.mir, c.body, &mut local_tys);

                let op_multi = eff_decl
                    .and_then(|ed| ed.ops.get(op_idx as usize))
                    .is_some_and(|od| od.multi);

                match c.shape {
                    ResumeKind::Many => {
                        clause_plans.push(ClausePlan::Yield { op_idx, multi: true });
                    }
                    ResumeKind::Never => {
                        if c.k.is_some() || contains_any_resume(self.mir, c.body) {
                            errors.push(format!(
                                "E_NATIVE_UNSUPPORTED: non-resuming clause `{}` references resume",
                                written_op(&c.op)
                            ));
                            continue;
                        }
                        // A `-> Never` operation unwinds first (abort semantics);
                        // any other non-resuming clause runs at the perform site.
                        let op_aborts = eff_decl
                            .and_then(|ed| ed.ops.get(op_idx as usize))
                            .is_none_or(|od| od.abort);
                        // Every such clause runs before the inner finalizers the
                        // abort unwinds (also a pure one: it may trap, and an
                        // aborting finalizer must not pre-empt that trap). Only
                        // a body that is a bare value (literal, variable or
                        // global: it cannot trap or perform) may run late, and
                        // only if it doesn't read the handler `state`: the
                        // inner finalizers may update the state (`finally =>
                        // inc()`), and the clause's answer is the state at
                        // clause time (Fable rc3 B2). Globals are immutable
                        // after initialization (MIR never emits `SetGlobal`),
                        // and a captured `var` is read by a perform, which is
                        // never trivial.
                        let reads_state =
                            h.state.is_some_and(|(sl, _)| mentions_local(self.mir, c.body, sl));
                        let early = !op_aborts
                            && (reads_state || !is_trivial_value_expr(self.mir, c.body));
                        if early
                            && (handler_res_val.rep == Rep::Erased
                                || handler_res_val.mode == Mode::Borrowed)
                        {
                            errors.push(format!(
                                "E_NATIVE_UNSUPPORTED: non-resuming clause `{}` of a handler whose result is generic or borrowed (it must run before inner `finally` clauses, and its answer cannot be carried past them natively)",
                                written_op(&c.op)
                            ));
                            continue;
                        }
                        if early {
                            let packet_layout = (handler_res_val.rep != Rep::Unit).then(|| {
                                self.ty_env
                                    .build_heap_layout_from_fields(&[handler_res_val])
                                    .0
                            });
                            clause_plans.push(ClausePlan::Never {
                                op_idx,
                                packet_layout,
                                packet_field_map: Vec::new(),
                                early: true,
                            });
                            continue;
                        }
                        // An erased argument (an operand of type `Never`,
                        // `Bytes` or a handle) has no fixed-cell slot: it is
                        // dropped at the perform site and left out of the
                        // packet, which is sound while the clause ignores it.
                        if c.args.iter().zip(&arg_vals).any(|(&a, v)| {
                            v.rep == Rep::Erased && mentions_local(self.mir, c.body, a)
                        }) {
                            errors.push(format!(
                                "E_NATIVE_UNSUPPORTED: non-resuming clause `{}` uses a dynamically typed argument",
                                written_op(&c.op)
                            ));
                            continue;
                        }
                        let kept: Vec<Val> =
                            arg_vals.iter().copied().filter(|v| v.rep != Rep::Erased).collect();
                        let (packet_layout, packet_field_map) = if kept.is_empty() {
                            (None, vec![NEVER_ARG_ERASED; arg_vals.len()])
                        } else {
                            let (l, fm) = self
                                .ty_env
                                .build_heap_layout_from_fields(&kept);
                            let mut it = fm.into_iter();
                            let full = arg_vals
                                .iter()
                                .map(|v| {
                                    if v.rep == Rep::Erased {
                                        NEVER_ARG_ERASED
                                    } else {
                                        it.next().unwrap_or(NEVER_ARG_ERASED)
                                    }
                                })
                                .collect();
                            (Some(l), full)
                        };
                        clause_plans.push(ClausePlan::Never {
                            op_idx,
                            packet_layout,
                            packet_field_map,
                            early: false,
                        });
                    }
                    ResumeKind::Tail => {
                        let Some(k) = c.k else {
                            errors.push(format!(
                                "E_NATIVE_UNSUPPORTED: clause `{}` missing continuation",
                                written_op(&c.op)
                            ));
                            continue;
                        };
                        if let Err(why) = verify_tail_clause_shape(self.mir, c.body, k, expect_state)
                        {
                            errors.push(format!(
                                "E_NATIVE_UNSUPPORTED: clause `{}`: {why}",
                                written_op(&c.op)
                            ));
                            continue;
                        }
                        let effectful =
                            verify_tail_clause_purity(self.mir, c.body, &self.effectful_defs)
                                .is_err();
                        // Outer locals the clause reads travel on its prompt
                        // (`StorePromptCaps` / `PromptCap`, see `lower_handle`).
                        clause_plans.push(ClausePlan::Tail { op_idx, effectful });
                    }
                    ResumeKind::Once => {
                        let Some(k) = c.k else {
                            errors.push(format!(
                                "E_NATIVE_UNSUPPORTED: clause `{}` missing continuation",
                                written_op(&c.op)
                            ));
                            continue;
                        };
                        // The local tape fast path (v0.2b) when it applies;
                        // otherwise the general captured continuation (v0.3).
                        let tape = 'tape: {
                            if h.finally.is_some()
                                || body_crosses_fin
                                || !is_kt_value_marshalable(&self.ty_env.layouts, handler_res_val.rep)
                                || handler_res_val.mode == Mode::Borrowed
                            {
                                break 'tape None;
                            }
                            // Outer locals the clause reads travel on its prompt
                            // (`StorePromptCaps` / `PromptCap`, see `lower_handle`).
                            match match_safe_local_once_clause(
                                self.mir,
                                c.body,
                                k,
                                expect_state,
                                &self.effectful_defs,
                            ) {
                                Err(_) => None,
                                // Pure tail resume without postlude.
                                Ok(None) => Some(ClausePlan::Tail { op_idx, effectful: false }),
                                Ok(Some((prelude, resume_val, resume_state, result_local, postlude))) => {
                                    // Wave 2D C1: postlude runs after resume and MUST NOT read/mutate handler state.
                                    if h.state.is_some_and(|(st_l, _)| mentions_local(self.mir, postlude, st_l)) {
                                        break 'tape None;
                                    }
                                    // Captures needed by postlude (free locals other than result_local).
                                    let mut bound = BTreeSet::from([result_local]);
                                    let mut caps_set = BTreeSet::new();
                                    collect_free_locals(self.mir, postlude, &mut bound, &mut caps_set);
                                    let cap_locals: Vec<Local> = caps_set.into_iter().collect();
                                    for &cl in &cap_locals {
                                        let Some(&ct) = local_tys.get(&cl).or_else(|| var_tys.get(&cl)) else {
                                            break 'tape None;
                                        };
                                        let cv = self.val_of_ty(ct);
                                        if cv.mode == Mode::Borrowed
                                            || !is_kt_value_marshalable(&self.ty_env.layouts, cv.rep)
                                        {
                                            break 'tape None;
                                        }
                                    }
                                    Some(ClausePlan::LocalOnceTape {
                                        op_idx,
                                        prelude,
                                        resume_val,
                                        resume_state,
                                        result_local,
                                        postlude,
                                        cap_locals,
                                    })
                                }
                            }
                        };
                        match tape {
                            Some(p) => {
                                has_tape_clauses |= matches!(p, ClausePlan::LocalOnceTape { .. });
                                clause_plans.push(p);
                            }
                            None => {
                                clause_plans.push(ClausePlan::Yield { op_idx, multi: op_multi });
                            }
                        }
                    }
                }
            }

            let yields = clause_plans.iter().any(|p| matches!(p, ClausePlan::Yield { .. }));
            self.handler_plans.insert(
                e,
                HandlerPlan {
                    has_tape_clauses,
                    clauses: clause_plans,
                    yields,
                },
            );
        }

        // v0.3: once any continuation is captured, a yield may pass through
        // effectful code. A clause that runs at the perform site cannot be
        // suspended there, so an effectful one that may yield (by the
        // operations it performs, see `may_yield`) captures its continuation
        // too; and a handler that captures keeps no tape. Converting a clause
        // makes its operation yield, so this runs to a fixpoint. A clause
        // that performs only effects no captured-continuation clause handles
        // (say `Console`) stays at the perform site.
        if self.handler_plans.values().any(|p| p.yields) {
            let keys: Vec<E> = self.handler_plans.keys().copied().collect();
            let mut yield_ops: BTreeSet<(Sym, Sym)> = BTreeSet::new();
            let mut yield_effects: BTreeSet<Sym> = BTreeSet::new();
            let mut yield_conts: BTreeSet<Local> = BTreeSet::new();
            let note = |h: &Handler, plan: &HandlerPlan, ops: &mut BTreeSet<(Sym, Sym)>, effs: &mut BTreeSet<Sym>| {
                for (c, cp) in h.clauses.iter().zip(&plan.clauses) {
                    if matches!(cp, ClausePlan::Yield { .. }) {
                        ops.insert((h.label.effect.clone(), c.op.clone()));
                        effs.insert(h.label.effect.clone());
                    }
                }
            };
            for e in &keys {
                if let M::Handle(h) = &self.mir.exprs[e.index()].op {
                    note(h, &self.handler_plans[e], &mut yield_ops, &mut yield_effects);
                }
            }
            loop {
                let mut changed = false;
                let (ydefs, ysources) = yielding_defs(self.mir, &yield_ops, &yield_effects, &yield_conts);
                // rc4 (Fable H1): the continuation of a captured-continuation
                // clause is a yield source when resuming it may yield (see
                // `resumed_may_yield`).
                let mut new_conts = Vec::new();
                for &e in &keys {
                    let M::Handle(h) = &self.mir.exprs[e.index()].op else { continue };
                    let ks: Vec<Local> = h
                        .clauses
                        .iter()
                        .zip(&self.handler_plans[&e].clauses)
                        .filter(|(c, cp)| matches!(cp, ClausePlan::Yield { .. }) && c.k.is_some_and(|k| !yield_conts.contains(&k)))
                        .filter_map(|(c, _)| c.k)
                        .collect();
                    if !ks.is_empty() && resumed_may_yield(self.mir, h, &YieldInfo { ops: &yield_ops, effects: &yield_effects, defs: &ydefs, sources: &ysources, conts: &yield_conts }) {
                        new_conts.extend(ks);
                    }
                }
                changed |= !new_conts.is_empty();
                yield_conts.extend(new_conts);
                for &e in &keys {
                    let M::Handle(h) = &self.mir.exprs[e.index()].op else { continue };
                    let mut plan = self.handler_plans[&e].clone();
                    let mut plan_changed = false;
                    for (c, cp) in h.clauses.iter().zip(plan.clauses.iter_mut()) {
                        let effectful = match cp {
                            ClausePlan::Tail { effectful, .. } => *effectful,
                            ClausePlan::Never { early, .. } => {
                                *early && is_strictly_pure_expr(self.mir, c.body, &self.effectful_defs).is_err()
                            }
                            _ => false,
                        };
                        if effectful && may_yield(self.mir, c.body, &YieldInfo { ops: &yield_ops, effects: &yield_effects, defs: &ydefs, sources: &ysources, conts: &yield_conts }) {
                            let op_idx = cp.op_idx();
                            let multi = c.shape == ResumeKind::Many
                                || self.mir.effects.get(&h.label.effect).and_then(|ed| ed.ops.get(op_idx as usize)).is_some_and(|od| od.multi);
                            *cp = ClausePlan::Yield { op_idx, multi };
                            plan_changed = true;
                        }
                    }
                    if plan.clauses.iter().any(|p| matches!(p, ClausePlan::Yield { .. })) {
                        for (c, cp) in h.clauses.iter().zip(plan.clauses.iter_mut()) {
                            if matches!(cp, ClausePlan::LocalOnceTape { .. }) {
                                let op_idx = cp.op_idx();
                                let multi = c.shape == ResumeKind::Many
                                    || self.mir.effects.get(&h.label.effect).and_then(|ed| ed.ops.get(op_idx as usize)).is_some_and(|od| od.multi);
                                *cp = ClausePlan::Yield { op_idx, multi };
                                plan_changed = true;
                            }
                        }
                        if !plan.yields || plan.has_tape_clauses {
                            plan_changed = true;
                        }
                        plan.has_tape_clauses = false;
                        plan.yields = true;
                    }
                    if plan_changed {
                        let (n_ops, n_effs) = (yield_ops.len(), yield_effects.len());
                        note(h, &plan, &mut yield_ops, &mut yield_effects);
                        changed |= yield_ops.len() != n_ops || yield_effects.len() != n_effs;
                        self.handler_plans.insert(e, plan);
                    }
                }
                if !changed {
                    break;
                }
            }
            // Every final `ClausePlan::Yield` (initial or promoted by the
            // fixpoint loop) carries its op arguments, resume value, answer
            // and state as `KtValue`s (at most 8 op arguments).
            for &e in &keys {
                let M::Handle(h) = &self.mir.exprs[e.index()].op else { continue };
                let Some(plan) = self.handler_plans.get(&e) else { continue };
                let eff_decl = self.mir.effects.get(&h.label.effect);
                let handler_res_val = self.val_of_ty(self.mir.exprs[h.ret.1.index()].ty);
                let st_val = h.state.map(|(_, init_e)| self.val_of_ty(self.mir.exprs[init_e.index()].ty));
                let op_map = self.effect_op_indices.get(&h.label.effect);
                for cp in &plan.clauses {
                    let ClausePlan::Yield { op_idx, .. } = cp else { continue };
                    let op_name = h
                        .clauses
                        .iter()
                        .find(|c| op_map.and_then(|m| m.get(&c.op)) == Some(op_idx))
                        .map(|c| &c.op)
                        .or_else(|| eff_decl.and_then(|ed| ed.ops.get(*op_idx as usize)).map(|od| &od.name))
                        .map(written_op)
                        .unwrap_or_default();
                    let op_decl = eff_decl.and_then(|ed| ed.ops.get(*op_idx as usize));
                    let arg_vals: Vec<Val> = op_decl
                        .map(|od| od.params.iter().map(|&pt| self.val_of_ty(pt)).collect())
                        .unwrap_or_default();
                    let op_res_val = op_decl.map(|od| self.val_of_ty(od.result));
                    for v in arg_vals.iter().chain(op_res_val.iter()).chain(std::iter::once(&handler_res_val)).chain(st_val.iter()) {
                        if v.mode == Mode::Borrowed || !is_kt_value_marshalable(&self.ty_env.layouts, v.rep) {
                            errors.push(format!(
                                "E_NATIVE_UNSUPPORTED: handler clause `{op_name}` captures its continuation, but {} (an argument, the resumed value, the handler's result or its state) cannot be kept with it",
                                written_rep(v.rep)
                            ));
                        }
                    }
                    if arg_vals.len() > 8 {
                        errors.push(format!(
                            "E_NATIVE_UNSUPPORTED: handler clause `{op_name}` captures its continuation with more than 8 operation arguments"
                        ));
                    }
                }
            }
            // A `finally` clause runs where its handler exits (normally, by
            // an abort, or while a dropped continuation unwinds); it is not
            // a suspension point, so it must not capture a continuation that
            // escapes it.
            let (ydefs, ysources) = yielding_defs(self.mir, &yield_ops, &yield_effects, &yield_conts);
            for &e in &keys {
                let M::Handle(h) = &self.mir.exprs[e.index()].op else { continue };
                if let Some(f) = h.finally {
                    if may_yield(self.mir, f, &YieldInfo { ops: &yield_ops, effects: &yield_effects, defs: &ydefs, sources: &ysources, conts: &yield_conts }) {
                        let name = written_name(&h.label.effect);
                        // rc3 (Fable L2): a handler with only a `finally` clause has
                        // a synthetic label named after its enclosing function.
                        let synthetic = h.label.effect.2.path.last().is_some_and(|p| p.split('#').any(|s| s == "finally"));
                        let whose = if synthetic {
                            format!("a handler in `{name}`")
                        } else {
                            format!("the `{name}` handler")
                        };
                        errors.push(format!(
                            "E_NATIVE_UNSUPPORTED: a `finally` clause of {whose} may capture a continuation (it performs an operation, directly or through a call, whose clause resumes later)"
                        ));
                    }
                }
            }
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    fn declare_all_defs_and_externs(&mut self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        for (sym, ext) in &self.mir.externs {
            let (params, ret, row) = match &self.mir.types[ext.sig.ty.index()] {
                Ty::Fn(ps, r, row) => (
                    ps.iter().map(|t| self.val_of_ty(*t)).collect::<Vec<_>>(),
                    self.val_of_ty(*r),
                    row.clone(),
                ),
                _ => (vec![], self.val_of_ty(ext.sig.ty), Row::default()),
            };
            // v1.2 Wave 3: an `extern "C"` thunk borrows its object
            // arguments (C sees them only for the call).
            let thunk = sym.2.path.last().is_some_and(|n| crate::ffi::thunk_index(n).is_some());
            let params = if thunk {
                params.into_iter().map(|v| if v.mode == Mode::Owned { Val { rep: v.rep, mode: Mode::Borrowed } } else { v }).collect()
            } else {
                params
            };
            let mut sig = Signature::normal(params, ret);
            if row_has_non_diverge(&row) {
                sig.status = Status::ABORT;
            }
            let sid = self.alloc_sig(sig);
            self.externs.insert(sym.clone(), sid);
        }

        for (sym, def) in &self.mir.defs {
            let (param_vals, ret_val) = match &self.mir.types[def.sig.ty.index()] {
                Ty::Fn(ps, r, _) => (
                    ps.iter().map(|t| self.val_of_ty(*t)).collect::<Vec<_>>(),
                    self.val_of_ty(*r),
                ),
                _ => {
                    if !def.params.is_empty() {
                        errors.push(format!(
                            "def {sym:?} has {} params but non-Fn signature",
                            def.params.len()
                        ));
                    }
                    (vec![], self.val_of_ty(def.sig.ty))
                }
            };
            if param_vals.len() != def.params.len() {
                errors.push(format!(
                    "def {sym:?} param count {} disagrees with signature {}",
                    def.params.len(),
                    param_vals.len()
                ));
                continue;
            }
            // A termination measure is called with every parameter of its
            // function. When it reads none of the heap ones it borrows them,
            // so the call neither duplicates nor un-uniques them (an
            // accumulator stays a unique owner across `decreases n`); an
            // owned argument beside borrowed ones of unknown provenance would
            // be a conflicting alias, so a measure reading any keeps them all.
            let mut param_vals = param_vals;
            let heap = |v: &Val| matches!(v.rep, Rep::Ref(_)) && v.mode == Mode::Owned;
            if sym.2.path.last().is_some_and(|n| n.contains("#measure"))
                && param_vals.iter().zip(&def.params).all(|(v, &l)| !heap(v) || !mentions_local(self.mir, def.body, l))
            {
                for v in param_vals.iter_mut().filter(|v| heap(v)) {
                    v.mode = Mode::Borrowed;
                }
            }
            let takes_ev = self.effectful_defs.contains(sym);
            let mut full_params = Vec::with_capacity(param_vals.len() + usize::from(takes_ev));
            if takes_ev {
                full_params.push(Val::copy(Rep::Evidence));
            }
            full_params.extend(param_vals);

            let mut sig = Signature::normal(full_params, ret_val);
            if self.abort_defs.contains(sym) {
                sig.status = Status::ABORT;
            }
            if let Some(uniq) = self.mir.fbip_defs.get(sym) {
                sig.fbip = true;
                for &idx in uniq {
                    sig.unique_params.insert(idx + usize::from(takes_ev));
                }
            }
            let sid = self.alloc_sig(sig);
            self.def_sigs.insert(sym.clone(), (sid, takes_ev));
        }

        if errors.is_empty() {
            self.infer_borrowed_params();
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// v0.3 interprocedural borrow inference. A heap parameter the function
    /// only inspects (matches on, or passes to parameters that are
    /// themselves borrowed) is passed `Borrowed`: the caller keeps its
    /// reference, so the callee neither drops it nor dups the children it
    /// traverses. Optimistic greatest fixpoint: every candidate starts
    /// borrowed and loses it when some use needs ownership.
    ///
    /// A parameter stays owned when the function builds a value of the same
    /// layout (its cell may be reused in place, FBIP), when the function is
    /// `@fbip`, has contracts, is used as a value (its signature is then a
    /// closure ABI), or when the parameter is a runtime object.
    fn infer_borrowed_params(&mut self) {
        let mir = self.mir;
        let mut callee_heads: BTreeSet<usize> = BTreeSet::new();
        for e in &mir.exprs {
            if let M::Call(f, _) = &e.op {
                callee_heads.insert(f.index());
            }
        }
        let mut as_value: BTreeSet<Sym> = BTreeSet::new();
        for (i, e) in mir.exprs.iter().enumerate() {
            if let M::Ref(s, _) = &e.op {
                if !callee_heads.contains(&i) {
                    as_value.insert(s.clone());
                }
            }
        }
        let heap_rep = |ctx: &Self, t: T| -> Option<Rep> {
            let v = ctx.val_of_ty(t);
            match v.rep {
                Rep::Ref(l) if v.mode == Mode::Owned && ctx.ty_env.layouts[l.index()].kind == LayoutKind::Heap => Some(v.rep),
                _ => None,
            }
        };
        // Any reference-counted value: an alias use of one needs ownership.
        let managed = |ctx: &Self, t: T| ctx.val_of_ty(t).mode != Mode::Copy;
        let mut assumed: BTreeSet<(Sym, usize)> = BTreeSet::new();
        for (sym, def) in &mir.defs {
            if mir.fbip_defs.contains_key(sym)
                || !def.contracts.is_empty()
                || as_value.contains(sym)
                || sym.2.path.last().is_some_and(|n| n.contains("#measure"))
            {
                continue;
            }
            let (sid, takes_ev) = self.def_sigs[sym];
            let built: BTreeSet<Rep> = mir_subexprs(mir, def.body)
                .into_iter()
                .filter(|e| matches!(mir.exprs[e.index()].op, M::Construct(..)))
                .filter_map(|e| heap_rep(self, mir.exprs[e.index()].ty))
                .collect();
            for i in 0..def.params.len() {
                let p = self.sigs[sid.index()].params[i + usize::from(takes_ev)];
                if p.mode == Mode::Owned
                    && matches!(p.rep, Rep::Ref(l) if self.ty_env.layouts[l.index()].kind == LayoutKind::Heap)
                    && !built.contains(&p.rep)
                {
                    assumed.insert((sym.clone(), i));
                }
            }
        }
        // rc2 (Fable H5): a tail call within a recursive cycle that passes a
        // value the caller owns (fresh, or an owned local) to a borrowed
        // parameter leaves the caller a drop after the call, so the call is
        // no longer a tail call and the cycle no longer runs as a loop. Such
        // a parameter stays owned. `cycle` is the call graph's mutual
        // reachability (direct calls).
        let calls: BTreeMap<&Sym, BTreeSet<&Sym>> = mir
            .defs
            .iter()
            .map(|(s, d)| {
                let cs = mir_subexprs(mir, d.body)
                    .into_iter()
                    .filter_map(|e| match &mir.exprs[e.index()].op {
                        M::Call(f, _) => match &mir.exprs[f.index()].op {
                            M::Ref(g, _) if mir.defs.contains_key(g) => Some(g),
                            _ => None,
                        },
                        _ => None,
                    })
                    .collect();
                (s, cs)
            })
            .collect();
        let reach = |from: &Sym| -> BTreeSet<&Sym> {
            let mut seen: BTreeSet<&Sym> = BTreeSet::new();
            let mut stack: Vec<&Sym> = calls.get(from).map(|c| c.iter().copied().collect()).unwrap_or_default();
            while let Some(s) = stack.pop() {
                if seen.insert(s) {
                    stack.extend(calls.get(s).into_iter().flatten().copied());
                }
            }
            seen
        };
        let candidates: BTreeSet<&Sym> = assumed.iter().map(|(s, _)| s).collect();
        let reach_of: BTreeMap<&Sym, BTreeSet<&Sym>> = candidates.iter().map(|s| (*s, reach(s))).collect();
        let tail_calls: Vec<(&Sym, &Sym, &[E])> = mir
            .defs
            .iter()
            .flat_map(|(d, def)| tail_direct_calls(mir, def.body).into_iter().map(move |(g, a)| (d, g, a)))
            .filter(|(d, g, _)| reach_of.get(g).is_some_and(|r| r.contains(d)))
            .collect();
        loop {
            let mut owned_into: BTreeSet<(Sym, usize)> = BTreeSet::new();
            for (d, g, args) in &tail_calls {
                let lent: BTreeSet<Local> = assumed
                    .iter()
                    .filter(|(s, _)| s == *d)
                    .filter_map(|(s, j)| param_only_inspected(mir, mir.defs[s].body, mir.defs[s].params[*j], &assumed, &|t| managed(self, t)))
                    .flatten()
                    .collect();
                for (i, &a) in args.iter().enumerate() {
                    let passes_loan = matches!(&mir.exprs[a.index()].op, M::Var(l) if lent.contains(l));
                    if !passes_loan {
                        owned_into.insert(((*g).clone(), i));
                    }
                }
            }
            let drop: Vec<(Sym, usize)> = assumed
                .iter()
                .filter(|(sym, i)| {
                    if owned_into.contains(&(sym.clone(), *i)) {
                        return true;
                    }
                    let def = &mir.defs[sym];
                    // An owned heap argument beside a borrowed one of unknown
                    // provenance is a possible alias the verifier rejects, so
                    // a function borrows its heap parameters all or none.
                    let (sid, takes_ev) = self.def_sigs[sym];
                    let off = usize::from(takes_ev);
                    let lone = self.sigs[sid.index()].params[off..].iter().enumerate().any(|(j, p)| {
                        j != *i && p.mode == Mode::Owned && matches!(p.rep, Rep::Ref(_) | Rep::Erased) && !assumed.contains(&(sym.clone(), j))
                    });
                    lone || param_only_inspected(mir, def.body, def.params[*i], &assumed, &|t| managed(self, t)).is_none()
                })
                .cloned()
                .collect();
            if drop.is_empty() {
                break;
            }
            for d in drop {
                assumed.remove(&d);
            }
        }
        for (sym, i) in &assumed {
            let def = &mir.defs[sym];
            if let Some(aliases) = param_only_inspected(mir, def.body, def.params[*i], &assumed, &|t| managed(self, t)) {
                self.inspect_by_def.entry(sym.clone()).or_default().extend(aliases);
            }
            let (sid, takes_ev) = self.def_sigs[sym];
            self.sigs[sid.index()].params[i + usize::from(takes_ev)].mode = Mode::Borrowed;
        }
    }

    fn lower_all_defs(&mut self) -> Result<(), Vec<String>> {
        let lowered_raw = self.lower_raw_defs()?;
        self.finalize_lowered_defs(lowered_raw)
    }

    /// Pass 1: every definition's body as a `RawFun` (no reuse tokens or
    /// reference counting yet), with whether its result may be inferred
    /// unique. Lowering recurses over the body's expression tree; this
    /// frame stays small for it.
    fn lower_raw_defs(&mut self) -> Result<Vec<(Sym, RawFun, bool)>, Vec<String>> {
        let def_syms: Vec<Sym> = self.mir.defs.keys().cloned().collect();
        // Track which lowered internal functions return a provably deep-unique Ref so
        // callers (like `main` calling `build_list` then `@fbip(0)` `reverse_list`) preserve uniqueness!
        let mut lowered_raw: Vec<(Sym, RawFun, bool)> = Vec::new();
        for sym in def_syms {
            let def = &self.mir.defs[&sym];
            let (sig_id, takes_ev) = self.def_sigs[&sym];
            let sig = self.sigs[sig_id.index()].clone();
            self.inspect_locals = self.inspect_by_def.get(&sym).cloned().unwrap_or_default();

            let mut rf = RawFun::new(sig_id);
            let mut entry_params = Vec::with_capacity(sig.params.len());
            for &pv in &sig.params {
                entry_params.push(rf.fresh_val(pv));
            }
            let entry_b = rf.new_block(entry_params.clone(), false);

            let mut env = BTreeMap::new();
            let ev_v = if takes_ev {
                Some(entry_params[0])
            } else {
                None
            };
            let param_offset = usize::from(takes_ev);
            for (i, &l) in def.params.iter().enumerate() {
                env.insert(l, entry_params[param_offset + i]);
            }

            let mut builder = FnBuilder {
                ctx: self,
                rf: &mut rf,
                cur_b: entry_b,
                cur_ev: ev_v,
                abort_stack: Vec::new(),
                loop_stack: Vec::new(),
                tail_clause: None, outlined_handle: None,
                errors: Vec::new(),
            };

            let res_opt = builder.lower_expr(def.body, &env)?;
            if let Some(rv) = res_opt {
                let end_b = builder.cur_b;
                let span = builder.ctx.mir.exprs[def.body.index()].span;
                builder.rf.terminate(end_b, Term::Return(rv), span);
            }
            if !builder.errors.is_empty() {
                return Err(builder.errors);
            }

            let can_be_unique_res = sig.result.mode == Mode::Owned
                && matches!(sig.result.rep, Rep::Ref(_))
                && !self.emitter_writes_body(&sym);
            lowered_raw.push((sym, rf, can_be_unique_res));
        }
        self.inspect_locals.clear();
        Ok(lowered_raw)
    }

    /// Passes 1b to 3 over the lowered bodies, then the whole-program steps
    /// (tail loops, `unique_result` and zero-allocation inference).
    fn finalize_lowered_defs(&mut self, mut lowered_raw: Vec<(Sym, RawFun, bool)>) -> Result<(), Vec<String>> {
        // Pass 1b: copy small helpers into their callers, so Pass 2 sees a
        // helper's constructions next to the caller's dying cells.
        for (_, rf, _) in &mut lowered_raw {
            prune_unreachable(rf);
        }
        if self.inline_helpers {
            self.inline_small_helpers(&mut lowered_raw);
        }

        // Now run Pass 2 (FBIP Reuse) + Pass 3 (Perceus RC) on every lowered RawFun!
        let mut finalized: Vec<(Sym, Fun, bool)> = Vec::new();
        for (sym, rf, can_be_unique_res) in lowered_raw {
            let fun = self.finalize_raw_fun(rf)?;
            finalized.push((sym, fun, can_be_unique_res));
        }
        let closure_sigs: BTreeSet<Sig> = self
            .ty_env
            .layouts
            .iter()
            .filter_map(|d| match d.kind {
                LayoutKind::Runtime(RtObj::Closure(sid)) => Some(sid),
                _ => None,
            })
            .collect();
        let mut unique_candidates = Vec::new();
        for (sym, fun, can_be_unique_res) in finalized {
            if can_be_unique_res && !closure_sigs.contains(&fun.sig) {
                unique_candidates.push(sym.clone());
            }
            self.funcs.insert(sym, fun);
        }
        // v0.3: self and mutual tail calls become loops (verified below like
        // any other LIR).
        self.tail_loops = crate::tco::form_tail_loops(&mut self.funcs, &self.sigs, &self.ty_env.layouts, &self.handlers);
        crate::tco::form_indirect_tail_calls(&mut self.funcs, &self.sigs);
        // Greatest-fixpoint inference of `unique_result` for internal
        // fresh-constructing and `@fbip(0)` functions (`make_list`, `bump`),
        // and of the conditional `unique_result_from`: the result is deeply
        // unique whenever these owned `Ref` arguments are (an accumulator
        // threaded into the result). Assume both of every candidate, then drop
        // what fails until stable, so self-recursion through an accumulator
        // (`build_list(n - 1, Cons(n, acc))`) and a wrapper passing a fresh
        // accumulator (`fn reverse(xs) { rev(xs, Nil) }`) prove themselves.
        // Verified independently afterwards by
        // `withhold_unprovable_unique_results` and `verify_lir_for_emission`.
        for sym in &unique_candidates {
            let sig = &mut self.sigs[self.funcs[sym].sig.index()];
            sig.unique_result = true;
            sig.unique_result_from = sig
                .params
                .iter()
                .enumerate()
                .filter(|(i, v)| v.mode == Mode::Owned && matches!(v.rep, Rep::Ref(_)) && !sig.unique_params.contains(i))
                .map(|(i, _)| i)
                .collect();
        }
        loop {
            let mut changed = false;
            for sym in &unique_candidates {
                let sig_id = self.funcs[sym].sig;
                let sig = &self.sigs[sig_id.index()];
                let from = sig.unique_result_from.clone();
                if sig.unique_result && !fun_returns_deep_unique(&self.funcs[sym], &self.sigs, &self.funcs, &BTreeSet::new()) {
                    self.sigs[sig_id.index()].unique_result = false;
                    changed = true;
                }
                if !from.is_empty() && !fun_returns_deep_unique(&self.funcs[sym], &self.sigs, &self.funcs, &from) {
                    self.sigs[sig_id.index()].unique_result_from.clear();
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for sym in &unique_candidates {
            let sig = &mut self.sigs[self.funcs[sym].sig.index()];
            if sig.unique_result {
                sig.unique_result_from.clear();
            }
        }
        self.unique_inferred = unique_candidates.into_iter().collect();
        self.infer_zero_alloc_summaries();
        Ok(())
    }

    /// Pass 1b: replace calls to small helpers with the helper's body (see
    /// the pass notes above `small_helper_shape`). `lowered` holds every
    /// definition's pruned raw body; signatures do not change.
    fn inline_small_helpers(&mut self, lowered: &mut [(Sym, RawFun, bool)]) {
        let mir = self.mir;
        let n = lowered.len();
        let index: BTreeMap<Sym, usize> = lowered.iter().enumerate().map(|(i, (s, ..))| (s.clone(), i)).collect();
        let calls: Vec<Vec<usize>> = lowered
            .iter()
            .map(|(_, rf, _)| {
                let mut out: Vec<usize> = raw_direct_callees(rf).into_iter().filter_map(|s| index.get(s).copied()).collect();
                out.sort_unstable();
                out.dedup();
                out
            })
            .collect();
        // Callees first. A function on a cycle is never a helper; a member
        // of a mutual cycle also keeps its own size, which decides how
        // `crate::tco::form_tail_loops` runs the cycle.
        let mut order = Vec::with_capacity(n);
        let mut recursive = vec![false; n];
        let mut mutual = vec![false; n];
        for comp in call_sccs(&calls) {
            let cyclic = comp.len() > 1 || calls[comp[0]].contains(&comp[0]);
            for &i in &comp {
                recursive[i] = cyclic;
                mutual[i] = comp.len() > 1;
            }
            order.extend(comp);
        }
        let has_dup = |ctx: &Self, rf: &RawFun| finalized_has_dup(rf, &ctx.ty_env.layouts, &ctx.sigs, &ctx.handlers, &ctx.def_sigs, &ctx.funcs, &ctx.externs);
        let mut helpers: Vec<Option<Helper>> = vec![None; n];
        for i in order {
            if self.emitter_writes_body(&lowered[i].0) {
                continue;
            }
            if !mutual[i] {
                let helper_of = |op: &RawOp| match op {
                    RawOp::Lir(Op::Call(Target::Direct(s), _)) => index.get(s).and_then(|&j| helpers[j].map(|h| (j, h))),
                    _ => None,
                };
                let rf = &lowered[i].1;
                let builds = |op: &RawOp| builds_cell(op, &self.ty_env.layouts) || helper_of(op).is_some();
                // Blocks from which a later block that builds can be reached.
                let block_builds: Vec<bool> = rf.blocks.iter().map(|b| b.insts.iter().any(|(_, op, _)| builds(op))).collect();
                let mut builds_below = vec![false; rf.blocks.len()];
                loop {
                    let mut changed = false;
                    for bi in (0..rf.blocks.len()).rev() {
                        let below = rf.blocks[bi].end.iter().flat_map(|(t, _)| lir_term_edges(t)).any(|e| block_builds[e.0.index()] || builds_below[e.0.index()]);
                        if below && !builds_below[bi] {
                            builds_below[bi] = true;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                // Sites, last instruction first within a block (replacing
                // one leaves the indices before it alone).
                let mut sites: Vec<(usize, usize, usize)> = Vec::new();
                for (bi, b) in rf.blocks.iter().enumerate() {
                    for (ji, (outs, op, _)) in b.insts.iter().enumerate().rev() {
                        let (Some((j, h)), RawOp::Lir(Op::Call(_, args))) = (helper_of(op), op) else { continue };
                        let callee = &lowered[j].1;
                        let csig = &self.sigs[callee.sig.index()];
                        let fits = outs.len() == 1
                            && rf.vals[outs[0].index()] == csig.result
                            && args.len() == csig.params.len()
                            && args.iter().zip(&csig.params).all(|(a, w)| rf.vals[a.index()] == *w);
                        let nothing_built_after = !builds_below[bi] && !b.insts[ji + 1..].iter().any(|(_, op, _)| builds(op));
                        if fits && (h.straight || nothing_built_after) {
                            sites.push((bi, ji, j));
                        }
                    }
                }
                // The uniqueness inference gives up on a function holding a
                // `Dup` (`fun_returns_deep_unique`): a helper that brings
                // one goes only where one already is.
                let mut caller_dups: Option<bool> = None;
                let mut caller_insts: usize = lowered[i].1.blocks.iter().map(|b| b.insts.len()).sum();
                for (bi, ji, j) in sites {
                    let h = helpers[j].expect("site of a helper");
                    let callee_insts: usize = lowered[j].1.blocks.iter().map(|b| b.insts.len()).sum();
                    if lowered[i].1.blocks.len() + lowered[j].1.blocks.len() + 1 > INLINE_CALLER_BLOCKS
                        || caller_insts + callee_insts > INLINE_CALLER_INSTS
                    {
                        continue;
                    }
                    if h.dups && !*caller_dups.get_or_insert_with(|| has_dup(self, &lowered[i].1)) {
                        continue;
                    }
                    let (caller, callee) = if i < j {
                        let (a, b) = lowered.split_at_mut(j);
                        (&mut a[i].1, &b[0].1)
                    } else {
                        let (a, b) = lowered.split_at_mut(i);
                        (&mut b[0].1, &a[j].1)
                    };
                    inline_call(caller, bi, ji, callee);
                    caller_insts = caller_insts.saturating_add(callee_insts.saturating_sub(1));
                    self.inlined_calls += 1;
                }
            }
            let (sym, rf, _) = &lowered[i];
            let plain = !recursive[i]
                && !mir.fbip_defs.contains_key(sym)
                && !mir.tco_defs.contains(sym)
                && !self.effectful_defs.contains(sym)
                && !self.abort_defs.contains(sym)
                && mir.defs.get(sym).is_some_and(|d| d.contracts.is_empty())
                && !sym.2.path.last().is_some_and(|n| n.contains("#measure"));
            if plain {
                if let Some(straight) = small_helper_shape(rf, &self.sigs[rf.sig.index()], &self.ty_env.layouts) {
                    helpers[i] = Some(Helper { straight, dups: has_dup(self, rf) });
                }
            }
        }
    }

    /// v1.0-rc2 (Sol task 04): zero-allocation summaries for functions not
    /// marked `@fbip`, so an `@fbip(0)` function may call them (`range`, a
    /// `for i in range(...)` loop's iterator). A function earns one when
    /// every instruction of its finalized body is one that cannot allocate
    /// (scalar constants, non-allocating primitives and runtime calls, value
    /// packs, field reads, reference counting) and every call goes to a
    /// function with a summary; greatest fixpoint, so self-recursion proves
    /// itself. The summary is the signature's `fbip` flag, which makes
    /// `verify_lir` re-check the body under the `@fbip(0)` rules: an
    /// inference mistake is a verification error, never a silent pass.
    /// Runs after tail-call merging, which compares the flag across a cycle.
    fn infer_zero_alloc_summaries(&mut self) {
        let mut cands: BTreeSet<Sym> = self
            .funcs
            .iter()
            .filter(|(sym, f)| {
                let sig = &self.sigs[f.sig.index()];
                !self.emitter_writes_body(sym)
                    && !sig.fbip
                    && sig.status == Status::NORMAL
                    && sig.unique_params.is_empty()
                    && !sig.params.iter().any(|v| matches!(v.rep, Rep::Evidence | Rep::Prompt))
            })
            .map(|(s, _)| s.clone())
            .collect();
        loop {
            let drop: Vec<Sym> = cands
                .iter()
                .filter(|s| !self.zero_alloc_body(&self.funcs[*s], &cands))
                .cloned()
                .collect();
            if drop.is_empty() {
                break;
            }
            for s in drop {
                cands.remove(&s);
            }
        }
        // A fresh signature each: signatures are shared by equality (other
        // functions, and closure types through `closure_val_for`), and a
        // closure type marked `fbip` would demand it of every thunk.
        for s in cands {
            let mut sig = self.sigs[self.funcs[&s].sig.index()].clone();
            sig.fbip = true;
            let sid = self.alloc_sig(sig);
            if let Some(f) = self.funcs.get_mut(&s) {
                f.sig = sid;
            }
        }
    }

    /// Can no instruction of `f` allocate, given that the functions in
    /// `summarized` (and those already `@fbip`) do not?
    fn zero_alloc_body(&self, f: &Fun, summarized: &BTreeSet<Sym>) -> bool {
        let callee_ok = |t: &Target| match t {
            Target::Direct(s) => {
                summarized.contains(s) || self.funcs.get(s).is_some_and(|g| self.sigs[g.sig.index()].fbip && self.sigs[g.sig.index()].unique_params.is_empty())
            }
            Target::Prim(p) => primitive(*p).is_some_and(|p| p.allocation == Allocation::None && p.sig.status == Status::NORMAL),
            _ => false,
        };
        let value_layout = |k: &Layout| matches!(self.ty_env.layouts.get(k.index()).map(|d| d.kind), Some(LayoutKind::Pod | LayoutKind::Dual));
        f.blocks.iter().all(|b| {
            let ops_ok = b.insts.iter().all(|(_, op, _)| match op {
                Op::Const(_) | Op::Field(..) | Op::Unbox(..) | Op::Borrow(_) | Op::Dup(_) | Op::Drop(_) => true,
                Op::Pure(p, _) => !matches!(*p, NEW_PROMPT | ROOT_EVIDENCE) && callee_ok(&Target::Prim(*p)),
                Op::Pack(k, _) => value_layout(k),
                // A nullary constructor is an immortal singleton.
                Op::AllocTag(_, _, kvs) => kvs.is_empty(),
                Op::RtCall(rop, _) => rt_op_spec(*rop).is_some_and(|s| !s.may_allocate),
                Op::Call(t, _) => callee_ok(t),
                _ => false,
            });
            let term_ok = match &b.end.0 {
                Term::Jump(_) | Term::Branch(..) | Term::Switch(..) | Term::Return(_) | Term::Trap(..) => true,
                Term::TailCall(t, _) => callee_ok(t),
                _ => false,
            };
            ops_ok && term_ok
        })
    }

    /// Value type of a runtime-call operand (`RtTy` resolved against this program).
    fn rt_val(&mut self, ty: RtTy, mode: Mode) -> Result<Val, Vec<String>> {
        let rep = match ty {
            RtTy::Unit => Rep::Unit,
            RtTy::Bool => Rep::Bool,
            RtTy::I64 => Rep::I64,
            RtTy::I32 => Rep::I32,
            RtTy::F64 => Rep::F64,
            RtTy::Scalar(k) => k.rep(),
            RtTy::Obj(RtObj::Closure(_)) => {
                return Err(vec!["runtime op cannot take a closure operand".into()]);
            }
            RtTy::Obj(o) => self.ty_env.runtime_val(o).rep,
            RtTy::Val => Rep::Erased,
        };
        Ok(Val { rep, mode })
    }

    /// The immortal closure (empty environment) of type `cl` for the known
    /// function `target` of signature `fs`.
    fn static_fn_closure(&mut self, target: Sym, fs: Sig, cl: Layout, cs: Sig, span: SpanId) -> Result<(Layout, Sym), Vec<String>> {
        if let Some(r) = self.static_closures.get(&(target.clone(), cl)) {
            return Ok(r.clone());
        }
        let csig = self.sigs[cs.index()].clone();
        let fsig = self.sigs[fs.index()].clone();
        if fsig.params != csig.params
            || fsig.result != csig.result
            || (fsig.status.abort && !csig.status.abort)
            || fsig.status.suspend
            || !fsig.unique_params.is_empty()
        {
            return Err(vec![format!("cannot use function of signature {fsig:?} as closure {csig:?}")]);
        }
        let (env, _) = self.ty_env.build_heap_layout_from_fields(&[]);
        let mut tparams = vec![Val::borrowed(Rep::Ref(env))];
        tparams.extend(csig.params.iter().copied());
        let mut tsig = Signature::normal(tparams.clone(), csig.result);
        tsig.status = csig.status;
        let tsid = self.alloc_sig(tsig);
        let sym = self.synth_sym("static_closure");
        let mut trf = RawFun::new(tsid);
        let ps: Vec<V> = tparams.iter().map(|&p| trf.fresh_val(p)).collect();
        let eb = trf.new_block(ps.clone(), false);
        trf.terminate(eb, Term::TailCall(Target::Direct(target.clone()), ps[1..].to_vec()), span);
        let fun = self.finalize_raw_fun(trf)?;
        self.funcs.insert(sym.clone(), fun);
        self.static_closures.insert((target, cl), (env, sym.clone()));
        Ok((env, sym))
    }

    fn finalize_raw_fun(&mut self, mut rf: RawFun) -> Result<Fun, Vec<String>> {
        prune_unreachable(&mut rf);
        insert_fbip_reuse(&mut rf, &self.ty_env.layouts);
        let fun = insert_perceus_rc(
            rf,
            &self.sigs,
            &self.handlers,
            &self.def_sigs,
            &self.funcs,
            &self.externs,
        );
        Ok(fun)
    }

    fn finish(self) -> Lir {
        let globals = self
            .mir
            .globals
            .iter()
            .map(|g| crate::lir::GlobalDef {
                init: g.init.clone(),
                val: self.val_of_ty(g.ty),
            })
            .collect();
        let mut host_effects = BTreeMap::new();
        let mut throw_effects = BTreeSet::new();
        if !self.mir.host_effects.is_empty() || !self.mir.throw_effects.is_empty() {
            for f in self.funcs.values() {
                for b in &f.blocks {
                    if let Term::Perform { label, .. } = &b.end.0 {
                        if let Some(ops) = self.mir.host_effects.get(&label.effect) {
                            host_effects.insert(label.clone(), ops.clone());
                        }
                        if self.mir.throw_effects.contains(&label.effect) {
                            throw_effects.insert(label.clone());
                        }
                    }
                }
            }
        }
        Lir {
            version: 1,
            funcs: self.funcs,
            layouts: self.ty_env.layouts,
            sigs: self.sigs,
            handlers: self.handlers,
            externs: self.externs,
            globals,
            host_effects,
            throw_effects,
            native_list_sorts: self.mir.native_list_sorts.clone(),
            trap_messages: self.mir.traps.iter().map(|(sp, (code, msg))| ((*code, *sp), msg.clone())).collect(),
            tco: self.mir.tco_defs.clone(),
            tail_cycles: self.tail_loops.looped,
            export_abis: BTreeMap::new(),
            device: Default::default(),
            entry_reads_args: false,
            ffi: Default::default(),
        }
    }
}

fn collect_let_types(mir: &Mir, e: E, out: &mut BTreeMap<Local, T>) {
    let mut e = e;
    while let M::Let(l, a, b) = &mir.exprs[e.index()].op {
        out.insert(*l, mir.exprs[a.index()].ty);
        collect_let_types(mir, *a, out);
        e = *b;
    }
    match &mir.exprs[e.index()].op {
        M::Let(l, a, b) => {
            out.insert(*l, mir.exprs[a.index()].ty);
            collect_let_types(mir, *a, out);
            collect_let_types(mir, *b, out);
        }
        M::Match(a, arms) => {
            collect_let_types(mir, *a, out);
            for (_, b) in arms {
                collect_let_types(mir, *b, out);
            }
        }
        M::Loop(_, bs, b) => {
            for &(l, a) in bs {
                out.insert(l, mir.exprs[a.index()].ty);
                collect_let_types(mir, a, out);
            }
            collect_let_types(mir, *b, out);
        }
        M::Lambda(_, b) | M::Field(b, _) | M::Break(_, b) | M::Mask(_, _, b) | M::Reindex(_, _, _, b) => {
            collect_let_types(mir, *b, out);
        }
        M::Call(f, args) => {
            collect_let_types(mir, *f, out);
            for &a in args {
                collect_let_types(mir, a, out);
            }
        }
        M::Prim(_, args)
        | M::Rt(_, args)
        | M::Construct(_, args)
        | M::Perform(_, _, _, args)
        | M::CallExtern(_, args)
        | M::Continue(_, args) => {
            for &a in args {
                collect_let_types(mir, a, out);
            }
        }
        M::Resume(_, a, b) => {
            collect_let_types(mir, *a, out);
            if let Some(b) = b {
                collect_let_types(mir, *b, out);
            }
        }
        M::Handle(h) => {
            if let Some((l, i)) = h.state {
                out.insert(l, mir.exprs[i.index()].ty);
                collect_let_types(mir, i, out);
            }
            collect_let_types(mir, h.body, out);
            out.insert(h.ret.0, mir.exprs[h.body.index()].ty);
            collect_let_types(mir, h.ret.1, out);
            for c in &h.clauses {
                collect_let_types(mir, c.body, out);
            }
            if let Some(f) = h.finally {
                collect_let_types(mir, f, out);
            }
        }
        M::Check(c) => collect_let_types(mir, c.pred, out),
        M::Lit(_) | M::GetGlobal(_) | M::Var(_) | M::Ref(..) => {}
    }
}

/// Candidate check for whether a finalized `Fun` returns a deep-unique `Ref`
/// (including tree-child extraction `Dup(Field(parent, _))` from deep-unique
/// parents). Soundness is independently enforced by `verify_lir`'s
/// `withhold_unprovable_unique_results` pass.
fn fun_returns_deep_unique(fun: &Fun, sigs: &[Signature], funcs: &BTreeMap<Sym, Fun>, assume: &BTreeSet<usize>) -> bool {
    let mut is_deep = vec![false; fun.vals.len()];
    let mut field_parent: Vec<Option<V>> = vec![None; fun.vals.len()];
    for b in &fun.blocks {
        for (outs, op, _) in &b.insts {
            if let (Some(&dst), Op::Field(parent, _)) = (outs.first(), op) {
                field_parent[dst.index()] = Some(*parent);
            }
        }
    }
    // Fixpoint over SSA defs & block params.
    let mut preds: Vec<Vec<(B, usize)>> = vec![vec![]; fun.blocks.len()];
    for (bi, b) in fun.blocks.iter().enumerate() {
        for (ei, e) in lir_term_edges(&b.end.0).into_iter().enumerate() {
            preds[e.0.index()].push((B(bi as u32), ei));
        }
    }
    let sig = &sigs[fun.sig.index()];
    for (pi, &pv) in fun.blocks[fun.entry.index()].params.iter().enumerate() {
        if sig.unique_params.contains(&pi) || assume.contains(&pi) {
            is_deep[pv.index()] = true;
        }
    }
    // Optimistically assume non-entry block params are deep-unique until disproved by incoming edge.
    let mut block_param_deep = vec![vec![true; 0]; fun.blocks.len()];
    for (bi, b) in fun.blocks.iter().enumerate() {
        if bi != fun.entry.index() {
            block_param_deep[bi] = vec![true; b.params.len()];
            for &pv in &b.params {
                if matches!(fun.vals[pv.index()].rep, Rep::Ref(_)) {
                    is_deep[pv.index()] = true;
                }
            }
        }
    }

    loop {
        let old = is_deep.clone();
        for b in &fun.blocks {
            for (outs, op, _) in &b.insts {
                let Some(&dst) = outs.first() else { continue };
                let d = match op {
                    Op::AllocTag(_, _, kvs) => kvs.iter().all(|&(_, v)| {
                        fun.vals[v.index()].mode != Mode::Owned || is_deep[v.index()]
                    }),
                    Op::Pack(_, vs) => vs.iter().all(|&v| {
                        fun.vals[v.index()].mode != Mode::Owned || is_deep[v.index()]
                    }),
                    Op::AllocReuse(_, _, _, kvs) => kvs.iter().all(|&(_, v)| {
                        fun.vals[v.index()].mode != Mode::Owned || is_deep[v.index()]
                    }),
                    Op::Call(Target::Direct(sym), args) => call_returns_deep_unique(sym, args, &is_deep, sigs, funcs),
                    Op::Dup(v) => field_parent[v.index()].is_some_and(|p| is_deep[p.index()]),
                    _ => false,
                };
                is_deep[dst.index()] = d;
            }
            // Refine target block params by all incoming edge arguments.
            match &b.end.0 {
                Term::Jump(e) => {
                    let dst_params = &fun.blocks[e.0.index()].params;
                    for (&arg, &p) in e.1.iter().zip(dst_params) {
                        if !is_deep[arg.index()] {
                            is_deep[p.index()] = false;
                        }
                    }
                }
                Term::Branch(_, a, b_e) => {
                    for e in [a, b_e] {
                        let dst_params = &fun.blocks[e.0.index()].params;
                        for (&arg, &p) in e.1.iter().zip(dst_params) {
                            if !is_deep[arg.index()] {
                                is_deep[p.index()] = false;
                            }
                        }
                    }
                }
                Term::Switch(_, arms, def) => {
                    for e in arms.iter().map(|(_, e)| e).chain(std::iter::once(def)) {
                        let dst_params = &fun.blocks[e.0.index()].params;
                        for (&arg, &p) in e.1.iter().zip(dst_params) {
                            if !is_deep[arg.index()] {
                                is_deep[p.index()] = false;
                            }
                        }
                    }
                }
                Term::Invoke { ok, abort, .. } => {
                    // `verify_lir` gives an Invoke's result no uniqueness
                    // (only a `Call`'s), so neither may the inference: a
                    // function returning it would fail verification.
                    let ok_params = &fun.blocks[ok.0.index()].params;
                    is_deep[ok_params[0].index()] = false;
                    for (&arg, &p) in ok.1.iter().zip(ok_params.iter().skip(1)) {
                        if !is_deep[arg.index()] {
                            is_deep[p.index()] = false;
                        }
                    }
                    let ab_params = &fun.blocks[abort.0.index()].params;
                    for (&arg, &p) in abort.1.iter().zip(ab_params) {
                        if !is_deep[arg.index()] {
                            is_deep[p.index()] = false;
                        }
                    }
                }
                Term::Perform { ok, abort, .. } | Term::ContClauseEnd { ok, abort, .. } => {
                    let ok_params = &fun.blocks[ok.0.index()].params;
                    is_deep[ok_params[0].index()] = false;
                    for (&arg, &p) in ok.1.iter().zip(ok_params.iter().skip(1)) {
                        if !is_deep[arg.index()] {
                            is_deep[p.index()] = false;
                        }
                    }
                    let ab_params = &fun.blocks[abort.0.index()].params;
                    for (&arg, &p) in abort.1.iter().zip(ab_params) {
                        if !is_deep[arg.index()] {
                            is_deep[p.index()] = false;
                        }
                    }
                }
                Term::ClaimAbort {
                    matched, unmatched, ..
                } => {
                    let mp = &fun.blocks[matched.0.index()].params;
                    is_deep[mp[0].index()] = false;
                    is_deep[mp[1].index()] = false;
                    for (&arg, &p) in matched.1.iter().zip(mp.iter().skip(2)) {
                        if !is_deep[arg.index()] {
                            is_deep[p.index()] = false;
                        }
                    }
                    let up = &fun.blocks[unmatched.0.index()].params;
                    for (&arg, &p) in unmatched.1.iter().zip(up) {
                        if !is_deep[arg.index()] {
                            is_deep[p.index()] = false;
                        }
                    }
                }
                Term::GuardDescriptor {
                    matched, unmatched, ..
                } => {
                    for e in [matched, unmatched] {
                        let dp = &fun.blocks[e.0.index()].params;
                        for (&arg, &p) in e.1.iter().zip(dp) {
                            if !is_deep[arg.index()] {
                                is_deep[p.index()] = false;
                            }
                        }
                    }
                }
                // v0.3: an arm block receives implicitly the claimed
                // operation's arguments, `k` and the handler state, none of
                // them known unique; its explicit edge arguments follow.
                Term::ClaimYield { arms, unmatched, .. } => {
                    for (_, _, e) in arms {
                        let dp = &fun.blocks[e.0.index()].params;
                        let implicit = dp.len().saturating_sub(e.1.len());
                        for &p in &dp[..implicit] {
                            is_deep[p.index()] = false;
                        }
                        for (&arg, &p) in e.1.iter().zip(&dp[implicit..]) {
                            if !is_deep[arg.index()] {
                                is_deep[p.index()] = false;
                            }
                        }
                    }
                    let up = &fun.blocks[unmatched.0.index()].params;
                    for (&arg, &p) in unmatched.1.iter().zip(up) {
                        if !is_deep[arg.index()] {
                            is_deep[p.index()] = false;
                        }
                    }
                }
                _ => {}
            }
        }
        if old == is_deep {
            break;
        }
    }

    let mut any_ret = false;
    for b in &fun.blocks {
        match &b.end.0 {
            Term::Return(v) => {
                any_ret = true;
                if !is_deep[v.index()] {
                    return false;
                }
            }
            Term::TailCall(Target::Direct(sym), args) => {
                any_ret = true;
                if !call_returns_deep_unique(sym, args, &is_deep, sigs, funcs) {
                    return false;
                }
            }
            Term::TailCall(..) => return false,
            _ => {}
        }
    }
    any_ret
}

/// Whether a direct call's result is deeply unique: the callee promises it
/// outright, or conditionally on arguments that are deeply unique here.
fn call_returns_deep_unique(sym: &Sym, args: &[V], is_deep: &[bool], sigs: &[Signature], funcs: &BTreeMap<Sym, Fun>) -> bool {
    funcs.get(sym).is_some_and(|f| {
        let s = &sigs[f.sig.index()];
        s.unique_params
            .iter()
            .all(|&i| args.get(i).is_some_and(|a| is_deep[a.index()]))
            && (s.unique_result
                || (!s.unique_result_from.is_empty()
                    && s.unique_result_from.iter().all(|&i| args.get(i).is_some_and(|a| is_deep[a.index()]))))
    })
}

// ============================================================================
// Pass 1: Mir -> RawFun SSA CFG Builder
// ============================================================================

/// How a finalizer reaches its handler: armed with the handler's outer
/// evidence and prompt so it can perform effects and read the state.
struct FinallyVia {
    handler: HandlerId,
    label: Label,
    state: Option<(Local, Val)>,
    effectful: bool,
}

struct TailClauseCtx {
    handler_id: HandlerId,
    prompt_v: V,
    k_local: Local,
    /// Effectful clause: the state slot is refilled at entry, so the final
    /// resume must take (and drop) the slot's state before resuming.
    refill: Option<Val>,
}

struct FnBuilder<'c, 'm, 'r> {
    ctx: &'c mut LowerCtx<'m>,
    rf: &'r mut RawFun,
    cur_b: B,
    cur_ev: Option<V>,
    /// Stack of active abort targets (innermost active Handle's abort block).
    abort_stack: Vec<B>,
    /// Stack of active structured loops.
    loop_stack: Vec<(LoopId, LoopFrame)>,
    /// Present only while lowering a `Tail` handler clause body.
    tail_clause: Option<TailClauseCtx>,
    /// The `M::Handle` this function was outlined for (v0.3 captured continuations).
    outlined_handle: Option<E>,
    errors: Vec<String>,
}

impl FnBuilder<'_, '_, '_> {
    fn ensure_evidence(&mut self, span: SpanId) -> V {
        if let Some(ev) = self.cur_ev {
            ev
        } else {
            let ev = self.rf.fresh_val(Val::copy(Rep::Evidence));
            self.rf.emit(
                self.cur_b,
                vec![ev],
                RawOp::Lir(Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                span,
            );
            self.cur_ev = Some(ev);
            ev
        }
    }

    fn current_abort_block(&mut self, span: SpanId) -> B {
        if let Some(&ab) = self.abort_stack.last() {
            ab
        } else if self.ctx.sigs[self.rf.sig.index()].status.abort {
            let b = self.rf.new_block(vec![], false);
            self.rf.terminate(b, Term::Propagate, span);
            b
        } else {
            let b = self.rf.new_block(vec![], true);
            self.rf.terminate(b, Term::Trap(TrapCode::Explicit, span), span);
            b
        }
    }

    /// v0.3: `resume(k, v[, st])` of a captured continuation `k`, which is a
    /// closure; a new handler state goes to the head frame it resumes. Kept
    /// out of `lower_expr` so its locals do not enlarge every recursive frame.
    #[inline(never)]
    fn lower_cont_resume(
        &mut self,
        k_v: V,
        val_e: E,
        st_opt: Option<E>,
        env: &BTreeMap<Local, V>,
        span: SpanId,
    ) -> Result<Option<V>, Vec<String>> {
        let Some(vv) = self.lower_expr(val_e, env)? else {
            return Ok(None);
        };
        if let Some(se) = st_opt {
            let Some(sv) = self.lower_expr(se, env)? else {
                return Ok(None);
            };
            self.rf
                .emit(self.cur_b, vec![], RawOp::Lir(Op::ContResumeState(sv)), span);
        }
        let ksig = match self.rf.vals[k_v.index()].rep {
            Rep::Ref(l) => match self.ctx.ty_env.layouts[l.index()].kind {
                LayoutKind::Runtime(RtObj::Closure(s)) => s,
                _ => return Err(vec!["resume of a non-closure continuation".into()]),
            },
            _ => return Err(vec!["resume of a non-closure continuation".into()]),
        };
        let csig = self.ctx.sigs[ksig.index()].clone();
        let mut args = Vec::with_capacity(2);
        if csig.params.first() == Some(&Val::copy(Rep::Evidence)) {
            args.push(self.ensure_evidence(span));
        }
        args.push(vv);
        if csig.status.abort {
            let ok_v = self.rf.fresh_val(csig.result);
            let ok_b = self.rf.new_block(vec![ok_v], false);
            let ab_b = self.current_abort_block(span);
            self.rf.terminate(
                self.cur_b,
                Term::Invoke {
                    callee: Target::Closure(k_v, ksig),
                    args,
                    ok: (ok_b, vec![]),
                    abort: (ab_b, vec![]),
                    suspend: None,
                },
                span,
            );
            self.cur_b = ok_b;
            Ok(Some(ok_v))
        } else {
            let dst = self.rf.fresh_val(csig.result);
            self.rf.emit(
                self.cur_b,
                vec![dst],
                RawOp::Lir(Op::Call(Target::Closure(k_v, ksig), args)),
                span,
            );
            Ok(Some(dst))
        }
    }

    fn lower_expr(&mut self, e: E, env: &BTreeMap<Local, V>) -> Result<Option<V>, Vec<String>> {
        let expr = &self.ctx.mir.exprs[e.index()];
        let ty = expr.ty;
        let span = expr.span;
        let res_val = self.ctx.val_of_ty(ty);

        match &expr.op {
            M::Lit(lit @ (Literal::String(_) | Literal::Bytes(_))) => {
                let obj = if matches!(lit, Literal::String(_)) {
                    RtObj::String
                } else {
                    RtObj::Bytes
                };
                let val = self.ctx.ty_env.runtime_val(obj);
                let dst = self.rf.fresh_val(val);
                self.rf
                    .emit(self.cur_b, vec![dst], RawOp::Lir(Op::AllocLit(lit.clone())), span);
                Ok(Some(dst))
            }
            M::Lit(lit) => {
                let dst = self.rf.fresh_val(res_val);
                self.rf
                    .emit(self.cur_b, vec![dst], RawOp::Lir(Op::Const(lit.clone())), span);
                Ok(Some(dst))
            }
            M::GetGlobal(idx) => {
                let g = self
                    .ctx
                    .mir
                    .globals
                    .get(*idx as usize)
                    .ok_or_else(|| vec![format!("unknown global {idx}")])?;
                let val = self.ctx.val_of_ty(g.ty);
                let dst = self.rf.fresh_val(val);
                self.rf
                    .emit(self.cur_b, vec![dst], RawOp::Lir(Op::GetGlobal(*idx)), span);
                Ok(Some(dst))
            }
            M::Rt(op, arg_es) => {
                let Some(outs) = self.lower_rt_outs(*op, arg_es, ty, span, env)? else {
                    return Ok(None);
                };
                match outs.len() {
                    0 => {
                        let dst = self.rf.fresh_val(Val::copy(Rep::Unit));
                        self.rf.emit(
                            self.cur_b,
                            vec![dst],
                            RawOp::Lir(Op::Const(Literal::Unit)),
                            span,
                        );
                        Ok(Some(dst))
                    }
                    1 => Ok(Some(outs[0])),
                    _ => self.lower_tuple_construct(res_val, outs, span),
                }
            }
            M::Var(l) => match env.get(l) {
                Some(&v) => Ok(Some(v)),
                None => Err(vec![format!("unbound local {l:?} during lowering")]),
            },
            M::Ref(sym, _) => {
                let (sig_id, _) = *self
                    .ctx
                    .def_sigs
                    .get(sym)
                    .ok_or_else(|| vec![format!("unknown def {sym:?}")])?;
                self.known_fn_value(sym.clone(), sig_id, ty, span).map(Some)
            }
            M::Let(..) => {
                // The let spine is lowered iteratively into one environment:
                // bounded stack and linear time for straight-line code.
                let mir = self.ctx.mir;
                let mut nenv = env.clone();
                let mut cur = e;
                while let M::Let(l, a, b) = &mir.exprs[cur.index()].op {
                    let Some(av) = self.lower_expr(*a, &nenv)? else {
                        return Ok(None);
                    };
                    nenv.insert(*l, av);
                    cur = *b;
                }
                self.lower_expr(cur, &nenv)
            }
            M::Lambda(params, body) => {
                // Lift non-capturing lambda to top-level function.
                let mut bound: BTreeSet<Local> = params.iter().copied().collect();
                let mut free = BTreeSet::new();
                collect_free_locals(self.ctx.mir, *body, &mut bound, &mut free);
                if !free.is_empty() {
                    return self.lower_capturing_lambda(params, *body, ty, &free, env, span);
                }
                let Ty::Fn(param_ts, ret_t, row) = &self.ctx.mir.types[ty.index()] else {
                    return Err(vec!["lambda must have Ty::Fn".into()]);
                };
                let takes_ev = row_has_non_diverge(row);
                let mut lparams = Vec::new();
                if takes_ev {
                    lparams.push(Val::copy(Rep::Evidence));
                }
                for &pt in param_ts {
                    lparams.push(self.ctx.val_of_ty(pt));
                }
                let lret = self.ctx.val_of_ty(*ret_t);
                let mut lsig = Signature::normal(lparams.clone(), lret);
                if takes_ev {
                    lsig.status = Status::ABORT;
                }
                let sig_id = self.ctx.alloc_sig(lsig);
                let sym = self.ctx.synth_sym("lambda");

                let mut lrf = RawFun::new(sig_id);
                let mut e_ps = Vec::new();
                for &pv in &lparams {
                    e_ps.push(lrf.fresh_val(pv));
                }
                let eb = lrf.new_block(e_ps.clone(), false);
                let mut lenv = BTreeMap::new();
                let ev_v = if takes_ev { Some(e_ps[0]) } else { None };
                for (i, &pl) in params.iter().enumerate() {
                    lenv.insert(pl, e_ps[i + usize::from(takes_ev)]);
                }
                let mut lb = FnBuilder {
                    ctx: self.ctx,
                    rf: &mut lrf,
                    cur_b: eb,
                    cur_ev: ev_v,
                    abort_stack: Vec::new(),
                    loop_stack: Vec::new(),
                    tail_clause: None, outlined_handle: None,
                    errors: Vec::new(),
                };
                if let Some(rv) = lb.lower_expr(*body, &lenv)? {
                    let end_b = lb.cur_b;
                    let bspan = lb.ctx.mir.exprs[body.index()].span;
                    lb.rf.terminate(end_b, Term::Return(rv), bspan);
                }
                if !lb.errors.is_empty() {
                    return Err(lb.errors);
                }
                let fun = self.ctx.finalize_raw_fun(lrf)?;
                self.ctx.funcs.insert(sym.clone(), fun);
                self.known_fn_value(sym, sig_id, ty, span).map(Some)
            }
            M::Call(callee_e, arg_es) => {
                // Fast direct call path when callee is M::Ref(sym, _).
                if let M::Ref(sym, _) = &self.ctx.mir.exprs[callee_e.index()].op {
                    let (sig_id, takes_ev) = *self
                        .ctx
                        .def_sigs
                        .get(sym)
                        .ok_or_else(|| vec![format!("unknown callee {sym:?}")])?;
                    let mut arg_vs = Vec::with_capacity(arg_es.len() + usize::from(takes_ev));
                    if takes_ev {
                        let ev = self.ensure_evidence(span);
                        arg_vs.push(ev);
                    }
                    for &ae in arg_es {
                        let Some(av) = self.lower_expr(ae, env)? else {
                            return Ok(None);
                        };
                        arg_vs.push(av);
                    }
                    let callee_sig = self.ctx.sigs[sig_id.index()].clone();
                    // Borrowed parameters (a measure's unread heap params).
                    for (av, want) in arg_vs.iter_mut().zip(&callee_sig.params) {
                        let have = self.rf.vals[av.index()];
                        if want.mode == Mode::Borrowed && have.mode == Mode::Owned && have.rep == want.rep {
                            let bv = self.rf.fresh_val(Val::borrowed(have.rep));
                            self.rf.borrow_owners.insert(bv, *av);
                            self.rf.emit(self.cur_b, vec![bv], RawOp::Lir(Op::Borrow(*av)), span);
                            *av = bv;
                        }
                    }
                    if callee_sig.status.abort {
                        let ok_v = self.rf.fresh_val(callee_sig.result);
                        let ok_b = self.rf.new_block(vec![ok_v], false);
                        let ab_b = self.current_abort_block(span);
                        self.rf.terminate(
                            self.cur_b,
                            Term::Invoke {
                                callee: Target::Direct(sym.clone()),
                                args: arg_vs,
                                ok: (ok_b, vec![]),
                                abort: (ab_b, vec![]),
                                suspend: None,
                            },
                            span,
                        );
                        self.cur_b = ok_b;
                        Ok(Some(ok_v))
                    } else {
                        let dst = self.rf.fresh_val(callee_sig.result);
                        self.rf.emit(
                            self.cur_b,
                            vec![dst],
                            RawOp::Lir(Op::Call(Target::Direct(sym.clone()), arg_vs)),
                            span,
                        );
                        Ok(Some(dst))
                    }
                } else {
                    let Some(fn_v) = self.lower_expr(*callee_e, env)? else {
                        return Ok(None);
                    };
                    let fn_t = self.ctx.mir.exprs[callee_e.index()].ty;
                    if let (Ty::Fn(ps, ..), &[v, st]) = (&self.ctx.mir.types[fn_t.index()], &arg_es[..]) {
                        if ps.len() == 1 {
                            return self.lower_cont_resume(fn_v, v, Some(st), env, span);
                        }
                    }
                    let sig_id = match self.rf.vals[fn_v.index()].rep {
                        Rep::Ref(l) => match self.ctx.ty_env.layouts[l.index()].kind {
                            LayoutKind::Runtime(RtObj::Closure(sig_id)) => sig_id,
                            _ => return Err(vec!["indirect call requires a function value".into()]),
                        },
                        _ => return Err(vec!["indirect call requires a function value".into()]),
                    };
                    let (callee_t, callee_sig) = match self.rf.known_fns.get(&fn_v) {
                        Some((sym, fs)) => (Target::Direct(sym.clone()), self.ctx.sigs[fs.index()].clone()),
                        None => (Target::Closure(fn_v, sig_id), self.ctx.sigs[sig_id.index()].clone()),
                    };
                    let takes_ev = callee_sig.params.first() == Some(&Val::copy(Rep::Evidence))
                        && callee_sig.params.len() == arg_es.len() + 1;
                    let mut arg_vs = Vec::with_capacity(callee_sig.params.len());
                    if takes_ev {
                        let ev = self.ensure_evidence(span);
                        arg_vs.push(ev);
                    }
                    for &ae in arg_es {
                        let Some(av) = self.lower_expr(ae, env)? else {
                            return Ok(None);
                        };
                        arg_vs.push(av);
                    }
                    if callee_sig.status.abort {
                        let ok_v = self.rf.fresh_val(callee_sig.result);
                        let ok_b = self.rf.new_block(vec![ok_v], false);
                        let ab_b = self.current_abort_block(span);
                        self.rf.terminate(
                            self.cur_b,
                            Term::Invoke {
                                callee: callee_t,
                                args: arg_vs,
                                ok: (ok_b, vec![]),
                                abort: (ab_b, vec![]),
                                suspend: None,
                            },
                            span,
                        );
                        self.cur_b = ok_b;
                        Ok(Some(ok_v))
                    } else {
                        let dst = self.rf.fresh_val(callee_sig.result);
                        self.rf.emit(
                            self.cur_b,
                            vec![dst],
                            RawOp::Lir(Op::Call(callee_t, arg_vs)),
                            span,
                        );
                        Ok(Some(dst))
                    }
                }
            }
            M::CallExtern(sym, arg_es) => {
                let sig_id = *self
                    .ctx
                    .externs
                    .get(sym)
                    .ok_or_else(|| vec![format!("unknown extern {sym:?}")])?;
                let mut arg_vs = Vec::with_capacity(arg_es.len());
                for &ae in arg_es {
                    let Some(av) = self.lower_expr(ae, env)? else {
                        return Ok(None);
                    };
                    arg_vs.push(av);
                }
                let sig = self.ctx.sigs[sig_id.index()].clone();
                // v1.2 Wave 3: an `extern "C"` thunk borrows its object
                // arguments; the caller keeps (and later drops) them.
                for (av, want) in arg_vs.iter_mut().zip(&sig.params) {
                    let have = self.rf.vals[av.index()];
                    if want.mode == Mode::Borrowed && have.mode == Mode::Owned && have.rep == want.rep {
                        let bv = self.rf.fresh_val(Val::borrowed(have.rep));
                        self.rf.borrow_owners.insert(bv, *av);
                        self.rf.emit(self.cur_b, vec![bv], RawOp::Lir(Op::Borrow(*av)), span);
                        *av = bv;
                    }
                }
                if sig.status.abort {
                    let ok_v = self.rf.fresh_val(sig.result);
                    let ok_b = self.rf.new_block(vec![ok_v], false);
                    let ab_b = self.current_abort_block(span);
                    self.rf.terminate(
                        self.cur_b,
                        Term::Invoke {
                            callee: Target::Extern(sym.clone()),
                            args: arg_vs,
                            ok: (ok_b, vec![]),
                            abort: (ab_b, vec![]),
                            suspend: None,
                        },
                        span,
                    );
                    self.cur_b = ok_b;
                    Ok(Some(ok_v))
                } else {
                    let dst = self.rf.fresh_val(sig.result);
                    self.rf.emit(
                        self.cur_b,
                        vec![dst],
                        RawOp::Lir(Op::Call(Target::Extern(sym.clone()), arg_vs)),
                        span,
                    );
                    Ok(Some(dst))
                }
            }
            M::Prim(BuiltinOp(name), arg_es) => {
                let mut arg_vs = Vec::with_capacity(arg_es.len());
                for &ae in arg_es {
                    let Some(av) = self.lower_expr(ae, env)? else {
                        return Ok(None);
                    };
                    arg_vs.push(av);
                }
                let first_rep = arg_vs.first().map(|v| self.rf.vals[v.index()].rep);
                let prim = match (name.as_str(), first_rep) {
                    ("add_i64", _) | ("+", Some(Rep::I64)) => ADD_I64,
                    ("sub_i64", _) | ("-", Some(Rep::I64)) => SUB_I64,
                    ("mul_i64", _) | ("*", Some(Rep::I64)) => MUL_I64,
                    ("neg_i64", _) | ("neg", Some(Rep::I64)) => NEG_I64,
                    ("eq_i64", _) | ("==", Some(Rep::I64)) => EQ_I64,
                    ("ne_i64", _) | ("!=", Some(Rep::I64)) => NE_I64,
                    ("lt_i64", _) | ("<", Some(Rep::I64)) => LT_I64,
                    ("le_i64", _) | ("<=", Some(Rep::I64)) => LE_I64,
                    ("gt_i64", _) | (">", Some(Rep::I64)) => GT_I64,
                    ("ge_i64", _) | (">=", Some(Rep::I64)) => GE_I64,
                    ("eq_i32", _) | ("==", Some(Rep::I32)) => EQ_I32,
                    ("add_f64", _) | ("+", Some(Rep::F64)) => ADD_F64,
                    ("sub_f64", _) | ("-", Some(Rep::F64)) => SUB_F64,
                    ("mul_f64", _) | ("*", Some(Rep::F64)) => MUL_F64,
                    ("div_f64", _) | ("/", Some(Rep::F64)) => DIV_F64,
                    ("neg_f64", _) | ("neg", Some(Rep::F64)) => NEG_F64,
                    ("eq_f64", _) | ("==", Some(Rep::F64)) => EQ_F64,
                    ("ne_f64", _) | ("!=", Some(Rep::F64)) => NE_F64,
                    ("lt_f64", _) | ("<", Some(Rep::F64)) => LT_F64,
                    ("le_f64", _) | ("<=", Some(Rep::F64)) => LE_F64,
                    ("gt_f64", _) | (">", Some(Rep::F64)) => GT_F64,
                    ("ge_f64", _) | (">=", Some(Rep::F64)) => GE_F64,
                    ("ieee_eq_f64", _) => IEEE_EQ_F64,
                    ("ieee_ne_f64", _) => IEEE_NE_F64,
                    ("ieee_lt_f64", _) => IEEE_LT_F64,
                    ("ieee_le_f64", _) => IEEE_LE_F64,
                    ("ieee_gt_f64", _) => IEEE_GT_F64,
                    ("ieee_ge_f64", _) => IEEE_GE_F64,
                    ("not", _) => NOT_BOOL,
                    ("tuple", _) => {
                        // Tuple construction helper if encoded via Prim("tuple", args).
                        return self.lower_tuple_construct(res_val, arg_vs, span);
                    }
                    _ => {
                        return Err(vec![format!(
                            "unsupported builtin primitive `{name}` for operand rep {first_rep:?}"
                        )]);
                    }
                };
                let dst = self.rf.fresh_val(res_val);
                self.rf
                    .emit(self.cur_b, vec![dst], RawOp::Lir(Op::Pure(prim, arg_vs)), span);
                Ok(Some(dst))
            }
            M::Construct(ctor_sym, arg_es) => {
                let mut arg_vs = Vec::with_capacity(arg_es.len());
                for &ae in arg_es {
                    let Some(av) = self.lower_expr(ae, env)? else {
                        return Ok(None);
                    };
                    arg_vs.push(av);
                }
                if ctor_sym.2.path.last().map(String::as_str) == Some("Tuple") {
                    return self.lower_tuple_construct(res_val, arg_vs, span);
                }
                let info = self
                    .ctx
                    .ty_env
                    .ctors
                    .get(ctor_sym)
                    .cloned()
                    .ok_or_else(|| vec![format!("unknown constructor {ctor_sym:?}")])?;
                if arg_vs.len() != info.field_map.len() {
                    return Err(vec![format!(
                        "constructor {ctor_sym:?} arity mismatch: got {}, expected {}",
                        arg_vs.len(),
                        info.field_map.len()
                    )]);
                }
                let dst = self.rf.fresh_val(res_val);
                match info.kind {
                    LayoutKind::Runtime(_) => {
                        return Err(vec![format!(
                            "constructor {ctor_sym:?} cannot build a runtime object"
                        )]);
                    }
                    LayoutKind::Dual | LayoutKind::Pod => {
                        self.rf.emit(
                            self.cur_b,
                            vec![dst],
                            RawOp::Lir(Op::Pack(info.layout, arg_vs)),
                            span,
                        );
                    }
                    LayoutKind::Heap => {
                        if arg_vs.is_empty() {
                            self.rf.immortal_vals.insert(dst);
                            self.rf.emit(
                                self.cur_b,
                                vec![dst],
                                RawOp::Lir(Op::AllocTag(info.layout, info.tag, vec![])),
                                span,
                            );
                        } else {
                            let mut kvs: Vec<(u32, V)> = info
                                .field_map
                                .iter()
                                .copied()
                                .zip(arg_vs)
                                .collect();
                            kvs.sort_by_key(|(idx, _)| *idx);
                            self.rf.emit(
                                self.cur_b,
                                vec![dst],
                                RawOp::ConstructHeap {
                                    layout: info.layout,
                                    tag: info.tag,
                                    fields: kvs,
                                },
                                span,
                            );
                        }
                    }
                }
                Ok(Some(dst))
            }
            M::Field(base_e, mir_idx) => {
                let Some(base_v) = self.lower_expr(*base_e, env)? else {
                    return Ok(None);
                };
                let layout = match self.rf.vals[base_v.index()].rep {
                    Rep::Pod(k) | Rep::Ref(k) => k,
                    other => {
                        return Err(vec![format!("Field projection on non-layout {other:?}")]);
                    }
                };
                let lir_idx = self
                    .ctx
                    .ty_env
                    .layout_field_maps
                    .get(&layout)
                    .and_then(|m| m.get(*mir_idx as usize).copied())
                    .unwrap_or(*mir_idx);
                let field_val = self.ctx.ty_env.layouts[layout.index()].fields[lir_idx as usize];
                if field_val.mode == Mode::Owned {
                    let b_v = self.rf.fresh_val(Val::borrowed(field_val.rep));
                    self.rf.borrow_owners.insert(b_v, base_v);
                    self.rf.emit(
                        self.cur_b,
                        vec![b_v],
                        RawOp::Lir(Op::Field(base_v, lir_idx)),
                        span,
                    );
                    let own_v = self.rf.fresh_val(field_val);
                    self.rf
                        .emit(self.cur_b, vec![own_v], RawOp::Lir(Op::Dup(b_v)), span);
                    Ok(Some(own_v))
                } else {
                    let dst = self.rf.fresh_val(field_val);
                    self.rf.emit(
                        self.cur_b,
                        vec![dst],
                        RawOp::Lir(Op::Field(base_v, lir_idx)),
                        span,
                    );
                    Ok(Some(dst))
                }
            }
            M::Match(scrut_e, arms) => {
                // `match rt_op(..) { (a, b, ..) => body }` binds the runtime results
                // directly (no tuple allocation, uniqueness evidence preserved).
                if let [(Pattern::Tuple(pats), body)] = arms.as_slice() {
                    let scrut = &self.ctx.mir.exprs[scrut_e.index()];
                    if let M::Rt(op, rt_args) = &scrut.op {
                        let n = rt_op_spec(*op).map_or(0, |sp| sp.results.len());
                        if n >= 2
                            && n == pats.len()
                            && pats.iter().all(|p| matches!(p, Pattern::Bind(_) | Pattern::Wild))
                        {
                            let (op, rt_args, sty, sspan) = (*op, rt_args.clone(), scrut.ty, scrut.span);
                            let Some(outs) = self.lower_rt_outs(op, &rt_args, sty, sspan, env)? else {
                                return Ok(None);
                            };
                            let mut nenv = env.clone();
                            for (p, v) in pats.iter().zip(outs) {
                                if let Pattern::Bind(l) = p {
                                    nenv.insert(*l, v);
                                }
                            }
                            return self.lower_expr(*body, &nenv);
                        }
                    }
                }
                self.lower_match(*scrut_e, arms, res_val, span, env)
            }
            M::Loop(loop_id, bindings, body) => {
                let mut init_vs = Vec::with_capacity(bindings.len());
                let mut param_vs = Vec::with_capacity(bindings.len());
                for &(_, ie) in bindings {
                    let Some(iv) = self.lower_expr(ie, env)? else {
                        return Ok(None);
                    };
                    init_vs.push(iv);
                    param_vs.push(self.rf.fresh_val(self.rf.vals[iv.index()]));
                }
                let header_b = self.rf.new_block(param_vs.clone(), false);
                let exit_v = self.rf.fresh_val(res_val);
                let exit_b = self.rf.new_block(vec![exit_v], false);
                self.rf
                    .terminate(self.cur_b, Term::Jump((header_b, init_vs)), span);

                self.cur_b = header_b;
                let mut lenv = env.clone();
                for ((l, _), pv) in bindings.iter().zip(param_vs) {
                    lenv.insert(*l, pv);
                }
                self.loop_stack.push((
                    *loop_id,
                    LoopFrame {
                        header: header_b,
                        exit: exit_b,
                        exit_reached: false,
                    },
                ));
                let body_res = self.lower_expr(*body, &lenv)?;
                let (_, mut frame) = self.loop_stack.pop().unwrap();
                if let Some(bv) = body_res {
                    frame.exit_reached = true;
                    self.rf
                        .terminate(self.cur_b, Term::Jump((exit_b, vec![bv])), span);
                }
                if frame.exit_reached {
                    self.cur_b = exit_b;
                    Ok(Some(exit_v))
                } else {
                    Ok(None)
                }
            }
            M::Continue(loop_id, arg_es) => {
                let mut arg_vs = Vec::with_capacity(arg_es.len());
                for &ae in arg_es {
                    let Some(av) = self.lower_expr(ae, env)? else {
                        return Ok(None);
                    };
                    arg_vs.push(av);
                }
                let header = self
                    .loop_stack
                    .iter()
                    .rev()
                    .find(|(id, _)| id == loop_id)
                    .map(|(_, f)| f.header)
                    .ok_or_else(|| vec![format!("invalid continue target {loop_id:?}")])?;
                self.rf
                    .terminate(self.cur_b, Term::Jump((header, arg_vs)), span);
                Ok(None)
            }
            M::Break(loop_id, val_e) => {
                let Some(vv) = self.lower_expr(*val_e, env)? else {
                    return Ok(None);
                };
                let exit = {
                    let Some((_, frame)) = self
                        .loop_stack
                        .iter_mut()
                        .rev()
                        .find(|(id, _)| id == loop_id)
                    else {
                        return Err(vec![format!("invalid break target {loop_id:?}")]);
                    };
                    frame.exit_reached = true;
                    frame.exit
                };
                self.rf
                    .terminate(self.cur_b, Term::Jump((exit, vec![vv])), span);
                Ok(None)
            }
            M::Mask(label, behind, body) => {
                let old_ev = self.ensure_evidence(span);
                let new_ev = self.rf.fresh_val(Val::copy(Rep::Evidence));
                let op = if *behind == 0 {
                    Op::Mask(old_ev, label.clone())
                } else {
                    Op::MaskBehind(old_ev, label.clone(), *behind)
                };
                self.rf.emit(
                    self.cur_b,
                    vec![new_ev],
                    RawOp::Lir(op),
                    span,
                );
                let prev = self.cur_ev.replace(new_ev);
                let r = self.lower_expr(*body, env);
                self.cur_ev = prev;
                r
            }
            M::Reindex(label, map, tail_base, body) => {
                let old_ev = self.ensure_evidence(span);
                let new_ev = self.rf.fresh_val(Val::copy(Rep::Evidence));
                self.rf.emit(
                    self.cur_b,
                    vec![new_ev],
                    RawOp::Lir(Op::Reindex(old_ev, label.clone(), map.clone(), *tail_base)),
                    span,
                );
                let prev = self.cur_ev.replace(new_ev);
                let r = self.lower_expr(*body, env);
                self.cur_ev = prev;
                r
            }
            M::Perform(label, op_sym, key_e, arg_es) => {
                let ev = self.ensure_evidence(span);
                let key = match key_e {
                    Some(k) => match self.lower_expr(*k, env)? {
                        Some(v) => Some(v),
                        None => return Ok(None),
                    },
                    None => None,
                };
                let mut arg_vs = Vec::with_capacity(arg_es.len());
                for &ae in arg_es {
                    let Some(av) = self.lower_expr(ae, env)? else {
                        return Ok(None);
                    };
                    arg_vs.push(av);
                }
                let op_idx = self
                    .ctx
                    .effect_op_indices
                    .get(&label.effect)
                    .and_then(|m| m.get(op_sym).copied())
                    .ok_or_else(|| {
                        vec![format!(
                            "unknown effect op {op_sym:?} for effect {:?}",
                            label.effect
                        )]
                    })?;
                if let Some(ed) = self.ctx.mir.effects.get(&label.effect) {
                    let Some(op_decl) = ed.ops.get(op_idx as usize) else {
                        return Err(vec![format!(
                            "Perform op {op_sym:?} index {op_idx} out of range for effect {:?}",
                            label.effect
                        )]);
                    };
                    if arg_vs.len() != op_decl.params.len() {
                        return Err(vec![format!(
                            "Perform {op_sym:?} argument arity mismatch: got {}, expected {}",
                            arg_vs.len(),
                            op_decl.params.len()
                        )]);
                    }
                    for (ai, (&av, &pt)) in arg_vs.iter().zip(&op_decl.params).enumerate() {
                        let expected = self.ctx.val_of_ty(pt);
                        let got = self.rf.vals[av.index()];
                        if got != expected {
                            return Err(vec![format!(
                                "Perform {op_sym:?} argument {ai} type mismatch: got {got:?}, expected {expected:?}"
                            )]);
                        }
                    }
                    let expected_res = self.ctx.val_of_ty(op_decl.result);
                    if res_val != expected_res {
                        return Err(vec![format!(
                            "Perform {op_sym:?} result type mismatch: got {res_val:?}, expected {expected_res:?}"
                        )]);
                    }
                    // rc2 (Fable H4): in a Tail clause, an abortive operation
                    // ends its path (the clause's other paths end in a tail
                    // `resume`, whose value has another type).
                    if op_decl.abort && self.tail_clause.is_some() {
                        let ok_v = self.rf.fresh_val(res_val);
                        let ok_b = self.rf.new_block(vec![ok_v], true);
                        let ab_b = self.current_abort_block(span);
                        self.rf.terminate(
                            self.cur_b,
                            Term::Perform {
                                evidence: ev,
                                label: label.clone(),
                                key,
                                op_idx,
                                args: arg_vs,
                                result: res_val,
                                ok: (ok_b, vec![]),
                                abort: (ab_b, vec![]),
                            },
                            span,
                        );
                        self.rf.terminate(ok_b, Term::Trap(TrapCode::Internal, span), span);
                        return Ok(None);
                    }
                } else if !arg_vs.is_empty() {
                    return Err(vec![format!(
                        "Perform {op_sym:?} passes {} args for undeclared effect {:?}",
                        arg_vs.len(),
                        label.effect
                    )]);
                }
                let ok_v = self.rf.fresh_val(res_val);
                let ok_b = self.rf.new_block(vec![ok_v], false);
                let ab_b = self.current_abort_block(span);
                self.rf.terminate(
                    self.cur_b,
                    Term::Perform {
                        evidence: ev,
                        label: label.clone(),
                        key,
                        op_idx,
                        args: arg_vs,
                        result: res_val,
                        ok: (ok_b, vec![]),
                        abort: (ab_b, vec![]),
                    },
                    span,
                );
                self.cur_b = ok_b;
                Ok(Some(ok_v))
            }
            M::Resume(k, val_e, st_opt)
                if self.tail_clause.as_ref().is_none_or(|tc| tc.k_local != *k)
                    && env.contains_key(k) =>
            {
                let (k_v, val_e, st_opt) = (env[k], *val_e, *st_opt);
                self.lower_cont_resume(k_v, val_e, st_opt, env, span)
            }
            M::Resume(k, val_e, st_opt) => {
                let Some(tc) = self.tail_clause.as_ref() else {
                    return Err(vec![
                        "E_NATIVE_UNSUPPORTED: resume outside direct Tail clause".into(),
                    ]);
                };
                if *k != tc.k_local {
                    return Err(vec!["E_NATIVE_UNSUPPORTED: resume mismatched continuation".into()]);
                }
                let hid = tc.handler_id;
                let prompt_v = tc.prompt_v;
                let Some(vv) = self.lower_expr(*val_e, env)? else {
                    return Ok(None);
                };
                let sv = match st_opt {
                    Some(se) => match self.lower_expr(*se, env)? {
                        Some(v) => Some(v),
                        None => return Ok(None),
                    },
                    None => None,
                };
                if let Some(st_ty) = self.tail_clause.as_ref().and_then(|tc| tc.refill) {
                    let stale = self.rf.fresh_val(st_ty);
                    self.rf.emit(
                        self.cur_b,
                        vec![stale],
                        RawOp::Lir(Op::PromptTake(hid, prompt_v)),
                        span,
                    );
                }
                let rty = self.ctx.sigs[self.rf.sig.index()].result;
                let res_v = self.rf.fresh_val(rty);
                self.rf.emit(
                    self.cur_b,
                    vec![res_v],
                    RawOp::Lir(Op::PromptResume {
                        handler: hid,
                        prompt: prompt_v,
                        value: vv,
                        state: sv,
                    }),
                    span,
                );
                self.rf.terminate(self.cur_b, Term::Return(res_v), span);
                Ok(None)
            }
            M::Check(c) => {
                if c.proved {
                    let dst = self.rf.fresh_val(Val::copy(Rep::Unit));
                    self.rf.emit(
                        self.cur_b,
                        vec![dst],
                        RawOp::Lir(Op::Const(Literal::Unit)),
                        span,
                    );
                    return Ok(Some(dst));
                }
                let Some(cond_v) = self.lower_expr(c.pred, env)? else {
                    return Ok(None);
                };
                let ok_b = self.rf.new_block(vec![], false);
                let trap_b = self.rf.new_block(vec![], true);
                let code = self.ctx.mir.traps.get(&c.caller).map_or(TrapCode::Contract, |t| t.0);
                self.rf
                    .terminate(trap_b, Term::Trap(code, c.caller), c.caller);
                self.rf.terminate(
                    self.cur_b,
                    Term::Branch(cond_v, (ok_b, vec![]), (trap_b, vec![])),
                    span,
                );
                self.cur_b = ok_b;
                let dst = self.rf.fresh_val(Val::copy(Rep::Unit));
                self.rf.emit(
                    self.cur_b,
                    vec![dst],
                    RawOp::Lir(Op::Const(Literal::Unit)),
                    span,
                );
                Ok(Some(dst))
            }
            M::Handle(h) => self.lower_handle(e, h, res_val, span, env),
        }
    }

    /// A known function `sym` (signature `fs`) used as a value of type `ty`:
    /// its immortal closure with an empty environment, so making it
    /// allocates nothing. A function value has this one representation.
    fn known_fn_value(&mut self, sym: Sym, fs: Sig, ty: T, span: SpanId) -> Result<V, Vec<String>> {
        let want = self.ctx.val_of_ty(ty);
        let cl = match want.rep {
            Rep::Ref(l) => l,
            _ => return Err(vec![format!("function value of type {ty:?} has no closure representation")]),
        };
        let LayoutKind::Runtime(RtObj::Closure(cs)) = self.ctx.ty_env.layouts[cl.index()].kind else {
            return Err(vec![format!("function value of type {ty:?} has no closure representation")]);
        };
        let (env, code) = self.ctx.static_fn_closure(sym.clone(), fs, cl, cs, span)?;
        let dst = self.rf.fresh_val(want);
        self.rf.emit(self.cur_b, vec![dst], RawOp::Lir(Op::MakeClosure { clo: cl, env, code, caps: vec![] }), span);
        self.rf.known_fns.insert(dst, (sym, fs));
        Ok(dst)
    }

    /// Capturing lambda: a fresh single-tag env layout (pointers first) bound
    /// one-to-one to a synthesized thunk `(Borrowed Ref(env), params...) -> ret`,
    /// packaged as the uniform closure value via `Op::MakeClosure`.
    fn lower_capturing_lambda(
        &mut self,
        params: &[Local],
        body: E,
        ty: T,
        free: &BTreeSet<Local>,
        env: &BTreeMap<Local, V>,
        span: SpanId,
    ) -> Result<Option<V>, Vec<String>> {
        let clo_val = self.ctx.val_of_ty(ty);
        let clo = match clo_val.rep {
            Rep::Ref(l) => l,
            _ => return Err(vec![format!("lambda type {ty:?} has no closure representation")]),
        };
        let LayoutKind::Runtime(RtObj::Closure(csig_id)) = self.ctx.ty_env.layouts[clo.index()].kind
        else {
            return Err(vec![format!("lambda type {ty:?} has no closure representation")]);
        };
        let csig = self.ctx.sigs[csig_id.index()].clone();
        let takes_ev = csig.params.len() == params.len() + 1;
        let free: Vec<Local> = free.iter().copied().collect();
        let mut cap_vs = Vec::with_capacity(free.len());
        for l in &free {
            let v = *env
                .get(l)
                .ok_or_else(|| vec![format!("unbound captured local {l:?}")])?;
            let w = self.rf.vals[v.index()];
            match w.rep {
                // (A heap cell has no slot for an erased value.)
                Rep::Evidence | Rep::Prompt | Rep::Token(_) | Rep::Erased => {
                    return Err(vec![format!(
                        "a closure cannot capture {}",
                        written_rep(w.rep)
                    )]);
                }
                Rep::Ref(k)
                    if self.ctx.ty_env.layouts[k.index()].kind
                        == LayoutKind::Runtime(RtObj::Dir) =>
                {
                    return Err(vec![
                        "E_NATIVE_UNSUPPORTED: closure capture of a linear Dir capability".into(),
                    ]);
                }
                _ => {}
            }
            let v = if w.mode == Mode::Borrowed {
                let o = self.rf.fresh_val(Val::owned(w.rep));
                self.rf.emit(self.cur_b, vec![o], RawOp::Lir(Op::Dup(v)), span);
                o
            } else {
                v
            };
            cap_vs.push(v);
        }
        let fvals: Vec<Val> = cap_vs.iter().map(|v| self.rf.vals[v.index()]).collect();
        let (env_l, m2l) = self
            .ctx
            .ty_env
            .build_heap_layout_from_fields(&fvals);
        let mut caps = cap_vs.clone();
        for (mi, &li) in m2l.iter().enumerate() {
            caps[li as usize] = cap_vs[mi];
        }
        let mut tparams = vec![Val::borrowed(Rep::Ref(env_l))];
        tparams.extend(csig.params.iter().copied());
        let mut tsig = Signature::normal(tparams.clone(), csig.result);
        tsig.status = csig.status;
        let tsid = self.ctx.alloc_sig(tsig);
        let sym = self.ctx.synth_sym("closure");

        let mut lrf = RawFun::new(tsid);
        let e_ps: Vec<V> = tparams.iter().map(|&p| lrf.fresh_val(p)).collect();
        let eb = lrf.new_block(e_ps.clone(), false);
        let env_v = e_ps[0];
        let ev_v = if takes_ev { Some(e_ps[1]) } else { None };
        let mut lenv = BTreeMap::new();
        for (i, &pl) in params.iter().enumerate() {
            lenv.insert(pl, e_ps[1 + usize::from(takes_ev) + i]);
        }
        for (mi, l) in free.iter().enumerate() {
            let li = m2l[mi];
            let fv = self.ctx.ty_env.layouts[env_l.index()].fields[li as usize];
            if fv.mode == Mode::Owned {
                let b = lrf.fresh_val(Val::borrowed(fv.rep));
                lrf.borrow_owners.insert(b, env_v);
                lrf.emit(eb, vec![b], RawOp::Lir(Op::Field(env_v, li)), span);
                let o = lrf.fresh_val(fv);
                lrf.emit(eb, vec![o], RawOp::Lir(Op::Dup(b)), span);
                lenv.insert(*l, o);
            } else {
                let c = lrf.fresh_val(fv);
                lrf.emit(eb, vec![c], RawOp::Lir(Op::Field(env_v, li)), span);
                lenv.insert(*l, c);
            }
        }
        let mut lb = FnBuilder {
            ctx: self.ctx,
            rf: &mut lrf,
            cur_b: eb,
            cur_ev: ev_v,
            abort_stack: Vec::new(),
            loop_stack: Vec::new(),
            tail_clause: None, outlined_handle: None,
            errors: Vec::new(),
        };
        if let Some(rv) = lb.lower_expr(body, &lenv)? {
            let end_b = lb.cur_b;
            let bspan = lb.ctx.mir.exprs[body.index()].span;
            lb.rf.terminate(end_b, Term::Return(rv), bspan);
        }
        if !lb.errors.is_empty() {
            return Err(lb.errors);
        }
        let fun = self.ctx.finalize_raw_fun(lrf)?;
        self.ctx.funcs.insert(sym.clone(), fun);

        let dst = self.rf.fresh_val(Val::owned(Rep::Ref(clo)));
        self.rf.emit(
            self.cur_b,
            vec![dst],
            RawOp::Lir(Op::MakeClosure {
                clo,
                env: env_l,
                code: sym,
                caps,
            }),
            span,
        );
        Ok(Some(dst))
    }

    /// Lower `M::Rt(op, args)` (expression type `ty`) to its runtime results,
    /// adapting operands and results between Mir representations and the
    /// runtime spec: `Val` slots box scalars / references and unbox into the
    /// Mir type (scalars via `ValTo*`, references via a checked descriptor).
    fn lower_rt_outs(
        &mut self,
        op: RtOp,
        arg_es: &[E],
        ty: T,
        span: SpanId,
        env: &BTreeMap<Local, V>,
    ) -> Result<Option<Vec<V>>, Vec<String>> {
        let spec = rt_op_spec(op).ok_or_else(|| vec![format!("ill-formed runtime op {op:?}")])?;
        let mut lowered = Vec::with_capacity(arg_es.len());
        for &ae in arg_es {
            let Some(av) = self.lower_expr(ae, env)? else {
                return Ok(None);
            };
            lowered.push(av);
        }
        // Adapt after all operands are evaluated so a borrow never spans
        // the evaluation of a later operand.
        let mut arg_vs = Vec::with_capacity(lowered.len());
        for (i, av) in lowered.into_iter().enumerate() {
            let (t, m) = spec.params[i];
            let want = self.ctx.rt_val(t, m)?;
            arg_vs.push(self.rt_coerce_arg(av, want, span)?);
        }
        let mut outs = Vec::with_capacity(spec.results.len());
        for &(t, m) in &spec.results {
            let w = self.ctx.rt_val(t, m)?;
            outs.push(self.rf.fresh_val(w));
        }
        self.rf
            .emit(self.cur_b, outs.clone(), RawOp::Lir(Op::RtCall(op, arg_vs)), span);
        let wants: Vec<Val> = match outs.len() {
            0 => vec![],
            1 => vec![self.ctx.val_of_ty(ty)],
            n => match &self.ctx.mir.types[ty.index()] {
                Ty::Tuple(ts) if ts.len() == n => ts.iter().map(|t| self.ctx.val_of_ty(*t)).collect(),
                _ => {
                    return Err(vec![format!(
                        "runtime op {op:?} has {n} results but its expression type is not a {n}-tuple"
                    )])
                }
            },
        };
        let mut res = Vec::with_capacity(outs.len());
        for (v, want) in outs.into_iter().zip(wants) {
            res.push(self.rt_coerce_result(v, want, span)?);
        }
        Ok(Some(res))
    }

    /// Adapt an operand to a runtime-op parameter: box into an erased `KtValue`
    /// for `Val` slots, then match the slot's mode (`Borrow` an owned value for
    /// a borrowed slot, `Dup` a borrowed value for an owned one).
    fn rt_coerce_arg(&mut self, v: V, want: Val, span: SpanId) -> Result<V, Vec<String>> {
        let boxed = self.rt_box_arg(v, want, span)?;
        let have = self.rf.vals[boxed.index()];
        if have.rep != want.rep || have.mode == want.mode || want.mode == Mode::Copy {
            return Ok(boxed);
        }
        match (have.mode, want.mode) {
            (Mode::Owned, Mode::Borrowed) => {
                let bv = self.rf.fresh_val(Val::borrowed(have.rep));
                self.rf.borrow_owners.insert(bv, boxed);
                self.rf.emit(self.cur_b, vec![bv], RawOp::Lir(Op::Borrow(boxed)), span);
                Ok(bv)
            }
            (Mode::Borrowed, Mode::Owned) => {
                let ov = self.rf.fresh_val(Val::owned(have.rep));
                self.rf.emit(self.cur_b, vec![ov], RawOp::Lir(Op::Dup(boxed)), span);
                Ok(ov)
            }
            _ => Ok(boxed),
        }
    }

    /// Box an operand into an erased `KtValue` when the runtime slot is `Val`.
    fn rt_box_arg(&mut self, v: V, want: Val, span: SpanId) -> Result<V, Vec<String>> {
        let have = self.rf.vals[v.index()];
        if want.rep != Rep::Erased || have.rep == Rep::Erased {
            return Ok(v);
        }
        let out = self.rf.fresh_val(Val::owned(Rep::Erased));
        let op = match have.rep {
            Rep::I64 => Op::RtCall(RtOp::ValOfI64, vec![v]),
            Rep::F64 => Op::RtCall(RtOp::ValOfF64, vec![v]),
            Rep::Unit => Op::RtCall(RtOp::ValOfUnit, vec![]),
            Rep::Ref(k) if self.ctx.ty_env.layouts[k.index()].kind != LayoutKind::Runtime(RtObj::Dir) => {
                let owned = if have.mode == Mode::Owned {
                    v
                } else {
                    let ov = self.rf.fresh_val(Val::owned(have.rep));
                    self.rf.emit(self.cur_b, vec![ov], RawOp::Lir(Op::Dup(v)), span);
                    ov
                };
                Op::Box(k, owned)
            }
            // A Pod (an unboxed struct) is copied into a heap box.
            Rep::Pod(k) if self.ctx.ty_env.layouts[k.index()].align <= 64 => Op::Box(k, v),
            r => {
                return Err(vec![format!(
                    "E_NATIVE_UNSUPPORTED: {} cannot be passed as an erased runtime value",
                    written_rep(r)
                )])
            }
        };
        self.rf.emit(self.cur_b, vec![out], RawOp::Lir(op), span);
        Ok(out)
    }

    /// Unbox an erased runtime result into the Mir representation `want`
    /// (traps with `TrapCode::Conversion` on a tag or descriptor mismatch).
    fn rt_coerce_result(&mut self, v: V, want: Val, span: SpanId) -> Result<V, Vec<String>> {
        let have = self.rf.vals[v.index()];
        if have.rep != Rep::Erased || want.rep == Rep::Erased {
            return Ok(v);
        }
        match want.rep {
            Rep::I64 | Rep::F64 => {
                let op = if want.rep == Rep::I64 { RtOp::ValToI64 } else { RtOp::ValToF64 };
                // `ValTo*` reads a borrowed value; an owned one is lent for
                // the read and dropped afterwards.
                let arg = if have.mode == Mode::Owned {
                    let bv = self.rf.fresh_val(Val::borrowed(Rep::Erased));
                    self.rf.borrow_owners.insert(bv, v);
                    self.rf.emit(self.cur_b, vec![bv], RawOp::Lir(Op::Borrow(v)), span);
                    bv
                } else {
                    v
                };
                let out = self.rf.fresh_val(Val::copy(want.rep));
                self.rf
                    .emit(self.cur_b, vec![out], RawOp::Lir(Op::RtCall(op, vec![arg])), span);
                Ok(out)
            }
            Rep::Unit => {
                let out = self.rf.fresh_val(Val::copy(Rep::Unit));
                self.rf
                    .emit(self.cur_b, vec![out], RawOp::Lir(Op::Const(Literal::Unit)), span);
                Ok(out)
            }
            Rep::Ref(k) if self.ctx.ty_env.layouts[k.index()].kind != LayoutKind::Runtime(RtObj::Dir) => {
                let ok_g = self.rf.new_block(vec![], false);
                let bad_g = self.rf.new_block(vec![], true);
                self.rf
                    .terminate(bad_g, Term::Trap(TrapCode::Conversion, span), span);
                self.rf.terminate(
                    self.cur_b,
                    Term::GuardDescriptor {
                        value: v,
                        layout: k,
                        matched: (ok_g, vec![]),
                        unmatched: (bad_g, vec![]),
                    },
                    span,
                );
                self.cur_b = ok_g;
                let out = self.rf.fresh_val(Val::owned(Rep::Ref(k)));
                self.rf
                    .emit(self.cur_b, vec![out], RawOp::Lir(Op::Unbox(k, v)), span);
                Ok(out)
            }
            // A boxed Pod: check the box's descriptor, copy the struct out and
            // release the box.
            Rep::Pod(k) if have.mode == Mode::Owned && self.ctx.ty_env.layouts[k.index()].align <= 64 => {
                let ok_g = self.rf.new_block(vec![], false);
                let bad_g = self.rf.new_block(vec![], true);
                self.rf
                    .terminate(bad_g, Term::Trap(TrapCode::Conversion, span), span);
                self.rf.terminate(
                    self.cur_b,
                    Term::GuardDescriptor {
                        value: v,
                        layout: k,
                        matched: (ok_g, vec![]),
                        unmatched: (bad_g, vec![]),
                    },
                    span,
                );
                self.cur_b = ok_g;
                let out = self.rf.fresh_val(Val::copy(Rep::Pod(k)));
                self.rf
                    .emit(self.cur_b, vec![out], RawOp::Lir(Op::Unbox(k, v)), span);
                Ok(out)
            }
            r => Err(vec![format!(
                "E_NATIVE_UNSUPPORTED: an erased runtime value cannot be read as {}",
                written_rep(r)
            )]),
        }
    }

    fn lower_tuple_construct(
        &mut self,
        res_val: Val,
        arg_vs: Vec<V>,
        span: SpanId,
    ) -> Result<Option<V>, Vec<String>> {
        let dst = self.rf.fresh_val(res_val);
        match res_val.rep {
            Rep::Unit => {
                self.rf.emit(
                    self.cur_b,
                    vec![dst],
                    RawOp::Lir(Op::Const(Literal::Unit)),
                    span,
                );
            }
            Rep::Pod(l) => {
                self.rf.emit(
                    self.cur_b,
                    vec![dst],
                    RawOp::Lir(Op::Pack(l, arg_vs)),
                    span,
                );
            }
            Rep::Ref(l) => {
                let fmap = self.ctx.ty_env.layout_field_maps[&l].clone();
                let mut kvs: Vec<(u32, V)> = fmap.into_iter().zip(arg_vs).collect();
                kvs.sort_by_key(|(idx, _)| *idx);
                self.rf.emit(
                    self.cur_b,
                    vec![dst],
                    RawOp::ConstructHeap {
                        layout: l,
                        tag: 0,
                        fields: kvs,
                    },
                    span,
                );
            }
            Rep::Erased => {
                return Err(vec![format!("a tuple cannot hold {}", written_rep(Rep::Erased))]);
            }
            other => {
                return Err(vec![format!("invalid tuple rep {other:?}")]);
            }
        }
        Ok(Some(dst))
    }

    fn lower_match(
        &mut self,
        scrut_e: E,
        arms: &[(Pattern, E)],
        res_val: Val,
        span: SpanId,
        env: &BTreeMap<Local, V>,
    ) -> Result<Option<V>, Vec<String>> {
        let Some(scrut_v) = self.lower_expr(scrut_e, env)? else {
            return Ok(None);
        };
        let srep = self.rf.vals[scrut_v.index()].rep;
        if arms.is_empty() {
            let trap_b = self.rf.new_block(vec![], true);
            self.rf
                .terminate(trap_b, Term::Trap(TrapCode::Explicit, span), span);
            self.rf
                .terminate(self.cur_b, Term::Jump((trap_b, vec![])), span);
            return Ok(None);
        }

        // Single irrefutable arm (Wild, Bind, single-variant Construct, Tuple).
        if arms.len() == 1 {
            let (pat, body) = &arms[0];
            let mut nenv = env.clone();
            self.bind_irrefutable_pattern(pat, scrut_v, span, &mut nenv)?;
            return self.lower_expr(*body, &nenv);
        }

        // Bool 2-way branch.
        if srep == Rep::Bool {
            let mut true_arm: Option<(&Pattern, E)> = None;
            let mut false_arm: Option<(&Pattern, E)> = None;
            for (p, b) in arms {
                match p {
                    Pattern::Lit(Literal::Bool(true)) => {
                        if true_arm.is_none() {
                            true_arm = Some((p, *b));
                        }
                    }
                    Pattern::Lit(Literal::Bool(false)) => {
                        if false_arm.is_none() {
                            false_arm = Some((p, *b));
                        }
                    }
                    Pattern::Wild | Pattern::Bind(_) => {
                        if true_arm.is_none() {
                            true_arm = Some((p, *b));
                        }
                        if false_arm.is_none() {
                            false_arm = Some((p, *b));
                        }
                    }
                    _ => return Err(vec![format!("unsupported bool pattern {p:?}")]),
                }
            }
            let tb = self.rf.new_block(vec![], false);
            let fb = self.rf.new_block(vec![], false);
            self.rf
                .terminate(self.cur_b, Term::Branch(scrut_v, (tb, vec![]), (fb, vec![])), span);

            let merge_v = self.rf.fresh_val(res_val);
            let merge_b = self.rf.new_block(vec![merge_v], false);
            let mut reached = false;

            for (arm_b, arm_opt) in [(tb, true_arm), (fb, false_arm)] {
                self.cur_b = arm_b;
                if let Some((pat, body)) = arm_opt {
                    let mut nenv = env.clone();
                    if let Pattern::Bind(l) = pat {
                        nenv.insert(*l, scrut_v);
                    }
                    if let Some(rv) = self.lower_expr(body, &nenv)? {
                        reached = true;
                        self.rf
                            .terminate(self.cur_b, Term::Jump((merge_b, vec![rv])), span);
                    }
                } else {
                    self.rf.blocks[arm_b.index()].cold = true;
                    self.rf
                        .terminate(arm_b, Term::Trap(TrapCode::Explicit, span), span);
                }
            }
            if reached {
                self.cur_b = merge_b;
                return Ok(Some(merge_v));
            } else {
                return Ok(None);
            }
        }

        // General Switch on ADT constructor tag or scalar literal.
        let mut switch_edges: Vec<(u64, Edge)> = Vec::new();
        let mut arm_work: Vec<(B, &Pattern, E)> = Vec::new();
        let mut default_work: Option<(B, &Pattern, E)> = None;

        for (pat, body) in arms {
            match pat {
                Pattern::Construct(ctor_sym, _) => {
                    let info = self
                        .ctx
                        .ty_env
                        .ctors
                        .get(ctor_sym)
                        .ok_or_else(|| vec![format!("unknown pattern ctor {ctor_sym:?}")])?;
                    let b = self.rf.new_block(vec![], false);
                    switch_edges.push((u64::from(info.tag), (b, vec![])));
                    arm_work.push((b, pat, *body));
                }
                Pattern::Lit(lit) => {
                    let tag = match lit {
                        Literal::I64(n) => *n as u64,
                        Literal::I32(n) => u64::from(*n as u32),
                        Literal::U8(n) => u64::from(*n),
                        Literal::Bool(b) => u64::from(*b),
                        _ => return Err(vec![format!("unsupported switch literal {lit:?}")]),
                    };
                    let b = self.rf.new_block(vec![], false);
                    switch_edges.push((tag, (b, vec![])));
                    arm_work.push((b, pat, *body));
                }
                Pattern::Wild | Pattern::Bind(_) => {
                    if default_work.is_none() {
                        let b = self.rf.new_block(vec![], false);
                        default_work = Some((b, pat, *body));
                    }
                }
                Pattern::Tuple(_) => {
                    return Err(vec!["tuple pattern in multi-arm match unsupported".into()]);
                }
            }
        }

        let def_b = if let Some((b, _, _)) = default_work {
            b
        } else {
            let trap_b = self.rf.new_block(vec![], true);
            self.rf
                .terminate(trap_b, Term::Trap(TrapCode::Explicit, span), span);
            trap_b
        };
        self.rf.terminate(
            self.cur_b,
            Term::Switch(scrut_v, switch_edges, (def_b, vec![])),
            span,
        );

        let merge_v = self.rf.fresh_val(res_val);
        let merge_b = self.rf.new_block(vec![merge_v], false);
        let mut reached = false;

        for (arm_b, pat, body) in arm_work.into_iter().chain(default_work) {
            self.cur_b = arm_b;
            let mut nenv = env.clone();
            self.bind_irrefutable_pattern(pat, scrut_v, span, &mut nenv)?;
            if let Some(rv) = self.lower_expr(body, &nenv)? {
                reached = true;
                self.rf
                    .terminate(self.cur_b, Term::Jump((merge_b, vec![rv])), span);
            }
        }

        if reached {
            self.cur_b = merge_b;
            Ok(Some(merge_v))
        } else {
            Ok(None)
        }
    }

    fn bind_irrefutable_pattern(
        &mut self,
        pat: &Pattern,
        val_v: V,
        span: SpanId,
        env: &mut BTreeMap<Local, V>,
    ) -> Result<(), Vec<String>> {
        match pat {
            Pattern::Wild | Pattern::Lit(_) => Ok(()),
            Pattern::Bind(l) => {
                env.insert(*l, val_v);
                Ok(())
            }
            Pattern::Construct(ctor_sym, subpats) => {
                let info = self
                    .ctx
                    .ty_env
                    .ctors
                    .get(ctor_sym)
                    .cloned()
                    .ok_or_else(|| vec![format!("unknown pattern ctor {ctor_sym:?}")])?;
                for (i, sp) in subpats.iter().enumerate() {
                    if matches!(sp, Pattern::Wild) {
                        continue;
                    }
                    let lir_slot = info.field_map[i];
                    let fval = info.mir_field_vals[i];
                    let extracted = if fval.mode == Mode::Owned {
                        let b_v = self.rf.fresh_val(Val::borrowed(fval.rep));
                        self.rf.borrow_owners.insert(b_v, val_v);
                        self.rf.emit(
                            self.cur_b,
                            vec![b_v],
                            RawOp::Lir(Op::Field(val_v, lir_slot)),
                            span,
                        );
                        if self.rf.vals[val_v.index()].mode == Mode::Borrowed && pattern_binds_within(sp, &self.ctx.inspect_locals) {
                            // v0.3 borrow inference: only inspected, so
                            // the field stays borrowed from the scrutinee.
                            b_v
                        } else {
                            let own_v = self.rf.fresh_val(fval);
                            self.rf
                                .emit(self.cur_b, vec![own_v], RawOp::Lir(Op::Dup(b_v)), span);
                            own_v
                        }
                    } else {
                        let dst = self.rf.fresh_val(fval);
                        self.rf.emit(
                            self.cur_b,
                            vec![dst],
                            RawOp::Lir(Op::Field(val_v, lir_slot)),
                            span,
                        );
                        dst
                    };
                    self.bind_irrefutable_pattern(sp, extracted, span, env)?;
                }
                Ok(())
            }
            Pattern::Tuple(subpats) => {
                let layout = match self.rf.vals[val_v.index()].rep {
                    Rep::Pod(k) | Rep::Ref(k) => k,
                    other => {
                        return Err(vec![format!("tuple pattern on non-layout {other:?}")]);
                    }
                };
                let fmap = self.ctx.ty_env.layout_field_maps[&layout].clone();
                for (i, sp) in subpats.iter().enumerate() {
                    if matches!(sp, Pattern::Wild) {
                        continue;
                    }
                    let lir_slot = fmap[i];
                    let fval = self.ctx.ty_env.layouts[layout.index()].fields[lir_slot as usize];
                    let extracted = if fval.mode == Mode::Owned {
                        let b_v = self.rf.fresh_val(Val::borrowed(fval.rep));
                        self.rf.borrow_owners.insert(b_v, val_v);
                        self.rf.emit(
                            self.cur_b,
                            vec![b_v],
                            RawOp::Lir(Op::Field(val_v, lir_slot)),
                            span,
                        );
                        if self.rf.vals[val_v.index()].mode == Mode::Borrowed && pattern_binds_within(sp, &self.ctx.inspect_locals) {
                            // v0.3 borrow inference: only inspected, so
                            // the field stays borrowed from the scrutinee.
                            b_v
                        } else {
                            let own_v = self.rf.fresh_val(fval);
                            self.rf
                                .emit(self.cur_b, vec![own_v], RawOp::Lir(Op::Dup(b_v)), span);
                            own_v
                        }
                    } else {
                        let dst = self.rf.fresh_val(fval);
                        self.rf.emit(
                            self.cur_b,
                            vec![dst],
                            RawOp::Lir(Op::Field(val_v, lir_slot)),
                            span,
                        );
                        dst
                    };
                    self.bind_irrefutable_pattern(sp, extracted, span, env)?;
                }
                Ok(())
            }
        }
    }

    fn lower_handle(
        &mut self,
        handle_e: E,
        h: &Handler,
        res_val: Val,
        span: SpanId,
        env: &BTreeMap<Local, V>,
    ) -> Result<Option<V>, Vec<String>> {
        let plan = self
            .ctx
            .handler_plans
            .get(&handle_e)
            .cloned()
            .ok_or_else(|| vec!["missing handler analysis plan".into()])?;
        if plan.yields && self.outlined_handle != Some(handle_e) {
            return self.outline_yield_handler(handle_e, res_val, span, env);
        }

        let st_val_opt = h
            .state
            .map(|(_, init_e)| self.ctx.val_of_ty(self.ctx.mir.exprs[init_e.index()].ty));
        let init_st_v = match h.state {
            Some((_, init_e)) => match self.lower_expr(init_e, env)? {
                Some(v) => Some(v),
                None => return Ok(None),
            },
            None => None,
        };

        let hid = HandlerId(self.ctx.handlers.len() as u32);
        let eff_ops = self
            .ctx
            .effect_ops
            .get(&h.label.effect)
            .cloned()
            .unwrap_or_default();
        let n_ops = eff_ops.len().max(h.clauses.len());

        // Reserve HandlerDesc slot before lowering clause functions so PromptTake/PromptResume
        // inside clauses reference the exact HandlerId `hid`!
        self.ctx.handlers.push(HandlerDesc {
            label: h.label.clone(),
            scoped_instance: h.fresh.is_some(),
            clauses: Vec::new(),
            state: st_val_opt,
        });

        // Outer locals read by resuming clauses, which run as their own
        // functions: they ride on the prompt (`StorePromptCaps` after the
        // push, `PromptCap` in the clause, released by `PopPrompt`).
        let clause_caps = self.handler_clause_captures(h, &plan, env)?;
        let clause_cap_vals: Vec<(Local, Val)> = clause_caps
            .iter()
            .map(|&(l, v)| {
                let val = self.rf.vals[v.index()];
                let mode = if matches!(val.rep, Rep::Ref(_) | Rep::Erased) {
                    Mode::Owned
                } else {
                    Mode::Copy
                };
                (l, Val { mode, ..val })
            })
            .collect();

        // Build clause functions indexed by canonical `op_idx`.
        let mut clause_syms_by_idx: Vec<Option<Sym>> = vec![None; n_ops];
        let mut never_clauses: Vec<(u32, &Clause, Option<Layout>, Vec<u32>, bool)> = Vec::new();
        let mut yield_clauses: Vec<(u32, bool, &Clause, Vec<Val>, Val)> = Vec::new();
        let eff_decl = self.ctx.mir.effects.get(&h.label.effect);

        for (clause, cplan) in h.clauses.iter().zip(&plan.clauses) {
            let op_idx = cplan.op_idx();
            let (op_arg_vals, op_ret_val) = if let Some(ed) = eff_decl {
                let od = ed.ops.get(op_idx as usize).ok_or_else(|| {
                    vec![format!(
                        "handler clause {:?} op_idx {op_idx} out of range for effect {:?}",
                        clause.op, h.label.effect
                    )]
                })?;
                (
                    od.params
                        .iter()
                        .map(|t| self.ctx.val_of_ty(*t))
                        .collect::<Vec<_>>(),
                    self.ctx.val_of_ty(od.result),
                )
            } else {
                (vec![], Val::copy(Rep::Unit))
            };
            if clause.args.len() != op_arg_vals.len() {
                return Err(vec![format!(
                    "handler clause {:?} binding arity mismatch: got {}, expected {}",
                    clause.op,
                    clause.args.len(),
                    op_arg_vals.len()
                )]);
            }

            match cplan {
                ClausePlan::Yield { multi, .. } => {
                    let csym = self.lower_yield_stub(op_idx, &op_arg_vals, op_ret_val, span)?;
                    clause_syms_by_idx[op_idx as usize] = Some(csym);
                    yield_clauses.push((op_idx, *multi, clause, op_arg_vals, op_ret_val));
                }
                ClausePlan::Tail { effectful, .. } => {
                    let csym = self.lower_tail_clause_fn(
                        hid,
                        &h.label,
                        *effectful,
                        h.state.map(|(l, _)| l),
                        st_val_opt,
                        clause,
                        &op_arg_vals,
                        op_ret_val,
                        &clause_cap_vals,
                        span,
                    )?;
                    clause_syms_by_idx[op_idx as usize] = Some(csym);
                }
                ClausePlan::LocalOnceTape {
                    prelude,
                    resume_val,
                    resume_state,
                    result_local,
                    postlude,
                    cap_locals,
                    ..
                } => {
                    let csym = self.lower_local_once_clause_fn(
                        hid,
                        h.state.map(|(l, _)| l),
                        st_val_opt,
                        clause,
                        &op_arg_vals,
                        op_ret_val,
                        res_val,
                        prelude,
                        *resume_val,
                        *resume_state,
                        *result_local,
                        *postlude,
                        cap_locals,
                        &clause_cap_vals,
                        span,
                    )?;
                    clause_syms_by_idx[op_idx as usize] = Some(csym);
                }
                ClausePlan::Never {
                    packet_layout,
                    packet_field_map,
                    early,
                    ..
                } => {
                    let csym = if *early {
                        self.lower_early_never_clause_fn(
                            hid,
                            op_idx,
                            clause,
                            &op_arg_vals,
                            op_ret_val,
                            *packet_layout,
                            &clause_cap_vals,
                            h.state.map(|(l, _)| l).zip(st_val_opt),
                            span,
                        )?
                    } else {
                        self.lower_never_clause_stub(
                            op_idx,
                            &op_arg_vals,
                            op_ret_val,
                            *packet_layout,
                            packet_field_map,
                            span,
                        )?
                    };
                    clause_syms_by_idx[op_idx as usize] = Some(csym);
                    never_clauses.push((
                        op_idx,
                        clause,
                        *packet_layout,
                        packet_field_map.clone(),
                        *early,
                    ));
                }
            }
        }

        let clause_syms: Vec<Sym> = clause_syms_by_idx
            .into_iter()
            .enumerate()
            .map(|(idx, opt)| {
                opt.ok_or_else(|| vec![format!("missing handler clause for op index {idx}")])
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.ctx.handlers[hid.index()].clauses = clause_syms;

        // Emit stack prompt + PushPrompt, preserving exact outer evidence for clauses/ret/finally.
        let prev_ev = self.cur_ev;
        let outer_ev = self.ensure_evidence(span);
        let prompt_v = self.rf.fresh_val(Val::copy(Rep::Prompt));
        self.rf.emit(
            self.cur_b,
            vec![prompt_v],
            RawOp::Lir(Op::Call(Target::Prim(NEW_PROMPT), vec![])),
            span,
        );
        self.rf.emit(
            self.cur_b,
            vec![],
            RawOp::Lir(Op::PushPrompt {
                prompt: prompt_v,
                handler: hid,
                outer_evidence: outer_ev,
                state: init_st_v,
            }),
            span,
        );
        self.store_clause_captures(hid, prompt_v, &clause_caps, span);
        let mut body_env = env.clone();
        if let Some(key) = h.fresh {
            let key_v = self.rf.fresh_val(Val::copy(Rep::I64));
            self.rf.emit(self.cur_b, vec![key_v], RawOp::Lir(Op::PromptKey(prompt_v)), span);
            body_env.insert(key, key_v);
        }

        // Optional finally arming.
        let mut fin_can_abort = false;
        if let Some(fin_e) = h.finally {
            let mir = self.ctx.mir;
            // The handler state is read from the prompt when the finalizer
            // runs (it sees the state as it is then), never captured here.
            let mut bound: BTreeSet<Local> = h.state.map(|(l, _)| l).into_iter().collect();
            let mut free = BTreeSet::new();
            collect_free_locals(mir, fin_e, &mut bound, &mut free);
            let cap_locals: Vec<Local> = free.into_iter().collect();
            let reads_state = h.state.is_some_and(|(l, _)| mentions_local(mir, fin_e, l));
            let effectful = is_strictly_pure_expr(mir, fin_e, &self.ctx.effectful_defs).is_err();
            let via_prompt = reads_state || effectful;
            fin_can_abort = effectful;
            let mut cap_vs = Vec::with_capacity(cap_locals.len() + 2);
            if via_prompt {
                cap_vs.push(outer_ev);
                cap_vs.push(prompt_v);
            }
            let mut cap_vals = Vec::with_capacity(cap_locals.len());
            for &cl in &cap_locals {
                let cv = *env.get(&cl).ok_or_else(|| {
                    vec![format!("finalizer capture {cl:?} is not in scope")]
                })?;
                cap_vs.push(cv);
                cap_vals.push(self.rf.vals[cv.index()]);
            }
            let via = via_prompt.then(|| FinallyVia {
                handler: hid,
                label: h.label.clone(),
                state: h.state.map(|(l, _)| l).zip(st_val_opt),
                effectful,
            });
            let fin_sym = self.lower_finally_fn(fin_e, &cap_locals, &cap_vals, via, span)?;
            self.rf.emit(
                self.cur_b,
                vec![],
                RawOp::Lir(Op::ArmFinally(prompt_v, fin_sym, cap_vs)),
                span,
            );
        }

        // Lower body with abort_target pointing to `abort_b`.
        let abort_b = self.rf.new_block(vec![], false);
        let merge_v = self.rf.fresh_val(res_val);
        let merge_b = self.rf.new_block(vec![merge_v], false);
        let mut merge_reached = false;
        // Claimed-continuation clause arms: (block, clause, params, k, state).
        let mut yield_arms: Vec<(B, &Clause, Vec<V>, V, Option<V>)> = Vec::new();

        self.abort_stack.push(abort_b);
        let body_res = self.lower_expr(h.body, &body_env)?;
        self.abort_stack.pop();

        // Check if `abort_b` actually has any predecessor in `self.rf`!
        let abort_used = self.rf.blocks.iter().any(|blk| {
            blk.end
                .as_ref()
                .is_some_and(|(t, _)| lir_term_edges(t).iter().any(|e| e.0 == abort_b))
        });

        // 1. Normal return path (runs under saved outer_ev, never body's inner evidence).
        self.cur_ev = Some(outer_ev);
        if let Some(body_v) = body_res {
            if h.finally.is_some() {
                self.rf
                    .emit(self.cur_b, vec![], RawOp::Lir(Op::RunFinally(prompt_v)), span);
                if fin_can_abort {
                    // An abort performed by the finalizer (reference §3.1)
                    // leaves the handler: claim nothing (the finalizer runs
                    // outside its own handler), pop, and send it outwards.
                    self.continue_after_finally_abort(prompt_v, span);
                }
            }
            let mut renv = env.clone();
            renv.insert(h.ret.0, body_v);
            if let Some((st_l, _)) = h.state {
                if mentions_local(self.ctx.mir, h.ret.1, st_l) {
                    let st_v = self.rf.fresh_val(st_val_opt.unwrap());
                    self.rf.emit(
                        self.cur_b,
                        vec![st_v],
                        RawOp::Lir(Op::PromptTake(hid, prompt_v)),
                        span,
                    );
                    renv.insert(st_l, st_v);
                }
            }
            if !plan.has_tape_clauses {
                self.rf
                    .emit(self.cur_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
                if let Some(rv) = self.lower_expr(h.ret.1, &renv)? {
                    merge_reached = true;
                    self.rf
                        .terminate(self.cur_b, Term::Jump((merge_b, vec![rv])), span);
                }
            } else {
                // Keep prompt active through return expr so we can run TapeFold before PopPrompt.
                let ret_ab = self.rf.new_block(vec![], false);
                self.abort_stack.push(ret_ab);
                let saved_ev = self.cur_ev;
                self.mask_own_label_while_active(h, h.ret.1, outer_ev, span);
                let rv_opt = self.lower_expr(h.ret.1, &renv)?;
                self.cur_ev = saved_ev;
                self.abort_stack.pop();
                if let Some(rv) = rv_opt {
                    let folded = self.rf.fresh_val(res_val);
                    self.rf.emit(
                        self.cur_b,
                        vec![folded],
                        RawOp::Lir(Op::TapeFold {
                            prompt: prompt_v,
                            value: rv,
                        }),
                        span,
                    );
                    self.rf
                        .emit(self.cur_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
                    merge_reached = true;
                    self.rf
                        .terminate(self.cur_b, Term::Jump((merge_b, vec![folded])), span);
                }
                // Wire `ret_ab` if reached (pop prompt & propagate outer abort).
                self.wire_active_prompt_abort(ret_ab, prompt_v, span);
            }
        }

        // 2. Abort path (ClaimAbort -> matched Never clause + TapeFold, or unmatched -> PopPrompt).
        self.cur_ev = Some(outer_ev);
        if abort_used {
            // The handler's own `finally` runs when the handler is left: on
            // an abort it does not catch, before the abort continues
            // outwards; on one it catches, after the catching clause (as in
            // the evaluator: the clause's exit), never before it.
            self.cur_b = abort_b;
            let has_fin = h.finally.is_some();
            let op_v = self.rf.fresh_val(Val::copy(Rep::I32));
            let pkt_v = self.rf.fresh_val(Val::owned(Rep::Erased));
            let matched_b = self.rf.new_block(vec![op_v, pkt_v], false);
            let unmatched_b = self.rf.new_block(vec![], false);
            // v0.3: a yield aimed at this handler reaches its abort block
            // first (the emitter jumps there from the yield site once the
            // handler is suspended into the continuation); only an abort
            // goes on to `ClaimAbort`.
            let claim_abort_b = if yield_clauses.is_empty() {
                abort_b
            } else {
                let cab = self.rf.new_block(vec![], false);
                let mut arms = Vec::with_capacity(yield_clauses.len());
                for (op_idx, multi, clause, op_arg_vals, op_ret_val) in &yield_clauses {
                    let mut ps: Vec<V> = op_arg_vals
                        .iter()
                        .map(|v| {
                            let mode = if matches!(v.rep, Rep::Ref(_) | Rep::Erased) {
                                Mode::Owned
                            } else {
                                Mode::Copy
                            };
                            self.rf.fresh_val(Val { mode, rep: v.rep })
                        })
                        .collect();
                    let kval = self.ctx.closure_val_for(Signature {
                        params: vec![Val::copy(Rep::Evidence), *op_ret_val],
                        result: res_val,
                        status: Status::ABORT,
                        ..Signature::normal(vec![], res_val)
                    });
                    let k_v = self.rf.fresh_val(kval);
                    ps.push(k_v);
                    let st_p = st_val_opt.map(|sv| self.rf.fresh_val(sv));
                    ps.extend(st_p);
                    let arm_b = self.rf.new_block(ps.clone(), false);
                    arms.push((*op_idx, *multi, (arm_b, vec![])));
                    yield_arms.push((arm_b, *clause, ps, k_v, st_p));
                }
                self.rf.terminate(
                    abort_b,
                    Term::ClaimYield {
                        prompt: prompt_v,
                        arms,
                        unmatched: (cab, vec![]),
                    },
                    span,
                );
                cab
            };
            self.rf.terminate(
                claim_abort_b,
                Term::ClaimAbort {
                    prompt: prompt_v,
                    matched: (matched_b, vec![]),
                    unmatched: (unmatched_b, vec![]),
                },
                span,
            );

            // Unmatched abort path: own finally, pop prompt (which auto-frees tape & state!) and propagate/trap.
            self.cur_b = unmatched_b;
            if has_fin {
                self.rf
                    .emit(unmatched_b, vec![], RawOp::Lir(Op::RunFinally(prompt_v)), span);
            }
            let fn_can_abort = self.ctx.sigs[self.rf.sig.index()].status.abort;
            if !self.abort_stack.is_empty() {
                let outer_ab = *self.abort_stack.last().unwrap();
                self.rf
                    .emit(unmatched_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
                self.rf
                    .terminate(unmatched_b, Term::Jump((outer_ab, vec![])), span);
            } else if fn_can_abort {
                self.rf
                    .emit(unmatched_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
                self.rf.terminate(unmatched_b, Term::Propagate, span);
            } else {
                self.rf
                    .emit(unmatched_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
                self.rf.blocks[unmatched_b.index()].cold = true;
                self.rf
                    .terminate(unmatched_b, Term::Trap(TrapCode::Explicit, span), span);
            }

            // Matched abort path: dispatch op_v to Never clauses (and fold tape!).
            self.cur_b = matched_b;
            if never_clauses.is_empty() {
                self.rf.blocks[matched_b.index()].cold = true;
                self.rf
                    .terminate(matched_b, Term::Trap(TrapCode::Explicit, span), span);
            } else {
                let trap_b = self.rf.new_block(vec![], true);
                self.rf
                    .terminate(trap_b, Term::Trap(TrapCode::Explicit, span), span);
                let mut sw_arms = Vec::with_capacity(never_clauses.len());
                let mut arm_bs = Vec::with_capacity(never_clauses.len());
                for &(op_idx, _, _, _, _) in &never_clauses {
                    let ab = self.rf.new_block(vec![], false);
                    sw_arms.push((u64::from(op_idx), (ab, vec![])));
                    arm_bs.push(ab);
                }
                self.rf.terminate(
                    matched_b,
                    Term::Switch(op_v, sw_arms, (trap_b, vec![])),
                    span,
                );

                for ((_, clause, pkt_layout, pkt_fmap, early), arm_b) in
                    never_clauses.into_iter().zip(arm_bs)
                {
                    self.cur_b = arm_b;
                    let mut cenv = env.clone();
                    // An early clause already ran: its packet holds the answer.
                    let mut early_av: Option<V> = None;
                    // Unbox abort arguments if present (using verified GuardDescriptor + Unbox).
                    if let Some(playout) = pkt_layout {
                        let ok_g = self.rf.new_block(vec![], false);
                        let bad_g = self.rf.new_block(vec![], true);
                        self.rf
                            .terminate(bad_g, Term::Trap(TrapCode::Explicit, span), span);
                        self.rf.terminate(
                            self.cur_b,
                            Term::GuardDescriptor {
                                value: pkt_v,
                                layout: playout,
                                matched: (ok_g, vec![]),
                                unmatched: (bad_g, vec![]),
                            },
                            span,
                        );
                        self.cur_b = ok_g;
                        let cell_v = self.rf.fresh_val(Val::owned(Rep::Ref(playout)));
                        self.rf.emit(
                            self.cur_b,
                            vec![cell_v],
                            RawOp::Lir(Op::Unbox(playout, pkt_v)),
                            span,
                        );
                        let slots: Vec<(Option<Local>, u32)> = if early {
                            vec![(None, 0)]
                        } else {
                            clause.args.iter().map(|&a| Some(a)).zip(pkt_fmap.iter().copied()).collect()
                        };
                        for (arg_l, lir_slot) in slots {
                            if lir_slot == NEVER_ARG_ERASED {
                                continue;
                            }
                            let fval =
                                self.ctx.ty_env.layouts[playout.index()].fields[lir_slot as usize];
                            let av = if fval.mode == Mode::Owned {
                                let bv = self.rf.fresh_val(Val::borrowed(fval.rep));
                                self.rf.borrow_owners.insert(bv, cell_v);
                                self.rf.emit(
                                    self.cur_b,
                                    vec![bv],
                                    RawOp::Lir(Op::Field(cell_v, lir_slot)),
                                    span,
                                );
                                let ov = self.rf.fresh_val(fval);
                                self.rf.emit(
                                    self.cur_b,
                                    vec![ov],
                                    RawOp::Lir(Op::Dup(bv)),
                                    span,
                                );
                                ov
                            } else {
                                let dv = self.rf.fresh_val(fval);
                                self.rf.emit(
                                    self.cur_b,
                                    vec![dv],
                                    RawOp::Lir(Op::Field(cell_v, lir_slot)),
                                    span,
                                );
                                dv
                            };
                            match arg_l {
                                Some(l) => {
                                    cenv.insert(l, av);
                                }
                                None => early_av = Some(av),
                            }
                        }
                    }
                    if early && early_av.is_none() {
                        let uv = self.rf.fresh_val(Val::copy(Rep::Unit));
                        self.rf
                            .emit(self.cur_b, vec![uv], RawOp::Lir(Op::Const(Literal::Unit)), span);
                        early_av = Some(uv);
                    }

                    // A late clause reads the handler state as it stands
                    // after the inner finalizers. It peeks (take and put
                    // straight back, keeping a reference): with no `resume`
                    // its own writes are local to the clause, and the slot
                    // keeps the committed state for the handler's own
                    // `finally` (`PopPrompt` releases it). An early clause
                    // already peeked at the perform site and is not
                    // re-run here, so it takes nothing.
                    if let Some((st_l, _)) = h.state.filter(|_| !early) {
                        if mentions_local(self.ctx.mir, clause.body, st_l) {
                            let st_v = self.rf.fresh_val(st_val_opt.unwrap());
                            self.rf.emit(
                                self.cur_b,
                                vec![st_v],
                                RawOp::Lir(Op::PromptTake(hid, prompt_v)),
                                span,
                            );
                            let unit_v = self.rf.fresh_val(Val::copy(Rep::Unit));
                            self.rf.emit(
                                self.cur_b,
                                vec![unit_v],
                                RawOp::Lir(Op::Const(Literal::Unit)),
                                span,
                            );
                            let echo = self.rf.fresh_val(Val::copy(Rep::Unit));
                            self.rf.emit(
                                self.cur_b,
                                vec![echo],
                                RawOp::Lir(Op::PromptResume {
                                    handler: hid,
                                    prompt: prompt_v,
                                    value: unit_v,
                                    state: Some(st_v),
                                }),
                                span,
                            );
                            cenv.insert(st_l, st_v);
                        }
                    }

                    if let Some(av) = early_av {
                        // The clause already ran at the perform site.
                        self.run_own_finally_after_clause(has_fin, fin_can_abort, prompt_v, span);
                        let answer = if plan.has_tape_clauses {
                            let folded = self.rf.fresh_val(res_val);
                            self.rf.emit(
                                self.cur_b,
                                vec![folded],
                                RawOp::Lir(Op::TapeFold {
                                    prompt: prompt_v,
                                    value: av,
                                }),
                                span,
                            );
                            folded
                        } else {
                            av
                        };
                        self.rf
                            .emit(self.cur_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
                        merge_reached = true;
                        self.rf
                            .terminate(self.cur_b, Term::Jump((merge_b, vec![answer])), span);
                    } else if !plan.has_tape_clauses && !has_fin {
                        self.rf
                            .emit(self.cur_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
                        if let Some(av) = self.lower_expr(clause.body, &cenv)? {
                            merge_reached = true;
                            self.rf
                                .terminate(self.cur_b, Term::Jump((merge_b, vec![av])), span);
                        }
                    } else if !plan.has_tape_clauses {
                        // The clause runs with the prompt still pushed (its own
                        // label masked) so the finally runs at its exit, also
                        // when the clause itself aborts outwards.
                        let cl_ab = self.rf.new_block(vec![], false);
                        self.abort_stack.push(cl_ab);
                        let saved_ev = self.cur_ev;
                        self.mask_own_label_while_active(h, clause.body, outer_ev, span);
                        let av_opt = self.lower_expr(clause.body, &cenv)?;
                        self.cur_ev = saved_ev;
                        self.abort_stack.pop();
                        if let Some(av) = av_opt {
                            self.run_own_finally_after_clause(true, fin_can_abort, prompt_v, span);
                            self.rf
                                .emit(self.cur_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
                            merge_reached = true;
                            self.rf
                                .terminate(self.cur_b, Term::Jump((merge_b, vec![av])), span);
                        }
                        self.wire_active_prompt_abort_fin(cl_ab, prompt_v, true, span);
                    } else {
                        // ASTRA `41` WITNESS: fold accumulated prompt tape over same-prompt abort answer!
                        let cl_ab = self.rf.new_block(vec![], false);
                        self.abort_stack.push(cl_ab);
                        let saved_ev = self.cur_ev;
                        self.mask_own_label_while_active(h, clause.body, outer_ev, span);
                        let av_opt = self.lower_expr(clause.body, &cenv)?;
                        self.cur_ev = saved_ev;
                        self.abort_stack.pop();
                        if let Some(av) = av_opt {
                            self.run_own_finally_after_clause(has_fin, fin_can_abort, prompt_v, span);
                            let folded = self.rf.fresh_val(res_val);
                            self.rf.emit(
                                self.cur_b,
                                vec![folded],
                                RawOp::Lir(Op::TapeFold {
                                    prompt: prompt_v,
                                    value: av,
                                }),
                                span,
                            );
                            self.rf.emit(
                                self.cur_b,
                                vec![],
                                RawOp::Lir(Op::PopPrompt(prompt_v)),
                                span,
                            );
                            merge_reached = true;
                            self.rf.terminate(
                                self.cur_b,
                                Term::Jump((merge_b, vec![folded])),
                                span,
                            );
                        }
                        self.wire_active_prompt_abort_fin(cl_ab, prompt_v, has_fin, span);
                    }
                }
            }
        }

        // 3. Claimed continuations (v0.3): the clause runs here, outside the
        // handler (now suspended in `k`'s head frame); when it ends, on any
        // path but a trap, `k` is unwound unless it was resumed or may be
        // resumed again (`kt_cont_clause_end`).
        for (arm_b, clause, ps, k_v, st_p) in yield_arms {
            self.cur_b = arm_b;
            self.cur_ev = Some(outer_ev);
            let mut cenv = env.clone();
            for (a, v) in clause.args.iter().zip(&ps) {
                cenv.insert(*a, *v);
            }
            if let Some(kl) = clause.k {
                cenv.insert(kl, k_v);
            }
            if let (Some((st_l, _)), Some(sv)) = (h.state, st_p) {
                cenv.insert(st_l, sv);
            }
            let cl_ab = self.rf.new_block(vec![], false);
            self.abort_stack.push(cl_ab);
            let av_opt = self.lower_expr(clause.body, &cenv)?;
            self.abort_stack.pop();
            let fn_can_abort = self.ctx.sigs[self.rf.sig.index()].status.abort;
            let make_abort_edge = |rf: &mut RawFun| -> Edge {
                if let Some(&outer_ab) = self.abort_stack.last() {
                    (outer_ab, vec![])
                } else if fn_can_abort {
                    let prop_b = rf.new_block(vec![], false);
                    rf.terminate(prop_b, Term::Propagate, span);
                    (prop_b, vec![])
                } else {
                    let trap_b = rf.new_block(vec![], true);
                    rf.terminate(trap_b, Term::Trap(TrapCode::Explicit, span), span);
                    (trap_b, vec![])
                }
            };
            if let Some(mut av) = av_opt {
                if self.rf.vals[av.index()].mode == Mode::Borrowed {
                    let dup = self
                        .rf
                        .fresh_val(Val::owned(self.rf.vals[av.index()].rep));
                    self.rf
                        .emit(self.cur_b, vec![dup], RawOp::Lir(Op::Dup(av)), span);
                    av = dup;
                }
                let ab_edge = make_abort_edge(&mut self.rf);
                self.rf.terminate(
                    self.cur_b,
                    Term::ContClauseEnd {
                        k: k_v,
                        ev: outer_ev,
                        answer: Some(av),
                        result: res_val,
                        ok: (merge_b, vec![]),
                        abort: ab_edge,
                    },
                    span,
                );
            }
            self.cur_b = cl_ab;
            let ab_edge = make_abort_edge(&mut self.rf);
            merge_reached = true;
            self.rf.terminate(
                cl_ab,
                Term::ContClauseEnd {
                    k: k_v,
                    ev: outer_ev,
                    answer: None,
                    result: res_val,
                    ok: (merge_b, vec![]),
                    abort: ab_edge,
                },
                span,
            );
        }

        self.cur_ev = prev_ev.or(Some(outer_ev));
        if merge_reached {
            self.cur_b = merge_b;
            Ok(Some(merge_v))
        } else {
            Ok(None)
        }
    }

    #[allow(clippy::too_many_arguments)]
    /// Code that runs while this handler's prompt is still on the stack but
    /// semantically outside the handler (a return or abort clause before the
    /// tape fold) performs under evidence that skips the handler itself.
    fn mask_own_label_while_active(&mut self, h: &Handler, e: E, outer_ev: V, span: SpanId) {
        if is_strictly_pure_expr(self.ctx.mir, e, &self.ctx.effectful_defs).is_ok() {
            return;
        }
        let masked = self.rf.fresh_val(Val::copy(Rep::Evidence));
        self.rf.emit(
            self.cur_b,
            vec![masked],
            RawOp::Lir(Op::Mask(outer_ev, h.label.clone())),
            span,
        );
        self.cur_ev = Some(masked);
    }

    /// After a normal-path `RunFinally` whose finalizer may abort: continue
    /// in a fresh block when no abort is pending; otherwise pop the prompt
    /// and propagate the finalizer's abort to the enclosing abort target.
    fn continue_after_finally_abort(&mut self, prompt_v: V, span: SpanId) {
        let op_v = self.rf.fresh_val(Val::copy(Rep::I32));
        let pkt_v = self.rf.fresh_val(Val::owned(Rep::Erased));
        let ok_b = self.rf.new_block(vec![op_v, pkt_v], false);
        let unmatched_b = self.rf.new_block(vec![], true);
        self.rf.terminate(
            self.cur_b,
            Term::ClaimAbort {
                prompt: prompt_v,
                matched: (ok_b, vec![]),
                unmatched: (unmatched_b, vec![]),
            },
            span,
        );
        self.cur_b = unmatched_b;
        self.rf
            .emit(unmatched_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
        let fn_can_abort = self.ctx.sigs[self.rf.sig.index()].status.abort;
        if let Some(&outer_ab) = self.abort_stack.last() {
            self.rf
                .terminate(unmatched_b, Term::Jump((outer_ab, vec![])), span);
        } else if fn_can_abort {
            self.rf.terminate(unmatched_b, Term::Propagate, span);
        } else {
            self.rf
                .terminate(unmatched_b, Term::Trap(TrapCode::Explicit, span), span);
        }
        self.cur_b = ok_b;
        self.rf.emit(ok_b, vec![], RawOp::Lir(Op::Drop(pkt_v)), span);
    }

    /// The handler's own `finally` at the exit of the clause that caught an
    /// abort (the prompt is still pushed). A finalizer that may abort sends
    /// its abort outwards.
    fn run_own_finally_after_clause(&mut self, has_fin: bool, fin_can_abort: bool, prompt_v: V, span: SpanId) {
        if !has_fin {
            return;
        }
        self.rf
            .emit(self.cur_b, vec![], RawOp::Lir(Op::RunFinally(prompt_v)), span);
        if fin_can_abort {
            self.continue_after_finally_abort(prompt_v, span);
        }
    }

    fn wire_active_prompt_abort(&mut self, ab: B, prompt_v: V, span: SpanId) {
        self.wire_active_prompt_abort_fin(ab, prompt_v, false, span);
    }

    /// Wire the abort exit `ab` of code running under the still-active
    /// `prompt`: the abort is claimed against the prompt (it cannot target
    /// it, so a match is a cold trap); otherwise the prompt's own `finally`
    /// runs (when `run_fin`: it is still armed), the prompt is popped and
    /// the abort continues outwards.
    fn wire_active_prompt_abort_fin(&mut self, ab: B, prompt_v: V, run_fin: bool, span: SpanId) {
        let used = self.rf.blocks.iter().any(|blk| {
            blk.end
                .as_ref()
                .is_some_and(|(t, _)| lir_term_edges(t).iter().any(|e| e.0 == ab))
        });
        if !used {
            return;
        }
        let op_v = self.rf.fresh_val(Val::copy(Rep::I32));
        let pkt_v = self.rf.fresh_val(Val::owned(Rep::Erased));
        let matched_b = self.rf.new_block(vec![op_v, pkt_v], true);
        self.rf
            .terminate(matched_b, Term::Trap(TrapCode::Explicit, span), span);
        let unmatched_b = self.rf.new_block(vec![], false);
        self.rf.terminate(
            ab,
            Term::ClaimAbort {
                prompt: prompt_v,
                matched: (matched_b, vec![]),
                unmatched: (unmatched_b, vec![]),
            },
            span,
        );
        self.cur_b = unmatched_b;
        if run_fin {
            self.rf
                .emit(unmatched_b, vec![], RawOp::Lir(Op::RunFinally(prompt_v)), span);
        }
        self.rf
            .emit(unmatched_b, vec![], RawOp::Lir(Op::PopPrompt(prompt_v)), span);
        let outer_ab = self.current_abort_block(span);
        self.rf
            .terminate(unmatched_b, Term::Jump((outer_ab, vec![])), span);
    }

    #[allow(clippy::too_many_arguments)]
    /// Outer locals that the handler's resuming (`Tail` / `LocalOnceTape`)
    /// clauses read, in a fixed order, with their values in `env`. Never
    /// clauses run in the handler's own function and read `env` directly.
    fn handler_clause_captures(
        &mut self,
        h: &Handler,
        plan: &HandlerPlan,
        env: &BTreeMap<Local, V>,
    ) -> Result<Vec<(Local, V)>, Vec<String>> {
        let mir = self.ctx.mir;
        let mut free = BTreeSet::new();
        for (clause, cplan) in h.clauses.iter().zip(&plan.clauses) {
            // Late `Never` and captured-continuation clauses run inline at
            // the handler site, where the locals are still in scope.
            if matches!(cplan, ClausePlan::Never { early: false, .. } | ClausePlan::Yield { .. }) {
                continue;
            }
            let mut bound: BTreeSet<Local> = clause.args.iter().copied().collect();
            bound.extend(clause.k);
            bound.extend(h.state.map(|(l, _)| l));
            collect_free_locals(mir, clause.body, &mut bound, &mut free);
        }
        const MAX_CLAUSE_CAPS: usize = 8;
        if free.len() > MAX_CLAUSE_CAPS {
            return Err(vec![format!(
                "E_NATIVE_UNSUPPORTED: native handler clauses capture {} outer locals (at most {MAX_CLAUSE_CAPS})",
                free.len()
            )]);
        }
        let mut caps = Vec::with_capacity(free.len());
        for l in free {
            let v = *env
                .get(&l)
                .ok_or_else(|| vec![format!("handler clause capture {l:?} is not in scope")])?;
            let val = self.rf.vals[v.index()];
            let storable = match val.rep {
                Rep::Ref(k) => self
                    .ctx
                    .ty_env
                    .layouts
                    .get(k.index())
                    .is_none_or(|d| d.kind != LayoutKind::Runtime(RtObj::Dir)),
                Rep::Evidence | Rep::Prompt | Rep::Token(_) => false,
                _ => true,
            };
            if !storable || (val.mode == Mode::Borrowed && !matches!(val.rep, Rep::Ref(_) | Rep::Erased)) {
                return Err(vec![
                    "E_NATIVE_UNSUPPORTED: native handler clause captures a value that cannot be stored on its prompt"
                        .into(),
                ]);
            }
            caps.push((l, v));
        }
        Ok(caps)
    }

    /// Store a handler's clause captures on its freshly pushed prompt.
    fn store_clause_captures(
        &mut self,
        hid: HandlerId,
        prompt_v: V,
        caps: &[(Local, V)],
        span: SpanId,
    ) {
        if caps.is_empty() {
            return;
        }
        let mut cap_vs = Vec::with_capacity(caps.len());
        for &(_, v) in caps {
            let val = self.rf.vals[v.index()];
            if val.mode == Mode::Borrowed {
                let owned = self.rf.fresh_val(Val::owned(val.rep));
                self.rf
                    .emit(self.cur_b, vec![owned], RawOp::Lir(Op::Dup(v)), span);
                cap_vs.push(owned);
            } else {
                cap_vs.push(v);
            }
        }
        self.rf.emit(
            self.cur_b,
            vec![],
            RawOp::Lir(Op::StorePromptCaps(hid, prompt_v, cap_vs)),
            span,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_tail_clause_fn(
        &mut self,
        hid: HandlerId,
        label: &Label,
        effectful: bool,
        st_local: Option<Local>,
        st_val_opt: Option<Val>,
        clause: &Clause,
        op_arg_vals: &[Val],
        op_ret_val: Val,
        caps: &[(Local, Val)],
        span: SpanId,
    ) -> Result<Sym, Vec<String>> {
        let mut params = vec![Val::copy(Rep::Evidence), Val::copy(Rep::Prompt)];
        params.extend_from_slice(op_arg_vals);
        let mut sig = Signature::normal(params.clone(), op_ret_val);
        if effectful {
            sig.status = Status::ABORT;
        }
        let sig_id = self.ctx.alloc_sig(sig);
        let csym = self.ctx.synth_sym("tail_clause");

        let mut crf = RawFun::new(sig_id);
        let mut e_ps = Vec::with_capacity(params.len());
        for &pv in &params {
            e_ps.push(crf.fresh_val(pv));
        }
        let eb = crf.new_block(e_ps.clone(), false);
        let ev_v = e_ps[0];
        let prompt_v = e_ps[1];

        let mut cenv = BTreeMap::new();
        for (i, &al) in clause.args.iter().enumerate() {
            cenv.insert(al, e_ps[2 + i]);
        }
        load_clause_captures(self.ctx.mir, &mut crf, eb, hid, prompt_v, clause.body, caps, &mut cenv, span);

        // Move state out of prompt via PromptTake (occupied 1 -> 0).
        let taken_ty = st_val_opt.unwrap_or(Val::copy(Rep::Unit));
        let taken_v = crf.fresh_val(taken_ty);
        crf.emit(
            eb,
            vec![taken_v],
            RawOp::Lir(Op::PromptTake(hid, prompt_v)),
            span,
        );
        if let Some(sl) = st_local {
            cenv.insert(sl, taken_v);
        }
        // An effectful clause refills the slot at once (keeping a reference
        // to the state for its own reads) and runs under evidence that skips
        // its own prompt: the clause is outside its handler, so its
        // operations go to the next handler out.
        let mut clause_ev = ev_v;
        if effectful {
            let unit_v = crf.fresh_val(Val::copy(Rep::Unit));
            crf.emit(eb, vec![unit_v], RawOp::Lir(Op::Const(Literal::Unit)), span);
            let echo = crf.fresh_val(Val::copy(Rep::Unit));
            crf.emit(
                eb,
                vec![echo],
                RawOp::Lir(Op::PromptResume {
                    handler: hid,
                    prompt: prompt_v,
                    value: unit_v,
                    state: st_val_opt.map(|_| taken_v),
                }),
                span,
            );
            clause_ev = crf.fresh_val(Val::copy(Rep::Evidence));
            crf.emit(eb, vec![clause_ev], RawOp::Lir(Op::Mask(ev_v, label.clone())), span);
        }

        let mut cb = FnBuilder {
            ctx: self.ctx,
            rf: &mut crf,
            cur_b: eb,
            cur_ev: Some(clause_ev),
            abort_stack: Vec::new(),
            loop_stack: Vec::new(),
            tail_clause: Some(TailClauseCtx {
                handler_id: hid,
                prompt_v,
                k_local: clause.k.unwrap(),
                refill: effectful.then(|| st_val_opt.unwrap_or(Val::copy(Rep::Unit))),
            }),
            outlined_handle: None,
            errors: Vec::new(),
        };
        if let Some(rv) = cb.lower_expr(clause.body, &cenv)? {
            let end_b = cb.cur_b;
            cb.rf.terminate(end_b, Term::Return(rv), span);
        }
        if !cb.errors.is_empty() {
            return Err(cb.errors);
        }

        let fun = self.ctx.finalize_raw_fun(crf)?;
        self.ctx.funcs.insert(csym.clone(), fun);
        Ok(csym)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_local_once_clause_fn(
        &mut self,
        hid: HandlerId,
        st_local: Option<Local>,
        st_val_opt: Option<Val>,
        clause: &Clause,
        op_arg_vals: &[Val],
        op_ret_val: Val,
        handler_res_val: Val,
        prelude: &[(Local, E)],
        resume_val_e: E,
        resume_state_e: Option<E>,
        result_local: Local,
        postlude_e: E,
        cap_locals: &[Local],
        caps: &[(Local, Val)],
        span: SpanId,
    ) -> Result<Sym, Vec<String>> {
        // 1. Build direct-prompt clause function:
        //    PromptTake -> prelude -> compute (v, new_st, caps) -> TapePush -> PromptResume -> Return!
        let mut params = vec![Val::copy(Rep::Evidence), Val::copy(Rep::Prompt)];
        params.extend_from_slice(op_arg_vals);
        let sig = Signature::normal(params.clone(), op_ret_val);
        let sig_id = self.ctx.alloc_sig(sig);
        let csym = self.ctx.synth_sym("once_tape_clause");

        let mut crf = RawFun::new(sig_id);
        let mut e_ps = Vec::with_capacity(params.len());
        for &pv in &params {
            e_ps.push(crf.fresh_val(pv));
        }
        let eb = crf.new_block(e_ps.clone(), false);
        let ev_v = e_ps[0];
        let prompt_v = e_ps[1];

        let mut cenv = BTreeMap::new();
        for (i, &al) in clause.args.iter().enumerate() {
            cenv.insert(al, e_ps[2 + i]);
        }
        load_clause_captures(self.ctx.mir, &mut crf, eb, hid, prompt_v, clause.body, caps, &mut cenv, span);

        let taken_ty = st_val_opt.unwrap_or(Val::copy(Rep::Unit));
        let taken_v = crf.fresh_val(taken_ty);
        crf.emit(
            eb,
            vec![taken_v],
            RawOp::Lir(Op::PromptTake(hid, prompt_v)),
            span,
        );
        if let Some(sl) = st_local {
            cenv.insert(sl, taken_v);
        }

        // Lower prelude bindings and resume args first so we know exact Val of every capture!
        let mut cb = FnBuilder {
            ctx: self.ctx,
            rf: &mut crf,
            cur_b: eb,
            cur_ev: Some(ev_v),
            abort_stack: Vec::new(),
            loop_stack: Vec::new(),
            tail_clause: None, outlined_handle: None,
            errors: Vec::new(),
        };
        for &(pl, pe) in prelude {
            let Some(pv) = cb.lower_expr(pe, &cenv)? else {
                return Err(vec!["prelude terminated before resume".into()]);
            };
            cenv.insert(pl, pv);
        }
        let Some(vv) = cb.lower_expr(resume_val_e, &cenv)? else {
            return Err(vec!["resume value terminated".into()]);
        };
        let sv = match resume_state_e {
            Some(se) => match cb.lower_expr(se, &cenv)? {
                Some(v) => Some(v),
                None => return Err(vec!["resume state terminated".into()]),
            },
            None => None,
        };
        let mut cap_vs = Vec::with_capacity(cap_locals.len());
        let mut cap_vals = Vec::with_capacity(cap_locals.len());
        for &cl in cap_locals {
            let cv = cenv[&cl];
            cap_vs.push(cv);
            cap_vals.push(cb.rf.vals[cv.index()]);
        }

        // 2. Lift pure postlude function: fn(ans: handler_res_val, caps...) -> handler_res_val.
        let post_sym = cb.lower_tape_postlude_fn(
            handler_res_val,
            result_local,
            cap_locals,
            &cap_vals,
            postlude_e,
            span,
        )?;

        // 3. Emit TapePush + PromptResume + Return.
        let cur_b = cb.cur_b;
        cb.rf.emit(
            cur_b,
            vec![],
            RawOp::Lir(Op::TapePush {
                prompt: prompt_v,
                post: post_sym,
                caps: cap_vs,
            }),
            span,
        );
        let res_v = cb.rf.fresh_val(op_ret_val);
        cb.rf.emit(
            cur_b,
            vec![res_v],
            RawOp::Lir(Op::PromptResume {
                handler: hid,
                prompt: prompt_v,
                value: vv,
                state: sv,
            }),
            span,
        );
        cb.rf.terminate(cur_b, Term::Return(res_v), span);

        if !cb.errors.is_empty() {
            return Err(cb.errors);
        }
        let fun = self.ctx.finalize_raw_fun(crf)?;
        self.ctx.funcs.insert(csym.clone(), fun);
        Ok(csym)
    }

    fn lower_tape_postlude_fn(
        &mut self,
        ans_val: Val,
        result_local: Local,
        cap_locals: &[Local],
        cap_vals: &[Val],
        postlude_e: E,
        span: SpanId,
    ) -> Result<Sym, Vec<String>> {
        let mut params = Vec::with_capacity(1 + cap_vals.len());
        params.push(ans_val);
        params.extend_from_slice(cap_vals);
        let sig = Signature::normal(params.clone(), ans_val);
        let sig_id = self.ctx.alloc_sig(sig);
        let psym = self.ctx.synth_sym("tape_post");

        let mut prf = RawFun::new(sig_id);
        let mut e_ps = Vec::with_capacity(params.len());
        for &pv in &params {
            e_ps.push(prf.fresh_val(pv));
        }
        let eb = prf.new_block(e_ps.clone(), false);
        let mut penv = BTreeMap::new();
        penv.insert(result_local, e_ps[0]);
        for (i, &cl) in cap_locals.iter().enumerate() {
            penv.insert(cl, e_ps[1 + i]);
        }

        let mut pb = FnBuilder {
            ctx: self.ctx,
            rf: &mut prf,
            cur_b: eb,
            cur_ev: None,
            abort_stack: Vec::new(),
            loop_stack: Vec::new(),
            tail_clause: None, outlined_handle: None,
            errors: Vec::new(),
        };
        let Some(rv) = pb.lower_expr(postlude_e, &penv)? else {
            return Err(vec!["pure tape postlude must return a value".into()]);
        };
        let end_b = pb.cur_b;
        pb.rf.terminate(end_b, Term::Return(rv), span);
        if !pb.errors.is_empty() {
            return Err(pb.errors);
        }
        let fun = self.ctx.finalize_raw_fun(prf)?;
        self.ctx.funcs.insert(psym.clone(), fun);
        Ok(psym)
    }

    /// An effectful non-resuming clause, run at the perform site: the body
    /// executes under evidence that skips its own handler, then aborts to the
    /// handler with the answer as the packet (the matched arm folds the tape
    /// and returns it). Its effects thus precede the finalizers the abort
    /// unwinds, as in the reference semantics.
    #[allow(clippy::too_many_arguments)]
    fn lower_early_never_clause_fn(
        &mut self,
        hid: HandlerId,
        op_idx: u32,
        clause: &Clause,
        op_arg_vals: &[Val],
        op_ret_val: Val,
        packet_layout: Option<Layout>,
        caps: &[(Local, Val)],
        state: Option<(Local, Val)>,
        span: SpanId,
    ) -> Result<Sym, Vec<String>> {
        let mut params = vec![Val::copy(Rep::Evidence), Val::copy(Rep::Prompt)];
        params.extend_from_slice(op_arg_vals);
        let mut sig = Signature::normal(params.clone(), op_ret_val);
        sig.status = Status::ABORT;
        let sig_id = self.ctx.alloc_sig(sig);
        let csym = self.ctx.synth_sym("early_clause");
        let reads_state = state.filter(|(sl, _)| mentions_local(self.ctx.mir, clause.body, *sl));

        let mut crf = RawFun::new(sig_id);
        let mut e_ps = Vec::with_capacity(params.len());
        for &pv in &params {
            e_ps.push(crf.fresh_val(pv));
        }
        let eb = crf.new_block(e_ps.clone(), false);
        let (ev_v, prompt_v) = (e_ps[0], e_ps[1]);
        let mut cenv = BTreeMap::new();
        for (i, &al) in clause.args.iter().enumerate() {
            cenv.insert(al, e_ps[2 + i]);
        }
        load_clause_captures(self.ctx.mir, &mut crf, eb, hid, prompt_v, clause.body, caps, &mut cenv, span);
        if let Some((sl, st_val)) = reads_state {
            // Peek at the handler state the clause reads (as a finalizer
            // does): take it and put it straight back, keeping a reference.
            let taken = crf.fresh_val(st_val);
            crf.emit(eb, vec![taken], RawOp::Lir(Op::PromptTake(hid, prompt_v)), span);
            let unit_v = crf.fresh_val(Val::copy(Rep::Unit));
            crf.emit(eb, vec![unit_v], RawOp::Lir(Op::Const(Literal::Unit)), span);
            let echo = crf.fresh_val(Val::copy(Rep::Unit));
            crf.emit(
                eb,
                vec![echo],
                RawOp::Lir(Op::PromptResume { handler: hid, prompt: prompt_v, value: unit_v, state: Some(taken) }),
                span,
            );
            cenv.insert(sl, taken);
        }
        let label = self.ctx.handlers[hid.index()].label.clone();
        let clause_ev = crf.fresh_val(Val::copy(Rep::Evidence));
        crf.emit(eb, vec![clause_ev], RawOp::Lir(Op::Mask(ev_v, label)), span);

        let mut cb = FnBuilder {
            ctx: self.ctx,
            rf: &mut crf,
            cur_b: eb,
            cur_ev: Some(clause_ev),
            abort_stack: Vec::new(),
            loop_stack: Vec::new(),
            tail_clause: None, outlined_handle: None,
            errors: Vec::new(),
        };
        if let Some(rv) = cb.lower_expr(clause.body, &cenv)? {
            let end_b = cb.cur_b;
            let pkt_v = match packet_layout {
                Some(playout) => {
                    let pv = cb.rf.fresh_val(Val::owned(Rep::Ref(playout)));
                    cb.rf.emit(
                        end_b,
                        vec![pv],
                        RawOp::Lir(Op::AllocTag(playout, 0, vec![(0, rv)])),
                        span,
                    );
                    Some(pv)
                }
                None => None,
            };
            cb.rf.emit(
                end_b,
                vec![],
                RawOp::Lir(Op::AbortPrompt {
                    prompt: prompt_v,
                    op_id: op_idx,
                    packet: pkt_v,
                }),
                span,
            );
            cb.rf.terminate(end_b, Term::Propagate, span);
        }
        if !cb.errors.is_empty() {
            return Err(cb.errors);
        }
        let fun = self.ctx.finalize_raw_fun(crf)?;
        self.ctx.funcs.insert(csym.clone(), fun);
        Ok(csym)
    }

    fn lower_never_clause_stub(
        &mut self,
        op_idx: u32,
        op_arg_vals: &[Val],
        op_ret_val: Val,
        packet_layout: Option<Layout>,
        packet_field_map: &[u32],
        span: SpanId,
    ) -> Result<Sym, Vec<String>> {
        let mut params = vec![Val::copy(Rep::Evidence), Val::copy(Rep::Prompt)];
        params.extend_from_slice(op_arg_vals);
        let mut sig = Signature::normal(params.clone(), op_ret_val);
        sig.status = Status::ABORT;
        let sig_id = self.ctx.alloc_sig(sig);
        let csym = self.ctx.synth_sym("never_clause");

        let mut crf = RawFun::new(sig_id);
        let mut e_ps = Vec::with_capacity(params.len());
        for &pv in &params {
            e_ps.push(crf.fresh_val(pv));
        }
        let eb = crf.new_block(e_ps.clone(), false);
        let prompt_v = e_ps[1];

        let pkt_v = if let Some(playout) = packet_layout {
            let mut kvs: Vec<(u32, V)> = packet_field_map
                .iter()
                .copied()
                .zip(e_ps[2..].iter().copied())
                .filter(|(slot, _)| *slot != NEVER_ARG_ERASED)
                .collect();
            kvs.sort_by_key(|(idx, _)| *idx);
            let pv = crf.fresh_val(Val::owned(Rep::Ref(playout)));
            crf.emit(
                eb,
                vec![pv],
                RawOp::Lir(Op::AllocTag(playout, 0, kvs)),
                span,
            );
            Some(pv)
        } else {
            None
        };
        crf.emit(
            eb,
            vec![],
            RawOp::Lir(Op::AbortPrompt {
                prompt: prompt_v,
                op_id: op_idx,
                packet: pkt_v,
            }),
            span,
        );
        crf.terminate(eb, Term::Propagate, span);

        let fun = self.ctx.finalize_raw_fun(crf)?;
        self.ctx.funcs.insert(csym.clone(), fun);
        Ok(csym)
    }

    /// v0.3: the `KtClause` of an operation whose clause captures its
    /// continuation only starts a yield to its own prompt (`YieldStart`);
    /// the handler claims it (`ClaimYield`) and runs the clause there.
    fn lower_yield_stub(
        &mut self,
        op_idx: u32,
        op_arg_vals: &[Val],
        op_ret_val: Val,
        span: SpanId,
    ) -> Result<Sym, Vec<String>> {
        let mut params = vec![Val::copy(Rep::Evidence), Val::copy(Rep::Prompt)];
        params.extend_from_slice(op_arg_vals);
        let mut sig = Signature::normal(params.clone(), op_ret_val);
        sig.status = Status::ABORT;
        let sig_id = self.ctx.alloc_sig(sig);
        let csym = self.ctx.synth_sym("yield_clause");
        let mut crf = RawFun::new(sig_id);
        let e_ps: Vec<V> = params.iter().map(|&pv| crf.fresh_val(pv)).collect();
        let eb = crf.new_block(e_ps.clone(), false);
        crf.emit(
            eb,
            vec![],
            RawOp::Lir(Op::YieldStart {
                prompt: e_ps[1],
                op_idx,
                args: e_ps[2..].to_vec(),
            }),
            span,
        );
        crf.terminate(eb, Term::Propagate, span);
        let fun = self.ctx.finalize_raw_fun(crf)?;
        self.ctx.funcs.insert(csym.clone(), fun);
        Ok(csym)
    }

    /// v0.3: a handler whose clauses capture their continuation runs as its
    /// own function, so that its frame is exactly the handler: the
    /// continuation's head frame suspends it, and resuming re-enters it
    /// there and returns the handler's answer to whoever resumed.
    fn outline_yield_handler(
        &mut self,
        handle_e: E,
        res_val: Val,
        span: SpanId,
        env: &BTreeMap<Local, V>,
    ) -> Result<Option<V>, Vec<String>> {
        let mir = self.ctx.mir;
        let mut bound = BTreeSet::new();
        let mut free = BTreeSet::new();
        collect_free_locals(mir, handle_e, &mut bound, &mut free);
        let free: Vec<Local> = free.into_iter().collect();
        // Neon rc1 LOW-1: also under an enclosing handler or evidence (a pure
        // definition with nested handlers), so outer Mask/Reindex evidence and a
        // K_YIELD or K_ABORT out of the outlined handler are not lost.
        let effectful = self.ctx.sigs[self.rf.sig.index()].status.abort || !self.abort_stack.is_empty() || self.cur_ev.is_some();
        let mut params = Vec::with_capacity(free.len() + 1);
        let mut args = Vec::with_capacity(free.len() + 1);
        if effectful {
            params.push(Val::copy(Rep::Evidence));
            args.push(self.ensure_evidence(span));
        }
        for l in &free {
            let v = *env
                .get(l)
                .ok_or_else(|| vec![format!("unbound local {l:?} in an outlined handler")])?;
            let w = self.rf.vals[v.index()];
            if matches!(w.rep, Rep::Evidence | Rep::Prompt | Rep::Token(_)) {
                return Err(vec![format!(
                    "E_NATIVE_UNSUPPORTED: a handler that captures its continuation reads {}",
                    written_rep(w.rep)
                )]);
            }
            params.push(w);
            args.push(v);
        }
        let mut sig = Signature::normal(params.clone(), res_val);
        if effectful {
            sig.status = Status::ABORT;
        }
        let sig_id = self.ctx.alloc_sig(sig.clone());
        let sym = self.ctx.synth_sym("handler");
        let mut lrf = RawFun::new(sig_id);
        let e_ps: Vec<V> = params.iter().map(|&p| lrf.fresh_val(p)).collect();
        let eb = lrf.new_block(e_ps.clone(), false);
        let mut lenv = BTreeMap::new();
        for (i, l) in free.iter().enumerate() {
            let pv = e_ps[i + usize::from(effectful)];
            lenv.insert(*l, pv);
        }
        // Borrowed parameters keep their caller's owners (`borrow_owners`
        // only tracks local projections).
        let mut lb = FnBuilder {
            ctx: self.ctx,
            rf: &mut lrf,
            cur_b: eb,
            cur_ev: effectful.then(|| e_ps[0]),
            abort_stack: Vec::new(),
            loop_stack: Vec::new(),
            tail_clause: None,
            outlined_handle: Some(handle_e),
            errors: Vec::new(),
        };
        if let Some(rv) = lb.lower_expr(handle_e, &lenv)? {
            let end_b = lb.cur_b;
            lb.rf.terminate(end_b, Term::Return(rv), span);
        }
        if !lb.errors.is_empty() {
            return Err(lb.errors);
        }
        let fun = self.ctx.finalize_raw_fun(lrf)?;
        self.ctx.funcs.insert(sym.clone(), fun);
        if effectful {
            let ok_v = self.rf.fresh_val(res_val);
            let ok_b = self.rf.new_block(vec![ok_v], false);
            let ab_b = self.current_abort_block(span);
            self.rf.terminate(
                self.cur_b,
                Term::Invoke {
                    callee: Target::Direct(sym),
                    args,
                    ok: (ok_b, vec![]),
                    abort: (ab_b, vec![]),
                    suspend: None,
                },
                span,
            );
            self.cur_b = ok_b;
            Ok(Some(ok_v))
        } else {
            let dst = self.rf.fresh_val(res_val);
            self.rf.emit(
                self.cur_b,
                vec![dst],
                RawOp::Lir(Op::Call(Target::Direct(sym), args)),
                span,
            );
            Ok(Some(dst))
        }
    }

    fn lower_finally_fn(
        &mut self,
        fin_e: E,
        cap_locals: &[Local],
        cap_vals: &[Val],
        via: Option<FinallyVia>,
        span: SpanId,
    ) -> Result<Sym, Vec<String>> {
        let mut params = Vec::with_capacity(cap_vals.len() + 2);
        if via.is_some() {
            params.push(Val::copy(Rep::Evidence));
            params.push(Val::copy(Rep::Prompt));
        }
        params.extend_from_slice(cap_vals);
        let mut sig = Signature::normal(params.clone(), Val::copy(Rep::Unit));
        if via.as_ref().is_some_and(|v| v.effectful) {
            // An abort out of a finalizer is absorbed by `RunFinally`.
            sig.status = Status::ABORT;
        }
        let sig_id = self.ctx.alloc_sig(sig);
        let fsym = self.ctx.synth_sym("finally");

        let mut frf = RawFun::new(sig_id);
        let mut e_ps = Vec::with_capacity(params.len());
        for &pv in &params {
            e_ps.push(frf.fresh_val(pv));
        }
        let eb = frf.new_block(e_ps.clone(), false);
        let skip = if via.is_some() { 2 } else { 0 };
        let mut fenv = BTreeMap::new();
        for (i, &cl) in cap_locals.iter().enumerate() {
            fenv.insert(cl, e_ps[skip + i]);
        }
        let mut fin_ev = None;
        if let Some(v) = &via {
            let (ev_v, prompt_v) = (e_ps[0], e_ps[1]);
            if let Some((sl, st_val)) = v.state {
                if mentions_local(self.ctx.mir, fin_e, sl) {
                    // Peek: take the state and put it straight back, keeping
                    // a reference for the finalizer's reads.
                    let taken = frf.fresh_val(st_val);
                    frf.emit(eb, vec![taken], RawOp::Lir(Op::PromptTake(v.handler, prompt_v)), span);
                    let unit_v = frf.fresh_val(Val::copy(Rep::Unit));
                    frf.emit(eb, vec![unit_v], RawOp::Lir(Op::Const(Literal::Unit)), span);
                    let echo = frf.fresh_val(Val::copy(Rep::Unit));
                    frf.emit(
                        eb,
                        vec![echo],
                        RawOp::Lir(Op::PromptResume {
                            handler: v.handler,
                            prompt: prompt_v,
                            value: unit_v,
                            state: Some(taken),
                        }),
                        span,
                    );
                    fenv.insert(sl, taken);
                }
            }
            // The finalizer runs while the prompt is still installed, but
            // outside the handler: its operations skip the handler itself.
            let masked = frf.fresh_val(Val::copy(Rep::Evidence));
            frf.emit(eb, vec![masked], RawOp::Lir(Op::Mask(ev_v, v.label.clone())), span);
            fin_ev = Some(masked);
        }

        let mut fb = FnBuilder {
            ctx: self.ctx,
            rf: &mut frf,
            cur_b: eb,
            cur_ev: fin_ev,
            abort_stack: Vec::new(),
            loop_stack: Vec::new(),
            tail_clause: None, outlined_handle: None,
            errors: Vec::new(),
        };
        let rv_opt = fb.lower_expr(fin_e, &fenv)?;
        let end_b = fb.cur_b;
        let uv = if let Some(rv) = rv_opt {
            if fb.rf.vals[rv.index()].rep == Rep::Unit {
                rv
            } else {
                let u = fb.rf.fresh_val(Val::copy(Rep::Unit));
                fb.rf
                    .emit(end_b, vec![u], RawOp::Lir(Op::Const(Literal::Unit)), span);
                u
            }
        } else {
            let u = fb.rf.fresh_val(Val::copy(Rep::Unit));
            fb.rf
                .emit(end_b, vec![u], RawOp::Lir(Op::Const(Literal::Unit)), span);
            u
        };
        fb.rf.terminate(end_b, Term::Return(uv), span);
        if !fb.errors.is_empty() {
            return Err(fb.errors);
        }
        let fun = self.ctx.finalize_raw_fun(frf)?;
        self.ctx.funcs.insert(fsym.clone(), fun);
        Ok(fsym)
    }
}

// ============================================================================
// Reachability Pruning (Ensures 0 unreachable blocks & 0 undefined SSA values)
// ============================================================================

pub(crate) fn lir_term_edges(t: &Term) -> Vec<&Edge> {
    match t {
        Term::Jump(e) => vec![e],
        Term::Branch(_, a, b)
        | Term::ClaimAbort {
            matched: a,
            unmatched: b,
            ..
        }
        | Term::GuardDescriptor {
            matched: a,
            unmatched: b,
            ..
        }
        | Term::Perform {
            ok: a, abort: b, ..
        }
        | Term::ContClauseEnd {
            ok: a, abort: b, ..
        } => vec![a, b],
        Term::Switch(_, arms, def) => arms
            .iter()
            .map(|(_, e)| e)
            .chain(std::iter::once(def))
            .collect(),
        Term::Invoke {
            ok, abort, suspend, ..
        } => std::iter::once(ok)
            .chain(std::iter::once(abort))
            .chain(suspend.iter().map(|s| &s.edge))
            .collect(),
        Term::ClaimYield {
            arms, unmatched, ..
        } => arms
            .iter()
            .map(|(_, _, e)| e)
            .chain(std::iter::once(unmatched))
            .collect(),
        Term::TailCall(..) | Term::Return(_) | Term::Propagate | Term::Trap(..) => vec![],
    }
}

pub(crate) fn lir_term_edges_mut(t: &mut Term) -> Vec<&mut Edge> {
    match t {
        Term::Jump(e) => vec![e],
        Term::Branch(_, a, b)
        | Term::ClaimAbort {
            matched: a,
            unmatched: b,
            ..
        }
        | Term::GuardDescriptor {
            matched: a,
            unmatched: b,
            ..
        }
        | Term::Perform {
            ok: a, abort: b, ..
        }
        | Term::ContClauseEnd {
            ok: a, abort: b, ..
        } => vec![a, b],
        Term::Switch(_, arms, def) => arms
            .iter_mut()
            .map(|(_, e)| e)
            .chain(std::iter::once(def))
            .collect(),
        Term::Invoke {
            ok, abort, suspend, ..
        } => std::iter::once(ok)
            .chain(std::iter::once(abort))
            .chain(suspend.iter_mut().map(|s| &mut s.edge))
            .collect(),
        Term::ClaimYield {
            arms, unmatched, ..
        } => arms
            .iter_mut()
            .map(|(_, _, e)| e)
            .chain(std::iter::once(unmatched))
            .collect(),
        Term::TailCall(..) | Term::Return(_) | Term::Propagate | Term::Trap(..) => vec![],
    }
}

fn prune_unreachable(rf: &mut RawFun) {
    let mut reachable = BTreeSet::new();
    let mut q = VecDeque::from([rf.entry]);
    while let Some(b) = q.pop_front() {
        if !reachable.insert(b) {
            continue;
        }
        if let Some((term, _)) = &rf.blocks[b.index()].end {
            for e in lir_term_edges(term) {
                q.push_back(e.0);
            }
        }
    }
    if reachable.len() == rf.blocks.len() {
        return;
    }

    // Compact reachable blocks and renumber B indices + SSA V indices (so no orphaned defs remain).
    let mut b_map: BTreeMap<B, B> = BTreeMap::new();
    let mut new_blocks = Vec::with_capacity(reachable.len());
    for (old_i, blk) in rf.blocks.drain(..).enumerate() {
        let ob = B(old_i as u32);
        if reachable.contains(&ob) {
            let nb = B(new_blocks.len() as u32);
            b_map.insert(ob, nb);
            new_blocks.push(blk);
        }
    }
    for blk in &mut new_blocks {
        if let Some((term, _)) = &mut blk.end {
            for e in lir_term_edges_mut(term) {
                e.0 = b_map[&e.0];
            }
            if let Term::Invoke {
                suspend: Some(sp), ..
            } = term
            {
                sp.resume_at = b_map[&sp.resume_at];
            }
        }
    }

    // Compact SSA vals to only values defined in reachable blocks.
    let mut v_map: BTreeMap<V, V> = BTreeMap::new();
    let mut new_vals = Vec::new();
    for blk in &mut new_blocks {
        for p in &mut blk.params {
            let nv = V(new_vals.len() as u32);
            new_vals.push(rf.vals[p.index()]);
            v_map.insert(*p, nv);
            *p = nv;
        }
        for (outs, _, _) in &mut blk.insts {
            for o in outs {
                let nv = V(new_vals.len() as u32);
                new_vals.push(rf.vals[o.index()]);
                v_map.insert(*o, nv);
                *o = nv;
            }
        }
    }
    for blk in &mut new_blocks {
        for (_, op, _) in &mut blk.insts {
            remap_raw_op_uses(op, &v_map);
        }
        if let Some((term, _)) = &mut blk.end {
            remap_term_uses(term, &v_map);
        }
    }
    let mut new_borrow_owners = BTreeMap::new();
    for (&k, &v) in &rf.borrow_owners {
        if let (Some(&nk), Some(&nv)) = (v_map.get(&k), v_map.get(&v)) {
            new_borrow_owners.insert(nk, nv);
        }
    }
    let new_immortal = rf
        .immortal_vals
        .iter()
        .filter_map(|v| v_map.get(v).copied())
        .collect();

    rf.entry = b_map[&rf.entry];
    rf.blocks = new_blocks;
    rf.vals = new_vals;
    rf.borrow_owners = new_borrow_owners;
    rf.immortal_vals = new_immortal;
}

pub(crate) fn remap_target_uses(t: &mut Target, m: &BTreeMap<V, V>) {
    if let Target::Closure(v, _) = t {
        *v = m[v];
    }
}

pub(crate) fn remap_op_uses(op: &mut Op, m: &BTreeMap<V, V>) {
    match op {
        Op::Const(_) | Op::GetGlobal(_) | Op::AllocLit(_) => {}
        Op::SetGlobal(_, v) | Op::ContResumeState(v) => *v = m[v],
        Op::YieldStart { prompt, args, .. } => {
            *prompt = m[prompt];
            for v in args {
                *v = m[v];
            }
        }
        Op::PromptCap(_, v, _) | Op::PromptKey(v) => *v = m[v],
        Op::StorePromptCaps(_, prompt, caps) => {
            *prompt = m[prompt];
            for c in caps {
                *c = m[c];
            }
        }
        Op::Pure(_, vs) | Op::Pack(_, vs) | Op::RtCall(_, vs) | Op::MakeClosure { caps: vs, .. } => {
            for v in vs {
                *v = m[v];
            }
        }
        Op::AllocTag(_, _, kvs) => {
            for (_, v) in kvs {
                *v = m[v];
            }
        }
        Op::Field(v, _)
        | Op::Box(_, v)
        | Op::Unbox(_, v)
        | Op::Borrow(v)
        | Op::Dup(v)
        | Op::Drop(v)
        | Op::DropReuse(_, v)
        | Op::FreeToken(v)
        | Op::PopPrompt(v)
        | Op::PromptTake(_, v)
        | Op::RunFinally(v)
        | Op::Mask(v, _)
        | Op::MaskBehind(v, _, _)
        | Op::Reindex(v, _, _, _) => {
            *v = m[v];
        }
        Op::AllocReuse(_, tok, _, kvs) => {
            *tok = m[tok];
            for (_, v) in kvs {
                *v = m[v];
            }
        }
        Op::PushPrompt {
            prompt,
            outer_evidence,
            state,
            ..
        } => {
            *prompt = m[prompt];
            *outer_evidence = m[outer_evidence];
            if let Some(sv) = state {
                *sv = m[sv];
            }
        }
        Op::PromptResume {
            prompt,
            value,
            state,
            ..
        } => {
            *prompt = m[prompt];
            *value = m[value];
            if let Some(sv) = state {
                *sv = m[sv];
            }
        }
        Op::TapePush { prompt, caps, .. } => {
            *prompt = m[prompt];
            for c in caps {
                *c = m[c];
            }
        }
        Op::TapeFold { prompt, value } => {
            *prompt = m[prompt];
            *value = m[value];
        }
        Op::AbortPrompt { prompt, packet, .. } => {
            *prompt = m[prompt];
            if let Some(p) = packet {
                *p = m[p];
            }
        }
        Op::ArmFinally(p, _, vs) => {
            *p = m[p];
            for v in vs {
                *v = m[v];
            }
        }
        Op::Call(t, vs) => {
            remap_target_uses(t, m);
            for v in vs {
                *v = m[v];
            }
        }
    }
}

fn remap_raw_op_uses(op: &mut RawOp, m: &BTreeMap<V, V>) {
    match op {
        RawOp::Lir(o) => remap_op_uses(o, m),
        RawOp::ConstructHeap { fields, .. } => {
            for (_, v) in fields {
                *v = m[v];
            }
        }
    }
}

pub(crate) fn remap_term_uses(t: &mut Term, m: &BTreeMap<V, V>) {
    match t {
        Term::Branch(v, ..) | Term::Switch(v, ..) | Term::Return(v) => *v = m[v],
        Term::ClaimAbort { prompt, .. } | Term::ClaimYield { prompt, .. } => *prompt = m[prompt],
        Term::GuardDescriptor { value, .. } => *value = m[value],
        Term::Invoke {
            callee,
            args,
            suspend,
            ..
        } => {
            remap_target_uses(callee, m);
            for v in args {
                *v = m[v];
            }
            if let Some(sp) = suspend {
                for v in &mut sp.live_across {
                    *v = m[v];
                }
            }
        }
        Term::Perform { evidence, key, args, .. } => {
            *evidence = m[evidence];
            for v in key.iter_mut().chain(args) {
                *v = m[v];
            }
        }
        Term::ContClauseEnd { k, ev, answer, .. } => {
            *k = m[k];
            *ev = m[ev];
            if let Some(av) = answer {
                *av = m[av];
            }
        }
        Term::TailCall(callee, args) => {
            remap_target_uses(callee, m);
            for v in args {
                *v = m[v];
            }
        }
        Term::Jump(_) | Term::Propagate | Term::Trap(..) => {}
    }
    for e in lir_term_edges_mut(t) {
        for v in &mut e.1 {
            *v = m[v];
        }
    }
}

// ============================================================================
// Pass 1b: Bounded Small-Helper Inlining (cross-call Perceus reuse)
// ============================================================================
//
// Pass 2 pairs a dying cell with a construction of the same function only.
// A cell that dies in one function and is rebuilt by a helper it calls
// (`rb_ins` takes a `Node` apart and `rb_balance` builds the next one) was
// therefore freed and allocated again on every call. Copying the helper's
// body into the caller before Pass 2 puts both in one function: the passes
// after this one need no change, and the reference evaluator never sees it.
//
// A helper is a function that
//   * is pure: no effect row, handler, prompt, contract or `@fbip`
//     annotation, normal status, and every parameter owned or copied;
//   * is on no cycle of direct calls, and has no loop;
//   * builds at least one heap cell (otherwise there is nothing to reuse);
//   * fits `INLINE_HELPER_BLOCKS` / `INLINE_HELPER_INSTS` after its own
//     helpers were copied into it (callees are processed first, so a chain
//     `f -> g -> h` ends up in `f`).
//
// Its call is replaced where that cannot cost a reuse the caller already
// had. Tokens travel through blocks with one predecessor, so a helper with
// several `Return`s (a join after the copy) is taken only where nothing is
// built after the call; a *straight* helper (one `Return`, no join) is
// taken anywhere.

/// Most blocks of a helper body copied into a caller. Each token is offered
/// to `REUSE_REGION_BLOCKS` blocks, so a helper this size still has every
/// construction within reach of a cell dying at its call.
const INLINE_HELPER_BLOCKS: usize = 256;
/// Most instructions of a helper body copied into a caller.
const INLINE_HELPER_INSTS: usize = 512;
/// A function takes no further helper body once it would exceed this many
/// blocks or instructions (total growth stays linear in the program, even
/// for single-block straight-line helpers that add no blocks).
const INLINE_CALLER_BLOCKS: usize = 1024;
const INLINE_CALLER_INSTS: usize = 2048;

/// A function whose body may be copied into its callers.
#[derive(Clone, Copy)]
struct Helper {
    /// One `Return`, reached through blocks with a single predecessor.
    straight: bool,
    /// Its own finalized code holds a `Dup`.
    dups: bool,
}

/// The functions `rf` calls directly.
fn raw_direct_callees(rf: &RawFun) -> Vec<&Sym> {
    let mut out = Vec::new();
    for b in &rf.blocks {
        for (_, op, _) in &b.insts {
            if let RawOp::Lir(Op::Call(Target::Direct(s), _)) = op {
                out.push(s);
            }
        }
        if let Some((Term::Invoke { callee: Target::Direct(s), .. } | Term::TailCall(Target::Direct(s), _), _)) = &b.end {
            out.push(s);
        }
    }
    out
}

/// Tarjan's strongly connected components of the call graph `calls`
/// (iterative), callees before their callers.
fn call_sccs(calls: &[Vec<usize>]) -> Vec<Vec<usize>> {
    const UNSEEN: usize = usize::MAX;
    let n = calls.len();
    let mut index = vec![UNSEEN; n];
    let mut low = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut next = 0usize;
    let mut out: Vec<Vec<usize>> = Vec::new();
    for root in 0..n {
        if index[root] != UNSEEN {
            continue;
        }
        let mut work: Vec<(usize, usize)> = Vec::new();
        let mut enter = |v: usize, work: &mut Vec<(usize, usize)>, index: &mut [usize], low: &mut [usize], stack: &mut Vec<usize>, on_stack: &mut [bool]| {
            index[v] = next;
            low[v] = next;
            next += 1;
            stack.push(v);
            on_stack[v] = true;
            work.push((v, 0));
        };
        enter(root, &mut work, &mut index, &mut low, &mut stack, &mut on_stack);
        while let Some(&(v, ei)) = work.last() {
            if let Some(&w) = calls[v].get(ei) {
                work.last_mut().expect("frame").1 += 1;
                if index[w] == UNSEEN {
                    enter(w, &mut work, &mut index, &mut low, &mut stack, &mut on_stack);
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            work.pop();
            if let Some(&(p, _)) = work.last() {
                low[p] = low[p].min(low[v]);
            }
            if low[v] == index[v] {
                let mut comp = Vec::new();
                while let Some(w) = stack.pop() {
                    on_stack[w] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                out.push(comp);
            }
        }
    }
    out
}

/// Does `op` build a heap cell that a reuse token could build instead (the
/// sites `insert_fbip_reuse` matches)? A nullary constructor is a shared
/// constant, not a cell.
fn builds_cell(op: &RawOp, layouts: &[LayoutDef]) -> bool {
    matches!(op, RawOp::ConstructHeap { layout, fields, .. }
        if !fields.is_empty()
            && layouts[layout.index()].kind == LayoutKind::Heap)
}

/// Is `rf` (of signature `sig`) a helper body (see the pass notes)? `Some`
/// says whether it is straight.
fn small_helper_shape(rf: &RawFun, sig: &Signature, layouts: &[LayoutDef]) -> Option<bool> {
    let entry = rf.entry.index();
    let params = &rf.blocks[entry].params;
    if sig.status != Status::NORMAL
        || sig.fbip
        || !sig.unique_params.is_empty()
        || sig.params.iter().any(|p| p.mode == Mode::Borrowed || matches!(p.rep, Rep::Evidence | Rep::Prompt | Rep::Token(_)))
        || params.len() != sig.params.len()
        || params.iter().zip(&sig.params).any(|(p, w)| rf.vals[p.index()] != *w)
        || rf.blocks.len() > INLINE_HELPER_BLOCKS
        || rf.blocks.iter().map(|b| b.insts.len()).sum::<usize>() > INLINE_HELPER_INSTS
    {
        return None;
    }
    let n = rf.blocks.len();
    let mut preds = vec![0usize; n];
    let mut builds = false;
    let mut returns = 0usize;
    for b in &rf.blocks {
        for (_, op, _) in &b.insts {
            match op {
                RawOp::ConstructHeap { .. } => builds |= builds_cell(op, layouts),
                RawOp::Lir(
                    Op::Const(_)
                    | Op::Pack(..)
                    | Op::AllocTag(..)
                    | Op::Field(..)
                    | Op::Box(..)
                    | Op::Unbox(..)
                    | Op::Borrow(_)
                    | Op::Dup(_)
                    | Op::AllocLit(_)
                    | Op::Call(Target::Direct(_), _),
                ) => {}
                RawOp::Lir(Op::Pure(p, _)) if !matches!(*p, NEW_PROMPT | ROOT_EVIDENCE) && primitive(*p).is_some_and(|p| p.sig.status == Status::NORMAL) => {}
                RawOp::Lir(Op::RtCall(r, _)) if !r.is_effectful() => {}
                _ => return None,
            }
        }
        let (term, _) = b.end.as_ref()?;
        match term {
            Term::Return(v) if rf.vals[v.index()] == sig.result => returns += 1,
            Term::Jump(_) | Term::Branch(..) | Term::Switch(..) | Term::Trap(..) => {}
            _ => return None,
        }
        for e in lir_term_edges(term) {
            preds[e.0.index()] += 1;
        }
    }
    if !builds || returns == 0 {
        return None;
    }
    // No loop: a depth-first walk from the entry finds no back edge.
    let mut state = vec![0u8; n];
    let mut work: Vec<(usize, usize)> = vec![(entry, 0)];
    state[entry] = 1;
    while let Some(&(b, ei)) = work.last() {
        let succs = rf.blocks[b].end.as_ref().map(|(t, _)| lir_term_edges(t)).unwrap_or_default();
        match succs.get(ei) {
            Some(e) => {
                work.last_mut().expect("frame").1 += 1;
                let s = e.0.index();
                match state[s] {
                    0 => {
                        state[s] = 1;
                        work.push((s, 0));
                    }
                    1 => return None,
                    _ => {}
                }
            }
            None => {
                state[b] = 2;
                work.pop();
            }
        }
    }
    // Trap blocks end their path, so a shared one joins nothing.
    let joins = rf.blocks.iter().zip(&preds).any(|(b, &p)| p > 1 && !matches!(b.end, Some((Term::Trap(..), _))));
    Some(returns == 1 && !joins)
}

/// Replace the call `rf.blocks[bi].insts[ji]` (`dst = Call(callee, args)`)
/// with a copy of `callee`'s body: its parameters become the arguments,
/// its other values and its blocks are renumbered into `rf`.
fn inline_call(rf: &mut RawFun, bi: usize, ji: usize, callee: &RawFun) {
    let (outs, RawOp::Lir(Op::Call(_, args)), span) = rf.blocks[bi].insts[ji].clone() else {
        unreachable!("inline_call at a call");
    };
    let dst = outs[0];
    let centry = &callee.blocks[callee.entry.index()];
    let mut vmap: BTreeMap<V, V> = centry.params.iter().copied().zip(args).collect();
    let single = match &centry.end {
        // One block returning a value it defines: that value is the call's result.
        Some((Term::Return(rv), _)) if callee.blocks.len() == 1 && !vmap.contains_key(rv) => Some(*rv),
        _ => None,
    };
    if let Some(rv) = single {
        vmap.insert(rv, dst);
    }
    for (ci, cb) in callee.blocks.iter().enumerate() {
        let defs = cb.insts.iter().flat_map(|(o, _, _)| o.iter());
        let params = if ci == callee.entry.index() { [].iter() } else { cb.params.iter() };
        for &v in params.chain(defs) {
            if !vmap.contains_key(&v) {
                let nv = rf.fresh_val(callee.vals[v.index()]);
                vmap.insert(v, nv);
            }
        }
    }
    let copy_insts = |cb: &RawBlock| -> Vec<(Vec<V>, RawOp, SpanId)> {
        cb.insts
            .iter()
            .map(|(o, op, sp)| {
                let mut op = op.clone();
                remap_raw_op_uses(&mut op, &vmap);
                (o.iter().map(|v| vmap[v]).collect(), op, *sp)
            })
            .collect()
    };
    if single.is_some() {
        let body = copy_insts(centry);
        rf.blocks[bi].insts.splice(ji..=ji, body);
    } else {
        // `bi` keeps the code before the call and jumps into the copy; the
        // code after it moves to a continuation block taking the result.
        let base = rf.blocks.len();
        let cont = B((base + callee.blocks.len()) as u32);
        let after = rf.blocks[bi].insts.split_off(ji + 1);
        rf.blocks[bi].insts.pop();
        let end = rf.blocks[bi].end.replace((Term::Jump((B((base + callee.entry.index()) as u32), vec![])), span));
        let cold = rf.blocks[bi].cold;
        for (ci, cb) in callee.blocks.iter().enumerate() {
            let params = if ci == callee.entry.index() { vec![] } else { cb.params.iter().map(|v| vmap[v]).collect() };
            let (term, tspan) = cb.end.as_ref().expect("helper block is terminated");
            let term = match term {
                Term::Return(v) => Term::Jump((cont, vec![vmap[v]])),
                other => {
                    let mut t = other.clone();
                    remap_term_uses(&mut t, &vmap);
                    for e in lir_term_edges_mut(&mut t) {
                        e.0 = B((base + e.0.index()) as u32);
                    }
                    t
                }
            };
            rf.blocks.push(RawBlock { params, insts: copy_insts(cb), end: Some((term, *tspan)), cold: cb.cold || cold });
        }
        rf.blocks.push(RawBlock { params: vec![dst], insts: after, end, cold });
    }
    for (b, o) in &callee.borrow_owners {
        if let (Some(&nb), Some(&no)) = (vmap.get(b), vmap.get(o)) {
            rf.borrow_owners.insert(nb, no);
        }
    }
    rf.immortal_vals.extend(callee.immortal_vals.iter().filter_map(|v| vmap.get(v).copied()));
}

/// Does `rf`, finalized as it stands, hold a `Dup`?
fn finalized_has_dup(
    rf: &RawFun,
    layouts: &[LayoutDef],
    sigs: &[Signature],
    handlers: &[HandlerDesc],
    def_sigs: &BTreeMap<Sym, (Sig, bool)>,
    funcs: &BTreeMap<Sym, Fun>,
    externs: &BTreeMap<Sym, Sig>,
) -> bool {
    let mut probe = rf.clone();
    insert_fbip_reuse(&mut probe, layouts);
    let fun = insert_perceus_rc(probe, sigs, handlers, def_sigs, funcs, externs);
    fun.blocks.iter().any(|b| b.insts.iter().any(|(_, op, _)| matches!(op, Op::Dup(_))))
}

// ============================================================================
// Pass 2: Perceus FBIP Reuse Insertion (`DropReuse` / `AllocReuse`)
// ============================================================================

fn raw_op_uses(op: &RawOp) -> Vec<V> {
    match op {
        RawOp::Lir(o) => lir_op_uses(o),
        RawOp::ConstructHeap { fields, .. } => fields.iter().map(|(_, v)| *v).collect(),
    }
}

pub(crate) fn lir_op_uses(o: &Op) -> Vec<V> {
    match o {
        Op::Const(_) | Op::GetGlobal(_) | Op::AllocLit(_) => vec![],
        Op::SetGlobal(_, v) | Op::ContResumeState(v) => vec![*v],
        Op::YieldStart { prompt, args, .. } => {
            std::iter::once(*prompt).chain(args.iter().copied()).collect()
        }
        Op::PromptCap(_, v, _) | Op::PromptKey(v) => vec![*v],
        Op::StorePromptCaps(_, prompt, caps) => {
            std::iter::once(*prompt).chain(caps.iter().copied()).collect()
        }
        Op::Pure(_, vs) | Op::Pack(_, vs) | Op::RtCall(_, vs) | Op::MakeClosure { caps: vs, .. } => {
            vs.clone()
        }
        Op::AllocTag(_, _, kvs) => kvs.iter().map(|(_, v)| *v).collect(),
        Op::Field(v, _)
        | Op::Box(_, v)
        | Op::Unbox(_, v)
        | Op::Borrow(v)
        | Op::Dup(v)
        | Op::Drop(v)
        | Op::DropReuse(_, v)
        | Op::FreeToken(v)
        | Op::PopPrompt(v)
        | Op::PromptTake(_, v)
        | Op::RunFinally(v)
        | Op::Mask(v, _)
        | Op::MaskBehind(v, _, _)
        | Op::Reindex(v, _, _, _) => vec![*v],
        Op::AllocReuse(_, tok, _, kvs) => {
            std::iter::once(*tok).chain(kvs.iter().map(|(_, v)| *v)).collect()
        }
        Op::PushPrompt {
            prompt,
            outer_evidence,
            state,
            ..
        } => {
            let mut u = vec![*prompt, *outer_evidence];
            if let Some(st) = state {
                u.push(*st);
            }
            u
        }
        Op::PromptResume {
            prompt,
            value,
            state,
            ..
        } => {
            let mut u = vec![*prompt, *value];
            if let Some(st) = state {
                u.push(*st);
            }
            u
        }
        Op::TapePush { prompt, caps, .. } => std::iter::once(*prompt)
            .chain(caps.iter().copied())
            .collect(),
        Op::TapeFold { prompt, value } => vec![*prompt, *value],
        Op::AbortPrompt { prompt, packet, .. } => {
            let mut u = vec![*prompt];
            if let Some(p) = packet {
                u.push(*p);
            }
            u
        }
        Op::ArmFinally(p, _, vs) => std::iter::once(*p).chain(vs.iter().copied()).collect(),
        Op::Call(t, vs) => {
            let mut u = Vec::new();
            if let Target::Closure(v, _) = t {
                u.push(*v);
            }
            u.extend(vs.iter().copied());
            u
        }
    }
}

pub(crate) fn lir_term_uses(t: &Term) -> Vec<V> {
    let mut u = match t {
        Term::Branch(v, ..) | Term::Switch(v, ..) | Term::Return(v) => vec![*v],
        Term::ClaimAbort { prompt, .. } | Term::ClaimYield { prompt, .. } => vec![*prompt],
        Term::GuardDescriptor { value, .. } => vec![*value],
        Term::Invoke { callee, args, .. } | Term::TailCall(callee, args) => {
            let mut v = Vec::new();
            if let Target::Closure(fv, _) = callee {
                v.push(*fv);
            }
            v.extend(args.iter().copied());
            v
        }
        Term::Perform { evidence, key, args, .. } => std::iter::once(*evidence)
            .chain(*key)
            .chain(args.iter().copied())
            .collect(),
        Term::ContClauseEnd { k, ev, answer, .. } => [*k, *ev].into_iter().chain(*answer).collect(),
        _ => vec![],
    };
    for e in lir_term_edges(t) {
        u.extend(&e.1);
    }
    u
}

fn compute_raw_liveness(rf: &RawFun) -> (Vec<BTreeSet<V>>, Vec<Vec<BTreeSet<V>>>) {
    let n = rf.blocks.len();
    let mut live_in = vec![BTreeSet::new(); n];
    let mut live_after = vec![vec![]; n];
    loop {
        // In-place (Gauss-Seidel) updates: a few passes, not one per block of a chain.
        let mut changed = false;
        for bi in (0..n).rev() {
            let blk = &rf.blocks[bi];
            let mut live = BTreeSet::new();
            if let Some((term, _)) = &blk.end {
                for e in lir_term_edges(term) {
                    live.extend(&live_in[e.0.index()]);
                }
                live.extend(lir_term_uses(term));
            }
            let mut after = vec![BTreeSet::new(); blk.insts.len()];
            for (ji, (outs, op, _)) in blk.insts.iter().enumerate().rev() {
                after[ji] = live.clone();
                for o in outs {
                    live.remove(o);
                }
                live.extend(raw_op_uses(op));
            }
            for p in &blk.params {
                live.remove(p);
            }
            if live_in[bi] != live {
                live_in[bi] = live;
                changed = true;
            }
            live_after[bi] = after;
        }
        if !changed {
            break;
        }
    }
    (live_in, live_after)
}

fn layouts_reuse_compatible(layouts: &[LayoutDef], a: Layout, b: Layout) -> bool {
    let da = &layouts[a.index()];
    let db = &layouts[b.index()];
    da.kind == LayoutKind::Heap
        && db.kind == LayoutKind::Heap
        && da.allocation_class == db.allocation_class
        && da.size == db.size
        && da.align == db.align
}

fn has_live_borrow_of(
    owner: V,
    live: &BTreeSet<V>,
    borrow_owners: &BTreeMap<V, V>,
) -> bool {
    live.iter()
        .any(|bv| borrow_owners.get(bv) == Some(&owner))
}

/// The most blocks a reuse token is offered to below the block where its
/// cell dies (keeps the matching linear in large functions). Twice
/// `INLINE_HELPER_BLOCKS`: a cell dying at a helper's call reaches every
/// construction of the body copied in below it.
const REUSE_REGION_BLOCKS: usize = 512;

/// Where an owned heap cell dies in its block: on entry (`at == None`, a
/// branch target whose sibling still uses the cell) or right after
/// instruction `at`.
struct CellDeath {
    at: Option<usize>,
    cell: V,
    layout: Layout,
    span: SpanId,
    /// Dies on entry to an arm of a `match` on it: when the arm is a
    /// nullary constructor's, the cell is a shared singleton that never
    /// yields a token, so it is offered constructions last.
    scrutinee: bool,
}

/// Perceus reuse: turn each owned heap cell that dies into a reuse token
/// (`DropReuse`) and build later same-sized cells from it (`AllocReuse`).
///
/// A token is offered to the rest of the block where its cell dies and to
/// that block's region: the blocks below it entered only from it (through
/// `if`/`match` branches, jumps, and the `ok` edge of calls and performs),
/// a tree rooted at the block. Each `ConstructHeap` takes at most one
/// token, and a token goes to constructions on pairwise disjoint paths
/// only (no two in one block, none in a block below another's), so every
/// dynamic path consumes it at most once. Pass 3 frees it (`FreeToken`) on
/// every path that does not consume it: a branch that returns the old
/// value, builds nothing, throws or aborts.
fn insert_fbip_reuse(rf: &mut RawFun, layouts: &[LayoutDef]) {
    let (live_in, live_after) = compute_raw_liveness(rf);
    let n_blocks = rf.blocks.len();

    let mut preds: Vec<Vec<B>> = vec![vec![]; n_blocks];
    for (bi, blk) in rf.blocks.iter().enumerate() {
        if let Some((term, _)) = &blk.end {
            for e in lir_term_edges(term) {
                preds[e.0.index()].push(B(bi as u32));
            }
        }
    }
    // Construction sites per block (instruction indices).
    let sites: Vec<Vec<usize>> = rf
        .blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .enumerate()
                .filter(|(_, (_, op, _))| matches!(op, RawOp::ConstructHeap { .. }))
                .map(|(j, _)| j)
                .collect()
        })
        .collect();

    let reusable = |rf: &RawFun, cv: V| -> Option<Layout> {
        if rf.immortal_vals.contains(&cv) {
            return None;
        }
        let val = rf.vals[cv.index()];
        match (val.mode, val.rep) {
            (Mode::Owned, Rep::Ref(l)) => Some(l),
            _ => None,
        }
    };

    // `own = Dup(b)` with `b` borrowed from `owner` (a field of its cell, or
    // the cell itself): `own -> owner`. While the owner's cell is alive it
    // keeps its own reference to that cell, so the copy is shared and a
    // `DropReuse` of it can only yield a null token.
    let mut copy_of: BTreeMap<V, V> = BTreeMap::new();
    for blk in &rf.blocks {
        for (outs, op, _) in &blk.insts {
            if let (RawOp::Lir(Op::Dup(b)), [own]) = (op, outs.as_slice()) {
                if let Some(&owner) = rf.borrow_owners.get(b) {
                    copy_of.insert(*own, owner);
                }
            }
        }
    }
    // Is `cv` such a copy whose cell some owner up its chain still holds
    // where `live` are the values in use? (A borrowed owner is held by the
    // caller throughout.) Such a cell never yields a token there, so it is
    // offered no construction: one it took would be lost to a cell that can.
    // It is offered the leftovers where its owner is released instead
    // (`held`, below).
    let pinned = |rf: &RawFun, cv: V, live: &BTreeSet<V>, also: &BTreeSet<V>| -> bool {
        let mut cur = cv;
        while let Some(&owner) = copy_of.get(&cur) {
            if rf.vals[owner.index()].mode == Mode::Borrowed
                || live.contains(&owner)
                || also.contains(&owner)
                || has_live_borrow_of(owner, live, &rf.borrow_owners)
                || has_live_borrow_of(owner, also, &rf.borrow_owners)
            {
                return true;
            }
            cur = owner;
        }
        false
    };
    // Owners release before their copies (`DropReuse` of the owner makes
    // the copy the only reference): the length of a cell's owner chain.
    let copy_depth = |cv: V| -> usize {
        let (mut depth, mut cur) = (0usize, cv);
        while let Some(&owner) = copy_of.get(&cur) {
            depth += 1;
            cur = owner;
        }
        depth
    };

    // Construction site -> the token it consumes.
    let mut taken: BTreeMap<(usize, usize), (V, Layout)> = BTreeMap::new();
    // Per block: DropReuse insertions `(insert_before_index, token, layout, cell, span)`.
    let mut insertions: Vec<Vec<(usize, V, Layout, V, SpanId)>> = vec![vec![]; n_blocks];

    // Collect cell deaths for every block first so Pass 1 can reserve all
    // same-block rebuilds before Pass 2 propagates tokens from ancestor
    // blocks into descendant control-flow regions (Astra High: an outer
    // nullable cell must never steal a constructor from an inner matched cell).
    let mut block_deaths: Vec<Vec<CellDeath>> = (0..n_blocks).map(|_| Vec::new()).collect();
    // Pinned copies: `(block, index its last use ends before, cell, layout)`.
    let mut held: Vec<(usize, usize, V, Layout)> = Vec::new();
    for bi in 0..n_blocks {
        let Some((_, end_span)) = rf.blocks[bi].end else {
            continue;
        };
        let mut deaths: Vec<CellDeath> = Vec::new();

        // Cells live at the end of the only predecessor (an `if`/`match`)
        // that this branch never uses: they die on entry.
        if let [p] = preds[bi].as_slice() {
            if let Some((pterm @ (Term::Branch(..) | Term::Switch(..)), _)) = &rf.blocks[p.index()].end {
                let mut avail: BTreeSet<V> = BTreeSet::new();
                for e in lir_term_edges(pterm) {
                    avail.extend(&live_in[e.0.index()]);
                    avail.extend(&e.1);
                }
                let into_bi: BTreeSet<V> = lir_term_edges(pterm)
                    .into_iter()
                    .filter(|e| e.0.index() == bi)
                    .flat_map(|e| e.1.iter().copied())
                    .collect();
                for cv in avail {
                    if live_in[bi].contains(&cv)
                        || into_bi.contains(&cv)
                        || has_live_borrow_of(cv, &live_in[bi], &rf.borrow_owners)
                        || has_live_borrow_of(cv, &into_bi, &rf.borrow_owners)
                    {
                        continue;
                    }
                    let Some(layout) = reusable(rf, cv) else {
                        continue;
                    };
                    if pinned(rf, cv, &live_in[bi], &into_bi) {
                        held.push((bi, 0, cv, layout));
                        continue;
                    }
                    let span = rf.blocks[bi].insts.first().map_or(end_span, |i| i.2);
                    let scrutinee = matches!(pterm, Term::Switch(sv, ..) if *sv == cv);
                    deaths.push(CellDeath { at: None, cell: cv, layout, span, scrutinee });
                }
            }
        }

        // Cells whose last use (or last borrow) is an instruction of `bi`.
        for ji in 0..rf.blocks[bi].insts.len() {
            let (_, ref op, span) = rf.blocks[bi].insts[ji];
            let live_j = &live_after[bi][ji];
            let consumed_here = raw_op_consumed_set(op, layouts);
            let mut potential_owners = Vec::new();
            for uv in raw_op_uses(op) {
                if let Some(&ov) = rf.borrow_owners.get(&uv) {
                    potential_owners.push(ov);
                }
                potential_owners.push(uv);
            }
            for cv in potential_owners {
                if consumed_here.contains(&cv)
                    || live_j.contains(&cv)
                    || has_live_borrow_of(cv, live_j, &rf.borrow_owners)
                    || deaths.iter().any(|d| d.cell == cv)
                    || held.iter().any(|h| h.0 == bi && h.2 == cv)
                {
                    continue;
                }
                let Some(layout) = reusable(rf, cv) else {
                    continue;
                };
                if pinned(rf, cv, live_j, &BTreeSet::new()) {
                    held.push((bi, ji + 1, cv, layout));
                    continue;
                }
                deaths.push(CellDeath { at: Some(ji), cell: cv, layout, span, scrutinee: false });
            }
        }
        deaths.sort_by_key(|d| d.scrutinee);
        block_deaths[bi] = deaths;
    }

    // A pinned copy is the only reference to its cell once its owner's cell
    // is released, so it dies a second time there: at each death of its
    // owner below its own last use (later in the block, or in a block
    // reached from it through single-predecessor edges, where the copy is
    // still defined and unused). Pass 3 keeps the copy alive up to a
    // `DropReuse` placed there and drops it on the paths that leave early.
    // These deaths are offered constructions after all others (`late`).
    let below = |pb: usize, p_first: usize, qb: usize, q_first: usize| -> bool {
        if pb == qb {
            return q_first >= p_first;
        }
        let mut cur = qb;
        for _ in 0..REUSE_REGION_BLOCKS {
            let [up] = preds[cur].as_slice() else {
                return false;
            };
            let up = up.index();
            let through = match &rf.blocks[up].end {
                Some((Term::Invoke { ok, .. }, _))
                | Some((Term::Perform { ok, .. }, _))
                | Some((Term::ContClauseEnd { ok, .. }, _)) => ok.0.index() == cur,
                Some((Term::Jump(..) | Term::Branch(..) | Term::Switch(..), _)) => true,
                _ => false,
            };
            if !through {
                return false;
            }
            if up == pb {
                return true;
            }
            cur = up;
        }
        false
    };
    let mut released: BTreeMap<V, Vec<(usize, Option<usize>, SpanId)>> = BTreeMap::new();
    for (bi, deaths) in block_deaths.iter().enumerate() {
        for d in deaths {
            released.entry(d.cell).or_default().push((bi, d.at, d.span));
        }
    }
    let mut late: Vec<Vec<CellDeath>> = (0..n_blocks).map(|_| Vec::new()).collect();
    // Owners first: a copy of a pinned copy follows it to where that dies.
    held.sort_by_key(|&(_, _, cv, _)| copy_depth(cv));
    for (pb, p_first, cv, layout) in held {
        let points = copy_of.get(&cv).and_then(|owner| released.get(owner)).cloned().unwrap_or_default();
        for (qb, at, span) in points {
            if !below(pb, p_first, qb, at.map_or(0, |ji| ji + 1))
                || late[qb].iter().any(|d| d.cell == cv)
                || block_deaths[qb].iter().any(|d| d.cell == cv)
            {
                continue;
            }
            late[qb].push(CellDeath { at, cell: cv, layout, span, scrutinee: false });
            released.entry(cv).or_default().push((qb, at, span));
        }
    }

    // Four-tier priority so known-heap cells (dereferenced in their block,
    // `d.at.is_some()`) always claim reuse sites before unused entry deaths
    // (`d.at.is_none()`, which may be unit/immortal tags like `Nil` or
    // nullable outer variables), and within each tier same-block reuse runs
    // before innermost-first descendant propagation:
    //   Tier A1: `d.at.is_some()` same-block
    //   Tier A2: `d.at.is_some()` cross-block (innermost first)
    //   Tier B1: `d.at.is_none()` same-block
    //   Tier B2: `d.at.is_none()` cross-block (innermost first)
    let single_pred_depth = |mut cur: usize| -> usize {
        let mut depth = 0usize;
        let mut seen = BTreeSet::new();
        while preds[cur].len() == 1 {
            let p = preds[cur][0].index();
            if !seen.insert(p) {
                break;
            }
            depth += 1;
            cur = p;
        }
        depth
    };

    let mut run_tier = |want_used: bool, taken: &mut BTreeMap<(usize, usize), (V, Layout)>, insertions: &mut [Vec<(usize, V, Layout, V, SpanId)>], block_deaths: &mut [Vec<CellDeath>]| {
        // Same-block pass for this tier across all blocks first.
        let mut cross_deaths: Vec<Vec<CellDeath>> = (0..n_blocks).map(|_| Vec::new()).collect();
        for bi in 0..n_blocks {
            let mut keep = Vec::new();
            for d in std::mem::take(&mut block_deaths[bi]) {
                if d.at.is_some() != want_used {
                    keep.push(d);
                    continue;
                }
                let first = d.at.map_or(0, |ji| ji + 1);
                let mut matched_same = false;
                for &kj in sites[bi].iter().filter(|&&kj| kj >= first) {
                    if taken.contains_key(&(bi, kj)) {
                        continue;
                    }
                    let RawOp::ConstructHeap { layout: dst, fields, .. } = &rf.blocks[bi].insts[kj].1 else {
                        continue;
                    };
                    let dst = *dst;
                    if fields.is_empty()
                        || !layouts_reuse_compatible(layouts, d.layout, dst)
                        || fields.iter().any(|&(_, fv)| fv == d.cell)
                    {
                        continue;
                    }
                    let tv = rf.fresh_val(Val::owned(Rep::Token(dst)));
                    taken.insert((bi, kj), (tv, dst));
                    insertions[bi].push((first, tv, dst, d.cell, d.span));
                    matched_same = true;
                    break;
                }
                if !matched_same {
                    cross_deaths[bi].push(d);
                }
            }
            block_deaths[bi] = keep;
        }

        // Cross-block descendant propagation for this tier, innermost blocks first.
        let mut order: Vec<usize> = (0..n_blocks).filter(|&bi| !cross_deaths[bi].is_empty()).collect();
        order.sort_by_key(|&bi| (std::cmp::Reverse(single_pred_depth(bi)), std::cmp::Reverse(bi)));

        for bi in order {
            let mut parent: BTreeMap<usize, usize> = BTreeMap::new();
            let mut region: Vec<usize> = Vec::new();
            let mut frontier: VecDeque<usize> = VecDeque::from([bi]);
            while let Some(cur) = frontier.pop_front() {
                let nexts: Vec<B> = match &rf.blocks[cur].end {
                    Some((Term::Invoke { ok, .. }, _))
                    | Some((Term::Perform { ok, .. }, _))
                    | Some((Term::ContClauseEnd { ok, .. }, _)) => vec![ok.0],
                    Some((Term::Jump(e), _)) => vec![e.0],
                    Some((Term::Branch(_, a, b), _)) => vec![a.0, b.0],
                    Some((Term::Switch(_, arms, def), _)) => arms.iter().map(|(_, e)| e.0).chain(std::iter::once(def.0)).collect(),
                    _ => vec![],
                };
                for next in nexts {
                    let ni = next.index();
                    if region.len() >= REUSE_REGION_BLOCKS
                        || ni == bi
                        || preds[ni].len() != 1
                        || parent.contains_key(&ni)
                        || rf.blocks[ni].end.is_none()
                    {
                        continue;
                    }
                    parent.insert(ni, cur);
                    region.push(ni);
                    frontier.push_back(ni);
                }
            }
            if region.is_empty() {
                continue;
            }
            for d in std::mem::take(&mut cross_deaths[bi]) {
                let first = d.at.map_or(0, |ji| ji + 1);
                let mut tok: Option<V> = None;
                // Region blocks at or below a block where this token is
                // consumed. The region is in breadth-first order, so a
                // block's parent is settled before the block is looked at.
                let mut spent: BTreeSet<usize> = BTreeSet::new();
                for &kb in &region {
                    if parent.get(&kb).is_some_and(|up| spent.contains(up)) {
                        spent.insert(kb);
                        continue;
                    }
                    for &kj in &sites[kb] {
                        if taken.contains_key(&(kb, kj)) {
                            continue;
                        }
                        let RawOp::ConstructHeap { layout: dst, fields, .. } = &rf.blocks[kb].insts[kj].1 else {
                            continue;
                        };
                        let dst = *dst;
                        if fields.is_empty()
                            || !layouts_reuse_compatible(layouts, d.layout, dst)
                            || fields.iter().any(|&(_, fv)| fv == d.cell)
                        {
                            continue;
                        }
                        let tv = *tok.get_or_insert_with(|| rf.fresh_val(Val::owned(Rep::Token(dst))));
                        taken.insert((kb, kj), (tv, dst));
                        spent.insert(kb);
                        break;
                    }
                }
                if let Some(tv) = tok {
                    let Rep::Token(tl) = rf.vals[tv.index()].rep else { unreachable!() };
                    insertions[bi].push((first, tv, tl, d.cell, d.span));
                }
            }
        }
    };

    run_tier(true, &mut taken, &mut insertions, &mut block_deaths);
    run_tier(false, &mut taken, &mut insertions, &mut block_deaths);
    run_tier(true, &mut taken, &mut insertions, &mut late);
    run_tier(false, &mut taken, &mut insertions, &mut late);

    // Apply: constructions become `AllocReuse`, then the `DropReuse`s go in
    // (highest index first, so earlier indices stay valid).
    for (&(kb, kj), &(tv, dst)) in &taken {
        if let RawOp::ConstructHeap { tag, fields, .. } = &rf.blocks[kb].insts[kj].1 {
            rf.blocks[kb].insts[kj].1 = RawOp::Lir(Op::AllocReuse(dst, tv, *tag, fields.clone()));
        }
    }
    for (bi, mut ins) in insertions.into_iter().enumerate() {
        ins.sort_by_key(|&(idx, _, _, cell, _)| (idx, copy_depth(cell)));
        for (idx, tv, tl, cell, span) in ins.into_iter().rev() {
            rf.blocks[bi].insts.insert(idx, (vec![tv], RawOp::Lir(Op::DropReuse(tl, cell)), span));
        }
    }

    // Lower any remaining unmatched RawOp::ConstructHeap into Op::Pack or Op::AllocTag!
    for blk in &mut rf.blocks {
        for (_, op, _) in &mut blk.insts {
            if let RawOp::ConstructHeap {
                layout,
                tag,
                fields,
            } = op
            {
                let d = &layouts[layout.index()];
                if d.tag_slots.len() == 1 && fields.len() == d.fields.len() {
                    let ordered: Vec<V> = fields.iter().map(|&(_, v)| v).collect();
                    *op = RawOp::Lir(Op::Pack(*layout, ordered));
                } else {
                    *op = RawOp::Lir(Op::AllocTag(*layout, *tag, fields.clone()));
                }
            }
        }
    }
}

fn raw_op_consumed_set(op: &RawOp, layouts: &[LayoutDef]) -> BTreeSet<V> {
    let mut set = BTreeSet::new();
    match op {
        RawOp::ConstructHeap { layout, fields, .. } => {
            let d = &layouts[layout.index()];
            for &(idx, v) in fields {
                if d.fields[idx as usize].mode == Mode::Owned {
                    set.insert(v);
                }
            }
        }
        RawOp::Lir(o) => match o {
            Op::Pack(k, vs) => {
                let d = &layouts[k.index()];
                for (&v, w) in vs.iter().zip(&d.fields) {
                    if w.mode == Mode::Owned {
                        set.insert(v);
                    }
                }
            }
            Op::AllocTag(k, _, kvs) => {
                let d = &layouts[k.index()];
                for &(idx, v) in kvs {
                    if d.fields[idx as usize].mode == Mode::Owned {
                        set.insert(v);
                    }
                }
            }
            Op::AllocReuse(k, tok, _, kvs) => {
                set.insert(*tok);
                let d = &layouts[k.index()];
                for &(idx, v) in kvs {
                    if d.fields[idx as usize].mode == Mode::Owned {
                        set.insert(v);
                    }
                }
            }
            Op::Drop(v)
            | Op::DropReuse(_, v)
            | Op::FreeToken(v)
            | Op::Unbox(_, v) => {
                set.insert(*v);
            }
            Op::Box(k, v) => {
                if layouts[k.index()].kind == LayoutKind::Heap {
                    set.insert(*v);
                }
            }
            Op::PushPrompt { state: Some(v), .. }
            | Op::AbortPrompt { packet: Some(v), .. } => {
                set.insert(*v);
            }
            Op::PromptResume { value, state, .. } => {
                set.insert(*value);
                if let Some(sv) = state {
                    set.insert(*sv);
                }
            }
            Op::TapePush { caps, .. }
            | Op::StorePromptCaps(_, _, caps)
            | Op::ArmFinally(_, _, caps)
            | Op::Call(_, caps) => {
                set.extend(caps.iter().copied());
            }
            Op::TapeFold { value, .. } | Op::ContResumeState(value) => {
                set.insert(*value);
            }
            Op::YieldStart { args, .. } => {
                set.extend(args.iter().copied());
            }
            Op::MakeClosure { env, caps, .. } => {
                let d = &layouts[env.index()];
                for (&v, w) in caps.iter().zip(&d.fields) {
                    if w.mode == Mode::Owned {
                        set.insert(v);
                    }
                }
            }
            Op::RtCall(rop, vs) => {
                if let Some(spec) = rt_op_spec(*rop) {
                    for (&v, &(_, m)) in vs.iter().zip(&spec.params) {
                        if m == Mode::Owned {
                            set.insert(v);
                        }
                    }
                }
            }
            _ => {}
        },
    }
    set
}

// ============================================================================
// Pass 3: Perceus Ownership Insertion (`Dup` / `Drop` / `FreeToken`)
// ============================================================================

fn target_sig_lookup(
    t: &Target,
    sigs: &[Signature],
    def_sigs: &BTreeMap<Sym, (Sig, bool)>,
    funcs: &BTreeMap<Sym, Fun>,
    externs: &BTreeMap<Sym, Sig>,
) -> Option<Signature> {
    match t {
        Target::Direct(sym) => def_sigs
            .get(sym)
            .map(|(s, _)| sigs[s.index()].clone())
            .or_else(|| funcs.get(sym).map(|f| sigs[f.sig.index()].clone())),
        Target::Extern(sym) => externs.get(sym).map(|s| sigs[s.index()].clone()),
        Target::Prim(p) => primitive(*p).map(|pr| pr.sig),
        Target::Closure(_, sid) => sigs.get(sid.index()).cloned(),
    }
}

fn is_cold_trap_block(blocks: &[Block], b: B) -> bool {
    let blk = &blocks[b.index()];
    blk.cold && blk.insts.is_empty() && matches!(blk.end.0, Term::Trap(..))
}

fn emit_cleanup_op(vals: &[Val], v: V, span: SpanId) -> (Vec<V>, Op, SpanId) {
    if matches!(vals[v.index()].rep, Rep::Token(_)) {
        (vec![], Op::FreeToken(v), span)
    } else {
        (vec![], Op::Drop(v), span)
    }
}

fn insert_perceus_rc(
    rf: RawFun,
    sigs: &[Signature],
    handlers: &[HandlerDesc],
    def_sigs: &BTreeMap<Sym, (Sig, bool)>,
    funcs: &BTreeMap<Sym, Fun>,
    externs: &BTreeMap<Sym, Sig>,
) -> Fun {
    let mut vals = rf.vals;
    let borrow_owners = rf.borrow_owners;
    let mut blocks: Vec<Block> = rf
        .blocks
        .into_iter()
        .map(|rb| Block {
            params: rb.params,
            insts: rb
                .insts
                .into_iter()
                .map(|(outs, op, sp)| match op {
                    RawOp::Lir(o) => (outs, o, sp),
                    RawOp::ConstructHeap { .. } => unreachable!("ConstructHeap already lowered"),
                })
                .collect(),
            end: rb.end.expect("every reachable block must be terminated"),
            cold: rb.cold,
        })
        .collect();

    // Backwards liveness across all blocks (ignoring cold Trap blocks' non-uses).
    let n = blocks.len();
    let mut live_in = vec![BTreeSet::new(); n];
    let mut live_after = vec![vec![]; n];
    loop {
        // In-place (Gauss-Seidel) updates: a few passes, not one per block of a chain.
        let mut changed = false;
        for bi in (0..n).rev() {
            let blk = &blocks[bi];
            let mut live = BTreeSet::new();
            for e in lir_term_edges(&blk.end.0) {
                live.extend(&live_in[e.0.index()]);
            }
            live.extend(lir_term_uses(&blk.end.0));
            let mut after = vec![BTreeSet::new(); blk.insts.len()];
            for (ji, (outs, op, _)) in blk.insts.iter().enumerate().rev() {
                after[ji] = live.clone();
                for o in outs {
                    live.remove(o);
                }
                live.extend(lir_op_uses(op));
            }
            for p in &blk.params {
                live.remove(p);
            }
            if live_in[bi] != live {
                live_in[bi] = live;
                changed = true;
            }
            live_after[bi] = after;
        }
        if !changed {
            break;
        }
    }

    let is_owned = |vals: &[Val], v: V| vals[v.index()].mode == Mode::Owned;

    // Collect newly created edge trampoline blocks to append after processing original blocks.
    let mut trampolines: Vec<Block> = Vec::new();
    let orig_n = blocks.len();

    for bi in 0..orig_n {
        if is_cold_trap_block(&blocks, B(bi as u32)) {
            continue;
        }

        // OwnedIn(b) = (live_in[b] ∩ Owned) ∪ OwnedParams(b).
        let mut owned: BTreeSet<V> = live_in[bi]
            .iter()
            .copied()
            .filter(|&v| is_owned(&vals, v))
            .collect();
        for &p in &blocks[bi].params {
            if is_owned(&vals, p) {
                owned.insert(p);
            }
        }

        let old_insts = std::mem::take(&mut blocks[bi].insts);
        let term_span = blocks[bi].end.1;
        let mut new_insts: Vec<(Vec<V>, Op, SpanId)> = Vec::with_capacity(old_insts.len() + 4);

        // Compute live-before-first-inst to immediately drop unused owned block parameters.
        let mut live_before_inst0: BTreeSet<V> = BTreeSet::new();
        if let Some((outs0, op0, _)) = old_insts.first() {
            live_before_inst0.extend(&live_after[bi][0]);
            for o in outs0 {
                live_before_inst0.remove(o);
            }
            live_before_inst0.extend(lir_op_uses(op0));
        } else {
            for e in lir_term_edges(&blocks[bi].end.0) {
                live_before_inst0.extend(&live_in[e.0.index()]);
            }
            live_before_inst0.extend(lir_term_uses(&blocks[bi].end.0));
        }

        let dead_params: Vec<V> = blocks[bi]
            .params
            .iter()
            .copied()
            .filter(|&p| {
                is_owned(&vals, p)
                    && !live_before_inst0.contains(&p)
                    && !has_live_borrow_of(p, &live_before_inst0, &borrow_owners)
            })
            .collect();
        for dp in dead_params {
            if owned.remove(&dp) {
                new_insts.push(emit_cleanup_op(&vals, dp, term_span));
            }
        }

        // Walk instructions forward, inserting Dup before non-last consuming uses
        // and Drop/FreeToken right after any owned value becomes dead!
        for (ji, (outs, mut op, span)) in old_insts.into_iter().enumerate() {
            let live_j = &live_after[bi][ji];

            // Handle consuming operands of `op`.
            rewrite_consuming_op_operands(
                &mut op,
                &mut vals,
                &mut owned,
                live_j,
                &borrow_owners,
                sigs,
                handlers,
                def_sigs,
                funcs,
                externs,
                span,
                &mut new_insts,
            );

            // Emit instruction.
            new_insts.push((outs.clone(), op, span));

            // Add newly defined owned values.
            for &o in &outs {
                if is_owned(&vals, o) {
                    owned.insert(o);
                }
            }

            // Drop any owned value that is no longer live (and has no live borrow) after `ji`!
            let dead_now: Vec<V> = owned
                .iter()
                .copied()
                .filter(|&v| {
                    !live_j.contains(&v) && !has_live_borrow_of(v, live_j, &borrow_owners)
                })
                .collect();
            for dv in dead_now {
                owned.remove(&dv);
                new_insts.push(emit_cleanup_op(&vals, dv, span));
            }
        }

        // Handle terminator!
        let mut term = blocks[bi].end.0.clone();
        let term_reads: BTreeSet<V> = lir_term_uses(&term).into_iter().collect();
        match &mut term {
            Term::Trap(..) => {}
            Term::ClaimYield {
                arms, unmatched, ..
            } => {
                let edges: Vec<&Edge> = arms
                    .iter()
                    .map(|(_, _, e)| e)
                    .chain(std::iter::once(&*unmatched))
                    .collect();
                drop_unused_before_branch(
                    &owned,
                    &edges,
                    None,
                    &blocks,
                    &live_in,
                    &vals,
                    term_span,
                    &mut new_insts,
                    |rem| rem,
                );
                let mut cur_owned = owned;
                prune_owned_for_edges(&mut cur_owned, &edges, None, &blocks, &live_in);
                for (_, _, e) in arms.iter_mut() {
                    // Every parameter of an arm block is delivered implicitly.
                    let implicits: Vec<Val> = blocks[e.0.index()]
                        .params
                        .iter()
                        .map(|p| vals[p.index()])
                        .collect();
                    reconcile_multi_edge(
                        e,
                        &implicits,
                        &cur_owned,
                        &blocks,
                        &live_in,
                        &mut vals,
                        &borrow_owners,
                        orig_n,
                        &mut trampolines,
                        term_span,
                    );
                }
                reconcile_multi_edge(
                    unmatched,
                    &[],
                    &cur_owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
            }
            Term::Return(v) => {
                if is_owned(&vals, *v) {
                    owned.remove(v);
                }
                let rem: Vec<V> = owned.iter().copied().collect();
                for dv in rem {
                    owned.remove(&dv);
                    new_insts.push(emit_cleanup_op(&vals, dv, term_span));
                }
            }
            Term::Propagate => {
                let rem: Vec<V> = owned.iter().copied().collect();
                for dv in rem {
                    owned.remove(&dv);
                    new_insts.push(emit_cleanup_op(&vals, dv, term_span));
                }
            }
            Term::TailCall(callee, args) => {
                let callee_sig = target_sig_lookup(callee, sigs, def_sigs, funcs, externs);
                let empty_live = BTreeSet::new();
                rewrite_call_args_owned(
                    args,
                    callee_sig.as_ref(),
                    &mut vals,
                    &mut owned,
                    &empty_live,
                    &borrow_owners,
                    term_span,
                    &mut new_insts,
                );
                let rem: Vec<V> = owned.iter().copied().collect();
                for dv in rem {
                    owned.remove(&dv);
                    new_insts.push(emit_cleanup_op(&vals, dv, term_span));
                }
            }
            Term::Jump(edge) => {
                let dst_live = &live_in[edge.0.index()];
                let mut edge_owned = owned.clone();
                let mut edge_ops = Vec::new();
                reconcile_edge_args(
                    &mut edge.1,
                    &mut vals,
                    &mut edge_owned,
                    dst_live,
                    &borrow_owners,
                    term_span,
                    &mut edge_ops,
                );
                let drops: Vec<V> = edge_owned
                    .iter()
                    .copied()
                    .filter(|v| !dst_live.contains(v))
                    .collect();
                for dv in drops {
                    edge_ops.push(emit_cleanup_op(&vals, dv, term_span));
                }
                new_insts.extend(edge_ops);
            }
            Term::Invoke {
                callee,
                args,
                ok,
                abort,
                ..
            } => {
                let callee_sig = target_sig_lookup(callee, sigs, def_sigs, funcs, externs);
                let ok_res_val = callee_sig
                    .as_ref()
                    .map(|s| s.result)
                    .unwrap_or(Val::copy(Rep::Unit));
                let mut live_after_call = BTreeSet::new();
                if !is_cold_trap_block(&blocks, ok.0) {
                    live_after_call.extend(&live_in[ok.0.index()]);
                    live_after_call.extend(&ok.1);
                }
                if !is_cold_trap_block(&blocks, abort.0) {
                    live_after_call.extend(&live_in[abort.0.index()]);
                    live_after_call.extend(&abort.1);
                }
                // The closure cell stays alive across the call; successors drop it.
                if let Target::Closure(c, _) = callee {
                    live_after_call.insert(*c);
                }
                rewrite_call_args_owned(
                    args,
                    callee_sig.as_ref(),
                    &mut vals,
                    &mut owned,
                    &live_after_call,
                    &borrow_owners,
                    term_span,
                    &mut new_insts,
                );
                // rc2 (Fable H1): an owner whose loan the call itself reads
                // (a borrowed argument) outlives the call: the ok and abort
                // edges drop it (and a suspension saves it in the frame).
                let pre_drops: Vec<V> = owned
                    .iter()
                    .copied()
                    .filter(|v| !live_after_call.contains(v) && !has_live_borrow_of(*v, &term_reads, &borrow_owners))
                    .collect();
                for dv in pre_drops {
                    owned.remove(&dv);
                    new_insts.push(emit_cleanup_op(&vals, dv, term_span));
                }
                reconcile_multi_edge(
                    ok,
                    &[ok_res_val],
                    &owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
                reconcile_multi_edge(
                    abort,
                    &[],
                    &owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
            }
            Term::Perform {
                args,
                result,
                ok,
                abort,
                ..
            } => {
                let mut live_after_call = BTreeSet::new();
                if !is_cold_trap_block(&blocks, ok.0) {
                    live_after_call.extend(&live_in[ok.0.index()]);
                    live_after_call.extend(&ok.1);
                }
                if !is_cold_trap_block(&blocks, abort.0) {
                    live_after_call.extend(&live_in[abort.0.index()]);
                    live_after_call.extend(&abort.1);
                }
                // Perform consumes all Owned args.
                let arg_len = args.len();
                for idx in 0..arg_len {
                    let av = args[idx];
                    if is_owned(&vals, av) {
                        let used_again = live_after_call.contains(&av)
                            || args[idx + 1..].contains(&av)
                            || has_live_borrow_of(av, &live_after_call, &borrow_owners);
                        if used_again {
                            let dup_v = V(vals.len() as u32);
                            vals.push(vals[av.index()]);
                            new_insts.push((vec![dup_v], Op::Dup(av), term_span));
                            args[idx] = dup_v;
                        } else {
                            owned.remove(&av);
                        }
                    }
                }
                // rc2 (Fable H1): an owner whose loan the call itself reads
                // (a borrowed argument) outlives the call: the ok and abort
                // edges drop it (and a suspension saves it in the frame).
                let pre_drops: Vec<V> = owned
                    .iter()
                    .copied()
                    .filter(|v| !live_after_call.contains(v) && !has_live_borrow_of(*v, &term_reads, &borrow_owners))
                    .collect();
                for dv in pre_drops {
                    owned.remove(&dv);
                    new_insts.push(emit_cleanup_op(&vals, dv, term_span));
                }
                let res_val = *result;
                reconcile_multi_edge(
                    ok,
                    &[res_val],
                    &owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
                reconcile_multi_edge(
                    abort,
                    &[],
                    &owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
            }
            Term::ContClauseEnd {
                k,
                answer,
                result,
                ok,
                abort,
                ..
            } => {
                let mut live_after_call = BTreeSet::new();
                if !is_cold_trap_block(&blocks, ok.0) {
                    live_after_call.extend(&live_in[ok.0.index()]);
                    live_after_call.extend(&ok.1);
                }
                if !is_cold_trap_block(&blocks, abort.0) {
                    live_after_call.extend(&live_in[abort.0.index()]);
                    live_after_call.extend(&abort.1);
                }
                if let Some(av) = answer.as_mut() {
                    let cur = *av;
                    if is_owned(&vals, cur) {
                        let used_again = live_after_call.contains(&cur)
                            || has_live_borrow_of(cur, &live_after_call, &borrow_owners);
                        if used_again {
                            let dup_v = V(vals.len() as u32);
                            vals.push(vals[cur.index()]);
                            new_insts.push((vec![dup_v], Op::Dup(cur), term_span));
                            *av = dup_v;
                        } else {
                            owned.remove(&cur);
                        }
                    }
                }
                let k_val = *k;
                let pre_drops: Vec<V> = owned
                    .iter()
                    .copied()
                    .filter(|v| {
                        *v != k_val
                            && !live_after_call.contains(v)
                            && !has_live_borrow_of(*v, &term_reads, &borrow_owners)
                    })
                    .collect();
                for dv in pre_drops {
                    owned.remove(&dv);
                    new_insts.push(emit_cleanup_op(&vals, dv, term_span));
                }
                let res_val = *result;
                reconcile_multi_edge(
                    ok,
                    &[res_val],
                    &owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
                reconcile_multi_edge(
                    abort,
                    &[],
                    &owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
            }
            Term::Branch(_, e1, e2) => {
                drop_unused_before_branch(&owned, &[e1, e2], None, &blocks, &live_in, &vals, term_span, &mut new_insts, |rem| rem);
                let mut cur_owned = owned;
                prune_owned_for_edges(&mut cur_owned, &[e1, e2], None, &blocks, &live_in);
                reconcile_multi_edge(
                    e1,
                    &[],
                    &cur_owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
                reconcile_multi_edge(
                    e2,
                    &[],
                    &cur_owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
            }
            Term::Switch(scrut, arms, def) => {
                let mut all_edges: Vec<&Edge> = arms.iter().map(|(_, e)| e).collect();
                all_edges.push(def);
                let keep_scrut = is_owned(&vals, *scrut).then_some(*scrut);
                drop_unused_before_branch(
                    &owned,
                    &all_edges,
                    keep_scrut,
                    &blocks,
                    &live_in,
                    &vals,
                    term_span,
                    &mut new_insts,
                    |rem| rem,
                );
                let mut cur_owned = owned;
                prune_owned_for_edges(&mut cur_owned, &all_edges, keep_scrut, &blocks, &live_in);
                for (_, arm_e) in arms.iter_mut() {
                    reconcile_multi_edge(
                        arm_e,
                        &[],
                        &cur_owned,
                        &blocks,
                        &live_in,
                        &mut vals,
                        &borrow_owners,
                        orig_n,
                        &mut trampolines,
                        term_span,
                    );
                }
                reconcile_multi_edge(
                    def,
                    &[],
                    &cur_owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
            }
            Term::ClaimAbort {
                matched, unmatched, ..
            } => {
                drop_unused_before_branch(
                    &owned,
                    &[matched, unmatched],
                    None,
                    &blocks,
                    &live_in,
                    &vals,
                    term_span,
                    &mut new_insts,
                    |rem| rem,
                );
                let mut cur_owned = owned;
                prune_owned_for_edges(&mut cur_owned, &[matched, unmatched], None, &blocks, &live_in);
                reconcile_multi_edge(
                    matched,
                    &[Val::copy(Rep::I32), Val::owned(Rep::Erased)],
                    &cur_owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
                reconcile_multi_edge(
                    unmatched,
                    &[],
                    &cur_owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
            }
            Term::GuardDescriptor {
                value,
                matched,
                unmatched,
                ..
            } => {
                let keep_val = is_owned(&vals, *value).then_some(*value);
                drop_unused_before_branch(
                    &owned,
                    &[matched, unmatched],
                    keep_val,
                    &blocks,
                    &live_in,
                    &vals,
                    term_span,
                    &mut new_insts,
                    |rem| rem,
                );
                let mut cur_owned = owned;
                prune_owned_for_edges(&mut cur_owned, &[matched, unmatched], keep_val, &blocks, &live_in);
                reconcile_multi_edge(
                    matched,
                    &[],
                    &cur_owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
                reconcile_multi_edge(
                    unmatched,
                    &[],
                    &cur_owned,
                    &blocks,
                    &live_in,
                    &mut vals,
                    &borrow_owners,
                    orig_n,
                    &mut trampolines,
                    term_span,
                );
            }
        }

        blocks[bi].insts = new_insts;
        blocks[bi].end.0 = term;
    }

    blocks.extend(trampolines);
    Fun {
        sig: rf.sig,
        entry: rf.entry,
        vals,
        blocks,
    }
}

#[allow(clippy::too_many_arguments)]
fn drop_unused_before_branch<F: Fn(V) -> V>(
    owned: &BTreeSet<V>,
    edges: &[&Edge],
    keep: Option<V>,
    blocks: &[Block],
    live_in: &[BTreeSet<V>],
    vals: &[Val],
    span: SpanId,
    out: &mut Vec<(Vec<V>, Op, SpanId)>,
    _id: F,
) {
    let mut needed = BTreeSet::new();
    if let Some(k) = keep {
        needed.insert(k);
    }
    for e in edges {
        if !is_cold_trap_block(blocks, e.0) {
            needed.extend(&live_in[e.0.index()]);
            needed.extend(&e.1);
        }
    }
    for &v in owned {
        if !needed.contains(&v) {
            out.push(emit_cleanup_op(vals, v, span));
        }
    }
}

fn prune_owned_for_edges(
    owned: &mut BTreeSet<V>,
    edges: &[&Edge],
    keep: Option<V>,
    blocks: &[Block],
    live_in: &[BTreeSet<V>],
) {
    let mut needed = BTreeSet::new();
    if let Some(k) = keep {
        needed.insert(k);
    }
    for e in edges {
        if !is_cold_trap_block(blocks, e.0) {
            needed.extend(&live_in[e.0.index()]);
            needed.extend(&e.1);
        }
    }
    owned.retain(|v| needed.contains(v));
}

#[allow(clippy::too_many_arguments)]
fn reconcile_edge_args(
    args: &mut [V],
    vals: &mut Vec<Val>,
    edge_owned: &mut BTreeSet<V>,
    dst_live: &BTreeSet<V>,
    borrow_owners: &BTreeMap<V, V>,
    span: SpanId,
    ops: &mut Vec<(Vec<V>, Op, SpanId)>,
) {
    let len = args.len();
    for i in 0..len {
        let v = args[i];
        if vals[v.index()].mode == Mode::Owned {
            let used_again = dst_live.contains(&v)
                || args[i + 1..].contains(&v)
                || has_live_borrow_of(v, dst_live, borrow_owners);
            if used_again {
                let dup_v = V(vals.len() as u32);
                vals.push(vals[v.index()]);
                ops.push((vec![dup_v], Op::Dup(v), span));
                args[i] = dup_v;
            } else {
                edge_owned.remove(&v);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn reconcile_multi_edge(
    edge: &mut Edge,
    implicits: &[Val],
    avail_owned: &BTreeSet<V>,
    blocks: &[Block],
    live_in: &[BTreeSet<V>],
    vals: &mut Vec<Val>,
    borrow_owners: &BTreeMap<V, V>,
    orig_n: usize,
    trampolines: &mut Vec<Block>,
    span: SpanId,
) {
    if is_cold_trap_block(blocks, edge.0) {
        return;
    }
    let dst_live = &live_in[edge.0.index()];
    let mut edge_owned = avail_owned.clone();
    let mut new_args = edge.1.clone();
    let mut ops = Vec::new();
    reconcile_edge_args(
        &mut new_args,
        vals,
        &mut edge_owned,
        dst_live,
        borrow_owners,
        span,
        &mut ops,
    );
    let drops: Vec<V> = edge_owned
        .iter()
        .copied()
        .filter(|v| !dst_live.contains(v))
        .collect();
    for dv in drops {
        ops.push(emit_cleanup_op(vals, dv, span));
    }
    if ops.is_empty() {
        return;
    }
    // Insert edge-splitting trampoline block carrying any implicit parameters.
    let mut tramp_params = Vec::with_capacity(implicits.len());
    for &iv in implicits {
        let pv = V(vals.len() as u32);
        vals.push(iv);
        tramp_params.push(pv);
    }
    let mut jump_args = Vec::with_capacity(tramp_params.len() + new_args.len());
    jump_args.extend(&tramp_params);
    jump_args.extend(new_args);

    let tramp_b = B((orig_n + trampolines.len()) as u32);
    let orig_dst = edge.0;
    trampolines.push(Block {
        params: tramp_params,
        insts: ops,
        end: (Term::Jump((orig_dst, jump_args)), span),
        cold: false,
    });
    edge.0 = tramp_b;
    edge.1.clear();
}

#[allow(clippy::too_many_arguments)]
fn rewrite_call_args_owned(
    args: &mut [V],
    callee_sig: Option<&Signature>,
    vals: &mut Vec<Val>,
    owned: &mut BTreeSet<V>,
    live_after: &BTreeSet<V>,
    borrow_owners: &BTreeMap<V, V>,
    span: SpanId,
    out: &mut Vec<(Vec<V>, Op, SpanId)>,
) {
    let len = args.len();
    for idx in 0..len {
        let v = args[idx];
        let param_consumes = callee_sig
            .and_then(|s| s.params.get(idx))
            .is_some_and(|w| w.mode == Mode::Owned);
        if param_consumes && vals[v.index()].mode == Mode::Owned {
            let used_again = live_after.contains(&v)
                || args[idx + 1..].contains(&v)
                || has_live_borrow_of(v, live_after, borrow_owners);
            if used_again {
                let dup_v = V(vals.len() as u32);
                vals.push(vals[v.index()]);
                out.push((vec![dup_v], Op::Dup(v), span));
                args[idx] = dup_v;
            } else {
                owned.remove(&v);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn consume_or_dup_single(
    v: &mut V,
    other_remaining: &[V],
    vals: &mut Vec<Val>,
    owned: &mut BTreeSet<V>,
    live_after: &BTreeSet<V>,
    borrow_owners: &BTreeMap<V, V>,
    span: SpanId,
    out: &mut Vec<(Vec<V>, Op, SpanId)>,
) {
    let cur = *v;
    if vals[cur.index()].mode != Mode::Owned {
        return;
    }
    let used_again = live_after.contains(&cur)
        || other_remaining.contains(&cur)
        || has_live_borrow_of(cur, live_after, borrow_owners);
    if used_again {
        let dup_v = V(vals.len() as u32);
        vals.push(vals[cur.index()]);
        out.push((vec![dup_v], Op::Dup(cur), span));
        *v = dup_v;
    } else {
        owned.remove(&cur);
    }
}

#[allow(clippy::too_many_arguments)]
fn rewrite_consuming_op_operands(
    op: &mut Op,
    vals: &mut Vec<Val>,
    owned: &mut BTreeSet<V>,
    live_after: &BTreeSet<V>,
    borrow_owners: &BTreeMap<V, V>,
    sigs: &[Signature],
    handlers: &[HandlerDesc],
    def_sigs: &BTreeMap<Sym, (Sig, bool)>,
    funcs: &BTreeMap<Sym, Fun>,
    externs: &BTreeMap<Sym, Sig>,
    span: SpanId,
    out: &mut Vec<(Vec<V>, Op, SpanId)>,
) {
    match op {
        Op::Pack(_, vs) => {
            let len = vs.len();
            for i in 0..len {
                let rest: Vec<V> = vs[i + 1..].to_vec();
                consume_or_dup_single(
                    &mut vs[i],
                    &rest,
                    vals,
                    owned,
                    live_after,
                    borrow_owners,
                    span,
                    out,
                );
            }
        }
        Op::AllocTag(_, _, kvs) => {
            let len = kvs.len();
            for i in 0..len {
                let rest: Vec<V> = kvs[i + 1..].iter().map(|&(_, v)| v).collect();
                consume_or_dup_single(
                    &mut kvs[i].1,
                    &rest,
                    vals,
                    owned,
                    live_after,
                    borrow_owners,
                    span,
                    out,
                );
            }
        }
        Op::AllocReuse(_, tok, _, kvs) => {
            // Token is strictly linear (never duped).
            owned.remove(tok);
            let len = kvs.len();
            for i in 0..len {
                let rest: Vec<V> = kvs[i + 1..].iter().map(|&(_, v)| v).collect();
                consume_or_dup_single(
                    &mut kvs[i].1,
                    &rest,
                    vals,
                    owned,
                    live_after,
                    borrow_owners,
                    span,
                    out,
                );
            }
        }
        Op::Box(_, v) | Op::Unbox(_, v) | Op::TapeFold { value: v, .. } => {
            consume_or_dup_single(v, &[], vals, owned, live_after, borrow_owners, span, out);
        }
        Op::Drop(v) | Op::DropReuse(_, v) | Op::FreeToken(v) => {
            owned.remove(v);
        }
        Op::PushPrompt {
            handler,
            state: Some(sv),
            ..
        } => {
            if handlers[handler.index()]
                .state
                .is_some_and(|w| w.mode == Mode::Owned)
            {
                consume_or_dup_single(sv, &[], vals, owned, live_after, borrow_owners, span, out);
            }
        }
        Op::PromptResume {
            handler,
            value,
            state,
            ..
        } => {
            let state_consumes = handlers[handler.index()]
                .state
                .is_some_and(|w| w.mode == Mode::Owned);
            if let Some(sv) = state.as_mut() {
                if state_consumes {
                    let other = [*value];
                    consume_or_dup_single(
                        sv,
                        &other,
                        vals,
                        owned,
                        live_after,
                        borrow_owners,
                        span,
                        out,
                    );
                }
            }
            consume_or_dup_single(
                value,
                &[],
                vals,
                owned,
                live_after,
                borrow_owners,
                span,
                out,
            );
        }
        Op::TapePush { caps, .. } | Op::StorePromptCaps(_, _, caps) => {
            let len = caps.len();
            for i in 0..len {
                let rest: Vec<V> = caps[i + 1..].to_vec();
                consume_or_dup_single(
                    &mut caps[i],
                    &rest,
                    vals,
                    owned,
                    live_after,
                    borrow_owners,
                    span,
                    out,
                );
            }
        }
        Op::AbortPrompt {
            packet: Some(pkt), ..
        }
        | Op::ContResumeState(pkt) => {
            consume_or_dup_single(pkt, &[], vals, owned, live_after, borrow_owners, span, out);
        }
        Op::YieldStart { args, .. } => {
            let len = args.len();
            for i in 0..len {
                let rest: Vec<V> = args[i + 1..].to_vec();
                consume_or_dup_single(
                    &mut args[i],
                    &rest,
                    vals,
                    owned,
                    live_after,
                    borrow_owners,
                    span,
                    out,
                );
            }
        }
        Op::ArmFinally(_, fin, args) => {
            let target = if externs.contains_key(fin) { Target::Extern(fin.clone()) } else { Target::Direct(fin.clone()) };
            let callee_sig = target_sig_lookup(&target, sigs, def_sigs, funcs, externs);
            rewrite_call_args_owned(
                args,
                callee_sig.as_ref(),
                vals,
                owned,
                live_after,
                borrow_owners,
                span,
                out,
            );
        }
        Op::Call(target, args) => {
            let callee_sig = target_sig_lookup(target, sigs, def_sigs, funcs, externs);
            // A closure callee is borrowed for the call: arguments may not consume it.
            let mut live_ext;
            let live = if let Target::Closure(c, _) = target {
                live_ext = live_after.clone();
                live_ext.insert(*c);
                &live_ext
            } else {
                live_after
            };
            rewrite_call_args_owned(
                args,
                callee_sig.as_ref(),
                vals,
                owned,
                live,
                borrow_owners,
                span,
                out,
            );
        }
        Op::MakeClosure { caps, .. } => {
            let len = caps.len();
            for i in 0..len {
                let rest: Vec<V> = caps[i + 1..].to_vec();
                consume_or_dup_single(
                    &mut caps[i],
                    &rest,
                    vals,
                    owned,
                    live_after,
                    borrow_owners,
                    span,
                    out,
                );
            }
        }
        Op::RtCall(rop, args) => {
            if let Some(spec) = rt_op_spec(*rop) {
                let pseudo = Signature::normal(
                    spec.params
                        .iter()
                        .map(|&(_, m)| Val { rep: Rep::Unit, mode: m })
                        .collect(),
                    Val::copy(Rep::Unit),
                );
                rewrite_call_args_owned(
                    args,
                    Some(&pseudo),
                    vals,
                    owned,
                    live_after,
                    borrow_owners,
                    span,
                    out,
                );
            }
        }
        Op::SetGlobal(..) => {
            // Never produced by MIR lowering (globals are initialized by their init defs).
        }
        _ => {}
    }
}

// ============================================================================
// End-to-End ASan / UBSan Verification Suite (Pure Mir -> LIR -> C11 -> Native)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::c_emit_v2::{emit_c11, EmitMode};
    use std::path::PathBuf;
    use std::process::Command;

    const S0: SpanId = SpanId(0);

    fn sym(name: &str) -> Sym {
        Sym(
            "e2e@1".into(),
            vec!["Test".into()],
            DefPath {
                namespace: "value".into(),
                path: vec![name.into()],
                disambiguator: 0,
            },
        )
    }

    fn label(eff_name: &str) -> Label {
        Label {
            effect: sym(eff_name),
            args: vec![],
        }
    }

    use std::cell::RefCell;

    /// Ergonomic pure-Mir builder (interior mutability via `RefCell`) for constructing
    /// verified high-level `Mir` programs with zero hand-written LIR.
    struct MirBuilder {
        inner: RefCell<MirBuilderInner>,
        t_unit: T,
        t_i64: T,
        t_f64: T,
        t_bool: T,
    }

    struct MirBuilderInner {
        mir: Mir,
        next_local: u32,
        next_loop: u32,
        next_prompt: u32,
    }

    impl MirBuilder {
        fn new() -> Self {
            let mut mir = Mir {
                files: vec!["e2e.ker".into()],
                spans: vec![SrcSpan {
                    file: FileId(0),
                    start_byte: 0,
                    end_byte: 1,
                }],
                ..Mir::default()
            };
            let t_unit = T(mir.types.len() as u32);
            mir.types.push(Ty::Tuple(vec![]));
            let t_i64 = T(mir.types.len() as u32);
            mir.types.push(Ty::App(sym("Int"), vec![]));
            let t_f64 = T(mir.types.len() as u32);
            mir.types.push(Ty::App(sym("Float"), vec![]));
            let t_bool = T(mir.types.len() as u32);
            mir.types.push(Ty::App(sym("Bool"), vec![]));
            Self {
                inner: RefCell::new(MirBuilderInner {
                    mir,
                    next_local: 0,
                    next_loop: 0,
                    next_prompt: 0,
                }),
                t_unit,
                t_i64,
                t_f64,
                t_bool,
            }
        }

        fn fresh_local(&self) -> Local {
            let mut st = self.inner.borrow_mut();
            let l = Local(st.next_local);
            st.next_local += 1;
            l
        }

        fn fresh_loop(&self) -> LoopId {
            let mut st = self.inner.borrow_mut();
            let id = LoopId(st.next_loop);
            st.next_loop += 1;
            id
        }

        fn fresh_prompt(&self) -> PromptId {
            let mut st = self.inner.borrow_mut();
            let id = PromptId(st.next_prompt);
            st.next_prompt += 1;
            id
        }

        fn ty(&self, ty: Ty) -> T {
            let mut st = self.inner.borrow_mut();
            let id = T(st.mir.types.len() as u32);
            st.mir.types.push(ty);
            id
        }

        fn fn_ty(&self, params: Vec<T>, ret: T, labels: Vec<Label>) -> T {
            let mut row = Row { labels, tail: None };
            row.canonicalize();
            self.ty(Ty::Fn(params, ret, row))
        }

        fn adt_ty(&self, name: &str) -> T {
            self.ty(Ty::App(sym(name), vec![]))
        }

        fn decl_adt(&self, name: &str, repr: AdtRepr, variants: Vec<(&str, u16, Vec<T>)>) {
            self.inner.borrow_mut().mir.adts.insert(
                sym(name),
                AdtDecl {
                    repr,
                    variants: variants
                        .into_iter()
                        .map(|(vn, tag, fields)| VariantDecl {
                            name: sym(vn),
                            tag,
                            fields,
                        })
                        .collect(),
                },
            );
        }

        fn decl_effect(&self, eff_name: &str, ops: Vec<(&str, Vec<T>, T)>) {
            self.inner.borrow_mut().mir.effects.insert(
                sym(eff_name),
                EffectDecl {
                    ops: ops
                        .into_iter()
                        .map(|(n, params, result)| EffectOpDecl {
                            name: sym(n),
                            params,
                            result,
                            multi: false,
                            abort: false,
                        })
                        .collect(),
                },
            );
        }

        fn expr(&self, ty: T, op: M) -> E {
            self.expr_row(ty, vec![], op)
        }

        fn expr_row(&self, ty: T, labels: Vec<Label>, op: M) -> E {
            let mut row = Row { labels, tail: None };
            row.canonicalize();
            let mut st = self.inner.borrow_mut();
            let id = E(st.mir.exprs.len() as u32);
            st.mir.exprs.push(Expr {
                ty,
                row,
                span: S0,
                op,
            });
            id
        }

        fn lit_unit(&self) -> E {
            self.expr(self.t_unit, M::Lit(Literal::Unit))
        }

        fn lit_i64(&self, n: i64) -> E {
            self.expr(self.t_i64, M::Lit(Literal::I64(n)))
        }

        fn lit_f64(&self, f: f64) -> E {
            self.expr(self.t_f64, M::Lit(Literal::F64(f.to_bits())))
        }

        fn lit_bool(&self, b: bool) -> E {
            self.expr(self.t_bool, M::Lit(Literal::Bool(b)))
        }

        fn var(&self, ty: T, l: Local) -> E {
            self.expr(ty, M::Var(l))
        }

        fn let_(&self, ty: T, l: Local, val: E, body: E) -> E {
            let all = {
                let st = self.inner.borrow();
                let mut all = st.mir.exprs[val.index()].row.labels.clone();
                all.extend(st.mir.exprs[body.index()].row.labels.clone());
                all
            };
            self.expr_row(ty, all, M::Let(l, val, body))
        }

        fn prim(&self, ty: T, name: &str, args: Vec<E>) -> E {
            self.expr(ty, M::Prim(BuiltinOp(name.into()), args))
        }

        fn construct(&self, ty: T, ctor: &str, args: Vec<E>) -> E {
            self.expr(ty, M::Construct(sym(ctor), args))
        }

        fn field(&self, ty: T, base: E, idx: u32) -> E {
            self.expr(ty, M::Field(base, idx))
        }

        fn call_direct(&self, fn_name: &str, fn_ty: T, ret_ty: T, row: Vec<Label>, args: Vec<E>) -> E {
            let fref = self.expr(fn_ty, M::Ref(sym(fn_name), vec![]));
            self.expr_row(ret_ty, row, M::Call(fref, args))
        }

        fn if_(&self, ty: T, cond: E, then_e: E, else_e: E) -> E {
            let row = {
                let st = self.inner.borrow();
                let mut row = st.mir.exprs[cond.index()].row.labels.clone();
                row.extend(st.mir.exprs[then_e.index()].row.labels.clone());
                row.extend(st.mir.exprs[else_e.index()].row.labels.clone());
                row
            };
            self.expr_row(
                ty,
                row,
                M::Match(
                    cond,
                    vec![
                        (Pattern::Lit(Literal::Bool(true)), then_e),
                        (Pattern::Lit(Literal::Bool(false)), else_e),
                    ],
                ),
            )
        }

        fn def_fn(&self, name: &str, fn_ty: T, params: Vec<Local>, body: E) {
            self.inner.borrow_mut().mir.defs.insert(
                sym(name),
                Def {
                    sig: Scheme {
                        binders: vec![],
                        bounds: vec![],
                        ty: fn_ty,
                    },
                    params,
                    body,
                    contracts: vec![],
                    content: [0; 32],
                    foreign: BTreeSet::new(),
                },
            );
        }

        fn mark_fbip(&self, name: &str, unique_params: &[usize]) {
            self.inner
                .borrow_mut()
                .mir
                .fbip_defs
                .insert(sym(name), unique_params.iter().copied().collect());
        }

        /// Compact away any unused base types so `verify_mir`'s strict
        /// "unreferenced type arena entries" check passes cleanly.
        fn finish(self) -> Mir {
            let mut mir = self.inner.into_inner().mir;
            let mut used = BTreeSet::new();
            fn mark_ty(mir: &Mir, t: T, used: &mut BTreeSet<T>) {
                if !used.insert(t) {
                    return;
                }
                match &mir.types[t.index()] {
                    Ty::App(_, args) => {
                        for a in args {
                            match a {
                                Arg::Type(t) => mark_ty(mir, *t, used),
                                Arg::Record((fs, _)) => {
                                    for (_, ft) in fs {
                                        mark_ty(mir, *ft, used);
                                    }
                                }
                                Arg::Effects(r) => {
                                    for l in &r.labels {
                                        for a in &l.args {
                                            if let Arg::Type(t) = a {
                                                mark_ty(mir, *t, used);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Ty::Tuple(ts) => {
                        for t in ts {
                            mark_ty(mir, *t, used);
                        }
                    }
                    Ty::Record((fs, _)) => {
                        for (_, t) in fs {
                            mark_ty(mir, *t, used);
                        }
                    }
                    Ty::Fn(ps, r, _) => {
                        for p in ps {
                            mark_ty(mir, *p, used);
                        }
                        mark_ty(mir, *r, used);
                    }
                    Ty::Assoc(_, t) => mark_ty(mir, *t, used),
                    Ty::Cont(a, b, _, _, _) => {
                        mark_ty(mir, *a, used);
                        mark_ty(mir, *b, used);
                    }
                    Ty::Var(_) => {}
                }
            }
            for e in &mir.exprs {
                mark_ty(&mir, e.ty, &mut used);
            }
            for d in mir.defs.values() {
                mark_ty(&mir, d.sig.ty, &mut used);
            }
            for x in mir.externs.values() {
                mark_ty(&mir, x.sig.ty, &mut used);
            }
            for g in &mir.globals {
                mark_ty(&mir, g.ty, &mut used);
            }
            for a in mir.adts.values() {
                for v in &a.variants {
                    for &ft in &v.fields {
                        mark_ty(&mir, ft, &mut used);
                    }
                }
            }
            for eff in mir.effects.values() {
                for op in &eff.ops {
                    for &pt in &op.params {
                        mark_ty(&mir, pt, &mut used);
                    }
                    mark_ty(&mir, op.result, &mut used);
                }
            }
            if used.len() == mir.types.len() {
                return mir;
            }
            let mut remap = BTreeMap::new();
            let mut new_types = Vec::new();
            for (i, ty) in mir.types.into_iter().enumerate() {
                let ot = T(i as u32);
                if used.contains(&ot) {
                    let nt = T(new_types.len() as u32);
                    remap.insert(ot, nt);
                    new_types.push(ty);
                }
            }
            fn remap_t(t: &mut T, m: &BTreeMap<T, T>) {
                *t = m[t];
            }
            for ty in &mut new_types {
                match ty {
                    Ty::Tuple(ts) => ts.iter_mut().for_each(|t| remap_t(t, &remap)),
                    Ty::App(_, args) => {
                        for a in args {
                            if let Arg::Type(t) = a {
                                remap_t(t, &remap);
                            }
                        }
                    }
                    Ty::Fn(ps, r, _) => {
                        ps.iter_mut().for_each(|t| remap_t(t, &remap));
                        remap_t(r, &remap);
                    }
                    Ty::Record((fs, _)) => fs.iter_mut().for_each(|(_, t)| remap_t(t, &remap)),
                    Ty::Assoc(_, t) => remap_t(t, &remap),
                    Ty::Cont(a, b, _, _, _) => {
                        remap_t(a, &remap);
                        remap_t(b, &remap);
                    }
                    _ => {}
                }
            }
            for e in &mut mir.exprs {
                remap_t(&mut e.ty, &remap);
            }
            for d in mir.defs.values_mut() {
                remap_t(&mut d.sig.ty, &remap);
            }
            for x in mir.externs.values_mut() {
                remap_t(&mut x.sig.ty, &remap);
            }
            for g in &mut mir.globals {
                remap_t(&mut g.ty, &remap);
            }
            for a in mir.adts.values_mut() {
                for v in &mut a.variants {
                    v.fields.iter_mut().for_each(|t| remap_t(t, &remap));
                }
            }
            for eff in mir.effects.values_mut() {
                for op in &mut eff.ops {
                    op.params.iter_mut().for_each(|t| remap_t(t, &remap));
                    remap_t(&mut op.result, &remap);
                }
            }
            mir.types = new_types;
            mir
        }
    }

    fn runtime_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime")
    }

    fn test_tmp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join("ker_lower_lir_tests")
            .join(format!("{}_{}", std::process::id(), name));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test temp dir");
        dir
    }

    fn parse_stats(stderr: &str) -> (u64, u64, u64, u64) {
        let line = stderr
            .lines()
            .find(|l| l.starts_with("KER_STATS "))
            .unwrap_or_else(|| panic!("missing KER_STATS in stderr:\n{stderr}"));
        let mut allocs = 0;
        let mut reuses = 0;
        let mut frees = 0;
        let mut live = 0;
        for part in line.split_whitespace().skip(1) {
            let (k, v) = part.split_once('=').expect("k=v");
            let n: u64 = v.parse().expect("u64 stat");
            match k {
                "allocations" => allocs = n,
                "reuses" => reuses = n,
                "frees" => frees = n,
                "live_blocks" => live = n,
                _ => {}
            }
        }
        (allocs, reuses, frees, live)
    }

    /// Full v0.2b pipeline:
    ///   Mir -> verify_mir -> lower_mir_to_lir -> verify_lir_for_emission -> emit_c11 ->
    ///   clang -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -Wshadow -fsanitize=address,undefined -> run!
    fn test_cc_cmd() -> Command {
        crate::native_rt::test_cc_command()
    }

    fn compile_and_run_mir(
        name: &str,
        mir: &Mir,
        entry: &str,
    ) -> (Lir, String, i32, String, String) {
        verify_mir(mir).unwrap_or_else(|e| panic!("{name}: verify_mir failed: {e:?}"));
        let lir = lower_mir_to_lir(mir)
            .unwrap_or_else(|e| panic!("{name}: lower_mir_to_lir failed: {e:?}"));
        verify_lir_for_emission(&lir)
            .unwrap_or_else(|e| panic!("{name}: verify_lir_for_emission failed: {e:?}"));
        let c_code = emit_c11(&lir, &[], EmitMode::Exe { entry: sym(entry) })
            .unwrap_or_else(|e| panic!("{name}: emit_c11 failed: {e:?}"));

        let dir = test_tmp_dir(name);
        let rt_dir = runtime_dir();
        let gen_c = dir.join("gen.c");
        std::fs::write(&gen_c, &c_code).expect("write gen.c");

        let gen_obj = dir.join("gen.o");
        let compile_gen = test_cc_cmd()
            .args([
                "-c",
                "-std=c11",
                "-O2",
                "-g",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpedantic",
                "-Wshadow",
                "-Wmisleading-indentation",
                "-fstrict-aliasing",
                "-fsanitize=address,undefined",
            ])
            .arg("-I")
            .arg(&rt_dir)
            .arg(&gen_c)
            .arg("-o")
            .arg(&gen_obj)
            .output()
            .expect("run clang -c");
        assert!(
            compile_gen.status.success(),
            "clang -Wpedantic -Wshadow failed for {name}:\nstderr:\n{}\n--- C CODE ---\n{c_code}",
            String::from_utf8_lossy(&compile_gen.stderr)
        );

        let bin = dir.join("prog");
        let link = test_cc_cmd()
            .args([
                "-std=c11",
                "-O2",
                "-g",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
            ])
            .arg("-I")
            .arg(&rt_dir)
            .arg(&gen_obj)
            .arg(rt_dir.join("runtime_v2.c"))
            .arg(rt_dir.join("rt_collections.c"))
            .arg("-lm")
            .arg("-o")
            .arg(&bin)
            .output()
            .expect("run clang link");
        assert!(
            link.status.success(),
            "clang link failed for {name}:\nstderr:\n{}",
            String::from_utf8_lossy(&link.stderr)
        );

        let out = Command::new(&bin)
            .env("KER_PRINT_STATS", "1")
            .output()
            .expect("run binary");
        let code = out.status.code().unwrap_or(-1);
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        (lir, c_code, code, stdout, stderr)
    }

    // -------------------------------------------------------------------------
    // TEST 1: Perceus RC Insertion (`Dup`/`Drop`/`FreeToken`) across branches,
    //         loops, non-last uses, and abort cleanup paths!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_1_perceus_rc_branches_loops_and_abort_cleanup() {
        let b = MirBuilder::new();
        let t_cell = b.adt_ty("Cell");
        b.decl_adt("Cell", AdtRepr::Heap, vec![("Cell", 0, vec![b.t_i64, b.t_i64])]);
        b.decl_effect("Stop", vec![("stop", vec![], b.t_i64)]);
        let stop_lbl = label("Stop");

        // helper: sum_cell(c: Cell) -> Int  (consumes c, drops c automatically)
        let c_p = b.fresh_local();
        let f0 = b.field(b.t_i64, b.var(t_cell, c_p), 0);
        let f1 = b.field(b.t_i64, b.var(t_cell, c_p), 1);
        let sum_body = b.prim(b.t_i64, "add_i64", vec![f0, f1]);
        let t_sum_fn = b.fn_ty(vec![t_cell], b.t_i64, vec![]);
        b.def_fn("sum_cell", t_sum_fn, vec![c_p], sum_body);

        // helper: branch_rc(flag: Bool, a: Cell, b_cell: Cell) -> Int
        // if flag { sum_cell(a) + sum_cell(a) }  // non-last use -> auto Dup(a); b_cell dead -> auto Drop(b_cell)!
        // else    { sum_cell(b_cell) }           // a dead -> auto Drop(a); last use -> move b_cell!
        let flag = b.fresh_local();
        let a_l = b.fresh_local();
        let b_l = b.fresh_local();
        let ca1 = b.call_direct("sum_cell", t_sum_fn, b.t_i64, vec![], vec![b.var(t_cell, a_l)]);
        let ca2 = b.call_direct("sum_cell", t_sum_fn, b.t_i64, vec![], vec![b.var(t_cell, a_l)]);
        let then_e = b.prim(b.t_i64, "add_i64", vec![ca1, ca2]);
        let else_e = b.call_direct("sum_cell", t_sum_fn, b.t_i64, vec![], vec![b.var(t_cell, b_l)]);
        let br_body = b.if_(b.t_i64, b.var(b.t_bool, flag), then_e, else_e);
        let t_br_fn = b.fn_ty(vec![b.t_bool, t_cell, t_cell], b.t_i64, vec![]);
        b.def_fn("branch_rc", t_br_fn, vec![flag, a_l, b_l], br_body);

        // helper: abort_with_live_cell_and_reuse_token() -> Int ! {Stop}
        // Allocates `c_live` (stays live until after stop -> dropped on abort!),
        // allocates `c_reuse`, reads its fields (now dead -> DropReuse before Perform!),
        // performs `Stop.stop()`, and on ok-path reconstructs `Cell(x, y)` (cross-Perform reuse -> FreeToken on abort!).
        let c_live = b.fresh_local();
        let c_reuse = b.fresh_local();
        let x_l = b.fresh_local();
        let y_l = b.fresh_local();
        let c_new = b.fresh_local();
        let v_live = b.construct(t_cell, "Cell", vec![b.lit_i64(100), b.lit_i64(200)]);
        let v_reuse = b.construct(t_cell, "Cell", vec![b.lit_i64(5), b.lit_i64(6)]);
        let fx = b.field(b.t_i64, b.var(t_cell, c_reuse), 0);
        let perf_stop = b.expr_row(
            b.t_i64,
            vec![stop_lbl.clone()],
            M::Perform(stop_lbl.clone(), sym("stop"), None, vec![]),
        );
        let mk_new = b.construct(t_cell, "Cell", vec![b.var(b.t_i64, x_l), b.var(b.t_i64, y_l)]);
        let s1 = b.call_direct("sum_cell", t_sum_fn, b.t_i64, vec![], vec![b.var(t_cell, c_live)]);
        let s2 = b.call_direct("sum_cell", t_sum_fn, b.t_i64, vec![], vec![b.var(t_cell, c_new)]);
        let ok_sum = b.prim(b.t_i64, "add_i64", vec![s1, s2]);
        let e4 = b.let_(b.t_i64, c_new, mk_new, ok_sum);
        let e3 = b.let_(b.t_i64, y_l, perf_stop, e4);
        let e2 = b.let_(b.t_i64, x_l, fx, e3);
        let e1 = b.let_(b.t_i64, c_reuse, v_reuse, e2);
        let ab_body = b.let_(b.t_i64, c_live, v_live, e1);
        let t_ab_fn = b.fn_ty(vec![], b.t_i64, vec![stop_lbl.clone()]);
        b.def_fn("abort_with_token", t_ab_fn, vec![], ab_body);

        // main(): branch_rc(true, (3,4), (10,20)) [14] + branch_rc(false, (3,4), (10,20)) [30]
        //       + handle abort_with_token() { return(x) => x, stop() => 56 } [56]
        //       = 100!
        let r1 = b.fresh_local();
        let r2 = b.fresh_local();
        let r3 = b.fresh_local();
        let c1a = b.construct(t_cell, "Cell", vec![b.lit_i64(3), b.lit_i64(4)]);
        let c1b = b.construct(t_cell, "Cell", vec![b.lit_i64(10), b.lit_i64(20)]);
        let call1 = b.call_direct("branch_rc", t_br_fn, b.t_i64, vec![], vec![b.lit_bool(true), c1a, c1b]);
        let c2a = b.construct(t_cell, "Cell", vec![b.lit_i64(3), b.lit_i64(4)]);
        let c2b = b.construct(t_cell, "Cell", vec![b.lit_i64(10), b.lit_i64(20)]);
        let call2 = b.call_direct("branch_rc", t_br_fn, b.t_i64, vec![], vec![b.lit_bool(false), c2a, c2b]);
        let call_ab = b.call_direct("abort_with_token", t_ab_fn, b.t_i64, vec![stop_lbl.clone()], vec![]);
        let ret_l = b.fresh_local();
        let ret_v = b.var(b.t_i64, ret_l);
        let stop_v = b.lit_i64(56);
        let pr = b.fresh_prompt();
        let handled = b.expr(
            b.t_i64,
            M::Handle(Handler {
                prompt: pr,
                fresh: None,
                label: stop_lbl,
                state: None,
                body: call_ab,
                ret: (ret_l, ret_v),
                clauses: vec![Clause {
                    op: sym("stop"),
                    args: vec![],
                    k: None,
                    shape: ResumeKind::Never,
                    body: stop_v,
                }],
                finally: None,
            }),
        );
        let sum12 = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, r1), b.var(b.t_i64, r2)]);
        let sum123 = b.prim(b.t_i64, "add_i64", vec![sum12, b.var(b.t_i64, r3)]);
        let m3 = b.let_(b.t_i64, r3, handled, sum123);
        let m2 = b.let_(b.t_i64, r2, call2, m3);
        let m1 = b.let_(b.t_i64, r1, call1, m2);
        let t_main = b.fn_ty(vec![], b.t_i64, vec![]);
        b.def_fn("main", t_main, vec![], m1);

        let mir = b.finish();
        let (lir, _c, code, stdout, stderr) =
            compile_and_run_mir("e2e_1_perceus_rc", &mir, "main");
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "100");
        let (allocs, _reuses, frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 6, "4 branch cells + 2 abort cells");
        assert_eq!(frees, 6, "all 6 cells freed including abort-path FreeToken + Drop");
        assert_eq!(live, 0, "zero leaks");

        // Confirm abort_with_token actually lowered DropReuse + FreeToken on abort path!
        let ab_fun = &lir.funcs[&sym("abort_with_token")];
        let has_drop_reuse = ab_fun
            .blocks
            .iter()
            .any(|blk| blk.insts.iter().any(|(_, op, _)| matches!(op, Op::DropReuse(..))));
        let has_free_token = ab_fun
            .blocks
            .iter()
            .any(|blk| blk.insts.iter().any(|(_, op, _)| matches!(op, Op::FreeToken(..))));
        assert!(has_drop_reuse, "expected DropReuse in abort_with_token:\n{lir}");
        assert!(
            has_free_token,
            "expected FreeToken on abort cleanup path in abort_with_token:\n{lir}"
        );
    }

    // -------------------------------------------------------------------------
    // TEST 2: Perceus FBIP Reuse (`reverse_list(xs, acc)`) + `@fbip(0)` Verification!
    //   - 2A: Unique 10,000-element list reverse: 0 fresh allocs, 10,000 reuses, 0 leaks!
    //   - 2B: Shared 10,000-element list reverse: original intact, 0 leaks!
    // -------------------------------------------------------------------------
    fn build_list_mir(test_shared: bool) -> Mir {
        let b = MirBuilder::new();
        let t_list = b.adt_ty("ListInt");
        b.decl_adt(
            "ListInt",
            AdtRepr::Heap,
            vec![("Nil", 0, vec![]), ("Cons", 1, vec![b.t_i64, t_list])],
        );

        // build_list(n: Int) -> ListInt: builds [n-1, n-2, ..., 1, 0]
        let n_p = b.fresh_local();
        let i_l = b.fresh_local();
        let acc_l = b.fresh_local();
        let lp_build = b.fresh_loop();
        let init_i = b.lit_i64(0);
        let init_nil = b.construct(t_list, "Nil", vec![]);
        let cond = b.prim(b.t_bool, "eq_i64", vec![b.var(b.t_i64, i_l), b.var(b.t_i64, n_p)]);
        let brk = b.expr(t_list, M::Break(lp_build, b.var(t_list, acc_l)));
        let next_i = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, i_l), b.lit_i64(1)]);
        let next_acc = b.construct(
            t_list,
            "Cons",
            vec![b.var(b.t_i64, i_l), b.var(t_list, acc_l)],
        );
        let cont = b.expr(t_list, M::Continue(lp_build, vec![next_i, next_acc]));
        let lp_body = b.if_(t_list, cond, brk, cont);
        let build_body = b.expr(
            t_list,
            M::Loop(lp_build, vec![(i_l, init_i), (acc_l, init_nil)], lp_body),
        );
        let t_build = b.fn_ty(vec![b.t_i64], t_list, vec![]);
        b.def_fn("build_list", t_build, vec![n_p], build_body);

        // reverse_list(xs: ListInt, acc: ListInt) -> ListInt
        // NO manual DropReuse / AllocReuse in Mir!
        let xs_p = b.fresh_local();
        let acc_p = b.fresh_local();
        let cur_l = b.fresh_local();
        let out_l = b.fresh_local();
        let h_l = b.fresh_local();
        let tl_l = b.fresh_local();
        let lp_rev = b.fresh_loop();
        let nil_arm = b.expr(t_list, M::Break(lp_rev, b.var(t_list, out_l)));
        let new_out = b.construct(
            t_list,
            "Cons",
            vec![b.var(b.t_i64, h_l), b.var(t_list, out_l)],
        );
        let cons_arm = b.expr(t_list, M::Continue(lp_rev, vec![b.var(t_list, tl_l), new_out]));
        let rev_match = b.expr(
            t_list,
            M::Match(
                b.var(t_list, cur_l),
                vec![
                    (Pattern::Construct(sym("Nil"), vec![]), nil_arm),
                    (
                        Pattern::Construct(
                            sym("Cons"),
                            vec![Pattern::Bind(h_l), Pattern::Bind(tl_l)],
                        ),
                        cons_arm,
                    ),
                ],
            ),
        );
        let rev_body = b.expr(
            t_list,
            M::Loop(
                lp_rev,
                vec![
                    (cur_l, b.var(t_list, xs_p)),
                    (out_l, b.var(t_list, acc_p)),
                ],
                rev_match,
            ),
        );
        let t_rev = b.fn_ty(vec![t_list, t_list], t_list, vec![]);
        b.def_fn("reverse_list", t_rev, vec![xs_p, acc_p], rev_body);
        if !test_shared {
            // Mark `@fbip(0)` with unique parameter 0 (`xs`)!
            b.mark_fbip("reverse_list", &[0]);
        }

        // check_list(xs: ListInt, start: Int, step: Int) -> Int
        // Verifies EVERY element matches `expected = start + k * step` and returns element count
        // (or -1 on first mismatch), consuming/dropping xs!
        let ck_xs = b.fresh_local();
        let ck_start = b.fresh_local();
        let ck_step = b.fresh_local();
        let ck_cur = b.fresh_local();
        let ck_exp = b.fresh_local();
        let ck_cnt = b.fresh_local();
        let ck_h = b.fresh_local();
        let ck_tl = b.fresh_local();
        let lp_ck = b.fresh_loop();
        let ck_nil = b.expr(b.t_i64, M::Break(lp_ck, b.var(b.t_i64, ck_cnt)));
        let eq_h = b.prim(
            b.t_bool,
            "eq_i64",
            vec![b.var(b.t_i64, ck_h), b.var(b.t_i64, ck_exp)],
        );
        let next_exp = b.prim(
            b.t_i64,
            "add_i64",
            vec![b.var(b.t_i64, ck_exp), b.var(b.t_i64, ck_step)],
        );
        let next_cnt = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, ck_cnt), b.lit_i64(1)]);
        let ck_cont = b.expr(
            b.t_i64,
            M::Continue(lp_ck, vec![b.var(t_list, ck_tl), next_exp, next_cnt]),
        );
        let ck_bad = b.expr(b.t_i64, M::Break(lp_ck, b.lit_i64(-1)));
        let ck_cons = b.if_(b.t_i64, eq_h, ck_cont, ck_bad);
        let ck_match = b.expr(
            b.t_i64,
            M::Match(
                b.var(t_list, ck_cur),
                vec![
                    (Pattern::Construct(sym("Nil"), vec![]), ck_nil),
                    (
                        Pattern::Construct(
                            sym("Cons"),
                            vec![Pattern::Bind(ck_h), Pattern::Bind(ck_tl)],
                        ),
                        ck_cons,
                    ),
                ],
            ),
        );
        let ck_body = b.expr(
            b.t_i64,
            M::Loop(
                lp_ck,
                vec![
                    (ck_cur, b.var(t_list, ck_xs)),
                    (ck_exp, b.var(b.t_i64, ck_start)),
                    (ck_cnt, b.lit_i64(0)),
                ],
                ck_match,
            ),
        );
        let t_ck = b.fn_ty(vec![t_list, b.t_i64, b.t_i64], b.t_i64, vec![]);
        b.def_fn("check_list", t_ck, vec![ck_xs, ck_start, ck_step], ck_body);

        // main()
        let xs_m = b.fresh_local();
        let ys_m = b.fresh_local();
        let built = b.call_direct("build_list", t_build, t_list, vec![], vec![b.lit_i64(10_000)]);
        let nil_arg = b.construct(t_list, "Nil", vec![]);
        let rev_call = b.call_direct(
            "reverse_list",
            t_rev,
            t_list,
            vec![],
            vec![b.var(t_list, xs_m), nil_arg],
        );

        let main_body = if !test_shared {
            // Unique: xs is moved into reverse_list(xs, Nil) -> [0, 1, ..., 9999]!
            let ck_ys = b.call_direct(
                "check_list",
                t_ck,
                b.t_i64,
                vec![],
                vec![b.var(t_list, ys_m), b.lit_i64(0), b.lit_i64(1)],
            );
            let e2 = b.let_(b.t_i64, ys_m, rev_call, ck_ys);
            b.let_(b.t_i64, xs_m, built, e2)
        } else {
            // Shared: xs is used AFTER reverse_list(xs, Nil)!
            // Verifies BOTH original xs == [9999, 9998, ..., 0] AND reversed ys == [0, 1, ..., 9999]!
            let c1 = b.fresh_local();
            let c2 = b.fresh_local();
            let ck_orig = b.call_direct(
                "check_list",
                t_ck,
                b.t_i64,
                vec![],
                vec![b.var(t_list, xs_m), b.lit_i64(9_999), b.lit_i64(-1)],
            );
            let ck_rev = b.call_direct(
                "check_list",
                t_ck,
                b.t_i64,
                vec![],
                vec![b.var(t_list, ys_m), b.lit_i64(0), b.lit_i64(1)],
            );
            let total = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, c1), b.var(b.t_i64, c2)]);
            let e4 = b.let_(b.t_i64, c2, ck_rev, total);
            let e3 = b.let_(b.t_i64, c1, ck_orig, e4);
            let e2 = b.let_(b.t_i64, ys_m, rev_call, e3);
            b.let_(b.t_i64, xs_m, built, e2)
        };
        let t_main = b.fn_ty(vec![], b.t_i64, vec![]);
        b.def_fn("main", t_main, vec![], main_body);
        b.finish()
    }

    #[test]
    fn e2e_2_fbip_reverse_list_unique_and_shared_10000() {
        // 2A: Unique 10,000-element list reverse (`@fbip(0)`) -> 0 fresh allocs in reverse, 10,000 reuses, 0 leaks!
        let mir_uniq = build_list_mir(false);
        let (lir_uniq, _c, code, stdout, stderr) =
            compile_and_run_mir("e2e_2a_fbip_unique_10000", &mir_uniq, "main");
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "10000", "all 10,000 reversed elements must match");
        let (allocs, reuses, frees, live) = parse_stats(&stderr);
        assert_eq!(
            allocs, 10_000,
            "10,000 allocs to build list, ZERO fresh allocs during reverse_list!"
        );
        assert_eq!(reuses, 10_000, "exact 10,000 in-place FBIP reuses!");
        assert_eq!(frees, 10_000);
        assert_eq!(live, 0, "zero leaks");

        // Verify lowered reverse_list is strictly @fbip(0) with DropReuse + AllocReuse and 0 fresh allocs.
        let rev_fun = &lir_uniq.funcs[&sym("reverse_list")];
        assert!(lir_uniq.sigs[rev_fun.sig.index()].fbip);
        assert!(rev_fun.blocks.iter().any(|blk| blk
            .insts
            .iter()
            .any(|(_, op, _)| matches!(op, Op::DropReuse(..)))));
        assert!(rev_fun.blocks.iter().any(|blk| blk
            .insts
            .iter()
            .any(|(_, op, _)| matches!(op, Op::AllocReuse(..)))));
        assert!(!rev_fun.blocks.iter().any(|blk| blk
            .insts
            .iter()
            .any(|(_, op, _)| matches!(op, Op::Pack(..) | Op::AllocTag(..)))));

        // 2B: Shared 10,000-element list reverse -> preserves original list intact, 0 leaks!
        let mir_shared = build_list_mir(true);
        let (_lir_sh, _c2, code2, stdout2, stderr2) =
            compile_and_run_mir("e2e_2b_fbip_shared_10000", &mir_shared, "main");
        assert_eq!(code2, 0, "stderr:\n{stderr2}");
        assert_eq!(
            stdout2.trim(),
            "20000",
            "both original 10,000 elements AND reversed 10,000 elements must match"
        );
        let (allocs2, reuses2, frees2, live2) = parse_stats(&stderr2);
        assert_eq!(allocs2, 20_000, "10,000 original + 10,000 fresh reversed cells");
        assert_eq!(reuses2, 0, "shared list must NOT mutate in place");
        assert_eq!(frees2, 20_000);
        assert_eq!(live2, 0, "zero leaks");
    }

    // -------------------------------------------------------------------------
    // TEST 3: Unboxed Scalar & `Dual` POD Lowering
    //         `cubic_dual(x) = 3*x*x - 2*x + 1` on `Dual(Float, Float)` -> 0 allocs!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_3_unboxed_dual_cubic_ad() {
        let b = MirBuilder::new();
        let t_dual = b.adt_ty("Dual");
        b.decl_adt("Dual", AdtRepr::Dual, vec![("Dual", 0, vec![b.t_f64, b.t_f64])]);

        // dual_add(a, b) = Dual(a.0 + b.0, a.1 + b.1)
        let a1 = b.fresh_local();
        let b1 = b.fresh_local();
        let ap = b.field(b.t_f64, b.var(t_dual, a1), 0);
        let at = b.field(b.t_f64, b.var(t_dual, a1), 1);
        let bp = b.field(b.t_f64, b.var(t_dual, b1), 0);
        let bt = b.field(b.t_f64, b.var(t_dual, b1), 1);
        let sp = b.prim(b.t_f64, "add_f64", vec![ap, bp]);
        let st = b.prim(b.t_f64, "add_f64", vec![at, bt]);
        let add_body = b.construct(t_dual, "Dual", vec![sp, st]);
        let t_bin = b.fn_ty(vec![t_dual, t_dual], t_dual, vec![]);
        b.def_fn("dual_add", t_bin, vec![a1, b1], add_body);
        b.mark_fbip("dual_add", &[]);

        // dual_sub(a, b) = Dual(a.0 - b.0, a.1 - b.1)
        let a2 = b.fresh_local();
        let b2 = b.fresh_local();
        let ap = b.field(b.t_f64, b.var(t_dual, a2), 0);
        let at = b.field(b.t_f64, b.var(t_dual, a2), 1);
        let bp = b.field(b.t_f64, b.var(t_dual, b2), 0);
        let bt = b.field(b.t_f64, b.var(t_dual, b2), 1);
        let dp = b.prim(b.t_f64, "sub_f64", vec![ap, bp]);
        let dt = b.prim(b.t_f64, "sub_f64", vec![at, bt]);
        let sub_body = b.construct(t_dual, "Dual", vec![dp, dt]);
        b.def_fn("dual_sub", t_bin, vec![a2, b2], sub_body);
        b.mark_fbip("dual_sub", &[]);

        // dual_mul(a, b) = Dual(a.0 * b.0, a.0 * b.1 + a.1 * b.0)
        let a3 = b.fresh_local();
        let b3 = b.fresh_local();
        let ap = b.field(b.t_f64, b.var(t_dual, a3), 0);
        let at = b.field(b.t_f64, b.var(t_dual, a3), 1);
        let bp = b.field(b.t_f64, b.var(t_dual, b3), 0);
        let bt = b.field(b.t_f64, b.var(t_dual, b3), 1);
        let mp = b.prim(b.t_f64, "mul_f64", vec![ap, bp]);
        let ap2 = b.field(b.t_f64, b.var(t_dual, a3), 0);
        let bp2 = b.field(b.t_f64, b.var(t_dual, b3), 0);
        let t1 = b.prim(b.t_f64, "mul_f64", vec![ap2, bt]);
        let t2 = b.prim(b.t_f64, "mul_f64", vec![at, bp2]);
        let mt = b.prim(b.t_f64, "add_f64", vec![t1, t2]);
        let mul_body = b.construct(t_dual, "Dual", vec![mp, mt]);
        b.def_fn("dual_mul", t_bin, vec![a3, b3], mul_body);
        b.mark_fbip("dual_mul", &[]);

        // cubic_dual(x: Dual) -> Dual = 3*x*x - 2*x + 1
        let x_l = b.fresh_local();
        let c3 = b.construct(t_dual, "Dual", vec![b.lit_f64(3.0), b.lit_f64(0.0)]);
        let c2 = b.construct(t_dual, "Dual", vec![b.lit_f64(2.0), b.lit_f64(0.0)]);
        let c1 = b.construct(t_dual, "Dual", vec![b.lit_f64(1.0), b.lit_f64(0.0)]);
        let xx = b.call_direct(
            "dual_mul",
            t_bin,
            t_dual,
            vec![],
            vec![b.var(t_dual, x_l), b.var(t_dual, x_l)],
        );
        let term1 = b.call_direct("dual_mul", t_bin, t_dual, vec![], vec![c3, xx]);
        let term2 = b.call_direct("dual_mul", t_bin, t_dual, vec![], vec![c2, b.var(t_dual, x_l)]);
        let diff = b.call_direct("dual_sub", t_bin, t_dual, vec![], vec![term1, term2]);
        let poly = b.call_direct("dual_add", t_bin, t_dual, vec![], vec![diff, c1]);
        let t_unary = b.fn_ty(vec![t_dual], t_dual, vec![]);
        b.def_fn("cubic_dual", t_unary, vec![x_l], poly);
        b.mark_fbip("cubic_dual", &[]);

        // main(): cubic_dual(Dual(2.5, 1.0)) -> Dual(14.75, 13)
        let seed = b.construct(t_dual, "Dual", vec![b.lit_f64(2.5), b.lit_f64(1.0)]);
        let main_e = b.call_direct("cubic_dual", t_unary, t_dual, vec![], vec![seed]);
        let t_main = b.fn_ty(vec![], t_dual, vec![]);
        b.def_fn("main", t_main, vec![], main_e);
        b.mark_fbip("main", &[]);

        let mir = b.finish();
        let (lir, c_code, code, stdout, stderr) =
            compile_and_run_mir("e2e_3_dual_cubic", &mir, "main");
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "Dual(14.75, 13)");
        let (allocs, reuses, frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 0, "Dual POD must perform 0 heap allocations");
        assert_eq!(reuses, 0);
        assert_eq!(frees, 0);
        assert_eq!(live, 0);
        assert!(lir.layouts.iter().any(|l| l.kind == LayoutKind::Dual));
        assert!(c_code.contains("double primal;") && c_code.contains("double tangent;"));
    }

    // -------------------------------------------------------------------------
    // TEST 4: Direct `Tail` Move-Owned State Effect Lowering
    //   - 4A: 100,000-step `State[Int]` counter loop -> 0 heap allocs, live_blocks == 0!
    //   - 4B: 10,000-step move-owned Heap `State[Cell]` with in-place FBIP reuse!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_4_direct_tail_move_owned_state_100000() {
        // 4A: 100,000-step State[Int] counter loop via cross-function Evidence passing
        {
            let b = MirBuilder::new();
            b.decl_effect(
                "State",
                vec![("get", vec![], b.t_i64), ("put", vec![b.t_i64], b.t_unit)],
            );
            let st_lbl = label("State");

            // step_counter() -> Unit ! {State}: let s = perform State.get(); perform State.put(s + 1)
            let s_l = b.fresh_local();
            let p_get = b.expr_row(
                b.t_i64,
                vec![st_lbl.clone()],
                M::Perform(st_lbl.clone(), sym("get"), None, vec![]),
            );
            let s_plus_1 = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, s_l), b.lit_i64(1)]);
            let p_put = b.expr_row(
                b.t_unit,
                vec![st_lbl.clone()],
                M::Perform(st_lbl.clone(), sym("put"), None, vec![s_plus_1]),
            );
            let step_body = b.let_(b.t_unit, s_l, p_get, p_put);
            let t_step = b.fn_ty(vec![], b.t_unit, vec![st_lbl.clone()]);
            b.def_fn("step_counter", t_step, vec![], step_body);

            // main(): handle { loop (i=0) { if i == 100000 { break () } else { step_counter(); continue (i+1) } } }
            //         state st = 0 { return(_) => st, get() => resume(st, st), put(v) => resume((), v) }
            let i_l = b.fresh_local();
            let u_l = b.fresh_local();
            let lp = b.fresh_loop();
            let done = b.prim(b.t_bool, "eq_i64", vec![b.var(b.t_i64, i_l), b.lit_i64(100_000)]);
            let brk = b.expr(b.t_unit, M::Break(lp, b.lit_unit()));
            let call_step =
                b.call_direct("step_counter", t_step, b.t_unit, vec![st_lbl.clone()], vec![]);
            let next_i = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, i_l), b.lit_i64(1)]);
            let cont = b.expr(b.t_unit, M::Continue(lp, vec![next_i]));
            let do_step = b.let_(b.t_unit, u_l, call_step, cont);
            let lp_if = b.if_(b.t_unit, done, brk, do_step);
            let h_body = b.expr_row(
                b.t_unit,
                vec![st_lbl.clone()],
                M::Loop(lp, vec![(i_l, b.lit_i64(0))], lp_if),
            );

            let st_l = b.fresh_local();
            let ret_x = b.fresh_local();
            let k_get = b.fresh_local();
            let k_put = b.fresh_local();
            let v_put = b.fresh_local();
            let pr = b.fresh_prompt();

            let ret_e = b.var(b.t_i64, st_l);
            let get_body = b.expr(
                b.t_i64,
                M::Resume(k_get, b.var(b.t_i64, st_l), Some(b.var(b.t_i64, st_l))),
            );
            let put_body = b.expr(
                b.t_i64,
                M::Resume(k_put, b.lit_unit(), Some(b.var(b.t_i64, v_put))),
            );
            let handle_e = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: st_lbl,
                    state: Some((st_l, b.lit_i64(0))),
                    body: h_body,
                    ret: (ret_x, ret_e),
                    clauses: vec![
                        Clause {
                            op: sym("get"),
                            args: vec![],
                            k: Some(k_get),
                            shape: ResumeKind::Tail,
                            body: get_body,
                        },
                        Clause {
                            op: sym("put"),
                            args: vec![v_put],
                            k: Some(k_put),
                            shape: ResumeKind::Tail,
                            body: put_body,
                        },
                    ],
                    finally: None,
                }),
            );
            let t_main = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", t_main, vec![], handle_e);

            let mir = b.finish();
            let (_lir, c_code, code, stdout, stderr) =
                compile_and_run_mir("e2e_4a_tail_state_100k", &mir, "main");
            assert_eq!(code, 0, "stderr:\n{stderr}");
            assert_eq!(stdout.trim(), "100000");
            let (allocs, reuses, frees, live) = parse_stats(&stderr);
            assert_eq!(allocs, 0, "100,000-step Tail State must perform 0 heap allocs!");
            assert_eq!(reuses, 0);
            assert_eq!(frees, 0);
            assert_eq!(live, 0);
            assert!(c_code.contains("kt_prompt_find_ev"));
            // v0.3: the clause's state take/resume are inline accesses to the
            // prompt's state cell (no `kt_prompt_take`/`kt_prompt_resume` call).
            assert!(c_code.contains("->state_slot"));
            assert!(c_code.contains("->occupied"));
        }

        // 4B: 10,000-step Move-Owned Heap `State[Cell]` proving `kt_prompt_take` preserves rc==1
        //     and triggers in-place FBIP reuse inside the Tail clause (1 initial alloc, 10,000 reuses, 0 leaks)!
        {
            let b = MirBuilder::new();
            let t_cell = b.adt_ty("Cell");
            b.decl_adt("Cell", AdtRepr::Heap, vec![("Cell", 0, vec![b.t_i64, b.t_i64])]);
            b.decl_effect("CellState", vec![("bump", vec![b.t_i64], b.t_i64)]);
            let cs_lbl = label("CellState");

            let i_l = b.fresh_local();
            let tmp_l = b.fresh_local();
            let lp = b.fresh_loop();
            let done = b.prim(b.t_bool, "eq_i64", vec![b.var(b.t_i64, i_l), b.lit_i64(10_000)]);
            let brk = b.expr(b.t_unit, M::Break(lp, b.lit_unit()));
            let perf = b.expr_row(
                b.t_i64,
                vec![cs_lbl.clone()],
                M::Perform(cs_lbl.clone(), sym("bump"), None, vec![b.lit_i64(3)]),
            );
            let next_i = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, i_l), b.lit_i64(1)]);
            let cont = b.expr(b.t_unit, M::Continue(lp, vec![next_i]));
            let step = b.let_(b.t_unit, tmp_l, perf, cont);
            let lp_if = b.if_(b.t_unit, done, brk, step);
            let h_body = b.expr_row(
                b.t_unit,
                vec![cs_lbl.clone()],
                M::Loop(lp, vec![(i_l, b.lit_i64(0))], lp_if),
            );

            let st_l = b.fresh_local();
            let ret_x = b.fresh_local();
            let k_b = b.fresh_local();
            let d_l = b.fresh_local();
            let a_l = b.fresh_local();
            let b_l = b.fresh_local();
            let pr = b.fresh_prompt();

            // return(_) => st.0 + st.1
            let rf0 = b.field(b.t_i64, b.var(t_cell, st_l), 0);
            let rf1 = b.field(b.t_i64, b.var(t_cell, st_l), 1);
            let ret_e = b.prim(b.t_i64, "add_i64", vec![rf0, rf1]);

            // bump(d) => let a = st.0 + d; let bb = st.1 + 1; resume(a, Cell(a, bb))
            let sf0 = b.field(b.t_i64, b.var(t_cell, st_l), 0);
            let sf1 = b.field(b.t_i64, b.var(t_cell, st_l), 1);
            let na = b.prim(b.t_i64, "add_i64", vec![sf0, b.var(b.t_i64, d_l)]);
            let nb = b.prim(b.t_i64, "add_i64", vec![sf1, b.lit_i64(1)]);
            let new_cell =
                b.construct(t_cell, "Cell", vec![b.var(b.t_i64, a_l), b.var(b.t_i64, b_l)]);
            let res_e = b.expr(b.t_i64, M::Resume(k_b, b.var(b.t_i64, a_l), Some(new_cell)));
            let cb2 = b.let_(b.t_i64, b_l, nb, res_e);
            let cb1 = b.let_(b.t_i64, a_l, na, cb2);

            let init_cell = b.construct(t_cell, "Cell", vec![b.lit_i64(0), b.lit_i64(0)]);
            let handle_e = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: cs_lbl,
                    state: Some((st_l, init_cell)),
                    body: h_body,
                    ret: (ret_x, ret_e),
                    clauses: vec![Clause {
                        op: sym("bump"),
                        args: vec![d_l],
                        k: Some(k_b),
                        shape: ResumeKind::Tail,
                        body: cb1,
                    }],
                    finally: None,
                }),
            );
            let t_main = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", t_main, vec![], handle_e);

            let mir = b.finish();
            let (_lir, _c, code, stdout, stderr) =
                compile_and_run_mir("e2e_4b_move_owned_heap_state", &mir, "main");
            assert_eq!(code, 0, "stderr:\n{stderr}");
            assert_eq!(stdout.trim(), "40000", "10000*3 + 10000*1 = 40000");
            let (allocs, reuses, frees, live) = parse_stats(&stderr);
            assert_eq!(allocs, 1, "only 1 initial Cell alloc across 10,000 state updates!");
            assert_eq!(reuses, 10_000, "all 10,000 updates reused move-owned state Cell in place!");
            assert_eq!(frees, 1);
            assert_eq!(live, 0, "zero leaks");
        }
    }

    // -------------------------------------------------------------------------
    // TEST 5: Safe Restricted Local-`Once` Tape Transform
    //   - 5A: Astra's `41` Witness (tick postlude r + 1, stop aborts with 40 -> 41!)
    //         + normal return + outer-abort discarding owned heap tape captures!
    //   - 5B: 1,000,000-op Reverse-AD Tape Chain in O(1) C stack, live_blocks == 0!
    //   - 5C: Rejections of general Once / Many with explicit `E_NATIVE_UNSUPPORTED`!
    // -------------------------------------------------------------------------
    #[test]
    fn e2e_5a_astra_41_witness_and_owned_tape_capture_cleanup() {
        let b = MirBuilder::new();
        let t_cell = b.adt_ty("Cell");
        b.decl_adt("Cell", AdtRepr::Heap, vec![("Cell", 0, vec![b.t_i64, b.t_i64])]);
        b.decl_effect(
            "TickStop",
            vec![("tick", vec![], b.t_unit), ("stop", vec![], b.t_i64)],
        );
        b.decl_effect("OuterAbort", vec![("bail", vec![], b.t_i64)]);
        b.decl_effect("CapTick", vec![("ctick", vec![t_cell], b.t_unit)]);
        let ts_lbl = label("TickStop");
        let oa_lbl = label("OuterAbort");
        let ct_lbl = label("CapTick");

        // 1. Astra's `41` Witness function:
        //    handle { let _ = perform TickStop.tick(); perform TickStop.stop() } {
        //      return(x) => x,
        //      tick()    => { let r = resume(()); r + 1 },  // Once
        //      stop()    => 40,                              // Never
        //    }  ==> MUST return 41 (NOT 40)!
        let u_l = b.fresh_local();
        let p_tick = b.expr_row(
            b.t_unit,
            vec![ts_lbl.clone()],
            M::Perform(ts_lbl.clone(), sym("tick"), None, vec![]),
        );
        let p_stop = b.expr_row(
            b.t_i64,
            vec![ts_lbl.clone()],
            M::Perform(ts_lbl.clone(), sym("stop"), None, vec![]),
        );
        let witness_body = b.let_(b.t_i64, u_l, p_tick, p_stop);

        let ret_x = b.fresh_local();
        let ret_e = b.var(b.t_i64, ret_x);
        let k_tick = b.fresh_local();
        let r_tick = b.fresh_local();
        let res_tick = b.expr(b.t_i64, M::Resume(k_tick, b.lit_unit(), None));
        let post_tick = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, r_tick), b.lit_i64(1)]);
        let tick_body = b.let_(b.t_i64, r_tick, res_tick, post_tick);
        let stop_body = b.lit_i64(40);
        let pr1 = b.fresh_prompt();
        let astra_41 = b.expr(
            b.t_i64,
            M::Handle(Handler {
                prompt: pr1,
                fresh: None,
                label: ts_lbl.clone(),
                state: None,
                body: witness_body,
                ret: (ret_x, ret_e),
                clauses: vec![
                    Clause {
                        op: sym("tick"),
                        args: vec![],
                        k: Some(k_tick),
                        shape: ResumeKind::Once,
                        body: tick_body,
                    },
                    Clause {
                        op: sym("stop"),
                        args: vec![],
                        k: None,
                        shape: ResumeKind::Never,
                        body: stop_body,
                    },
                ],
                finally: None,
            }),
        );
        let t_i64_fn = b.fn_ty(vec![], b.t_i64, vec![]);
        b.def_fn("astra_41", t_i64_fn, vec![], astra_41);

        // 2. Outer-prompt abort skipping inner `CapTick` tape WITH owned Heap capture `Cell(10, 20)`!
        //    handle[OuterAbort] {
        //      handle[CapTick] {
        //        let _ = perform CapTick.ctick(Cell(10, 20));
        //        perform OuterAbort.bail()
        //      } {
        //        return(x) => x,
        //        ctick(cell) => { let r = resume(()); r + cell.0 + cell.1 },
        //      }
        //    } {
        //      return(x) => x,
        //      bail() => 1000,   // inner CapTick postlude MUST NOT run, Cell MUST be freed by kt_prompt_pop!
        //    }  ==> MUST return 1000 (NOT 1030) with 0 leaks!
        let u2 = b.fresh_local();
        let cap_cell = b.construct(t_cell, "Cell", vec![b.lit_i64(10), b.lit_i64(20)]);
        let p_ctick = b.expr_row(
            b.t_unit,
            vec![ct_lbl.clone()],
            M::Perform(ct_lbl.clone(), sym("ctick"), None, vec![cap_cell]),
        );
        let p_bail = b.expr_row(
            b.t_i64,
            vec![oa_lbl.clone()],
            M::Perform(oa_lbl.clone(), sym("bail"), None, vec![]),
        );
        let inner_body = b.let_(b.t_i64, u2, p_ctick, p_bail);
        let ret_in = b.fresh_local();
        let ret_in_e = b.var(b.t_i64, ret_in);
        let c_arg = b.fresh_local();
        let k_ct = b.fresh_local();
        let r_ct = b.fresh_local();
        let res_ct = b.expr(b.t_i64, M::Resume(k_ct, b.lit_unit(), None));
        let cf0 = b.field(b.t_i64, b.var(t_cell, c_arg), 0);
        let cf1 = b.field(b.t_i64, b.var(t_cell, c_arg), 1);
        let csum = b.prim(b.t_i64, "add_i64", vec![cf0, cf1]);
        let post_ct = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, r_ct), csum]);
        let ct_body = b.let_(b.t_i64, r_ct, res_ct, post_ct);
        let pr2 = b.fresh_prompt();
        let inner_h = b.expr_row(
            b.t_i64,
            vec![oa_lbl.clone()],
            M::Handle(Handler {
                prompt: pr2,
                fresh: None,
                label: ct_lbl,
                state: None,
                body: inner_body,
                ret: (ret_in, ret_in_e),
                clauses: vec![Clause {
                    op: sym("ctick"),
                    args: vec![c_arg],
                    k: Some(k_ct),
                    shape: ResumeKind::Once,
                    body: ct_body,
                }],
                finally: None,
            }),
        );
        let ret_out = b.fresh_local();
        let ret_out_e = b.var(b.t_i64, ret_out);
        let bail_e = b.lit_i64(1000);
        let pr3 = b.fresh_prompt();
        let outer_h = b.expr(
            b.t_i64,
            M::Handle(Handler {
                prompt: pr3,
                fresh: None,
                label: oa_lbl,
                state: None,
                body: inner_h,
                ret: (ret_out, ret_out_e),
                clauses: vec![Clause {
                    op: sym("bail"),
                    args: vec![],
                    k: None,
                    shape: ResumeKind::Never,
                    body: bail_e,
                }],
                finally: None,
            }),
        );
        b.def_fn("outer_abort_drops_tape", t_i64_fn, vec![], outer_h);

        // 3. Normal-return tape folding on the SAME `TickStop` handler:
        //    handle { tick(); tick(); tick(); 10 } { return(x)=>x, tick()=>{let r=resume(()); r+1}, stop()=>40 }
        //    ==> folds 3 tape records over normal return 10 -> 13!
        let nt1 = b.fresh_local();
        let nt2 = b.fresh_local();
        let nt3 = b.fresh_local();
        let pt1 = b.expr_row(b.t_unit, vec![ts_lbl.clone()], M::Perform(ts_lbl.clone(), sym("tick"), None, vec![]));
        let pt2 = b.expr_row(b.t_unit, vec![ts_lbl.clone()], M::Perform(ts_lbl.clone(), sym("tick"), None, vec![]));
        let pt3 = b.expr_row(b.t_unit, vec![ts_lbl.clone()], M::Perform(ts_lbl.clone(), sym("tick"), None, vec![]));
        let nb3 = b.let_(b.t_i64, nt3, pt3, b.lit_i64(10));
        let nb2 = b.let_(b.t_i64, nt2, pt2, nb3);
        let norm_body = b.let_(b.t_i64, nt1, pt1, nb2);
        let n_ret_x = b.fresh_local();
        let n_ret_e = b.var(b.t_i64, n_ret_x);
        let n_k = b.fresh_local();
        let n_r = b.fresh_local();
        let n_res = b.expr(b.t_i64, M::Resume(n_k, b.lit_unit(), None));
        let n_post = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, n_r), b.lit_i64(1)]);
        let n_tick_body = b.let_(b.t_i64, n_r, n_res, n_post);
        let n_stop_body = b.lit_i64(40);
        let pr4 = b.fresh_prompt();
        let norm_fold = b.expr(
            b.t_i64,
            M::Handle(Handler {
                prompt: pr4,
                fresh: None,
                label: ts_lbl,
                state: None,
                body: norm_body,
                ret: (n_ret_x, n_ret_e),
                clauses: vec![
                    Clause {
                        op: sym("tick"),
                        args: vec![],
                        k: Some(n_k),
                        shape: ResumeKind::Once,
                        body: n_tick_body,
                    },
                    Clause {
                        op: sym("stop"),
                        args: vec![],
                        k: None,
                        shape: ResumeKind::Never,
                        body: n_stop_body,
                    },
                ],
                finally: None,
            }),
        );
        b.def_fn("normal_return_folds_tape", t_i64_fn, vec![], norm_fold);

        // main(): astra_41() + outer_abort_drops_tape() + normal_return_folds_tape()
        //       == 41 + 1000 + 13 == 1054!
        let a_res = b.call_direct("astra_41", t_i64_fn, b.t_i64, vec![], vec![]);
        let o_res = b.call_direct("outer_abort_drops_tape", t_i64_fn, b.t_i64, vec![], vec![]);
        let n_res_call = b.call_direct("normal_return_folds_tape", t_i64_fn, b.t_i64, vec![], vec![]);
        let sum_ao = b.prim(b.t_i64, "add_i64", vec![a_res, o_res]);
        let main_sum = b.prim(b.t_i64, "add_i64", vec![sum_ao, n_res_call]);
        b.def_fn("main", t_i64_fn, vec![], main_sum);

        let mir = b.finish();
        let (_lir, c_code, code, stdout, stderr) =
            compile_and_run_mir("e2e_5a_astra_41", &mir, "main");
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(
            stdout.trim(),
            "1054",
            "Astra 41 witness (41, NOT 40) + outer abort skipping inner tape (1000, NOT 1030) + normal return tape fold (13) = 1054"
        );
        let (_allocs, _reuses, _frees, live) = parse_stats(&stderr);
        assert_eq!(live, 0, "zero leaks (including owned Cell capture discarded on outer abort)");
        assert!(c_code.contains("kt_tape_push"));
        assert!(c_code.contains("kt_tape_fold"));
    }

    #[test]
    fn e2e_5b_reverse_ad_1_million_op_tape_chain() {
        let b = MirBuilder::new();
        b.decl_effect(
            "RevAd",
            vec![("step", vec![b.t_f64, b.t_f64, b.t_f64], b.t_f64)],
        );
        let ad_lbl = label("RevAd");

        // 500,000 loop iterations x 2 RevAd.step ops = 1,000,000 tape records!
        // Forward:  x1 = step(x, 2.0, 1.0); x2 = step(x1, 0.5, 0.0)
        // Backward: step(x, scale, weight) => { let adj = resume(x * scale); adj * scale + weight }
        // Starting from seed adj = 1.0, each pair folds `(adj * 0.5) * 2.0 + 1.0 = adj + 1.0`.
        // After 500,000 pairs (1,000,000 ops) in O(1) C stack -> exact 500001!
        let i_l = b.fresh_local();
        let x_l = b.fresh_local();
        let x1_l = b.fresh_local();
        let x2_l = b.fresh_local();
        let lp = b.fresh_loop();
        let done = b.prim(b.t_bool, "eq_i64", vec![b.var(b.t_i64, i_l), b.lit_i64(500_000)]);
        let brk = b.expr(b.t_f64, M::Break(lp, b.var(b.t_f64, x_l)));
        let p1 = b.expr_row(
            b.t_f64,
            vec![ad_lbl.clone()],
            M::Perform(
                ad_lbl.clone(),
                sym("step"),
                None,
                vec![b.var(b.t_f64, x_l), b.lit_f64(2.0), b.lit_f64(1.0)],
            ),
        );
        let p2 = b.expr_row(
            b.t_f64,
            vec![ad_lbl.clone()],
            M::Perform(
                ad_lbl.clone(),
                sym("step"),
                None,
                vec![b.var(b.t_f64, x1_l), b.lit_f64(0.5), b.lit_f64(0.0)],
            ),
        );
        let next_i = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, i_l), b.lit_i64(1)]);
        let cont = b.expr(b.t_f64, M::Continue(lp, vec![next_i, b.var(b.t_f64, x2_l)]));
        let s2 = b.let_(b.t_f64, x2_l, p2, cont);
        let s1 = b.let_(b.t_f64, x1_l, p1, s2);
        let lp_if = b.if_(b.t_f64, done, brk, s1);
        let h_body = b.expr_row(
            b.t_f64,
            vec![ad_lbl.clone()],
            M::Loop(lp, vec![(i_l, b.lit_i64(0)), (x_l, b.lit_f64(1.0))], lp_if),
        );

        let ret_y = b.fresh_local();
        let ret_e = b.lit_f64(1.0);
        let arg_x = b.fresh_local();
        let arg_sc = b.fresh_local();
        let arg_w = b.fresh_local();
        let k_s = b.fresh_local();
        let adj_l = b.fresh_local();

        let fwd = b.prim(
            b.t_f64,
            "mul_f64",
            vec![b.var(b.t_f64, arg_x), b.var(b.t_f64, arg_sc)],
        );
        let res_e = b.expr(b.t_f64, M::Resume(k_s, fwd, None));
        let mul_adj = b.prim(
            b.t_f64,
            "mul_f64",
            vec![b.var(b.t_f64, adj_l), b.var(b.t_f64, arg_sc)],
        );
        let post_e = b.prim(b.t_f64, "add_f64", vec![mul_adj, b.var(b.t_f64, arg_w)]);
        let clause_body = b.let_(b.t_f64, adj_l, res_e, post_e);
        let pr = b.fresh_prompt();

        let main_e = b.expr(
            b.t_f64,
            M::Handle(Handler {
                prompt: pr,
                fresh: None,
                label: ad_lbl,
                state: None,
                body: h_body,
                ret: (ret_y, ret_e),
                clauses: vec![Clause {
                    op: sym("step"),
                    args: vec![arg_x, arg_sc, arg_w],
                    k: Some(k_s),
                    shape: ResumeKind::Once,
                    body: clause_body,
                }],
                finally: None,
            }),
        );
        let t_main = b.fn_ty(vec![], b.t_f64, vec![]);
        b.def_fn("main", t_main, vec![], main_e);

        let mir = b.finish();
        let (_lir, _c, code, stdout, stderr) =
            compile_and_run_mir("e2e_5b_reverse_ad_1m", &mir, "main");
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "500001");
        let (allocs, _reuses, frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 1_000_000, "exact 1,000,000 tape records allocated");
        assert_eq!(frees, 1_000_000, "all 1,000,000 tape records iteratively freed");
        assert_eq!(live, 0, "zero leaks");
    }

    #[test]
    fn e2e_5c_general_once_and_many_lower_to_claim_yield_and_run() {
        // v0.3 Wave 3-2A: general `Once` / `Many` clauses lower through
        // `ClaimYield` (no E_NATIVE_UNSUPPORTED) and run with eval parity.
        let assert_claim_yield = |name: &str, mir: &Mir| {
            verify_mir(mir).unwrap_or_else(|e| panic!("{name}: test Mir invalid: {e:?}"));
            let lir = lower_mir_to_lir(mir)
                .unwrap_or_else(|e| panic!("{name}: must lower natively, got {e:?}"));
            assert!(
                lir.funcs.values().any(|f| f
                    .blocks
                    .iter()
                    .any(|blk| matches!(blk.end.0, Term::ClaimYield { .. }))),
                "{name}: general clause must lower through ClaimYield"
            );
        };
        let run = |name: &str, mir: &Mir, want: &str| {
            assert_claim_yield(name, mir);
            let (_lir, _c, code, stdout, stderr) = compile_and_run_mir(name, mir, "main");
            assert_eq!(code, 0, "{name}: stderr:\n{stderr}");
            assert_eq!(stdout.trim(), want, "{name}");
            let (_a, _r, _f, live) = parse_stats(&stderr);
            assert_eq!(live, 0, "{name}: zero leaks");
        };

        // 1. Multi-shot `Many` clause rejected.
        {
            let b = MirBuilder::new();
            b.decl_effect("Flip", vec![("flip", vec![], b.t_bool)]);
            let fl = label("Flip");
            let pf = b.expr_row(b.t_bool, vec![fl.clone()], M::Perform(fl.clone(), sym("flip"), None, vec![]));
            let body = b.if_(b.t_i64, pf, b.lit_i64(1), b.lit_i64(2));
            let rx = b.fresh_local();
            let re = b.var(b.t_i64, rx);
            let k = b.fresh_local();
            let a = b.fresh_local();
            let r1 = b.expr(b.t_i64, M::Resume(k, b.lit_bool(true), None));
            let r2 = b.expr(b.t_i64, M::Resume(k, b.lit_bool(false), None));
            let sum = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, a), r2]);
            let cbody = b.let_(b.t_i64, a, r1, sum);
            let pr = b.fresh_prompt();
            let h = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: fl,
                    state: None,
                    body,
                    ret: (rx, re),
                    clauses: vec![Clause {
                        op: sym("flip"),
                        args: vec![],
                        k: Some(k),
                        shape: ResumeKind::Many,
                        body: cbody,
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", tm, vec![], h);
            run("many_clause", &b.finish(), "3");
        }

        // 2. `Once` clause with IMPURE postlude (`perform Log.log(r)`) rejected.
        {
            let b = MirBuilder::new();
            b.decl_effect("Tick", vec![("tick", vec![], b.t_unit)]);
            b.decl_effect("Log", vec![("log", vec![b.t_i64], b.t_unit)]);
            let tl = label("Tick");
            let ll = label("Log");
            let u = b.fresh_local();
            let pt = b.expr_row(b.t_unit, vec![tl.clone()], M::Perform(tl.clone(), sym("tick"), None, vec![]));
            let body = b.let_(b.t_i64, u, pt, b.lit_i64(10));
            let rx = b.fresh_local();
            let re = b.var(b.t_i64, rx);
            let k = b.fresh_local();
            let r = b.fresh_local();
            let u2 = b.fresh_local();
            let res_e = b.expr(b.t_i64, M::Resume(k, b.lit_unit(), None));
            let plog = b.expr_row(
                b.t_unit,
                vec![ll.clone()],
                M::Perform(ll.clone(), sym("log"), None, vec![b.var(b.t_i64, r)]),
            );
            let post = b.let_(b.t_i64, u2, plog, b.var(b.t_i64, r));
            let cbody = b.let_(b.t_i64, r, res_e, post);
            let pr = b.fresh_prompt();
            let h = b.expr_row(
                b.t_i64,
                vec![ll.clone()],
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: tl,
                    state: None,
                    body,
                    ret: (rx, re),
                    clauses: vec![Clause {
                        op: sym("tick"),
                        args: vec![],
                        k: Some(k),
                        shape: ResumeKind::Once,
                        body: cbody,
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![ll]);
            b.def_fn("main", tm, vec![], h);
            assert_claim_yield("once_impure_postlude", &b.finish());
        }

        // 3. `Once` clause crossing an active inner `finally` finalizer rejected.
        {
            let b = MirBuilder::new();
            b.decl_effect("Tick", vec![("tick", vec![], b.t_unit)]);
            b.decl_effect("Inner", vec![("noop", vec![], b.t_unit)]);
            let tl = label("Tick");
            let il = label("Inner");
            let u = b.fresh_local();
            let pt = b.expr_row(b.t_unit, vec![tl.clone()], M::Perform(tl.clone(), sym("tick"), None, vec![]));
            let in_body = b.let_(b.t_i64, u, pt, b.lit_i64(10));
            let irx = b.fresh_local();
            let ire = b.var(b.t_i64, irx);
            let ik = b.fresh_local();
            let i_noop = b.expr(b.t_i64, M::Resume(ik, b.lit_unit(), None));
            let fin_e = b.lit_unit();
            let pr_in = b.fresh_prompt();
            let inner_h = b.expr_row(
                b.t_i64,
                vec![tl.clone()],
                M::Handle(Handler {
                    prompt: pr_in,
                    fresh: None,
                    label: il,
                    state: None,
                    body: in_body,
                    ret: (irx, ire),
                    clauses: vec![Clause {
                        op: sym("noop"),
                        args: vec![],
                        k: Some(ik),
                        shape: ResumeKind::Tail,
                        body: i_noop,
                    }],
                    finally: Some(fin_e),
                }),
            );
            let rx = b.fresh_local();
            let re = b.var(b.t_i64, rx);
            let k = b.fresh_local();
            let r = b.fresh_local();
            let res_e = b.expr(b.t_i64, M::Resume(k, b.lit_unit(), None));
            let post = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, r), b.lit_i64(1)]);
            let cbody = b.let_(b.t_i64, r, res_e, post);
            let pr_out = b.fresh_prompt();
            let outer_h = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr_out,
                    fresh: None,
                    label: tl,
                    state: None,
                    body: inner_h,
                    ret: (rx, re),
                    clauses: vec![Clause {
                        op: sym("tick"),
                        args: vec![],
                        k: Some(k),
                        shape: ResumeKind::Once,
                        body: cbody,
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", tm, vec![], outer_h);
            run("once_crosses_inner_finally", &b.finish(), "11");
        }

        // 4. `Once` clause mislabelled as `Once` that invokes `resume` twice rejected!
        {
            let b = MirBuilder::new();
            b.decl_effect("Tick", vec![("tick", vec![], b.t_unit)]);
            let tl = label("Tick");
            let u = b.fresh_local();
            let pt = b.expr_row(b.t_unit, vec![tl.clone()], M::Perform(tl.clone(), sym("tick"), None, vec![]));
            let body = b.let_(b.t_i64, u, pt, b.lit_i64(5));
            let rx = b.fresh_local();
            let re = b.var(b.t_i64, rx);
            let k = b.fresh_local();
            let r1 = b.fresh_local();
            let e1 = b.expr(b.t_i64, M::Resume(k, b.lit_unit(), None));
            let e2 = b.expr(b.t_i64, M::Resume(k, b.lit_unit(), None));
            let sum = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, r1), e2]);
            let cbody = b.let_(b.t_i64, r1, e1, sum);
            let pr = b.fresh_prompt();
            let h = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: tl,
                    state: None,
                    body,
                    ret: (rx, re),
                    clauses: vec![Clause {
                        op: sym("tick"),
                        args: vec![],
                        k: Some(k),
                        shape: ResumeKind::Once,
                        body: cbody,
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", tm, vec![], h);
            // A mislabelled `Once` k resumed twice: the second resume of the
            // one-shot continuation traps KT_ERR_CONT_CONSUMED (exit 3).
            let mir = b.finish();
            assert_claim_yield("once_double_resume", &mir);
            let (_lir, _c, code, _stdout, stderr) =
                compile_and_run_mir("once_double_resume", &mir, "main");
            assert_eq!(code, 3, "once_double_resume: stderr:\n{stderr}");
            assert!(
                stderr.contains("one-shot continuation resumed twice"),
                "once_double_resume: stderr:\n{stderr}"
            );
        }

        // 5. `Once` clause where `resume` is inside a non-restricted conditional branch rejected!
        {
            let b = MirBuilder::new();
            b.decl_effect("Tick", vec![("tick", vec![b.t_bool], b.t_unit)]);
            let tl = label("Tick");
            let u = b.fresh_local();
            let pt = b.expr_row(
                b.t_unit,
                vec![tl.clone()],
                M::Perform(tl.clone(), sym("tick"), None, vec![b.lit_bool(true)]),
            );
            let body = b.let_(b.t_i64, u, pt, b.lit_i64(5));
            let rx = b.fresh_local();
            let re = b.var(b.t_i64, rx);
            let flag = b.fresh_local();
            let k = b.fresh_local();
            let r = b.fresh_local();
            let res_e = b.expr(b.t_i64, M::Resume(k, b.lit_unit(), None));
            let post = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, r), b.lit_i64(1)]);
            let then_e = b.let_(b.t_i64, r, res_e, post);
            let cbody = b.if_(b.t_i64, b.var(b.t_bool, flag), then_e, b.lit_i64(99));
            let pr = b.fresh_prompt();
            let h = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: tl,
                    state: None,
                    body,
                    ret: (rx, re),
                    clauses: vec![Clause {
                        op: sym("tick"),
                        args: vec![flag],
                        k: Some(k),
                        shape: ResumeKind::Once,
                        body: cbody,
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", tm, vec![], h);
            run("once_conditional_non_restricted", &b.finish(), "6");
        }
    }

    #[test]
    fn verify_lir_rejects_shared_list_passed_to_fbip_reverse_list() {
        // Construct the shared-list Mir where `xs` is used BOTH in `reverse_list(xs, Nil)`
        // AND afterwards in `check_list(xs, ...)` (so `xs` is Dup'd / Shared), and mark
        // `reverse_list` as `@fbip(0)` with `unique_params: [0]`. `lower_mir_to_lir`'s
        // internal `verify_lir_for_emission` gate MUST reject passing a non-unique value
        // to a `unique_params` slot!
        let mut mir = build_list_mir(true);
        mir.fbip_defs
            .insert(sym("reverse_list"), BTreeSet::from([0]));
        verify_mir(&mir).expect("Mir valid");
        let errs = lower_mir_to_lir(&mir)
            .expect_err("lower_mir_to_lir + verify_lir MUST reject passing shared xs to @fbip(0) unique_params!");
        assert!(
            errs.iter().any(|e| e.contains("call requires unique owner")),
            "expected unique_params violation, got {errs:?}"
        );
    }

    // -------------------------------------------------------------------------
    // FABLE AUDIT HIGH 1: Mask skip-depth MUST NOT leak into handlers installed
    // inside the masked region (`probe_q1`, `probe_q3`, `probe_q4`, nested Mask+Dup).
    // -------------------------------------------------------------------------
    #[test]
    fn a_mask_does_not_skip_handlers_installed_inside_it() {
        let b = MirBuilder::new();
        b.decl_effect("L", vec![("get", vec![], b.t_i64)]);
        let l_lbl = label("L");

        let mk_handle_const = |val: i64, body: E, outer_row: Vec<Label>| -> E {
            let rx = b.fresh_local();
            let k = b.fresh_local();
            let pr = b.fresh_prompt();
            let ret_e = b.var(b.t_i64, rx);
            let cl_body = b.expr(b.t_i64, M::Resume(k, b.lit_i64(val), None));
            b.expr_row(
                b.t_i64,
                outer_row,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: l_lbl.clone(),
                    state: None,
                    body,
                    ret: (rx, ret_e),
                    clauses: vec![Clause {
                        op: sym("get"),
                        args: vec![],
                        k: Some(k),
                        shape: ResumeKind::Tail,
                        body: cl_body,
                    }],
                    finally: None,
                }),
            )
        };

        let mk_perform = |row: Vec<Label>| -> E {
            b.expr_row(b.t_i64, row, M::Perform(l_lbl.clone(), sym("get"), None, vec![]))
        };

        let t_i64_fn = b.fn_ty(vec![], b.t_i64, vec![]);
        let t_eff_fn = b.fn_ty(vec![], b.t_i64, vec![l_lbl.clone()]);

        // probe_q1: handle[L->100]{ mask<L>{ handle[L->1]{ perform L.get() } } } -> 1
        {
            let p = mk_perform(vec![l_lbl.clone()]);
            let h1 = mk_handle_const(1, p, vec![]);
            let m = b.expr_row(b.t_i64, vec![l_lbl.clone()], M::Mask(l_lbl.clone(), 0, h1));
            let h100 = mk_handle_const(100, m, vec![]);
            b.def_fn("probe_q1", t_i64_fn, vec![], h100);
        }

        // probe_q3: handle[L->100]{ handle[L->50]{ mask<L>{ handle[L->1]{ perform L.get() } } } } -> 1
        {
            let p = mk_perform(vec![l_lbl.clone()]);
            let h1 = mk_handle_const(1, p, vec![]);
            let m = b.expr_row(b.t_i64, vec![l_lbl.clone()], M::Mask(l_lbl.clone(), 0, h1));
            let h50 = mk_handle_const(50, m, vec![l_lbl.clone()]);
            let h100 = mk_handle_const(100, h50, vec![]);
            b.def_fn("probe_q3", t_i64_fn, vec![], h100);
        }

        // probe_q4: f() handles L->1 internally while taking caller's masked Evidence;
        //           g() performs L under caller's mask<L>;
        //           handle[L->100]{ handle[L->50]{ mask<L>{ f()*1000 + g() } } } -> 1100!
        {
            let fp = mk_perform(vec![l_lbl.clone()]);
            let fh = mk_handle_const(1, fp, vec![]);
            // Give f effect row {L} so caller passes masked Evidence directly into f!
            b.def_fn("q4_f", t_eff_fn, vec![], fh);

            let gp = mk_perform(vec![l_lbl.clone()]);
            b.def_fn("q4_g", t_eff_fn, vec![], gp);

            let cf = b.call_direct("q4_f", t_eff_fn, b.t_i64, vec![l_lbl.clone()], vec![]);
            let scaled = b.prim(b.t_i64, "mul_i64", vec![cf, b.lit_i64(1000)]);
            let cg = b.call_direct("q4_g", t_eff_fn, b.t_i64, vec![l_lbl.clone()], vec![]);
            let sum = b.prim(b.t_i64, "add_i64", vec![scaled, cg]);
            let m = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, sum),
            );
            let h50 = mk_handle_const(50, m, vec![l_lbl.clone()]);
            let h100 = mk_handle_const(100, h50, vec![]);
            b.def_fn("probe_q4", t_i64_fn, vec![], h100);
        }

        // nested_mask_contract (normative eval.rs): handle[L->100]{ handle[L->50]{ contract<L>{ mask<L>{ perform L.get() } } } } -> 50
        {
            let p = mk_perform(vec![l_lbl.clone()]);
            let m = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, p),
            );
            let d = b.expr_row(b.t_i64, vec![l_lbl.clone()], M::Reindex(l_lbl.clone(), vec![0], 0, m));
            let h50 = mk_handle_const(50, d, vec![l_lbl.clone()]);
            let h100 = mk_handle_const(100, h50, vec![]);
            b.def_fn("nested_mask_contract", t_i64_fn, vec![], h100);
        }

        // double_mask: handle[L->200]{ handle[L->100]{ handle[L->50]{ mask<L>{ mask<L>{ perform L.get() } } } } } -> 200
        {
            let p = mk_perform(vec![l_lbl.clone()]);
            let m2 = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, p),
            );
            let m1 = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, m2),
            );
            let h50 = mk_handle_const(50, m1, vec![l_lbl.clone(), l_lbl.clone()]);
            let h100 = mk_handle_const(100, h50, vec![l_lbl.clone()]);
            let h200 = mk_handle_const(200, h100, vec![]);
            b.def_fn("double_mask", t_i64_fn, vec![], h200);
        }

        // interleaved: handle[L->100]{ handle[L->50]{ mask<L>{ handle[L->10]{ mask<L>{ perform L.get() } } } } } -> 100
        {
            let p = mk_perform(vec![l_lbl.clone()]);
            let m_in = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, p),
            );
            let h10 = mk_handle_const(10, m_in, vec![l_lbl.clone()]);
            let m_out = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, h10),
            );
            let h50 = mk_handle_const(50, m_out, vec![l_lbl.clone()]);
            let h100 = mk_handle_const(100, h50, vec![]);
            b.def_fn("interleaved_mask_handle_mask", t_i64_fn, vec![], h100);
        }

        // Pack all 6 exact results into distinct decimal bands:
        // q1(1)*1 + q3(1)*10 + q4(1100)*100 + contract(50)*1_000_000 + dm(200)*100_000_000 + il(100)*100_000_000_000
        // = 1 + 10 + 110_000 + 50_000_000 + 20_000_000_000 + 10_000_000_000_000 = 10_020_050_110_011!
        let r1 = b.call_direct("probe_q1", t_i64_fn, b.t_i64, vec![], vec![]);
        let r3 = b.call_direct("probe_q3", t_i64_fn, b.t_i64, vec![], vec![]);
        let r4 = b.call_direct("probe_q4", t_i64_fn, b.t_i64, vec![], vec![]);
        let rd = b.call_direct("nested_mask_contract", t_i64_fn, b.t_i64, vec![], vec![]);
        let rm = b.call_direct("double_mask", t_i64_fn, b.t_i64, vec![], vec![]);
        let ri = b.call_direct(
            "interleaved_mask_handle_mask",
            t_i64_fn,
            b.t_i64,
            vec![],
            vec![],
        );
        let t1 = b.prim(b.t_i64, "mul_i64", vec![r3, b.lit_i64(10)]);
        let s1 = b.prim(b.t_i64, "add_i64", vec![r1, t1]);
        let t2 = b.prim(b.t_i64, "mul_i64", vec![r4, b.lit_i64(100)]);
        let s2 = b.prim(b.t_i64, "add_i64", vec![s1, t2]);
        let t3 = b.prim(b.t_i64, "mul_i64", vec![rd, b.lit_i64(1_000_000)]);
        let s3 = b.prim(b.t_i64, "add_i64", vec![s2, t3]);
        let t4 = b.prim(b.t_i64, "mul_i64", vec![rm, b.lit_i64(100_000_000)]);
        let s4 = b.prim(b.t_i64, "add_i64", vec![s3, t4]);
        let t5 = b.prim(b.t_i64, "mul_i64", vec![ri, b.lit_i64(100_000_000_000)]);
        let s5 = b.prim(b.t_i64, "add_i64", vec![s4, t5]);
        b.def_fn("main", t_i64_fn, vec![], s5);

        let mir = b.finish();
        let (_lir, c_code, code, stdout, stderr) =
            compile_and_run_mir("fable_high1_mask_scoping", &mir, "main");
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(
            stdout.trim(),
            "10020050110011",
            "q1=1, q3=1, q4=1100, contract=50, double_mask=200, interleaved=100"
        );
        assert!(c_code.contains("kt_ev_push_mask"));
        let (allocs, _reuses, _frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 0, "Mask/Dup/Tail handle must do 0 heap allocations");
        assert_eq!(live, 0);
    }

    // -------------------------------------------------------------------------
    // FABLE AUDIT HIGH 2 + LOW 2: Perform arity/op/type & clause binding mismatch
    // (`probe_k2`, `probe_k_more_args`, `probe_j`) rejected cleanly with 0 panics!
    // -------------------------------------------------------------------------
    #[test]
    fn fable_high2_low2_mir_and_lower_perform_arity_op_and_clause_mismatch() {
        // probe_k2: Perform passes 0 args to 1-arg op
        {
            let b = MirBuilder::new();
            b.decl_effect("E", vec![("op", vec![b.t_i64], b.t_i64)]);
            let el = label("E");
            let p = b.expr_row(b.t_i64, vec![el.clone()], M::Perform(el.clone(), sym("op"), None, vec![]));
            let rx = b.fresh_local();
            let a = b.fresh_local();
            let k = b.fresh_local();
            let pr = b.fresh_prompt();
            let h = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: el,
                    state: None,
                    body: p,
                    ret: (rx, b.var(b.t_i64, rx)),
                    clauses: vec![Clause {
                        op: sym("op"),
                        args: vec![a],
                        k: Some(k),
                        shape: ResumeKind::Tail,
                        body: b.expr(b.t_i64, M::Resume(k, b.var(b.t_i64, a), None)),
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", tm, vec![], h);
            let mir = b.finish();
            let e1 = verify_mir(&mir).expect_err("probe_k2 must fail verify_mir");
            assert!(e1.iter().any(|s| s.contains("arity mismatch")), "{e1:?}");
            assert!(lower_mir_to_lir(&mir).is_err());
        }

        // probe_k_more_args: Perform passes 2 args to 1-arg op
        {
            let b = MirBuilder::new();
            b.decl_effect("E", vec![("op", vec![b.t_i64], b.t_i64)]);
            let el = label("E");
            let p = b.expr_row(
                b.t_i64,
                vec![el.clone()],
                M::Perform(el.clone(), sym("op"), None, vec![b.lit_i64(1), b.lit_i64(2)]),
            );
            let rx = b.fresh_local();
            let a = b.fresh_local();
            let k = b.fresh_local();
            let pr = b.fresh_prompt();
            let h = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: el,
                    state: None,
                    body: p,
                    ret: (rx, b.var(b.t_i64, rx)),
                    clauses: vec![Clause {
                        op: sym("op"),
                        args: vec![a],
                        k: Some(k),
                        shape: ResumeKind::Tail,
                        body: b.expr(b.t_i64, M::Resume(k, b.var(b.t_i64, a), None)),
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", tm, vec![], h);
            let mir = b.finish();
            let e1 = verify_mir(&mir).expect_err("probe_k_more_args must fail verify_mir");
            assert!(e1.iter().any(|s| s.contains("arity mismatch")), "{e1:?}");
            assert!(lower_mir_to_lir(&mir).is_err());
        }

        // probe_k_wrong_ty: Perform passes Float to Int op
        {
            let b = MirBuilder::new();
            b.decl_effect("E", vec![("op", vec![b.t_i64], b.t_i64)]);
            let el = label("E");
            let p = b.expr_row(
                b.t_i64,
                vec![el.clone()],
                M::Perform(el.clone(), sym("op"), None, vec![b.lit_f64(3.5)]),
            );
            let rx = b.fresh_local();
            let a = b.fresh_local();
            let k = b.fresh_local();
            let pr = b.fresh_prompt();
            let h = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: el,
                    state: None,
                    body: p,
                    ret: (rx, b.var(b.t_i64, rx)),
                    clauses: vec![Clause {
                        op: sym("op"),
                        args: vec![a],
                        k: Some(k),
                        shape: ResumeKind::Tail,
                        body: b.expr(b.t_i64, M::Resume(k, b.var(b.t_i64, a), None)),
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", tm, vec![], h);
            let mir = b.finish();
            let e1 = verify_mir(&mir).expect_err("wrong Perform arg type must fail verify_mir");
            assert!(e1.iter().any(|s| s.contains("type mismatch")), "{e1:?}");
            assert!(lower_mir_to_lir(&mir).is_err());
        }

        // probe_j: Handler clause binds 2 locals for a 1-arg op (must return clean Err, NEVER panic!)
        {
            let b = MirBuilder::new();
            b.decl_effect("E", vec![("op", vec![b.t_i64], b.t_i64)]);
            let el = label("E");
            let p = b.expr_row(
                b.t_i64,
                vec![el.clone()],
                M::Perform(el.clone(), sym("op"), None, vec![b.lit_i64(42)]),
            );
            let rx = b.fresh_local();
            let a1 = b.fresh_local();
            let a2 = b.fresh_local();
            let k = b.fresh_local();
            let pr = b.fresh_prompt();
            let h = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: el,
                    state: None,
                    body: p,
                    ret: (rx, b.var(b.t_i64, rx)),
                    clauses: vec![Clause {
                        op: sym("op"),
                        args: vec![a1, a2],
                        k: Some(k),
                        shape: ResumeKind::Tail,
                        body: b.expr(b.t_i64, M::Resume(k, b.var(b.t_i64, a1), None)),
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", tm, vec![], h);
            let mir = b.finish();
            let e1 = verify_mir(&mir).expect_err("probe_j must fail verify_mir cleanly");
            assert!(e1.iter().any(|s| s.contains("arity mismatch")), "{e1:?}");
            let e2 = lower_mir_to_lir(&mir).expect_err("probe_j must fail lower_mir_to_lir cleanly");
            assert!(e2.iter().any(|s| s.contains("arity mismatch")), "{e2:?}");
        }
    }

    // -------------------------------------------------------------------------
    // FABLE AUDIT MEDIUM: `@fbip(0)` nested reuse soundness!
    //   - `probe_r0_control`: fresh Pair(Cell(10, 20), Cell(30, 40)) -> `@fbip(0) swap_inner`
    //     PASSES with allocations=3, reuses=2, live_blocks=0!
    //   - `probe_r1_shared_child`: Pair(shared_cell, ...) -> REJECTED by verify_lir!
    //   - `probe_r2_extracted_child`: extract c = p.0, pass p to swap_inner -> REJECTED by verify_lir!
    // -------------------------------------------------------------------------
    #[test]
    fn fable_medium_probe_r0_control_and_r1_r2_rejections() {
        fn build_nested_pair_mir(mode: u8) -> Mir {
            let b = MirBuilder::new();
            let t_cell = b.adt_ty("Cell");
            let t_pair = b.adt_ty("Pair");
            b.decl_adt("Cell", AdtRepr::Heap, vec![("Cell", 0, vec![b.t_i64, b.t_i64])]);
            b.decl_adt("Pair", AdtRepr::Heap, vec![("Pair", 0, vec![t_cell, t_cell])]);

            // @fbip(0) swap_inner(unique p: Pair) -> Pair:
            //   match p { Pair(c, other) => match c { Cell(x, y) => Pair(Cell(y, x), other) } }
            let p_arg = b.fresh_local();
            let c_l = b.fresh_local();
            let o_l = b.fresh_local();
            let x_l = b.fresh_local();
            let y_l = b.fresh_local();
            let swapped_cell = b.construct(t_cell, "Cell", vec![b.var(b.t_i64, y_l), b.var(b.t_i64, x_l)]);
            let swapped_pair = b.construct(t_pair, "Pair", vec![swapped_cell, b.var(t_cell, o_l)]);
            let match_c = b.expr(
                t_pair,
                M::Match(
                    b.var(t_cell, c_l),
                    vec![(
                        Pattern::Construct(sym("Cell"), vec![Pattern::Bind(x_l), Pattern::Bind(y_l)]),
                        swapped_pair,
                    )],
                ),
            );
            let match_p = b.expr(
                t_pair,
                M::Match(
                    b.var(t_pair, p_arg),
                    vec![(
                        Pattern::Construct(sym("Pair"), vec![Pattern::Bind(c_l), Pattern::Bind(o_l)]),
                        match_c,
                    )],
                ),
            );
            let t_swap = b.fn_ty(vec![t_pair], t_pair, vec![]);
            b.def_fn("swap_inner", t_swap, vec![p_arg], match_p);
            b.mark_fbip("swap_inner", &[0]);

            // score_cell(c: Cell) -> Int = c.0 * 10 + c.1
            let sc_p = b.fresh_local();
            let sc0 = b.field(b.t_i64, b.var(t_cell, sc_p), 0);
            let sc1 = b.field(b.t_i64, b.var(t_cell, sc_p), 1);
            let sc_mul = b.prim(b.t_i64, "mul_i64", vec![sc0, b.lit_i64(10)]);
            let sc_sum = b.prim(b.t_i64, "add_i64", vec![sc_mul, sc1]);
            let t_sc = b.fn_ty(vec![t_cell], b.t_i64, vec![]);
            b.def_fn("score_cell", t_sc, vec![sc_p], sc_sum);

            // score_pair(p: Pair) -> Int = score_cell(p.0) * 1000 + score_cell(p.1)
            let sp_p = b.fresh_local();
            let sp_c0 = b.fresh_local();
            let sp_c1 = b.fresh_local();
            let s0 = b.call_direct("score_cell", t_sc, b.t_i64, vec![], vec![b.var(t_cell, sp_c0)]);
            let s1 = b.call_direct("score_cell", t_sc, b.t_i64, vec![], vec![b.var(t_cell, sp_c1)]);
            let s0m = b.prim(b.t_i64, "mul_i64", vec![s0, b.lit_i64(1000)]);
            let sp_sum = b.prim(b.t_i64, "add_i64", vec![s0m, s1]);
            let sp_body = b.expr(
                b.t_i64,
                M::Match(
                    b.var(t_pair, sp_p),
                    vec![(
                        Pattern::Construct(sym("Pair"), vec![Pattern::Bind(sp_c0), Pattern::Bind(sp_c1)]),
                        sp_sum,
                    )],
                ),
            );
            let t_sp = b.fn_ty(vec![t_pair], b.t_i64, vec![]);
            b.def_fn("score_pair", t_sp, vec![sp_p], sp_body);

            let t_main = b.fn_ty(vec![], b.t_i64, vec![]);
            let main_body = match mode {
                0 => {
                    // probe_r0_control: fresh Pair(Cell(1, 2), Cell(3, 4)) -> swap_inner -> score_pair
                    // Expected: Cell(2, 1) -> 21, Cell(3, 4) -> 34 => 21034, allocs=3, reuses=2!
                    let c1 = b.construct(t_cell, "Cell", vec![b.lit_i64(1), b.lit_i64(2)]);
                    let c2 = b.construct(t_cell, "Cell", vec![b.lit_i64(3), b.lit_i64(4)]);
                    let pair = b.construct(t_pair, "Pair", vec![c1, c2]);
                    let swapped = b.call_direct("swap_inner", t_swap, t_pair, vec![], vec![pair]);
                    b.call_direct("score_pair", t_sp, b.t_i64, vec![], vec![swapped])
                }
                1 => {
                    // probe_r1_shared_child: shared `c1` placed into Pair AND read afterwards!
                    let c1_l = b.fresh_local();
                    let p2_l = b.fresh_local();
                    let c1_init = b.construct(t_cell, "Cell", vec![b.lit_i64(1), b.lit_i64(2)]);
                    let c2 = b.construct(t_cell, "Cell", vec![b.lit_i64(3), b.lit_i64(4)]);
                    let pair = b.construct(t_pair, "Pair", vec![b.var(t_cell, c1_l), c2]);
                    let swapped = b.call_direct("swap_inner", t_swap, t_pair, vec![], vec![pair]);
                    let sp = b.call_direct("score_pair", t_sp, b.t_i64, vec![], vec![b.var(t_pair, p2_l)]);
                    let sc = b.call_direct("score_cell", t_sc, b.t_i64, vec![], vec![b.var(t_cell, c1_l)]);
                    let total = b.prim(b.t_i64, "add_i64", vec![sp, sc]);
                    let e2 = b.let_(b.t_i64, p2_l, swapped, total);
                    b.let_(b.t_i64, c1_l, c1_init, e2)
                }
                _ => {
                    // probe_r2_extracted_child: extract `ext = p.0`, then pass `p` to swap_inner while `ext` stays alive!
                    let p_l = b.fresh_local();
                    let ext_l = b.fresh_local();
                    let p2_l = b.fresh_local();
                    let c1 = b.construct(t_cell, "Cell", vec![b.lit_i64(1), b.lit_i64(2)]);
                    let c2 = b.construct(t_cell, "Cell", vec![b.lit_i64(3), b.lit_i64(4)]);
                    let p_init = b.construct(t_pair, "Pair", vec![c1, c2]);
                    let ext_init = b.field(t_cell, b.var(t_pair, p_l), 0);
                    let swapped = b.call_direct("swap_inner", t_swap, t_pair, vec![], vec![b.var(t_pair, p_l)]);
                    let sp = b.call_direct("score_pair", t_sp, b.t_i64, vec![], vec![b.var(t_pair, p2_l)]);
                    let sc = b.call_direct("score_cell", t_sc, b.t_i64, vec![], vec![b.var(t_cell, ext_l)]);
                    let total = b.prim(b.t_i64, "add_i64", vec![sp, sc]);
                    let e3 = b.let_(b.t_i64, p2_l, swapped, total);
                    let e2 = b.let_(b.t_i64, ext_l, ext_init, e3);
                    b.let_(b.t_i64, p_l, p_init, e2)
                }
            };
            b.def_fn("main", t_main, vec![], main_body);
            b.finish()
        }

        // probe_r0_control: PASSES with allocations=3, reuses=2, live_blocks=0!
        let mir_r0 = build_nested_pair_mir(0);
        let (_lir, _c, code, stdout, stderr) =
            compile_and_run_mir("fable_medium_probe_r0_control", &mir_r0, "main");
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(stdout.trim(), "21034");
        let (allocs, reuses, frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 3, "2 Cells + 1 Pair allocated, 0 fresh allocs inside swap_inner");
        assert_eq!(reuses, 2, "both Pair and inner Cell reused in place");
        assert_eq!(frees, 3);
        assert_eq!(live, 0);

        // probe_r1_shared_child: REJECTED by verify_lir!
        let mir_r1 = build_nested_pair_mir(1);
        verify_mir(&mir_r1).expect("r1 Mir valid");
        let err_r1 = lower_mir_to_lir(&mir_r1)
            .expect_err("probe_r1_shared_child MUST be rejected by verify_lir");
        assert!(
            err_r1.iter().any(|e| e.contains("call requires unique owner")),
            "expected unique owner error for probe_r1, got {err_r1:?}"
        );

        // probe_r2_extracted_child: REJECTED by verify_lir!
        let mir_r2 = build_nested_pair_mir(2);
        verify_mir(&mir_r2).expect("r2 Mir valid");
        let err_r2 = lower_mir_to_lir(&mir_r2)
            .expect_err("probe_r2_extracted_child MUST be rejected by verify_lir");
        assert!(
            err_r2.iter().any(|e| e.contains("call requires unique owner")),
            "expected unique owner error for probe_r2, got {err_r2:?}"
        );
    }

    // -------------------------------------------------------------------------
    // FABLE AUDIT LOW 1: Explicit E_NATIVE_UNSUPPORTED on effectful Tail / Once
    // prelude / Never / return / finally clauses!
    // -------------------------------------------------------------------------
    #[test]
    fn fable_low1_effectful_clauses_lower_including_once_prelude() {
        // Since v0.2b-3B effectful Tail, Never, return and finally clauses
        // lower (and pass verify_lir); since v0.3 Wave 3-2A an effectful
        // Once prelude lowers too (through ClaimYield).
        let assert_supported = |name: &str, mir: &Mir| {
            verify_mir(mir).unwrap_or_else(|e| panic!("{name}: test Mir invalid: {e:?}"));
            if let Err(errs) = lower_mir_to_lir(mir) {
                panic!("{name}: must lower, got {errs:?}");
            }
        };

        // 1. Effectful Tail clause
        {
            let b = MirBuilder::new();
            b.decl_effect("A", vec![("a", vec![], b.t_i64)]);
            b.decl_effect("B", vec![("b", vec![], b.t_i64)]);
            let al = label("A");
            let bl = label("B");
            let pa = b.expr_row(b.t_i64, vec![al.clone()], M::Perform(al.clone(), sym("a"), None, vec![]));
            let rx = b.fresh_local();
            let k = b.fresh_local();
            let pb = b.expr_row(b.t_i64, vec![bl.clone()], M::Perform(bl.clone(), sym("b"), None, vec![]));
            let cbody = b.expr_row(b.t_i64, vec![bl.clone()], M::Resume(k, pb, None));
            let pr = b.fresh_prompt();
            let h = b.expr_row(
                b.t_i64,
                vec![bl.clone()],
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: al,
                    state: None,
                    body: pa,
                    ret: (rx, b.var(b.t_i64, rx)),
                    clauses: vec![Clause {
                        op: sym("a"),
                        args: vec![],
                        k: Some(k),
                        shape: ResumeKind::Tail,
                        body: cbody,
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![bl]);
            b.def_fn("main", tm, vec![], h);
            assert_supported("effectful_tail_clause", &b.finish());
        }

        // 2. Effectful Once prelude
        {
            let b = MirBuilder::new();
            b.decl_effect("A", vec![("a", vec![], b.t_i64)]);
            b.decl_effect("B", vec![("b", vec![], b.t_i64)]);
            let al = label("A");
            let bl = label("B");
            let pa = b.expr_row(b.t_i64, vec![al.clone()], M::Perform(al.clone(), sym("a"), None, vec![]));
            let rx = b.fresh_local();
            let k = b.fresh_local();
            let tmp = b.fresh_local();
            let r = b.fresh_local();
            let pb = b.expr_row(b.t_i64, vec![bl.clone()], M::Perform(bl.clone(), sym("b"), None, vec![]));
            let res_e = b.expr(b.t_i64, M::Resume(k, b.var(b.t_i64, tmp), None));
            let post = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, r), b.lit_i64(1)]);
            let inner = b.let_(b.t_i64, r, res_e, post);
            let cbody = b.expr_row(b.t_i64, vec![bl.clone()], M::Let(tmp, pb, inner));
            let pr = b.fresh_prompt();
            let h = b.expr_row(
                b.t_i64,
                vec![bl.clone()],
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: al,
                    state: None,
                    body: pa,
                    ret: (rx, b.var(b.t_i64, rx)),
                    clauses: vec![Clause {
                        op: sym("a"),
                        args: vec![],
                        k: Some(k),
                        shape: ResumeKind::Once,
                        body: cbody,
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![bl]);
            b.def_fn("main", tm, vec![], h);
            // v0.3 Wave 3-2A: an effectful Once prelude now lowers through
            // ClaimYield instead of being E_NATIVE_UNSUPPORTED.
            assert_supported("effectful_once_prelude", &b.finish());
        }

        // 3. Effectful Never clause
        {
            let b = MirBuilder::new();
            b.decl_effect("A", vec![("a", vec![], b.t_i64)]);
            b.decl_effect("B", vec![("b", vec![], b.t_i64)]);
            let al = label("A");
            let bl = label("B");
            let pa = b.expr_row(b.t_i64, vec![al.clone()], M::Perform(al.clone(), sym("a"), None, vec![]));
            let rx = b.fresh_local();
            let pb = b.expr_row(b.t_i64, vec![bl.clone()], M::Perform(bl.clone(), sym("b"), None, vec![]));
            let pr = b.fresh_prompt();
            let h = b.expr_row(
                b.t_i64,
                vec![bl.clone()],
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: al,
                    state: None,
                    body: pa,
                    ret: (rx, b.var(b.t_i64, rx)),
                    clauses: vec![Clause {
                        op: sym("a"),
                        args: vec![],
                        k: None,
                        shape: ResumeKind::Never,
                        body: pb,
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![bl]);
            b.def_fn("main", tm, vec![], h);
            assert_supported("effectful_never_clause", &b.finish());
        }

        // 4. Effectful return clause
        {
            let b = MirBuilder::new();
            b.decl_effect("A", vec![("a", vec![], b.t_i64)]);
            b.decl_effect("B", vec![("b", vec![], b.t_i64)]);
            let al = label("A");
            let bl = label("B");
            let pa = b.expr_row(b.t_i64, vec![al.clone()], M::Perform(al.clone(), sym("a"), None, vec![]));
            let rx = b.fresh_local();
            let pb = b.expr_row(b.t_i64, vec![bl.clone()], M::Perform(bl.clone(), sym("b"), None, vec![]));
            let pr = b.fresh_prompt();
            let h = b.expr_row(
                b.t_i64,
                vec![bl.clone()],
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: al,
                    state: None,
                    body: pa,
                    ret: (rx, pb),
                    clauses: vec![Clause {
                        op: sym("a"),
                        args: vec![],
                        k: None,
                        shape: ResumeKind::Never,
                        body: b.lit_i64(1),
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![bl]);
            b.def_fn("main", tm, vec![], h);
            assert_supported("effectful_return_clause", &b.finish());
        }

        // 5. Effectful finally clause
        {
            let b = MirBuilder::new();
            b.decl_effect("A", vec![("a", vec![], b.t_i64)]);
            b.decl_effect("B", vec![("b", vec![], b.t_unit)]);
            let al = label("A");
            let bl = label("B");
            let pa = b.expr_row(b.t_i64, vec![al.clone()], M::Perform(al.clone(), sym("a"), None, vec![]));
            let rx = b.fresh_local();
            let pb = b.expr_row(b.t_unit, vec![bl.clone()], M::Perform(bl.clone(), sym("b"), None, vec![]));
            let pr = b.fresh_prompt();
            let h = b.expr_row(
                b.t_i64,
                vec![bl.clone()],
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: al,
                    state: None,
                    body: pa,
                    ret: (rx, b.var(b.t_i64, rx)),
                    clauses: vec![Clause {
                        op: sym("a"),
                        args: vec![],
                        k: None,
                        shape: ResumeKind::Never,
                        body: b.lit_i64(1),
                    }],
                    finally: Some(pb),
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![bl]);
            b.def_fn("main", tm, vec![], h);
            assert_supported("effectful_finally_clause", &b.finish());
        }
    }

    // -------------------------------------------------------------------------
    // FABLE AUDIT LOW 3: Exact `is_diverge_label` + `probe_i` (Once postlude
    // referencing handler state binding rejected with E_NATIVE_UNSUPPORTED).
    // -------------------------------------------------------------------------
    #[test]
    fn fable_low3_diverge_label_exact_and_probe_i_postlude_state() {
        let mk_lbl = |pkg: &str, mods: Vec<&str>, path: Vec<&str>| Label {
            effect: Sym(
                pkg.into(),
                mods.into_iter().map(String::from).collect(),
                DefPath {
                    namespace: "effect".into(),
                    path: path.into_iter().map(String::from).collect(),
                    disambiguator: 0,
                },
            ),
            args: vec![],
        };

        // Canonical built-in Div/Diverge -> true
        assert!(is_diverge_label(&mk_lbl("", vec![], vec!["Div"])));
        assert!(is_diverge_label(&mk_lbl("", vec![], vec!["Diverge"])));
        assert!(is_diverge_label(&mk_lbl("std", vec!["std"], vec!["Div"])));
        assert!(is_diverge_label(&mk_lbl("core@1", vec!["Core"], vec!["Diverge"])));

        // User-defined my_mod::Div, non-builtin package, nested path, type args -> false!
        assert!(!is_diverge_label(&mk_lbl("app@1", vec!["my_mod"], vec!["Div"])));
        assert!(!is_diverge_label(&mk_lbl("e2e@1", vec!["Test"], vec!["Div"])));
        assert!(!is_diverge_label(&mk_lbl("std", vec!["my_mod"], vec!["Div"])));
        assert!(!is_diverge_label(&mk_lbl("", vec![], vec!["my_mod", "Div"])));
        assert!(!is_diverge_label(&Label {
            args: vec![Arg::Type(T(0))],
            ..mk_lbl("std", vec![], vec!["Div"])
        }));

        // probe_i: Stateful Once handler whose postlude reads state local `st` -> E_NATIVE_UNSUPPORTED!
        {
            let b = MirBuilder::new();
            b.decl_effect("Tick", vec![("tick", vec![], b.t_unit)]);
            let tl = label("Tick");
            let u = b.fresh_local();
            let pt = b.expr_row(b.t_unit, vec![tl.clone()], M::Perform(tl.clone(), sym("tick"), None, vec![]));
            let body = b.let_(b.t_i64, u, pt, b.lit_i64(10));
            let st_l = b.fresh_local();
            let rx = b.fresh_local();
            let k = b.fresh_local();
            let r = b.fresh_local();
            let next_st = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, st_l), b.lit_i64(1)]);
            let res_e = b.expr(b.t_i64, M::Resume(k, b.lit_unit(), Some(next_st)));
            // Postlude reads handler state binding `st_l` after resume!
            let post = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, r), b.var(b.t_i64, st_l)]);
            let cbody = b.let_(b.t_i64, r, res_e, post);
            let pr = b.fresh_prompt();
            let h = b.expr(
                b.t_i64,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: tl,
                    state: Some((st_l, b.lit_i64(0))),
                    body,
                    ret: (rx, b.var(b.t_i64, rx)),
                    clauses: vec![Clause {
                        op: sym("tick"),
                        args: vec![],
                        k: Some(k),
                        shape: ResumeKind::Once,
                        body: cbody,
                    }],
                    finally: None,
                }),
            );
            let tm = b.fn_ty(vec![], b.t_i64, vec![]);
            b.def_fn("main", tm, vec![], h);
            let mir = b.finish();
            verify_mir(&mir).expect("probe_i Mir valid");
            // v0.3 Wave 3-2A: lowers through ClaimYield; the postlude reads
            // the clause-entry state (0), not the resumed state (1): 10 + 0.
            let (_lir, _c, code, stdout, stderr) =
                compile_and_run_mir("fable_low3_probe_i", &mir, "main");
            assert_eq!(code, 0, "probe_i stderr:\n{stderr}");
            assert_eq!(stdout.trim(), "10", "probe_i");
        }
    }

    // -------------------------------------------------------------------------
    // Contraction and mask compose in nesting order (4 parity probes)
    //   Inside `handle[L->100]{ handle[L->50]{ ... } }`:
    //     - probe_dm1: contract<L>{ mask<L>{ perform L } }                         -> 50
    //     - probe_dm2: contract<L>{ lifted_masked() } (mask inside callee!)        -> 50
    //     - probe_dm3: mask<L>{ contract<L>{ perform L } }                         -> 100
    //     - probe_dm6: mask<L>{ handle[L->1]{ contract<L>{ mask<L>{ perform L } } } } -> 1
    // -------------------------------------------------------------------------
    #[test]
    fn contraction_and_mask_compose_in_nesting_order() {
        let b = MirBuilder::new();
        b.decl_effect("L", vec![("get", vec![], b.t_i64)]);
        let l_lbl = label("L");

        let mk_handle_const = |val: i64, body: E, outer_row: Vec<Label>| -> E {
            let rx = b.fresh_local();
            let k = b.fresh_local();
            let pr = b.fresh_prompt();
            let ret_e = b.var(b.t_i64, rx);
            let cl_body = b.expr(b.t_i64, M::Resume(k, b.lit_i64(val), None));
            b.expr_row(
                b.t_i64,
                outer_row,
                M::Handle(Handler {
                    prompt: pr,
                    fresh: None,
                    label: l_lbl.clone(),
                    state: None,
                    body,
                    ret: (rx, ret_e),
                    clauses: vec![Clause {
                        op: sym("get"),
                        args: vec![],
                        k: Some(k),
                        shape: ResumeKind::Tail,
                        body: cl_body,
                    }],
                    finally: None,
                }),
            )
        };

        let mk_perform = |row: Vec<Label>| -> E {
            b.expr_row(b.t_i64, row, M::Perform(l_lbl.clone(), sym("get"), None, vec![]))
        };

        let t_i64_fn = b.fn_ty(vec![], b.t_i64, vec![]);
        let t_eff_fn = b.fn_ty(vec![], b.t_i64, vec![l_lbl.clone(), l_lbl.clone()]);

        // lifted_masked() : () -[L, L]-> Int = mask<L>{ perform L.get() }
        {
            let p = mk_perform(vec![l_lbl.clone()]);
            let m = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, p),
            );
            b.def_fn("lifted_masked", t_eff_fn, vec![], m);
        }

        // probe_dm1: handle[L->100]{ handle[L->50]{ contract<L>{ mask<L>{ perform L } } } } -> 50
        {
            let p = mk_perform(vec![l_lbl.clone()]);
            let m = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, p),
            );
            let d = b.expr_row(b.t_i64, vec![l_lbl.clone()], M::Reindex(l_lbl.clone(), vec![0], 0, m));
            let h50 = mk_handle_const(50, d, vec![l_lbl.clone()]);
            let h100 = mk_handle_const(100, h50, vec![]);
            b.def_fn("probe_dm1", t_i64_fn, vec![], h100);
        }

        // probe_dm2: handle[L->100]{ handle[L->50]{ contract<L>{ lifted_masked() } } } -> 50
        {
            let call_m = b.call_direct(
                "lifted_masked",
                t_eff_fn,
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                vec![],
            );
            let d = b.expr_row(b.t_i64, vec![l_lbl.clone()], M::Reindex(l_lbl.clone(), vec![0], 0, call_m));
            let h50 = mk_handle_const(50, d, vec![l_lbl.clone()]);
            let h100 = mk_handle_const(100, h50, vec![]);
            b.def_fn("probe_dm2", t_i64_fn, vec![], h100);
        }

        // probe_dm3: handle[L->100]{ handle[L->50]{ mask<L>{ contract<L>{ perform L } } } } -> 100
        {
            let p = mk_perform(vec![l_lbl.clone()]);
            let d = b.expr_row(b.t_i64, vec![l_lbl.clone()], M::Reindex(l_lbl.clone(), vec![0], 0, p));
            let m = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, d),
            );
            let h50 = mk_handle_const(50, m, vec![l_lbl.clone()]);
            let h100 = mk_handle_const(100, h50, vec![]);
            b.def_fn("probe_dm3", t_i64_fn, vec![], h100);
        }

        // probe_dm6: handle[L->100]{ handle[L->50]{ mask<L>{ handle[L->1]{ contract<L>{ mask<L>{ perform L } } } } } } -> 1
        {
            let p = mk_perform(vec![l_lbl.clone()]);
            let m_in = b.expr_row(
                b.t_i64,
                vec![l_lbl.clone(), l_lbl.clone()],
                M::Mask(l_lbl.clone(), 0, p),
            );
            let d_in = b.expr_row(b.t_i64, vec![l_lbl.clone()], M::Reindex(l_lbl.clone(), vec![0], 0, m_in));
            let h1 = mk_handle_const(1, d_in, vec![]);
            let m_out = b.expr_row(b.t_i64, vec![l_lbl.clone()], M::Mask(l_lbl.clone(), 0, h1));
            let h50 = mk_handle_const(50, m_out, vec![l_lbl.clone()]);
            let h100 = mk_handle_const(100, h50, vec![]);
            b.def_fn("probe_dm6", t_i64_fn, vec![], h100);
        }

        // Pack all 4 exact results into distinct decimal bands:
        // dm1(50)*1 + dm2(50)*1_000 + dm3(100)*1_000_000 + dm6(1)*1_000_000_000 = 1_100_050_050
        let r1 = b.call_direct("probe_dm1", t_i64_fn, b.t_i64, vec![], vec![]);
        let r2 = b.call_direct("probe_dm2", t_i64_fn, b.t_i64, vec![], vec![]);
        let r3 = b.call_direct("probe_dm3", t_i64_fn, b.t_i64, vec![], vec![]);
        let r6 = b.call_direct("probe_dm6", t_i64_fn, b.t_i64, vec![], vec![]);
        let t2 = b.prim(b.t_i64, "mul_i64", vec![r2, b.lit_i64(1_000)]);
        let s1 = b.prim(b.t_i64, "add_i64", vec![r1, t2]);
        let t3 = b.prim(b.t_i64, "mul_i64", vec![r3, b.lit_i64(1_000_000)]);
        let s2 = b.prim(b.t_i64, "add_i64", vec![s1, t3]);
        let t6 = b.prim(b.t_i64, "mul_i64", vec![r6, b.lit_i64(1_000_000_000)]);
        let s3 = b.prim(b.t_i64, "add_i64", vec![s2, t6]);
        b.def_fn("main", t_i64_fn, vec![], s3);

        let mir = b.finish();
        let (_lir, c_code, code, stdout, stderr) =
            compile_and_run_mir("contraction_mask_probes", &mir, "main");
        assert_eq!(code, 0, "stderr:\n{stderr}");
        assert_eq!(
            stdout.trim(),
            "1100050050",
            "expected dm1=50, dm2=50, dm3=100, dm6=1"
        );
        assert!(c_code.contains("kt_ev_push_mask"));
        let (allocs, _reuses, _frees, live) = parse_stats(&stderr);
        assert_eq!(allocs, 0, "Reindex/Mask/Tail handle must perform 0 heap allocations");
        assert_eq!(live, 0);
    }

    // =========================================================================
    // Wave 2b-3A gates: closures, per-KtCtx globals, runtime objects, host
    // effects, the stack guard, `--stats` and bindgen, all through
    // `emit_c11_with_config` and clang ASan/UBSan (UB is fatal).
    // =========================================================================
    use crate::c_emit_v2::{emit_c11_with_config, EmitConfig};
    use crate::lir::{KeyKind, RtOp, ValTag};
    use std::path::Path;

    const GATE_CFLAGS: &[&str] = &[
        "-std=c11",
        "-O2",
        "-g",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=address,undefined",
        "-fno-sanitize-recover=undefined",
    ];

    fn gate_lir(name: &str, mir: &Mir) -> Lir {
        verify_mir(mir).unwrap_or_else(|e| panic!("{name}: verify_mir failed: {e:?}"));
        let lir = lower_mir_to_lir(mir).unwrap_or_else(|e| panic!("{name}: lower_mir_to_lir failed: {e:?}"));
        verify_lir_for_emission(&lir).unwrap_or_else(|e| panic!("{name}: verify_lir_for_emission failed: {e:?}"));
        lir
    }

    fn gate_cfg(mode: EmitMode, stats: bool) -> EmitConfig {
        let mut cfg = EmitConfig::new(mode);
        cfg.stats = stats;
        cfg
    }

    /// Build generated C (strict warnings, ASan + UBSan) plus the runtime and
    /// `extra` files (`.c` files are compiled; others, e.g. headers, are only written).
    fn gate_build(name: &str, c_code: &str, extra: &[(&str, &str)], cflags: &[&str]) -> PathBuf {
        let dir = test_tmp_dir(name);
        let rt = runtime_dir();
        let gen_c = dir.join("gen.c");
        std::fs::write(&gen_c, c_code).expect("write gen.c");
        let gen_o = dir.join("gen.o");
        let out = test_cc_cmd()
            .arg("-c")
            .args(GATE_CFLAGS)
            .args(["-Wpedantic", "-Wshadow", "-Wmisleading-indentation"])
            .args(cflags)
            .arg("-I")
            .arg(&rt)
            .arg(&gen_c)
            .arg("-o")
            .arg(&gen_o)
            .output()
            .expect("run clang -c");
        assert!(
            out.status.success(),
            "{name}: clang failed on generated C:\n{}\n--- C CODE ---\n{c_code}",
            String::from_utf8_lossy(&out.stderr)
        );
        let bin = dir.join("prog");
        let mut cmd = test_cc_cmd();
        cmd.args(GATE_CFLAGS)
            .args(cflags)
            .arg("-I")
            .arg(&rt)
            .arg("-I")
            .arg(&dir)
            .arg(&gen_o)
            .arg(rt.join("runtime_v2.c"))
            .arg(rt.join("rt_collections.c"));
        for (fname, src) in extra {
            let p = dir.join(fname);
            std::fs::write(&p, src).expect("write extra file");
            if fname.ends_with(".c") {
                cmd.arg(p);
            }
        }
        let out = cmd.arg("-lm").arg("-o").arg(&bin).output().expect("run C link");
        assert!(out.status.success(), "{name}: link failed:\n{}", String::from_utf8_lossy(&out.stderr));
        bin
    }

    fn gate_run(bin: &Path) -> (i32, String, String) {
        let out = Command::new(bin).output().expect("run binary");
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    fn assert_no_sanitizer_reports(name: &str, stderr: &str) {
        assert!(
            !stderr.contains("runtime error") && !stderr.contains("AddressSanitizer"),
            "{name}: sanitizer report:\n{stderr}"
        );
    }

    /// Parse a `STATS label=<label> k=v ...` line from stdout.
    fn stats_of(stdout: &str, label: &str) -> BTreeMap<String, u64> {
        let pre = format!("STATS label={label} ");
        let line = stdout
            .lines()
            .find(|l| l.starts_with(&pre))
            .unwrap_or_else(|| panic!("missing `{pre}` line in stdout:\n{stdout}"));
        line[pre.len()..]
            .split_whitespace()
            .map(|kv| {
                let (k, v) = kv.split_once('=').expect("k=v");
                (k.to_string(), v.parse().expect("u64 stat"))
            })
            .collect()
    }

    fn rt(b: &MirBuilder, ty: T, op: RtOp, args: Vec<E>) -> E {
        b.expr(ty, M::Rt(op, args))
    }

    fn str_lit(b: &MirBuilder, t_str: T, s: &str) -> E {
        b.expr(t_str, M::Lit(Literal::String(s.into())))
    }

    fn println_int(b: &MirBuilder, t_str: T, e: E) -> E {
        let shown = rt(b, t_str, RtOp::ShowInt, vec![e]);
        rt(b, b.t_unit, RtOp::HostPrintln, vec![shown])
    }

    /// `first; then` (as `let _ = first in then`).
    fn seq(b: &MirBuilder, ty: T, first: E, then: E) -> E {
        let l = b.fresh_local();
        b.let_(ty, l, first, then)
    }

    // -------------------------------------------------------------------------
    // GATE 1: a closure with an owned heap capture is called indirectly (through
    // a higher-order function and directly) and dropped with 0 leaks.
    // -------------------------------------------------------------------------
    #[test]
    fn gate_1_closure_owned_heap_capture_indirect_call_and_drop() {
        let b = MirBuilder::new();
        let t_str = b.adt_ty("String");
        let t_clo = b.fn_ty(vec![b.t_i64], b.t_i64, vec![]);

        // apply(f, x) = f(x)
        let (f_l, x_l) = (b.fresh_local(), b.fresh_local());
        let call_f = b.expr(b.t_i64, M::Call(b.var(t_clo, f_l), vec![b.var(b.t_i64, x_l)]));
        let t_apply = b.fn_ty(vec![t_clo, b.t_i64], b.t_i64, vec![]);
        b.def_fn("apply", t_apply, vec![f_l, x_l], call_f);

        // main() = let s = "hello"; let f = \y -> y + byte_len(s); println(apply(f, 1) + f(10))
        let (s_l, g_l, y_l, a_l) = (b.fresh_local(), b.fresh_local(), b.fresh_local(), b.fresh_local());
        let len_s = rt(&b, b.t_i64, RtOp::StrByteLen, vec![b.var(t_str, s_l)]);
        let lam_body = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, y_l), len_s]);
        let lam = b.expr(t_clo, M::Lambda(vec![y_l], lam_body));
        let via_apply =
            b.call_direct("apply", t_apply, b.t_i64, vec![], vec![b.var(t_clo, g_l), b.lit_i64(1)]);
        let direct = b.expr(b.t_i64, M::Call(b.var(t_clo, g_l), vec![b.lit_i64(10)]));
        let sum = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, a_l), direct]);
        let body = println_int(&b, t_str, sum);
        let body = b.let_(b.t_unit, a_l, via_apply, body);
        let body = b.let_(b.t_unit, g_l, lam, body);
        let body = b.let_(b.t_unit, s_l, str_lit(&b, t_str, "hello"), body);
        let t_main = b.fn_ty(vec![], b.t_unit, vec![]);
        b.def_fn("main", t_main, vec![], body);

        let lir = gate_lir("gate1", &b.finish());
        let owned_caps = lir.funcs.values().any(|f| {
            f.blocks.iter().any(|bl| {
                bl.insts.iter().any(|(_, op, _)| {
                    matches!(op, Op::MakeClosure { caps, .. }
                        if caps.iter().any(|c| matches!(f.vals[c.index()].rep, Rep::Ref(_))))
                })
            })
        });
        assert!(owned_caps, "closure must capture the String by owned reference");
        let c_code =
            emit_c11_with_config(&lir, &[], &gate_cfg(EmitMode::Exe { entry: sym("main") }, true)).unwrap();
        assert!(c_code.contains("kt_clo_call_"), "indirect closure dispatch expected");
        let bin = gate_build("gate1_closure", &c_code, &[], &[]);
        let (code, out, err) = gate_run(&bin);
        assert_eq!(code, 0, "stdout:\n{out}\nstderr:\n{err}");
        assert_no_sanitizer_reports("gate1", &err);
        assert_eq!(out.lines().next(), Some("21"), "stdout:\n{out}");
        let st = stats_of(&out, "exit");
        assert!(st["allocs"] >= 2, "string + closure env must be heap objects: {st:?}");
        assert_eq!(st["live_bytes"], 0, "closure and its capture must be freed: {st:?}");
    }

    // -------------------------------------------------------------------------
    // GATE 2: per-KtCtx globals are lazily initialised and isolated across two
    // contexts in `--shared` mode (free / trap one, the other is untouched).
    // -------------------------------------------------------------------------
    #[test]
    fn gate_2_shared_globals_isolated_across_contexts() {
        let b = MirBuilder::new();
        let t_dict = b.adt_ty("Dict");
        let t_ord = b.adt_ty("Ord");
        let t_val = b.adt_ty("Value");
        let t_pair = b.ty(Ty::Tuple(vec![b.t_bool, t_val]));

        // init_table() = DictPut(DictPut(DictNew(OrdNew(Int)), 1, 100), 2, 200)
        let o_l = b.fresh_local();
        let d0 = rt(&b, t_dict, RtOp::DictNew(ValTag::Int, ValTag::Int), vec![b.var(t_ord, o_l)]);
        let d1 = rt(&b, t_dict, RtOp::DictPut, vec![d0, b.lit_i64(1), b.lit_i64(100)]);
        let d2 = rt(&b, t_dict, RtOp::DictPut, vec![d1, b.lit_i64(2), b.lit_i64(200)]);
        let init_body = b.let_(t_dict, o_l, rt(&b, t_ord, RtOp::OrdNew(KeyKind::Int), vec![]), d2);
        let t_init = b.fn_ty(vec![], t_dict, vec![]);
        b.def_fn("init_table", t_init, vec![], init_body);
        b.inner.borrow_mut().mir.globals.push(crate::mir::GlobalDef { init: sym("init_table"), ty: t_dict });

        // lookup(k) = match DictGet(TABLE, k) { (found, v) => if found { ValToI64(v) } else { -1 } }
        let (k_l, f_l, v_l) = (b.fresh_local(), b.fresh_local(), b.fresh_local());
        let get = rt(&b, t_pair, RtOp::DictGet, vec![b.expr(t_dict, M::GetGlobal(0)), b.var(b.t_i64, k_l)]);
        let unboxed = rt(&b, b.t_i64, RtOp::ValToI64, vec![b.var(t_val, v_l)]);
        let pick = b.if_(b.t_i64, b.var(b.t_bool, f_l), unboxed, b.lit_i64(-1));
        let body = b.expr(
            b.t_i64,
            M::Match(get, vec![(Pattern::Tuple(vec![Pattern::Bind(f_l), Pattern::Bind(v_l)]), pick)]),
        );
        let t_lookup = b.fn_ty(vec![b.t_i64], b.t_i64, vec![]);
        b.def_fn("lookup", t_lookup, vec![k_l], body);

        // must_lookup(k) = match DictGet(TABLE, k) { (_, v) => ValToI64(v) }  (traps on a miss)
        let (k2_l, v2_l) = (b.fresh_local(), b.fresh_local());
        let get2 = rt(&b, t_pair, RtOp::DictGet, vec![b.expr(t_dict, M::GetGlobal(0)), b.var(b.t_i64, k2_l)]);
        let unboxed2 = rt(&b, b.t_i64, RtOp::ValToI64, vec![b.var(t_val, v2_l)]);
        let body2 = b.expr(
            b.t_i64,
            M::Match(get2, vec![(Pattern::Tuple(vec![Pattern::Wild, Pattern::Bind(v2_l)]), unboxed2)]),
        );
        b.def_fn("must_lookup", t_lookup, vec![k2_l], body2);

        let lir = gate_lir("gate2", &b.finish());
        assert_eq!(lir.globals.len(), 1);
        let exports = [sym("lookup"), sym("must_lookup")];
        let c_code = emit_c11_with_config(&lir, &exports, &gate_cfg(EmitMode::Shared, false)).unwrap();
        assert!(c_code.contains("kt_init_program_globals"));
        let driver = r#"
#include <stdio.h>
#include <string.h>
#include "runtime_v2.h"
extern int32_t kt_export_lookup(KtCtx *, int64_t, int64_t *);
extern int32_t kt_export_must_lookup(KtCtx *, int64_t, int64_t *);
int main(void) {
    KtCtx *a = kt_ctx_new(), *b = kt_ctx_new();
    int64_t r = 0;
    if (!a || !b) return 2;
    kt_ctx_set_stats_enabled(a, 1);
    kt_ctx_set_stats_enabled(b, 1);
    if (kt_export_lookup(a, 1, &r) != K_OK || r != 100) return 10;
    if (kt_stats(b).allocations != 0) return 11; /* b not initialised by a's call */
    if (kt_export_lookup(b, 2, &r) != K_OK || r != 200) return 12;
    if (kt_stats(b).allocations == 0) return 13; /* b built its own table */
    if (kt_export_lookup(a, 3, &r) != K_OK || r != -1) return 14;
    /* Trap in a: a is poisoned, b is untouched. */
    if (kt_export_must_lookup(a, 9, &r) != K_TRAP) return 15;
    {
        uint32_t code = 0, span = 0; const char *msg = NULL;
        kt_ctx_error(a, &code, &span, &msg);
        if (!msg || strstr(msg, "conversion") == NULL) return 16;
    }
    if (kt_export_must_lookup(b, 1, &r) != K_OK || r != 100) return 17;
    kt_ctx_free(a); /* frees a's globals; b's table must survive (ASan checks) */
    if (kt_export_lookup(b, 1, &r) != K_OK || r != 100) return 18;
    if (kt_export_lookup(b, 2, &r) != K_OK || r != 200) return 19;
    kt_ctx_free(b);
    puts("GLOBALS_ISOLATED");
    return 0;
}
"#;
        let bin = gate_build("gate2_globals", &c_code, &[("driver.c", driver)], &[]);
        let (code, out, err) = gate_run(&bin);
        assert_no_sanitizer_reports("gate2", &err);
        assert_eq!(code, 0, "stdout:\n{out}\nstderr:\n{err}");
        assert!(out.contains("GLOBALS_ISOLATED"));
    }

    // -------------------------------------------------------------------------
    // GATE 3: nested `grid[i][j] = v` on `Array[Array[F64]]`: 0 fresh
    // allocations while the grid is unique; copy-on-write when it is aliased.
    // -------------------------------------------------------------------------
    #[test]
    fn gate_3_unique_nested_grid_update_zero_alloc_and_cow_when_aliased() {
        let b = MirBuilder::new();
        let t_str = b.adt_ty("String");
        let t_row = b.adt_ty("ArrayF64");
        let t_grid = b.adt_ty("ArrayVal");
        let t_take = b.ty(Ty::Tuple(vec![t_grid, t_row]));

        // make_row() = [0.0, 0.0, 0.0]
        let mut row = rt(&b, t_row, RtOp::ArrayNewF64, vec![]);
        for _ in 0..3 {
            row = rt(&b, t_row, RtOp::ArrayPushF64, vec![row, b.lit_f64(0.0)]);
        }
        let t_mk_row = b.fn_ty(vec![], t_row, vec![]);
        b.def_fn("make_row", t_mk_row, vec![], row);

        // make_grid() = [make_row(), make_row(), make_row()]  (rows box into KtValues)
        let mut grid = rt(&b, t_grid, RtOp::ArrayNewVal, vec![]);
        for _ in 0..3 {
            let r = b.call_direct("make_row", t_mk_row, t_row, vec![], vec![]);
            grid = rt(&b, t_grid, RtOp::ArrayPushVal, vec![grid, r]);
        }
        let t_mk_grid = b.fn_ty(vec![], t_grid, vec![]);
        b.def_fn("make_grid", t_mk_grid, vec![], grid);

        // set2(g, i, j, v) = match take_slot(ensure_unique(g), i) { (g1, row) => set(g1, i, row.set(j, v)) }
        let (g_l, i_l, j_l, v_l, g1_l, row_l) = (
            b.fresh_local(),
            b.fresh_local(),
            b.fresh_local(),
            b.fresh_local(),
            b.fresh_local(),
            b.fresh_local(),
        );
        let uniq = rt(&b, t_grid, RtOp::ArrayEnsureUniqueVal, vec![b.var(t_grid, g_l)]);
        let take = rt(&b, t_take, RtOp::ArrayTakeSlotVal, vec![uniq, b.var(b.t_i64, i_l)]);
        let set_row = rt(
            &b,
            t_row,
            RtOp::ArraySetF64,
            vec![b.var(t_row, row_l), b.var(b.t_i64, j_l), b.var(b.t_f64, v_l)],
        );
        let put = rt(&b, t_grid, RtOp::ArraySetVal, vec![b.var(t_grid, g1_l), b.var(b.t_i64, i_l), set_row]);
        let set2_body = b.expr(
            t_grid,
            M::Match(take, vec![(Pattern::Tuple(vec![Pattern::Bind(g1_l), Pattern::Bind(row_l)]), put)]),
        );
        let t_set2 = b.fn_ty(vec![t_grid, b.t_i64, b.t_i64, b.t_f64], t_grid, vec![]);
        b.def_fn("set2", t_set2, vec![g_l, i_l, j_l, v_l], set2_body);

        // get2(g, i, j) = (g[i] : ArrayF64)[j] as Int
        let (gg_l, gi_l, gj_l) = (b.fresh_local(), b.fresh_local(), b.fresh_local());
        let row_v = rt(&b, t_row, RtOp::ArrayGetVal, vec![b.var(t_grid, gg_l), b.var(b.t_i64, gi_l)]);
        let x = rt(&b, b.t_f64, RtOp::ArrayGetF64, vec![row_v, b.var(b.t_i64, gj_l)]);
        let xi = rt(&b, b.t_i64, RtOp::F64ToI64, vec![x]);
        let t_get2 = b.fn_ty(vec![t_grid, b.t_i64, b.t_i64], b.t_i64, vec![]);
        b.def_fn("get2", t_get2, vec![gg_l, gi_l, gj_l], xi);

        // main
        let (lu_l, la_l, g0_l, gu_l, ga_l) =
            (b.fresh_local(), b.fresh_local(), b.fresh_local(), b.fresh_local(), b.fresh_local());
        let set2 = |g: E, i: i64, j: i64, v: f64| {
            b.call_direct("set2", t_set2, t_grid, vec![], vec![g, b.lit_i64(i), b.lit_i64(j), b.lit_f64(v)])
        };
        let get2 = |g: Local, i: i64, j: i64| {
            b.call_direct("get2", t_get2, b.t_i64, vec![], vec![b.var(t_grid, g), b.lit_i64(i), b.lit_i64(j)])
        };
        let s1 = set2(b.var(t_grid, g0_l), 0, 0, 1.0);
        let s2 = set2(s1, 1, 2, 2.0);
        let unique_chain = set2(s2, 2, 1, 3.0);
        let aliased = set2(b.var(t_grid, gu_l), 0, 0, 9.0);
        let tail = println_int(&b, t_str, get2(gu_l, 0, 0));
        let tail = seq(&b, b.t_unit, println_int(&b, t_str, get2(ga_l, 0, 0)), tail);
        let tail = seq(&b, b.t_unit, println_int(&b, t_str, get2(ga_l, 1, 2)), tail);
        let tail = seq(&b, b.t_unit, println_int(&b, t_str, get2(gu_l, 2, 1)), tail);
        let report_a = rt(&b, b.t_unit, RtOp::HostBenchReportStats, vec![b.var(t_str, la_l)]);
        let tail = seq(&b, b.t_unit, report_a, tail);
        let tail = b.let_(b.t_unit, ga_l, aliased, tail);
        let tail = seq(&b, b.t_unit, rt(&b, b.t_unit, RtOp::HostBenchResetStats, vec![]), tail);
        let report_u = rt(&b, b.t_unit, RtOp::HostBenchReportStats, vec![b.var(t_str, lu_l)]);
        let tail = seq(&b, b.t_unit, report_u, tail);
        let tail = b.let_(b.t_unit, gu_l, unique_chain, tail);
        let tail = seq(&b, b.t_unit, rt(&b, b.t_unit, RtOp::HostBenchResetStats, vec![]), tail);
        let mk = b.call_direct("make_grid", t_mk_grid, t_grid, vec![], vec![]);
        let tail = b.let_(b.t_unit, g0_l, mk, tail);
        let tail = b.let_(b.t_unit, la_l, str_lit(&b, t_str, "aliased"), tail);
        let tail = b.let_(b.t_unit, lu_l, str_lit(&b, t_str, "unique"), tail);
        let t_main = b.fn_ty(vec![], b.t_unit, vec![]);
        b.def_fn("main", t_main, vec![], tail);

        let lir = gate_lir("gate3", &b.finish());
        let c_code =
            emit_c11_with_config(&lir, &[], &gate_cfg(EmitMode::Exe { entry: sym("main") }, true)).unwrap();
        let bin = gate_build("gate3_grid", &c_code, &[], &[]);
        let (code, out, err) = gate_run(&bin);
        assert_eq!(code, 0, "stdout:\n{out}\nstderr:\n{err}");
        assert_no_sanitizer_reports("gate3", &err);
        let st_u = stats_of(&out, "unique");
        assert_eq!(st_u["allocs"], 0, "unique nested update must not allocate: {st_u:?}\n{out}");
        let st_a = stats_of(&out, "aliased");
        assert!(st_a["allocs"] >= 2, "aliased update must copy the grid and the row: {st_a:?}\n{out}");
        let vals: Vec<&str> = out.lines().filter(|l| !l.starts_with("STATS")).collect();
        // get2(gu,2,1)=3, get2(ga,1,2)=2, get2(ga,0,0)=9, get2(gu,0,0)=1 (unchanged by the aliased write)
        assert_eq!(vals, ["3", "2", "9", "1"], "stdout:\n{out}");
        assert_eq!(stats_of(&out, "exit")["live_bytes"], 0, "{out}");
    }

    // -------------------------------------------------------------------------
    // GATE 4: `Stdout.println` runs natively when unhandled (host fallback) and
    // is intercepted by a Ker handler when one is installed (the stateful Tail
    // handler swallows the lines and counts their bytes).
    // -------------------------------------------------------------------------
    #[test]
    fn gate_4_stdout_println_host_fallback_and_ker_handler_intercepts() {
        let b = MirBuilder::new();
        let t_str = b.adt_ty("String");
        b.decl_effect("Stdout", vec![("println", vec![t_str], b.t_unit)]);
        b.inner.borrow_mut().mir.host_effects.insert(sym("Stdout"), vec![Some(RtOp::HostPrintln)]);
        let lbl = label("Stdout");

        // say(s) = Stdout.println(s)
        let s_l = b.fresh_local();
        let perform = b.expr_row(
            b.t_unit,
            vec![lbl.clone()],
            M::Perform(lbl.clone(), sym("println"), None, vec![b.var(t_str, s_l)]),
        );
        let t_say = b.fn_ty(vec![t_str], b.t_unit, vec![lbl.clone()]);
        b.def_fn("say", t_say, vec![s_l], perform);

        // main() = say("native hello");
        //          let n = handle { say("captured"); say("twice") } state st = 0 with
        //                  { return(_) => st, println(m) k => resume(k, (), st + byte_len(m)) };
        //          host_println(show(n)); host_println("done")
        let say = |s: &str| b.call_direct("say", t_say, b.t_unit, vec![lbl.clone()], vec![str_lit(&b, t_str, s)]);
        let (m_l, k_l, r_l, st_l, n_l) =
            (b.fresh_local(), b.fresh_local(), b.fresh_local(), b.fresh_local(), b.fresh_local());
        let grown = b.prim(
            b.t_i64,
            "add_i64",
            vec![b.var(b.t_i64, st_l), rt(&b, b.t_i64, RtOp::StrByteLen, vec![b.var(t_str, m_l)])],
        );
        let clause_body = b.expr(b.t_unit, M::Resume(k_l, b.lit_unit(), Some(grown)));
        let h_body = seq(&b, b.t_unit, say("captured"), say("twice"));
        let handled = b.expr(
            b.t_i64,
            M::Handle(Handler {
                prompt: b.fresh_prompt(),
                fresh: None,
                label: lbl.clone(),
                state: Some((st_l, b.lit_i64(0))),
                body: h_body,
                ret: (r_l, b.var(b.t_i64, st_l)),
                clauses: vec![Clause {
                    op: sym("println"),
                    args: vec![m_l],
                    k: Some(k_l),
                    shape: ResumeKind::Tail,
                    body: clause_body,
                }],
                finally: None,
            }),
        );
        let done = rt(&b, b.t_unit, RtOp::HostPrintln, vec![str_lit(&b, t_str, "done")]);
        let body = seq(&b, b.t_unit, println_int(&b, t_str, b.var(b.t_i64, n_l)), done);
        let body = b.let_(b.t_unit, n_l, handled, body);
        let body = seq(&b, b.t_unit, say("native hello"), body);
        let t_main = b.fn_ty(vec![], b.t_unit, vec![lbl.clone()]);
        b.def_fn("main", t_main, vec![], body);

        let lir = gate_lir("gate4", &b.finish());
        assert_eq!(lir.host_effects.len(), 1, "Stdout must be a host effect");
        let c_code =
            emit_c11_with_config(&lir, &[], &gate_cfg(EmitMode::Exe { entry: sym("main") }, true)).unwrap();
        assert!(c_code.contains("kt_host_println"));
        let bin = gate_build("gate4_stdout", &c_code, &[], &[]);
        let (code, out, err) = gate_run(&bin);
        assert_eq!(code, 0, "stdout:\n{out}\nstderr:\n{err}");
        assert_no_sanitizer_reports("gate4", &err);
        let lines: Vec<&str> = out.lines().filter(|l| !l.starts_with("STATS")).collect();
        // "captured" + "twice" never reach stdout: the handler counted 8 + 5 bytes.
        assert_eq!(lines, ["native hello", "13", "done"], "stdout:\n{out}");
        assert_eq!(stats_of(&out, "exit")["live_bytes"], 0, "{out}");
    }

    // -------------------------------------------------------------------------
    // GATE 5: Dict / SortedDict / Set under Law Zero (`kt_float_canonical`: every
    // NaN is one key and -0.0 == 0.0), plus `kt_array_f64` stride-8 slices.
    // -------------------------------------------------------------------------
    #[test]
    fn gate_5_dict_sorted_set_law_zero_and_f64_slice_stride() {
        let b = MirBuilder::new();
        let t_dict = b.adt_ty("Dict");
        let t_sorted = b.adt_ty("SortedDict");
        let t_set = b.adt_ty("Set");
        let t_ord = b.adt_ty("Ord");
        let t_val = b.adt_ty("Value");
        let t_row = b.adt_ty("ArrayF64");
        let t_get = b.ty(Ty::Tuple(vec![b.t_bool, t_val]));
        let t_min = b.ty(Ty::Tuple(vec![b.t_bool, t_val, t_val]));
        let nan = || b.expr(b.t_f64, M::Lit(Literal::F64(f64::NAN.to_bits())));
        let neg0 = || b.expr(b.t_f64, M::Lit(Literal::F64((-0.0f64).to_bits())));

        let (of_l, oi_l, d_l, s_l, sd_l) =
            (b.fresh_local(), b.fresh_local(), b.fresh_local(), b.fresh_local(), b.fresh_local());
        let mut d = rt(&b, t_dict, RtOp::DictNew(ValTag::Float, ValTag::Int), vec![b.var(t_ord, of_l)]);
        for (k, v) in [(nan(), 1), (nan(), 2), (neg0(), 3), (b.lit_f64(0.0), 4)] {
            d = rt(&b, t_dict, RtOp::DictPut, vec![d, k, b.lit_i64(v)]);
        }
        let mut s = rt(&b, t_set, RtOp::SetNew, vec![b.var(t_ord, of_l)]);
        for k in [nan(), nan(), neg0(), b.lit_f64(0.0)] {
            s = rt(&b, t_set, RtOp::SetInsert, vec![s, k]);
        }
        let mut sd = rt(&b, t_sorted, RtOp::SortedNew, vec![b.var(t_ord, oi_l)]);
        for (k, v) in [(3, 30), (1, 10), (2, 20)] {
            sd = rt(&b, t_sorted, RtOp::SortedPut, vec![sd, b.lit_i64(k), b.lit_i64(v)]);
        }
        // code = dict[-0.0]*100000 + dict_size*10000 + dict[NaN]*1000 + set_size*100
        //        + set_has(NaN)*10 + sorted_min_key
        let (f_l, v_l, mf_l, mk_l, mv_l) =
            (b.fresh_local(), b.fresh_local(), b.fresh_local(), b.fresh_local(), b.fresh_local());
        let (zf_l, zv_l) = (b.fresh_local(), b.fresh_local());
        let mul = |e: E, n: i64| b.prim(b.t_i64, "mul_i64", vec![e, b.lit_i64(n)]);
        let add = |x: E, y: E| b.prim(b.t_i64, "add_i64", vec![x, y]);
        let dsize = rt(&b, b.t_i64, RtOp::DictSize, vec![b.var(t_dict, d_l)]);
        let nan_v = b.if_(
            b.t_i64,
            b.var(b.t_bool, f_l),
            rt(&b, b.t_i64, RtOp::ValToI64, vec![b.var(t_val, v_l)]),
            b.lit_i64(-100),
        );
        let ssize = rt(&b, b.t_i64, RtOp::SetSize, vec![b.var(t_set, s_l)]);
        let has = b.if_(
            b.t_i64,
            rt(&b, b.t_bool, RtOp::SetContains, vec![b.var(t_set, s_l), nan()]),
            b.lit_i64(1),
            b.lit_i64(0),
        );
        let min_k = rt(&b, b.t_i64, RtOp::ValToI64, vec![b.var(t_val, mk_l)]);
        let zero_v = b.if_(
            b.t_i64,
            b.var(b.t_bool, zf_l),
            rt(&b, b.t_i64, RtOp::ValToI64, vec![b.var(t_val, zv_l)]),
            b.lit_i64(-100),
        );
        let code = add(
            add(add(add(add(mul(dsize, 10000), mul(nan_v, 1000)), mul(ssize, 100)), mul(has, 10)), min_k),
            mul(zero_v, 100000),
        );
        let code = b.expr(
            b.t_i64,
            M::Match(
                rt(&b, t_min, RtOp::SortedMin, vec![b.var(t_sorted, sd_l)]),
                vec![(Pattern::Tuple(vec![Pattern::Bind(mf_l), Pattern::Bind(mk_l), Pattern::Bind(mv_l)]), code)],
            ),
        );
        let code = b.expr(
            b.t_i64,
            M::Match(
                rt(&b, t_get, RtOp::DictGet, vec![b.var(t_dict, d_l), nan()]),
                vec![(Pattern::Tuple(vec![Pattern::Bind(f_l), Pattern::Bind(v_l)]), code)],
            ),
        );
        let code = b.expr(
            b.t_i64,
            M::Match(
                rt(&b, t_get, RtOp::DictGet, vec![b.var(t_dict, d_l), neg0()]),
                vec![(Pattern::Tuple(vec![Pattern::Bind(zf_l), Pattern::Bind(zv_l)]), code)],
            ),
        );
        let body = b.let_(b.t_i64, sd_l, sd, code);
        let body = b.let_(b.t_i64, s_l, s, body);
        let body = b.let_(b.t_i64, d_l, d, body);
        let body = b.let_(b.t_i64, oi_l, rt(&b, t_ord, RtOp::OrdNew(KeyKind::Int), vec![]), body);
        let body = b.let_(b.t_i64, of_l, rt(&b, t_ord, RtOp::OrdNew(KeyKind::Float), vec![]), body);
        let t_law = b.fn_ty(vec![], b.t_i64, vec![]);
        b.def_fn("law_zero", t_law, vec![], body);

        // floats() = [1.5, 2.5, 3.5];  sum_slice(xs) = sum(xs)
        let mut fl = rt(&b, t_row, RtOp::ArrayNewF64, vec![]);
        for x in [1.5, 2.5, 3.5] {
            fl = rt(&b, t_row, RtOp::ArrayPushF64, vec![fl, b.lit_f64(x)]);
        }
        let t_floats = b.fn_ty(vec![], t_row, vec![]);
        b.def_fn("floats", t_floats, vec![], fl);
        let xs_l = b.fresh_local();
        let sum = rt(&b, b.t_f64, RtOp::ArraySumF64, vec![b.var(t_row, xs_l)]);
        let t_sum = b.fn_ty(vec![t_row], b.t_f64, vec![]);
        b.def_fn("sum_slice", t_sum, vec![xs_l], sum);

        let lir = gate_lir("gate5", &b.finish());
        let exports = [sym("law_zero"), sym("floats"), sym("sum_slice")];
        let c_code = emit_c11_with_config(&lir, &exports, &gate_cfg(EmitMode::Shared, false)).unwrap();
        assert!(c_code.contains("kt_array_f64"));
        let driver = r#"
#include <stdio.h>
#include <stdint.h>
#include "runtime_v2.h"
typedef struct { const double *data; size_t len; } F64S;
extern int32_t kt_export_law_zero(KtCtx *, int64_t *);
extern int32_t kt_export_floats(KtCtx *, F64S *);
extern int32_t kt_export_sum_slice(KtCtx *, F64S, double *);
int main(void) {
    KtCtx *c = kt_ctx_new();
    int64_t code = 0;
    F64S s = { NULL, 0 };
    double xs[3] = { 1.0, 2.0, 3.5 }, sum = 0.0;
    if (!c) return 2;
    if (kt_export_law_zero(c, &code) != K_OK) return 10;
    printf("law_zero=%lld\n", (long long)code);
    if (kt_export_floats(c, &s) != K_OK || s.len != 3U) return 11;
    if ((uintptr_t)s.data % 8U != 0U) return 12;
    if ((size_t)((const char *)&s.data[1] - (const char *)&s.data[0]) != 8U) return 13;
    if (s.data[0] != 1.5 || s.data[1] != 2.5 || s.data[2] != 3.5) return 14;
    {
        F64S in = { xs, 3U };
        if (kt_export_sum_slice(c, in, &sum) != K_OK || sum != 6.5) return 15;
    }
    kt_ctx_free(c);
    puts("LAW_ZERO_OK");
    return 0;
}
"#;
        let bin = gate_build("gate5_law_zero", &c_code, &[("driver.c", driver)], &[]);
        let (code, out, err) = gate_run(&bin);
        assert_no_sanitizer_reports("gate5", &err);
        assert_eq!(code, 0, "stdout:\n{out}\nstderr:\n{err}");
        // dict: {NaN -> 2, ±0.0 -> 4} (size 2; the 0.0 put overwrote -0.0's 3);
        // set: {NaN, ±0.0} (size 2, has NaN); sorted min key 1.
        assert!(out.contains("law_zero=422211"), "stdout:\n{out}");
        assert!(out.contains("LAW_ZERO_OK"));
    }

    // -------------------------------------------------------------------------
    // GATE 6: the per-function stack guard traps cleanly (256 MiB pthread stack
    // and `-DKT_STACK_THREAD=0`), and `--stats` prints `STATS label=exit`.
    // -------------------------------------------------------------------------
    #[test]
    fn gate_6_stack_guard_traps_and_stats_exit_line() {
        let build = |depth: i64| -> String {
            let b = MirBuilder::new();
            let t_str = b.adt_ty("String");
            // alt(n) = if n == 0 { 0 } else { n - alt(n - 1) }  (not accumulator-TRE-able)
            let n_l = b.fresh_local();
            let t_alt = b.fn_ty(vec![b.t_i64], b.t_i64, vec![]);
            let is0 = b.prim(b.t_bool, "eq_i64", vec![b.var(b.t_i64, n_l), b.lit_i64(0)]);
            let nm1 = b.prim(b.t_i64, "sub_i64", vec![b.var(b.t_i64, n_l), b.lit_i64(1)]);
            let rec = b.call_direct("alt", t_alt, b.t_i64, vec![], vec![nm1]);
            let diff = b.prim(b.t_i64, "sub_i64", vec![b.var(b.t_i64, n_l), rec]);
            let body = b.if_(b.t_i64, is0, b.lit_i64(0), diff);
            b.def_fn("alt", t_alt, vec![n_l], body);
            let call = b.call_direct("alt", t_alt, b.t_i64, vec![], vec![b.lit_i64(depth)]);
            let main_body = println_int(&b, t_str, call);
            let t_main = b.fn_ty(vec![], b.t_unit, vec![]);
            b.def_fn("main", t_main, vec![], main_body);
            let lir = gate_lir("gate6", &b.finish());
            emit_c11_with_config(&lir, &[], &gate_cfg(EmitMode::Exe { entry: sym("main") }, true)).unwrap()
        };

        // Normal run: result + STATS exit line with nothing live.
        let ok_c = build(1000);
        let bin = gate_build("gate6_ok", &ok_c, &[], &[]);
        let (code, out, err) = gate_run(&bin);
        assert_eq!(code, 0, "stdout:\n{out}\nstderr:\n{err}");
        assert_no_sanitizer_reports("gate6_ok", &err);
        assert_eq!(out.lines().next(), Some("500"), "stdout:\n{out}");
        let st = stats_of(&out, "exit");
        for k in ["allocs", "adt_allocs", "reuses", "adt_reuses", "frees", "live_bytes", "continuation_allocs"] {
            assert!(st.contains_key(k), "STATS exit line lacks {k}: {out}");
        }
        assert_eq!(st["live_bytes"], 0);

        // Runaway recursion traps with the stack category, never a segfault.
        let deep_c = build(1_000_000_000);
        // Every function checks its declared frame bound on entry.
        assert!(deep_c.contains("KT_STACK_CHECK(kt_ctx, ") && deep_c.contains("/* frame <= "));
        for (variant, flags) in [("gate6_pthread", &[][..]), ("gate6_main_thread", &["-DKT_STACK_THREAD=0"][..])] {
            let bin = gate_build(variant, &deep_c, &[], flags);
            let (code, out, err) = gate_run(&bin);
            assert_eq!(code, 3, "{variant}: expected a trap exit\nstdout:\n{out}\nstderr:\n{err}");
            assert!(
                err.contains("stack overflow: recursion too deep"),
                "{variant}: stderr:\n{err}"
            );
            assert_no_sanitizer_reports(variant, &err);
        }
    }

    // -------------------------------------------------------------------------
    // GATE 7: `export_sigs_from_lir` drives a C header and a Python wrapper that
    // compile and run against the shared library emitted from the same LIR.
    // -------------------------------------------------------------------------
    #[test]
    fn gate_7_bindgen_from_lir_header_and_python_wrapper() {
        use crate::bindgen::{emit_c_header, emit_python_wrapper, export_sigs_from_lir, AbiTy};
        let b = MirBuilder::new();
        let t_str = b.adt_ty("String");
        let t_row = b.adt_ty("ArrayF64");
        // greet(name) = "hello, " ++ name
        let n_l = b.fresh_local();
        let greet = rt(&b, t_str, RtOp::StrConcat, vec![str_lit(&b, t_str, "hello, "), b.var(t_str, n_l)]);
        let t_greet = b.fn_ty(vec![t_str], t_str, vec![]);
        b.def_fn("greet", t_greet, vec![n_l], greet);
        // scale(xs, k) = xs * k
        let (xs_l, k_l) = (b.fresh_local(), b.fresh_local());
        let scale = rt(&b, t_row, RtOp::ArrayScaleF64, vec![b.var(t_row, xs_l), b.var(b.t_f64, k_l)]);
        let t_scale = b.fn_ty(vec![t_row, b.t_f64], t_row, vec![]);
        b.def_fn("scale", t_scale, vec![xs_l, k_l], scale);
        // add3(a, b) = a + b
        let (a_l, c_l) = (b.fresh_local(), b.fresh_local());
        let add = b.prim(b.t_i64, "add_i64", vec![b.var(b.t_i64, a_l), b.var(b.t_i64, c_l)]);
        let t_add = b.fn_ty(vec![b.t_i64, b.t_i64], b.t_i64, vec![]);
        b.def_fn("add3", t_add, vec![a_l, c_l], add);

        let lir = gate_lir("gate7", &b.finish());
        let exports = [sym("greet"), sym("scale"), sym("add3")];
        let sigs = export_sigs_from_lir(&lir, &exports).expect("export sigs");
        assert_eq!(sigs[0].c_symbol, "kt_export_greet");
        assert_eq!(sigs[0].params[0].ty, AbiTy::BytesView);
        assert_eq!(sigs[0].ret, AbiTy::BytesView);
        assert_eq!(sigs[1].params.iter().map(|p| p.ty.clone()).collect::<Vec<_>>(), [AbiTy::F64Slice, AbiTy::F64]);
        assert_eq!(sigs[1].ret, AbiTy::F64Slice);
        assert_eq!(sigs[2].ret, AbiTy::I64);
        let header = emit_c_header("gate7", "sha256:gate7", &sigs);
        let lib_name = if cfg!(target_os = "macos") { "libgate7.dylib" } else { "libgate7.so" };
        let py = emit_python_wrapper("gate7", lib_name, "sha256:gate7", &sigs);
        let c_code = emit_c11_with_config(&lir, &exports, &gate_cfg(EmitMode::Shared, false)).unwrap();

        // (a) C embedder that sees only the generated header (ASan/UBSan).
        let driver = r#"
#include "gate7.h"
#include <stdio.h>
#include <string.h>
int main(void) {
    KtCtx *c = kt_ctx_new();
    KtBytesView in = { (const uint8_t *)"ker", 3U }, out = { NULL, 0U };
    double xs[3] = { 1.0, 2.0, 3.5 };
    KtF64Slice sl = { xs, 3U }, so = { NULL, 0U };
    int64_t r = 0;
    if (!c) return 2;
    if (kt_export_greet(c, in, &out) != KT_STATUS_OK) return 10;
    if (out.len != 10U || memcmp(out.data, "hello, ker", 10U) != 0) return 11;
    if (kt_export_scale(c, sl, 2.0, &so) != KT_STATUS_OK || so.len != 3U || so.data[2] != 7.0) return 12;
    if (kt_export_add3(c, 40, 2, &r) != KT_STATUS_OK || r != 42) return 13;
    if (kt_ctx_poisoned(c)) return 14;
    kt_ctx_free(c);
    puts("C_BINDGEN_OK");
    return 0;
}
"#;
        let bin = gate_build("gate7_bindgen", &c_code, &[("gate7.h", &header), ("driver.c", driver)], &[]);
        let (code, out, err) = gate_run(&bin);
        assert_no_sanitizer_reports("gate7", &err);
        assert_eq!(code, 0, "stdout:\n{out}\nstderr:\n{err}\n--- HEADER ---\n{header}");
        assert!(out.contains("C_BINDGEN_OK"));

        // (b) Python ctypes wrapper over an uninstrumented shared library.
        let dir = test_tmp_dir("gate7_python");
        let rt_dir = runtime_dir();
        let gen_c = dir.join("gen.c");
        std::fs::write(&gen_c, &c_code).unwrap();
        std::fs::write(dir.join("gate7.py"), &py).unwrap();
        let lib = dir.join(lib_name);
        let cc = test_cc_cmd()
            .args(["-shared", "-fPIC", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"])
            .arg("-I")
            .arg(&rt_dir)
            .arg(&gen_c)
            .arg(rt_dir.join("runtime_v2.c"))
            .arg(rt_dir.join("rt_collections.c"))
            .arg("-lm")
            .arg("-o")
            .arg(&lib)
            .output()
            .expect("clang -shared");
        assert!(cc.status.success(), "clang -shared failed:\n{}", String::from_utf8_lossy(&cc.stderr));
        let py_test = r#"
import sys
sys.path.insert(0, sys.argv[1])
import gate7
with gate7.KerContext() as a, gate7.KerContext() as b:
    assert a.greet(b"py") == b"hello, py"
    assert a.scale([1.0, 2.5], 2.0) == [2.0, 5.0]
    assert b.add3(1, 2) == 3
    assert not a.poisoned and not b.poisoned
print("PY_BINDGEN_OK")
"#;
        let run = Command::new("python3").args(["-c", py_test]).arg(&dir).output().expect("python3");
        assert!(
            run.status.success() && String::from_utf8_lossy(&run.stdout).contains("PY_BINDGEN_OK"),
            "python failed:\nstdout={}\nstderr={}\n--- WRAPPER ---\n{py}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        );
    }

    /// Without `ArrayEnsureUniqueVal`, the slot take has no uniqueness evidence
    /// and the verified backend refuses it (instead of silently copying).
    #[test]
    fn gate_3b_take_slot_without_uniqueness_evidence_rejected() {
        let b = MirBuilder::new();
        let t_row = b.adt_ty("ArrayF64");
        let t_grid = b.adt_ty("ArrayVal");
        let t_take = b.ty(Ty::Tuple(vec![t_grid, t_row]));
        let (g_l, g1_l, row_l) = (b.fresh_local(), b.fresh_local(), b.fresh_local());
        let take = rt(&b, t_take, RtOp::ArrayTakeSlotVal, vec![b.var(t_grid, g_l), b.lit_i64(0)]);
        let put = rt(&b, t_grid, RtOp::ArraySetVal, vec![b.var(t_grid, g1_l), b.lit_i64(0), b.var(t_row, row_l)]);
        let body = b.expr(
            t_grid,
            M::Match(take, vec![(Pattern::Tuple(vec![Pattern::Bind(g1_l), Pattern::Bind(row_l)]), put)]),
        );
        let t_f = b.fn_ty(vec![t_grid], t_grid, vec![]);
        b.def_fn("touch", t_f, vec![g_l], body);
        let mir = b.finish();
        verify_mir(&mir).expect("verify_mir");
        let errs = lower_mir_to_lir(&mir).expect_err("non-unique slot take must be rejected");
        assert!(
            errs.iter().any(|e| e.contains("requires a unique owner")),
            "unexpected errors: {errs:?}"
        );
    }

    #[test]
    fn pod_layout_cycle_rejected_without_overflow() {
        let b = MirBuilder::new();
        let t_a = b.adt_ty("CycleA");
        let t_b = b.adt_ty("CycleB");
        b.decl_adt("CycleA", AdtRepr::Pod, vec![("CycleA", 0, vec![t_b])]);
        b.decl_adt("CycleB", AdtRepr::Pod, vec![("CycleB", 0, vec![t_a])]);
        let mir = b.finish();
        verify_mir(&mir).expect("verify_mir");
        let errs = lower_mir_to_lir(&mir).expect_err("cyclic Pod ADT must be rejected");
        assert!(
            errs.iter().any(|e| e.contains("cyclic")),
            "unexpected errors: {errs:?}"
        );
    }

    /// A global initializer with an effect row, which the typechecker never
    /// produces, is an internal error rather than an `invalid global N`.
    #[test]
    fn effectful_global_initializer_is_an_internal_error() {
        let mk_effect = |b: &MirBuilder| -> Label {
            let eff_sym = sym("Ask");
            b.inner.borrow_mut().mir.effects.insert(
                eff_sym.clone(),
                EffectDecl {
                    ops: vec![EffectOpDecl {
                        name: sym("ask"),
                        params: vec![],
                        result: b.t_i64,
                        multi: false,
                        abort: false,
                    }],
                },
            );
            Label {
                effect: eff_sym,
                args: vec![],
            }
        };

        let b = MirBuilder::new();
        let lbl = mk_effect(&b);
        let t_init = b.fn_ty(vec![], b.t_i64, vec![lbl]);
        b.def_fn("bad_row", t_init, vec![], b.lit_i64(1));
        b.inner.borrow_mut().mir.globals.push(crate::mir::GlobalDef {
            init: sym("bad_row"),
            ty: b.t_i64,
        });
        let mir = b.finish();
        verify_mir(&mir).expect("verify_mir");
        let errs = lower_mir_to_lir(&mir).expect_err("effectful row on global must fail");
        assert!(errs.iter().any(|e| e.contains("global initializer `bad_row` has effects")), "unexpected errors: {errs:?}");
    }
}
