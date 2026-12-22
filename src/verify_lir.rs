//! Independent checker: no dependence on lowering's inferred use counts.
use crate::lir::*;
use crate::mir::{Label, Literal, Sym};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
type Set<T> = BTreeSet<T>;
/// The errors a `unique_result` (or conditional `unique_result_from`)
/// function's unprovable return or tail call raises (they also set
/// [`FunReport::unique_result_unproved`]).
const NON_UNIQUE_RESULT: &str = "unique_result function returned non-unique value";
const NON_UNIQUE_TAILCALL: &str = "TailCall does not preserve unique_result postcondition";
fn id(i: usize) -> B {
    B(i as u32)
}
fn edges(t: &Term) -> Vec<&Edge> {
    match t {
        Term::Jump(e) => vec![e],
        Term::Branch(_, a, b) => vec![a, b],
        Term::ClaimAbort {
            matched, unmatched, ..
        }
        | Term::GuardDescriptor {
            matched, unmatched, ..
        } => vec![matched, unmatched],
        Term::Switch(_, arms, b) => arms
            .iter()
            .map(|(_, e)| e)
            .chain(std::iter::once(b))
            .collect(),
        Term::Invoke {
            ok, abort, suspend, ..
        } => std::iter::once(ok)
            .chain(std::iter::once(abort))
            .chain(suspend.iter().map(|s| &s.edge))
            .collect(),
        Term::Perform { ok, abort, .. } | Term::ContClauseEnd { ok, abort, .. } => vec![ok, abort],
        Term::ClaimYield {
            arms, unmatched, ..
        } => arms
            .iter()
            .map(|(_, _, e)| e)
            .chain(std::iter::once(unmatched))
            .collect(),
        _ => vec![],
    }
}
fn target_uses(t: &Target) -> Vec<V> {
    match t {
        Target::Closure(v, _) => vec![*v],
        _ => vec![],
    }
}
fn op_uses(o: &Op) -> Vec<V> {
    match o {
        Op::Const(_) | Op::GetGlobal(_) | Op::AllocLit(_) => vec![],
        Op::ContResumeState(v) => vec![*v],
        Op::YieldStart { prompt, args, .. } => {
            std::iter::once(*prompt).chain(args.iter().copied()).collect()
        }
        Op::Pure(_, vs) | Op::Pack(_, vs) | Op::RtCall(_, vs) => vs.clone(),
        Op::MakeClosure { caps, .. } => caps.clone(),
        Op::SetGlobal(_, v) => vec![*v],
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
        Op::TapePush { prompt, caps, .. } | Op::StorePromptCaps(_, prompt, caps) => {
            std::iter::once(*prompt).chain(caps.iter().copied()).collect()
        }
        Op::PromptCap(_, prompt, _) | Op::PromptKey(prompt) => vec![*prompt],
        Op::TapeFold { prompt, value } => vec![*prompt, *value],
        Op::AbortPrompt { prompt, packet, .. } => {
            let mut u = vec![*prompt];
            if let Some(pkt) = packet {
                u.push(*pkt);
            }
            u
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
        Op::AllocReuse(_, v, _, kvs) => {
            std::iter::once(*v).chain(kvs.iter().map(|(_, fv)| *fv)).collect()
        }
        Op::ArmFinally(p, _, vs) => std::iter::once(*p).chain(vs.iter().copied()).collect(),
        Op::Call(t, vs) => target_uses(t)
            .into_iter()
            .chain(vs.iter().copied())
            .collect(),
    }
}
fn term_uses(t: &Term) -> Vec<V> {
    let mut u = match t {
        Term::Branch(v, ..) | Term::Switch(v, ..) | Term::Return(v) => vec![*v],
        Term::ClaimAbort { prompt, .. } | Term::ClaimYield { prompt, .. } => vec![*prompt],
        Term::GuardDescriptor { value, .. } => vec![*value],
        Term::Invoke { callee, args, .. } | Term::TailCall(callee, args) => target_uses(callee)
            .into_iter()
            .chain(args.iter().copied())
            .collect(),
        Term::Perform { evidence, key, args, .. } => std::iter::once(*evidence)
            .chain(*key)
            .chain(args.iter().copied())
            .collect(),
        Term::ContClauseEnd { k, ev, answer, .. } => [*k, *ev].into_iter().chain(*answer).collect(),
        _ => vec![],
    };
    for (_, vs) in edges(t) {
        u.extend(vs);
    }
    u
}
fn size_align(l: &Lir, r: Rep) -> Option<(u32, u32)> {
    Some(match r {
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
            let d = l.layouts.get(k.index())?;
            (d.size, d.align)
        }
    })
}
fn valid_val(l: &Lir, v: Val) -> bool {
    match v.rep {
        Rep::Pod(k) => {
            v.mode == Mode::Copy
                && l.layouts
                    .get(k.index())
                    .is_some_and(|d| d.kind.is_pod())
        }
        Rep::Ref(k) | Rep::Token(k) => {
            l.layouts.get(k.index()).is_some_and(|d| {
                if matches!(v.rep, Rep::Token(_)) {
                    d.kind == LayoutKind::Heap
                } else {
                    d.kind.is_ref()
                }
            })
                && if matches!(v.rep, Rep::Token(_)) {
                    v.mode == Mode::Owned
                } else {
                    v.mode != Mode::Copy
                }
        }
        Rep::Erased => v.mode != Mode::Copy,
        _ => v.mode == Mode::Copy,
    }
}
fn storage_val(l: &Lir, v: Val) -> bool {
    valid_val(l, v)
        && v.mode != Mode::Borrowed
        && !matches!(v.rep, Rep::Token(_) | Rep::Prompt | Rep::Evidence)
        && l.rt_obj_of(v.rep) != Some(RtObj::Dir)
}
/// Runtime objects that can be retained/dropped through their `KtHeader`.
fn rt_refcounted(l: &Lir, rep: Rep) -> bool {
    l.rt_obj_of(rep).is_none_or(RtObj::is_refcounted)
}
fn abi_val(l: &Lir, v: Val) -> bool {
    valid_val(l, v) && !matches!(v.rep, Rep::Token(_) | Rep::Prompt)
}
fn sig_valid(l: &Lir, s: &Signature, allow_clause_prompt: bool) -> bool {
    let params_ok = if allow_clause_prompt
        && s.params.len() >= 2
        && s.params[0] == Val::copy(Rep::Evidence)
        && s.params[1] == Val::copy(Rep::Prompt)
    {
        s.params[2..].iter().all(|v| abi_val(l, *v))
    } else {
        s.params.iter().all(|v| abi_val(l, *v))
    };
    params_ok
        && abi_val(l, s.result)
        && s.result.mode != Mode::Borrowed
        && s.result.rep != Rep::Evidence
        && (!s.unique_result && s.unique_result_from.is_empty()
            || (s.result.mode == Mode::Owned && matches!(s.result.rep, Rep::Ref(_))))
        && s.unique_result_from.iter().all(|i| {
            s.params
                .get(*i)
                .is_some_and(|v| v.mode == Mode::Owned && matches!(v.rep, Rep::Ref(_)))
        })
        && s.unique_params.iter().all(|i| {
            s.params
                .get(*i)
                .is_some_and(|v| v.mode == Mode::Owned && matches!(v.rep, Rep::Ref(_)))
        })
}
fn boxed_pod_size(d: &LayoutDef) -> Option<u32> {
    if !d.align.is_power_of_two() {
        return None;
    }
    let header_size = 16u64;
    let header_align = 8u64;
    let (payload_size, payload_align) = if d.size == 0 {
        (1u64, 1u64) // ZST Pod emits `uint8_t _zst;`
    } else {
        (u64::from(d.size), u64::from(d.align))
    };
    let align_up = |val: u64, align: u64| -> Option<u64> {
        let mask = align.checked_sub(1)?;
        val.checked_add(mask).map(|v| v & !mask)
    };
    let payload_off = align_up(header_size, payload_align)?;
    let end = payload_off.checked_add(payload_size)?;
    let box_align = header_align.max(payload_align);
    let total = align_up(end, box_align)?;
    u32::try_from(total).ok()
}
fn validate_layouts(l: &Lir) -> Vec<String> {
    let mut err = vec![];
    let mut seen_rt = Set::new();
    for (i, d) in l.layouts.iter().enumerate() {
        if let LayoutKind::Runtime(obj) = d.kind {
            let mut ok = *d == LayoutDef::runtime(obj)
                && seen_rt.insert(obj)
                && image_descriptor_id(Layout(i as u32)).is_some();
            if let RtObj::Closure(sig) = obj {
                ok &= l.sigs.get(sig.index()).is_some_and(|s| {
                    s.unique_params.is_empty()
                        && !s.unique_result
                        && s.unique_result_from.is_empty()
                        && s.params.iter().all(|p| p.rep != Rep::Prompt)
                });
            }
            if !ok {
                err.push(format!("invalid runtime layout {i}"));
            }
            continue;
        }
        let mut ok = d.align.is_power_of_two()
            && d.size.checked_rem(d.align) == Some(0)
            && d.fields.len() == d.offsets.len()
            && !d.tag_slots.is_empty()
            && d.tag_slots.values().all(|slots| slots.windows(2).all(|w| w[0] < w[1]) && slots.iter().all(|&f| (f as usize) < d.fields.len()))
            && image_descriptor_id(Layout(i as u32)).is_some();
        let mut end = if d.kind == LayoutKind::Heap { 16 } else { 0 };
        let mut pointers = true;
        for (v, off) in d.fields.iter().zip(&d.offsets) {
            let ptr = matches!(v.rep, Rep::Ref(_));
            if ptr {
                ok &= pointers && *off == end;
            } else {
                pointers = false;
            }
            ok &= storage_val(l, *v) && (d.kind == LayoutKind::Heap || v.mode == Mode::Copy);
            if let Some((sz, al)) = size_align(l, v.rep) {
                ok &= al != 0 && d.align >= al && *off >= end && off.checked_rem(al) == Some(0);
                if let Some(e) = off.checked_add(sz) {
                    end = e;
                    ok &= e <= d.size;
                } else {
                    ok = false;
                }
            } else {
                ok = false;
            }
            if matches!(v.rep, Rep::Erased) {
                ok = false;
            } // fixed-cell descriptor has no erased scanner in this IR
        }
        if d.kind == LayoutKind::Heap {
            ok &= d.size >= 16 && d.align >= 8 && d.align <= 64;
        } else {
            // Untagged Pod/Dual layouts have no stored discriminant: enforce singleton tag
            // and verify that complete boxed KtBox_N size (header + alignment padding + payload) fits in u32.
            ok &= d.tag_slots.len() == 1
                && d.tag_slots.values().all(|slots| slots.len() == d.fields.len())
                && boxed_pod_size(d).is_some();
        }
        if d.kind == LayoutKind::Dual {
            ok &= d.size == 16
                && d.align == 8
                && d.fields == vec![Val::copy(Rep::F64); 2]
                && d.offsets == [0, 8];
        }
        if !ok {
            err.push(format!("invalid layout {i}"));
        }
    }
    // Pod containment must be acyclic (recursive heap references are legal).
    fn walk(l: &Lir, k: Layout, active: &mut Set<Layout>, done: &mut Set<Layout>) -> bool {
        if done.contains(&k) {
            return true;
        }
        if !active.insert(k) {
            return false;
        }
        let ok = l.layouts.get(k.index()).is_some_and(|d| {
            d.fields.iter().all(|v| match v.rep {
                Rep::Pod(k) => walk(l, k, active, done),
                _ => true,
            })
        });
        active.remove(&k);
        done.insert(k);
        ok
    }
    let mut done = Set::new();
    for i in 0..l.layouts.len() {
        if !walk(l, Layout(i as u32), &mut Set::new(), &mut done) {
            err.push(format!("cyclic/invalid POD containment {i}"));
        }
    }
    err
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StatusPath {
    Ok,
    Abort,
    Yield,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Root {
    Unknown,
    Local(V),
    /// An owned reference acquired inside this function (call/invoke/perform/
    /// runtime/global/prompt result) whose target memory may alias external
    /// objects (so it is neither unique nor safe for in-place mutation beside
    /// opaque borrows), yet carries its own reference count independent of any
    /// caller-owned borrow (`owner == None`).
    Acquired(V),
}
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum MaskKey {
    Ambient(Label),
    Scoped(Label, V),
    /// `MaskBehind[L, k]` frames (Fable rc3 B1), counted apart from plain
    /// masks: they never lift a perform's own (skip 0) occurrence, so they
    /// never count as masking a clause's own label.
    Behind(Box<MaskKey>, u32),
    /// General per-label `Reindex` frames, tracked apart from plain masks so
    /// CFG joins check matching evidence without crediting a `Reindex` as
    /// masking a clause's own label.
    Reindex(Box<MaskKey>, Vec<u32>, u32),
}
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Info {
    roots: Set<Root>,
    unique: bool,
    /// True when a `Rep::Ref` value is statically known not to be an immortal
    /// nullary singleton tag (e.g. proven by a non-immortal `Switch` arm or fresh allocation).
    non_immortal: bool,
    deep_unique: bool,
    /// True when the cell started deeply unique and has not been aliased/leaked, so
    /// destroying it (`Drop`/`DropReuse`) safely promotes singly-extracted direct children.
    /// Extracting a field clears `deep_unique` immediately while preserving `tree_destructible`
    /// so the parent can still be destroyed (promoting its children) but CANNOT be passed
    /// as a `unique_params` argument or packed into a `deep_unique` structure.
    tree_destructible: bool,
    /// True when heap fields reachable from this value may contain an entry
    /// parameter or `Dup` of an unknown-origin value (`Root::Unknown`). False
    /// for freshly allocated cells whose fields carry only `Local` / `Acquired`
    /// provenance and for acquired owned results.
    child_unknown: bool,
    owner: Option<V>,
    field_idx: Option<u32>,
    pending_tree_child: Option<(V, u32)>,
    extracted_fields: BTreeMap<u32, Option<V>>,
    descriptor: Option<Layout>,
    nonnull: bool,
    prompt_used: bool,
    finalizer_armed: bool,
    masks: BTreeMap<MaskKey, i64>,
    /// Local stack KtEvFrame slots reachable through this Evidence value's parent chain.
    ev_frames: Set<V>,
    /// True if this Evidence value originates from a HandlerDesc clause's entry evidence param.
    from_clause_ev: bool,
}
impl Info {
    fn unknown() -> Self {
        Self {
            roots: Set::from([Root::Unknown]),
            child_unknown: true,
            ..Self::default()
        }
    }
    fn acquired(v: V) -> Self {
        Self {
            roots: Set::from([Root::Acquired(v)]),
            ..Self::default()
        }
    }
    fn may_reach_unknown(&self) -> bool {
        self.child_unknown || self.roots.contains(&Root::Unknown)
    }
    fn unique(v: V) -> Self {
        Self {
            roots: Set::from([Root::Local(v)]),
            unique: true,
            non_immortal: true,
            deep_unique: true,
            tree_destructible: true,
            ..Self::default()
        }
    }
    fn deep_unique_only(v: V) -> Self {
        Self {
            roots: Set::from([Root::Local(v)]),
            unique: false,
            deep_unique: true,
            tree_destructible: true,
            ..Self::default()
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
struct State {
    vals: BTreeMap<V, Info>,
    prompts: Vec<V>,
    prompt_handlers: BTreeMap<V, HandlerId>,
    prompt_occupied: BTreeMap<V, bool>,
    prompt_ev_frames: BTreeMap<V, Set<V>>,
    finalizers: Vec<V>,
    finalizer_ev_frames: BTreeMap<V, Set<V>>,
    abort_nonmatch: Set<V>,
    status: StatusPath,
    clause_prompt_taken: bool,
    /// The prompt whose finalizer the previous instruction ran on a normal
    /// path: an abort out of that finalizer may now be pending, so the block
    /// may end in a `ClaimAbort` on it (matched = no abort is pending).
    after_run_finally: Option<V>,
}
struct Flow<'a> {
    lir: &'a Lir,
    fun: &'a Fun,
    sig: &'a Signature,
    errors: Vec<String>,
    live_in: Vec<Set<V>>,
    live_after: Vec<Vec<Set<V>>>,
    immortal_tags: BTreeMap<Layout, Set<u16>>,
    clause_prompt: Option<V>,
    clause_labels: Set<Label>,
    clause_has_prompt_take: bool,
    /// `ArmFinally` is checking its target (which may take its own prompt).
    arming_finalizer: bool,
    /// A uniqueness postcondition of this function could not be proved.
    unique_result_unproved: bool,
}
impl Flow<'_> {
    fn unique_result_err(&mut self, msg: &str) {
        self.unique_result_unproved = true;
        self.err(msg);
    }
    /// Whether the handlers of `label` give each activation its own key.
    fn is_scoped(&self, label: &Label) -> bool {
        self.lir.handlers.iter().any(|h| h.scoped_instance && h.label == *label)
    }
    /// The label of the handler that prompt `pv`, installed here, belongs to.
    fn prompt_label(&self, s: &State, pv: V) -> Option<&Label> {
        let hid = s.prompt_handlers.get(&pv)?;
        self.lir.handlers.get(hid.index()).map(|h| &h.label)
    }
    fn val(&self, v: V) -> Val {
        self.fun.vals[v.index()]
    }
    fn err(&mut self, s: impl Into<String>) {
        let s = s.into();
        if !self.errors.contains(&s) {
            self.errors.push(s);
        }
    }
    fn target(&self, t: &Target) -> Option<Signature> {
        match t {
            Target::Direct(s) => self
                .lir
                .funcs
                .get(s)
                .and_then(|f| self.lir.sigs.get(f.sig.index()))
                .cloned(),
            Target::Extern(s) => self
                .lir
                .externs
                .get(s)
                .and_then(|s| self.lir.sigs.get(s.index()))
                .cloned(),
            Target::Prim(p) => primitive(*p).map(|p| p.sig),
            Target::Closure(v, sig) => {
                let w = self.val(*v);
                if w.mode != Mode::Copy
                    && self.lir.rt_obj_of(w.rep) == Some(RtObj::Closure(*sig))
                {
                    self.lir.sigs.get(sig.index()).cloned()
                } else {
                    None
                }
            }
        }
    }
    fn tracked(&self, v: V) -> bool {
        let v = self.val(v);
        v.mode != Mode::Copy || matches!(v.rep, Rep::Evidence | Rep::Prompt)
    }
    fn read(&mut self, s: &State, v: V) -> Info {
        if !self.tracked(v) {
            return Info::default();
        }
        let Some(i) = s.vals.get(&v).cloned() else {
            self.err(format!("use after move / unavailable value {v:?}"));
            return Info::unknown();
        };
        if let Some(o) = i.owner {
            if !s.vals.contains_key(&o) {
                self.err(format!("dangling loan {v:?} of {o:?}"));
            }
        }
        i
    }
    fn overlaps(a: &Info, b: &Info) -> bool {
        !a.roots.is_disjoint(&b.roots)
            || (!a.roots.is_empty()
                && !b.roots.is_empty()
                && (a.roots.iter().any(|r| matches!(r, Root::Unknown | Root::Acquired(_)))
                    || b.roots.iter().any(|r| matches!(r, Root::Unknown | Root::Acquired(_)))))
    }
    /// Consuming an owned value with only known local roots
    /// (allocated in this function) cannot invalidate a borrow of unknown
    /// provenance unless that borrow was directly owned by `v`.
    fn fresh_beside_opaque(v: V, fresh: &Info, borrow: &Info) -> bool {
        borrow.owner != Some(v)
            && !fresh.roots.is_empty()
            && fresh.roots.iter().all(|r| matches!(r, Root::Local(_)))
            && !borrow.roots.is_empty()
            && borrow
                .roots
                .iter()
                .all(|r| matches!(r, Root::Unknown | Root::Acquired(_)))
    }
    /// A non-mutating call consuming an owned reference acquired inside
    /// this function (`Local` / `Acquired`, carrying no `Unknown` root from an
    /// entry parameter or a `Dup` of a borrow) holds its own reference count
    /// distinct from any caller-owned borrow (`owner == None`). Dropping or
    /// COW-reusing it cannot free or overwrite the caller's live borrow;
    /// local borrows (`owner == Some(_)`) and mutating / `unique_params` calls
    /// are NOT exempted.
    fn acquired_beside_caller_borrow(owned: &Info, borrow: &Info) -> bool {
        borrow.owner.is_none()
            && !owned.roots.is_empty()
            && owned.roots.iter().all(|r| matches!(r, Root::Local(_) | Root::Acquired(_)))
            && !borrow.roots.is_empty()
            && borrow.roots.iter().all(|r| *r == Root::Unknown)
    }
    fn has_immortal_tags(&self, rep: Rep) -> bool {
        match rep {
            Rep::Ref(k) => self
                .immortal_tags
                .get(&k)
                .is_some_and(|ts| !ts.is_empty()),
            _ => false,
        }
    }
    fn pending_or_destructible_node(&self, s: &State, mut v: V) -> bool {
        let mut steps = 0;
        while steps <= s.vals.len() {
            let Some(info) = s.vals.get(&v) else {
                return false;
            };
            if info.unique && info.tree_destructible {
                return true;
            }
            let non_imm = info.non_immortal || !self.has_immortal_tags(self.val(v).rep);
            if non_imm {
                if let Some((parent, _)) = info.pending_tree_child {
                    v = parent;
                    steps += 1;
                    continue;
                }
            }
            return false;
        }
        false
    }
    fn invalidate_children_of(&self, s: &mut State, owner: V) {
        let mut work = vec![owner];
        while let Some(cur) = work.pop() {
            let mut next = Vec::new();
            for (&v, i) in &mut s.vals {
                if i.pending_tree_child.is_some_and(|(o, _)| o == cur) {
                    i.pending_tree_child = None;
                    next.push(v);
                }
            }
            work.extend(next);
        }
    }
    fn promote_children_of(&self, s: &mut State, owner: V) {
        let promoted: Vec<V> = s
            .vals
            .iter()
            .filter_map(|(&v, i)| {
                if i.pending_tree_child.is_some_and(|(o, _)| o == owner) {
                    Some(v)
                } else {
                    None
                }
            })
            .collect();
        for c in promoted {
            let has_imm = self.has_immortal_tags(self.val(c).rep);
            if let Some(ci) = s.vals.get_mut(&c) {
                ci.pending_tree_child = None;
                ci.deep_unique = ci.extracted_fields.is_empty();
                ci.tree_destructible = true;
                ci.unique = !has_imm || ci.non_immortal;
                ci.child_unknown = false;
                ci.roots = Set::from([Root::Local(c)]);
            }
            // Rebase `roots` of any live pending descendants (and loans thereof)
            // onto `c` so aliasing `c` or a descendant still overlaps.
            let mut subtree = Set::from([c]);
            loop {
                let mut added = false;
                for (&v, i) in &s.vals {
                    if !subtree.contains(&v)
                        && (i.pending_tree_child.is_some_and(|(o, _)| subtree.contains(&o))
                            || (self.val(v).mode == Mode::Borrowed
                                && i.owner.is_some_and(|o| subtree.contains(&o))))
                    {
                        subtree.insert(v);
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
            for v in subtree {
                if v != c {
                    if let Some(vi) = s.vals.get_mut(&v) {
                        vi.roots = Set::from([Root::Local(c)]);
                    }
                }
            }
        }
    }
    fn consume_raw(&mut self, s: &mut State, v: V, live: &Set<V>) -> Info {
        let info = self.read(s, v);
        if self.val(v).mode != Mode::Owned {
            self.err(format!("expected owner {v:?}"));
            return info;
        }
        for (b, i) in &s.vals {
            if self.val(*b).mode == Mode::Borrowed && live.contains(b) && i.owner == Some(v) {
                self.err(format!("move of {v:?} with live borrow {b:?}"));
            }
        }
        s.vals.remove(&v);
        info
    }
    fn consume(&mut self, s: &mut State, v: V, live: &Set<V>) -> Info {
        let info = self.consume_raw(s, v, live);
        self.invalidate_children_of(s, v);
        info
    }
    fn consume_destroy(&mut self, s: &mut State, v: V, live: &Set<V>) -> Info {
        let info = self.consume_raw(s, v, live);
        if info.unique && info.tree_destructible {
            self.promote_children_of(s, v);
        } else {
            self.invalidate_children_of(s, v);
        }
        info
    }
    fn insert(&mut self, s: &mut State, v: V, i: Info) {
        if self.tracked(v) && s.vals.insert(v, i).is_some() {
            self.err(format!("live dynamic SSA definition overwritten {v:?}"));
        }
    }
    fn expect(&mut self, v: V, w: Val) {
        if self.val(v) != w {
            self.err(format!(
                "type/mode mismatch {v:?}: {:?}, expected {w:?}",
                self.val(v)
            ));
        }
    }
    fn output(&mut self, s: &mut State, out: &[V], w: Option<(Val, Info)>) {
        match (out, w) {
            ([], None) => {}
            ([v], Some((ty, i))) => {
                self.expect(*v, ty);
                self.insert(s, *v, i);
            }
            _ => self.err("instruction result arity mismatch"),
        }
    }
    fn check_call(
        &mut self,
        s: &mut State,
        t: &Target,
        args: &[V],
        live: &Set<V>,
    ) -> Option<Signature> {
        let Some(sig) = self.target(t) else {
            self.err(format!("unknown/unverified target {t:?}"));
            return None;
        };
        // The closure cell is borrowed by the callee thunk for the call's duration:
        // it must be live, must not be consumed by the same call, and the thunk may
        // retain captured children (so uniqueness of any alias is lost).
        if let Target::Closure(cv, _) = t {
            let ci = self.read(s, *cv);
            // An owned closure value, or one the caller lent us for our whole
            // body (an entry parameter or field projected from one), holds its
            // own reference for the call: consuming another argument cannot
            // free the cell. Only a locally-owned borrow (whose owner might be
            // consumed here) needs the overlap check.
            let stable = self.val(*cv).mode == Mode::Owned || ci.owner.is_none();
            for (a, w) in args.iter().zip(&sig.params) {
                if w.mode == Mode::Owned
                    && (*a == *cv || (!stable && Self::overlaps(&self.read(s, *a), &ci)))
                {
                    self.err("closure call consumes an alias of its own closure");
                }
            }
            for j in s.vals.values_mut() {
                if Self::overlaps(j, &ci) {
                    j.unique = false;
                    j.deep_unique = false;
                    j.tree_destructible = false;
                    j.pending_tree_child = None;
                }
            }
        }
        if sig.params.iter().any(|v| v.rep == Rep::Prompt) && !self.arming_finalizer {
            self.err("cannot directly call prompt-taking handler clause");
        }
        if self.sig.fbip
            && (!sig.fbip
                || matches!(t, Target::Extern(_))
                || matches!(t, Target::Prim(p) if primitive(*p).is_some_and(|p|p.allocation != Allocation::None)))
        {
            self.err("@fbip(0) call lacks verified zero-allocation summary");
        }
        let mutations = match t {
            Target::Prim(p) => primitive(*p).map(|p| p.mutates).unwrap_or_default(),
            _ => Set::new(),
        };
        let no_retain = self.unread_borrowed_params(t, &sig);
        self.check_call_sig(s, &sig, args, live, &mutations, &no_retain, false);
        Some(sig)
    }
    /// Borrowed parameters a direct callee never reads at all: it cannot
    /// retain them, so lending one keeps the owner unique.
    fn unread_borrowed_params(&self, t: &Target, sig: &Signature) -> Set<usize> {
        let Target::Direct(sym) = t else {
            return Set::new();
        };
        let Some(f) = self.lir.funcs.get(sym) else {
            return Set::new();
        };
        let entry = &f.blocks[f.entry.index()].params;
        let borrowed: Set<usize> = sig
            .params
            .iter()
            .enumerate()
            .filter(|(i, w)| w.mode == Mode::Borrowed && entry.get(*i).is_some())
            .map(|(i, _)| i)
            .collect();
        if borrowed.is_empty() {
            return borrowed;
        }
        let mut used = Set::new();
        for b in &f.blocks {
            for (_, op, _) in &b.insts {
                used.extend(op_uses(op));
            }
            used.extend(term_uses(&b.end.0));
        }
        borrowed.into_iter().filter(|i| !used.contains(&entry[*i])).collect()
    }
    #[allow(clippy::too_many_arguments)]
    fn check_call_sig(
        &mut self,
        s: &mut State,
        sig: &Signature,
        args: &[V],
        live: &Set<V>,
        mutations: &Set<usize>,
        no_retain: &Set<usize>,
        alias_safe: bool,
    ) {
        if args.len() != sig.params.len() {
            self.err("call arity mismatch");
            return;
        }
        let infos: Vec<_> = args.iter().map(|v| self.read(s, *v)).collect();
        for (i, (v, w)) in args.iter().zip(&sig.params).enumerate() {
            self.expect(*v, *w);
            if sig.unique_params.contains(&i) {
                let ok = if self.has_immortal_tags(w.rep) {
                    infos[i].deep_unique
                } else {
                    infos[i].unique && infos[i].deep_unique
                };
                if !ok {
                    self.err("call requires unique owner");
                }
            }
            if w.mode != Mode::Copy {
                for j in 0..i {
                    let mut_or_uniq = mutations.contains(&i)
                        || mutations.contains(&j)
                        || sig.unique_params.contains(&i)
                        || sig.unique_params.contains(&j);
                    let distinct_caller_borrow = !mut_or_uniq
                        && *v != args[j]
                        && ((w.mode == Mode::Owned
                            && sig.params[j].mode == Mode::Borrowed
                            && Self::acquired_beside_caller_borrow(&infos[i], &infos[j]))
                            || (w.mode == Mode::Borrowed
                                && sig.params[j].mode == Mode::Owned
                                && Self::acquired_beside_caller_borrow(&infos[j], &infos[i])));
                    if sig.params[j].mode != Mode::Copy
                        && ((w.mode == Mode::Owned && sig.params[j].mode == Mode::Borrowed)
                            || (w.mode == Mode::Borrowed && sig.params[j].mode == Mode::Owned)
                            || mut_or_uniq
                            || *v == args[j] && w.mode == Mode::Owned)
                        && (*v == args[j] || Self::overlaps(&infos[i], &infos[j]))
                        && !distinct_caller_borrow
                        && !alias_safe
                    {
                        self.err("conflicting simultaneous call aliases");
                    }
                }
            }
            if mutations.contains(&i) && w.mode != Mode::Owned {
                self.err("mutating primitive requires owned operand");
            }
            if w.mode == Mode::Owned || mutations.contains(&i) {
                let mutates = mutations.contains(&i);
                for (b, bi) in &s.vals {
                    if self.val(*b).mode == Mode::Borrowed
                        && (live.contains(b) || args.contains(b))
                        && Self::overlaps(&infos[i], bi)
                        && !Self::fresh_beside_opaque(*v, &infos[i], bi)
                        && !(!mutates && Self::acquired_beside_caller_borrow(&infos[i], bi))
                        && !(alias_safe && args.contains(b) && !live.contains(b))
                    {
                        self.err("call consumes alias with live borrow");
                    }
                }
            }
        }
        // Borrowed callees may retain a duplicate; without a no-retain contract,
        // uniqueness of any potentially aliased owner is lost.
        for (i, w) in sig.params.iter().enumerate() {
            if w.mode == Mode::Borrowed && !no_retain.contains(&i) {
                // A value of unknown provenance never aliases an owner still
                // known unique: every alias of that owner carries its root,
                // and lending such an alias has already cleared it. So the
                // callee can share only that owner's children.
                let opaque = infos[i]
                    .roots
                    .iter()
                    .all(|r| matches!(r, Root::Unknown | Root::Acquired(_)));
                for j in s.vals.values_mut() {
                    if Self::overlaps(j, &infos[i]) {
                        if !(opaque
                            && j.unique
                            && !j.roots.iter().any(|r| matches!(r, Root::Unknown | Root::Acquired(_))))
                        {
                            j.unique = false;
                        }
                        j.deep_unique = false;
                        j.tree_destructible = false;
                        j.pending_tree_child = None;
                    }
                }
            }
        }
        for (v, w) in args.iter().zip(&sig.params) {
            if w.mode == Mode::Owned {
                self.consume(s, *v, live);
            }
        }
    }
    fn layout(&mut self, k: Layout) -> Option<LayoutDef> {
        match self.lir.layouts.get(k.index()) {
            Some(d) => Some(d.clone()),
            None => {
                self.err(format!("unknown layout {k:?}"));
                None
            }
        }
    }
    fn layout_val(k: Layout, d: &LayoutDef) -> Val {
        if d.kind.is_ref() {
            Val::owned(Rep::Ref(k))
        } else {
            Val::copy(Rep::Pod(k))
        }
    }
    /// The field writes of a tagged heap cell: exactly the slots of `tag`
    /// (an omitted slot would be left zero). Returns whether every owned
    /// field is deeply unique and whether any may reach unknown memory.
    fn tag_fields(&mut self, s: &mut State, d: &LayoutDef, tag: u16, kvs: &[(u32, V)], live: &Set<V>, op: &str) -> (bool, bool) {
        let mut written: Vec<u32> = kvs.iter().map(|(f, _)| *f).collect();
        written.sort_unstable();
        if d.tag_slots.get(&tag) != Some(&written) {
            self.err(format!("{op} must set exactly the fields of tag {tag}"));
        }
        let (mut all_deep, mut any_unknown) = (true, false);
        for (fidx, fv) in kvs {
            let Some(&w) = d.fields.get(*fidx as usize) else {
                continue;
            };
            self.expect(*fv, w);
            if w.mode == Mode::Owned {
                all_deep &= s.vals.get(fv).is_some_and(|i| i.deep_unique);
                any_unknown |= s.vals.get(fv).is_some_and(Info::may_reach_unknown);
                self.consume(s, *fv, live);
            } else {
                self.read(s, *fv);
            }
        }
        (all_deep, any_unknown)
    }

    fn fields(&mut self, s: &mut State, vs: &[V], d: &LayoutDef, live: &Set<V>) {
        if vs.len() != d.fields.len() {
            self.err("layout field arity mismatch");
            return;
        }
        for (v, w) in vs.iter().zip(&d.fields) {
            self.expect(*v, *w);
            if w.mode == Mode::Owned {
                self.consume(s, *v, live);
            } else {
                self.read(s, *v);
            }
        }
    }
    fn reuse_compatible(&mut self, a: Layout, b: Layout) -> bool {
        let (Some(a), Some(b)) = (self.layout(a), self.layout(b)) else {
            return false;
        };
        a.kind == LayoutKind::Heap
            && b.kind == LayoutKind::Heap
            && a.allocation_class == b.allocation_class
            && a.size == b.size
            && a.align == b.align
    }
    fn instruction(&mut self, s: &mut State, outs: &[V], op: &Op, live: &Set<V>) {
        s.after_run_finally = None;
        let result = match op {
            Op::YieldStart { prompt, args, .. } => {
                // A `ctl`/`multi` clause stub: its own prompt parameter is the
                // target; the stub then leaves like an abort (`Propagate`).
                self.expect(*prompt, Val::copy(Rep::Prompt));
                self.read(s, *prompt);
                if self.clause_prompt != Some(*prompt) || s.status != StatusPath::Ok {
                    self.err("YieldStart requires the clause's own prompt and OK status");
                }
                if self.sig.fbip {
                    self.err("@fbip(0) YieldStart allocates a continuation");
                }
                if args.len() > 8 {
                    self.err("YieldStart supports at most 8 operation arguments");
                }
                for a in args {
                    let w = self.val(*a);
                    if !kt_value_marshalable(self.lir, w.rep) || w.mode == Mode::Borrowed {
                        self.err("YieldStart argument cannot be marshaled into KtValue");
                    }
                    if w.mode == Mode::Owned {
                        self.consume(s, *a, live);
                    } else {
                        self.read(s, *a);
                    }
                }
                s.status = StatusPath::Abort;
                None
            }
            Op::ContResumeState(v) => {
                let w = self.val(*v);
                if !kt_value_marshalable(self.lir, w.rep) || w.mode == Mode::Borrowed {
                    self.err("resume state cannot be marshaled into KtValue");
                }
                if self.sig.fbip && matches!(w.rep, Rep::Pod(_)) {
                    self.err("@fbip(0) ContResumeState boxes POD/Dual value");
                }
                if w.mode == Mode::Owned {
                    self.consume(s, *v, live);
                } else {
                    self.read(s, *v);
                }
                None
            }
            Op::Const(l) => {
                let r = match l {
                    Literal::Unit => Rep::Unit,
                    Literal::I64(_) => Rep::I64,
                    Literal::F64(_) => Rep::F64,
                    Literal::I32(_) => Rep::I32,
                    Literal::F32(_) => Rep::F32,
                    Literal::U8(_) => Rep::U8,
                    Literal::Bool(_) => Rep::Bool,
                    _ => {
                        self.err("non-scalar literal requires explicit allocation");
                        return;
                    }
                };
                Some((Val::copy(r), Info::default()))
            }
            Op::Pure(p, args) => {
                if matches!(*p, NEW_PROMPT | ROOT_EVIDENCE) {
                    self.err("context primitive is not Pure");
                }
                let Some(p) = primitive(*p) else {
                    self.err("unknown primitive");
                    return;
                };
                if p.sig.status != Status::NORMAL
                    || p.allocation != Allocation::None
                    || p.sig.params.iter().any(|v| v.mode != Mode::Copy)
                {
                    self.err("non-pure primitive in Pure");
                }
                self.check_call(
                    s,
                    &Target::Prim(match op {
                        Op::Pure(p, _) => *p,
                        _ => unreachable!(),
                    }),
                    args,
                    live,
                );
                Some((p.sig.result, Info::default()))
            }
            Op::Pack(k, vs) => {
                let Some(d) = self.layout(*k) else {
                    return;
                };
                if d.tag_slots.len() != 1 {
                    self.err("Pack requires an unambiguous tag");
                }
                if matches!(d.kind, LayoutKind::Runtime(_)) {
                    self.err("Pack cannot construct a runtime object");
                    return;
                }
                let all_deep = vs.iter().zip(&d.fields).all(|(v, w)| {
                    w.mode != Mode::Owned || s.vals.get(v).is_some_and(|i| i.deep_unique)
                });
                let any_unknown = vs.iter().zip(&d.fields).any(|(v, w)| {
                    w.mode == Mode::Owned && s.vals.get(v).is_some_and(Info::may_reach_unknown)
                });
                self.fields(s, vs, &d, live);
                if d.kind == LayoutKind::Heap && self.sig.fbip {
                    self.err("@fbip(0) fresh allocation");
                }
                Some((
                    Self::layout_val(*k, &d),
                    outs.first().map_or(Info::default(), |v| {
                        let mut info = Info::unique(*v);
                        info.deep_unique = all_deep;
                        info.tree_destructible = all_deep;
                        info.child_unknown = any_unknown;
                        info
                    }),
                ))
            }
            Op::AllocTag(k, tag, kvs) => {
                let Some(d) = self.layout(*k) else {
                    return;
                };
                if d.kind != LayoutKind::Heap || !d.tag_slots.contains_key(tag) {
                    self.err("AllocTag requires heap layout and valid tag");
                    return;
                }
                let (all_deep, any_unknown) = self.tag_fields(s, &d, *tag, kvs, live, "AllocTag");
                if kvs.is_empty() {
                    // Nullary immortal singleton (rc = 0, zero heap allocations).
                    Some((
                        Val::owned(Rep::Ref(*k)),
                        outs.first()
                            .map_or(Info::unknown(), |v| Info::deep_unique_only(*v)),
                    ))
                } else {
                    if self.sig.fbip {
                        self.err("@fbip(0) fresh allocation");
                    }
                    Some((
                        Val::owned(Rep::Ref(*k)),
                        outs.first().map_or(Info::unknown(), |v| {
                            let mut info = Info::unique(*v);
                            info.deep_unique = all_deep;
                            info.tree_destructible = all_deep;
                            info.child_unknown = any_unknown;
                            info
                        }),
                    ))
                }
            }
            Op::Field(v, i) => {
                let base = self.read(s, *v);
                let k = match self.val(*v).rep {
                    Rep::Ref(k) | Rep::Pod(k) => k,
                    _ => {
                        self.err("projection from non-layout value");
                        return;
                    }
                };
                let Some(d) = self.layout(k) else {
                    return;
                };
                let Some(w) = d.fields.get(*i as usize) else {
                    self.err("invalid projection index");
                    return;
                };
                if w.mode == Mode::Owned {
                    let is_owned_base = self.val(*v).mode == Mode::Owned;
                    let (field_idx, roots, child_unknown) =
                        if is_owned_base && (base.tree_destructible || self.pending_or_destructible_node(s, *v)) {
                            (Some(*i), base.roots.clone(), false)
                        } else if !base.may_reach_unknown() {
                        let r = outs.first().map_or(Root::Unknown, |out| Root::Acquired(*out));
                        (None, Set::from([r]), matches!(r, Root::Unknown))
                    } else {
                        (None, Set::from([Root::Unknown]), true)
                    };
                    Some((
                        Val::borrowed(w.rep),
                        Info {
                            owner: if is_owned_base { Some(*v) } else { base.owner },
                            field_idx,
                            roots,
                            child_unknown,
                            ..Info::default()
                        },
                    ))
                } else {
                    Some((*w, Info::default()))
                }
            }
            Op::Box(k, v) => {
                let Some(d) = self.layout(*k) else {
                    return;
                };
                let w = Self::layout_val(*k, &d);
                if d.kind == LayoutKind::Runtime(RtObj::Dir) {
                    self.err("linear Dir capability cannot be boxed");
                }
                self.expect(*v, w);
                let (roots, child_unknown) = if w.mode == Mode::Owned {
                    let i = self.consume(s, *v, live);
                    let cu = i.may_reach_unknown();
                    let rs = if i.roots.is_empty() {
                        Set::from([Root::Unknown])
                    } else {
                        i.roots
                    };
                    (rs, cu)
                } else {
                    (
                        outs.first().map_or_else(
                            || Set::from([Root::Unknown]),
                            |out| Set::from([Root::Local(*out)]),
                        ),
                        false,
                    )
                };
                if self.sig.fbip {
                    self.err("@fbip(0) Box");
                }
                Some((
                    Val::owned(Rep::Erased),
                    Info {
                        roots,
                        child_unknown,
                        descriptor: Some(*k),
                        ..Info::default()
                    },
                ))
            }
            Op::Unbox(k, v) => {
                let Some(d) = self.layout(*k) else {
                    return;
                };
                self.expect(*v, Val::owned(Rep::Erased));
                let i = self.consume(s, *v, live);
                if i.descriptor != Some(*k) {
                    self.err("Unbox lacks checked descriptor evidence");
                }
                let lv = Self::layout_val(*k, &d);
                let info = if lv.mode == Mode::Owned && !i.roots.is_empty() {
                    Info {
                        roots: i.roots,
                        child_unknown: i.child_unknown,
                        ..Info::default()
                    }
                } else {
                    Info::unknown()
                };
                Some((lv, info))
            }
            Op::Borrow(v) => {
                let i = self.read(s, *v);
                if !matches!(self.val(*v).rep, Rep::Ref(_) | Rep::Erased)
                    || self.val(*v).mode != Mode::Owned
                {
                    self.err("Borrow requires live reference owner");
                }
                Some((
                    Val::borrowed(self.val(*v).rep),
                    Info {
                        owner: Some(*v),
                        roots: i.roots,
                        child_unknown: i.child_unknown,
                        ..Info::default()
                    },
                ))
            }
            Op::Dup(v) => {
                let mut i = self.read(s, *v);
                if !matches!(self.val(*v).rep, Rep::Ref(_) | Rep::Erased)
                    || self.val(*v).mode == Mode::Copy
                {
                    self.err("Dup requires reference");
                }
                if !rt_refcounted(self.lir, self.val(*v).rep) {
                    self.err("Dup of linear Dir capability");
                }
                // Tree-child extraction: duping a borrowed direct field of a unique+tree_destructible
                // owned cell increments only the child's refcount, never the parent cell's.
                // However, the child now has rc >= 2 while the parent is still alive, so the parent
                // IMMEDIATELY loses `deep_unique` (preventing it from being passed to `unique_params`
                // or packed into a `deep_unique` outer cell while the extracted child is live).
                let tree_extract = if self.val(*v).mode == Mode::Borrowed {
                    match (i.owner, i.field_idx) {
                        (Some(ov), Some(fidx)) if self.pending_or_destructible_node(s, ov) => {
                            Some((ov, fidx))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((ov, fidx)) = tree_extract {
                    let prev = s
                        .vals
                        .get(&ov)
                        .and_then(|oi| oi.extracted_fields.get(&fidx).copied());
                    match prev {
                        None => {
                            let parent_roots = s.vals[&ov].roots.clone();
                            if let Some(oi) = s.vals.get_mut(&ov) {
                                oi.deep_unique = false;
                                oi.extracted_fields.insert(fidx, outs.first().copied());
                            }
                            Some((
                                Val::owned(self.val(*v).rep),
                                Info {
                                    roots: parent_roots,
                                    pending_tree_child: Some((ov, fidx)),
                                    ..Info::default()
                                },
                            ))
                        }
                        Some(prev_v) => {
                            if let Some(pv) = prev_v {
                                if let Some(pi) = s.vals.get_mut(&pv) {
                                    pi.pending_tree_child = None;
                                    pi.unique = false;
                                    pi.deep_unique = false;
                                    pi.tree_destructible = false;
                                    pi.roots.insert(Root::Acquired(ov));
                                }
                                self.invalidate_children_of(s, pv);
                            }
                            if let Some(oi) = s.vals.get_mut(&ov) {
                                oi.deep_unique = false;
                                oi.extracted_fields.insert(fidx, None);
                            }
                            let info = outs
                                .first()
                                .map_or(Info::unknown(), |out| Info::acquired(*out));
                            Some((Val::owned(self.val(*v).rep), info))
                        }
                    }
                } else {
                    // As for borrowed calls: a duplicate of a value of unknown
                    // provenance is never an alias of an owner still known
                    // unique, only possibly of one of its children.
                    let opaque = i
                        .roots
                        .iter()
                        .all(|r| matches!(r, Root::Unknown | Root::Acquired(_)));
                    for j in s.vals.values_mut() {
                        if Self::overlaps(j, &i) {
                            if !(opaque
                                && j.unique
                                && !j.roots.iter().any(|r| matches!(r, Root::Unknown | Root::Acquired(_))))
                            {
                                j.unique = false;
                            }
                            j.deep_unique = false;
                            j.tree_destructible = false;
                            j.pending_tree_child = None;
                        }
                    }
                    i.unique = false;
                    i.deep_unique = false;
                    i.tree_destructible = false;
                    i.owner = None;
                    i.field_idx = None;
                    i.pending_tree_child = None;
                    i.extracted_fields.clear();
                    Some((Val::owned(self.val(*v).rep), i))
                }
            }
            Op::Drop(v) => {
                if !matches!(self.val(*v).rep, Rep::Ref(_) | Rep::Erased) {
                    self.err("Drop requires object owner (not token)");
                }
                self.consume_destroy(s, *v, live);
                None
            }
            Op::DropReuse(k, v) => {
                let Rep::Ref(from) = self.val(*v).rep else {
                    self.err("DropReuse requires heap owner");
                    return;
                };
                if !self.reuse_compatible(from, *k) {
                    self.err("DropReuse allocation class/size/align mismatch");
                }
                let i = self.consume_destroy(s, *v, live);
                Some((
                    Val::owned(Rep::Token(*k)),
                    Info {
                        nonnull: i.unique,
                        ..Info::default()
                    },
                ))
            }
            Op::AllocReuse(k, v, tag, kvs) => {
                let Some(d) = self.layout(*k) else {
                    return;
                };
                let Rep::Token(from) = self.val(*v).rep else {
                    self.err("AllocReuse requires token");
                    return;
                };
                if !self.reuse_compatible(from, *k) || !d.tag_slots.contains_key(tag) {
                    self.err("AllocReuse layout/tag mismatch");
                }
                if kvs.is_empty() {
                    self.err("AllocReuse requires at least one field");
                }
                let i = self.consume(s, *v, live);
                if self.sig.fbip && !i.nonnull {
                    self.err("@fbip(0) nullable reuse token fallback");
                }
                let (all_deep, any_unknown) = self.tag_fields(s, &d, *tag, kvs, live, "AllocReuse");
                Some((
                    Val::owned(Rep::Ref(*k)),
                    outs.first().map_or(Info::unknown(), |v| {
                        let mut info = Info::unique(*v);
                        info.deep_unique = all_deep;
                        info.tree_destructible = all_deep;
                        info.child_unknown = any_unknown;
                        info
                    }),
                ))
            }
            Op::FreeToken(v) => {
                if !matches!(self.val(*v).rep, Rep::Token(_)) {
                    self.err("FreeToken requires reuse token");
                }
                self.consume(s, *v, live);
                None
            }
            Op::PushPrompt {
                prompt: v,
                handler,
                outer_evidence,
                state: init_state,
            } => {
                self.expect(*v, Val::copy(Rep::Prompt));
                self.read(s, *v);
                self.expect(*outer_evidence, Val::copy(Rep::Evidence));
                let outer_ev_info = self.read(s, *outer_evidence);
                if let Some(h) = self.lir.handlers.get(handler.index()).cloned() {
                    match (init_state, h.state) {
                        (Some(sv), Some(expected)) => {
                            self.expect(*sv, expected);
                            if self.sig.fbip && matches!(expected.rep, Rep::Pod(_)) {
                                self.err("@fbip(0) PushPrompt boxes POD/Dual state");
                            }
                            if expected.mode == Mode::Owned {
                                self.consume(s, *sv, live);
                            } else {
                                self.read(s, *sv);
                            }
                        }
                        (None, None) => {}
                        _ => self.err("PushPrompt state disagrees with handler descriptor"),
                    }
                } else {
                    self.err(format!("unknown handler descriptor {handler:?}"));
                }
                if s.prompts.contains(v) || s.vals.get(v).is_some_and(|i| i.prompt_used) {
                    self.err("prompt generation already used");
                }
                if let Some(i) = s.vals.get_mut(v) {
                    i.prompt_used = true;
                }
                s.prompts.push(*v);
                s.prompt_handlers.insert(*v, *handler);
                s.prompt_occupied.insert(*v, true);
                s.prompt_ev_frames.insert(*v, outer_ev_info.ev_frames);
                None
            }
            Op::ArmFinally(v, fin, args) => {
                let target = &self.lir.named_target(fin);
                self.expect(*v, Val::copy(Rep::Prompt));
                self.read(s, *v);
                if s.status != StatusPath::Ok
                    || s.prompts.last() != Some(v)
                    || s.finalizers.contains(v)
                    || s.vals.get(v).is_some_and(|i| i.finalizer_armed)
                {
                    self.err("invalid finalizer arm");
                }
                if self.sig.fbip {
                    self.err("@fbip(0) finalizer capture storage lacks allocation proof");
                }
                let mut fin_ev = Set::new();
                for arg in args {
                    if self.val(*arg).rep == Rep::Evidence {
                        if let Some(info) = s.vals.get(arg) {
                            fin_ev.extend(&info.ev_frames);
                        }
                    }
                }
                if let Some(sig) = self.target(target) {
                    if sig.params.get(1) == Some(&Val::copy(Rep::Prompt)) && args.get(1) != Some(v) {
                        self.err("finalizer must take the prompt it is armed on");
                    }
                }
                self.arming_finalizer = true;
                let checked = self.check_call(s, target, args, live);
                self.arming_finalizer = false;
                if let Some(sig) = checked {
                    // A finalizer may end in an abort (`RunFinally` and the
                    // trap drain absorb it and restore the pending status),
                    // but never suspend.
                    if sig.status.suspend
                        || sig.result != Val::copy(Rep::Unit)
                        || sig.params.iter().any(|v| v.mode == Mode::Borrowed)
                    {
                        self.err("finalizer must be non-suspending unit with no borrowed captures");
                    }
                }
                if let Some(i) = s.vals.get_mut(v) {
                    i.finalizer_armed = true;
                }
                s.finalizers.push(*v);
                s.finalizer_ev_frames.insert(*v, fin_ev);
                None
            }
            Op::RunFinally(v) => {
                self.expect(*v, Val::copy(Rep::Prompt));
                self.read(s, *v);
                if s.prompts.last() != Some(v) || s.finalizers.pop() != Some(*v) {
                    self.err("unbalanced finalizer drain");
                }
                s.finalizer_ev_frames.remove(v);
                if s.status == StatusPath::Ok {
                    s.after_run_finally = Some(*v);
                }
                None
            }
            Op::PopPrompt(v) => {
                if s.finalizers.contains(v) {
                    self.err("PopPrompt skips pending finalizer");
                }
                if s.status == StatusPath::Abort && !s.abort_nonmatch.contains(v) {
                    self.err("PopPrompt on abort path without proven target mismatch");
                }
                self.expect(*v, Val::copy(Rep::Prompt));
                self.read(s, *v);
                if s.prompts.pop() != Some(*v) {
                    self.err("unbalanced prompt pop");
                }
                s.prompt_handlers.remove(v);
                s.prompt_occupied.remove(v);
                s.prompt_ev_frames.remove(v);
                s.abort_nonmatch.remove(v);
                None
            }
            Op::StorePromptCaps(handler, v, caps) => {
                if s.status != StatusPath::Ok {
                    self.err("StorePromptCaps requires OK status");
                }
                self.expect(*v, Val::copy(Rep::Prompt));
                self.read(s, *v);
                if s.prompts.last() != Some(v) || s.prompt_handlers.get(v) != Some(handler) {
                    self.err("StorePromptCaps requires its handler's innermost prompt");
                }
                if self.sig.fbip {
                    self.err("@fbip(0) StorePromptCaps retains captures");
                }
                for (ci, cap) in caps.iter().enumerate() {
                    let cv = self.val(*cap);
                    if !storage_val(self.lir, cv) || matches!(cv.rep, Rep::Prompt | Rep::Evidence) {
                        self.err("StorePromptCaps capture has no stack storage representation");
                    }
                    match cv.mode {
                        Mode::Owned => {
                            if caps[..ci].contains(cap) {
                                self.err("StorePromptCaps consumes the same owner twice");
                            }
                            self.consume(s, *cap, live);
                        }
                        Mode::Copy => {
                            self.read(s, *cap);
                        }
                        Mode::Borrowed => self.err("StorePromptCaps capture must be owned or copy"),
                    }
                }
                None
            }
            Op::PromptCap(handler, v, _) => {
                if s.status != StatusPath::Ok {
                    self.err("PromptCap requires OK status");
                }
                self.expect(*v, Val::copy(Rep::Prompt));
                self.read(s, *v);
                let valid_prompt = s.prompts.contains(v) && s.prompt_handlers.get(v) == Some(handler)
                    || self.clause_prompt == Some(*v);
                if !valid_prompt {
                    self.err("PromptCap requires active matching prompt");
                }
                let Some(&out) = outs.first() else {
                    self.err("PromptCap must define one value");
                    return;
                };
                let ov = self.val(out);
                if ov.mode == Mode::Borrowed {
                    self.err("PromptCap result must be owned or copy");
                }
                let info = if ov.mode == Mode::Owned && matches!(ov.rep, Rep::Ref(_) | Rep::Erased) {
                    Info::acquired(out)
                } else {
                    Info::unknown()
                };
                Some((ov, info))
            }
            Op::PromptKey(v) => {
                if s.status != StatusPath::Ok {
                    self.err("PromptKey requires OK status");
                }
                self.expect(*v, Val::copy(Rep::Prompt));
                self.read(s, *v);
                let scoped = s.prompts.contains(v)
                    && s.prompt_handlers
                        .get(v)
                        .and_then(|hid| self.lir.handlers.get(hid.index()))
                        .is_some_and(|h| h.scoped_instance);
                if !scoped {
                    self.err("PromptKey requires an active scoped prompt");
                }
                Some((Val::copy(Rep::I64), Info::unknown()))
            }
            Op::PromptTake(handler, v) => {
                if s.status != StatusPath::Ok {
                    self.err("PromptTake requires OK status");
                }
                self.expect(*v, Val::copy(Rep::Prompt));
                self.read(s, *v);
                let valid_prompt = s.prompts.contains(v)
                    && s.prompt_handlers.get(v) == Some(handler)
                    || self.clause_prompt == Some(*v);
                if !valid_prompt {
                    self.err("PromptTake requires active matching prompt");
                }
                if s.prompt_occupied.get(v) != Some(&true) {
                    self.err("PromptTake on empty prompt state slot");
                }
                s.prompt_occupied.insert(*v, false);
                if self.clause_prompt == Some(*v) {
                    s.clause_prompt_taken = true;
                }
                let Some(h) = self.lir.handlers.get(handler.index()).cloned() else {
                    self.err(format!("unknown handler descriptor {handler:?}"));
                    return;
                };
                let st_ty = h.state.unwrap_or(Val::copy(Rep::Unit));
                let info = if st_ty.mode == Mode::Owned && matches!(st_ty.rep, Rep::Ref(_) | Rep::Erased) {
                    outs.first().map_or(Info::unknown(), |out| Info::acquired(*out))
                } else {
                    Info::unknown()
                };
                Some((st_ty, info))
            }
            Op::PromptResume {
                handler,
                prompt,
                value,
                state: new_state,
            } => {
                if s.status != StatusPath::Ok {
                    self.err("PromptResume requires OK status");
                }
                self.expect(*prompt, Val::copy(Rep::Prompt));
                self.read(s, *prompt);
                let valid_prompt = s.prompts.contains(prompt)
                    && s.prompt_handlers.get(prompt) == Some(handler)
                    || self.clause_prompt == Some(*prompt);
                if !valid_prompt {
                    self.err("PromptResume requires active matching prompt");
                }
                if s.prompt_occupied.get(prompt) != Some(&false) {
                    self.err("PromptResume requires empty prompt state slot");
                }
                let val_ty = self.val(*value);
                if val_ty.mode == Mode::Borrowed || !kt_value_marshalable(self.lir, val_ty.rep) {
                    self.err("PromptResume value is not KtValue-marshalable");
                }
                if self.sig.fbip && matches!(val_ty.rep, Rep::Pod(_)) {
                    self.err("@fbip(0) PromptResume boxes POD/Dual value");
                }
                if let Some(h) = self.lir.handlers.get(handler.index()).cloned() {
                    match (new_state, h.state) {
                        (Some(sv), Some(expected)) => {
                            self.expect(*sv, expected);
                            if self.sig.fbip && matches!(expected.rep, Rep::Pod(_)) {
                                self.err("@fbip(0) PromptResume boxes POD/Dual state");
                            }
                            if expected.mode == Mode::Owned {
                                if *sv == *value && val_ty.mode == Mode::Owned {
                                    self.err("PromptResume consumes same owner as value and state");
                                } else {
                                    self.consume(s, *sv, live);
                                }
                            } else {
                                self.read(s, *sv);
                            }
                        }
                        (None, None) => {}
                        _ => self.err("PromptResume state disagrees with handler descriptor"),
                    }
                } else {
                    self.err(format!("unknown handler descriptor {handler:?}"));
                }
                if val_ty.mode == Mode::Owned {
                    self.consume(s, *value, live);
                } else {
                    self.read(s, *value);
                }
                s.prompt_occupied.insert(*prompt, true);
                let info = if val_ty.mode == Mode::Owned && matches!(val_ty.rep, Rep::Ref(_) | Rep::Erased) {
                    outs.first().map_or(Info::unknown(), |out| Info::acquired(*out))
                } else {
                    Info::unknown()
                };
                Some((val_ty, info))
            }
            Op::TapePush { prompt, post, caps } => {
                if s.status != StatusPath::Ok {
                    self.err("TapePush requires OK status");
                }
                self.expect(*prompt, Val::copy(Rep::Prompt));
                self.read(s, *prompt);
                if !s.prompts.contains(prompt) && self.clause_prompt != Some(*prompt) {
                    self.err("TapePush requires active prompt");
                }
                if self.sig.fbip {
                    self.err("@fbip(0) TapePush allocates tape record");
                }
                let Some(post_fun) = self.lir.funcs.get(post) else {
                    self.err(format!("TapePush unknown postlude function {post:?}"));
                    return;
                };
                let Some(post_sig) = self.lir.sigs.get(post_fun.sig.index()).cloned() else {
                    self.err("TapePush postlude has invalid signature");
                    return;
                };
                if post_sig.status != Status::NORMAL
                    || !post_sig.unique_params.is_empty()
                    || post_sig.params.len() != caps.len() + 1
                    || post_sig.params[0] != post_sig.result
                    || post_sig.result.mode == Mode::Borrowed
                    || !kt_value_marshalable(self.lir, post_sig.result.rep)
                {
                    self.err("TapePush postlude signature must be normal pure fn(Ans, Caps...) -> Ans");
                } else {
                    for (ci, (cap, pty)) in caps.iter().zip(&post_sig.params[1..]).enumerate() {
                        if pty.mode == Mode::Borrowed || !kt_value_marshalable(self.lir, pty.rep) {
                            self.err("TapePush capture must be KtValue-marshalable and non-borrowed");
                        }
                        self.expect(*cap, *pty);
                        if pty.mode == Mode::Owned {
                            if caps[..ci].contains(cap) {
                                self.err("TapePush consumes same owner capture twice");
                            }
                            self.consume(s, *cap, live);
                        } else {
                            self.read(s, *cap);
                        }
                    }
                }
                None
            }
            Op::TapeFold { prompt, value } => {
                if s.status != StatusPath::Ok {
                    self.err("TapeFold requires OK status");
                }
                self.expect(*prompt, Val::copy(Rep::Prompt));
                self.read(s, *prompt);
                if !s.prompts.contains(prompt) {
                    self.err("TapeFold requires active local prompt");
                }
                let val_ty = self.val(*value);
                if val_ty.mode == Mode::Borrowed || !kt_value_marshalable(self.lir, val_ty.rep) {
                    self.err("TapeFold value is not KtValue-marshalable");
                }
                if self.sig.fbip && matches!(val_ty.rep, Rep::Pod(_)) {
                    self.err("@fbip(0) TapeFold boxes POD/Dual value");
                }
                if val_ty.mode == Mode::Owned {
                    self.consume(s, *value, live);
                } else {
                    self.read(s, *value);
                }
                let info = if val_ty.mode == Mode::Owned && matches!(val_ty.rep, Rep::Ref(_) | Rep::Erased) {
                    outs.first().map_or(Info::unknown(), |out| Info::acquired(*out))
                } else {
                    Info::unknown()
                };
                Some((val_ty, info))
            }
            Op::AbortPrompt {
                prompt,
                op_id,
                packet,
            } => {
                if s.status != StatusPath::Ok {
                    self.err("AbortPrompt requires OK status");
                }
                self.expect(*prompt, Val::copy(Rep::Prompt));
                self.read(s, *prompt);
                if !s.prompts.contains(prompt) && self.clause_prompt != Some(*prompt) {
                    self.err("AbortPrompt requires active prompt");
                }
                if *op_id > i32::MAX as u32 {
                    self.err("AbortPrompt op_id exceeds INT32_MAX");
                }
                if let Some(pkt) = packet {
                    let pkt_ty = self.val(*pkt);
                    if pkt_ty.mode != Mode::Owned || !matches!(pkt_ty.rep, Rep::Ref(_)) {
                        self.err("AbortPrompt packet must be Owned Ref");
                    } else {
                        self.consume(s, *pkt, live);
                    }
                }
                s.status = StatusPath::Abort;
                s.abort_nonmatch.clear();
                None
            }
            Op::Mask(v, l) | Op::MaskBehind(v, l, _) | Op::Reindex(v, l, _, _) => {
                self.expect(*v, Val::copy(Rep::Evidence));
                if let Op::MaskBehind(_, _, 0) = op {
                    self.err("MaskBehind with behind 0 must be a plain Mask");
                }
                let mut i = self.read(s, *v);
                let mask_key = if self.is_scoped(l) {
                    // A scoped prompt of the label installed here, or the
                    // one this clause or finalizer runs for.
                    let prompt = s.prompts.iter().rev().copied().find(|pv| self.prompt_label(s, *pv) == Some(l)).or(self.clause_prompt);
                    match prompt {
                        Some(pv) => MaskKey::Scoped(l.clone(), pv),
                        None => {
                            self.err(
                                "scoped evidence operation lacks active scoped prompt for dynamic label key",
                            );
                            MaskKey::Ambient(l.clone())
                        }
                    }
                } else {
                    MaskKey::Ambient(l.clone())
                };
                if let Some(&dst) = outs.first() {
                    let reused_live_frame = i.ev_frames.contains(&dst)
                        || s.vals.iter().any(|(lv, li)| {
                            live.contains(lv) && li.ev_frames.contains(&dst)
                        })
                        || s.prompt_ev_frames.values().any(|fs| fs.contains(&dst))
                        || s.finalizer_ev_frames.values().any(|fs| fs.contains(&dst));
                    if reused_live_frame {
                        self.err("cyclic or overwritten live local evidence frame");
                    }
                    i.ev_frames.insert(dst);
                }
                let mask_key = match op {
                    Op::MaskBehind(_, _, k) => MaskKey::Behind(Box::new(mask_key), *k),
                    Op::Reindex(_, _, map, tail_base) => MaskKey::Reindex(Box::new(mask_key), map.clone(), *tail_base),
                    _ => mask_key,
                };
                let n = i.masks.entry(mask_key).or_default();
                match n.checked_add(1) {
                    Some(m) => *n = m,
                    None => self.err("mask depth overflow"),
                }
                Some((Val::copy(Rep::Evidence), i))
            }
            Op::MakeClosure {
                clo,
                env,
                code,
                caps,
            } => {
                let (Some(cd), Some(ed)) = (self.layout(*clo), self.layout(*env)) else {
                    return;
                };
                let LayoutKind::Runtime(RtObj::Closure(csig)) = cd.kind else {
                    self.err("MakeClosure requires a runtime closure layout");
                    return;
                };
                if ed.kind != LayoutKind::Heap || ed.tag_slots.len() != 1 {
                    self.err("MakeClosure env must be a single-tag heap layout");
                    return;
                }
                match closure_code_ok(self.lir, csig, *env, code) {
                    Ok(()) => {}
                    Err(e) => self.err(e),
                }
                if caps.len() != ed.fields.len() {
                    self.err("MakeClosure capture arity mismatch");
                    return;
                }
                if !caps.is_empty() && self.sig.fbip {
                    self.err("@fbip(0) fresh closure allocation");
                }
                let any_unknown = caps.iter().zip(&ed.fields).any(|(cv, w)| {
                    w.mode == Mode::Owned && s.vals.get(cv).is_some_and(Info::may_reach_unknown)
                });
                self.fields(s, caps, &ed, live);
                Some((
                    Val::owned(Rep::Ref(*clo)),
                    outs.first().map_or(Info::unknown(), |v| {
                        if caps.is_empty() {
                            Info::deep_unique_only(*v)
                        } else {
                            Info {
                                roots: Set::from([Root::Local(*v)]),
                                unique: true,
                                child_unknown: any_unknown,
                                ..Info::default()
                            }
                        }
                    }),
                ))
            }
            Op::GetGlobal(idx) => {
                let Some(g) = self.lir.globals.get(*idx as usize) else {
                    self.err(format!("unknown global {idx}"));
                    return;
                };
                if self.sig.fbip {
                    self.err("@fbip(0) global read lacks zero-allocation proof");
                }
                let info = if g.val.mode == Mode::Owned && matches!(g.val.rep, Rep::Ref(_) | Rep::Erased) {
                    outs.first().map_or(Info::unknown(), |out| Info::acquired(*out))
                } else {
                    Info::unknown()
                };
                Some((g.val, info))
            }
            Op::SetGlobal(idx, v) => {
                let Some(g) = self.lir.globals.get(*idx as usize).cloned() else {
                    self.err(format!("unknown global {idx}"));
                    return;
                };
                self.expect(*v, g.val);
                if s.status != StatusPath::Ok {
                    self.err("SetGlobal on non-OK status path");
                }
                if self.sig.fbip {
                    self.err("@fbip(0) global write lacks zero-allocation proof");
                }
                if g.val.mode == Mode::Owned {
                    self.consume(s, *v, live);
                } else {
                    self.read(s, *v);
                }
                None
            }
            Op::AllocLit(lit) => {
                let obj = match lit {
                    Literal::String(_) => RtObj::String,
                    Literal::Bytes(_) => RtObj::Bytes,
                    _ => {
                        self.err("AllocLit requires a String or Bytes literal");
                        return;
                    }
                };
                let Some(k) = self.lir.runtime_layout(obj) else {
                    self.err(format!("AllocLit lacks runtime layout {obj:?}"));
                    return;
                };
                if self.sig.fbip {
                    self.err("@fbip(0) literal allocation");
                }
                Some((
                    Val::owned(Rep::Ref(k)),
                    outs.first().map_or(Info::unknown(), |v| Info {
                        roots: Set::from([Root::Local(*v)]),
                        unique: true,
                        ..Info::default()
                    }),
                ))
            }
            Op::RtCall(op, args) => {
                self.rt_call(s, outs, *op, args, live);
                return;
            }
            Op::Call(t, args) => {
                if s.status != StatusPath::Ok && !matches!(t, Target::Prim(_)) {
                    self.err("Call on non-OK status path");
                }
                let pre = self.arg_infos(s, args);
                let Some(sig) = self.check_call(s, t, args, live) else {
                    return;
                };
                let unique_from = self.unique_result_from_holds(&sig, t, args, &pre);
                if sig.status != Status::NORMAL {
                    self.err("Call requires normal-return status summary");
                }
                let ret_info = if (sig.unique_result || unique_from) && !matches!(t, Target::Extern(_)) {
                    outs.first().map_or(Info::unknown(), |v| {
                        if self.has_immortal_tags(sig.result.rep) {
                            Info::deep_unique_only(*v)
                        } else {
                            Info::unique(*v)
                        }
                    })
                } else if sig.result.mode == Mode::Owned && matches!(sig.result.rep, Rep::Ref(_) | Rep::Erased) {
                    outs.first().map_or(Info::unknown(), |v| Info::acquired(*v))
                } else {
                    Info::unknown()
                };
                Some((sig.result, ret_info))
            }
        };
        self.output(s, outs, result);
    }
    fn arg_infos(&mut self, s: &State, args: &[V]) -> Vec<Info> {
        args.iter().map(|a| self.read(s, *a)).collect()
    }
    /// Whether a direct call meets its callee's conditional postcondition:
    /// each `unique_result_from` argument was a deeply unique owner before the
    /// call, passed exactly once.
    fn unique_result_from_holds(&self, sig: &Signature, t: &Target, args: &[V], pre: &[Info]) -> bool {
        matches!(t, Target::Direct(_))
            && !sig.unique_result_from.is_empty()
            && sig.unique_result_from.iter().all(|&i| {
                let (Some(a), Some(info), Some(w)) = (args.get(i), pre.get(i), sig.params.get(i)) else {
                    return false;
                };
                w.mode == Mode::Owned
                    && args.iter().filter(|b| *b == a).count() == 1
                    && info.deep_unique
                    && (info.unique || self.has_immortal_tags(w.rep))
            })
    }
    /// Verify a typed runtime call against its `rt_op_spec` ownership summary.
    fn rt_call(&mut self, s: &mut State, outs: &[V], op: RtOp, args: &[V], live: &Set<V>) {
        let Some((spec, params, results)) = rt_op_sig(self.lir, op) else {
            self.err(format!("ill-formed runtime call {op:?} (missing runtime layout?)"));
            return;
        };
        if s.status != StatusPath::Ok {
            self.err("runtime call on non-OK status path");
        }
        if self.sig.fbip && spec.may_allocate {
            self.err("@fbip(0) runtime call may allocate");
        }
        if args.len() != params.len() || outs.len() != results.len() {
            self.err(format!("runtime call {op:?} arity mismatch"));
            return;
        }
        for &i in &spec.unique_params {
            let info = self.read(s, args[i]);
            if !info.unique {
                self.err(format!("runtime call {op:?} requires a unique owner for operand {i}"));
            }
        }
        // A runtime operation that returns no reference and takes no owned
        // operand (nothing to store a borrowed one into) cannot keep a
        // borrowed operand alive: `len(xs)` leaves `xs` unique.
        let no_retain: Set<usize> = if results.iter().all(|r| r.mode == Mode::Copy)
            && params.iter().all(|p| p.mode != Mode::Owned)
        {
            (0..params.len()).collect()
        } else {
            Set::new()
        };
        // A runtime operation's owned result is a fresh object or one reached
        // from its reference operands (never another local's object), so it
        // can alias only what those operands alias.
        let mut operand_roots: Set<Root> = Set::new();
        for (a, p) in args.iter().zip(&params) {
            if matches!(p.rep, Rep::Ref(_) | Rep::Erased) {
                operand_roots.extend(self.read(s, *a).roots);
            }
        }
        let sig = Signature::normal(params, results.first().copied().unwrap_or(Val::copy(Rep::Unit)));
        // Array concatenation reads its borrowed operand completely before it
        // releases or reuses the owned one (in place only when that one is
        // uniquely held), so the two may be the same array: `xs ++ xs`.
        let alias_safe = matches!(op, RtOp::ArrayConcatI64 | RtOp::ArrayConcatF64 | RtOp::ArrayConcatVal);
        self.check_call_sig(s, &sig, args, live, &Set::new(), &no_retain, alias_safe);
        for (i, (o, w)) in outs.iter().zip(&results).enumerate() {
            self.expect(*o, *w);
            let info = if spec.unique_results.contains(&i) {
                Info {
                    roots: Set::from([Root::Local(*o)]),
                    unique: true,
                    ..Info::default()
                }
            } else if w.mode == Mode::Owned && matches!(w.rep, Rep::Ref(_) | Rep::Erased) {
                // An object reached from local operands shares their local roots;
                // a result with no reference operands gets a fresh local root;
                // otherwise it is an acquired owned reference distinct from
                // caller-owned borrows.
                if operand_roots.is_empty() {
                    Info { roots: Set::from([Root::Local(*o)]), ..Info::default() }
                } else if operand_roots.len() <= 16
                    && operand_roots.iter().all(|r| matches!(r, Root::Local(_)))
                {
                    Info { roots: operand_roots.clone(), ..Info::default() }
                } else {
                    Info::acquired(*o)
                }
            } else {
                Info::unknown()
            };
            self.insert(s, *o, info);
        }
    }
    fn edge(&mut self, mut s: State, e: &Edge, implicits: &[Val]) -> State {
        let block = &self.fun.blocks[e.0.index()];
        let skip = implicits.len();
        if block.params.len() != e.1.len() + skip {
            self.err("edge arity mismatch");
            return s;
        }
        let params = block.params.clone();
        let infos: Vec<_> = e.1.iter().map(|v| self.read(&s, *v)).collect();
        let mut mapped = BTreeMap::new();
        for (idx, w) in implicits.iter().enumerate() {
            self.expect(params[idx], *w);
        }
        for (v, p) in e.1.iter().zip(params.iter().skip(skip)) {
            self.expect(*v, self.val(*p));
            if self.val(*v).rep == Rep::Prompt {
                self.err("prompt identity cannot be renamed by edge");
            }
            if self.val(*v).mode == Mode::Owned {
                if mapped.insert(*v, *p).is_some() {
                    self.err("same owner transferred twice on edge");
                }
                if !s.vals.remove(v).is_some() {
                    self.err("edge transfers unavailable owner");
                }
            }
        }
        // All moves are parallel. Rebase loans if owner and loan survive together.
        let alive_keys: Set<V> = s.vals.keys().copied().collect();
        for i in s.vals.values_mut() {
            if let Some(o) = i.owner {
                if let Some(p) = mapped.get(&o) {
                    i.owner = Some(*p);
                }
            }
            if let Some((o, fidx)) = i.pending_tree_child {
                if let Some(p) = mapped.get(&o) {
                    i.pending_tree_child = Some((*p, fidx));
                } else if !alive_keys.contains(&o) {
                    i.pending_tree_child = None;
                }
            }
            for ev in i.extracted_fields.values_mut() {
                if let Some(old_c) = *ev {
                    if let Some(&new_c) = mapped.get(&old_c) {
                        *ev = Some(new_c);
                    }
                }
            }
        }
        for (idx, w) in implicits.iter().enumerate() {
            if w.mode != Mode::Copy || w.rep == Rep::Evidence {
                let info = if w.mode == Mode::Owned && matches!(w.rep, Rep::Ref(_) | Rep::Erased) {
                    Info::acquired(params[idx])
                } else {
                    Info::unknown()
                };
                self.insert(&mut s, params[idx], info);
            }
        }
        for ((v, p), mut i) in e.1.iter().zip(params.iter().skip(skip)).zip(infos) {
            if let Some(o) = i.owner {
                if let Some(p) = mapped.get(&o) {
                    i.owner = Some(*p);
                }
            }
            if let Some((o, fidx)) = i.pending_tree_child {
                if let Some(p) = mapped.get(&o) {
                    i.pending_tree_child = Some((*p, fidx));
                } else if !s.vals.contains_key(&o) {
                    i.pending_tree_child = None;
                }
            }
            for ev in i.extracted_fields.values_mut() {
                if let Some(old_c) = *ev {
                    if let Some(&new_c) = mapped.get(&old_c) {
                        *ev = Some(new_c);
                    }
                }
            }
            if self.val(*v).mode == Mode::Copy && self.tracked(*v) {
                s.vals.remove(p);
            }
            if self.val(*v).mode == Mode::Borrowed {
                s.vals.remove(p);
            }
            self.insert(&mut s, *p, i);
        }
        // Explicitly transferred borrowed parameters and dominated loans both need live owners.
        let keep = self.live_in[e.0.index()].clone();
        s.vals.retain(|v, _| {
            self.val(*v).mode == Mode::Owned
                || keep.contains(v)
                || params.contains(v)
                || s.prompts.contains(v)
                || self.clause_prompt == Some(*v)
        });
        for (v, i) in &s.vals {
            if self.val(*v).mode == Mode::Borrowed
                && (keep.contains(v) || params.contains(v))
                && i.owner.is_some_and(|o| !s.vals.contains_key(&o))
            {
                self.err("loan escapes owner across edge");
            }
        }
        s
    }
    fn exit(&mut self, s: &State) {
        if s.vals.keys().any(|v| self.val(*v).mode == Mode::Owned) {
            self.err("leaked owner or reuse token at exit");
        }
        if !s.prompts.is_empty() || !s.finalizers.is_empty() {
            self.err("unbalanced prompt/finalizer scope at exit");
        }
        if let Some(cp) = self.clause_prompt {
            if s.prompt_occupied.get(&cp) != Some(&true) {
                self.err("clause exited with empty prompt state slot");
            }
        }
    }
    fn term(&mut self, mut s: State, t: &Term, cold: bool) -> Vec<(B, State)> {
        let after_run_finally = s.after_run_finally.take();
        match t {
            Term::Jump(e) => vec![(e.0, self.edge(s, e, &[]))],
            Term::ClaimYield {
                prompt,
                arms,
                unmatched,
            } => {
                self.expect(*prompt, Val::copy(Rep::Prompt));
                self.read(&s, *prompt);
                if s.status != StatusPath::Abort || s.prompts.last() != Some(prompt) {
                    self.err("yield claim requires its handler's innermost prompt on the abort path");
                }
                let handler = s.prompt_handlers.get(prompt).copied();
                let st_val = handler
                    .and_then(|h| self.lir.handlers.get(h.index()))
                    .and_then(|h| h.state);
                // A claimed yield leaves the prompt (and its finalizer) in
                // the continuation's head frame.
                let mut m = s.clone();
                m.status = StatusPath::Ok;
                m.abort_nonmatch.clear();
                m.prompts.pop();
                if m.finalizers.last() == Some(prompt) {
                    m.finalizers.pop();
                }
                m.prompt_handlers.remove(prompt);
                m.prompt_occupied.remove(prompt);
                m.prompt_ev_frames.remove(prompt);
                m.finalizer_ev_frames.remove(prompt);
                let mut out = Vec::with_capacity(arms.len() + 1);
                let mut seen = Set::new();
                for (op_idx, _, e) in arms {
                    if !seen.insert(*op_idx) {
                        self.err("duplicate yield claim arm");
                    }
                    if !e.1.is_empty() {
                        self.err("yield claim arm takes only implicit parameters");
                    }
                    let params = self.fun.blocks[e.0.index()].params.clone();
                    let implicits: Vec<Val> = params.iter().map(|p| self.val(*p)).collect();
                    let n_state = usize::from(st_val.is_some());
                    if implicits.len() < 1 + n_state {
                        self.err("yield claim arm lacks its continuation parameter");
                    } else {
                        if implicits.len() - 1 - n_state > 8 {
                            self.err("yield claim arm supports at most 8 operation arguments");
                        }
                        let k = implicits[implicits.len() - 1 - n_state];
                        if k.mode != Mode::Owned
                            || !matches!(self.lir.rt_obj_of(k.rep), Some(RtObj::Closure(_)))
                        {
                            self.err("yield claim continuation must be an owned closure");
                        }
                        if let Some(st) = st_val {
                            if implicits[implicits.len() - 1] != st {
                                self.err("yield claim state disagrees with handler descriptor");
                            }
                        }
                    }
                    for w in &implicits {
                        if !kt_value_marshalable(self.lir, w.rep) || w.mode == Mode::Borrowed {
                            self.err("yield claim argument cannot be unmarshaled from KtValue");
                        }
                    }
                    out.push((e.0, self.edge(m.clone(), e, &implicits)));
                }
                out.push((unmatched.0, self.edge(s, unmatched, &[])));
                out
            }
            Term::ClaimAbort {
                prompt,
                matched,
                unmatched,
            } => {
                self.expect(*prompt, Val::copy(Rep::Prompt));
                self.read(&s, *prompt);
                // Right after a normal-path `RunFinally` on this prompt, the
                // finalizer may have left an abort pending: claim it here.
                let maybe_abort = s.status == StatusPath::Ok && after_run_finally == Some(*prompt);
                if maybe_abort {
                    s.status = StatusPath::Abort;
                }
                if s.status != StatusPath::Abort || s.prompts.last() != Some(prompt) {
                    self.err(
                        "abort claim requires matching active innermost prompt and abort status",
                    );
                }
                let mut m = s.clone();
                m.status = StatusPath::Ok;
                m.abort_nonmatch.clear();
                s.abort_nonmatch.insert(*prompt);
                vec![
                    (
                        matched.0,
                        self.edge(
                            m,
                            matched,
                            &[Val::copy(Rep::I32), Val::owned(Rep::Erased)],
                        ),
                    ),
                    (unmatched.0, self.edge(s, unmatched, &[])),
                ]
            }
            Term::GuardDescriptor {
                value,
                layout,
                matched,
                unmatched,
            } => {
                self.expect(*value, Val::owned(Rep::Erased));
                self.read(&s, *value);
                if self
                    .layout(*layout)
                    .is_some_and(|d| d.kind == LayoutKind::Runtime(RtObj::Dir))
                {
                    self.err("GuardDescriptor on linear Dir capability");
                }
                let mut m = s.clone();
                if let Some(i) = m.vals.get_mut(value) {
                    i.descriptor = Some(*layout);
                }
                vec![
                    (matched.0, self.edge(m, matched, &[])),
                    (unmatched.0, self.edge(s, unmatched, &[])),
                ]
            }
            Term::Branch(v, a, b) => {
                self.expect(*v, Val::copy(Rep::Bool));
                vec![
                    (a.0, self.edge(s.clone(), a, &[])),
                    (b.0, self.edge(s, b, &[])),
                ]
            }
            Term::Switch(v, arms, default) => {
                let r = self.val(*v).rep;
                let mut seen = Set::new();
                for (tag, _) in arms {
                    let ok = match r {
                        Rep::I64 => true,
                        Rep::I32 => *tag <= u32::MAX as u64,
                        Rep::U8 => *tag <= 255,
                        Rep::Bool => *tag <= 1,
                        Rep::Ref(k) | Rep::Pod(k) => {
                            !matches!(self.lir.layouts[k.index()].kind, LayoutKind::Runtime(_))
                                && u16::try_from(*tag)
                                    .ok()
                                    .is_some_and(|t| self.lir.layouts[k.index()].tag_slots.contains_key(&t))
                        }
                        _ => false,
                    };
                    if !ok || !seen.insert(*tag) {
                        self.err("invalid/duplicate switch tag");
                    }
                }
                if !matches!(
                    r,
                    Rep::I64 | Rep::I32 | Rep::U8 | Rep::Bool | Rep::Ref(_) | Rep::Pod(_)
                ) || self.lir.rt_obj_of(r).is_some()
                {
                    self.err("invalid switch representation");
                }
                self.read(&s, *v);
                {
                    let mut next = vec![];
                    for (tag, e) in arms {
                        let mut arm_s = s.clone();
                        if let Rep::Ref(k) = r {
                            if !self
                                .immortal_tags
                                .get(&k)
                                .is_some_and(|ts| ts.contains(&(*tag as u16)))
                            {
                                if self.val(*v).mode == Mode::Owned {
                                    if let Some(info) = arm_s.vals.get_mut(v) {
                                        info.non_immortal = true;
                                        if info.deep_unique || info.tree_destructible {
                                            info.unique = true;
                                        }
                                    }
                                } else if self.val(*v).mode == Mode::Borrowed {
                                    let owner = arm_s.vals.get(v).and_then(|info| {
                                        if info.field_idx.is_none() {
                                            info.owner
                                        } else {
                                            None
                                        }
                                    });
                                    if let Some(info) = arm_s.vals.get_mut(v) {
                                        info.non_immortal = true;
                                    }
                                    if let Some(ov) = owner {
                                        if let Some(oi) = arm_s.vals.get_mut(&ov) {
                                            oi.non_immortal = true;
                                            if oi.deep_unique || oi.tree_destructible {
                                                oi.unique = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        next.push((e.0, self.edge(arm_s, e, &[])));
                    }
                    next.push((default.0, self.edge(s, default, &[])));
                    next
                }
            }
            Term::Return(v) => {
                self.expect(*v, self.sig.result);
                if s.status != StatusPath::Ok {
                    self.err("Return requires OK status");
                }
                let ret_info = if self.val(*v).mode == Mode::Owned {
                    self.consume(&mut s, *v, &Set::new())
                } else {
                    self.read(&s, *v)
                };
                if self.sig.unique_result {
                    let ok = if self.has_immortal_tags(self.sig.result.rep) {
                        ret_info.deep_unique
                    } else {
                        ret_info.unique && ret_info.deep_unique
                    };
                    if !ok {
                        self.unique_result_err(NON_UNIQUE_RESULT);
                    }
                }
                if matches!(self.val(*v).rep, Rep::Evidence | Rep::Prompt) {
                    self.err("local evidence/prompt cannot escape in result");
                }
                self.exit(&s);
                vec![]
            }
            Term::Propagate => {
                if s.status == StatusPath::Ok {
                    self.err("Propagate requires non-OK status");
                }
                if s.status == StatusPath::Abort && !self.sig.status.abort
                    || s.status == StatusPath::Yield && !self.sig.status.suspend
                {
                    self.err("Propagate exceeds function status summary");
                }
                self.exit(&s);
                vec![]
            }
            Term::Trap(_, _) => {
                if !cold {
                    self.err("Trap must terminate cold block");
                }
                vec![]
            }
            Term::TailCall(t, args) => {
                for arg in args {
                    if self.val(*arg).rep == Rep::Evidence
                        && s.vals
                            .get(arg)
                            .is_some_and(|info| !info.ev_frames.is_empty())
                    {
                        self.err("tail call cannot pass local stack evidence frame");
                    }
                }
                let pre = self.arg_infos(&s, args);
                let sig = self.check_call(&mut s, t, args, &Set::new());
                if let Some(sig) = sig {
                    let unique_from = self.unique_result_from_holds(&sig, t, args, &pre);
                    if sig.result != self.sig.result {
                        self.err("tail result ABI mismatch");
                    }
                    if sig.status.abort && !self.sig.status.abort
                        || sig.status.suspend && !self.sig.status.suspend
                    {
                        self.err("TailCall exceeds status summary");
                    }
                    if sig.params.iter().any(|v| v.mode == Mode::Borrowed) {
                        self.err("tail borrowed arguments lack proven surviving caller lifetime");
                    }
                    if self.sig.unique_result && (!(sig.unique_result || unique_from) || matches!(t, Target::Extern(_))) {
                        self.unique_result_err(NON_UNIQUE_TAILCALL);
                    }
                }
                if s.status != StatusPath::Ok {
                    self.err("TailCall requires OK status");
                }
                // v0.3: a tail call through an owned closure consumes it; the
                // C emitter drops it once the callee has run (directly after
                // the call, or in the tail-request driver loop).
                if let Target::Closure(cv, _) = t {
                    if self.val(*cv).mode == Mode::Owned && s.vals.contains_key(cv) {
                        self.consume(&mut s, *cv, &Set::new());
                    }
                }
                self.exit(&s);
                vec![]
            }
            Term::Perform {
                evidence,
                label,
                key,
                op_idx,
                args,
                result,
                ok,
                abort,
            } => {
                if s.status != StatusPath::Ok {
                    self.err("Perform requires OK status");
                }
                self.expect(*evidence, Val::copy(Rep::Evidence));
                let ev_info = self.read(&s, *evidence);
                if !self.clause_labels.is_empty() {
                    if let Some(cp) = self.clause_prompt {
                        if s.prompt_occupied.get(&cp) == Some(&false) {
                            self.err("clause Perform while prompt state slot is empty");
                        }
                    }
                    let has_local_prompt = s.prompts.iter().any(|pv| self.prompt_label(&s, *pv) == Some(label));
                    if !has_local_prompt {
                        if self.clause_has_prompt_take
                            && !s.clause_prompt_taken
                            && (self.clause_labels.contains(label) || ev_info.from_clause_ev)
                        {
                            self.err(
                                "clause Perform on prompt's own label/evidence before PromptTake",
                            );
                        } else if self.clause_labels.contains(label)
                            && ev_info
                                .masks
                                .get(&match self.clause_prompt {
                                    Some(cp) if self.is_scoped(label) => MaskKey::Scoped(label.clone(), cp),
                                    _ => MaskKey::Ambient(label.clone()),
                                })
                                .copied()
                                .unwrap_or(0)
                                <= 0
                        {
                            self.err(
                                "clause Perform on own handler label without masking re-enters active prompt",
                            );
                        }
                    }
                }
                if *op_idx > i32::MAX as u32 {
                    self.err("Perform op_idx exceeds INT32_MAX");
                }
                for (hid, h) in self.lir.handlers.iter().enumerate() {
                    if h.label != *label {
                        continue;
                    }
                    match clause_op_signature(self.lir, h, *op_idx) {
                        Err(msg) => self.err(format!("handler {hid}: {msg}")),
                        Ok((expected_params, expected_res)) => {
                            if args.len() != expected_params.len() {
                                self.err(format!(
                                    "Perform argument arity mismatch for handler {hid} op {op_idx}: got {}, expected {}",
                                    args.len(),
                                    expected_params.len()
                                ));
                            } else {
                                for (ai, (&arg_v, &exp)) in
                                    args.iter().zip(&expected_params).enumerate()
                                {
                                    let got = self.val(arg_v);
                                    if got.rep != exp.rep
                                        || (got.mode == Mode::Copy) != (exp.mode == Mode::Copy)
                                    {
                                        self.err(format!(
                                            "Perform argument {ai} type mismatch for handler {hid} op {op_idx}: got {got:?}, expected {exp:?}"
                                        ));
                                    }
                                }
                            }
                            if result.rep != expected_res.rep || result.mode != expected_res.mode {
                                self.err(format!(
                                    "Perform result type mismatch for handler {hid} op {op_idx}: got {result:?}, expected {expected_res:?}"
                                ));
                            }
                        }
                    }
                }
                if !abi_val(self.lir, *result)
                    || result.mode == Mode::Borrowed
                    || !kt_value_marshalable(self.lir, result.rep)
                {
                    self.err("Perform result is not KtValue-marshalable");
                }
                if let Some(Some(hop)) = self
                    .lir
                    .host_effects
                    .get(label)
                    .and_then(|ops| ops.get(*op_idx as usize))
                {
                    match rt_op_sig(self.lir, *hop) {
                        Some((spec, ps, rs)) => {
                            let args_ok = ps.len() == args.len()
                                && ps.iter().zip(args).all(|(p, a)| {
                                    let w = self.val(*a);
                                    p.rep == w.rep
                                        && (p.mode == Mode::Copy) == (w.mode == Mode::Copy)
                                });
                            if !args_ok
                                || rs.len() != 1
                                || rs[0].rep != result.rep
                                || rs[0].mode != result.mode
                                || !spec.unique_params.is_empty()
                            {
                                self.err(format!(
                                    "host effect fallback {hop:?} disagrees with Perform op {op_idx} typing"
                                ));
                            }
                        }
                        None => self.err(format!("ill-formed host effect fallback {hop:?}")),
                    }
                }
                if self.sig.fbip {
                    self.err("@fbip(0) Perform lacks verified zero-allocation summary");
                }
                match (key, self.is_scoped(label)) {
                    (Some(k), _) => {
                        self.expect(*k, Val::copy(Rep::I64));
                        self.read(&s, *k);
                    }
                    (None, true) => self.err("scoped Perform lacks the key of the activation it means"),
                    (None, false) => {}
                }
                let mut live = Set::new();
                for e in [ok, abort] {
                    live.extend(&e.1);
                    live.extend(&self.live_in[e.0.index()]);
                }
                let infos: Vec<_> = args.iter().map(|v| self.read(&s, *v)).collect();
                for (i, v) in args.iter().enumerate() {
                    let w = self.val(*v);
                    if !kt_value_marshalable(self.lir, w.rep) {
                        self.err("Perform argument is not KtValue-marshalable");
                    }
                    if w.mode != Mode::Copy {
                        for j in 0..i {
                            let wj = self.val(args[j]);
                            let distinct_caller_borrow = *v != args[j]
                                && ((w.mode == Mode::Owned
                                    && wj.mode == Mode::Borrowed
                                    && Self::acquired_beside_caller_borrow(&infos[i], &infos[j]))
                                    || (w.mode == Mode::Borrowed
                                        && wj.mode == Mode::Owned
                                        && Self::acquired_beside_caller_borrow(&infos[j], &infos[i])));
                            if wj.mode != Mode::Copy
                                && ((w.mode == Mode::Owned && wj.mode == Mode::Borrowed)
                                    || (w.mode == Mode::Borrowed && wj.mode == Mode::Owned)
                                    || (*v == args[j] && w.mode == Mode::Owned))
                                && (*v == args[j] || Self::overlaps(&infos[i], &infos[j]))
                                && !distinct_caller_borrow
                            {
                                self.err("conflicting simultaneous Perform aliases");
                            }
                        }
                    }
                    if w.mode == Mode::Owned {
                        for (b, bi) in &s.vals {
                            if self.val(*b).mode == Mode::Borrowed
                                && (live.contains(b) || args.contains(b))
                                && Self::overlaps(&infos[i], bi)
                                && !Self::fresh_beside_opaque(*v, &infos[i], bi)
                                && !Self::acquired_beside_caller_borrow(&infos[i], bi)
                            {
                                self.err("Perform consumes alias with live borrow");
                            }
                        }
                    }
                }
                for (i, v) in args.iter().enumerate() {
                    if self.val(*v).mode == Mode::Borrowed {
                        for j in s.vals.values_mut() {
                            if Self::overlaps(j, &infos[i]) {
                                j.unique = false;
                                j.deep_unique = false;
                                j.tree_destructible = false;
                                j.pending_tree_child = None;
                            }
                        }
                    }
                }
                for v in args {
                    if self.val(*v).mode == Mode::Owned {
                        self.consume(&mut s, *v, &live);
                    }
                }
                let mut a = s.clone();
                a.status = StatusPath::Abort;
                a.abort_nonmatch.clear();
                vec![
                    (ok.0, self.edge(s, ok, &[*result])),
                    (abort.0, self.edge(a, abort, &[])),
                ]
            }
            Term::ContClauseEnd {
                k,
                ev,
                answer,
                result,
                ok,
                abort,
            } => {
                let mut live = Set::new();
                for e in [ok, abort] {
                    live.extend(&e.1);
                    live.extend(&self.live_in[e.0.index()]);
                }
                self.expect(*ev, Val::copy(Rep::Evidence));
                self.read(&s, *ev);
                if !matches!(self.lir.rt_obj_of(self.val(*k).rep), Some(RtObj::Closure(_))) {
                    self.err("ContClauseEnd requires a continuation closure");
                }
                self.read(&s, *k);
                if self.sig.fbip {
                    self.err("@fbip(0) ContClauseEnd may unwind and allocate");
                }
                if !abi_val(self.lir, *result)
                    || result.mode == Mode::Borrowed
                    || !kt_value_marshalable(self.lir, result.rep)
                {
                    self.err("ContClauseEnd result must be owned or copy and marshalable");
                }
                match answer {
                    Some(av) => {
                        if s.status != StatusPath::Ok {
                            self.err("ContClauseEnd with answer requires OK status");
                        }
                        self.expect(*av, *result);
                        if result.mode == Mode::Owned {
                            self.consume(&mut s, *av, &live);
                        } else {
                            self.read(&s, *av);
                        }
                    }
                    None => {
                        if s.status != StatusPath::Abort {
                            self.err("ContClauseEnd without answer requires abort status");
                        }
                    }
                }
                let mut ok_s = s.clone();
                ok_s.status = StatusPath::Ok;
                ok_s.abort_nonmatch.clear();
                let mut ab_s = s;
                ab_s.status = StatusPath::Abort;
                ab_s.abort_nonmatch.clear();
                vec![
                    (ok.0, self.edge(ok_s, ok, &[*result])),
                    (abort.0, self.edge(ab_s, abort, &[])),
                ]
            }
            Term::Invoke {
                callee,
                args,
                ok,
                abort,
                suspend,
            } => {
                if s.status != StatusPath::Ok {
                    self.err("Invoke requires OK status");
                }
                let mut live = Set::new();
                for e in [ok, abort]
                    .into_iter()
                    .chain(suspend.iter().map(|s| &s.edge))
                {
                    live.extend(&e.1);
                    live.extend(&self.live_in[e.0.index()]);
                }
                let Some(sig) = self.check_call(&mut s, callee, args, &live) else {
                    return vec![];
                };
                if !sig.status.abort && !sig.status.suspend {
                    self.err("Invoke requires effectful signature");
                }
                if !sig.status.abort {
                    self.err("Invoke requires abort-capable signature");
                }
                if sig.status.suspend != suspend.is_some() {
                    self.err("Invoke suspend edge disagrees with signature");
                }
                let mut result = vec![(ok.0, self.edge(s.clone(), ok, &[sig.result]))];
                let mut a = s.clone();
                a.status = StatusPath::Abort;
                a.abort_nonmatch.clear();
                result.push((abort.0, self.edge(a, abort, &[])));
                if let Some(sp) = suspend {
                    if !s.prompts.is_empty() {
                        self.err("suspension with active prompt lacks frame-generation metadata");
                    }
                    if sp.resume_at != ok.0 {
                        self.err("resume_at must identify Invoke OK continuation");
                    }
                    let mut needed = self.live_in[ok.0.index()].clone();
                    needed.extend(&ok.1);
                    let mut actual = Set::new();
                    for v in needed {
                        let w = self.val(v);
                        if w.mode == Mode::Borrowed {
                            self.err("borrow live across suspension");
                        }
                        if matches!(w.rep, Rep::Token(_)) {
                            self.err("reuse token cannot be published in suspension frame");
                        }
                        if w.rep == Rep::Prompt {
                            self.err("stack-bound prompt cannot survive across suspension");
                        }
                        if w.rep != Rep::Unit {
                            let info = self.read(&s, v);
                            if w.rep == Rep::Evidence && !info.ev_frames.is_empty() {
                                self.err(
                                    "stack-bound evidence frame cannot survive across suspension",
                                );
                            }
                            actual.insert(v);
                        }
                    }
                    let declared: Set<_> = sp.live_across.iter().copied().collect();
                    if actual != declared || declared.len() != sp.live_across.len() {
                        self.err("incorrect suspend live_across");
                    }
                    let mut y = s;
                    y.status = StatusPath::Yield;
                    for v in actual {
                        if self.val(v).mode == Mode::Owned {
                            y.vals.remove(&v);
                        }
                    } // frame takes listed owners; suspend edge handles all remaining cleanup
                    result.push((sp.edge.0, self.edge(y, &sp.edge, &[])));
                }
                result
            }
        }
    }
    fn merge(&mut self, old: &mut State, new: State) -> bool {
        if old.status != new.status
            || old.prompts != new.prompts
            || old.prompt_handlers != new.prompt_handlers
            || old.prompt_occupied != new.prompt_occupied
            || old.finalizers != new.finalizers
        {
            self.err("incompatible status/prompt scope at CFG join");
            return false;
        }
        let a: Set<_> = old
            .vals
            .keys()
            .filter(|v| self.val(**v).mode == Mode::Owned)
            .copied()
            .collect();
        let b: Set<_> = new
            .vals
            .keys()
            .filter(|v| self.val(**v).mode == Mode::Owned)
            .copied()
            .collect();
        if a != b {
            self.err("ownership disagreement at CFG join/backedge");
            return false;
        }
        let before = old.clone();
        old.abort_nonmatch.retain(|v| new.abort_nonmatch.contains(v));
        old.clause_prompt_taken &= new.clause_prompt_taken;
        for (p, frames) in &new.prompt_ev_frames {
            old.prompt_ev_frames
                .entry(*p)
                .or_default()
                .extend(frames.iter().copied());
        }
        for (p, frames) in &new.finalizer_ev_frames {
            old.finalizer_ev_frames
                .entry(*p)
                .or_default()
                .extend(frames.iter().copied());
        }
        old.vals.retain(|v, _| new.vals.contains_key(v));
        for (v, i) in &mut old.vals {
            let j = &new.vals[v];
            i.roots.extend(&j.roots);
            i.unique &= j.unique;
            i.non_immortal &= j.non_immortal;
            i.deep_unique &= j.deep_unique;
            i.tree_destructible &= j.tree_destructible;
            i.child_unknown |= j.child_unknown;
            i.nonnull &= j.nonnull;
            i.prompt_used |= j.prompt_used;
            i.finalizer_armed |= j.finalizer_armed;
            i.ev_frames.extend(&j.ev_frames);
            i.from_clause_ev |= j.from_clause_ev;
            if i.field_idx != j.field_idx {
                i.field_idx = None;
            }
            if i.pending_tree_child != j.pending_tree_child {
                i.pending_tree_child = None;
            }
            for (&fidx, &jval) in &j.extracted_fields {
                match i.extracted_fields.get(&fidx) {
                    None => {
                        i.extracted_fields.insert(fidx, jval);
                    }
                    Some(&ival) if ival != jval => {
                        i.extracted_fields.insert(fidx, None);
                    }
                    _ => {}
                }
            }
            if i.descriptor != j.descriptor {
                i.descriptor = None;
            }
            if i.owner != j.owner {
                self.err("incompatible borrow owners at join");
            }
            if i.masks != j.masks {
                self.err("incompatible mask evidence at join");
            }
        }
        *old != before
    }
    fn run(&mut self) {
        let mut entry = State {
            vals: BTreeMap::new(),
            prompts: vec![],
            prompt_handlers: BTreeMap::new(),
            prompt_occupied: BTreeMap::new(),
            prompt_ev_frames: BTreeMap::new(),
            finalizers: vec![],
            finalizer_ev_frames: BTreeMap::new(),
            abort_nonmatch: Set::new(),
            status: StatusPath::Ok,
            clause_prompt_taken: false,
            after_run_finally: None,
        };
        if let Some(cp) = self.clause_prompt {
            entry.prompt_occupied.insert(cp, true);
        }
        for (i, v) in self.fun.blocks[self.fun.entry.index()]
            .params
            .iter()
            .enumerate()
        {
            let mut info = if self.sig.unique_params.contains(&i) {
                if self.has_immortal_tags(self.val(*v).rep) {
                    Info::deep_unique_only(*v)
                } else {
                    Info::unique(*v)
                }
            } else {
                Info::unknown()
            };
            if i == 0 && !self.clause_labels.is_empty() && self.val(*v).rep == Rep::Evidence {
                info.from_clause_ev = true;
            }
            self.insert(&mut entry, *v, info);
        }
        let mut states = vec![None; self.fun.blocks.len()];
        states[self.fun.entry.index()] = Some(entry);
        let mut q = VecDeque::from([self.fun.entry]);
        while let Some(b) = q.pop_front() {
            let mut state = states[b.index()].as_ref().unwrap().clone();
            let block = &self.fun.blocks[b.index()];
            for (i, (out, op, _)) in block.insts.iter().enumerate() {
                let live = self.live_after[b.index()][i].clone();
                self.instruction(&mut state, out, op, &live);
                state.vals.retain(|v, _| {
                    self.val(*v).mode == Mode::Owned
                        || live.contains(v)
                        || state.prompts.contains(v)
                        || self.clause_prompt == Some(*v)
                });
            }
            for (dst, next) in self.term(state, &block.end.0, block.cold) {
                if let Some(old) = &mut states[dst.index()] {
                    if self.merge(old, next) {
                        q.push_back(dst);
                    }
                } else {
                    states[dst.index()] = Some(next);
                    q.push_back(dst);
                }
            }
        }
    }
}
/// What checking one function found.
struct FunReport {
    errors: Vec<String>,
    /// Some error is a uniqueness postcondition that does not hold.
    unique_result_unproved: bool,
}

impl From<Vec<String>> for FunReport {
    fn from(errors: Vec<String>) -> FunReport {
        FunReport { errors, unique_result_unproved: false }
    }
}

fn verify_fun(
    l: &Lir,
    sym: &Sym,
    f: &Fun,
    immortal_tags: &BTreeMap<Layout, Set<u16>>,
) -> FunReport {
    let mut errors = vec![];
    let Some(sig) = l.sigs.get(f.sig.index()) else {
        return vec![format!("{sym:?}: invalid signature")].into();
    };
    let n = f.blocks.len();
    if f.entry.index() >= n {
        return vec!["invalid entry block".into()].into();
    }
    if f.vals.iter().any(|v| !valid_val(l, *v)) {
        errors.push("invalid SSA Val representation/mode".into());
    }
    let mut defs = vec![None; f.vals.len()];
    let mut preds = vec![Set::new(); n];
    let mut successors = vec![vec![]; n];
    for (i, b) in f.blocks.iter().enumerate() {
        for (v, pos) in b.params.iter().map(|v| (v, 0)).chain(
            b.insts
                .iter()
                .enumerate()
                .flat_map(|(i, (vs, _, _))| vs.iter().map(move |v| (v, i + 1))),
        ) {
            match defs.get_mut(v.index()) {
                Some(d) if d.is_none() => *d = Some((id(i), pos)),
                _ => errors.push(format!("invalid/duplicate SSA definition {v:?}")),
            }
        }
        for e in edges(&b.end.0) {
            if e.0.index() >= n {
                errors.push("invalid edge destination".into());
            } else {
                preds[e.0.index()].insert(id(i));
                successors[i].push(e.0);
            }
        }
        if let Term::Invoke {
            suspend: Some(s), ..
        } = &b.end.0
        {
            if s.resume_at.index() >= n || s.live_across.iter().any(|v| v.index() >= f.vals.len()) {
                errors.push("invalid suspend metadata index".into());
            }
        }
    }
    if defs.iter().any(Option::is_none) {
        errors.push("undefined SSA arena value".into());
    }
    if !preds[f.entry.index()].is_empty() {
        errors.push("entry must have no predecessors".into());
    }
    if !errors.is_empty() {
        return errors.into();
    }
    let mut reachable = Set::new();
    let mut queue = vec![f.entry];
    while let Some(b) = queue.pop() {
        if reachable.insert(b) {
            queue.extend(&successors[b.index()]);
        }
    }
    if reachable.len() != n {
        return vec!["unreachable block".into()].into();
    }
    // Exact immediate dominators (Cooper, Harvey & Kennedy's iterative
    // algorithm over reverse postorder): near-linear, where intersecting
    // dominator sets was cubic on functions with thousands of blocks.
    let mut order: Vec<usize> = Vec::with_capacity(n);
    {
        let mut visited = vec![false; n];
        let mut stack: Vec<(usize, usize)> = vec![(f.entry.index(), 0)];
        visited[f.entry.index()] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            if let Some(s) = successors[b].get(k) {
                top.1 += 1;
                let s = s.index();
                if !visited[s] {
                    visited[s] = true;
                    stack.push((s, 0));
                }
            } else {
                order.push(b);
                stack.pop();
            }
        }
        order.reverse();
    }
    let mut rpo_num = vec![usize::MAX; n];
    for (k, b) in order.iter().enumerate() {
        rpo_num[*b] = k;
    }
    let mut idom: Vec<Option<usize>> = vec![None; n];
    idom[f.entry.index()] = Some(f.entry.index());
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().skip(1) {
            let mut new: Option<usize> = None;
            for p in &preds[b] {
                let p = p.index();
                if idom[p].is_none() {
                    continue;
                }
                new = Some(match new {
                    None => p,
                    Some(mut x) => {
                        let mut y = p;
                        while x != y {
                            while rpo_num[x] > rpo_num[y] {
                                x = idom[x].expect("processed block has an idom");
                            }
                            while rpo_num[y] > rpo_num[x] {
                                y = idom[y].expect("processed block has an idom");
                            }
                        }
                        x
                    }
                });
            }
            if new.is_some() && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    // Pre/post numbering of the dominator tree: `a` dominates `b` exactly
    // when `b`'s interval nests in `a`'s (constant time per query, where
    // walking up a long chain of immediate dominators was quadratic).
    let mut children: Vec<Vec<usize>> = vec![vec![]; n];
    for i in 0..n {
        if id(i) != f.entry {
            if let Some(p) = idom[i] {
                children[p].push(i);
            }
        }
    }
    let (mut pre, mut post) = (vec![usize::MAX; n], vec![0usize; n]);
    {
        let mut clock = 0usize;
        let mut stack: Vec<(usize, usize)> = vec![(f.entry.index(), 0)];
        pre[f.entry.index()] = clock;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            if let Some(&c) = children[b].get(k) {
                top.1 += 1;
                clock += 1;
                pre[c] = clock;
                stack.push((c, 0));
            } else {
                clock += 1;
                post[b] = clock;
                stack.pop();
            }
        }
    }
    let dominates = |a: B, b: B| {
        let (a, b) = (a.index(), b.index());
        pre[a] != usize::MAX && pre[b] != usize::MAX && pre[a] <= pre[b] && post[b] <= post[a]
    };
    for (i, b) in f.blocks.iter().enumerate() {
        for (v, pos) in b
            .insts
            .iter()
            .enumerate()
            .flat_map(|(i, (_, o, _))| op_uses(o).into_iter().map(move |v| (v, i + 1)))
            .chain(
                term_uses(&b.end.0)
                    .into_iter()
                    .map(|v| (v, b.insts.len() + 1)),
            )
        {
            match defs.get(v.index()).and_then(|d| *d) {
                Some((db, dp))
                    if if db == id(i) {
                        dp < pos
                    } else {
                        dominates(db, id(i))
                    } => {}
                _ => errors.push(format!("non-dominated/undefined use {v:?} in block {i}")),
            }
        }
    }
    let entry = &f.blocks[f.entry.index()];
    if entry.params.len() != sig.params.len()
        || entry
            .params
            .iter()
            .zip(&sig.params)
            .any(|(v, w)| f.vals[v.index()] != *w)
    {
        errors.push("entry signature mismatch".into());
    }
    if !errors.is_empty() {
        return errors.into();
    }
    // Backwards liveness (all edge operands are simultaneous uses, block parameters definitions).
    let mut live_in = vec![Set::new(); n];
    let mut live_after = vec![vec![]; n];
    loop {
        // In-place (Gauss-Seidel) updates: a few passes, not one per block of a chain.
        let mut changed = false;
        for (i, b) in f.blocks.iter().enumerate().rev() {
            let mut live = Set::new();
            for dst in &successors[i] {
                live.extend(&live_in[dst.index()]);
            }
            live.extend(term_uses(&b.end.0));
            let mut after = vec![Set::new(); b.insts.len()];
            for (j, (out, op, _)) in b.insts.iter().enumerate().rev() {
                after[j] = live.clone();
                for v in out {
                    live.remove(v);
                }
                live.extend(op_uses(op));
            }
            for p in &b.params {
                live.remove(p);
            }
            if live_in[i] != live {
                live_in[i] = live;
                changed = true;
            }
            live_after[i] = after;
        }
        if !changed {
            break;
        }
    }
    let clause_prompt = if sig.params.get(1) == Some(&Val::copy(Rep::Prompt)) {
        f.blocks[f.entry.index()].params.get(1).copied()
    } else {
        None
    };
    let clause_labels: Set<Label> = l
        .handlers
        .iter()
        .filter(|h| h.clauses.contains(sym))
        .map(|h| h.label.clone())
        .collect();
    let clause_has_prompt_take = f.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|(_, op, _)| matches!(op, Op::PromptTake(_, _)))
    });
    // A conditional postcondition is proved by a second pass that assumes
    // its arguments are deeply unique owners (exactly what a caller meeting
    // it provides) and demands a deeply unique result. Extra uniqueness only
    // makes the other checks easier, so this pass can only add the
    // postcondition's own failures; the first pass covers every input.
    let conditional = (!sig.unique_result_from.is_empty()).then(|| Signature {
        unique_params: sig.unique_params.union(&sig.unique_result_from).copied().collect(),
        unique_result: true,
        unique_result_from: Set::new(),
        ..sig.clone()
    });
    let second = conditional.as_ref().map(|c| (c, live_in.clone(), live_after.clone(), clause_labels.clone()));
    let mut flow = Flow {
        lir: l,
        fun: f,
        sig,
        errors,
        live_in,
        live_after,
        immortal_tags: immortal_tags.clone(),
        clause_prompt,
        clause_labels,
        clause_has_prompt_take,
        arming_finalizer: false,
        unique_result_unproved: false,
    };
    flow.run();
    if let (true, Some((c, live_in, live_after, clause_labels))) = (flow.errors.is_empty(), second) {
        let mut cond = Flow {
            lir: l,
            fun: f,
            sig: c,
            errors: vec![],
            live_in,
            live_after,
            immortal_tags: immortal_tags.clone(),
            clause_prompt,
            clause_labels,
            clause_has_prompt_take,
            arming_finalizer: false,
            unique_result_unproved: false,
        };
        cond.run();
        flow.unique_result_unproved |= cond.unique_result_unproved;
        flow.errors.extend(cond.errors.into_iter().map(|e| format!("conditional unique_result: {e}")));
    }
    FunReport {
        errors: flow.errors.into_iter().map(|e| format!("{sym:?}: {e}")).collect(),
        unique_result_unproved: flow.unique_result_unproved,
    }
}
/// Nullary constructors are statically allocated (immortal), so returning
/// one never breaks a uniqueness postcondition.
fn immortal_tags_of(l: &Lir) -> BTreeMap<Layout, Set<u16>> {
    let mut immortal_tags: BTreeMap<Layout, Set<u16>> = BTreeMap::new();
    for f in l.funcs.values() {
        for b in &f.blocks {
            for (_, op, _) in &b.insts {
                if let Op::AllocTag(k, tag, fields) = op {
                    if fields.is_empty() {
                        immortal_tags.entry(*k).or_default().insert(*tag);
                    }
                }
            }
        }
    }
    immortal_tags
}

/// Withhold every *inferred* uniqueness postcondition (`unique_result` or
/// `unique_result_from` on a function in `inferred`) that this verifier
/// cannot prove, until none is left. Clearing one can only weaken its
/// callers' proofs, never strengthen another's, so the loop removes exactly
/// the postconditions that do not hold together. Contract-declared
/// postconditions are never touched: a failure there stays an error.
pub(crate) fn withhold_unprovable_unique_results(l: &mut Lir, inferred: &Set<Sym>) {
    let immortal_tags = immortal_tags_of(l);
    loop {
        let failing: Vec<Sig> = inferred
            .iter()
            .filter_map(|s| l.funcs.get(s).map(|f| (s, f)))
            .filter(|(_, f)| {
                l.sigs
                    .get(f.sig.index())
                    .is_some_and(|sig| sig.unique_result || !sig.unique_result_from.is_empty())
            })
            .filter(|(s, f)| verify_fun(l, s, f, &immortal_tags).unique_result_unproved)
            .map(|(_, f)| f.sig)
            .collect();
        if failing.is_empty() {
            return;
        }
        for sig in failing {
            let sig = &mut l.sigs[sig.index()];
            sig.unique_result = false;
            sig.unique_result_from.clear();
        }
    }
}

pub fn verify_lir(l: &Lir) -> Result<(), Vec<String>> {
    let mut errors = validate_layouts(l);
    if l.version != 1 {
        errors.push("unsupported LIR version".into());
    }
    let mut clause_syms: Set<&Sym> = Set::new();
    for h in &l.handlers {
        for c in &h.clauses {
            clause_syms.insert(c);
        }
    }
    // A finalizer armed with its handler's evidence and prompt takes them
    // like a clause does (`ArmFinally` checks the prompt is its own).
    for f in l.funcs.values() {
        for b in &f.blocks {
            for (_, op, _) in &b.insts {
                if let Op::ArmFinally(_, s, _) = op {
                    clause_syms.insert(s);
                }
            }
        }
    }
    let mut clause_sigs: Set<Sig> = Set::new();
    let mut non_clause_sigs: Set<Sig> = Set::new();
    for (s, f) in &l.funcs {
        if clause_syms.contains(s) {
            clause_sigs.insert(f.sig);
        } else {
            non_clause_sigs.insert(f.sig);
        }
    }
    for &esig in l.externs.values() {
        non_clause_sigs.insert(esig);
    }
    for (i, s) in l.sigs.iter().enumerate() {
        let sid = Sig(i as u32);
        let allow_clause_prompt = clause_sigs.contains(&sid) && !non_clause_sigs.contains(&sid);
        if !sig_valid(l, s, allow_clause_prompt) {
            errors.push(format!("invalid signature {i}"));
        }
    }
    let mut label_scoping: BTreeMap<&Label, bool> = BTreeMap::new();
    for (i, h) in l.handlers.iter().enumerate() {
        if let Some(&prev) = label_scoping.get(&h.label) {
            if prev != h.scoped_instance {
                errors.push(format!("conflicting scoped_instance for handler {i} label"));
            }
        } else {
            label_scoping.insert(&h.label, h.scoped_instance);
        }
        if let Some(st) = h.state {
            if !abi_val(l, st)
                || st.mode == Mode::Borrowed
                || st.rep == Rep::Evidence
            {
                errors.push(format!("invalid handler state {i}"));
            }
        }
        if h.clauses.len() > i32::MAX as usize {
            errors.push(format!("handler {i} clause count exceeds INT32_MAX"));
        }
        if h.clauses.iter().any(|c| !l.funcs.contains_key(c)) {
            errors.push(format!("unknown handler clause in handler {i}"));
        }
    }
    for (s, i) in &l.externs {
        if i.index() >= l.sigs.len()
            || l.funcs.contains_key(s)
            || l.sigs.get(i.index()).is_some_and(|sig| sig.unique_result || !sig.unique_result_from.is_empty())
        {
            errors.push("invalid extern signature/identity".into());
        }
    }
    for (gi, g) in l.globals.iter().enumerate() {
        let init_ok = l.funcs.get(&g.init).and_then(|f| l.sigs.get(f.sig.index())).is_some_and(|sig| {
            sig.params.is_empty() && sig.status == Status::NORMAL && sig.result == g.val
        });
        // v0.6-rc2 (Fable H9): a Pod global (`let pair = (1, 2)`, a
        // scalar struct) is stored boxed in its `KtValue` slot like any
        // other marshalable value (`kt_box_pod_N` on write; a read copies the
        // payload out and releases the box), so only a Pod that cannot be
        // boxed (align > 64, refused by `kt_value_marshalable`) is invalid.
        if !init_ok
            || !storage_val(l, g.val)
            || !kt_value_marshalable(l, g.val.rep)
        {
            errors.push(format!("invalid global {gi}"));
        }
    }
    for (label, ops) in &l.host_effects {
        if ops.len() > i32::MAX as usize {
            errors.push(format!("host effect table for {label:?} too large"));
        }
        for op in ops.iter().flatten() {
            if rt_op_sig(l, *op).is_none() {
                errors.push(format!("ill-formed host effect op {op:?}"));
            }
        }
    }
    // Handler captures: one representation list per handler, and every read
    // names a stored slot of the same representation.
    let mut cap_reps: BTreeMap<HandlerId, Vec<Rep>> = BTreeMap::new();
    for f in l.funcs.values() {
        for b in &f.blocks {
            for (_, op, _) in &b.insts {
                if let Op::StorePromptCaps(h, _, caps) = op {
                    let reps: Vec<Rep> = caps.iter().map(|c| f.vals.get(c.index()).map_or(Rep::Unit, |v| v.rep)).collect();
                    if h.index() >= l.handlers.len() || cap_reps.insert(*h, reps.clone()).is_some_and(|p| p != reps) {
                        errors.push(format!("inconsistent captures for handler {h:?}"));
                    }
                }
            }
        }
    }
    for f in l.funcs.values() {
        for b in &f.blocks {
            for (outs, op, _) in &b.insts {
                if let Op::PromptCap(h, _, idx) = op {
                    let rep = outs.first().and_then(|o| f.vals.get(o.index())).map(|v| v.rep);
                    let stored = cap_reps.get(h).and_then(|rs| rs.get(*idx as usize)).copied();
                    if rep.is_none() || rep != stored {
                        errors.push(format!("PromptCap {idx} of handler {h:?} does not match its stored capture"));
                    }
                }
            }
        }
    }
    // Every closure thunk is bound to exactly one env layout, and every env layout
    // to exactly one thunk, so descriptor dispatch is unambiguous.
    let mut thunk_env: BTreeMap<&Sym, Layout> = BTreeMap::new();
    let mut env_thunk: BTreeMap<Layout, &Sym> = BTreeMap::new();
    for f in l.funcs.values() {
        for b in &f.blocks {
            for (_, op, _) in &b.insts {
                if let Op::MakeClosure { env, code, .. } = op {
                    if thunk_env.insert(code, *env).is_some_and(|e| e != *env)
                        || env_thunk.insert(*env, code).is_some_and(|c| c != code)
                    {
                        errors.push(format!(
                            "closure thunk {code:?} / env layout {env:?} binding is not one-to-one"
                        ));
                    }
                }
            }
        }
    }
    let immortal_tags = immortal_tags_of(l);
    if errors.is_empty() {
        for (s, f) in &l.funcs {
            errors.extend(verify_fun(l, s, f, &immortal_tags).errors);
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}
/// A closure thunk `code` for uniform closure signature `csig` and env layout
/// `env` must have signature `(Borrowed Ref(env), csig.params...) -> csig.result`
/// with a status no larger than `csig`'s.
fn closure_code_ok(l: &Lir, csig: Sig, env: Layout, code: &Sym) -> Result<(), String> {
    let (Some(cs), Some(f)) = (l.sigs.get(csig.index()), l.funcs.get(code)) else {
        return Err(format!("MakeClosure unknown thunk {code:?} or signature {csig:?}"));
    };
    let Some(ts) = l.sigs.get(f.sig.index()) else {
        return Err("MakeClosure thunk has invalid signature".into());
    };
    let ok = ts.params.len() == cs.params.len() + 1
        && ts.params[0] == Val::borrowed(Rep::Ref(env))
        && ts.params[1..] == cs.params[..]
        && ts.result == cs.result
        && (!ts.status.abort || cs.status.abort)
        && (!ts.status.suspend || cs.status.suspend)
        && (!cs.fbip || ts.fbip)
        && ts.unique_params.is_empty();
    if ok {
        Ok(())
    } else {
        Err(format!("MakeClosure thunk {code:?} signature disagrees with closure signature {csig:?}"))
    }
}
fn target_suspends(l: &Lir, t: &Target) -> bool {
    match t {
        Target::Direct(s) => l
            .funcs
            .get(s)
            .and_then(|f| l.sigs.get(f.sig.index()))
            .is_some_and(|sig| sig.status.suspend),
        Target::Extern(s) => l
            .externs
            .get(s)
            .and_then(|sig_id| l.sigs.get(sig_id.index()))
            .is_some_and(|sig| sig.status.suspend),
        Target::Prim(p) => primitive(*p).is_some_and(|p| p.sig.status.suspend),
        Target::Closure(_, sig_id) => l
            .sigs
            .get(sig_id.index())
            .is_some_and(|sig| sig.status.suspend),
    }
}
fn clause_op_signature(
    l: &Lir,
    h: &HandlerDesc,
    op_idx: u32,
) -> Result<(Vec<Val>, Val), String> {
    let Some(sym) = h.clauses.get(op_idx as usize) else {
        return Err(format!(
            "Perform op_idx {op_idx} out of range (handler has {} clauses)",
            h.clauses.len()
        ));
    };
    let Some(fun) = l.funcs.get(sym) else {
        return Err(format!("unknown handler clause {sym:?}"));
    };
    let Some(sig) = l.sigs.get(fun.sig.index()) else {
        return Err(format!("invalid signature for handler clause {sym:?}"));
    };
    if sig.params.first() != Some(&Val::copy(Rep::Evidence)) {
        return Err(format!(
            "handler clause {sym:?} must take Evidence as param 0"
        ));
    }
    let arg_start = if sig.params.get(1) == Some(&Val::copy(Rep::Prompt)) {
        2
    } else if h.state.is_some() {
        if sig.params.len() < 2 {
            return Err(format!(
                "stateful handler clause {sym:?} missing state param 1"
            ));
        }
        2
    } else {
        1
    };
    Ok((sig.params[arg_start..].to_vec(), sig.result))
}
fn kt_value_marshalable(l: &Lir, rep: Rep) -> bool {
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
        Rep::Ref(_) => rt_refcounted(l, rep),
        Rep::Pod(k) => l.layouts.get(k.index()).is_some_and(|d| d.align <= 64),
        Rep::Evidence | Rep::Prompt | Rep::Token(_) => false,
    }
}
/// v0.2b's emission gate differs from structural verification of reserved frame metadata.
/// Also verifies the exact native `KtClause` marshaling/ownership ABI for every `HandlerDesc`.
pub fn verify_lir_for_emission(l: &Lir) -> Result<(), Vec<String>> {
    verify_lir(l)?;
    let has_suspend = l.funcs.values().any(|f| {
        f.blocks.iter().any(|b| match &b.end.0 {
            Term::Invoke {
                suspend: Some(_), ..
            } => true,
            Term::TailCall(t, _) => target_suspends(l, t),
            _ => false,
        })
    });
    if has_suspend {
        return Err(vec!["E_NATIVE_UNSUPPORTED: general suspension".into()]);
    }
    let mut errors = Vec::new();
    for (hid, h) in l.handlers.iter().enumerate() {
        if let Some(st) = h.state {
            if !kt_value_marshalable(l, st.rep) {
                errors.push(format!(
                    "handler {hid} state {st:?} cannot be marshaled into KtValue"
                ));
            }
        }
        for (ci, sym) in h.clauses.iter().enumerate() {
            let fun = &l.funcs[sym];
            let sig = &l.sigs[fun.sig.index()];
            if !sig.unique_params.is_empty() {
                errors.push(format!(
                    "handler {hid} clause {ci} ({sym:?}) cannot require unique_params"
                ));
            }
            if sig.status.suspend {
                errors.push(format!(
                    "E_NATIVE_UNSUPPORTED: handler {hid} clause {ci} ({sym:?}) suspends"
                ));
            }
            if sig.params.first() != Some(&Val::copy(Rep::Evidence)) {
                errors.push(format!(
                    "handler {hid} clause {ci} ({sym:?}) must take Evidence as param 0"
                ));
                continue;
            }
            let arg_start = if sig.params.get(1) == Some(&Val::copy(Rep::Prompt)) {
                2
            } else if let Some(st) = h.state {
                match sig.params.get(1).copied() {
                    Some(p1)
                        if p1 == st
                            || (st.mode == Mode::Owned && p1 == Val::borrowed(st.rep)) =>
                    {
                        2
                    }
                    other => {
                        errors.push(format!(
                            "handler {hid} clause {ci} ({sym:?}) param 1 {other:?} does not match handler state {st:?}"
                        ));
                        continue;
                    }
                }
            } else {
                1
            };
            for (pi, p) in sig.params.iter().enumerate().skip(arg_start) {
                if !kt_value_marshalable(l, p.rep) {
                    errors.push(format!(
                        "handler {hid} clause {ci} ({sym:?}) param {pi} ({p:?}) is not KtValue-marshalable"
                    ));
                }
            }
            if !kt_value_marshalable(l, sig.result.rep) {
                errors.push(format!(
                    "handler {hid} clause {ci} ({sym:?}) result ({:?}) is not KtValue-marshalable",
                    sig.result
                ));
            }
        }
    }
    // Verify cross-handler op signature consistency for every EffectLabel with clauses.
    let mut label_op_sigs: BTreeMap<&Label, Vec<(Vec<Rep>, Val)>> = BTreeMap::new();
    for (hid, h) in l.handlers.iter().enumerate() {
        if h.clauses.is_empty() {
            continue;
        }
        let mut ops = Vec::with_capacity(h.clauses.len());
        let mut ok = true;
        for ci in 0..h.clauses.len() {
            match clause_op_signature(l, h, ci as u32) {
                Ok((ps, res)) => ops.push((ps.into_iter().map(|v| v.rep).collect(), res)),
                Err(msg) => {
                    errors.push(format!("handler {hid}: {msg}"));
                    ok = false;
                }
            }
        }
        if ok {
            if let Some(prev) = label_op_sigs.get(&h.label) {
                if prev != &ops {
                    errors.push(format!(
                        "handler {hid} clause signatures disagree with another handler for the same label"
                    ));
                }
            } else {
                label_op_sigs.insert(&h.label, ops);
            }
        }
    }
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::{DefPath, SpanId};

    fn sym(name: &str) -> Sym {
        Sym(
            "test@1".into(),
            vec!["Core".into()],
            DefPath {
                namespace: "value".into(),
                path: vec![name.into()],
                disambiguator: 0,
            },
        )
    }

    fn inst(out: &[u32], op: Op) -> (Vec<V>, Op, SpanId) {
        (out.iter().copied().map(V).collect(), op, SpanId(0))
    }

    fn block(params: &[u32], insts: Vec<(Vec<V>, Op, SpanId)>, term: Term) -> Block {
        Block {
            params: params.iter().copied().map(V).collect(),
            insts,
            end: (term, SpanId(0)),
            cold: false,
        }
    }

    #[test]
    fn a_contraction_on_one_scoped_instance_does_not_cancel_a_mask_on_another() {
        let p = Val::copy(Rep::Prompt);
        let ev = Val::copy(Rep::Evidence);
        let u = Val::copy(Rep::Unit);
        let skolem_lbl = Label {
            effect: sym("ScopedE"),
            args: vec![],
        };
        let mk_lir = |insts: Vec<(Vec<V>, Op, SpanId)>, vals: Vec<Val>, ret_v: u32| -> Lir {
            let mut l = Lir {
                sigs: vec![Signature::normal(vec![], u)],
                handlers: vec![HandlerDesc {
                    label: skolem_lbl.clone(),
                    scoped_instance: true,
                    clauses: vec![],
                    state: None,
                }],
                ..Lir::default()
            };
            l.funcs.insert(
                sym("main"),
                Fun {
                    sig: Sig(0),
                    entry: B(0),
                    vals,
                    blocks: vec![block(&[], insts, Term::Return(V(ret_v)))],
                },
            );
            l
        };

        // 1. contraction (`Reindex`) on a scoped label WITHOUT an active scoped prompt MUST still fail!
        let l_no_prompt = mk_lir(
            vec![
                inst(&[0], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                inst(&[1], Op::Reindex(V(0), skolem_lbl.clone(), vec![0], 0)),
                inst(&[2], Op::Const(Literal::Unit)),
            ],
            vec![ev, ev, u],
            2,
        );
        let err = verify_lir(&l_no_prompt)
            .expect_err("scoped contraction without active scoped prompt MUST fail");
        assert!(
            err.iter()
                .any(|e| e.contains("lacks active scoped prompt")),
            "expected scoped prompt error, got: {err:?}"
        );

        // 2. A contraction outside a mask on nested scoped prompts SUCCEEDS!
        //    Push P0, Contract(P0), Mask(P0), Push P1, Contract(P1), Mask(P1), Pop P1, Pop P0.
        let l_dup_outside_mask = mk_lir(
            vec![
                inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                inst(
                    &[],
                    Op::PushPrompt {
                        prompt: V(0),
                        handler: HandlerId(0),
                        outer_evidence: V(2),
                        state: None,
                    },
                ),
                inst(&[3], Op::Reindex(V(2), skolem_lbl.clone(), vec![0], 0)),
                inst(&[4], Op::Mask(V(3), skolem_lbl.clone())),
                inst(
                    &[],
                    Op::PushPrompt {
                        prompt: V(1),
                        handler: HandlerId(0),
                        outer_evidence: V(4),
                        state: None,
                    },
                ),
                inst(&[5], Op::Reindex(V(4), skolem_lbl.clone(), vec![0], 0)),
                inst(&[6], Op::Mask(V(5), skolem_lbl.clone())),
                inst(&[], Op::PopPrompt(V(1))),
                inst(&[], Op::PopPrompt(V(0))),
                inst(&[7], Op::Const(Literal::Unit)),
            ],
            vec![p, p, ev, ev, ev, ev, ev, u],
            7,
        );
        assert_eq!(verify_lir(&l_dup_outside_mask), Ok(()));

        // 3. Cross-instance contraction (`Reindex`) on inner P1 does NOT cancel P0's scoped mask entry:
        //    joining `ev_p0_only` (masks={P0:+1}) with `ev_p1_contracted` (P0's mask and P1's contraction)
        //    MUST be rejected as incompatible mask evidence at CFG join!
        let mut l_cross_join = Lir {
            sigs: vec![Signature::normal(vec![Val::copy(Rep::Bool)], u)],
            handlers: vec![HandlerDesc {
                label: skolem_lbl.clone(),
                scoped_instance: true,
                clauses: vec![],
                state: None,
            }],
            ..Lir::default()
        };
        l_cross_join.funcs.insert(
            sym("main"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![Val::copy(Rep::Bool), p, p, ev, ev, ev, ev, u],
                blocks: vec![
                    block(
                        &[0],
                        vec![
                            inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                            inst(&[2], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                            inst(&[3], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                            inst(
                                &[],
                                Op::PushPrompt {
                                    prompt: V(1),
                                    handler: HandlerId(0),
                                    outer_evidence: V(3),
                                    state: None,
                                },
                            ),
                            inst(&[4], Op::Mask(V(3), skolem_lbl.clone())),
                            inst(
                                &[],
                                Op::PushPrompt {
                                    prompt: V(2),
                                    handler: HandlerId(0),
                                    outer_evidence: V(4),
                                    state: None,
                                },
                            ),
                        ],
                        Term::Branch(V(0), (B(1), vec![]), (B(2), vec![])),
                    ),
                    block(
                        &[],
                        vec![inst(&[5], Op::Reindex(V(4), skolem_lbl.clone(), vec![0], 0))],
                        Term::Jump((B(3), vec![V(5)])),
                    ),
                    block(&[], vec![], Term::Jump((B(3), vec![V(4)]))),
                    block(
                        &[6],
                        vec![
                            inst(&[], Op::PopPrompt(V(2))),
                            inst(&[], Op::PopPrompt(V(1))),
                            inst(&[7], Op::Const(Literal::Unit)),
                        ],
                        Term::Return(V(7)),
                    ),
                ],
            },
        );
        let err_join = verify_lir(&l_cross_join)
            .expect_err("incompatible scoped contraction at CFG join MUST fail");
        assert!(
            err_join
                .iter()
                .any(|e| e.contains("incompatible mask evidence at join")),
            "expected join mismatch error, got: {err_join:?}"
        );
    }

    /// Fable rc3 B1: `MaskBehind[L, k]` never lifts a perform's own (skip 0)
    /// occurrence, so it does not count as masking a clause's own label;
    /// `k = 0` must be spelled `Mask`; scoped labels still need their prompt.
    #[test]
    fn rc3_mask_behind_is_not_an_own_label_mask() {
        let lbl = Label { effect: sym("StateE"), args: vec![] };
        let ev = Val::copy(Rep::Evidence);
        let p = Val::copy(Rep::Prompt);
        let i64v = Val::copy(Rep::I64);
        let mut s_cl_ab = Signature::normal(vec![ev, p], i64v);
        s_cl_ab.status = Status::ABORT;
        let clause_lir = |mask: Op| -> Lir {
            let cl = Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![ev, p, i64v, ev],
                blocks: vec![
                    block(
                        &[0, 1],
                        vec![inst(&[3], mask)],
                        Term::Perform {
                            evidence: V(3),
                            label: lbl.clone(),
                            key: None,
                            op_idx: 0,
                            args: vec![],
                            result: i64v,
                            ok: (B(1), vec![]),
                            abort: (B(2), vec![]),
                        },
                    ),
                    block(&[2], vec![], Term::Return(V(2))),
                    block(&[], vec![], Term::Propagate),
                ],
            };
            let mut l = Lir {
                sigs: vec![s_cl_ab.clone()],
                handlers: vec![HandlerDesc { label: lbl.clone(), scoped_instance: false, clauses: vec![sym("clause")], state: None }],
                ..Lir::default()
            };
            l.funcs.insert(sym("clause"), cl);
            l
        };
        let reenters = |r: Result<(), Vec<String>>| r.err().is_some_and(|e| e.iter().any(|m| m.contains("re-enters active prompt")));
        assert!(!reenters(verify_lir(&clause_lir(Op::Mask(V(0), lbl.clone())))), "a plain Mask lifts the clause's own perform");
        assert!(reenters(verify_lir(&clause_lir(Op::MaskBehind(V(0), lbl.clone(), 1)))), "MaskBehind[L, 1] must not count as masking the own label");
        let e = verify_lir(&clause_lir(Op::MaskBehind(V(0), lbl.clone(), 0))).expect_err("MaskBehind with behind 0 MUST fail");
        assert!(e.iter().any(|m| m.contains("behind 0")), "{e:?}");

        // A scoped MaskBehind without an active scoped prompt is rejected like a scoped Mask.
        let skolem_lbl = Label { effect: sym("ScopedE"), args: vec![] };
        let u = Val::copy(Rep::Unit);
        let mut l = Lir {
            sigs: vec![Signature::normal(vec![], u)],
            handlers: vec![HandlerDesc { label: skolem_lbl.clone(), scoped_instance: true, clauses: vec![], state: None }],
            ..Lir::default()
        };
        l.funcs.insert(
            sym("main"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![ev, ev, u],
                blocks: vec![block(
                    &[],
                    vec![
                        inst(&[0], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(&[1], Op::MaskBehind(V(0), skolem_lbl.clone(), 1)),
                        inst(&[2], Op::Const(Literal::Unit)),
                    ],
                    Term::Return(V(2)),
                )],
            },
        );
        let e = verify_lir(&l).expect_err("scoped MaskBehind without active scoped prompt MUST fail");
        assert!(e.iter().any(|m| m.contains("lacks active scoped prompt")), "{e:?}");
    }

    #[test]
    fn fable_high2_verify_lir_perform_op_idx_arity_and_types() {
        let lbl = Label {
            effect: sym("Eff"),
            args: vec![],
        };
        let ev = Val::copy(Rep::Evidence);
        let p = Val::copy(Rep::Prompt);
        let i64v = Val::copy(Rep::I64);
        let f64v = Val::copy(Rep::F64);

        let mut s_main_ab = Signature::normal(vec![ev], i64v);
        s_main_ab.status = Status::ABORT;
        let s_clause = Signature::normal(vec![ev, p, i64v], i64v);

        let clause_fun = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![ev, p, i64v],
            blocks: vec![block(&[0, 1, 2], vec![], Term::Return(V(2)))],
        };

        let make_perform_lir = |op_idx: u32, args: Vec<V>, extra_vals: Vec<Val>, res: Val| {
            let mut vals = vec![ev, res];
            vals.extend(extra_vals);
            let mut insts = vec![];
            for vi in 2..vals.len() {
                let lit = match vals[vi].rep {
                    Rep::I64 => Literal::I64(7),
                    Rep::F64 => Literal::F64(1.5f64.to_bits()),
                    _ => Literal::Unit,
                };
                insts.push(inst(&[vi as u32], Op::Const(lit)));
            }
            let main_fun = Fun {
                sig: Sig(0),
                entry: B(0),
                vals,
                blocks: vec![
                    block(
                        &[0],
                        insts,
                        Term::Perform {
                            evidence: V(0),
                            label: lbl.clone(),
                            key: None,
                            op_idx,
                            args,
                            result: res,
                            ok: (B(1), vec![]),
                            abort: (B(2), vec![]),
                        },
                    ),
                    block(&[1], vec![], Term::Return(V(1))),
                    block(&[], vec![], Term::Propagate),
                ],
            };
            let mut l = Lir {
                sigs: vec![s_main_ab.clone(), s_clause.clone()],
                handlers: vec![HandlerDesc {
                    label: lbl.clone(),
                    scoped_instance: false,
                    clauses: vec![sym("clause0")],
                    state: None,
                }],
                ..Lir::default()
            };
            l.funcs.insert(sym("main"), main_fun);
            l.funcs.insert(sym("clause0"), clause_fun.clone());
            l
        };

        // Control: valid op_idx=0, 1 I64 arg, I64 result -> passes verify_lir & verify_lir_for_emission!
        let l_ok = make_perform_lir(0, vec![V(2)], vec![i64v], i64v);
        assert_eq!(verify_lir(&l_ok), Ok(()));
        assert_eq!(verify_lir_for_emission(&l_ok), Ok(()));

        // probe_m1: op_idx out of range (1 >= 1 clause) -> rejected!
        let l_m1 = make_perform_lir(1, vec![V(2)], vec![i64v], i64v);
        let e_m1 = verify_lir(&l_m1).expect_err("probe_m1 must be rejected");
        assert!(e_m1.iter().any(|e| e.contains("out of range")), "{e_m1:?}");
        assert!(verify_lir_for_emission(&l_m1).is_err());

        // probe_m2 / probe_k2: fewer args (0 vs 1) -> rejected!
        let l_m2 = make_perform_lir(0, vec![], vec![], i64v);
        let e_m2 = verify_lir(&l_m2).expect_err("probe_m2 must be rejected");
        assert!(e_m2.iter().any(|e| e.contains("arity mismatch")), "{e_m2:?}");
        assert!(verify_lir_for_emission(&l_m2).is_err());

        // probe_k_more_args: more args (2 vs 1) -> rejected!
        let l_more = make_perform_lir(0, vec![V(2), V(3)], vec![i64v, i64v], i64v);
        let e_more = verify_lir(&l_more).expect_err("probe_k_more_args must be rejected");
        assert!(e_more.iter().any(|e| e.contains("arity mismatch")), "{e_more:?}");
        assert!(verify_lir_for_emission(&l_more).is_err());

        // Mismatched argument Rep (F64 vs I64) -> rejected!
        let l_bad_ty = make_perform_lir(0, vec![V(2)], vec![f64v], i64v);
        let e_ty = verify_lir(&l_bad_ty).expect_err("bad arg rep must be rejected");
        assert!(e_ty.iter().any(|e| e.contains("type mismatch")), "{e_ty:?}");
        assert!(verify_lir_for_emission(&l_bad_ty).is_err());

        // Mismatched result Rep (F64 vs I64) -> rejected!
        let mut s_main_f64 = Signature::normal(vec![ev], f64v);
        s_main_f64.status = Status::ABORT;
        let mut l_bad_res = make_perform_lir(0, vec![V(2)], vec![i64v], f64v);
        l_bad_res.sigs[0] = s_main_f64;
        let e_res = verify_lir(&l_bad_res).expect_err("bad res rep must be rejected");
        assert!(e_res.iter().any(|e| e.contains("result type mismatch")), "{e_res:?}");
        assert!(verify_lir_for_emission(&l_bad_res).is_err());
    }

    #[test]
    fn fable_medium_verify_lir_nested_unique_and_extracted_child_soundness() {
        let i64v = Val::copy(Rep::I64);
        let r_cell = Val::owned(Rep::Ref(Layout(0)));
        let b_cell = Val::borrowed(Rep::Ref(Layout(0)));
        let k_cell = Val::owned(Rep::Token(Layout(0)));
        let r_pair = Val::owned(Rep::Ref(Layout(1)));

        let cell_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![i64v, i64v],
            offsets: vec![16, 24],
            tag_slots: LayoutDef::every_slot([0], 2),
            allocation_class: 1,
        };
        let pair_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![r_cell, i64v],
            offsets: vec![16, 24],
            tag_slots: LayoutDef::every_slot([0], 2),
            allocation_class: 1,
        };

        let mut s_uniq_pair = Signature::normal(vec![r_pair], Val::copy(Rep::Unit));
        s_uniq_pair.unique_params.insert(0);
        let s_nonuniq_pair = Signature::normal(vec![r_pair], Val::copy(Rep::Unit));
        let mut s_fbip_cell = Signature::normal(vec![r_pair], r_cell);
        s_fbip_cell.fbip = true;
        s_fbip_cell.unique_params.insert(0);

        let drop_pair_fun = |sig: Sig| Fun {
            sig,
            entry: B(0),
            vals: vec![r_pair, Val::copy(Rep::Unit)],
            blocks: vec![block(
                &[0],
                vec![
                    inst(&[], Op::Drop(V(0))),
                    inst(&[1], Op::Const(Literal::Unit)),
                ],
                Term::Return(V(1)),
            )],
        };

        // probe_r1: Pack(Pair, [shared_cell, 5]) passed to unique_params: {0} MUST be rejected!
        {
            let mut l = Lir {
                layouts: vec![cell_layout.clone(), pair_layout.clone()],
                sigs: vec![
                    Signature::normal(vec![], Val::copy(Rep::Unit)),
                    s_uniq_pair.clone(),
                ],
                ..Lir::default()
            };
            l.funcs.insert(sym("take_uniq"), drop_pair_fun(Sig(1)));
            l.funcs.insert(
                sym("main"),
                Fun {
                    sig: Sig(0),
                    entry: B(0),
                    vals: vec![i64v, i64v, r_cell, r_cell, r_pair, Val::copy(Rep::Unit)],
                    blocks: vec![block(
                        &[],
                        vec![
                            inst(&[0], Op::Const(Literal::I64(10))),
                            inst(&[1], Op::Const(Literal::I64(20))),
                            inst(&[2], Op::Pack(Layout(0), vec![V(0), V(1)])),
                            inst(&[3], Op::Dup(V(2))),
                            inst(&[4], Op::Pack(Layout(1), vec![V(3), V(0)])),
                            inst(&[5], Op::Call(Target::Direct(sym("take_uniq")), vec![V(4)])),
                            inst(&[], Op::Drop(V(2))),
                        ],
                        Term::Return(V(5)),
                    )],
                },
            );
            let e = verify_lir(&l).expect_err("probe_r1 shared child must be rejected");
            assert!(e.iter().any(|m| m.contains("call requires unique owner")), "{e:?}");
        }

        // probe_r2: Extract c = Dup(Field(p, 0)) then pass p to unique_params: {0} MUST be rejected!
        {
            let mut l = Lir {
                layouts: vec![cell_layout.clone(), pair_layout.clone()],
                sigs: vec![
                    Signature::normal(vec![], Val::copy(Rep::Unit)),
                    s_uniq_pair.clone(),
                ],
                ..Lir::default()
            };
            l.funcs.insert(sym("take_uniq"), drop_pair_fun(Sig(1)));
            l.funcs.insert(
                sym("main"),
                Fun {
                    sig: Sig(0),
                    entry: B(0),
                    vals: vec![
                        i64v,
                        i64v,
                        r_cell,
                        r_pair,
                        b_cell,
                        r_cell,
                        Val::copy(Rep::Unit),
                    ],
                    blocks: vec![block(
                        &[],
                        vec![
                            inst(&[0], Op::Const(Literal::I64(10))),
                            inst(&[1], Op::Const(Literal::I64(20))),
                            inst(&[2], Op::Pack(Layout(0), vec![V(0), V(1)])),
                            inst(&[3], Op::Pack(Layout(1), vec![V(2), V(0)])),
                            inst(&[4], Op::Field(V(3), 0)),
                            inst(&[5], Op::Dup(V(4))),
                            inst(&[6], Op::Call(Target::Direct(sym("take_uniq")), vec![V(3)])),
                            inst(&[], Op::Drop(V(5))),
                        ],
                        Term::Return(V(6)),
                    )],
                },
            );
            let e = verify_lir(&l).expect_err("probe_r2 extracted child must be rejected");
            assert!(e.iter().any(|m| m.contains("call requires unique owner")), "{e:?}");
        }

        // Passing parent to non-unique consume(p) MUST NOT promote extracted child c for @fbip(0) DropReuse!
        {
            let mut s_nonuniq_fbip = s_nonuniq_pair.clone();
            s_nonuniq_fbip.fbip = true;
            let mut l = Lir {
                layouts: vec![cell_layout, pair_layout],
                sigs: vec![s_fbip_cell, s_nonuniq_fbip],
                ..Lir::default()
            };
            l.funcs.insert(sym("consume_pair"), drop_pair_fun(Sig(1)));
            l.funcs.insert(
                sym("bad_promote"),
                Fun {
                    sig: Sig(0),
                    entry: B(0),
                    vals: vec![
                        r_pair,
                        b_cell,
                        r_cell,
                        Val::copy(Rep::Unit),
                        i64v,
                        i64v,
                        k_cell,
                        r_cell,
                    ],
                    blocks: vec![block(
                        &[0],
                        vec![
                            inst(&[1], Op::Field(V(0), 0)),
                            inst(&[2], Op::Dup(V(1))),
                            inst(
                                &[3],
                                Op::Call(Target::Direct(sym("consume_pair")), vec![V(0)]),
                            ),
                            inst(&[4], Op::Field(V(2), 0)),
                            inst(&[5], Op::Field(V(2), 1)),
                            inst(&[6], Op::DropReuse(Layout(0), V(2))),
                            inst(
                                &[7],
                                Op::AllocReuse(Layout(0), V(6), 0, vec![(0, V(5)), (1, V(4))]),
                            ),
                        ],
                        Term::Return(V(7)),
                    )],
                },
            );
            let e = verify_lir(&l)
                .expect_err("extracted child must not be promoted when parent is passed to call");
            assert!(
                e.iter().any(|m| m.contains("nullable reuse token")),
                "{e:?}"
            );
        }
    }

    #[test]
    fn a_tagged_cell_sets_exactly_the_fields_of_its_tag() {
        // Tag 0 uses slot 0, tag 1 slots 0 and 1: slot 1 of a tag-0 cell
        // stays zero, but a tag-1 cell must set it.
        let i64v = Val::copy(Rep::I64);
        let r0 = Val::owned(Rep::Ref(Layout(0)));
        let k0 = Val::owned(Rep::Token(Layout(0)));
        let layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![i64v, i64v],
            offsets: vec![16, 24],
            tag_slots: BTreeMap::from([(0, vec![0]), (1, vec![0, 1])]),
            allocation_class: 1,
        };
        let check = |reuse: bool, tag: u16, kvs: Vec<(u32, V)>| {
            let fun = if reuse {
                Fun {
                    sig: Sig(0),
                    entry: B(0),
                    vals: vec![r0, i64v, i64v, k0, r0],
                    blocks: vec![block(
                        &[0],
                        vec![
                            inst(&[1], Op::Const(Literal::I64(1))),
                            inst(&[2], Op::Const(Literal::I64(2))),
                            inst(&[3], Op::DropReuse(Layout(0), V(0))),
                            inst(&[4], Op::AllocReuse(Layout(0), V(3), tag, kvs)),
                        ],
                        Term::Return(V(4)),
                    )],
                }
            } else {
                Fun {
                    sig: Sig(0),
                    entry: B(0),
                    vals: vec![r0, i64v, i64v, r0],
                    blocks: vec![block(
                        &[0],
                        vec![
                            inst(&[], Op::Drop(V(0))),
                            inst(&[1], Op::Const(Literal::I64(1))),
                            inst(&[2], Op::Const(Literal::I64(2))),
                            inst(&[3], Op::AllocTag(Layout(0), tag, kvs)),
                        ],
                        Term::Return(V(3)),
                    )],
                }
            };
            let mut l = Lir {
                layouts: vec![layout.clone()],
                sigs: vec![Signature::normal(vec![r0], r0)],
                ..Lir::default()
            };
            l.funcs.insert(sym("f"), fun);
            verify_lir(&l)
        };
        for reuse in [true, false] {
            check(reuse, 0, vec![(0, V(1))]).unwrap();
            check(reuse, 1, vec![(1, V(2)), (0, V(1))]).unwrap();
            for (tag, kvs) in [(1, vec![(0, V(1))]), (0, vec![(0, V(1)), (1, V(2))]), (1, vec![(0, V(1)), (0, V(2))])] {
                let e = check(reuse, tag, kvs).expect_err("wrong field set must be rejected");
                assert!(e.iter().any(|m| m.contains("must set exactly the fields of tag")), "{e:?}");
            }
        }
    }

    #[test]
    fn fable_probe_m3b_clause_perform_before_prompt_take_and_unmasked_self_perform() {
        let lbl = Label {
            effect: sym("StateE"),
            args: vec![],
        };
        let ev = Val::copy(Rep::Evidence);
        let p = Val::copy(Rep::Prompt);
        let i64v = Val::copy(Rep::I64);

        let mut s_cl_ab = Signature::normal(vec![ev, p], i64v);
        s_cl_ab.status = Status::ABORT;

        // 1. probe_m3b: HandlerDesc clause with PromptTake performs on own label/evidence BEFORE PromptTake!
        {
            let cl_fun = Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![ev, p, i64v, i64v, i64v],
                blocks: vec![
                    block(
                        &[0, 1],
                        vec![],
                        Term::Perform {
                            evidence: V(0),
                            label: lbl.clone(),
                            key: None,
                            op_idx: 0,
                            args: vec![],
                            result: i64v,
                            ok: (B(1), vec![]),
                            abort: (B(2), vec![]),
                        },
                    ),
                    block(
                        &[2],
                        vec![
                            inst(&[3], Op::PromptTake(HandlerId(0), V(1))),
                            inst(
                                &[4],
                                Op::PromptResume {
                                    handler: HandlerId(0),
                                    prompt: V(1),
                                    value: V(2),
                                    state: Some(V(3)),
                                },
                            ),
                        ],
                        Term::Return(V(4)),
                    ),
                    block(&[], vec![], Term::Propagate),
                ],
            };
            let mut l = Lir {
                sigs: vec![s_cl_ab.clone()],
                handlers: vec![HandlerDesc {
                    label: lbl.clone(),
                    scoped_instance: false,
                    clauses: vec![sym("clause_m3b")],
                    state: Some(i64v),
                }],
                ..Lir::default()
            };
            l.funcs.insert(sym("clause_m3b"), cl_fun);
            let e = verify_lir(&l).expect_err("probe_m3b perform before PromptTake MUST fail");
            assert!(
                e.iter().any(|m| m.contains("before PromptTake")),
                "expected before-PromptTake error, got: {e:?}"
            );
        }

        // 2. Stateless HandlerDesc clause performing on its OWN handler label without Mask -> REJECTED!
        {
            let cl_self = Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![ev, p, i64v],
                blocks: vec![
                    block(
                        &[0, 1],
                        vec![],
                        Term::Perform {
                            evidence: V(0),
                            label: lbl.clone(),
                            key: None,
                            op_idx: 0,
                            args: vec![],
                            result: i64v,
                            ok: (B(1), vec![]),
                            abort: (B(2), vec![]),
                        },
                    ),
                    block(&[2], vec![], Term::Return(V(2))),
                    block(&[], vec![], Term::Propagate),
                ],
            };
            let mut l = Lir {
                sigs: vec![s_cl_ab.clone()],
                handlers: vec![HandlerDesc {
                    label: lbl.clone(),
                    scoped_instance: false,
                    clauses: vec![sym("clause_self")],
                    state: None,
                }],
                ..Lir::default()
            };
            l.funcs.insert(sym("clause_self"), cl_self);
            let e = verify_lir(&l).expect_err("unmasked self-perform in clause MUST fail");
            assert!(
                e.iter().any(|m| m.contains("re-enters active prompt")),
                "expected re-entrant clause error, got: {e:?}"
            );
        }

        // 3. Clause performing AFTER PromptTake while prompt state slot is empty -> REJECTED!
        {
            let cl_empty = Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![ev, p, i64v, i64v, i64v],
                blocks: vec![
                    block(
                        &[0, 1],
                        vec![inst(&[2], Op::PromptTake(HandlerId(0), V(1)))],
                        Term::Perform {
                            evidence: V(0),
                            label: lbl.clone(),
                            key: None,
                            op_idx: 0,
                            args: vec![],
                            result: i64v,
                            ok: (B(1), vec![]),
                            abort: (B(2), vec![]),
                        },
                    ),
                    block(
                        &[3],
                        vec![inst(
                            &[4],
                            Op::PromptResume {
                                handler: HandlerId(0),
                                prompt: V(1),
                                value: V(3),
                                state: Some(V(2)),
                            },
                        )],
                        Term::Return(V(4)),
                    ),
                    block(&[], vec![], Term::Propagate),
                ],
            };
            let mut l = Lir {
                sigs: vec![s_cl_ab],
                handlers: vec![HandlerDesc {
                    label: lbl,
                    scoped_instance: false,
                    clauses: vec![sym("clause_empty")],
                    state: Some(i64v),
                }],
                ..Lir::default()
            };
            l.funcs.insert(sym("clause_empty"), cl_empty);
            let e = verify_lir(&l).expect_err("perform while prompt state slot empty MUST fail");
            assert!(
                e.iter()
                    .any(|m| m.contains("while prompt state slot is empty")),
                "expected empty-slot perform error, got: {e:?}"
            );
        }
    }

    #[test]
    fn withhold_unprovable_tailcall_keeps_declared_check_intact() {
        let cell = Layout(0);
        let r_cell = Val::owned(Rep::Ref(cell));
        let i64v = Val::copy(Rep::I64);
        let cell_layout = LayoutDef {
            kind: LayoutKind::Heap,
            size: 24,
            align: 8,
            fields: vec![i64v],
            offsets: vec![16],
            tag_slots: LayoutDef::every_slot([0], 1),
            allocation_class: 1,
        };
        let s_plain = Signature::normal(vec![r_cell], r_cell);
        let mut s_caller = Signature::normal(vec![r_cell], r_cell);
        s_caller.unique_result_from.insert(0);

        let callee = Fun {
            sig: Sig(0),
            entry: B(0),
            vals: vec![r_cell],
            blocks: vec![block(&[0], vec![], Term::Return(V(0)))],
        };
        let caller = Fun {
            sig: Sig(1),
            entry: B(0),
            vals: vec![r_cell],
            blocks: vec![block(&[0], vec![], Term::TailCall(Target::Direct(sym("callee")), vec![V(0)]))],
        };

        // 1. Declared (not in `inferred`): withhold does NOT strip it, and verify_lir MUST reject it.
        let mut declared = Lir {
            layouts: vec![cell_layout.clone()],
            sigs: vec![s_plain.clone(), s_caller.clone()],
            ..Lir::default()
        };
        declared.funcs.insert(sym("callee"), callee.clone());
        declared.funcs.insert(sym("caller"), caller.clone());
        withhold_unprovable_unique_results(&mut declared, &Set::new());
        let err = verify_lir(&declared).expect_err("declared unique_result_from tailcall must still fail");
        assert!(err.iter().any(|m| m.contains(NON_UNIQUE_TAILCALL)), "got: {err:?}");

        // 2. Inferred: withhold clears `caller`'s unprovable `unique_result_from`, then verify_lir passes.
        let mut inferred = Lir {
            layouts: vec![cell_layout],
            sigs: vec![s_plain, s_caller],
            ..Lir::default()
        };
        inferred.funcs.insert(sym("callee"), callee);
        inferred.funcs.insert(sym("caller"), caller);
        withhold_unprovable_unique_results(&mut inferred, &Set::from([sym("caller")]));
        assert!(inferred.sigs[1].unique_result_from.is_empty());
        assert_eq!(verify_lir(&inferred), Ok(()));
    }
}
