//! Final tail lowering, after Perceus and LIR verification. A loop backedge
//! reuses the proof at the *original call* (especially its unique arguments).
//! It is deliberately not an ordinary LIR jump to a new SSA join.
//!
//! The recognizers in tco propose sites. This pass selects mutually exclusive
//! frame, trampoline and loop bodies, then checks the replacement against the
//! source CFG before exposing an immutable plan to C emission and @tco.
//!
//! The verifier already enforces SSA, ownership, balanced prompt/finalizer
//! exits and constructor types. Here we prove the skipped suffix only forwards
//! the result, releases unrelated values and optionally installs one cell.
//! On abort, dropping that partial result plus the moved cleanup must release
//! exactly the original owners and tokens. C emission still implements the
//! NULL hole and wrapper, parallel assignment, request ABI, frame liveness,
//! prompt unwind, stack bounds and linkage. It cannot silently skip a step.

use crate::lir::*;
use crate::mir::{SpanId, Sym};
use crate::tco::{self, TrmcCons, TrmcSite};
use std::collections::{BTreeMap, BTreeSet};

type Inst = (Vec<V>, Op, SpanId);

/// Emit the original prefix, cleanup in order, optional open cell, then
/// parallel transfer to entry. No source terminator remains at this site.
pub(crate) struct Backedge {
    pub prefix: usize,
    pub cleanup: Vec<Inst>,
    pub hole: Option<TrmcCons>,
    pub jump: Edge,
}

pub(crate) struct TailPlan<'a> {
    lir: &'a Lir,
    frames: BTreeSet<Sym>,
    yielding: BTreeSet<Sym>,
    bounce: BTreeSet<Sym>,
    closures: BTreeSet<Sig>,
    loops: BTreeMap<Sym, BTreeMap<usize, Backedge>>,
}

impl<'a> TailPlan<'a> {
    /// Input has passed verify_lir_for_emission. Keep it borrowed throughout
    /// emission so a rewrite cannot be applied to a different version.
    pub fn build(lir: &'a Lir) -> Result<Self, Vec<String>> {
        let yielding = tco::yielding_funcs(&lir.funcs, &lir.layouts, &lir.handlers);
        let mut frames = BTreeSet::new();
        let mut candidates = BTreeMap::new();
        for (sym, fun) in &lir.funcs {
            if tco::needs_frames(&lir.sigs, fun, &yielding, sym) {
                frames.insert(sym.clone());
                continue;
            }
            let sites = tco::emitter_loop_sites(fun, sym, &lir.sigs, &lir.layouts);
            if !sites.is_empty() {
                candidates.insert(sym.clone(), sites);
            }
        }
        let (bounce, closures) = compute_tail_bounce(lir, &frames, &candidates);
        let mut plan = Self {
            lir,
            frames,
            yielding,
            bounce,
            closures,
            loops: BTreeMap::new(),
        };
        for (sym, sites) in candidates {
            // A required trampoline cycle takes priority over local loops.
            if !plan.bounce.contains(&sym) {
                plan.install(sym, sites)?;
            }
        }
        Ok(plan)
    }

    fn install(&mut self, sym: Sym, sites: Vec<TrmcSite>) -> Result<(), Vec<String>> {
        if self.bounce.contains(&sym) || self.frames.contains(&sym) || self.loops.contains_key(&sym) {
            return Err(vec![format!("conflicting tail plans for {sym:?}")]);
        }
        let Some(fun) = self.lir.funcs.get(&sym) else {
            return Err(vec![format!("unknown native loop body {sym:?}")]);
        };
        if sites.is_empty() || !tco::loopable_in_c(fun, &self.lir.sigs) {
            return Err(vec![format!("ineligible native loop body {sym:?}")]);
        }
        let mut steps = BTreeMap::new();
        for site in sites {
            let bi = site.block.index();
            let step = check_site(self.lir, &sym, site)
                .map_err(|why| vec![format!("invalid native loop in {sym:?} block {bi}: {why}")])?;
            if steps.insert(bi, step).is_some() {
                return Err(vec![format!("duplicate native loop in {sym:?} block {bi}")]);
            }
        }
        self.loops.insert(sym, steps);
        Ok(())
    }

    pub fn lir(&self) -> &'a Lir {
        self.lir
    }
    pub fn framed(&self, sym: &Sym) -> bool {
        self.frames.contains(sym)
    }
    /// A framed function can also have ordinary calls. Reuse the same
    /// fixed point that selected the function. Keep indirect calls and
    /// external targets conservative.
    pub fn frame_site_needed(&self, term: &Term) -> bool {
        match term {
            Term::Invoke { callee: Target::Direct(g), .. } => self.yielding.contains(g),
            Term::Invoke { .. } => true,
            Term::Perform { label, op_idx, .. } => {
                tco::clause_yields(&self.lir.handlers, &label.effect, *op_idx as usize, &self.yielding)
            }
            Term::ContClauseEnd { .. } => true,
            _ => false,
        }
    }
    pub fn bounce(&self) -> &BTreeSet<Sym> {
        &self.bounce
    }
    pub fn closures(&self) -> &BTreeSet<Sig> {
        &self.closures
    }
    pub fn loops(&self, sym: &Sym) -> Option<&BTreeMap<usize, Backedge>> {
        self.loops.get(sym)
    }
    pub fn has_hole(&self, sym: &Sym) -> bool {
        self.loops(sym)
            .is_some_and(|sites| sites.values().any(|s| s.hole.is_some()))
    }
}

/// Re-read the eliminated paths independently of the candidate recognizers.
/// An OK path may forward only its result. An abort path may forward nothing.
/// Neither may branch, loop, trap, run a finalizer or do any unaccounted work.
fn check_exit<'a>(
    fun: &'a Fun,
    mut block: &'a Block,
    mut start: usize,
    mut carry: Option<V>,
    mut visit: impl FnMut(&Inst, &mut Option<V>) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    for _ in 0..fun.blocks.len() {
        for inst in &block.insts[start..] {
            visit(inst, &mut carry)?;
        }
        match &block.end.0 {
            Term::Return(v) if carry == Some(*v) => return Ok(()),
            Term::Propagate if carry.is_none() => return Ok(()),
            Term::Jump((next, args)) if *next != fun.entry && args.as_slice() == carry.as_slice() => {
                block = &fun.blocks[next.index()];
                if block.params.len() != args.len() {
                    return Err("invalid forwarding arity");
                }
                carry = block.params.first().copied();
                start = 0;
            }
            _ => return Err("not an unchanged return or propagation"),
        }
    }
    Err("cyclic exit")
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Release {
    Drop(V),
    Token(V),
}

fn release(inst: &Inst) -> Result<Release, &'static str> {
    match inst {
        (out, Op::Drop(v), _) if out.is_empty() => Ok(Release::Drop(*v)),
        (out, Op::FreeToken(v), _) if out.is_empty() => Ok(Release::Token(*v)),
        _ => Err("non-cleanup instruction on eliminated path"),
    }
}

/// The new destination must be exactly the single owned recursive field of
/// this very allocation. Record everything a dropped prefix now releases.
fn check_hole(
    lir: &Lir,
    fun: &Fun,
    cons: &TrmcCons,
    result: V,
    releases: &mut BTreeSet<Release>,
) -> Result<(), &'static str> {
    let ret = lir.sigs[fun.sig.index()].result;
    if cons.result != result || cons.alloc.0 != [cons.cell] || ret != Val::owned(Rep::Ref(cons.layout)) {
        return Err("wrong constructor result or cell");
    }
    let mut hits = 0;
    let mut field = |i: u32, v: V| {
        if v == result {
            hits += 1;
            if i != cons.slot {
                return Err("wrong hole field");
            }
        } else if fun.vals[v.index()].mode == Mode::Owned && !releases.insert(Release::Drop(v)) {
            return Err("stored owner already released");
        }
        Ok(())
    };
    match &cons.alloc.1 {
        Op::AllocTag(l, _, fields) if *l == cons.layout => {
            for &(i, v) in fields {
                field(i, v)?;
            }
        }
        Op::AllocReuse(l, token, _, fields) if *l == cons.layout => {
            for &(i, v) in fields {
                field(i, v)?;
            }
            if !releases.insert(Release::Token(*token)) {
                return Err("reuse token already released");
            }
        }
        _ => return Err("wrong constructor layout or operation"),
    }
    let d = &lir.layouts[cons.layout.index()];
    if hits != 1 || d.kind != LayoutKind::Heap || d.fields.get(cons.slot as usize) != Some(&ret) {
        return Err("expected one owned pointer hole");
    }
    Ok(())
}

fn check_site(lir: &Lir, sym: &Sym, site: TrmcSite) -> Result<Backedge, &'static str> {
    let fun = lir.funcs.get(sym).ok_or("unknown function")?;
    let sig = &lir.sigs[fun.sig.index()];
    let block = fun.blocks.get(site.block.index()).ok_or("unknown block")?;
    if block.cold || sig.status.suspend || (site.cons.is_none() && sig.unique_params.is_empty()) {
        return Err("ineligible self loop");
    }
    let (prefix, args, result, ok, start, abort) = match site.inst {
        Some(i) => match block.insts.get(i) {
            Some((outs, Op::Call(Target::Direct(g), args), _)) if g == sym && outs.len() == 1 => {
                (i, args, outs[0], block, i + 1, None)
            }
            _ => return Err("expected direct self call"),
        },
        None => match &block.end.0 {
            Term::Invoke {
                callee: Target::Direct(g),
                args,
                ok,
                abort,
                suspend: None,
            } if g == sym && ok.1.is_empty() && abort.1.is_empty() => {
                let succ = &fun.blocks[ok.0.index()];
                let [r] = succ.params.as_slice() else {
                    return Err("invalid invoke result");
                };
                (block.insts.len(), args, *r, succ, 0, Some(&fun.blocks[abort.0.index()]))
            }
            _ => return Err("expected direct self invoke"),
        },
    };
    // Exact operand identity preserves argument order and the verifier's
    // uniqueness and loan proofs. Never carry a local stack frame.
    let entry = &fun.blocks[fun.entry.index()].params;
    if args != &site.args
        || args.iter().any(|v| match fun.vals[v.index()].rep {
            Rep::Evidence => !entry.contains(v),
            Rep::Prompt | Rep::Token(_) => true,
            _ => false,
        })
    {
        return Err("changed arguments or escaping frame");
    }
    let lends = args.iter().any(|a| fun.vals[a.index()].mode == Mode::Borrowed);
    let mut releases = BTreeSet::new();
    let mut cleanup = site.hoist.iter();
    let mut hole = site.cons.as_ref();
    check_exit(fun, ok, start, Some(result), |inst, carry| {
        if let Some(cons) = hole {
            if inst == &cons.alloc {
                if *carry != Some(result) {
                    return Err("constructor after result forwarding");
                }
                check_hole(lir, fun, cons, result, &mut releases)?;
                *carry = Some(cons.cell);
                hole = None;
                return Ok(());
            }
        }
        let action = release(inst)?;
        let v = match action {
            Release::Drop(_) if lends => return Err("drop across borrowed call"),
            Release::Drop(v) | Release::Token(v) => v,
        };
        if cleanup.next() != Some(inst) || args.contains(&v) || *carry == Some(v) || !releases.insert(action) {
            return Err("unsafe or reordered cleanup");
        }
        Ok(())
    })?;
    if hole.is_some() || cleanup.next().is_some() {
        return Err("extra allocation or cleanup");
    }
    if let Some(abort) = abort {
        check_exit(fun, abort, 0, None, |inst, _| {
            if !releases.remove(&release(inst)?) {
                return Err("unexpected abort cleanup");
            }
            Ok(())
        })?;
        if !releases.is_empty() {
            return Err("missing abort cleanup");
        }
    }
    Ok(Backedge {
        prefix,
        cleanup: site.hoist,
        hole: site.cons,
        jump: (fun.entry, site.args),
    })
}

/// Check `@tco` across each entire recursive cycle on the verified LIR.
/// Calls must have become LIR jumps, checked backedges or trampoline
/// requests. Report each violating annotation, the other member if any,
/// and a reason.
pub fn tco_violations(lir: &Lir) -> Vec<(Sym, Option<Sym>, String)> {
    if lir.tco.is_empty() {
        return Vec::new();
    }
    let plan = match TailPlan::build(lir) {
        Ok(plan) => plan,
        Err(errors) => return lir.tco.iter().map(|s| (s.clone(), None, errors.join(", "))).collect(),
    };
    let bounce = plan.bounce();
    let callees = |fun: &Fun| -> BTreeSet<Sym> {
        let mut out = BTreeSet::new();
        for b in &fun.blocks {
            for (_, op, _) in &b.insts {
                if let Op::Call(Target::Direct(g), _) = op {
                    out.insert(g.clone());
                }
            }
            match &b.end.0 {
                Term::Invoke {
                    callee: Target::Direct(g),
                    ..
                }
                | Term::TailCall(Target::Direct(g), _) => {
                    out.insert(g.clone());
                }
                _ => {}
            }
        }
        out
    };
    let graph: BTreeMap<&Sym, BTreeSet<Sym>> = lir.funcs.iter().map(|(s, f)| (s, callees(f))).collect();
    let reach = |from: &Sym| -> BTreeSet<Sym> {
        let mut seen = BTreeSet::new();
        let mut stack: Vec<Sym> = graph.get(from).map(|c| c.iter().cloned().collect()).unwrap_or_default();
        while let Some(s) = stack.pop() {
            if seen.insert(s.clone()) {
                stack.extend(graph.get(&s).into_iter().flatten().cloned());
            }
        }
        seen
    };
    // Why `m` (an `@tco` function or a member of its recursive cycle, as
    // judged by `cycle`) makes a call into the cycle that is not a loop.
    let violation = |m: &Sym, fun: &Fun, cycle: &dyn Fn(&Sym) -> bool| -> Option<&'static str> {
        let covered = |b: usize, inst: Option<usize>| {
            plan.loops(m)
                .and_then(|sites| sites.get(&b))
                .is_some_and(|step| step.prefix == inst.unwrap_or(fun.blocks[b].insts.len()))
        };
        for (bi, b) in fun.blocks.iter().enumerate() {
            for (ii, (_, op, _)) in b.insts.iter().enumerate() {
                if let Op::Call(Target::Direct(g), _) = op {
                    if cycle(g) && !covered(bi, Some(ii)) {
                        return Some("a recursive call was not compiled as a loop");
                    }
                }
            }
            match &b.end.0 {
                Term::Invoke {
                    callee: Target::Direct(g),
                    ..
                } if cycle(g) && !covered(bi, None) => {
                    return Some("a recursive call was not compiled as a loop");
                }
                // rc3 (Fable H1): a tail request needs both ends in the
                // trampoline; a callee outside it is a plain C call.
                Term::TailCall(Target::Direct(g), _) if cycle(g) && !(bounce.contains(m) && bounce.contains(g)) => {
                    return Some("a recursive tail call could not be compiled as a loop or a trampoline step");
                }
                _ => {}
            }
        }
        None
    };
    let mut out = Vec::new();
    for f in &lir.tco {
        let Some(fun) = lir.funcs.get(f) else { continue };
        // Its recursive cycle: in the call graph, or merged into it (rc4).
        let merged = lir.tail_cycles.get(f).cloned().unwrap_or_default();
        let from_f: BTreeSet<Sym> = reach(f).into_iter().chain(merged.iter().cloned()).collect();
        let cycle = |g: &Sym| merged.contains(g) || (from_f.contains(g) && reach(g).contains(f));
        if let Some(w) = violation(f, fun, &cycle) {
            out.push((f.clone(), None, w.to_string()));
            continue;
        }
        // rc4 (Fable H2): the guarantee covers the whole cycle. A member
        // that joins the trampoline gives its own TRMC or self loop up
        // (`compute_tail_bounce`), so that call would be plain C recursion.
        for g in from_f.iter().filter(|g| *g != f && cycle(g)) {
            let Some(gfun) = lir.funcs.get(g) else { continue };
            if let Some(w) = violation(g, gfun, &cycle) {
                out.push((f.clone(), Some(g.clone()), w.to_string()));
                break;
            }
        }
    }
    out
}

fn compute_tail_bounce(
    lir: &Lir,
    frames: &BTreeSet<Sym>,
    candidates: &BTreeMap<Sym, Vec<TrmcSite>>,
) -> (BTreeSet<Sym>, BTreeSet<Sig>) {
    let packs = |sig: Sig| {
        let params = &lir.sigs[sig.index()].params;
        params.len() <= tco::TAIL_REQ_MAX_ARGS && params.iter().all(|p| tco::word_packable(p.rep))
    };
    // Plain candidates have no loop sites of their own. A function with
    // loop sites (a TRMC or unique-parameter self loop) joins only a direct
    // tail cycle through an `@tco` function, and then gives its loop sites
    // up (rc3, Fable H1: the cycle's guarantee wins over a self loop).
    let mut cands: BTreeSet<Sym> = BTreeSet::new();
    let mut loopers: BTreeSet<Sym> = BTreeSet::new();
    for (s, f) in &lir.funcs {
        if frames.contains(s) || !packs(f.sig) {
            continue;
        }
        if !candidates.contains_key(s) {
            cands.insert(s.clone());
        } else {
            loopers.insert(s.clone());
        }
    }
    let mut set: BTreeSet<Sym> = BTreeSet::new();
    let mut clo_sigs = BTreeSet::new();
    // A cycle of direct tail calls (a component `form_tail_loops` left
    // unmerged) runs through the trampoline: seed its members.
    let all: BTreeSet<&Sym> = cands.iter().chain(loopers.iter()).collect();
    let direct: BTreeMap<&Sym, BTreeSet<&Sym>> = all
        .iter()
        .map(|&s| {
            let gs = lir.funcs[s]
                .blocks
                .iter()
                .filter_map(|b| match &b.end.0 {
                    Term::TailCall(Target::Direct(g), _) if all.contains(g) => Some(g),
                    _ => None,
                })
                .collect();
            (s, gs)
        })
        .collect();
    let reach: BTreeMap<&Sym, BTreeSet<&Sym>> = all
        .iter()
        .map(|&s| {
            let mut seen: BTreeSet<&Sym> = BTreeSet::new();
            let mut stack: Vec<&Sym> = direct[s].iter().copied().collect();
            while let Some(g) = stack.pop() {
                if seen.insert(g) {
                    stack.extend(direct[g].iter().copied());
                }
            }
            (s, seen)
        })
        .collect();
    for &s in &all {
        if !reach[s].contains(s) {
            continue;
        }
        let tco_cycle = || reach[s].iter().any(|g| lir.tco.contains(*g) && reach[g].contains(s));
        if cands.contains(s) || tco_cycle() {
            set.insert(s.clone());
        }
    }
    // A looper left out cuts its cycle: members reached only through it
    // are no longer in a trampolined cycle.
    loop {
        let before = set.len();
        let keep: BTreeSet<Sym> = set
            .iter()
            .filter(|s| {
                let mut seen: BTreeSet<&Sym> = BTreeSet::new();
                let mut stack: Vec<&Sym> = direct[*s].iter().copied().filter(|g| set.contains(*g)).collect();
                while let Some(g) = stack.pop() {
                    if seen.insert(g) {
                        stack.extend(direct[g].iter().copied().filter(|h| set.contains(*h)));
                    }
                }
                seen.contains(*s) || cands.contains(*s)
            })
            .cloned()
            .collect();
        set = keep;
        if set.len() == before {
            break;
        }
    }
    for s in &cands {
        for b in &lir.funcs[s].blocks {
            if let Term::TailCall(Target::Closure(_, cs), _) = &b.end.0 {
                if packs(*cs) {
                    set.insert(s.clone());
                    clo_sigs.insert(*cs);
                }
            }
        }
    }
    loop {
        let mut changed = false;
        for s in &cands {
            if set.contains(s) {
                continue;
            }
            if lir.funcs[s]
                .blocks
                .iter()
                .any(|b| matches!(&b.end.0, Term::TailCall(Target::Direct(g), _) if set.contains(g)))
            {
                set.insert(s.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // A closure thunk joins only through its own tail calls; one that
    // does not is still reached through `kt_clo_call_<sig>`.
    (set, clo_sigs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mir::{DefPath, Literal};
    use crate::verify_lir::verify_lir_for_emission;

    const R: Val = Val::owned(Rep::Ref(Layout(0)));
    const I: Val = Val::copy(Rep::I64);
    const S: SpanId = SpanId(0);

    // Swap same-typed scalars, transfer a unique owner and release two
    // locals. In the Invoke case one local becomes part of the prefix.
    fn fixture(invoke: bool) -> (Lir, Sym, TrmcSite) {
        let sym = Sym(
            "test".into(),
            vec![],
            DefPath {
                namespace: "value".into(),
                path: vec!["loop".into()],
                disambiguator: 0,
            },
        );
        let mut sig = Signature::normal(vec![R, I, I], R);
        sig.unique_params.insert(0);
        let target = Target::Direct(sym.clone());
        let args = vec![V(0), V(2), V(1)];
        let mut entry = Block {
            params: vec![V(0), V(1), V(2)],
            insts: vec![
                (vec![V(3)], Op::AllocTag(Layout(0), 0, vec![]), S),
                (vec![V(4)], Op::AllocTag(Layout(0), 0, vec![]), S),
            ],
            end: (Term::Return(V(5)), S),
            cold: false,
        };
        let drop = |v| (vec![], Op::Drop(V(v)), S);
        let mut vals = vec![R, I, I, R, R, R];
        let blocks = if invoke {
            sig.status = Status::ABORT;
            vals.extend([R, R]);
            entry.end.0 = Term::Invoke {
                callee: target,
                args,
                ok: (B(1), vec![]),
                abort: (B(2), vec![]),
                suspend: None,
            };
            let alloc = Op::AllocTag(Layout(0), 1, vec![(1, V(5)), (0, V(3))]);
            vec![
                entry,
                Block {
                    params: vec![V(5)],
                    insts: vec![(vec![V(6)], alloc, S), drop(4)],
                    end: (Term::Jump((B(3), vec![V(6)])), S),
                    cold: false,
                },
                Block {
                    params: vec![],
                    insts: vec![drop(3), drop(4)],
                    end: (Term::Propagate, S),
                    cold: false,
                },
                Block {
                    params: vec![V(7)],
                    insts: vec![],
                    end: (Term::Return(V(7)), S),
                    cold: false,
                },
            ]
        } else {
            entry
                .insts
                .extend([(vec![V(5)], Op::Call(target, args), S), drop(3), drop(4)]);
            vec![entry]
        };
        let fun = Fun {
            sig: Sig(0),
            entry: B(0),
            vals,
            blocks,
        };
        let lir = Lir {
            funcs: BTreeMap::from([(sym.clone(), fun)]),
            sigs: vec![sig],
            layouts: vec![LayoutDef {
                kind: LayoutKind::Heap,
                size: 32,
                align: 8,
                fields: vec![R, R],
                offsets: vec![16, 24],
                tag_slots: BTreeMap::from([(0, vec![]), (1, vec![0, 1])]),
                allocation_class: 1,
            }],
            tco: BTreeSet::from([sym.clone()]),
            ..Lir::default()
        };
        verify_lir_for_emission(&lir).unwrap();
        let mut sites = tco::emitter_loop_sites(&lir.funcs[&sym], &sym, &lir.sigs, &lir.layouts);
        assert_eq!(sites.len(), 1);
        (lir, sym, sites.pop().unwrap())
    }

    #[test]
    fn checked_call_and_invoke_preserve_transfer_and_only_open_the_recursive_slot() {
        for invoke in [false, true] {
            let (lir, sym, site) = fixture(invoke);
            let plan = TailPlan::build(&lir).unwrap();
            let step = &plan.loops(&sym).unwrap()[&0];
            assert_eq!(step.prefix, 2);
            assert_eq!(step.jump, (B(0), vec![V(0), V(2), V(1)]));
            assert_eq!(step.cleanup, site.hoist);
            assert_eq!(step.hole.as_ref().map(|h| h.slot), invoke.then_some(1));
            assert!(tco_violations(&lir).is_empty());
        }
    }

    #[test]
    fn rejects_changed_call_cut_arguments_cleanup_and_missing_unique_contract() {
        let (mut lir, sym, site) = fixture(false);
        for change in [
            (|s: &mut TrmcSite| s.inst = Some(usize::MAX)) as fn(&mut TrmcSite),
            |s| s.block = B(u32::MAX),
            |s| s.args.swap(1, 2),
            |s| s.hoist.reverse(),
            |s| s.hoist.clear(),
            |s| s.hoist.push((vec![], Op::Drop(V(0)), S)),
        ] {
            let mut changed = site.clone();
            change(&mut changed);
            assert!(check_site(&lir, &sym, changed).is_err());
        }
        lir.sigs[0].unique_params.clear();
        verify_lir_for_emission(&lir).unwrap();
        assert!(check_site(&lir, &sym, site).is_err());
        assert_eq!(tco_violations(&lir).len(), 1);
    }

    #[test]
    fn rejects_wrong_hole_or_forged_allocation_even_with_valid_source() {
        let (lir, sym, site) = fixture(true);
        for change in [
            (|c: &mut TrmcCons| c.slot = 0) as fn(&mut TrmcCons),
            |c| c.layout = Layout(u32::MAX),
            |c| c.cell = V(3),
            |c| c.result = V(3),
            |c| c.alloc.1 = Op::AllocTag(Layout(0), 1, vec![(1, V(5))]),
        ] {
            let mut changed = site.clone();
            change(changed.cons.as_mut().unwrap());
            assert!(check_site(&lir, &sym, changed).is_err());
        }
    }

    #[test]
    fn rejects_stale_success_path_and_unbalanced_abort_inventory() {
        let (mut lir, sym, site) = fixture(true);
        let f = lir.funcs.get_mut(&sym).unwrap();
        f.vals.push(I);
        f.blocks[3].insts.push((vec![V(8)], Op::Const(Literal::I64(1)), S));
        verify_lir_for_emission(&lir).unwrap();
        assert!(check_site(&lir, &sym, site.clone()).is_err());
        let f = lir.funcs.get_mut(&sym).unwrap();
        f.blocks[3].insts.clear();
        f.blocks[2].insts.remove(0);
        assert_eq!(check_site(&lir, &sym, site).err(), Some("missing abort cleanup"));
    }

    #[test]
    fn reuse_token_is_consumed_once_on_both_paths() {
        let (mut lir, sym, _) = fixture(true);
        let f = lir.funcs.get_mut(&sym).unwrap();
        f.vals.push(Val::owned(Rep::Token(Layout(0))));
        f.blocks[0].insts.push((vec![V(8)], Op::DropReuse(Layout(0), V(4)), S));
        f.blocks[1].insts = vec![(vec![V(6)], Op::AllocReuse(Layout(0), V(8), 1, vec![(0, V(3)), (1, V(5))]), S)];
        f.blocks[2].insts[1].1 = Op::FreeToken(V(8));
        verify_lir_for_emission(&lir).unwrap();
        let plan = TailPlan::build(&lir).unwrap();
        let step = &plan.loops(&sym).unwrap()[&0];
        assert!(step.cleanup.is_empty());
        assert!(matches!(
            &step.hole.as_ref().unwrap().alloc.1,
            Op::AllocReuse(_, V(8), _, _)
        ));
        let mut site = tco::emitter_loop_sites(&lir.funcs[&sym], &sym, &lir.sigs, &lir.layouts)
            .pop()
            .unwrap();
        site.hoist.push((vec![], Op::FreeToken(V(8)), S));
        assert!(check_site(&lir, &sym, site.clone()).is_err());
        site.hoist.clear();
        lir.funcs.get_mut(&sym).unwrap().blocks[2].insts.pop();
        assert_eq!(check_site(&lir, &sym, site).err(), Some("missing abort cleanup"));
    }

    #[test]
    fn conflicting_or_duplicate_backedges_fail_before_emission() {
        let (lir, sym, site) = fixture(true);
        let mut plan = TailPlan::build(&lir).unwrap();
        plan.loops.clear();
        assert!(plan.install(sym.clone(), vec![site.clone(), site.clone()]).is_err());
        assert!(plan.loops.is_empty());
        plan.frames.insert(sym.clone());
        assert!(plan.install(sym.clone(), vec![site.clone()]).is_err());
        plan.frames.clear();
        plan.bounce.insert(sym.clone());
        assert!(plan.install(sym, vec![site]).is_err());
    }
}
