//! v0.3 guaranteed tail calls on LIR.
//!
//! Runs on every lowered function after Perceus (reference counting and
//! reuse are already explicit) and before verification, so the verifier
//! checks the result like any other LIR:
//!
//! * A call is in *tail position* when nothing but `Drop` / `FreeToken` of
//!   values unrelated to the call runs between it and the function's
//!   `Return` of its result (and, for an `Invoke`, the same cleanup and then
//!   `Propagate` on its abort edge). The cleanup moves before the call.
//! * Self tail calls become jumps back to the function's entry block (a
//!   fresh entry block forwards the parameters to it), so a self-recursive
//!   loop runs in O(1) C stack at every optimization level.
//! * Direct tail calls inside a strongly connected component of the tail
//!   call graph (`even`/`odd`, state machines) are merged: each member's
//!   body is copied into every other member, and a tail call to a member
//!   jumps to its copy. Calls from outside the component still enter the
//!   member functions, which now loop internally.
//!
//! After LIR verification, `crate::native_tail` selects trampoline steps
//! and checks the TRMC and unique-parameter candidates proposed here.
//! The C emitter consumes that plan.

use std::collections::{BTreeMap, BTreeSet};

use crate::lir::*;
use crate::lower_lir::{lir_term_edges_mut, remap_op_uses, remap_term_uses};
use crate::mir::{SpanId, Sym};

/// Most blocks a merged tail-call component may total, summed over its
/// members' copies (the merge copies every member into every other).
const MERGE_BLOCK_BUDGET: usize = 60_000;

/// Most blocks one merged function of a mutual component may hold (its
/// members' blocks summed). A larger component is not merged: its members
/// make their tail calls to each other through the trampoline instead,
/// when they can (rc2 Fable: a merged function's frame bound grows with
/// every member copied into it, so a large cycle could not run even one
/// step in a small stack).
const MERGE_FRAME_BLOCKS: usize = 256;

/// A call in tail position.
#[derive(Clone, Debug)]
pub(crate) struct TailSite {
    pub block: B,
    pub callee: Target,
    pub args: Vec<V>,
    /// Cleanup the function ran after the call; it now runs before it.
    pub hoist: Vec<(Vec<V>, Op, SpanId)>,
    pub span: SpanId,
    /// The call instruction's index for an `Op::Call` site; `None` for an
    /// `Invoke` terminator.
    pub inst: Option<usize>,
}

fn is_cleanup(op: &Op) -> Option<V> {
    match op {
        Op::Drop(v) | Op::FreeToken(v) => Some(*v),
        _ => None,
    }
}

/// The cleanup run on the way from block `b` (entered with `carry` bound to
/// the call's result, or nothing for an abort path) to a `Return` of that
/// result (or to `Propagate`). `None` when anything else happens on the way.
fn exit_chain(fun: &Fun, mut b: B, mut carry: Option<V>, out: &mut Vec<(Vec<V>, Op, SpanId)>) -> bool {
    // Each block has one successor on the chain, so a chain longer than the
    // function's block count is a cycle.
    for _ in 0..fun.blocks.len() {
        let blk = &fun.blocks[b.index()];
        for (outs, op, sp) in &blk.insts {
            match is_cleanup(op) {
                Some(v) if Some(v) != carry && outs.is_empty() => out.push((vec![], op.clone(), *sp)),
                _ => return false,
            }
        }
        match (&blk.end.0, carry) {
            (Term::Return(v), Some(c)) => return *v == c,
            (Term::Propagate, None) => return true,
            (Term::Jump((t, args)), Some(c)) => {
                let tb = &fun.blocks[t.index()];
                if args.len() != 1 || args[0] != c || tb.params.len() != 1 || *t == fun.entry {
                    return false;
                }
                b = *t;
                carry = Some(tb.params[0]);
            }
            (Term::Jump((t, args)), None) => {
                if !args.is_empty() || !fun.blocks[t.index()].params.is_empty() || *t == fun.entry {
                    return false;
                }
                b = *t;
            }
            _ => return false,
        }
    }
    false
}

fn cleanup_key(ops: &[(Vec<V>, Op, SpanId)]) -> Vec<String> {
    let mut k: Vec<String> = ops.iter().map(|(_, op, _)| format!("{op:?}")).collect();
    k.sort();
    k
}

/// Whether moving `hoist` before a call with these operands keeps its meaning.
fn hoist_ok(fun: &Fun, callee: &Target, args: &[V], hoist: &[(Vec<V>, Op, SpanId)]) -> bool {
    let mut operands: BTreeSet<V> = args.iter().copied().collect();
    if let Target::Closure(v, _) = callee {
        operands.insert(*v);
    }
    let lends = operands.iter().any(|v| fun.vals[v.index()].mode == Mode::Borrowed);
    let mut seen = BTreeSet::new();
    hoist.iter().all(|(_, op, _)| {
        let v = is_cleanup(op).expect("cleanup");
        seen.insert(v) && !operands.contains(&v) && (matches!(op, Op::FreeToken(_)) || !lends)
    })
}

/// The tail call ending block `b`, if any.
pub(crate) fn tail_site(fun: &Fun, b: B) -> Option<TailSite> {
    let blk = &fun.blocks[b.index()];
    if blk.cold {
        return None;
    }
    let (end, span) = (&blk.end.0, blk.end.1);
    if let Term::Invoke { callee, args, ok, abort, suspend: None } = end {
        let okb = &fun.blocks[ok.0.index()];
        if !ok.1.is_empty() || okb.params.len() != 1 || !abort.1.is_empty() || ok.0 == fun.entry {
            return None;
        }
        let mut hoist = Vec::new();
        if !exit_chain(fun, ok.0, Some(okb.params[0]), &mut hoist) {
            return None;
        }
        let mut on_abort = Vec::new();
        if !exit_chain(fun, abort.0, None, &mut on_abort) || cleanup_key(&hoist) != cleanup_key(&on_abort) {
            return None;
        }
        if !hoist_ok(fun, callee, args, &hoist) {
            return None;
        }
        return Some(TailSite { block: b, callee: callee.clone(), args: args.clone(), hoist, span, inst: None });
    }
    // `r = Call(..)` followed by cleanup, then a return of `r`.
    let k = blk.insts.iter().rposition(|(_, op, _)| matches!(op, Op::Call(..)))?;
    let (outs, op, call_span) = &blk.insts[k];
    let Op::Call(callee, args) = op else { return None };
    let [r] = outs.as_slice() else { return None };
    let mut hoist = Vec::new();
    for (o, op, sp) in &blk.insts[k + 1..] {
        match is_cleanup(op) {
            Some(v) if v != *r && o.is_empty() => hoist.push((vec![], op.clone(), *sp)),
            _ => return None,
        }
    }
    let tail = match end {
        Term::Return(v) => v == r,
        Term::Jump((t, a)) => {
            let tb = &fun.blocks[t.index()];
            a.len() == 1 && a[0] == *r && tb.params.len() == 1 && *t != fun.entry && exit_chain(fun, *t, Some(tb.params[0]), &mut hoist)
        }
        _ => false,
    };
    if !tail || !hoist_ok(fun, callee, args, &hoist) {
        return None;
    }
    Some(TailSite { block: b, callee: callee.clone(), args: args.clone(), hoist, span: *call_span, inst: Some(k) })
}

/// Rewrites the site's block to end in `TailCall(callee, args)`.
pub(crate) fn apply_site(fun: &mut Fun, site: &TailSite) {
    let blk = &mut fun.blocks[site.block.index()];
    if let Some(k) = site.inst {
        blk.insts.truncate(k);
    }
    blk.insts.extend(site.hoist.iter().cloned());
    blk.end = (Term::TailCall(site.callee.clone(), site.args.clone()), site.span);
}

/// Functions whose control flow the merge must leave alone: continuation
/// machinery keys frames on blocks, and prompts or tokens never cross a
/// loop back-edge as parameters.
fn loopable(fun: &Fun, sigs: &[Signature]) -> bool {
    sigs[fun.sig.index()].unique_params.is_empty() && loopable_in_c(fun, sigs)
}

/// [`loopable`] for loops made by the C emitter (TRMC), after `verify_lir`:
/// a unique parameter is fine there, since the verifier has already proved
/// every recursive call passes it a unique value.
pub(crate) fn loopable_in_c(fun: &Fun, sigs: &[Signature]) -> bool {
    let sig = &sigs[fun.sig.index()];
    if sig.status.suspend || sig.params.iter().any(|p| matches!(p.rep, Rep::Prompt | Rep::Token(_))) {
        return false;
    }
    fun.blocks.iter().all(|b| {
        !matches!(
            &b.end.0,
            Term::ClaimYield { .. }
                | Term::ContClauseEnd { .. }
                | Term::Invoke { suspend: Some(_), .. }
        ) && !b
            .insts
            .iter()
            .any(|(_, op, _)| matches!(op, Op::YieldStart { .. } | Op::ContResumeState(_)))
    })
}

/// Whether the C emitter keeps continuation frames for `fun`: it claims
/// yields of its own prompt, or it can abort and some call it makes may
/// raise a yield that passes through it (`yielding`, from
/// [`yielding_funcs`]). Such a function is no trampoline step. rc3 (Fable
/// H2): judged per function, so a `multi` handler elsewhere in the program
/// no longer turns frames on for code that cannot see a yield.
pub(crate) fn needs_frames(sigs: &[Signature], fun: &Fun, yielding: &BTreeSet<Sym>, me: &Sym) -> bool {
    (fun.blocks.iter().any(|b| matches!(b.end.0, Term::ClaimYield { .. }))
        || (sigs[fun.sig.index()].status.abort && yielding.contains(me)))
        && fun.blocks.iter().any(|b| {
            matches!(
                b.end.0,
                Term::Invoke { .. } | Term::Perform { .. } | Term::ContClauseEnd { .. }
            )
        })
}

/// Can a handler of this operation let a yield through? Use every
/// handler for the effect, since the active instance is dynamic.
pub(crate) fn clause_yields(handlers: &[HandlerDesc], effect: &Sym, op: usize, yielding: &BTreeSet<Sym>) -> bool {
    handlers.iter().any(|h| {
        &h.label.effect == effect && h.clauses.get(op).is_some_and(|c| yielding.contains(c))
    })
}

/// The functions a yield (a captured continuation) may be raised in or pass
/// out of: a fixpoint over the call graph from every `YieldStart`. A
/// `Perform` yields when a clause of some handler of its effect does; a
/// closure call when a thunk bound to its closure signature does, or when it
/// may resume a claimed continuation of that signature; a call of an
/// aborting primitive when any function does.
/// Conservative: a handler is not credited with claiming its own yields.
/// Empty when no handler claims yields.
pub(crate) fn yielding_funcs(
    funcs: &BTreeMap<Sym, Fun>,
    layouts: &[LayoutDef],
    handlers: &[HandlerDesc],
) -> BTreeSet<Sym> {
    let claims = funcs.values().any(|f| f.blocks.iter().any(|b| matches!(b.end.0, Term::ClaimYield { .. })));
    if !claims {
        return BTreeSet::new();
    }
    let closure_sig = |l: Layout| match layouts.get(l.index()).map(|d| &d.kind) {
        Some(LayoutKind::Runtime(RtObj::Closure(cs))) => Some(*cs),
        _ => None,
    };
    // Closure thunks by signature, and continuation signatures.
    let mut thunks: BTreeMap<Sig, BTreeSet<Sym>> = BTreeMap::new();
    let mut cont_sigs: BTreeSet<Sig> = BTreeSet::new();
    for fun in funcs.values() {
        for b in &fun.blocks {
            for (_, op, _) in &b.insts {
                if let Op::MakeClosure { clo, code, .. } = op {
                    if let Some(cs) = closure_sig(*clo) {
                        thunks.entry(cs).or_default().insert(code.clone());
                    }
                }
            }
            if let Term::ClaimYield { arms, .. } = &b.end.0 {
                for (_, _, (ab, _)) in arms {
                    for p in &fun.blocks[ab.index()].params {
                        if let Rep::Ref(l) = fun.vals[p.index()].rep {
                            if let Some(cs) = closure_sig(l) {
                                cont_sigs.insert(cs);
                            }
                        }
                    }
                }
            }
        }
    }
    let finally: BTreeSet<&Sym> = funcs
        .iter()
        .filter(|(_, f)| f.blocks.iter().any(|b| b.insts.iter().any(|(_, op, _)| matches!(op, Op::ArmFinally(..)))))
        .map(|(name, _)| name)
        .collect();
    let mut y: BTreeSet<Sym> = BTreeSet::new();
    loop {
        let before = y.len();
        let target_yields = |t: &Target, y: &BTreeSet<Sym>| -> bool {
            match t {
                Target::Direct(g) => y.contains(g),
                Target::Extern(_) => false,
                Target::Closure(_, cs) => {
                    cont_sigs.contains(cs) || thunks.get(cs).is_some_and(|ts| ts.iter().any(|t| y.contains(t)))
                }
                Target::Prim(p) => primitive(*p).is_some_and(|pr| pr.sig.status.abort) && !y.is_empty(),
            }
        };
        for (name, fun) in funcs {
            if y.contains(name) {
                continue;
            }
            let yields = fun.blocks.iter().any(|b| {
                b.insts.iter().any(|(_, op, _)| match op {
                    Op::YieldStart { .. } => true,
                    Op::Call(t, _) => target_yields(t, &y),
                    _ => false,
                }) || match &b.end.0 {
                    Term::Invoke { callee, .. } | Term::TailCall(callee, _) => target_yields(callee, &y),
                    Term::Perform { label, op_idx, .. } => clause_yields(handlers, &label.effect, *op_idx as usize, &y),
                    // Unwinding the continuation runs the `finally`s of the
                    // functions a yield passed out of.
                    Term::ContClauseEnd { .. } => y.iter().any(|g| finally.contains(g)),
                    _ => false,
                }
            });
            if yields {
                y.insert(name.clone());
            }
        }
        if y.len() == before {
            return y;
        }
    }
}

/// Evidence passed around a loop must be one the caller of the whole loop
/// provided (an entry parameter), never a frame local to one iteration.
fn args_loop_safe(fun: &Fun, args: &[V]) -> bool {
    let entry = &fun.blocks[fun.entry.index()].params;
    args.iter().all(|a| match fun.vals[a.index()].rep {
        Rep::Evidence => entry.contains(a),
        Rep::Prompt | Rep::Token(_) => false,
        _ => true,
    })
}

/// Tarjan's strongly connected components of `graph` (deterministic order).
fn sccs(nodes: &[Sym], graph: &BTreeMap<Sym, BTreeSet<Sym>>) -> Vec<Vec<Sym>> {
    struct St<'a> {
        graph: &'a BTreeMap<Sym, BTreeSet<Sym>>,
        index: BTreeMap<Sym, usize>,
        low: BTreeMap<Sym, usize>,
        on: BTreeSet<Sym>,
        stack: Vec<Sym>,
        next: usize,
        out: Vec<Vec<Sym>>,
    }
    fn visit(s: &mut St, v: &Sym) {
        // Iterative DFS: call graphs of generated code can be deep.
        let mut work: Vec<(Sym, Vec<Sym>, usize)> = Vec::new();
        let succ = |s: &St, v: &Sym| s.graph.get(v).map(|e| e.iter().cloned().collect()).unwrap_or_default();
        s.index.insert(v.clone(), s.next);
        s.low.insert(v.clone(), s.next);
        s.next += 1;
        s.stack.push(v.clone());
        s.on.insert(v.clone());
        work.push((v.clone(), succ(s, v), 0));
        while let Some((node, succs, i)) = work.last_mut() {
            if *i < succs.len() {
                let w = succs[*i].clone();
                *i += 1;
                if !s.index.contains_key(&w) {
                    s.index.insert(w.clone(), s.next);
                    s.low.insert(w.clone(), s.next);
                    s.next += 1;
                    s.stack.push(w.clone());
                    s.on.insert(w.clone());
                    let ws = succ(s, &w);
                    work.push((w, ws, 0));
                } else if s.on.contains(&w) {
                    let lw = s.index[&w];
                    let n = node.clone();
                    let ln = s.low[&n];
                    s.low.insert(n, ln.min(lw));
                }
            } else {
                let n = node.clone();
                work.pop();
                if let Some((parent, _, _)) = work.last() {
                    let (lp, ln) = (s.low[parent], s.low[&n]);
                    s.low.insert(parent.clone(), lp.min(ln));
                }
                if s.low[&n] == s.index[&n] {
                    let mut comp = Vec::new();
                    while let Some(w) = s.stack.pop() {
                        s.on.remove(&w);
                        let done = w == n;
                        comp.push(w);
                        if done {
                            break;
                        }
                    }
                    comp.sort();
                    s.out.push(comp);
                }
            }
        }
    }
    let mut s = St { graph, index: BTreeMap::new(), low: BTreeMap::new(), on: BTreeSet::new(), stack: Vec::new(), next: 0, out: Vec::new() };
    for n in nodes {
        if !s.index.contains_key(n) {
            visit(&mut s, n);
        }
    }
    s.out
}

/// The loops made, for `@tco` reporting: function -> the members its
/// recursive tail calls jump within.
#[derive(Debug, Default)]
pub struct LoopReport {
    pub looped: BTreeMap<Sym, BTreeSet<Sym>>,
}

/// Turns self and mutual direct tail calls into loops (see the module docs).
pub fn form_tail_loops(
    funcs: &mut BTreeMap<Sym, Fun>,
    sigs: &[Signature],
    layouts: &[LayoutDef],
    handlers: &[HandlerDesc],
) -> LoopReport {
    let names: Vec<Sym> = funcs.keys().cloned().collect();
    let mut sites: BTreeMap<Sym, Vec<TailSite>> = BTreeMap::new();
    let mut graph: BTreeMap<Sym, BTreeSet<Sym>> = BTreeMap::new();
    for name in &names {
        let fun = &funcs[name];
        if !loopable(fun, sigs) {
            continue;
        }
        let mut found = Vec::new();
        for bi in 0..fun.blocks.len() {
            if let Some(site) = tail_site(fun, B(bi as u32)) {
                if let Target::Direct(g) = &site.callee {
                    if funcs.get(g).is_some_and(|gf| loopable(gf, sigs)) && args_loop_safe(fun, &site.args) {
                        graph.entry(name.clone()).or_default().insert(g.clone());
                        found.push(site);
                    }
                }
            }
        }
        sites.insert(name.clone(), found);
    }
    let mut report = LoopReport::default();
    let mut comps: Vec<Vec<Sym>> = Vec::new();
    let mut tramp: Vec<Vec<Sym>> = Vec::new();
    let yielding = yielding_funcs(funcs, layouts, handlers);
    for comp in sccs(&names, &graph) {
        let cyclic = comp.len() > 1 || graph.get(&comp[0]).is_some_and(|e| e.contains(&comp[0]));
        if !cyclic {
            continue;
        }
        let first = &sigs[funcs[&comp[0]].sig.index()];
        let compatible = comp.iter().all(|m| {
            let s = &sigs[funcs[m].sig.index()];
            s.result == first.result && s.status == first.status && s.fbip == first.fbip
        });
        let blocks: usize = comp.iter().map(|m| funcs[m].blocks.len()).sum();
        if !compatible {
            continue;
        }
        // Effect operations expand to much C per block (prompt lookup,
        // inline caches), so a cycle that performs any is not merged either.
        let performs = comp.iter().any(|m| funcs[m].blocks.iter().any(|b| matches!(b.end.0, Term::Perform { .. })));
        if comp.len() > 1 && (blocks > MERGE_FRAME_BLOCKS || performs) {
            // Trampoline steps: every member's parameters and every call's
            // arguments fit a tail request, no callee borrows, and no
            // member keeps continuation frames.
            let members: BTreeSet<&Sym> = comp.iter().collect();
            let fits = comp.iter().all(|m| {
                let f = &funcs[m];
                let s = &sigs[f.sig.index()];
                s.params.len() <= TAIL_REQ_MAX_ARGS
                    && s.params.iter().all(|p| word_packable(p.rep) && p.mode != Mode::Borrowed)
                    && !needs_frames(sigs, f, &yielding, m)
                    && sites[m].iter().filter(|st| matches!(&st.callee, Target::Direct(g) if members.contains(g))).all(|st| hoist_ok(f, &st.callee, &st.args, &st.hoist))
            });
            if fits {
                tramp.push(comp);
                continue;
            }
        }
        if blocks.saturating_mul(comp.len()) > MERGE_BLOCK_BUDGET {
            continue;
        }
        comps.push(comp);
    }
    // A component run through the trampoline: tail calls between members
    // become `TailCall` (the emitter makes them tail requests); a member's
    // tail calls to itself still become a loop.
    for comp in &tramp {
        let members: BTreeSet<&Sym> = comp.iter().collect();
        for m in comp {
            let fun = funcs.get_mut(m).expect("member");
            let mut own = false;
            for site in &sites[m] {
                if let Target::Direct(g) = &site.callee {
                    if members.contains(g) {
                        apply_site(fun, site);
                        own |= g == m;
                    }
                }
            }
            let mut fun = if own { merge_component(funcs, m, std::slice::from_ref(m)) } else { funcs[m].clone() };
            eliminate_invariant_params(&mut fun);
            compact(&mut fun);
            report.looped.insert(m.clone(), comp.iter().cloned().collect());
            funcs.insert(m.clone(), fun);
        }
    }
    // Rewrite each member's tail calls within its component to `TailCall`.
    for comp in &comps {
        let members: BTreeSet<&Sym> = comp.iter().collect();
        for m in comp {
            let fun = funcs.get_mut(m).expect("member");
            for site in &sites[m] {
                if let Target::Direct(g) = &site.callee {
                    if members.contains(g) {
                        apply_site(fun, site);
                    }
                }
            }
        }
    }
    // Merge: every member gets a copy of every other member it can reach.
    let mut merged: Vec<(Sym, Fun)> = Vec::new();
    for comp in &comps {
        for host in comp {
            merged.push((host.clone(), merge_component(funcs, host, comp)));
            report.looped.insert(host.clone(), comp.iter().cloned().collect());
        }
    }
    for (name, fun) in merged {
        let mut fun = fun;
        eliminate_invariant_params(&mut fun);
        compact(&mut fun);
        funcs.insert(name, fun);
    }
    report
}

/// `host`'s body plus a copy of every other member of `comp`, with tail
/// calls to members turned into jumps to their entry blocks.
fn merge_component(funcs: &BTreeMap<Sym, Fun>, host: &Sym, comp: &[Sym]) -> Fun {
    let mut fun = funcs[host].clone();
    let mut headers: BTreeMap<Sym, B> = BTreeMap::new();
    headers.insert(host.clone(), fun.entry);
    for m in comp {
        if m == host {
            continue;
        }
        let g = &funcs[m];
        let voff = fun.vals.len() as u32;
        let boff = fun.blocks.len() as u32;
        let vmap: BTreeMap<V, V> = (0..g.vals.len() as u32).map(|i| (V(i), V(i + voff))).collect();
        fun.vals.extend(g.vals.iter().copied());
        for blk in &g.blocks {
            let mut nb = blk.clone();
            for p in &mut nb.params {
                *p = vmap[p];
            }
            for (outs, op, _) in &mut nb.insts {
                for o in outs.iter_mut() {
                    *o = vmap[o];
                }
                remap_op_uses(op, &vmap);
            }
            remap_term_uses(&mut nb.end.0, &vmap);
            for e in lir_term_edges_mut(&mut nb.end.0) {
                e.0 = B(e.0 .0 + boff);
            }
            fun.blocks.push(nb);
        }
        headers.insert(m.clone(), B(g.entry.0 + boff));
    }
    // A fresh entry block forwards the parameters to the old one, which
    // becomes the host's loop header.
    let old_entry = fun.entry;
    let span = fun.blocks[old_entry.index()].end.1;
    let params: Vec<V> = fun.blocks[old_entry.index()]
        .params
        .clone()
        .into_iter()
        .map(|p| {
            fun.vals.push(fun.vals[p.index()]);
            V(fun.vals.len() as u32 - 1)
        })
        .collect();
    fun.blocks.push(Block { params: params.clone(), insts: vec![], end: (Term::Jump((old_entry, params)), span), cold: false });
    fun.entry = B(fun.blocks.len() as u32 - 1);
    for blk in &mut fun.blocks {
        if let Term::TailCall(Target::Direct(g), args) = &blk.end.0 {
            if let Some(&h) = headers.get(g) {
                blk.end.0 = Term::Jump((h, args.clone()));
            }
        }
    }
    fun
}

/// Drops unreachable blocks and values no remaining block defines,
/// renumbering both densely (the verifier wants every value defined once).
pub(crate) fn compact(fun: &mut Fun) {
    let n = fun.blocks.len();
    let mut reach = vec![false; n];
    let mut work = vec![fun.entry];
    while let Some(b) = work.pop() {
        if std::mem::replace(&mut reach[b.index()], true) {
            continue;
        }
        let blk = &mut fun.blocks[b.index()];
        for e in lir_term_edges_mut(&mut blk.end.0) {
            work.push(e.0);
        }
        if let Term::Invoke { suspend: Some(s), .. } = &blk.end.0 {
            work.push(s.resume_at);
        }
    }
    let bmap: BTreeMap<B, B> = (0..n).filter(|&i| reach[i]).enumerate().map(|(new, old)| (B(old as u32), B(new as u32))).collect();
    let mut defined: BTreeSet<V> = BTreeSet::new();
    for (i, blk) in fun.blocks.iter().enumerate() {
        if reach[i] {
            defined.extend(blk.params.iter().copied());
            for (outs, _, _) in &blk.insts {
                defined.extend(outs.iter().copied());
            }
        }
    }
    let vmap: BTreeMap<V, V> = defined.iter().enumerate().map(|(new, &old)| (old, V(new as u32))).collect();
    let vals: Vec<Val> = defined.iter().map(|v| fun.vals[v.index()]).collect();
    let old = std::mem::take(&mut fun.blocks);
    for (i, mut blk) in old.into_iter().enumerate() {
        if !reach[i] {
            continue;
        }
        for p in &mut blk.params {
            *p = vmap[p];
        }
        for (outs, op, _) in &mut blk.insts {
            for o in outs.iter_mut() {
                *o = vmap[o];
            }
            remap_op_uses(op, &vmap);
        }
        remap_term_uses(&mut blk.end.0, &vmap);
        if let Term::Invoke { suspend: Some(s), .. } = &mut blk.end.0 {
            s.resume_at = bmap[&s.resume_at];
        }
        for e in lir_term_edges_mut(&mut blk.end.0) {
            e.0 = bmap[&e.0];
        }
        fun.blocks.push(blk);
    }
    fun.entry = bmap[&fun.entry];
    fun.vals = vals;
}

/// A self call wrapped in a constructor, `Cons(x, f(rest))`, compiled by
/// the C emitter as destination passing: the cell is allocated before the
/// call with the recursive result's field left `NULL`, linked into the
/// result under construction, and the call becomes a jump back to the
/// function's entry with that field as the new destination.
#[derive(Clone, Debug)]
pub struct TrmcSite {
    /// The block holding (or ending in) the recursive call.
    pub block: B,
    /// The call instruction's index (`None` for an `Invoke` terminator).
    pub inst: Option<usize>,
    pub args: Vec<V>,
    /// Cleanup that ran after the call; runs before the jump instead.
    pub hoist: Vec<(Vec<V>, Op, SpanId)>,
    /// The constructor wrapping the call; `None` for a plain self tail call
    /// (a function with unique parameters, which `form_tail_loops` leaves
    /// to the emitter).
    pub cons: Option<TrmcCons>,
}

/// The constructor of a [`TrmcSite`].
#[derive(Clone, Debug)]
pub struct TrmcCons {
    /// The recursive call's result value.
    pub result: V,
    /// The allocation consuming `result` (`AllocTag` or `AllocReuse`).
    pub alloc: (Vec<V>, Op, SpanId),
    pub cell: V,
    pub layout: Layout,
    /// The cell's slot that receives the recursive result.
    pub slot: u32,
}

/// `(layout, slot of r, values the allocation consumes)` for an allocation
/// that stores `r` in exactly one pointer slot.
fn alloc_with(fun: &Fun, layouts: &[LayoutDef], op: &Op, r: V) -> Option<(Layout, u32, Vec<Op>)> {
    let (layout, slots): (Layout, Vec<(u32, V)>) = match op {
        Op::AllocTag(l, _, kvs) | Op::AllocReuse(l, _, _, kvs) => (*l, kvs.clone()),
        _ => return None,
    };
    let d = layouts.get(layout.index())?;
    if d.kind != LayoutKind::Heap {
        return None;
    }
    let hits: Vec<u32> = slots.iter().filter(|(_, v)| *v == r).map(|(s, _)| *s).collect();
    let [slot] = hits.as_slice() else { return None };
    if !matches!(d.fields.get(*slot as usize)?.rep, Rep::Ref(_)) {
        return None;
    }
    let mut consumed: Vec<Op> = slots
        .iter()
        .filter(|(_, v)| *v != r && fun.vals[v.index()].mode == Mode::Owned)
        .map(|(_, v)| Op::Drop(*v))
        .collect();
    if let Op::AllocReuse(_, tok, _, _) = op {
        consumed.push(Op::FreeToken(*tok));
    }
    Some((layout, *slot, consumed))
}

/// After the call: cleanup, the allocation, cleanup, then a return of the
/// cell. Returns `(hoisted cleanup, allocation inst, consumed)`.
#[allow(clippy::type_complexity)]
fn trmc_tail(
    fun: &Fun,
    layouts: &[LayoutDef],
    insts: &[(Vec<V>, Op, SpanId)],
    end: &Term,
    r: V,
) -> Option<(Vec<(Vec<V>, Op, SpanId)>, (Vec<V>, Op, SpanId), Layout, u32, Vec<Op>)> {
    let ai = insts.iter().position(|(_, op, _)| alloc_with(fun, layouts, op, r).is_some())?;
    let mut hoist = Vec::new();
    for (o, op, sp) in &insts[..ai] {
        match is_cleanup(op) {
            Some(v) if v != r && o.is_empty() => hoist.push((vec![], op.clone(), *sp)),
            _ => return None,
        }
    }
    let alloc = insts[ai].clone();
    let [cell] = alloc.0.as_slice() else { return None };
    let (layout, slot, consumed) = alloc_with(fun, layouts, &alloc.1, r)?;
    // Cleanup before the allocation must not touch what it stores.
    let stored: BTreeSet<V> = crate::lower_lir::lir_op_uses(&alloc.1).into_iter().collect();
    if hoist.iter().any(|(_, op, _)| is_cleanup(op).is_some_and(|v| stored.contains(&v))) {
        return None;
    }
    for (o, op, sp) in &insts[ai + 1..] {
        match is_cleanup(op) {
            Some(v) if v != *cell && o.is_empty() => hoist.push((vec![], op.clone(), *sp)),
            _ => return None,
        }
    }
    let ok = match end {
        Term::Return(v) => v == cell,
        Term::Jump((t, a)) => {
            let tb = &fun.blocks[t.index()];
            a.len() == 1 && a[0] == *cell && tb.params.len() == 1 && *t != fun.entry && exit_chain(fun, *t, Some(tb.params[0]), &mut hoist)
        }
        _ => false,
    };
    ok.then_some((hoist, alloc, layout, slot, consumed))
}

/// Candidate native loops, before frame/trampoline selection and validation.
/// In addition to TRMC this includes plain self calls with unique parameters.
/// [`form_tail_loops`] leaves these alone because an ordinary LIR loop header
/// would lose the call site's uniqueness proof.
pub fn emitter_loop_sites(fun: &Fun, me: &Sym, sigs: &[Signature], layouts: &[LayoutDef]) -> Vec<TrmcSite> {
    let mut out = trmc_sites(fun, me, sigs, layouts);
    if sigs[fun.sig.index()].unique_params.is_empty() || !loopable_in_c(fun, sigs) {
        return out;
    }
    let me_t = Target::Direct(me.clone());
    for bi in 0..fun.blocks.len() {
        let b = B(bi as u32);
        if out.iter().any(|s| s.block == b) {
            continue;
        }
        let Some(site) = tail_site(fun, b) else { continue };
        if site.callee == me_t && args_loop_safe(fun, &site.args) && hoist_ok(fun, &me_t, &site.args, &site.hoist) {
            out.push(TrmcSite { block: b, inst: site.inst, args: site.args, hoist: site.hoist, cons: None });
        }
    }
    out
}

/// The tail-recursion-modulo-cons sites of `me`, when its shape allows the
/// destination-passing loop (owned `Ref` result, no continuation frames).
pub fn trmc_sites(fun: &Fun, me: &Sym, sigs: &[Signature], layouts: &[LayoutDef]) -> Vec<TrmcSite> {
    let sig = &sigs[fun.sig.index()];
    if sig.result.mode != Mode::Owned || !matches!(sig.result.rep, Rep::Ref(_)) || !loopable_in_c(fun, sigs) {
        return vec![];
    }
    let mut out = Vec::new();
    for (bi, blk) in fun.blocks.iter().enumerate() {
        if blk.cold {
            continue;
        }
        let b = B(bi as u32);
        if let Term::Invoke { callee: Target::Direct(g), args, ok, abort, suspend: None } = &blk.end.0 {
            if g != me || !ok.1.is_empty() || !abort.1.is_empty() || !args_loop_safe(fun, args) {
                continue;
            }
            let okb = &fun.blocks[ok.0.index()];
            let [r] = okb.params.as_slice() else { continue };
            let Some((hoist, alloc, layout, slot, consumed)) = trmc_tail(fun, layouts, &okb.insts, &okb.end.0, *r) else {
                continue;
            };
            // If the rest of the loop aborts, the cell under construction
            // (now owning what the allocation stored) is dropped with the
            // partial result: the abort path must drop exactly that.
            let mut on_abort = Vec::new();
            if !exit_chain(fun, abort.0, None, &mut on_abort) {
                continue;
            }
            let mut want: Vec<(Vec<V>, Op, SpanId)> = hoist.clone();
            want.extend(consumed.into_iter().map(|op| (vec![], op, blk.end.1)));
            if cleanup_key(&want) != cleanup_key(&on_abort) || !hoist_ok(fun, &Target::Direct(me.clone()), args, &hoist) {
                continue;
            }
            let cell = alloc.0[0];
            out.push(TrmcSite { block: b, inst: None, args: args.clone(), hoist, cons: Some(TrmcCons { result: *r, alloc, cell, layout, slot }) });
            continue;
        }
        let Some(k) = blk.insts.iter().rposition(|(_, op, _)| matches!(op, Op::Call(Target::Direct(g), _) if g == me)) else {
            continue;
        };
        let (outs, Op::Call(_, args), _) = &blk.insts[k] else { continue };
        let [r] = outs.as_slice() else { continue };
        if !args_loop_safe(fun, args) {
            continue;
        }
        let Some((hoist, alloc, layout, slot, _)) = trmc_tail(fun, layouts, &blk.insts[k + 1..], &blk.end.0, *r) else {
            continue;
        };
        if !hoist_ok(fun, &Target::Direct(me.clone()), args, &hoist) {
            continue;
        }
        let cell = alloc.0[0];
        out.push(TrmcSite { block: b, inst: Some(k), args: args.clone(), hoist, cons: Some(TrmcCons { result: *r, alloc, cell, layout, slot }) });
    }
    out
}

/// Removes block parameters whose incoming values are all one value `x`
/// (or the parameter itself, around a loop): uses become `x`. A loop then
/// keeps its invariant arguments (evidence, a callback) in the entry
/// parameters instead of copying them around the back-edge.
pub(crate) fn eliminate_invariant_params(fun: &mut Fun) {
    loop {
        let n = fun.blocks.len();
        // Blocks entered only through explicit-argument edges.
        let mut explicit = vec![true; n];
        let mut incoming: Vec<Vec<Vec<V>>> = vec![vec![]; n];
        explicit[fun.entry.index()] = false;
        for blk in &fun.blocks {
            match &blk.end.0 {
                Term::Jump(e) => incoming[e.0.index()].push(e.1.clone()),
                Term::Branch(_, a, b) => {
                    incoming[a.0.index()].push(a.1.clone());
                    incoming[b.0.index()].push(b.1.clone());
                }
                Term::Switch(_, arms, d) => {
                    for (_, e) in arms.iter().map(|(k, e)| (k, e)).chain(std::iter::once((&0, d))) {
                        incoming[e.0.index()].push(e.1.clone());
                    }
                }
                t => {
                    for e in crate::lower_lir::lir_term_edges(t) {
                        explicit[e.0.index()] = false;
                    }
                }
            }
            if let Term::Invoke { suspend: Some(s), .. } = &blk.end.0 {
                explicit[s.resume_at.index()] = false;
            }
        }
        let mut subst: BTreeMap<V, V> = BTreeMap::new();
        let mut drop_param: Vec<(usize, usize)> = Vec::new();
        for (bi, blk) in fun.blocks.iter().enumerate() {
            if !explicit[bi] || incoming[bi].is_empty() {
                continue;
            }
            for (pi, &p) in blk.params.iter().enumerate() {
                let mut only: Option<V> = None;
                let trivial = incoming[bi].iter().all(|args| {
                    let a = args[pi];
                    a == p || match only {
                        None => {
                            only = Some(a);
                            true
                        }
                        Some(o) => o == a,
                    }
                });
                if let (true, Some(x)) = (trivial, only) {
                    if fun.vals[x.index()] == fun.vals[p.index()] {
                        subst.insert(p, x);
                        drop_param.push((bi, pi));
                        break; // one per block per round keeps indices simple
                    }
                }
            }
        }
        if subst.is_empty() {
            return;
        }
        // Resolve chains (p -> q -> x).
        let resolve = |mut v: V| {
            let mut guard = 0;
            while let Some(&w) = subst.get(&v) {
                if w == v || guard > 64 {
                    break;
                }
                v = w;
                guard += 1;
            }
            v
        };
        let full: BTreeMap<V, V> = (0..fun.vals.len() as u32).map(|i| (V(i), resolve(V(i)))).collect();
        for &(bi, pi) in &drop_param {
            fun.blocks[bi].params.remove(pi);
        }
        let dropped: BTreeSet<(usize, usize)> = drop_param.iter().copied().collect();
        for blk in &mut fun.blocks {
            for (_, op, _) in &mut blk.insts {
                remap_op_uses(op, &full);
            }
            remap_term_uses(&mut blk.end.0, &full);
        }
        // Remove the dropped positions from every explicit edge into them.
        for blk in &mut fun.blocks {
            for e in lir_term_edges_mut(&mut blk.end.0) {
                for &(bi, pi) in dropped.iter().rev() {
                    if e.0.index() == bi && pi < e.1.len() {
                        e.1.remove(pi);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// `@tco` (v0.3): every recursive call of an annotated function must be one
// the back end compiles to a loop. Checked on the resolved program, so
// `ker check` reports it as well as every build.

use crate::ast::{BinOp, Block as AstBlock, ContractKind, Expr, ExprKind, ItemKind, PlaceSeg, Stmt};
use crate::core_ir::FnAttrs;
use crate::diag::Diagnostic;
use crate::infer::Typed;
use crate::resolve::{DefId, DefKind, Res, Resolved, TraitId, ValueRef};
use crate::span::Span;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pos {
    /// The function's result is this expression's value.
    Tail,
    /// The last argument of a constructor in tail position
    /// (`Cons(x, f(rest))`: tail recursion modulo cons).
    ConsLast,
    /// A tail position but for the scope of this captured `var`, which ends
    /// after it: the rest of the `var`'s block runs inside a handler that
    /// holds the variable.
    VarScope(crate::ast::NodeId),
    /// The last argument of a constructor in tail position whose type, this
    /// one, has an `invariant` to check once the argument is computed.
    Checked(crate::resolve::TypeId),
    Other,
}

/// Why a recursive call does not run as a loop.
#[derive(Clone, PartialEq, Eq)]
pub enum NotLoop {
    NotTail,
    /// The call is the last argument of a constructor of this type, whose
    /// `invariant` is checked before the value is made.
    Invariant(String),
    /// The call is the last thing the function does, but the scope of this
    /// captured `var` is still open.
    VarScope(String),
    AsValue,
}

impl std::fmt::Display for NotLoop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotLoop::NotTail => f.write_str("this recursive call is not in tail position"),
            NotLoop::Invariant(ty) => write!(f, "this recursive call is not in tail position (the `invariant` of `{ty}` is checked after the call returns)"),
            NotLoop::VarScope(x) => write!(f, "this recursive call runs inside the scope of the `var` `{x}`, which a closure, handler or `with` captures and which ends only after the call"),
            NotLoop::AsValue => f.write_str("this function is used as a value, so calls through it are not compiled as loops"),
        }
    }
}

impl NotLoop {
    /// What to do about it, short of giving up the loop.
    pub fn advice(&self) -> String {
        match self {
            NotLoop::VarScope(x) => format!("Move `var {x}` and what captures it into a helper function (or a block of its own) that returns the value the call needs"),
            NotLoop::Invariant(_) => "Make the recursive call the last thing the function does (pass an accumulator)".into(),
            _ => "Make the recursive call the last thing the function does (pass an accumulator), or return it wrapped in one constructor (`Cons(x, f(rest))`)".into(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TcoSelf {
    Def(DefId),
    Method(TraitId, u32),
    Local(crate::ast::NodeId),
}

struct TcoWalk<'a> {
    r: &'a Resolved,
    typed: &'a Typed,
    /// The annotated function itself.
    me: TcoSelf,
    members: &'a [DefId],
    /// Trait default methods belonging to this recursive cycle.
    methods: &'a [(TraitId, u32)],
    /// Local `fn`s (by declaration) that reach the cycle: they are lifted
    /// into functions whose tail calls join it, so they count as members
    /// (rc2 Fable H5).
    locals: BTreeSet<crate::ast::NodeId>,
    /// The position a `return` puts its value in: the function's own tail
    /// position, unless the `return` is under a barrier (a lambda, a
    /// handler, a `with` callback, a `for` body, or an `ensures` checked
    /// after the body; rc2 Fable H5).
    ret_pos: Pos,
    bad: Vec<(Span, NotLoop)>,
}

impl TcoWalk<'_> {
    fn method_ref(&self, callee: &Expr) -> Option<(TraitId, u32)> {
        if let Some(Res::Value(ValueRef::Method(tr, i))) = self.r.res.get(&callee.id) {
            return Some((*tr, *i));
        }
        if self.r.dispatch(callee.id).is_some_and(|u| u.direct.is_some()) {
            return None;
        }
        match self.typed.insts.get(&callee.id).map(|inst| inst.target) {
            Some(crate::infer::Target::Value(ValueRef::Method(tr, i))) => Some((tr, i)),
            _ => None,
        }
    }

    fn is_member(&self, callee: &Expr) -> bool {
        if self.r.dispatch(callee.id).is_some_and(|u| u.direct.is_some_and(|d| self.members.contains(&d))) {
            return true;
        }
        if !self.methods.is_empty() && self.method_ref(callee).is_some_and(|m| self.methods.contains(&m)) {
            return true;
        }
        match self.r.res.get(&callee.id) {
            Some(Res::Value(ValueRef::Def(x))) => self.members.contains(x),
            Some(Res::Local(crate::resolve::LocalId(b))) => self.locals.contains(b),
            _ => false,
        }
    }

    /// The type of the constructor `callee`, if it has an `invariant` to
    /// check, which runs once the arguments are computed: none of them is in
    /// tail position.
    fn checked_type(&self, callee: &Expr) -> Option<crate::resolve::TypeId> {
        let Some(Res::Value(ValueRef::Ctor(c))) = self.r.res.get(&callee.id) else { return None };
        let ty = self.r.ctor(*c).type_id;
        let d = self.r.ty(ty).def?;
        crate::resolve::type_invariants(self.r, d).iter().any(|i| !i.is_spec).then_some(ty)
    }

    fn is_self(&self, callee: &Expr) -> bool {
        match self.me {
            TcoSelf::Def(me) => {
                self.r.dispatch(callee.id).is_some_and(|u| u.direct == Some(me))
                    || matches!(self.r.res.get(&callee.id), Some(Res::Value(ValueRef::Def(x))) if *x == me)
            }
            TcoSelf::Method(tr, i) => self.method_ref(callee) == Some((tr, i)),
            TcoSelf::Local(b) => matches!(self.r.res.get(&callee.id), Some(Res::Local(crate::resolve::LocalId(x))) if *x == b),
        }
    }

    /// Walk `e` with `return` aimed at `ret`.
    fn under(&mut self, ret: Pos, walk: impl FnOnce(&mut Self)) {
        let saved = std::mem::replace(&mut self.ret_pos, ret);
        walk(self);
        self.ret_pos = saved;
    }

    /// A recursive call at `span` in position `pos`.
    fn recursive_call(&mut self, span: Span, pos: Pos) {
        let why = match pos {
            Pos::Tail | Pos::ConsLast => return,
            Pos::VarScope(x) => NotLoop::VarScope(self.r.binders.get(&x).cloned().unwrap_or_default()),
            Pos::Checked(ty) => NotLoop::Invariant(self.r.ty(ty).name.clone()),
            Pos::Other => NotLoop::NotTail,
        };
        self.bad.push((span, why));
    }

    fn block(&mut self, b: &AstBlock, mut pos: Pos) {
        let saved = self.ret_pos;
        for s in &b.stmts {
            match s {
                Stmt::Var { id, value, .. } if self.r.captured_vars.contains(id) => {
                    self.expr(value, Pos::Other);
                    for p in [&mut pos, &mut self.ret_pos] {
                        if *p == Pos::Tail {
                            *p = Pos::VarScope(*id);
                        }
                    }
                }
                Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Expr(value) => self.expr(value, Pos::Other),
                Stmt::Assign { target, value, .. } => {
                    for seg in &target.segs {
                        if let PlaceSeg::Index(idx) = seg {
                            self.expr(idx, Pos::Other);
                        }
                    }
                    self.expr(value, Pos::Other);
                }
                // The rest of the block becomes a callback: nothing after a
                // `with` is in the function's own tail position, and a
                // `return` there leaves only the callback.
                Stmt::With { expr, .. } => {
                    self.expr(expr, Pos::Other);
                    pos = Pos::Other;
                    self.ret_pos = Pos::Other;
                }
                // A local `fn` that reaches the cycle is a member: its body
                // is a tail context of its own; any other one is not.
                Stmt::Fn(f) => {
                    let p = if self.locals.contains(&f.id) { Pos::Tail } else { Pos::Other };
                    self.under(p, |w| w.block(&f.body, p));
                }
            }
        }
        if let Some(t) = &b.tail {
            self.expr(t, pos);
        }
        self.ret_pos = saved;
    }

    fn call(&mut self, e: &Expr, callee: &Expr, args: &[Expr], pos: Pos) {
        if self.is_member(callee) {
            self.recursive_call(e.span, pos);
            if let ExprKind::Field(recv, _, _) = &callee.kind {
                self.expr(recv, Pos::Other);
            }
            args.iter().for_each(|a| self.expr(a, Pos::Other));
            return;
        }
        if matches!(callee.kind, ExprKind::Ctor(_)) && matches!(pos, Pos::Tail | Pos::VarScope(_)) {
            let last = args.len().saturating_sub(1);
            let last_pos = match self.checked_type(callee) {
                Some(ty) => Pos::Checked(ty),
                None if pos == Pos::Tail => Pos::ConsLast,
                None => pos,
            };
            for (i, a) in args.iter().enumerate() {
                // Tail recursion modulo cons compiles direct self calls
                // only (rc2 Fable H5: not `Cons(x, g(..))` with `g` another
                // member of the cycle).
                let direct = matches!(&a.kind, ExprKind::Call(c, _) if self.is_self(c));
                self.expr(a, if i == last && direct { last_pos } else { Pos::Other });
            }
            return;
        }
        self.expr(callee, Pos::Other);
        args.iter().for_each(|a| self.expr(a, Pos::Other));
    }

    fn expr(&mut self, e: &Expr, pos: Pos) {
        let pos = if pos == Pos::ConsLast && !matches!(e.kind, ExprKind::Call(..)) { Pos::Other } else { pos };
        match &e.kind {
            ExprKind::Call(c, args) => self.call(e, c, args, pos),
            ExprKind::Binary(BinOp::Pipe, a, b) => match &b.kind {
                ExprKind::Call(c, args) if self.is_member(c) => {
                    self.recursive_call(e.span, pos);
                    self.expr(a, Pos::Other);
                    args.iter().for_each(|x| self.expr(x, Pos::Other));
                }
                // `x |> f`: a direct call of `f` (rc2 Fable: not a use of
                // `f` as a value).
                ExprKind::Var(_) if self.is_member(b) => {
                    self.recursive_call(e.span, pos);
                    self.expr(a, Pos::Other);
                }
                _ => {
                    self.expr(a, Pos::Other);
                    self.expr(b, Pos::Other);
                }
            },
            ExprKind::If(c, t, els) => {
                self.expr(c, Pos::Other);
                self.block(t, pos);
                if let Some(x) = els {
                    self.expr(x, pos);
                }
            }
            ExprKind::Match(s, arms) => {
                self.expr(s, Pos::Other);
                for a in arms {
                    if let Some(g) = &a.guard {
                        self.expr(g, Pos::Other);
                    }
                    self.expr(&a.body, pos);
                }
            }
            ExprKind::Block(b) => self.block(b, pos),
            ExprKind::Ascribe(x, _) => self.expr(x, pos),
            ExprKind::Return(Some(x)) => {
                let rp = self.ret_pos;
                self.expr(x, rp)
            }
            ExprKind::Lambda(_, b) => self.under(Pos::Other, |w| w.block(b, Pos::Other)),
            ExprKind::Handle(..) | ExprKind::For { .. } => self.under(Pos::Other, |w| {
                crate::totality::for_each_child(e, &mut |c| match c {
                    crate::totality::Child::Expr(x) => w.expr(x, Pos::Other),
                    crate::totality::Child::Block(b) => w.block(b, Pos::Other),
                })
            }),
            ExprKind::Var(_) if self.is_member(e) => {
                self.bad.push((e.span, NotLoop::AsValue));
            }
            _ => crate::totality::for_each_child(e, &mut |c| match c {
                crate::totality::Child::Expr(x) => self.expr(x, Pos::Other),
                crate::totality::Child::Block(b) => self.block(b, Pos::Other),
            }),
        }
    }
}

fn collect_local_fns_expr<'b>(e: &'b Expr, out: &mut Vec<&'b crate::ast::FnDecl>) {
    crate::totality::for_each_child(e, &mut |c| match c {
        crate::totality::Child::Expr(x) => collect_local_fns_expr(x, out),
        crate::totality::Child::Block(x) => collect_local_fns_block(x, out),
    });
}

fn collect_local_fns_block<'b>(b: &'b AstBlock, out: &mut Vec<&'b crate::ast::FnDecl>) {
    for s in &b.stmts {
        match s {
            Stmt::Fn(f) => {
                out.push(f);
                collect_local_fns_block(&f.body, out);
            }
            Stmt::Assign { target, value, .. } => {
                for seg in &target.segs {
                    if let PlaceSeg::Index(idx) = seg {
                        collect_local_fns_expr(idx, out);
                    }
                }
                collect_local_fns_expr(value, out);
            }
            Stmt::Let { value, .. } | Stmt::Var { value, .. } | Stmt::Expr(value) | Stmt::With { expr: value, .. } => {
                collect_local_fns_expr(value, out);
            }
        }
    }
    if let Some(t) = &b.tail {
        collect_local_fns_expr(t, out);
    }
}

impl TcoWalk<'_> {
    /// Add the local `fn`s declared in `body` whose bodies call a member of
    /// the cycle, directly or through another such local `fn`: they are
    /// lifted into functions whose tail calls join the cycle.
    fn add_cycle_local_fns(&mut self, body: &AstBlock) {
        let mut fns: Vec<&crate::ast::FnDecl> = Vec::new();
        collect_local_fns_block(body, &mut fns);
        loop {
            let mut grew = false;
            for f in &fns {
                if self.locals.contains(&f.id) {
                    continue;
                }
                let mut hit = false;
                crate::totality::visit_block(&f.body, &mut |e| hit |= self.is_member(e));
                if hit {
                    self.locals.insert(f.id);
                    grew = true;
                }
            }
            if !grew {
                return;
            }
        }
    }
}

/// The local `fn`s in `all_fns` that lie on a cycle with `target_id`
/// (always including `target_id` itself).
fn local_fn_cycle(r: &Resolved, all_fns: &[&crate::ast::FnDecl], target_id: crate::ast::NodeId) -> BTreeSet<crate::ast::NodeId> {
    // 1. Local fns reachable from target_id.
    let mut from_target = BTreeSet::from([target_id]);
    loop {
        let mut grew = false;
        for f in all_fns {
            if !from_target.contains(&f.id) {
                continue;
            }
            crate::totality::visit_block(&f.body, &mut |e| {
                if let Some(Res::Local(crate::resolve::LocalId(b))) = r.res.get(&e.id) {
                    if all_fns.iter().any(|g| g.id == *b) && from_target.insert(*b) {
                        grew = true;
                    }
                }
            });
        }
        if !grew {
            break;
        }
    }
    // 2. Local fns that can reach target_id.
    let mut to_target = BTreeSet::from([target_id]);
    loop {
        let mut grew = false;
        for f in all_fns {
            if to_target.contains(&f.id) {
                continue;
            }
            let mut hit = false;
            crate::totality::visit_block(&f.body, &mut |e| {
                if let Some(Res::Local(crate::resolve::LocalId(b))) = r.res.get(&e.id) {
                    hit |= to_target.contains(b);
                }
            });
            if hit && to_target.insert(f.id) {
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    from_target.intersection(&to_target).copied().collect()
}

fn push_tco_diags(
    out: &mut Vec<Diagnostic>,
    source: crate::span::SourceId,
    marked: &str,
    checked_after: bool,
    bad: Vec<(Span, NotLoop)>,
) {
    for (span, why) in bad {
        let extra = if checked_after && !matches!(why, NotLoop::Invariant(_)) { " (`ensures` is checked after the call returns)" } else { "" };
        out.push(
            Diagnostic::error(
                "E_TCO",
                source,
                span,
                format!("{marked}, but {why}{extra}: it would use stack space for every step instead of running as a loop."),
            )
            .with_hint(format!("{}; otherwise remove `@tco`.", why.advice())),
        );
    }
}

fn check_local_tco_in_fns(r: &Resolved, typed: &Typed, source: crate::span::SourceId, all_fns: &[&crate::ast::FnDecl], out: &mut Vec<Diagnostic>) {
    for &lf in all_fns {
        if !FnAttrs::of(&lf.attrs).tco {
            continue;
        }
        let checked_after = lf.contracts.iter().any(|c| c.kind == ContractKind::Ensures);
        let top = if checked_after { Pos::Other } else { Pos::Tail };
        let locals = local_fn_cycle(r, all_fns, lf.id);
        let mut w = TcoWalk { r, typed, me: TcoSelf::Local(lf.id), members: &[], methods: &[], locals, ret_pos: top, bad: Vec::new() };
        w.block(&lf.body, top);
        push_tco_diags(out, source, &format!("`{}` is marked `@tco`", lf.name), checked_after, w.bad);
    }
}

/// A named function body the `@tco` rule applies to: a top-level `fn`, an
/// `impl` method or a trait default method.
struct Subject<'a> {
    source: crate::span::SourceId,
    name: &'a str,
    is_std: bool,
    /// Marked `@tco` itself or, for an impl method, on its trait method.
    tco: bool,
    body: &'a AstBlock,
    /// A postcondition is checked after the body: nothing is in tail position.
    checked_after: bool,
    me: TcoSelf,
}

impl Subject<'_> {
    /// Where its `@tco` promise was written, for messages.
    fn marked(&self, r: &Resolved) -> String {
        let name = self.name;
        match self.me {
            TcoSelf::Method(tr, _) => format!("The default `{name}` of trait `{}` is marked `@tco`", r.trait_(tr).name),
            TcoSelf::Def(d) => match (r.def(d).impl_id.and_then(|iid| r.impls[iid.index()].trait_id), r.fn_decl(d)) {
                (Some(tr), Some(f)) if !FnAttrs::of(&f.attrs).tco => format!("`{name}` is marked `@tco` by its trait `{}`", r.trait_(tr).name),
                _ => format!("`{name}` is marked `@tco`"),
            },
            TcoSelf::Local(_) => format!("`{name}` is marked `@tco`"),
        }
    }

    /// The calls within its recursive cycle that do not run as loops.
    fn non_tail_calls(&self, r: &Resolved, typed: &Typed, g: &crate::resolve::DepGraph) -> Vec<(Span, NotLoop)> {
        let members: Vec<DefId> = match self.me {
            TcoSelf::Def(d) => g.scc(d).iter().copied().filter(|x| matches!(r.def(*x).kind, DefKind::Fn | DefKind::ImplMethod)).collect(),
            _ => Vec::new(),
        };
        let methods: Vec<(TraitId, u32)> = match self.me {
            TcoSelf::Method(tr, i) => vec![(tr, i)],
            _ => Vec::new(),
        };
        let top = if self.checked_after { Pos::Other } else { Pos::Tail };
        let mut w = TcoWalk { r, typed, me: self.me, members: &members, methods: &methods, locals: BTreeSet::new(), ret_pos: top, bad: Vec::new() };
        w.add_cycle_local_fns(self.body);
        w.block(self.body, top);
        w.bad
    }
}

fn subjects(r: &Resolved) -> Vec<Subject<'_>> {
    let mut out = Vec::new();
    for d in &r.defs {
        match d.kind {
            DefKind::Fn | DefKind::ImplMethod => {
                let Some(f) = r.fn_decl(d.id) else { continue };
                out.push(Subject {
                    source: d.source,
                    name: &f.name,
                    is_std: d.is_std,
                    tco: FnAttrs::of_def(r, d.id, f).tco,
                    body: &f.body,
                    checked_after: f.contracts.iter().any(|c| c.kind == ContractKind::Ensures),
                    me: TcoSelf::Def(d.id),
                });
            }
            DefKind::Trait => {
                let (ItemKind::Trait(td), Some(tr)) = (&r.item(d.id).kind, r.traits.iter().find(|t| t.def == Some(d.id))) else { continue };
                for (mi, op) in td.methods.iter().enumerate() {
                    let Some(body) = &op.default_body else { continue };
                    out.push(Subject {
                        source: d.source,
                        name: &op.name,
                        is_std: d.is_std,
                        tco: FnAttrs::of(&op.attrs).tco,
                        body,
                        checked_after: false,
                        me: TcoSelf::Method(tr.id, mi as u32),
                    });
                }
            }
            _ => {}
        }
    }
    out
}

/// The local `fn`s declared anywhere in definition `d`.
fn local_fns_of<'a>(r: &'a Resolved, d: &crate::resolve::DefInfo) -> Vec<&'a crate::ast::FnDecl> {
    let mut fns = Vec::new();
    if matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
        if let Some(f) = r.fn_decl(d.id) {
            collect_local_fns_block(&f.body, &mut fns);
            for c in &f.contracts {
                collect_local_fns_expr(&c.expr, &mut fns);
            }
        }
        return fns;
    }
    match (&r.item(d.id).kind, d.kind) {
        (ItemKind::Trait(td), DefKind::Trait) => {
            for body in td.methods.iter().filter_map(|op| op.default_body.as_ref()) {
                collect_local_fns_block(body, &mut fns);
            }
        }
        (ItemKind::Let(l), DefKind::Let) => collect_local_fns_expr(&l.value, &mut fns),
        (ItemKind::Test(t), _) => collect_local_fns_block(&t.body, &mut fns),
        (ItemKind::Prop(p), _) => collect_local_fns_block(&p.body, &mut fns),
        _ => {}
    }
    fns
}

/// Does any function of the program promise `@tco`?
pub fn has_tco(r: &Resolved) -> bool {
    subjects(r).iter().any(|s| s.tco) || r.defs.iter().any(|d| local_fns_of(r, d).iter().any(|f| FnAttrs::of(&f.attrs).tco))
}

/// `E_TCO` for every recursive call of an `@tco` function (top-level `fn`,
/// `impl` method, trait default method, or local `fn`) that is not a self or
/// mutual tail call (or the last argument of a constructor in tail position,
/// compiled by tail recursion modulo cons).
pub fn check_program(r: &Resolved, typed: &Typed) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let g = r.graph_with_dispatch();
    for s in subjects(r).iter().filter(|s| s.tco) {
        push_tco_diags(&mut out, s.source, &s.marked(r), s.checked_after, s.non_tail_calls(r, typed, &g));
    }
    for d in &r.defs {
        check_local_tco_in_fns(r, typed, d.source, &local_fns_of(r, d), &mut out);
    }
    out
}

/// v0.4 `ker check --perf` (`tco_broken`): every recursive call of a user
/// function that is neither a self or mutual tail call nor the last
/// argument of a constructor in tail position (tail recursion modulo cons),
/// whether or not the function is marked `@tco`. Each entry is
/// `(function name, its source, the call's span, why it is not a loop)`.
pub fn non_tail_recursive_calls<'a>(r: &'a Resolved, typed: &Typed) -> Vec<(&'a str, crate::span::SourceId, Span, NotLoop)> {
    let g = r.graph_with_dispatch();
    let mut out = Vec::new();
    for s in subjects(r) {
        if s.is_std || matches!(s.me, TcoSelf::Def(d) if !g.is_recursive(d)) {
            continue;
        }
        for (span, why) in s.non_tail_calls(r, typed, &g) {
            out.push((s.name, s.source, span, why));
        }
    }
    out
}

/// Whether a value of this representation travels in a tail request word
/// (`KtTailWord`: an integer, a double, a pointer, a boxed value, or a
/// plain struct or tuple by value; rc2 Fable H5).
pub fn word_packable(rep: Rep) -> bool {
    !matches!(rep, Rep::Prompt | Rep::Token(_))
}

/// Most arguments a tail request carries (the emitted request is sized to
/// the program's widest one; rc2 Fable H5: no longer 8). rc3 (Fable M2):
/// 64 user arguments plus the hidden evidence parameter of an effectful
/// step, so the documented limit of 64 arguments holds.
pub const TAIL_REQ_MAX_ARGS: usize = 65;

/// Turns tail calls through closures into `TailCall(Closure(..))` (an owned
/// closure is consumed by it: the C driver drops it once the callee has
/// run), and direct tail calls into functions that make such calls into
/// `TailCall(Direct(..))`, so the C emitter's tail-request trampoline runs
/// every step of an indirect tail cycle in O(1) C stack.
pub fn form_indirect_tail_calls(funcs: &mut BTreeMap<Sym, Fun>, sigs: &[Signature]) {
    let packable = |fun: &Fun, args: &[V]| args.len() <= TAIL_REQ_MAX_ARGS && args.iter().all(|a| word_packable(fun.vals[a.index()].rep)) && args_loop_safe(fun, args);
    let names: Vec<Sym> = funcs.keys().cloned().collect();
    let mut closure_sites: BTreeMap<Sym, Vec<TailSite>> = BTreeMap::new();
    let mut direct_sites: BTreeMap<Sym, Vec<TailSite>> = BTreeMap::new();
    for name in &names {
        let fun = &funcs[name];
        if !loopable(fun, sigs) {
            continue;
        }
        for bi in 0..fun.blocks.len() {
            let Some(site) = closure_tail_site(fun, B(bi as u32)) else { continue };
            match site.callee.clone() {
                Target::Closure(..) if packable(fun, &site.args) => {
                    closure_sites.entry(name.clone()).or_default().push(site);
                }
                Target::Direct(g) if packable(fun, &site.args) => {
                    if funcs.get(&g).is_some_and(|gf| sigs[gf.sig.index()].params.iter().all(|p| p.mode != Mode::Borrowed) && sigs[gf.sig.index()].result == sigs[fun.sig.index()].result) {
                        direct_sites.entry(name.clone()).or_default().push(site);
                    }
                }
                _ => {}
            }
        }
    }
    // Functions on an indirect tail path: those with closure tail calls,
    // and those whose direct tail calls (formed here or already present,
    // like a known function's closure thunk) reach one.
    let mut bounce: BTreeSet<Sym> = closure_sites.keys().cloned().collect();
    loop {
        let mut changed = false;
        for name in &names {
            if bounce.contains(name) {
                continue;
            }
            let via_site = direct_sites.get(name).is_some_and(|ss| ss.iter().any(|s| matches!(&s.callee, Target::Direct(g) if bounce.contains(g))));
            let via_term = funcs[name].blocks.iter().any(|b| matches!(&b.end.0, Term::TailCall(Target::Direct(g), _) if bounce.contains(g)));
            if via_site || via_term {
                bounce.insert(name.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Apply every qualifying closure and direct tail-call site to a function
    // before compacting it: `compact` deletes unreachable blocks and renumbers
    // all remaining `B` and `V` indices, which would invalidate sites collected
    // before compaction.
    for name in &names {
        let mut sites = closure_sites.remove(name).unwrap_or_default();
        if let Some(ds) = direct_sites.remove(name) {
            sites.extend(ds.into_iter().filter(|s| matches!(&s.callee, Target::Direct(g) if bounce.contains(g))));
        }
        if sites.is_empty() {
            continue;
        }
        let fun = funcs.get_mut(name).expect("fun");
        for s in &sites {
            apply_site(fun, s);
        }
        compact(fun);
    }
}

/// Like [`tail_site`], but a closure callee owned by the caller may be
/// dropped after the call: the tail call consumes it instead.
fn closure_tail_site(fun: &Fun, b: B) -> Option<TailSite> {
    if let Some(s) = tail_site(fun, b) {
        return Some(s);
    }
    // Retry with the callee's own trailing drop removed from the cleanup.
    let blk = &fun.blocks[b.index()];
    let callee_v = match &blk.end.0 {
        Term::Invoke { callee: Target::Closure(v, _), .. } => *v,
        _ => match blk.insts.iter().rev().find(|(_, op, _)| matches!(op, Op::Call(..))) {
            Some((_, Op::Call(Target::Closure(v, _), _), _)) => *v,
            _ => return None,
        },
    };
    if fun.vals[callee_v.index()].mode != Mode::Owned {
        return None;
    }
    let mut probe = fun.clone();
    // Remove the callee's drops on the exit paths of this block only.
    let mut work: Vec<B> = match &blk.end.0 {
        Term::Invoke { ok, abort, .. } => vec![ok.0, abort.0],
        Term::Jump((t, _)) => vec![*t],
        _ => vec![],
    };
    let mut removed = 0;
    if let Some(k) = blk.insts.iter().rposition(|(_, op, _)| matches!(op, Op::Call(..))) {
        let before = probe.blocks[b.index()].insts.len();
        let tail: Vec<_> = probe.blocks[b.index()].insts.split_off(k + 1);
        let kept: Vec<_> = tail.into_iter().filter(|(_, op, _)| !matches!(op, Op::Drop(v) if *v == callee_v)).collect();
        removed += before - (k + 1) - kept.len();
        probe.blocks[b.index()].insts.extend(kept);
    }
    let mut seen = BTreeSet::new();
    while let Some(t) = work.pop() {
        if !seen.insert(t) || t == fun.entry {
            continue;
        }
        let tb = &mut probe.blocks[t.index()];
        let before = tb.insts.len();
        tb.insts.retain(|(_, op, _)| !matches!(op, Op::Drop(v) if *v == callee_v));
        removed += before - tb.insts.len();
        if let Term::Jump((n, _)) = &tb.end.0 {
            work.push(*n);
        }
    }
    if removed == 0 {
        return None;
    }
    let s = tail_site(&probe, b)?;
    // The drop removed must have run on every exit (once per path).
    let mut ok_drops = Vec::new();
    match &blk.end.0 {
        Term::Invoke { ok, abort, .. } => {
            let okb = &fun.blocks[ok.0.index()];
            let mut ab = Vec::new();
            if !exit_chain(fun, ok.0, okb.params.first().copied(), &mut ok_drops) || !exit_chain(fun, abort.0, None, &mut ab) {
                return None;
            }
            let count = |v: &[(Vec<V>, Op, SpanId)]| v.iter().filter(|(_, op, _)| matches!(op, Op::Drop(x) if *x == callee_v)).count();
            if count(&ok_drops) != 1 || count(&ab) != 1 {
                return None;
            }
        }
        _ => {
            let k = blk.insts.iter().rposition(|(_, op, _)| matches!(op, Op::Call(..)))?;
            let mut all: Vec<(Vec<V>, Op, SpanId)> = blk.insts[k + 1..].to_vec();
            if let Term::Jump((t, _)) = &blk.end.0 {
                let tb = &fun.blocks[t.index()];
                if !exit_chain(fun, *t, tb.params.first().copied(), &mut all) {
                    return None;
                }
            }
            if all.iter().filter(|(_, op, _)| matches!(op, Op::Drop(x) if *x == callee_v)).count() != 1 {
                return None;
            }
        }
    }
    Some(s)
}
