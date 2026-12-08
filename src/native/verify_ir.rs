//! Check the ownership actions independently of the liveness calculation,
//! and the operand layouts the C emitter relies on independently of the
//! lowering that produced them.
use super::perceus::*;
use crate::core_ir::*;
use std::collections::BTreeMap;
type Tokens = BTreeMap<LocalId, usize>;
fn use_value(u: &Use, live: &mut Live) -> Result<(), String> {
    match u {
        Use::Move(l) if !live.remove(l) => Err(format!("move of dead local {l:?}")),
        Use::Dup(l) if !live.contains(l) => Err(format!("dup of dead local {l:?}")),
        Use::Constant(Atom::Local(l)) => Err(format!("untracked local {l:?}")),
        _ => Ok(()),
    }
}
/// Each operand must name exactly the corresponding original atom.
fn same_operands(us: &[Use], original: &[Atom]) -> Result<(), String> {
    if us.len() != original.len() {
        return Err("operand arity mismatch".into());
    }
    for (u, a) in us.iter().zip(original) {
        let matches = match (u, a) {
            (Use::Move(l) | Use::Dup(l), Atom::Local(x)) => l == x,
            (Use::Constant(Atom::Float(x)), Atom::Float(y)) => x.to_bits() == y.to_bits(),
            (Use::Constant(x), y) => x == y,
            _ => false,
        };
        if !matches {
            return Err("operand identity mismatch".into());
        }
    }
    Ok(())
}
struct Ctx<'a> {
    p: &'a Program,
    f: &'a Function,
}
impl Ctx<'_> {
    fn callee(&self, g: FnId) -> Result<&Function, String> {
        self.p
            .functions
            .get(g.index())
            .ok_or_else(|| format!("bad function id {}", g.0))
    }
    /// The handler layout the emitter slices operands by: state, body
    /// captures, return captures, then each clause's captures in op order.
    fn handler(&self, h: &Handler) -> Result<(), String> {
        let ns = h.state.is_some() as usize;
        let body = self.callee(h.body.func)?;
        if body.captures.len() != h.body.captures.len() || !body.params.is_empty() {
            return Err("handler body layout mismatch".into());
        }
        if let Some(r) = &h.ret {
            let g = self.callee(r.func)?;
            if g.captures.len() != r.captures.len() || g.params.len() != 1 + ns {
                return Err("handler return layout mismatch".into());
            }
        }
        let eff = self
            .p
            .effects
            .get(h.effect.index())
            .ok_or("handler for unknown effect")?;
        if h.clauses.len() != eff.ops.len() {
            return Err("handler does not cover every operation".into());
        }
        for (i, c) in h.clauses.iter().enumerate() {
            let g = self.callee(c.handler.func)?;
            if c.op as usize != i
                || g.kind != FnKind::HandlerClause
                || g.captures.len() != c.handler.captures.len()
                || g.params.len() != eff.ops[i].params.len() + 1 + ns
            {
                return Err("handler clause layout mismatch".into());
            }
        }
        Ok(())
    }
    fn rhs(&self, rhs: &IrRhs) -> Result<(), String> {
        match rhs {
            IrRhs::Resume { .. } => Err("resume outside tail position".into()),
            IrRhs::CallDirect { func, args } => {
                let g = self.callee(*func)?;
                if g.captures.len() + g.params.len() != args.len() {
                    return Err("direct call arity mismatch".into());
                }
                Ok(())
            }
            IrRhs::MakeClosure { func, captures } => {
                if self.callee(*func)?.captures.len() != captures.len() {
                    return Err("closure capture arity mismatch".into());
                }
                Ok(())
            }
            IrRhs::Handle(h) => self.handler(h),
            _ => Ok(()),
        }
    }
    /// Walks a `let` chain in a loop; only nested expressions and switch
    /// arms recurse.
    fn check(&self, mut e: &Expr, mut live: Live, mut tokens: Tokens, keep: &Live) -> Result<(), String> {
        loop {
            for l in &e.drops {
                if !live.remove(l) {
                    return Err(format!("drop of dead local {l:?}"));
                }
            }
            if let Some(DropReuse(l, t, n)) = e.drop_reuse {
                if !live.remove(&l) || n == 0 || tokens.insert(t, n).is_some() {
                    return Err("invalid DropReuse of local".into());
                }
            }
            match &e.node {
                Node::Return(u) => {
                    use_value(u, &mut live)?;
                    if &live != keep || !tokens.is_empty() {
                        return Err("unbalanced return/join".into());
                    }
                }
                Node::Loop(us, args) => {
                    if args.len() != self.f.captures.len() + self.f.params.len() {
                        return Err("self tail call arity mismatch".into());
                    }
                    same_operands(us, args)?;
                    for u in us {
                        use_value(u, &mut live)?;
                    }
                    if !live.is_empty() || !tokens.is_empty() || !keep.is_empty() {
                        return Err("unbalanced self-tail call".into());
                    }
                }
                Node::Resume(us, args) => {
                    if !matches!(self.f.kind, FnKind::HandlerClause | FnKind::Join) {
                        return Err("resume outside a handler clause or join".into());
                    }
                    if !(2..=3).contains(&args.len()) {
                        return Err("resume arity mismatch".into());
                    }
                    same_operands(us, args)?;
                    for u in us {
                        use_value(u, &mut live)?;
                    }
                    if !live.is_empty() || !tokens.is_empty() || !keep.is_empty() {
                        return Err("unbalanced resume".into());
                    }
                }
                Node::Let {
                    var,
                    rhs,
                    operands,
                    nested,
                    reuse,
                    body,
                } => {
                    self.rhs(rhs)?;
                    let original = super::perceus::operands(rhs);
                    same_operands(operands, &original)?;
                    for u in operands {
                        use_value(u, &mut live)?;
                    }
                    match (nested, rhs) {
                        (Some((sub, across)), IrRhs::Expr(_)) => {
                            self.check(sub, live, Tokens::new(), across)?;
                            live = across.clone();
                        }
                        (None, IrRhs::Expr(_)) | (Some(_), _) => {
                            return Err("nested expression mismatch".into())
                        }
                        (None, _) => {}
                    }
                    if let Some(AllocReuse(t)) = reuse {
                        if !matches!((tokens.remove(t),rhs),(Some(n),IrRhs::Construct{args,..}) if n==args.len())
                        {
                            return Err("invalid AllocReuse".into());
                        }
                    }
                    if !live.insert(*var) {
                        return Err("overwritten live local".into());
                    }
                    e = body;
                    continue;
                }
                Node::Switch {
                    scrut,
                    arms,
                    default,
                } => {
                    if matches!(scrut, Atom::Local(l) if !live.contains(l)) {
                        return Err("switch on dead local".into());
                    }
                    for a in arms {
                        let mut ls = live.clone();
                        let mut ts = tokens.clone();
                        if !a.bindings.is_empty() {
                            let fields = match &a.pat {
                                SwitchPat::Ctor { ty, tag } => self
                                    .p
                                    .types
                                    .get(ty.index())
                                    .and_then(|t| t.ctors.get(*tag as usize))
                                    .map(|c| c.fields.len()),
                                _ => None,
                            };
                            if fields != Some(a.bindings.len()) {
                                return Err("arm bindings do not match a constructor".into());
                            }
                        }
                        if a.split.consume() && !matches!(scrut, Atom::Local(l) if ls.remove(l)) {
                            return Err("invalid DecRef".into());
                        }
                        if let Some(t) = a.split.token() {
                            if !a.split.consume()
                                || a.bindings.is_empty()
                                || ts.insert(t, a.bindings.len()).is_some()
                            {
                                return Err("invalid DropReuse".into());
                            }
                        }
                        for l in a.bindings.iter().flatten() {
                            if !ls.insert(*l) {
                                return Err("overwritten switch binding".into());
                            }
                        }
                        self.check(&a.body, ls, ts, keep)?;
                    }
                    if let Some(d) = default {
                        self.check(d, live, tokens, keep)?;
                    }
                    // No-match and trap paths exit through emitted cleanup that
                    // drops exactly the locals live here and frees every token.
                }
                Node::Trap(_) => {}
            }
            return Ok(());
        }
    }
}
pub(super) fn verify(p: &Program, f: &Function, ir: &Ownership) -> Result<(), String> {
    let mut drops = Live::new();
    let mut tokens = Live::new();
    for action in &ir.cleanup {
        let (set, l) = match action {
            Cleanup::Drop(l) => (&mut drops, l),
            Cleanup::FreeToken(l) => (&mut tokens, l),
        };
        if l.0 >= f.num_locals || !set.insert(*l) {
            return Err("invalid exceptional cleanup slot".into());
        }
    }
    let mut expected = Live::new();
    token_slots(&ir.body, &mut expected);
    if drops.len() != f.num_locals as usize || tokens != expected {
        return Err("incomplete exceptional cleanup".into());
    }
    Ctx { p, f }.check(
        &ir.body,
        f.captures
            .iter()
            .chain(&f.params)
            .map(|(l, _)| *l)
            .collect(),
        Tokens::new(),
        &Live::new(),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    fn program(src: &str) -> Program {
        let checked = crate::driver::check_str("ownership.ker", src);
        assert!(checked.ok(), "{}", checked.render());
        crate::lower::lower_program(&checked).unwrap()
    }
    const REVERSE: &str = r#"use std::list::{List, Cons, Nil}
fn reverse(xs: List[Int], acc: List[Int]) -> List[Int] {
    match xs { Nil => acc, Cons(h,t) => reverse(t,Cons(h,acc)) }
}
fn main() -> Unit ! {Console} { println(show(reverse(Cons(1,Nil),Nil))) }
"#;
    const HANDLER: &str = r#"
effect Ask { ask(x: Int) -> Int, }
fn body() -> Int ! {Ask} { ask(1) + ask(2) }
fn main() -> Unit ! {Console} {
    let n = 5;
    let v = handle body() state s = 0 {
        return(x) => x + s + n,
        ask(x) => {
            s = s + 1
            resume(x + n)
        }
    };
    println(show(v))
}
"#;
    fn find<'a>(e: &'a mut Expr, pred: &dyn Fn(&Node) -> bool) -> Option<&'a mut Expr> {
        if pred(&e.node) {
            return Some(e);
        }
        match &mut e.node {
            Node::Let { nested, body, .. } => {
                if let Some((n, _)) = nested {
                    if let Some(x) = find(n, pred) {
                        return Some(x);
                    }
                }
                find(body, pred)
            }
            Node::Switch { arms, default, .. } => {
                for a in arms {
                    if let Some(x) = find(&mut a.body, pred) {
                        return Some(x);
                    }
                }
                default.as_mut().and_then(|d| find(d, pred))
            }
            _ => None,
        }
    }
    fn ok(p: &Program, f: &Function) -> Ownership {
        let ir = function(f, true);
        verify(p, f, &ir).unwrap();
        ir
    }
    fn rejects(p: &Program, f: &Function, ir: &Ownership, why: &str) {
        let e = verify(p, f, ir).expect_err(why);
        assert!(e.contains(why), "expected {why:?}, got {e:?}");
    }
    #[test]
    fn ownership_dump_has_loop_reuse_and_exception_cleanup() {
        let p = program(REVERSE);
        let f = p.find_function("reverse").unwrap();
        let ir = super::super::perceus::dump(f, true);
        for op in ["DropReuse", "AllocReuse", "FreeToken", "Loop"] {
            assert!(ir.contains(op), "{op}: {ir}");
        }
        let ir = super::super::perceus::dump(f, false);
        assert!(!ir.contains("AllocReuse") && !ir.contains("FreeToken"));
        ok(&p, f);
    }
    #[test]
    fn rejects_dead_move_and_unconsumed_token() {
        let p = program(REVERSE);
        let f = p.find_function("reverse").unwrap();
        let cx = Ctx { p: &p, f };
        let l = LocalId(0);
        let e = Expr {
            drops: [l].into_iter().collect(),
            drop_reuse: None,
            node: Node::Return(Use::Move(l)),
        };
        assert!(cx.check(&e, [l].into_iter().collect(), Tokens::new(), &Live::new()).is_err());
        let e = Expr {
            drops: Live::new(),
            drop_reuse: None,
            node: Node::Return(Use::Constant(Atom::Unit)),
        };
        assert!(cx
            .check(&e, Live::new(), [(l, 2)].into_iter().collect(), &Live::new())
            .is_err());
    }
    #[test]
    fn rejects_broken_loop_operands() {
        let p = program(REVERSE);
        let f = p.find_function("reverse").unwrap();
        let is_loop = |n: &Node| matches!(n, Node::Loop(..));
        let mut ir = ok(&p, f);
        if let Node::Loop(us, _) = &mut find(&mut ir.body, &is_loop).unwrap().node {
            us.pop();
        }
        rejects(&p, f, &ir, "operand arity mismatch");
        let mut ir = ok(&p, f);
        if let Node::Loop(_, args) = &mut find(&mut ir.body, &is_loop).unwrap().node {
            args.pop();
        }
        rejects(&p, f, &ir, "self tail call arity mismatch");
        let mut ir = ok(&p, f);
        if let Node::Loop(us, _) = &mut find(&mut ir.body, &is_loop).unwrap().node {
            us.swap(0, 1);
        }
        rejects(&p, f, &ir, "operand identity mismatch");
    }
    #[test]
    fn rejects_broken_resume() {
        let p = program(HANDLER);
        let clause = p
            .functions
            .iter()
            .find(|f| f.kind == FnKind::HandlerClause)
            .unwrap();
        let is_resume = |n: &Node| matches!(n, Node::Resume(..));
        let mut ir = ok(&p, clause);
        if let Node::Resume(us, args) = &mut find(&mut ir.body, &is_resume).unwrap().node {
            us.truncate(1);
            args.truncate(1);
        }
        rejects(&p, clause, &ir, "resume arity mismatch");
        let mut ir = ok(&p, clause);
        if let Node::Resume(us, _) = &mut find(&mut ir.body, &is_resume).unwrap().node {
            us[0] = Use::Constant(Atom::Unit);
        }
        rejects(&p, clause, &ir, "operand identity mismatch");
        // The same tail resume grafted into an ordinary function.
        let resume = find(&mut ok(&p, clause).body, &is_resume)
            .map(|e| std::mem::replace(&mut e.node, Node::Trap(IrExpr::Atom(Atom::Unit))))
            .unwrap();
        let f = p.find_function("body").unwrap();
        let mut ir = ok(&p, f);
        ir.body.node = resume;
        rejects(&p, f, &ir, "resume outside a handler clause or join");
        // A resume bound by an ordinary let (non-tail) is never emitted.
        let mut ir = ok(&p, clause);
        let e = find(&mut ir.body, &is_resume).unwrap();
        let Node::Resume(us, args) = std::mem::replace(&mut e.node, Node::Trap(IrExpr::Atom(Atom::Unit))) else {
            unreachable!()
        };
        e.node = Node::Let {
            var: LocalId(clause.num_locals - 1),
            rhs: IrRhs::Resume {
                k: args[0].clone(),
                args: args[1..].to_vec(),
            },
            operands: us,
            nested: None,
            reuse: None,
            body: Box::new(Expr {
                drops: Live::new(),
                drop_reuse: None,
                node: Node::Return(Use::Constant(Atom::Unit)),
            }),
        };
        rejects(&p, clause, &ir, "resume outside tail position");
    }
    #[test]
    fn rejects_broken_handle_layout() {
        let mut p = program(HANDLER);
        let main = p.find_function("main").unwrap().id;
        let is_handle = |n: &Node| matches!(n, Node::Let { rhs: IrRhs::Handle(_), .. });
        let mut ir = ok(&p, p.function(main));
        // Point the body closure at a function with a different capture count.
        let other = p.find_function("body").unwrap().id;
        if let Node::Let { rhs: IrRhs::Handle(h), .. } = &mut find(&mut ir.body, &is_handle).unwrap().node {
            h.ret.as_mut().unwrap().func = other;
        }
        rejects(&p, p.function(main), &ir, "handler return layout mismatch");
        let mut ir = ok(&p, p.function(main));
        if let Node::Let { rhs: IrRhs::Handle(h), .. } = &mut find(&mut ir.body, &is_handle).unwrap().node {
            h.clauses[0].op = 1;
        }
        rejects(&p, p.function(main), &ir, "handler clause layout mismatch");
        // A clause function that gained a capture no longer matches.
        let mut ir = ok(&p, p.function(main));
        let clause = p.functions.iter().position(|f| f.kind == FnKind::HandlerClause).unwrap();
        p.functions[clause].captures.push((LocalId(999), IrType::Int));
        if let Node::Let { rhs: IrRhs::Handle(h), .. } = &mut find(&mut ir.body, &is_handle).unwrap().node {
            h.clauses[0].handler.func = FnId(clause as u32);
        }
        rejects(&p, p.function(main), &ir, "handler clause layout mismatch");
    }
    #[test]
    fn rejects_zero_arity_arm_token() {
        let p = program(REVERSE);
        let f = p.find_function("reverse").unwrap();
        let is_switch = |n: &Node| matches!(n, Node::Switch { .. });
        let mut ir = ok(&p, f);
        let Node::Switch { arms, .. } = &mut find(&mut ir.body, &is_switch).unwrap().node else {
            unreachable!()
        };
        // Reuse the Cons arm's token slot so the cleanup set stays complete.
        let token = arms.iter().find_map(|a| a.split.token()).unwrap();
        let nil = arms.iter_mut().find(|a| a.bindings.is_empty()).unwrap();
        nil.split = Split::DropReuse(token);
        rejects(&p, f, &ir, "invalid DropReuse");
    }
}
