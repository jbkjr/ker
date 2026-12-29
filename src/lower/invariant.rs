//! Making a value of a type a program defines: [`Lowerer::construct`] is the
//! one place that builds a constructor of such a type, whatever source form
//! asks for it, and it checks the type's invariants first.
//!
//! Each clause is a function of its own over the fields it names, one for
//! each instance of the type, called at every construction. (Lowering
//! emits [`IrRhs::Construct`] itself only for values it needs of its own, of
//! `Option`, `Ordering` or a type it declares for a handler, and in the
//! wrapper of a constructor whose type has no invariant.)

use super::*;
use crate::ast::Invariant;
use crate::resolve::type_invariants;

impl<'r> Lowerer<'r> {
    /// Make a value of type `t` (`ty` in the Core IR) with constructor `c`
    /// and fields `args`, all computed already: first each invariant of the
    /// type is checked, in order, then the value exists.
    ///
    /// A failed check points at `at`, the construction, or at the clause
    /// when this code serves several constructions (`None`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn construct(&mut self, cx: &mut FnCx, c: CtorId, t: &Ty, ty: IrType, args: Vec<Atom>, at: Option<Span>, b: &mut Binds) -> Atom {
        self.check_invariants(cx, c, t, &args, at, b);
        let (tyidx, tag, _) = self.ctor_info(c);
        self.bind_rhs(cx, IrRhs::Construct { ty: tyidx, tag, args }, ty, b)
    }

    /// The type of the values that a constructor of type `inst`, at its use
    /// in `cx`, makes.
    pub(super) fn constructed(&self, cx: &FnCx, inst: &Ty) -> Ty {
        match self.conc(cx, inst) {
            Ty::Fn(_, ret, _) => *ret,
            t => t,
        }
    }

    /// Whether the type of constructor `c` has an invariant, `spec` or not.
    pub(super) fn has_invariants(&self, c: CtorId) -> bool {
        self.r.ty(self.r.ctor(c).type_id).def.is_some_and(|d| !type_invariants(self.r, d).is_empty())
    }

    fn check_invariants(&mut self, cx: &mut FnCx, c: CtorId, t: &Ty, args: &[Atom], at: Option<Span>, b: &mut Binds) {
        if !self.has_invariants(c) {
            return;
        }
        let r = self.r;
        let ti = r.ty(r.ctor(c).type_id);
        let (Some(d), Ty::Con(TyCon::Adt(_), targs)) = (ti.def, self.conc(cx, t)) else {
            return self.internal_error(cx, format!("a value of `{}` is made at no type of its own", ti.name));
        };
        for inv in type_invariants(r, d) {
            let proved = self.invariant_status.get(&inv.expr.id) == Some(&ContractStatus::Proved);
            // Erased: a `spec` clause in a release build, and one that is
            // always true, unless `verify-proved` asks for it.
            if inv.is_spec && self.release || proved && !self.verify_proved {
                continue;
            }
            let (func, fields) = self.invariant_fn(d, c, inv, &targs);
            let holds = self.bind_rhs(cx, IrRhs::CallDirect { func, args: fields.iter().map(|&i| args[i].clone()).collect() }, IrType::Bool, b);
            let (source, blame) = at.map_or((r.def(d).source.0, inv.span), |span| (cx.source, span));
            let kw = if inv.is_spec { "spec invariant" } else { "invariant" };
            let message = format!("invariant of `{}` failed: {kw} {}", ti.name, crate::fmt::expr_to_string(&inv.expr));
            let l = cx.fresh_typed(IrType::Unit);
            b.push((l, IrType::Unit, IrRhs::ContractCheck { kind: ContractKind::Invariant, cond: holds, message, source, blame, caller: None, spec: inv.is_spec, proved }));
        }
    }

    /// The function that computes the clause `inv` of the type `d` defines at
    /// the type arguments `targs`, and the fields of its constructor `c` the
    /// function takes: those the clause names.
    fn invariant_fn(&mut self, d: DefId, c: CtorId, inv: &'r Invariant, targs: &[Ty]) -> (FnId, Vec<usize>) {
        let key = (inv.expr.id, targs.iter().map(|t| self.canon(t)).collect::<Vec<_>>());
        if let Some(f) = self.invariant_fns.get(&key) {
            return f.clone();
        }
        let r = self.r;
        let ti = r.ty(r.ctor(c).type_id);
        let mut named: HashSet<NodeId> = HashSet::new();
        crate::totality::visit_expr(&inv.expr, &mut |x| {
            if let Some(Res::Local(RLocal(b))) = r.res.get(&x.id) {
                named.insert(*b);
            }
        });
        let fid = self.alloc_fn();
        let shown = targs.iter().map(|t| self.type_name(&self.ir(t))).collect::<Vec<_>>().join(", ");
        let name = self.unique(&format!("{}.invariant<{shown}>", ti.name));
        let mut cx = self.root_cx(d, &name);
        let vars = self.t.invariant_vars.get(&ti.id).map_or(&[][..], |v| v);
        cx.mono.extend(vars.iter().zip(targs).filter_map(|(v, t)| if let Ty::Rigid(v) = v { Some(((true, *v), t.clone())) } else { None }));
        let (mut fields, mut params) = (Vec::new(), Vec::new());
        for (i, ft) in self.fields_of(c, targs).iter().enumerate() {
            let Some(id) = r.field_binders.get(&(c, i)).filter(|id| named.contains(id)) else { continue };
            let ty = self.ir(ft);
            let l = cx.fresh_typed(ty.clone());
            cx.env.insert(*id, Bind::Local(l, ty.clone()));
            fields.push(i);
            params.push((l, ty));
        }
        self.invariant_fns.insert(key, (fid, fields.clone()));
        let body = self.tail(&mut cx, &inv.expr);
        self.set_fn(fid, name, Some(r.def(d).qualified.clone()), FnKind::Invariant, vec![], params, IrType::Bool, body, &cx, inv.span);
        (fid, fields)
    }
}
