//! Monomorphization: declarations, roots and the instance work queue,
//! type specialization to Core IR types, instance limits, globals, trait
//! default methods and core-trait impl tables.

use super::*;
use super::handlers::ThrowAs;

impl<'r> Lowerer<'r> {
    // -----------------------------------------------------------------------
    // Declarations

    pub(super) fn declare(&mut self) {
        let r = self.r;
        self.tp = crate::tensor::lang::TensorParams::find(r, &self.t.ctor_schemes, &self.t.op_schemes);
        for ti in &r.types {
            if ti.builtin.is_some() {
                continue;
            }
            let id = TypeIdx(self.prog.types.len() as u32);
            self.type_map.insert(ti.id, id);
            let nested = self.t.nested_types.get(&ti.id).cloned();
            self.prog.types.push(TypeDef { id, name: ti.name.clone(), params: ti.params.clone(), ctors: vec![], is_std: r.modules[ti.module].is_std(), nested });
            if let Some(f) = crate::ffi::foreign_ty(r, ti) {
                self.prog.ffi.foreign_types.insert(id.0, f);
            }
        }
        for ti in &r.types {
            let Some(&id) = self.type_map.get(&ti.id) else { continue };
            let tensor = self.tp.type_flags(ti.id);
            let ctors = ti
                .ctors
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let fields = match &self.t.ctor_schemes[c.index()].ty {
                        Ty::Fn(fs, _, _) => fs.iter().map(|f| self.decl_ty(f, usize::MAX, &tensor)).collect(),
                        _ => vec![],
                    };
                    CtorDef { name: r.ctor(*c).name.clone(), tag: i as u32, fields, field_names: r.ctor(*c).field_names.clone(), is_struct: ti.is_struct }
                })
                .collect();
            self.prog.types[id.index()].ctors = ctors;
        }
        for e in &r.effects {
            // `Diverge` has no runtime presence; captured `var`s (TT-2B)
            // get a synthetic scoped effect per declaration instead of
            // `LocalState`.
            if e.is_div || e.id == r.local_state_effect {
                continue;
            }
            let id = EffectIdx(self.prog.effects.len() as u32);
            self.effect_map.insert(e.id, id);
            let np = e.params.len();
            let tensor = self.tp.effect_flags(e.id);
            let mut unbounded = Vec::new();
            let ops = e
                .ops
                .iter()
                .enumerate()
                .map(|(k, o)| {
                    let (params, ret) = match &self.t.op_schemes[o.index()].ty {
                        Ty::Fn(ps, ret, _) => (ps.iter().map(|p| self.decl_ty(p, np, &tensor)).collect(), self.decl_ty(ret, np, &tensor)),
                        _ => (vec![], IrType::Erased),
                    };
                    let m = r.op(*o).kind;
                    if m == crate::ast::OpMod::Multi {
                        let finite = match &self.t.op_schemes[o.index()].ty {
                            Ty::Fn(_, ret, _) => finite_ty(r, ret),
                            _ => false,
                        };
                        if !finite {
                            unbounded.push((id.0, k as u32));
                        }
                    }
                    OpDef { name: r.op(*o).name.clone(), params, ret, multi: m == crate::ast::OpMod::Multi, abort: m == crate::ast::OpMod::Abort }
                })
                .collect();
            if e.name == "Throw" && r.modules[e.module].is_std() {
                self.std_throw = Some(e.id);
                self.prog.throw_effect = Some(id);
            }
            self.prog.effects.push(EffectDef { id, name: e.name.clone(), params: e.params.clone(), ops, host: e.host, cap: e.is_cap, is_std: r.modules[e.module].is_std() });
            self.unbounded_multi.extend(unbounded);
        }
    }

    /// Declaration types: `Gen(i)` becomes `Param(i)` when `i < params`,
    /// or `ParamValue(i)` where a value of tensor parameter `i` is meant.
    fn decl_ty(&self, t: &Ty, params: usize, tensor: &[bool]) -> IrType {
        let mapped = t.map_vars(&mut |x| match x {
            Ty::Gen(i) if (*i as usize) < params => None,
            Ty::Gen(_) => Some(Ty::Error),
            _ => None,
        });
        self.ir_with(&mapped, &|t| match t {
            Ty::Gen(i) if tensor.get(*i as usize) == Some(&true) => Some(IrType::ParamValue(*i)),
            Ty::Gen(i) => Some(IrType::Param(*i)),
            _ => None,
        })
    }

    pub(super) fn roots(&mut self) {
        let r = self.r;
        // Globals in dependency order (including what trait dispatch runs).
        for scc in &r.graph_with_dispatch().sccs {
            for d in scc {
                if r.def(*d).kind == DefKind::Let && !r.def(*d).is_std {
                    self.global(*d);
                }
            }
        }
        let entry = r.entry_module();
        if let Some(ValueRef::Def(m)) = r.scopes[entry].values.get("main").copied() {
            if r.def(m).kind == DefKind::Fn && r.def(m).module == entry {
                let args = self.default_args(m);
                let fid = self.instance(m, args);
                self.prog.entry = Some(fid);
            }
        }
        if self.shared_exports {
            for d in &r.defs {
                if d.is_std
                    || d.kind != DefKind::Fn
                    || d.module != entry
                    || crate::resolve::is_synthetic_name(&d.name)
                    || r.scopes[entry].values.get("main").copied() == Some(ValueRef::Def(d.id))
                {
                    continue;
                }
                let generic = self.t.schemes.get(&d.id).is_some_and(|sc| sc.kinds.iter().any(|k| *k != Kind::EffectRow));
                if !generic {
                    let args = self.default_args(d.id);
                    let fid = self.instance(d.id, args.clone());
                    self.record_export_handle_spec(d.id, &args, fid);
                    self.prog.exports.push(fid);
                }
            }
        }
        for d in self.extra_roots.clone() {
            let args = self.default_args(d);
            let fid = self.instance(d, args.clone());
            self.record_export_handle_spec(d, &args, fid);
            if !self.prog.exports.contains(&fid) {
                self.prog.exports.push(fid);
            }
        }
        // Every non-generic `@exact` and `@kernel` function and its own
        // parameter defaults, so the checks on what it runs
        // (`tensor_attrs::check_instances`) hold whether or not anything
        // calls it.
        let generic = |d: DefId| self.t.schemes.get(&d).is_some_and(|sc| sc.kinds.iter().any(|k| *k != Kind::EffectRow));
        let mut attributed = Vec::new();
        for d in &r.defs {
            if r.fn_decl(d.id).is_none_or(|f| f.ext.is_some()) || !matches!(d.kind, DefKind::Fn | DefKind::ImplMethod) {
                continue;
            }
            if !generic(d.id) && [AttrKind::Exact, AttrKind::Kernel].into_iter().any(|k| r.promise(CallableId::Def(d.id), k).is_some()) {
                attributed.push(d.id);
                attributed.extend(r.owned_defaults(CallableId::Def(d.id)).into_iter().filter(|&h| !generic(h)));
            }
        }
        for d in attributed {
            let args = self.default_args(d);
            self.instance(d, args);
        }
        for d in &r.defs {
            // The prelude's and the embedded `std::*` modules' own tests are
            // the library's, not the program's.
            if d.is_std || r.modules[d.module].path.first().is_some_and(|s| s == crate::resolve::STD_MODULE) {
                continue;
            }
            match (&d.kind, &r.item(d.id).kind) {
                (DefKind::Test, ItemKind::Test(t)) => {
                    let mut cx = self.root_cx(d.id, "test");
                    let fid = self.alloc_fn();
                    let name = self.unique(&format!("test#{}", self.prog.tests.len()));
                    cx.name = name.clone();
                    let body = self.fn_block(&mut cx, &t.body, IrType::Unit);
                    self.set_fn(fid, name, Some(format!("test {:?}", t.name)), FnKind::Test, vec![], vec![], IrType::Unit, body, &cx, d.span);
                    self.prog.tests.push(TestDef { name: t.name.clone(), func: fid, source: d.source.0, span: d.span, itest: t.itest });
                }
                (DefKind::Prop, ItemKind::Prop(p)) => {
                    let mut cx = self.root_cx(d.id, "prop");
                    let fid = self.alloc_fn();
                    let name = self.unique(&format!("prop#{}", self.prog.props.len()));
                    cx.name = name.clone();
                    let mut params = Vec::new();
                    for prm in &p.params {
                        if let (Some(tr), Some(st)) = (self.r.trait_named("Arbitrary"), self.t.binder_types.get(&prm.id)) {
                            if self.t.mentions_core_override(self.r, tr, &self.t.subst.zonk(st), false) {
                                self.diags.push(
                                    Diagnostic::error("E_UNSUPPORTED_RUNTIME", d.source, prm.span, "`ker test` generates property inputs from their types and doesn't run hand-written `Arbitrary` impls yet.")
                                        .with_hint("Take inputs of types that derive `Arbitrary`, and build the value inside the property."),
                                );
                            }
                        }
                        let ty = self.binder_ty(&cx, prm.id);
                        let l = cx.fresh_typed(ty.clone());
                        cx.env.insert(prm.id, Bind::Local(l, ty.clone()));
                        params.push((l, ty));
                    }
                    // What the checker chose: each generated collection is
                    // built by its `from_array`.
                    let mut collections = Vec::new();
                    for c in self.t.prop_collections.get(&d.id).into_iter().flatten() {
                        if let Some(f) = self.collection_ctor(&cx, c) {
                            collections.push((self.ir(c), f));
                        }
                    }
                    let invariants = self.input_invariants(&cx, d.id);
                    let ret = match (&p.law, &p.body.tail) {
                        (Some(l), Some(t)) if l.is_effect => self.ety(&cx, t),
                        _ => IrType::Bool,
                    };
                    let ret_body = ret.clone();
                    let body = self.with_param_pats(&mut cx, &p.params, Box::new(move |s: &mut Lowerer<'r>, c: &mut FnCx| s.fn_block(c, &p.body, ret_body)));
                    let ptys = params.iter().map(|(_, t)| t.clone()).collect();
                    self.set_fn(fid, name, Some(format!("prop {:?}", p.name)), FnKind::Prop, vec![], params, ret, body, &cx, d.span);
                    self.prog.props.push(PropDef { name: p.name.clone(), func: fid, params: ptys, param_names: p.params.iter().map(|x| x.name.clone()).collect(), collections, invariants, source: d.source.0, span: d.span, law: p.law.clone() });
                }
                _ => {}
            }
        }
        // An effect law compares its values with every hand-written `Eq`
        // impl that has no type parameters (`Machine::law_equal_for`),
        // whatever else the program compares.
        if let (true, Some(eq)) = (self.prog.props.iter().any(|p| p.law.as_ref().is_some_and(|l| l.is_effect)), r.trait_named("Eq")) {
            for i in r.impls.iter().filter(|i| i.trait_id == Some(eq)) {
                if let Some(head) = self.t.impl_heads.get(&i.id).filter(|h| h.kinds.is_empty()) {
                    self.core_site(eq, CoreTrait::Eq, &head.ty, false);
                }
            }
        }
    }

    pub(super) fn drain(&mut self) {
        while let Some(p) = self.queue.pop_front() {
            if !self.diags.is_empty() {
                return;
            }
            self.lower_instance(p);
        }
    }

    /// Report `E_MONO_LIMIT` for `d` (once) and return a stand-in function;
    /// the program is rejected, so no further instances are created.
    fn mono_limit(&mut self, d: DefId, why: String) -> FnId {
        if let Some(f) = self.mono_failed {
            return f;
        }
        let di = self.r.def(d);
        self.diags.push(
            Diagnostic::error("E_MONO_LIMIT", di.source, di.span, format!("`{}` {}. Ker compiles generic code by specialization, so recursion must call itself at the same (or bounded) types.", di.name, why))
                .with_hint("Make the recursion monomorphic (call itself at the same types), or wrap the growing value in a data type."),
        );
        self.queue.clear();
        let f = self.alloc_fn();
        self.mono_failed = Some(f);
        f
    }

    pub(super) fn root_cx(&self, d: DefId, name: &str) -> FnCx {
        FnCx { name: name.to_string(), def: d, callable: Some(CallableId::Def(d)), source: self.r.def(d).source.0, next: 0, env: HashMap::new(), mono: HashMap::new(), measures: Vec::new(), fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new(), local_tys: HashMap::new(), ev_applied: HashSet::new() }
    }

    pub(super) fn alloc_fn(&mut self) -> FnId {
        let id = FnId(self.prog.functions.len() as u32);
        self.prog.functions.push(Function {
            id,
            name: String::new(),
            origin: None,
            kind: FnKind::Def,
            captures: vec![],
            params: vec![],
            ret: IrType::Unit,
            body: IrExpr::Atom(Atom::Unit),
            num_locals: 0,
            source: 0,
            span: Span::DUMMY,
            fbip: None,
            tco: false,
        });
        id
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn set_fn(&mut self, fid: FnId, name: String, origin: Option<String>, kind: FnKind, captures: Vec<(LocalId, IrType)>, params: Vec<(LocalId, IrType)>, ret: IrType, body: IrExpr, cx: &FnCx, span: Span) {
        if let Some(c) = cx.callable {
            self.callables.insert(fid, c);
        }
        self.prog.functions[fid.index()] = Function { id: fid, name, origin, kind, captures, params, ret, body, num_locals: cx.next, source: cx.source, span, fbip: None, tco: false };
    }

    pub(super) fn unique(&mut self, base: &str) -> String {
        let n = self.names.entry(base.to_string()).or_insert(0);
        *n += 1;
        if *n == 1 {
            base.to_string()
        } else {
            format!("{}~{}", base, *n - 1)
        }
    }

    pub(super) fn child_name(&mut self, parent: &str, suffix: &str) -> String {
        let key = format!("{}#{}", parent, suffix);
        let n = self.names.entry(key.clone()).or_insert(0);
        *n += 1;
        format!("{}{}", key, *n)
    }

    // -----------------------------------------------------------------------
    // Types

    /// Apply the instance substitution; leftover unification variables
    /// default to `Unit` (rows to `{}`); leftover rigid variables stay (they
    /// become `Erased`).
    pub(super) fn conc(&self, cx: &FnCx, t: &Ty) -> Ty {
        let s = &self.t.subst;
        let z = s.zonk(t);
        z.map_vars(&mut |x| match x {
            Ty::Var(v) => Some(match cx.mono.get(&(false, *v)) {
                Some(t) => t.clone(),
                None => match s.var_kind(*v) {
                    Kind::RecordRow | Kind::EffectRow => Ty::RowEmpty,
                    Kind::Type => Ty::unit(),
                },
            }),
            Ty::Rigid(v) => cx.mono.get(&(true, *v)).cloned(),
            _ => None,
        })
    }

    pub(super) fn ir(&self, t: &Ty) -> IrType {
        self.ir_with(t, &|_| None)
    }

    /// v0.8 `Tensor[t, s]`: its dtype and static dims, or a `TensorOf` in
    /// a declaration whose parameter they mention.
    fn tensor_ir(&self, args: &[Ty], leaf: &dyn Fn(&Ty) -> Option<IrType>) -> IrType {
        let arg = |i: usize| args.get(i).map(|x| self.tensor_arg_ir(x, leaf)).unwrap_or(IrType::Erased);
        IrType::tensor_of(arg(0), arg(1))
    }

    /// A tensor's dtype or shape, or the argument of a tensor parameter:
    /// what a tensor needs from it, the exact dtype and each index set's
    /// size, which the value types (`F32`, `Int`) erase. A declaration's
    /// parameter here stands for its whole argument.
    fn tensor_arg_ir(&self, t: &Ty, leaf: &dyn Fn(&Ty) -> Option<IrType>) -> IrType {
        use crate::tensor::lang::{axis_dim, dtype_of_ty, is_axis_set};
        if let Some(x) = leaf(t) {
            return match x {
                IrType::ParamValue(i) => IrType::Param(i),
                x => x,
            };
        }
        if let Some(d) = dtype_of_ty(t) {
            return IrType::Dtype(d);
        }
        match t {
            Ty::Tuple(items) if !items.is_empty() => IrType::Tuple(items.iter().map(|x| self.tensor_arg_ir(x, leaf)).collect()),
            x if is_axis_set(self.r, x) => IrType::IndexSet(axis_dim(self.r, x), Box::new(self.ir_with(x, leaf))),
            x => self.ir_with(x, leaf),
        }
    }

    /// Lower a record row (`Ty::RowEmpty` / `Ty::RowExt` / `Ty::Gen`) to a
    /// closed `IrType::Record` or declaration-only `IrType::OpenRecord`.
    pub(super) fn record_row_ir(&self, row: &Ty, leaf: &dyn Fn(&Ty) -> Option<IrType>) -> IrType {
        let (labels, tail) = row.row_parts();
        let mut fs: Vec<(String, IrType)> = labels
            .into_iter()
            .map(|(l, a)| (label_display(&l).to_string(), a.first().map(|x| self.ir_with(x, leaf)).unwrap_or(IrType::Erased)))
            .collect();
        fs.sort_by(|a, b| a.0.cmp(&b.0));
        if let Some(IrType::Param(i)) = leaf(&tail) {
            IrType::OpenRecord(fs, i)
        } else {
            IrType::Record(fs)
        }
    }

    /// The one lowering of an argument of a data type.
    fn adt_arg_ir(&self, tid: TypeId, idx: usize, arg: &Ty, leaf: &dyn Fn(&Ty) -> Option<IrType>) -> IrType {
        if self.r.types[tid.index()].param_kinds.get(idx) == Some(&Kind::RecordRow) {
            if let Some(x) = leaf(arg) {
                return x;
            }
            return self.record_row_ir(arg, leaf);
        }
        if self.tp.of_type(tid, idx) {
            return self.tensor_arg_ir(arg, leaf);
        }
        self.ir_with(arg, leaf)
    }

    /// Argument `idx` of effect `eff` in a label: [`Lowerer::effect_arg_ir_with`]
    /// after `label_view`, which gives every site the same `()` for the
    /// parts the running program keeps nothing of.
    fn label_ir(&self, eff: crate::resolve::EffectId, idx: usize, arg: &Ty, leaf: &dyn Fn(&Ty) -> Option<IrType>) -> IrType {
        self.effect_arg_ir_with(eff, idx, &self.label_view(arg), leaf)
    }

    /// `t` with each variable that marks a scope
    /// ([`crate::infer::Typed::scope_vars`]: a device session, a named handler,
    /// an opened directory, a captured `var`) and each data type's argument
    /// that keeps nothing ([`crate::tensor::lang::LabelArg::Nothing`]: an
    /// effect row, a `DeviceTensor`'s session) replaced by `()`: they stand for
    /// no values, and lowering has no type to give them.
    fn label_view(&self, t: &Ty) -> Ty {
        let view = |xs: &[Ty]| xs.iter().map(|x| self.label_view(x)).collect::<Vec<_>>();
        match t {
            Ty::Rigid(v) if self.t.scope_vars.contains(v) => Ty::unit(),
            Ty::Con(TyCon::Adt(tid), args) => {
                let nothing = |i: usize| self.tp.type_arg(self.r, *tid, i) == crate::tensor::lang::LabelArg::Nothing;
                Ty::Con(TyCon::Adt(*tid), args.iter().enumerate().map(|(i, x)| if nothing(i) { Ty::unit() } else { self.label_view(x) }).collect())
            }
            Ty::Con(c, args) => Ty::Con(*c, view(args)),
            Ty::Tuple(xs) => Ty::Tuple(view(xs)),
            Ty::Fn(ps, r, e) => Ty::Fn(view(ps), Box::new(self.label_view(r)), e.clone()),
            Ty::Record(row) => Ty::Record(Box::new(self.label_view(row))),
            Ty::RowExt(l, xs, rest) => Ty::RowExt(l.clone(), view(xs), Box::new(self.label_view(rest))),
            t => t.clone(),
        }
    }

    /// The one lowering of an argument of an effect (see [`Lowerer::label_args`]),
    /// as [`crate::tensor::lang::LabelArg`] says: an argument of kind effect
    /// row is `()` at every site.
    fn effect_arg_ir_with(&self, eff: crate::resolve::EffectId, idx: usize, arg: &Ty, leaf: &dyn Fn(&Ty) -> Option<IrType>) -> IrType {
        use crate::tensor::lang::LabelArg;
        match self.tp.effect_arg(self.r, eff, idx) {
            LabelArg::Nothing => IrType::Unit,
            LabelArg::RecordRow => self.record_row_ir(arg, leaf),
            LabelArg::Exact => self.tensor_arg_ir(arg, leaf),
            LabelArg::Value => self.ir_with(arg, leaf),
        }
    }

    /// The run-time arguments of effect `eff` used at `args` (as type checking
    /// recorded them) at `span`: the one lowering of every label a handler is
    /// installed at, an operation is performed at, or row evidence names
    /// ([`Lowerer::label_ir`]). The run time finds the handler of a perform by
    /// matching these arguments exactly, at every site but a named one, so a
    /// handler and every perform it handles must compute the same arguments. A
    /// type the running program keeps nothing of is the same at every site: a
    /// function type's effects, a capability handle's type arguments, a
    /// variable that marks a scope and an argument of kind effect row (an
    /// effect's own or a data type's); an operation's own type variable there
    /// needs no refusal. Two labels that differ only there are one label at run
    /// time: a call between them is routed by these arguments, as one label,
    /// and type checking refuses a function value whose type lists them in the
    /// other order than the function it holds. Anywhere else an operation's own
    /// type variable is not known (only the code performing the operation knows
    /// it, while the clause is compiled once): the program is refused, naming
    /// the site. Any other unknown argument is an internal error. A named
    /// handler and a perform on its handle meet by the handle, never by these
    /// arguments.
    pub(super) fn label_args(&mut self, cx: &FnCx, eff: crate::resolve::EffectId, args: &[Ty], site: LabelSite, span: Span) -> Vec<IrType> {
        let op_var = std::cell::Cell::new(None);
        let leaf = |t: &Ty| match t {
            Ty::Rigid(v) if self.t.op_vars.contains_key(v) => {
                op_var.set(Some(*v));
                Some(IrType::Erased)
            }
            _ => None,
        };
        let sargs: Vec<Ty> = args.iter().map(|t| self.conc(cx, t)).collect();
        let out: Vec<IrType> = sargs.iter().enumerate().map(|(i, t)| self.label_ir(eff, i, t, &leaf)).collect();
        if matches!(site, LabelSite::Named) {
            return out;
        }
        if let Some(v) = op_var.get() {
            self.unknown_label(cx, eff, &sargs, v, site, span);
        } else if !out.iter().all(IrType::is_known) {
            let mut p = crate::types::TyPrinter::new(self.r, &self.t.subst);
            let label = format!("{}[{}]", self.r.effect(eff).name, sargs.iter().map(|t| p.ty(t)).collect::<Vec<_>>().join(", "));
            self.internal_error(cx, format!("the effect label `{label}` is not fully known at run time"));
        }
        out
    }

    /// The run-time arguments of the std `Throw[t]` label at `span` (see
    /// [`Lowerer::label_args`]); `site` is a handler or the `throw` perform.
    pub(super) fn throw_label_args(&mut self, cx: &FnCx, t: &Ty, handle: bool, span: Span) -> Vec<IrType> {
        let Some(throw) = self.std_throw else { return vec![self.ir(t)] };
        let site = if handle { LabelSite::Handle } else { LabelSite::Perform(self.r.effect(throw).ops[0]) };
        self.label_args(cx, throw, std::slice::from_ref(t), site, span)
    }

    /// Refuse a label whose argument depends on operation variable `v`.
    fn unknown_label(&mut self, cx: &FnCx, eff: crate::resolve::EffectId, sargs: &[Ty], v: u32, site: LabelSite, span: Span) {
        let r = self.r;
        let mut p = crate::types::TyPrinter::new(r, &self.t.subst);
        let name = &r.effect(eff).name;
        let label = format!("`{}[{}]`", name, sargs.iter().map(|t| p.ty(t)).collect::<Vec<_>>().join(", "));
        let var = p.ty(&Ty::Rigid(v));
        let o = self.t.op_vars[&v];
        let (oeff, oname) = (&r.effect(r.op(o).effect).name, &r.op(o).name);
        let what = match site {
            LabelSite::Handle => format!("This `handle` installs a handler for {label}"),
            LabelSite::Perform(po) => format!("This performs `{}.{}` at {label}", name, r.op(po).name),
            LabelSite::Call => format!("This call passes on the effect {label}"),
            LabelSite::Named => return,
        };
        let msg = format!(
            "{what}, where `{var}` is the operation `{oeff}.{oname}`'s own type variable, brought here by a clause handling `{oname}`: only the code performing `{oname}` knows what type it is. The running program finds the handler for an operation of `{name}` by the effect's type arguments, so it can't tell which `{name}` this is."
        );
        let params = if r.effect(r.op(o).effect).params.is_empty() { var.clone() } else { format!("..., {var}") };
        let d = Diagnostic::error("E_UNSUPPORTED_RUNTIME", r.def(cx.def).source, span, msg).with_hint(format!(
            "Make `{var}` a parameter of the effect (`effect {oeff}[{params}]`), so that every handler of `{oeff}` knows it, with a handler for each type `{oname}` is performed at; or handle `{name}` here with a named handler (`handle ... as h`, performing through `h`), which is found by its handle, not by type arguments."
        ));
        if !self.diags.iter().any(|x| x.code == d.code && x.source == d.source && x.span == d.span && x.message == d.message) {
            self.diags.push(d);
        }
    }

    fn ir_with(&self, t: &Ty, leaf: &dyn Fn(&Ty) -> Option<IrType>) -> IrType {
        if let Some(x) = leaf(t) {
            return x;
        }
        match t {
            Ty::Con(c, args) => {
                let a = |i: usize| args.get(i).map(|x| self.ir_with(x, leaf)).unwrap_or(IrType::Erased);
                // v0.8: index values are ordinals and BF16/F16 scalars are
                // carried at F32 precision; tensors keep their dtype and
                // static dims (`-1` for a runtime axis).
                match c.carried_as() {
                    TyCon::Int => IrType::Int,
                    TyCon::Float => IrType::Float,
                    TyCon::Bool => IrType::Bool,
                    TyCon::String => IrType::String,
                    TyCon::Unit => IrType::Unit,
                    TyCon::Array => IrType::Array(Box::new(a(0))),
                    TyCon::Adt(tid) => match self.type_map.get(&tid) {
                        Some(id) => {
                            let mut xs: Vec<IrType> = args.iter().enumerate().map(|(i, x)| self.adt_arg_ir(tid, i, x, leaf)).collect();
                            // v1.1: `DeviceTensor[t, s, d]`'s session `d` is
                            // phantom (a rigid skolem, erased): represent it
                            // as `Unit` so native code sees a concrete type.
                            if xs.len() == 3 && crate::tensor::lang::is_device_tensor_session(self.r, tid, 2) {
                                xs[2] = IrType::Unit;
                            }
                            IrType::Adt(*id, xs)
                        }
                        None => IrType::Erased,
                    },
                    TyCon::I8 => IrType::I8,
                    TyCon::I16 => IrType::I16,
                    TyCon::I32 => IrType::I32,
                    TyCon::U8 => IrType::U8,
                    TyCon::U16 => IrType::U16,
                    TyCon::U32 => IrType::U32,
                    TyCon::U64 => IrType::U64,
                    TyCon::F32 => IrType::F32,
                    TyCon::Char => IrType::Char,
                    // `Never`, continuations and capability handles are
                    // statically known only (handles are opaque at run time).
                    // A continuation's resume value and result are known
                    // statically (v0.3): native code stores it as a closure.
                    TyCon::Cont => match args.first() {
                        Some(Ty::Fn(ps, r, _)) => IrType::Cont(ps.iter().map(|x| self.ir_with(x, leaf)).collect(), Box::new(self.ir_with(r, leaf))),
                        _ => IrType::Erased,
                    },
                    // v1.1: a device session handle (`Device[d]`) is the
                    // runtime's session number.
                    TyCon::Cap(e) if crate::tensor::lang::is_device_session(self.r, e) => IrType::Int,
                    // v1.2: `Bytes` is a runtime byte string (`Value::Bytes`
                    // in the evaluator, a `KT_DTYPE_BYTES` storage natively).
                    TyCon::Bytes => IrType::Bytes,
                    TyCon::Never => IrType::Never,
                    TyCon::Cap(e) => self.effect_map.get(&e).copied().map(handle_ty).unwrap_or(IrType::Erased),
                    TyCon::Tensor => self.tensor_ir(args, leaf),
                    TyCon::Fin(_) | TyCon::DynFin | TyCon::BF16 | TyCon::F16 => unreachable!("`carried_as` maps index sets to `Int` and half floats to `F32`"),
                }
            }
            Ty::Tuple(items) if items.is_empty() => IrType::Unit,
            Ty::Tuple(items) => IrType::Tuple(items.iter().map(|x| self.ir_with(x, leaf)).collect()),
            Ty::Record(row) => self.record_row_ir(row, leaf),
            Ty::Fn(ps, r, _) => IrType::Fn(ps.iter().map(|x| self.ir_with(x, leaf)).collect(), Box::new(self.ir_with(r, leaf))),
            _ => IrType::Erased,
        }
    }

    pub(super) fn cty(&self, cx: &FnCx, t: &Ty) -> IrType {
        self.ir(&self.conc(cx, t))
    }

    /// The concrete type of expression `e`. Type checking records one for
    /// every expression it accepts, so a miss is an internal error.
    pub(super) fn ety(&mut self, cx: &FnCx, e: &Expr) -> IrType {
        let t = self.ety_surface(cx, e);
        self.ir(&t)
    }

    pub(super) fn ety_surface(&mut self, cx: &FnCx, e: &Expr) -> Ty {
        match self.t.expr_types.get(&e.id) {
            Some(t) => self.conc(cx, t),
            None => {
                self.internal_error(cx, "no type recorded for an expression".into());
                Ty::Error
            }
        }
    }

    /// The concrete type of binder `id`; a miss is an internal error.
    pub(super) fn binder_ty(&mut self, cx: &FnCx, id: NodeId) -> IrType {
        match self.t.binder_types.get(&id) {
            Some(t) => self.cty(cx, t),
            None => {
                self.internal_error(cx, "no type recorded for a binder".into());
                IrType::Erased
            }
        }
    }

    /// The IR parameter and result types of `t`, the concrete type type
    /// checking recorded for a function. Every function has one, so a
    /// missing or non-function type is an internal error naming `what`;
    /// lowering goes on with `arity` erased parameters until it is reported.
    pub(super) fn fn_parts(&mut self, cx: &FnCx, t: Option<&Ty>, arity: usize, what: &str) -> (Vec<IrType>, IrType) {
        match t {
            Some(Ty::Fn(ps, r, _)) => (ps.iter().map(|x| self.ir(x)).collect(), self.ir(r)),
            _ => {
                self.internal_error(cx, format!("no function type recorded for {what}"));
                (vec![IrType::Erased; arity], IrType::Erased)
            }
        }
    }

    /// v1.1: the `F16` / `BF16` scalars of a binder's concrete type.
    pub(super) fn binder_half(&self, cx: &FnCx, id: NodeId) -> super::ad_pass::Half {
        match self.t.binder_types.get(&id) {
            Some(t) => half_of(&self.conc(cx, t)),
            None => super::ad_pass::Half::No,
        }
    }

    /// Record a lowered function's `@fbip` and `@tco`, and the `@exact` and
    /// `@kernel` promises of callable `c`, whose code it is.
    pub(super) fn set_fn_attrs(&mut self, fid: FnId, a: FnAttrs, c: CallableId) {
        let f = &mut self.prog.functions[fid.index()];
        f.fbip = a.fbip;
        f.tco = a.tco;
        for kind in [AttrKind::Exact, AttrKind::Kernel] {
            if self.r.promise(c, kind).is_some() {
                self.attributed.push((fid, kind));
            }
        }
    }

    /// Record the `F16` / `BF16` scalars in a lowered function's parameter and
    /// return types while preserving any capture metadata recorded by `lift`.
    pub(super) fn set_fn_sig_half(&mut self, fid: FnId, fty: &Ty) {
        if let Ty::Fn(ps, rt, _) = fty {
            let mut fh = self.halves.remove(&fid).unwrap_or_default();
            fh.params = ps.iter().map(half_of).collect();
            fh.ret = half_of(rt);
            if !fh.is_empty() {
                self.halves.insert(fid, fh);
            }
        }
    }

    /// The effect's type arguments at a use of operation `o` (the first
    /// arguments of its recorded instantiation `raw`): part of the perform's
    /// runtime identity.
    pub(super) fn op_effect_args(&mut self, cx: &FnCx, o: crate::resolve::OpId, raw: &[Ty], named: bool, span: Span) -> Vec<IrType> {
        let r = self.r;
        let eff = r.op(o).effect;
        let np = r.effect(eff).params.len();
        if np == 0 {
            return vec![];
        }
        if raw.len() < np {
            self.internal_error(cx, format!("no effect arguments recorded for a use of `{}.{}`", r.effect(eff).name, r.op(o).name));
            return vec![IrType::Erased; np];
        }
        self.label_args(cx, eff, &raw[..np], if named { LabelSite::Named } else { LabelSite::Perform(o) }, span)
    }

    /// A readable rendering of an IR type for instance names.
    pub(super) fn type_name(&self, t: &IrType) -> String {
        let list = |ts: &[IrType]| ts.iter().map(|x| self.type_name(x)).collect::<Vec<_>>().join(", ");
        match t {
            IrType::Adt(id, args) => {
                let n = self.prog.types[id.index()].name.clone();
                if args.is_empty() {
                    n
                } else {
                    format!("{}[{}]", n, list(args))
                }
            }
            IrType::Array(x) => format!("Array[{}]", self.type_name(x)),
            IrType::Tuple(ts) => format!("({}{}", list(ts), crate::fmt::tuple_end(ts.len())),
            IrType::Record(fs) => format!("{{{}}}", fs.iter().map(|(n, x)| format!("{}: {}", n, self.type_name(x))).collect::<Vec<_>>().join(", ")),
            IrType::Fn(ps, r) => format!("({}) -> {}", list(ps), self.type_name(r)),
            IrType::Cont(ps, r) => format!("cont({}) -> {}", list(ps), self.type_name(r)),
            IrType::IndexSet(..) | IrType::Dtype(_) => crate::eval::type_name(&self.prog, t),
            other => other.to_string(),
        }
    }

    // -----------------------------------------------------------------------
    // Instances

    fn default_args(&self, d: DefId) -> Vec<Ty> {
        match self.t.schemes.get(&d) {
            Some(sc) => sc.kinds.iter().map(|k| if k.is_row() { Ty::RowEmpty } else { Ty::unit() }).collect(),
            None => vec![],
        }
    }

    /// Type arguments of definition `d` at the use `site`, as the checker
    /// recorded them.
    pub(super) fn inst_args(&mut self, cx: &FnCx, d: DefId, site: NodeId) -> Vec<Ty> {
        let t = self.t;
        let Some(sc) = t.schemes.get(&d) else { return vec![] };
        let raw = t.insts.get(&site).map(|i| i.args.as_slice()).unwrap_or_default();
        self.use_args(cx, sc, raw, 0, &self.r.def(d).name)
    }

    /// Scheme arguments `from..` of a use of `sc`, concrete in `cx`, from the
    /// caller-relative `raw` ones. An effect-row argument is `{}`, since
    /// specialization ignores effects. An argument the checker left open is
    /// one nothing constrains (the element type of `len([])`), so any type
    /// serves and `conc`'s `Unit` stands. So it is for one that a bound
    /// mentions but whose impl is the same whatever it is
    /// (`Typed::selects_nothing`); any other open argument that could select
    /// code (`Scheme::selects_on`) is an internal error.
    pub(super) fn use_args(&mut self, cx: &FnCx, sc: &crate::types::Scheme, raw: &[Ty], from: usize, target: &str) -> Vec<Ty> {
        let mut out = Vec::with_capacity(sc.kinds.len().saturating_sub(from));
        for (i, k) in sc.kinds.iter().enumerate().skip(from) {
            let name = || sc.names.get(i).cloned().unwrap_or_else(|| format!("#{i}"));
            let Some(t) = raw.get(i) else {
                self.internal_error(cx, format!("no type argument `{}` recorded for a use of `{}`", name(), target));
                out.push(Ty::unit());
                continue;
            };
            if *k == Kind::EffectRow {
                out.push(Ty::RowEmpty);
                continue;
            }
            let undecided = matches!(self.t.subst.zonk(t), Ty::Var(v) if !cx.mono.contains_key(&(false, v)) && !self.t.selects_nothing(v));
            if undecided && sc.selects_on(i as u32) {
                self.internal_error(cx, format!("type argument `{}` of a use of `{}` is still unknown after checking", name(), target));
            }
            out.push(self.conc(cx, t));
        }
        out
    }

    pub(super) fn instance(&mut self, d: DefId, args: Vec<Ty>) -> FnId {
        if let Some(f) = self.mono_failed {
            return f;
        }
        // Review F2: bound the type arguments before rendering or storing
        // them (polymorphic recursion can grow them exponentially).
        let (mut depth, mut nodes) = (0usize, 0usize);
        for a in &args {
            let (dd, nn) = ty_extent(a, MAX_MONO_TYPE_NODES + 1);
            depth = depth.max(dd);
            nodes += nn;
        }
        if depth > MAX_MONO_TYPE_DEPTH || nodes > MAX_MONO_TYPE_NODES {
            return self.mono_limit(d, format!("is instantiated at types too large to specialize (more than {} levels or {} nodes; polymorphic recursion?)", MAX_MONO_TYPE_DEPTH, MAX_MONO_TYPE_NODES));
        }
        let kinds = self.t.schemes.get(&d).map(|s| s.kinds.clone()).unwrap_or_default();
        let spec_args: Vec<(&Ty, Kind)> = args
            .iter()
            .zip(kinds.iter().chain(std::iter::repeat(&Kind::Type)))
            .filter(|(_, k)| **k != Kind::EffectRow)
            .map(|(t, k)| (t, *k))
            .collect();
        let targs: Vec<IrType> = spec_args
            .iter()
            .map(|(t, k)| match k {
                Kind::RecordRow => self.ir(&Ty::Record(Box::new((*t).clone()))),
                _ => self.ir(t),
            })
            .collect();
        // Keyed on surface types, so types that share a Core IR
        // representation (`F32`/`F16`, `Fin[n]`/`Int`, distinct `derive(Ix)`
        // shapes) never share a specialization.
        let key = (d, spec_args.iter().map(|(t, _)| self.canon(t)).collect::<Vec<_>>());
        if let Some(f) = self.instances.get(&key) {
            return *f;
        }
        let count = self.instance_counts.entry(d).or_insert(0);
        *count += 1;
        if *count > MAX_INSTANCES {
            return self.mono_limit(d, format!("needs more than {} type instances (polymorphic recursion?)", MAX_INSTANCES));
        }
        let fid = self.alloc_fn();
        let base = self.r.def(d).name.clone();
        let name = if targs.is_empty() { base } else { format!("{}<{}>", base, targs.iter().map(|t| self.type_name(t)).collect::<Vec<_>>().join(", ")) };
        let name = self.unique(&name);
        self.prog.functions[fid.index()].name = name;
        self.instances.insert(key, fid);
        self.queue.push_back(Pending { fid, def: d, args, measure: false });
        fid
    }

    /// The `decreases` measure of definition `d` at type arguments `args`:
    /// what the instance `instance(d, args)` computes on entry, so a call at
    /// other type arguments than the caller's compares the callee's own
    /// measure with the caller's.
    pub(super) fn measure_instance(&mut self, d: DefId, args: Vec<Ty>) -> FnId {
        let inst = self.instance(d, args.clone());
        if let Some(m) = self.measure_instances.get(&inst) {
            return *m;
        }
        let fid = self.alloc_fn();
        let parent = self.prog.functions[inst.index()].name.clone();
        let name = self.child_name(&parent, "measure");
        self.prog.functions[fid.index()].name = name;
        self.measure_instances.insert(inst, fid);
        self.queue.push_back(Pending { fid, def: d, args, measure: true });
        fid
    }

    fn lower_instance(&mut self, p: Pending) {
        let r = self.r;
        let d = p.def;
        let Some(f) = r.fn_decl(d) else { return };
        let mut mono = HashMap::new();
        if let Some(vars) = self.t.generic_vars.get(&d) {
            for (v, a) in vars.iter().zip(&p.args) {
                match v {
                    Ty::Var(x) => {
                        mono.insert((false, *x), a.clone());
                    }
                    Ty::Rigid(x) => {
                        mono.insert((true, *x), a.clone());
                    }
                    _ => {}
                }
            }
        }
        let name = self.prog.functions[p.fid.index()].name.clone();
        let mut cx = FnCx { name: name.clone(), def: d, callable: Some(CallableId::Def(d)), source: r.def(d).source.0, next: 0, env: HashMap::new(), mono, measures: Vec::new(), fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new(), local_tys: HashMap::new(), ev_applied: HashSet::new() };
        // A group variable this definition does not quantify is one of its
        // unknowns, solved at the definition's own variable for it.
        for (v, u) in self.t.group_unknowns.get(&d).into_iter().flatten() {
            let t = self.conc(&cx, u);
            cx.mono.insert((false, *v), t);
        }
        let fty = self.t.schemes.get(&d).map(|sc| self.conc(&cx, &sc.ty.instantiate(&p.args)));
        if let Some(Ty::Fn(ps, ret, _)) = &fty {
            // v1.1: record the signature's `F16` / `BF16` scalars.
            let fh = super::ad_pass::FnHalf { caps: vec![], params: ps.iter().map(half_of).collect(), ret: half_of(ret) };
            if !fh.is_empty() {
                self.halves.insert(p.fid, fh);
            }
        }
        let (ptys, ret) = self.fn_parts(&cx, fty.as_ref(), f.params.len(), &format!("function `{name}`"));
        let mut params = Vec::new();
        for (prm, ty) in f.params.iter().zip(ptys) {
            let l = cx.fresh_typed(ty.clone());
            cx.env.insert(prm.id, Bind::Local(l, ty.clone()));
            params.push((l, ty));
        }
        let plocals: Vec<LocalId> = params.iter().map(|(l, _)| *l).collect();
        if p.measure {
            let Some(c) = f.contracts.iter().find(|c| c.kind == crate::ast::ContractKind::Decreases) else {
                self.internal_error(&cx, format!("a measure of `{name}`, which has none"));
                return;
            };
            let body = self.measure_body(&mut cx, f, &c.expr);
            self.set_fn(p.fid, name, None, FnKind::Measure, vec![], params, IrType::Int, body, &cx, c.span);
            return;
        }
        if f.ext.is_some() {
            let body = self.extern_body(&mut cx, d, &params, &ret, f.span);
            let origin = Some(r.def(d).qualified.clone());
            self.set_fn(p.fid, name, origin, FnKind::Def, vec![], params, ret, body, &cx, f.span);
            return;
        }
        // v1.0-rc2 (Sol task 03): the errors `main` lets escape end the
        // program with their `Display` text on both back ends. v1.0-final
        // (Fable FB-1): that conversion lives in a synthetic entry function
        // around `main` (below), never in `main`'s own body, so a caller of
        // `main` (`attempt(main)`, a `handle main() { throw(e) => ... }`)
        // still sees the errors `main` declares.
        let shown: Vec<Ty> = if self.prog.entry == Some(p.fid) { self.uncaught_throw_types(fty.as_ref()) } else { Vec::new() };
        // `Throw[t] -> Throw[Error]` conversions are applied per converting
        // call site (`evidence_last` via `throw_conversions`), never as an
        // unmasked whole-body handler that could hijack a caller's `Throw[t]`.
        let body = self.fn_body(&mut cx, f, &plocals, &params, &ret, RecTarget::Def(d), Some((d, p.fid)), &[]);
        let kind = if r.def(d).kind == DefKind::ImplMethod { FnKind::Method } else { FnKind::Def };
        let origin = Some(r.def(d).qualified.clone());
        let span = f.span;
        let fid = self.method_entry(&cx, p.fid, f, &params, &ret);
        let name = if fid == p.fid { name } else { self.unique(&format!("{name}#body")) };
        self.set_fn(fid, name, origin, kind, vec![], params, ret.clone(), body, &cx, span);
        self.set_fn_attrs(fid, FnAttrs::of_def(r, d, f), CallableId::Def(d));
        if !shown.is_empty() {
            self.entry_wrapper(p.fid, d, shown, ret, span);
        }
    }

    /// The function that holds the body of `f`, whose callers call `fid`:
    /// `fid` itself, except for an impl's method that writes a row whose
    /// handlers its trait's row reaches at other depths. Callers lay those
    /// out by the trait's row, so `fid` then calls a function of its own with
    /// the body, under the evidence recorded for the declaration.
    fn method_entry(&mut self, cx: &FnCx, fid: FnId, f: &FnDecl, params: &[(LocalId, IrType)], ret: &IrType) -> FnId {
        if matches!(self.with_evidence(cx, f.id, &[], IrRhs::Atom(Atom::Unit), f.span), IrRhs::Atom(_)) {
            return fid;
        }
        let inner = self.alloc_fn();
        let name = self.prog.functions[fid.index()].name.clone();
        let mut outer = self.root_cx(cx.def, &name);
        outer.mono = cx.mono.clone();
        let params: Vec<(LocalId, IrType)> = params.iter().map(|(_, t)| (outer.fresh_typed(t.clone()), t.clone())).collect();
        let call = IrRhs::CallDirect { func: inner, args: params.iter().map(|(l, _)| Atom::Local(*l)).collect() };
        let rhs = self.with_evidence(&outer, f.id, &[], call, f.span);
        let l = outer.fresh_typed(ret.clone());
        let body = IrExpr::Let { var: l, ty: ret.clone(), rhs, body: Box::new(IrExpr::Atom(Atom::Local(l))) };
        let origin = Some(self.r.def(cx.def).qualified.clone());
        self.set_fn(fid, name, origin, FnKind::Method, vec![], params, ret.clone(), body, &outer, f.span);
        inner
    }

    /// v1.2 Wave 3: the body of `extern "C"` function `d`: allocate each
    /// `out` buffer, call the extern's thunk (`FfiCall`), map a NULL handle
    /// to `None`, and pair the result with the filled buffer.
    fn extern_body(&mut self, cx: &mut FnCx, d: DefId, params: &[(LocalId, IrType)], ret: &IrType, span: Span) -> IrExpr {
        let source = cx.source;
        let Some(x) = self.t.externs.get(&d) else {
            return IrExpr::Trap { message: "internal: extern without a checked signature".into(), source, span };
        };
        let idx = match self.prog.ffi.externs.iter().position(|e| e.name == x.name) {
            Some(i) => i,
            None => {
                self.prog.ffi.externs.push(x.clone());
                self.prog.ffi.externs.len() - 1
            }
        };
        let mut lets: Vec<(LocalId, IrType, IrRhs)> = Vec::new();
        let (mut args, mut arg_types) = (Vec::new(), Vec::new());
        let mut buf = None;
        for ((l, t), p) in params.iter().zip(&x.params) {
            if matches!(p, crate::ffi::FfiParam::OutBytes) {
                let b = cx.fresh_typed(IrType::Bytes);
                lets.push((b, IrType::Bytes, IrRhs::Builtin { op: BuiltinOp::FfiOutAlloc, args: vec![Atom::Local(*l)], arg_types: vec![IrType::Int] }));
                args.push(Atom::Local(b));
                arg_types.push(IrType::Bytes);
                buf = Some(b);
            } else {
                args.push(Atom::Local(*l));
                arg_types.push(t.clone());
            }
        }
        // The Ker-level result `R` (without the buffer).
        let kret = match (buf, ret) {
            (Some(_), IrType::Tuple(ts)) if ts.len() == 2 => ts[0].clone(),
            (Some(_), _) => IrType::Unit,
            (None, t) => t.clone(),
        };
        let opt = matches!(x.ret, crate::ffi::FfiRet::OptHandle(_));
        let raw_ty = match (&kret, opt) {
            (IrType::Adt(_, a), true) if a.len() == 1 => a[0].clone(),
            (t, _) => t.clone(),
        };
        let r = cx.fresh_typed(raw_ty.clone());
        lets.push((r, raw_ty.clone(), IrRhs::Builtin { op: BuiltinOp::FfiCall(idx as u32), args, arg_types }));
        let mut v = r;
        if opt {
            let IrType::Adt(oidx, _) = &kret else { unreachable!() };
            let ctors = &self.prog.types[oidx.index()].ctors;
            let tag_of = |n: &str| ctors.iter().find(|c| c.name == n).map(|c| c.tag);
            let (Some(none), Some(some)) = (tag_of("None"), tag_of("Some")) else {
                return IrExpr::Trap { message: "internal: Option has no None/Some".into(), source, span };
            };
            let z = cx.fresh_typed(IrType::Bool);
            lets.push((z, IrType::Bool, IrRhs::Builtin { op: BuiltinOp::FfiIsNull, args: vec![Atom::Local(r)], arg_types: vec![raw_ty.clone()] }));
            let (o1, o2) = (cx.fresh_typed(kret.clone()), cx.fresh_typed(kret.clone()));
            let mk = |o: LocalId, tag: u32, args: Vec<Atom>| IrExpr::Let { var: o, ty: kret.clone(), rhs: IrRhs::Construct { ty: *oidx, tag, args }, body: Box::new(IrExpr::Atom(Atom::Local(o))) };
            let sw = IrExpr::Switch {
                scrut: Atom::Local(z),
                ty: IrType::Bool,
                arms: vec![SwitchArm { pat: SwitchPat::Bool(true), bindings: vec![], body: mk(o1, none, vec![]) }],
                default: Some(Box::new(mk(o2, some, vec![Atom::Local(r)]))),
            };
            v = cx.fresh_typed(kret.clone());
            lets.push((v, kret.clone(), IrRhs::Expr(Box::new(sw))));
        }
        let mut body = match buf {
            Some(b) if matches!(kret, IrType::Unit) => IrExpr::Atom(Atom::Local(b)),
            Some(b) => {
                let t = cx.fresh_typed(ret.clone());
                lets.push((t, ret.clone(), IrRhs::Tuple(vec![Atom::Local(v), Atom::Local(b)])));
                IrExpr::Atom(Atom::Local(t))
            }
            None => IrExpr::Atom(Atom::Local(v)),
        };
        for (var, ty, rhs) in lets.into_iter().rev() {
            body = IrExpr::Let { var, ty, rhs, body: Box::new(body) };
        }
        body
    }

    /// v1.0-final (Fable FB-1): the program's entry when `main` lets
    /// non-text errors escape: a zero-parameter function that calls `main`
    /// under one [`ThrowAs::Text`] boundary per such error type, so an
    /// uncaught `Throw[t]` ends the program with its `Display` text while
    /// `main` itself keeps throwing `t` to any caller that handles it.
    fn entry_wrapper(&mut self, main: FnId, d: DefId, shown: Vec<Ty>, ret: IrType, span: Span) {
        let fid = self.alloc_fn();
        let name = self.unique("main#entry");
        let mut cx = self.root_cx(d, &name);
        let rhs = self.throw_boundary(&mut cx, &shown, ThrowAs::Text, vec![], IrRhs::CallDirect { func: main, args: vec![] }, ret.clone(), span);
        let l = cx.fresh_typed(ret.clone());
        let body = IrExpr::Let { var: l, ty: ret.clone(), rhs, body: Box::new(IrExpr::Atom(Atom::Local(l))) };
        self.set_fn(fid, name, None, FnKind::Def, vec![], vec![], ret, body, &cx, span);
        self.prog.entry = Some(fid);
    }

    /// v1.0-rc2 (Sol task 03): the error types `main` (of type `fty`) may
    /// let escape that are not already text: each `Throw[t]` of its row
    /// with `t` other than `String`. An uncaught `Throw[String]` reaches the
    /// top level as its text on both back ends; [`ThrowAs::Text`] boundaries
    /// turn every other one into that.
    fn uncaught_throw_types(&self, fty: Option<&Ty>) -> Vec<Ty> {
        let Some(label) = self.throw_label() else {
            return Vec::new();
        };
        let Some(Ty::Fn(_, _, row)) = fty else {
            return Vec::new();
        };
        let mut out: Vec<Ty> = Vec::new();
        for (l, args) in row.row_parts().0 {
            if let (true, [t]) = (l == label, args.as_slice()) {
                if !matches!(t, Ty::Con(TyCon::String, _) | Ty::Error) && !out.contains(t) {
                    out.push(t.clone());
                }
            }
        }
        out
    }

    pub(super) fn global(&mut self, d: DefId) -> GlobalId {
        if let Some(g) = self.globals.get(&d) {
            return *g;
        }
        let r = self.r;
        let id = GlobalId(self.prog.globals.len() as u32);
        self.globals.insert(d, id);
        let ItemKind::Let(l) = &r.item(d).kind else {
            return id;
        };
        let mut cx = self.root_cx(d, &format!("{}#init", l.name));
        let fid = self.alloc_fn();
        let ty = match self.t.def_types.get(&d) {
            Some(t) => self.cty(&cx, t),
            None => {
                self.internal_error(&cx, format!("no type recorded for `{}`", r.def(d).qualified));
                IrType::Erased
            }
        };
        self.prog.globals.push(Global { id, name: r.def(d).qualified.clone(), ty: ty.clone(), init: fid });
        let name = self.unique(&format!("{}#init", r.def(d).qualified));
        cx.name = name.clone();
        let body = self.tail(&mut cx, &l.value);
        self.set_fn(fid, name, Some(r.def(d).qualified.clone()), FnKind::Def, vec![], vec![], ty, body, &cx, r.def(d).span);
        id
    }

    /// The default body of trait method `i` of `tr`, lowered at the
    /// instance type the use `inst` gives it (an impl that doesn't write
    /// the method inherits it).
    pub(super) fn default_method(&mut self, cx: &FnCx, tr: TraitId, i: u32, inst: &Ty, raw_targs: &[Ty]) -> Option<FnId> {
        let r = self.r;
        let td = r.trait_(tr).def?;
        let ItemKind::Trait(decl) = &r.item(td).kind else { return None };
        let op = decl.methods.get(i as usize)?;
        let body = op.default_body.as_ref()?;
        let ids = r.default_params.get(&(tr, i)).cloned().unwrap_or_default();
        let t = self.t;
        let ms = t.method_schemes.get(&(tr, i))?;
        let cinst = self.conc(cx, inst);
        let target = format!("{}.{}", r.trait_(tr).name, op.name);
        let targs = self.use_args(cx, ms, raw_targs, 0, &target);
        let mut mono = cx.mono.clone();
        if let Some(def_vars) = self.t.default_generic_vars.get(&(tr, i)) {
            for (rv, t) in def_vars.iter().zip(&targs) {
                if let Ty::Rigid(v) = rv {
                    mono.insert((true, *v), t.clone());
                }
            }
        }
        let (ptys, ret) = self.fn_parts(cx, Some(&cinst), ids.len(), &format!("default method `{target}`"));
        let key = (tr, i, self.canon(&cinst), targs.iter().map(|t| self.canon(t)).collect::<Vec<_>>());
        if let Some(f) = self.defaults.get(&key) {
            return Some(*f);
        }
        let fid = self.alloc_fn();
        self.defaults.insert(key, fid);
        let self_ir = targs.first().map(|t| self.ir(t)).unwrap_or_else(|| ptys.first().cloned().unwrap_or(IrType::Unit));
        let name = self.unique(&format!("{}.{}<{}>", r.trait_(tr).name, op.name, self.type_name(&self_ir)));
        let mut dcx = FnCx { name: name.clone(), def: td, callable: Some(CallableId::Default(tr, i)), source: r.def(td).source.0, next: 0, env: HashMap::new(), mono, measures: Vec::new(), fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new(), local_tys: HashMap::new(), ev_applied: HashSet::new() };
        let mut params = Vec::new();
        for (id, t) in ids.iter().zip(&ptys) {
            let l = dcx.fresh_typed(t.clone());
            dcx.env.insert(*id, Bind::Local(l, t.clone()));
            params.push((l, t.clone()));
        }
        let b = self.fn_block(&mut dcx, body, ret.clone());
        self.set_fn_sig_half(fid, &cinst);
        self.set_fn(fid, name, Some(format!("{}.{} (default)", r.trait_(tr).name, op.name)), FnKind::Method, vec![], params, ret, b, &dcx, op.span);
        self.set_fn_attrs(fid, FnAttrs::of(&op.attrs), CallableId::Default(tr, i));
        Some(fid)
    }

    /// A structural `==`, `cmp` or `show` over values of type `t` (whose
    /// head is compared structurally when `below_head`): register each
    /// hand-written `tr` impl the runtime meets inside such values at the
    /// data type's instantiation, and record every instantiation of a data
    /// type with `tr` impls that it meets (see `check_core_keys`). Reports
    /// whether the search over `t` was complete.
    pub(super) fn core_site(&mut self, tr: TraitId, ct: CoreTrait, t: &Ty, below_head: bool) -> CoreReg {
        let r = self.r;
        // Without any hand-written structural-trait impl there is nothing to find.
        let Some(impl_adts) = &self.structural_impl_adts else { return CoreReg::Ok };
        let mut reached: Vec<Ty> = Vec::new();
        let unknown = self.t.reach_core(r, tr, t, below_head, &mut |x| {
            if let Ty::Con(TyCon::Adt(tid), _) = x {
                if impl_adts.contains(tid) && is_concrete_ty(x) && !reached.contains(x) {
                    reached.push(x.clone());
                }
            }
        });
        let mname = match ct {
            CoreTrait::Eq => "eq",
            CoreTrait::Ord => "cmp",
            CoreTrait::Show => "show",
        };
        for x in reached {
            let Ty::Con(TyCon::Adt(tid), targs) = &x else { continue };
            let Some(ty) = self.type_map.get(tid).copied() else { continue };
            let args: Vec<IrType> = targs.iter().enumerate().map(|(i, a)| self.adt_arg_ir(*tid, i, a, &|_| None)).collect();
            let surface = self.canon(&x);
            let k = match self.core_keys.iter().position(|k| k.ty == ty && k.trait_ == ct && k.args == args) {
                Some(k) => k,
                None => {
                    self.core_keys.push(CoreKey { ty, trait_: ct, args: args.clone(), surfaces: Vec::new(), imp: None });
                    self.core_keys.len() - 1
                }
            };
            if !self.core_keys[k].surfaces.contains(&surface) {
                self.core_keys[k].surfaces.push(surface);
            }
            if self.core_keys[k].imp.is_some() || (below_head && x == *t) {
                continue;
            }
            let Some(Instance::Impl(imp, iargs)) = self.t.instance_for(r, tr, &x) else { continue };
            let Some((_, md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| n == mname).cloned() else { continue };
            self.core_keys[k].imp = Some(r.impls[imp.index()].def);
            let generic = !iargs.is_empty();
            let func = self.instance(md, iargs);
            self.prog.core_impls.push(CoreImpl { ty, args, trait_: ct, func, generic });
        }
        // A data type reached in declaration mode, at instantiations nobody
        // knows, with a `tr` impl the runtime might have to call there.
        let on_unknown = r.impls.iter().any(|i| i.trait_id == Some(tr) && matches!(self.t.impl_heads.get(&i.id).map(|h| &h.ty), Some(Ty::Con(TyCon::Adt(u), _)) if unknown.contains(u)));
        if on_unknown {
            CoreReg::Nested
        } else {
            CoreReg::Ok
        }
    }

    /// The runtime finds a core impl by its data type's Core IR arguments,
    /// which carry `Fin[n]` as an `Int` and `F16` / `BF16` as an `F32`. Two
    /// instantiations that share them can't be told apart there, so a
    /// program whose structural sites reach both, where one has an impl, is
    /// refused, naming them.
    pub(super) fn check_core_insts(&mut self) {
        for k in std::mem::take(&mut self.core_keys) {
            let (Some(def), [a, b, ..]) = (k.imp, k.surfaces.as_slice()) else { continue };
            let mut p = crate::types::TyPrinter::new(self.r, &self.t.subst);
            let (a, b) = (p.ty(a), p.ty(b));
            let tr = match k.trait_ {
                CoreTrait::Eq => "Eq",
                CoreTrait::Ord => "Ord",
                CoreTrait::Show => "Show",
            };
            let d = self.r.def(def);
            self.diags.push(
                Diagnostic::error(
                    "E_UNSUPPORTED_RUNTIME",
                    d.source,
                    d.span,
                    format!("The program compares or shows both `{a}` and `{b}` inside containers, but they are the same type at run time (`Fin[n]` is carried as an `Int`, `F16` and `BF16` as an `F32`), so the evaluator can't tell which `{tr}` impl applies to each."),
                )
                .with_hint("Compare or show such values directly rather than inside an array, tuple or record, or use one of the two types in both places."),
            );
        }
    }

    /// A concrete surface type's specialization identity:
    /// `Ty::canonical` without effects, and with `DeviceTensor`'s phantom
    /// session erased.
    pub(super) fn canon(&self, t: &Ty) -> Ty {
        let dev = self.std_tid("DeviceTensor");
        t.canonical(false).map_vars(&mut |x| match x {
            Ty::Con(TyCon::Adt(tid), a) if Some(*tid) == dev && a.len() == 3 => Some(Ty::Con(TyCon::Adt(*tid), vec![self.canon(&a[0]), self.canon(&a[1]), Ty::unit()])),
            _ => None,
        })
    }

    fn record_export_handle_spec(&mut self, def: DefId, args: &[Ty], fid: FnId) {
        let Some(sc) = self.t.schemes.get(&def) else { return };
        let inst = self.t.subst.zonk(&sc.ty.instantiate(args));
        let Ty::Fn(params, ret, _) = inst else { return };
        let params = params
            .iter()
            .map(|t| {
                let (half, fin) = match self.t.subst.zonk(t) {
                    Ty::Con(TyCon::F16, _) => (Some(crate::tensor::DType::F16), None),
                    Ty::Con(TyCon::BF16, _) => (Some(crate::tensor::DType::BF16), None),
                    Ty::Con(TyCon::Fin(n), _) => (None, Some(n)),
                    _ => (None, None),
                };
                ExportSurfaceParam { handle: self.surface_handle_spec(t), half, fin }
            })
            .collect();
        let result_handle = self.surface_handle_spec(&ret);
        self.prog.export_surfaces.insert(fid, ExportSurface { params, result_handle });
    }

    /// A shared-library handle's kind name and type tag. The tag hashes the
    /// qualified name together with the canonical type, effects included,
    /// so two handle types share it only when both agree: within a library
    /// every surface type has its own tag, and a handle another library
    /// made is refused even where a type id happens to repeat, unless its
    /// type also has the same qualified name.
    fn surface_handle_spec(&self, ty: &Ty) -> (String, u64) {
        let ty = self.t.subst.zonk(ty);
        let kind_name = crate::types::TyPrinter::new(self.r, &self.t.subst).qualified().ty(&ty);
        let digest = crate::sha256::sha256(format!("{kind_name}\0{:?}", ty.canonical(true)).as_bytes());
        let type_tag = u64::from_le_bytes(digest[..8].try_into().unwrap()) | 1;
        (kind_name, type_tag)
    }
}


/// The type of a handle to an activation of a scoped handler of `effect`, a
/// surface `cap effect` or one that holds captured variables.
pub(super) fn handle_ty(effect: EffectIdx) -> IrType {
    IrType::Cap(effect)
}

/// A type lowering knows: a rigid variable left in specialized code is the
/// skolem of a runtime size or a device session, which lowers like any
/// other type.
fn is_concrete_ty(t: &Ty) -> bool {
    let mut ok = true;
    t.walk(&mut |x| {
        if matches!(x, Ty::Var(_) | Ty::Gen(_) | Ty::Error) {
            ok = false;
        }
    });
    ok
}

/// Where a label is used: a site the run time matches by the label's
/// arguments, or a named one.
#[derive(Clone, Copy)]
pub(super) enum LabelSite {
    Handle,
    Perform(crate::resolve::OpId),
    /// Row evidence (`Mask`, `Reindex`) around a call.
    Call,
    /// A named handler (`handle ... as h`, a `cap effect`) or a perform on
    /// its handle (`h.op()`): matched by the handle.
    Named,
}

/// Whether a structural site's search for hand-written core-trait impls
/// finished (see `Lowerer::core_site`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CoreReg {
    Ok,
    /// It went through a data type in declaration mode that has impls.
    Nested,
}

/// Nesting depth and node count of a type, counting stops after `cap` nodes.
fn ty_extent(t: &Ty, cap: usize) -> (usize, usize) {
    let mut nodes = 0usize;
    let mut depth = 0usize;
    let mut stack: Vec<(&Ty, usize)> = vec![(t, 1)];
    while let Some((t, d)) = stack.pop() {
        nodes += 1;
        depth = depth.max(d);
        if nodes > cap {
            break;
        }
        match t {
            Ty::Con(_, a) | Ty::Tuple(a) => stack.extend(a.iter().map(|x| (x, d + 1))),
            Ty::Fn(p, r, e) => {
                stack.extend(p.iter().map(|x| (x, d + 1)));
                stack.push((r, d + 1));
                stack.push((e, d + 1));
            }
            Ty::Record(r) => stack.push((r, d + 1)),
            Ty::RowExt(_, a, r) => {
                stack.extend(a.iter().map(|x| (x, d + 1)));
                stack.push((r, d));
            }
            _ => {}
        }
    }
    (depth, nodes)
}

/// v0.8: whether a `multi` operation's result ranges over a finite set
/// (`Bool`, `Unit`, `Fin[K]`, a runtime index set, a `derive(Ix)` enum
/// or a tuple of them): exact AD enumerates every branch.
fn finite_ty(r: &crate::resolve::Resolved, t: &Ty) -> bool {
    match t {
        Ty::Con(TyCon::Bool, _) => true,
        Ty::Tuple(ts) => ts.iter().all(|x| finite_ty(r, x)),
        other => crate::tensor::lang::is_index_set(r, other),
    }
}

/// v1.1: where a concrete type holds an `F16` / `BF16` scalar (Core IR
/// carries both at `F32`; the AD pass and kernel export trace them at their
/// own dtype).
pub(super) fn half_of(t: &Ty) -> super::ad_pass::Half {
    use super::ad_pass::Half;
    match t {
        Ty::Con(TyCon::F16, _) => Half::Scalar(crate::tensor::DType::F16),
        Ty::Con(TyCon::BF16, _) => Half::Scalar(crate::tensor::DType::BF16),
        Ty::Tuple(ts) => Half::tuple(ts.iter().map(half_of).collect()),
        _ => Half::No,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DECLS: &str = "type Axis = A | B | C derive(Ix)
struct Row[a] { v: a, k: Int }
struct Boxed[s] { value: Row[Tensor[Float, s]], at: s }
struct Typed[d, s] { t: Tensor[d, s], x: d, o: Option[d], ts: Array[Tensor[d, (s, Fin[2])]] }
struct Outer[s] { b: Boxed[s], o: Option[s], pair: Boxed[(s, Fin[2])], f: (s) -> Tensor[Float, (Fin[2], s)] }
struct Wrap[s] { arr: Array[Row[Tensor[Float, s]]], tup: (Tensor[Float, s], Int), opt: Option[Outer[s]] }
alias Grid[s] = Tensor[Float, (s, s)]
struct Aliased[s] { g: Grid[s] }
effect Emit[s] { emit(x: Row[Tensor[Float, s]], i: s) -> Tensor[Float, s] }
fn main() {}
";

    /// A declared field or operation type, substituted with an
    /// instantiation's arguments, is the type lowering gives it at the
    /// concrete type: for every data type the instantiation reaches, at
    /// static, runtime, tuple, enum and rank-0 shapes and every dtype.
    #[test]
    fn declared_field_types_substitute_to_their_concrete_lowering() {
        let c = crate::driver::check_str("decls.ker", DECLS);
        assert!(c.ok(), "{:?}", c.errors().collect::<Vec<_>>());
        let mut l = Lowerer::new(&c);
        l.declare();
        let r = l.r;
        let user = |n: &str| r.types.iter().find(|t| t.name == n && !r.modules[t.module].is_std()).map(|t| t.id).expect(n);
        let con = |c: TyCon| Ty::Con(c, vec![]);
        let adt = |t: TypeId, args: Vec<Ty>| Ty::Con(TyCon::Adt(t), args);
        let shapes = [
            con(TyCon::Fin(3)),
            Ty::Con(TyCon::DynFin, vec![Ty::Rigid(7)]),
            Ty::Tuple(vec![con(TyCon::Fin(2)), Ty::Con(TyCon::DynFin, vec![Ty::Rigid(7)])]),
            adt(user("Axis"), vec![]),
            Ty::unit(),
        ];
        let dtypes = [Ty::float(), con(TyCon::F32), con(TyCon::F16), con(TyCon::BF16), Ty::int(), Ty::bool()];
        let mut work = Vec::new();
        for s in &shapes {
            for n in ["Boxed", "Outer", "Wrap", "Aliased"] {
                work.push(adt(user(n), vec![s.clone()]));
            }
            for d in &dtypes {
                work.push(adt(user("Typed"), vec![d.clone(), s.clone()]));
            }
            let dev = l.std_tid("DeviceTensor").expect("DeviceTensor");
            work.push(adt(dev, vec![con(TyCon::F16), s.clone(), Ty::unit()]));
        }
        let mut seen: Vec<Ty> = Vec::new();
        let mut checked = 0;
        while let Some(t) = work.pop() {
            if seen.contains(&t) {
                continue;
            }
            seen.push(t.clone());
            let Ty::Con(TyCon::Adt(tid), args) = &t else { continue };
            let Some(IrType::Adt(id, ir_args)) = Some(l.ir(&t)) else { panic!("{t:?} lowers to a data type") };
            for (ctor, decl) in r.ty(*tid).ctors.iter().zip(&l.prog.types[id.index()].ctors) {
                let Ty::Fn(fields, _, _) = &l.t.ctor_schemes[ctor.index()].ty else { continue };
                for (f, d) in fields.iter().zip(&decl.fields) {
                    let at = f.instantiate(args);
                    assert_eq!(d.subst(&ir_args), l.ir(&at), "field {d} of {t:?}");
                    checked += 1;
                    at.walk(&mut |x| {
                        if matches!(x, Ty::Con(TyCon::Adt(_), _)) {
                            work.push(x.clone());
                        }
                    });
                }
            }
        }
        let emit = r.effects.iter().find(|e| e.name == "Emit").expect("Emit");
        let eid = l.effect_map[&emit.id];
        for s in &shapes {
            let args = vec![l.effect_arg_ir_with(emit.id, 0, s, &|_| None)];
            for (o, decl) in emit.ops.iter().zip(&l.prog.effects[eid.index()].ops) {
                let Ty::Fn(ps, ret, _) = &l.t.op_schemes[o.index()].ty else { continue };
                for (p, d) in ps.iter().chain([&**ret]).zip(decl.params.iter().chain([&decl.ret])) {
                    assert_eq!(d.subst(&args), l.ir(&p.instantiate(&[s.clone()])), "operation type {d} at {s:?}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 200, "checked only {checked} field types");
    }

    /// Effect labels the type checker tells apart
    /// ([`Subst::label_args_distinct`]) have different run-time arguments,
    /// for every pair of types from a set that covers what lowering does not
    /// keep: index sets and their sizes, half-precision scalars, a function
    /// type's effects, a handle's type arguments, a tensor's shape, and the
    /// arguments of data types and effects with and without tensor
    /// parameters, a data type's effect row and an effect's own. Without the
    /// program's declarations it tells apart no pair that it does not with
    /// them.
    #[test]
    fn labels_the_checker_tells_apart_differ_at_run_time() {
        let src = format!("{DECLS}effect Ask[a] {{ ask() -> a }}\neffect Sh[s] {{ get() -> Tensor[Float, s] }}\nstruct Box[t] {{ v: t }}\ntype Work[e] = Work(() -> Int ! e)\neffect Run[e] {{ go(f: () -> Int ! e) -> Int }}\n");
        let c = crate::driver::check_str("decls.ker", &src);
        assert!(c.ok(), "{:?}", c.errors().collect::<Vec<_>>());
        let mut l = Lowerer::new(&c);
        l.declare();
        let r = l.r;
        let user = |n: &str| r.types.iter().find(|t| t.name == n && !r.modules[t.module].is_std()).map(|t| t.id).expect(n);
        let effect = |n: &str, std: bool| r.effects.iter().find(|e| e.name == n && r.modules[e.module].is_std() == std).expect(n);
        let con = |c: TyCon| Ty::Con(c, vec![]);
        let adt = |n: &str, args: Vec<Ty>| Ty::Con(TyCon::Adt(user(n)), args);
        let tensor = |d: Ty, s: Ty| Ty::Con(TyCon::Tensor, vec![d, s]);
        let (fin2, fin3, axis) = (con(TyCon::Fin(2)), con(TyCon::Fin(3)), adt("Axis", vec![]));
        let dyn_fin = |v: u32| Ty::Con(TyCon::DynFin, vec![Ty::Rigid(v)]);
        let ask = effect("Ask", false);
        let row = |args: Vec<Ty>| Ty::RowExt(ask.label.clone(), args, Box::new(Ty::RowEmpty));
        let mut tys = vec![
            Ty::int(), Ty::float(), con(TyCon::F32), con(TyCon::F16), con(TyCon::BF16), con(TyCon::I32), Ty::bool(), Ty::string(), Ty::unit(), Ty::Tuple(vec![]),
            fin2.clone(), fin3.clone(), dyn_fin(7), dyn_fin(8), axis.clone(),
            Ty::Tuple(vec![fin2.clone()]), Ty::Tuple(vec![Ty::int()]), Ty::Tuple(vec![fin2.clone(), fin3.clone()]), Ty::Tuple(vec![Ty::int(), Ty::bool()]),
            Ty::Fn(vec![Ty::int()], Box::new(Ty::int()), Box::new(Ty::RowEmpty)),
            Ty::Fn(vec![Ty::int()], Box::new(Ty::int()), Box::new(row(vec![Ty::int()]))),
            Ty::Fn(vec![fin2.clone()], Box::new(con(TyCon::F16)), Box::new(Ty::RowEmpty)),
            Ty::Con(TyCon::Array, vec![fin2.clone()]), Ty::Con(TyCon::Array, vec![Ty::int()]), Ty::Con(TyCon::Array, vec![con(TyCon::F16)]),
            Ty::Con(TyCon::Cap(effect("Device", true).id), vec![Ty::Rigid(9)]),
            Ty::Con(TyCon::Cap(ask.id), vec![Ty::int(), Ty::Rigid(9)]),
            Ty::Con(TyCon::Cap(ask.id), vec![Ty::bool(), Ty::Rigid(10)]),
        ];
        for t in [fin2.clone(), fin3.clone(), Ty::int(), con(TyCon::F16), con(TyCon::F32)] {
            tys.push(adt("Box", vec![t]));
        }
        for t in [fin2.clone(), fin3.clone(), Ty::Tuple(vec![fin3.clone()]), axis.clone(), dyn_fin(7)] {
            tys.push(adt("Boxed", vec![t]));
        }
        for d in [con(TyCon::F16), con(TyCon::BF16), con(TyCon::F32)] {
            tys.push(adt("Typed", vec![d, Ty::unit()]));
        }
        let shapes = [fin2.clone(), fin3.clone(), axis.clone(), dyn_fin(7), Ty::Tuple(vec![fin3.clone()]), Ty::Tuple(vec![axis.clone()]), Ty::Tuple(vec![fin2.clone(), fin3.clone()]), Ty::Tuple(vec![fin2.clone(), Ty::Tuple(vec![fin3.clone()])]), Ty::unit(), Ty::Tuple(vec![])];
        for s in &shapes {
            tys.push(tensor(Ty::int(), s.clone()));
        }
        for d in [Ty::float(), con(TyCon::F32), con(TyCon::F16), con(TyCon::BF16), Ty::bool()] {
            tys.push(tensor(d, fin2.clone()));
        }
        tys.push(adt("Work", vec![Ty::RowEmpty]));
        tys.push(adt("Work", vec![row(vec![Ty::int()])]));
        let opt = l.std_tid("Option").expect("Option");
        tys.push(Ty::Con(TyCon::Adt(opt), vec![con(TyCon::F16)]));
        tys.push(Ty::Con(TyCon::Adt(opt), vec![con(TyCon::F32)]));
        let s = crate::types::Subst::new();
        let (mut apart, mut alike) = (0, 0);
        for e in [ask, effect("Sh", false), effect("Emit", false)] {
            for a in &tys {
                for b in &tys {
                    let distinct = s.label_args_distinct(Some((r, &l.tp)), &e.label, std::slice::from_ref(a), std::slice::from_ref(b));
                    let coarse = s.label_args_distinct(None, &e.label, std::slice::from_ref(a), std::slice::from_ref(b));
                    assert!(!coarse || distinct, "`{}[{a:?}]` and `[{b:?}]` are told apart only without the declarations", e.name);
                    let (x, y) = (l.label_ir(e.id, 0, a, &|_| None), l.label_ir(e.id, 0, b, &|_| None));
                    assert!(x.is_known() && y.is_known(), "`{}[{a:?}]` or `[{b:?}]` lowers to a label not known at run time", e.name);
                    if distinct {
                        assert_ne!(x, y, "`{}[{a:?}]` and `{}[{b:?}]` are told apart but have one run-time label", e.name, e.name);
                        apart += 1;
                    } else if a != b && x == y {
                        alike += 1;
                    }
                }
            }
        }
        assert!(apart > 4000 && alike > 50, "told apart {apart} pairs, {alike} pairs are alike at run time");
        // An effect's own argument of kind effect row: no two are told
        // apart, and every one is the same run-time label.
        let run = effect("Run", false);
        assert_eq!(r.effect(run.id).param_kinds, vec![Kind::EffectRow]);
        let bool_row = Ty::RowExt(ask.label.clone(), vec![Ty::bool()], Box::new(Ty::RowEmpty));
        let rows = [Ty::RowEmpty, row(vec![Ty::int()]), bool_row.clone(), Ty::RowExt(ask.label.clone(), vec![Ty::int()], Box::new(bool_row)), Ty::Rigid(11)];
        for a in &rows {
            for b in &rows {
                for facts in [Some((r, &l.tp)), None] {
                    assert!(!s.label_args_distinct(facts, &run.label, std::slice::from_ref(a), std::slice::from_ref(b)), "`Run[{a:?}]` and `Run[{b:?}]` are told apart");
                }
                let (x, y) = (l.label_ir(run.id, 0, a, &|_| None), l.label_ir(run.id, 0, b, &|_| None));
                assert!(x.is_known() && x == y, "`Run[{a:?}]` and `Run[{b:?}]` lower to {x:?} and {y:?}");
            }
        }
        let distinct = |e: &str, a: &Ty, b: &Ty| s.label_args_distinct(Some((r, &l.tp)), &effect(e, false).label, std::slice::from_ref(a), std::slice::from_ref(b));
        assert!(!distinct("Ask", &fin2, &fin3) && !distinct("Ask", &fin2, &Ty::int()) && !distinct("Ask", &con(TyCon::F16), &con(TyCon::BF16)));
        assert!(distinct("Sh", &fin2, &fin3) && distinct("Sh", &con(TyCon::F16), &con(TyCon::BF16)) && distinct("Ask", &tensor(con(TyCon::F16), fin2.clone()), &tensor(con(TyCon::BF16), fin2.clone())));
        assert!(!distinct("Ask", &tensor(Ty::int(), fin3.clone()), &tensor(Ty::int(), axis.clone())) && !distinct("Ask", &tensor(Ty::int(), fin3.clone()), &tensor(Ty::int(), Ty::Tuple(vec![fin3.clone()]))));
    }

    /// Two instantiations that differ only in a shape or a half-precision
    /// dtype are different Core types; data types without tensor
    /// parameters keep their value-type arguments.
    #[test]
    fn tensor_parameters_tell_shapes_and_dtypes_apart() {
        let c = crate::driver::check_str("decls.ker", DECLS);
        let mut l = Lowerer::new(&c);
        l.declare();
        let r = l.r;
        let user = |n: &str| r.types.iter().find(|t| t.name == n && !r.modules[t.module].is_std()).map(|t| t.id).expect(n);
        let at = |n: &str, args: Vec<Ty>| l.ir(&Ty::Con(TyCon::Adt(user(n)), args));
        let con = |c: TyCon| Ty::Con(c, vec![]);
        assert_ne!(at("Boxed", vec![con(TyCon::Fin(3))]), at("Boxed", vec![con(TyCon::Fin(4))]));
        assert_ne!(at("Typed", vec![con(TyCon::F16), Ty::unit()]), at("Typed", vec![con(TyCon::BF16), Ty::unit()]));
        assert_eq!(at("Row", vec![con(TyCon::Fin(3))]), at("Row", vec![Ty::int()]));
        let opt = l.std_tid("Option").expect("Option");
        assert_eq!(l.ir(&Ty::Con(TyCon::Adt(opt), vec![con(TyCon::F16)])), l.ir(&Ty::Con(TyCon::Adt(opt), vec![con(TyCon::F32)])));
    }
}
