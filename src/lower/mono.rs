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
        for ti in &r.types {
            if ti.builtin.is_some() {
                continue;
            }
            let id = TypeIdx(self.prog.types.len() as u32);
            self.type_map.insert(ti.id, id);
            self.prog.types.push(TypeDef { id, name: ti.name.clone(), params: ti.params.clone(), ctors: vec![] });
            if let Some(f) = crate::ffi::foreign_ty(r, ti) {
                self.prog.ffi.foreign_types.insert(id.0, f);
            }
        }
        for ti in &r.types {
            let Some(&id) = self.type_map.get(&ti.id) else { continue };
            let ctors = ti
                .ctors
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let fields = match &self.t.ctor_schemes[c.index()].ty {
                        Ty::Fn(fs, _, _) => fs.iter().map(|f| self.decl_ty(f, usize::MAX)).collect(),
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
            let mut unbounded = Vec::new();
            let ops = e
                .ops
                .iter()
                .enumerate()
                .map(|(k, o)| {
                    let (params, ret) = match &self.t.op_schemes[o.index()].ty {
                        Ty::Fn(ps, ret, _) => (ps.iter().map(|p| self.decl_ty(p, np)).collect(), self.decl_ty(ret, np)),
                        _ => (vec![], IrType::Erased),
                    };
                    let m = r.op(*o).sig.op_mod();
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
            self.prog.effects.push(EffectDef { id, name: e.name.clone(), params: e.params.clone(), ops, host: e.host, cap: e.is_cap });
            self.unbounded_multi.extend(unbounded);
        }
    }

    /// Declaration types: `Gen(i)` becomes `Param(i)` when `i < params`.
    fn decl_ty(&self, t: &Ty, params: usize) -> IrType {
        let mapped = t.map_vars(&mut |x| match x {
            Ty::Gen(i) if (*i as usize) < params => None,
            Ty::Gen(_) => Some(Ty::Error),
            _ => None,
        });
        self.ir_gen(&mapped)
    }

    fn ir_gen(&self, t: &Ty) -> IrType {
        match t {
            Ty::Gen(i) => IrType::Param(*i),
            other => self.ir_with(other, &|t| match t {
                Ty::Gen(i) => Some(IrType::Param(*i)),
                _ => None,
            }),
        }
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
                if d.is_std || d.kind != DefKind::Fn || d.module != entry || r.scopes[entry].values.get("main").copied() == Some(ValueRef::Def(d.id)) {
                    continue;
                }
                let generic = self.t.schemes.get(&d.id).is_some_and(|sc| sc.kinds.iter().any(|k| !k.is_row()));
                if !generic {
                    let args = self.default_args(d.id);
                    let fid = self.instance(d.id, args);
                    self.prog.exports.push(fid);
                }
            }
        }
        for d in self.extra_roots.clone() {
            let args = self.default_args(d);
            let fid = self.instance(d, args);
            if !self.prog.exports.contains(&fid) {
                self.prog.exports.push(fid);
            }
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
                    let body = self.block_tail(&mut cx, &t.body, 0);
                    self.set_fn(fid, name, Some(format!("test {:?}", t.name)), FnKind::Test, vec![], vec![], IrType::Unit, body, &cx, d.span);
                    self.prog.tests.push(TestDef { name: t.name.clone(), func: fid, source: d.source.0, span: d.span });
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
                                self.core_override_unsupported(d.id, prm.span, "Generating a property input with a hand-written `Arbitrary` impl");
                            }
                        }
                        let ty = self.binder_ty(&cx, prm.id);
                        let l = cx.fresh();
                        cx.env.insert(prm.id, Bind::Local(l, ty.clone()));
                        params.push((l, ty));
                    }
                    let body = self.with_param_pats(&mut cx, &p.params, Box::new(move |s: &mut Lowerer<'r>, c: &mut FnCx| s.block_tail(c, &p.body, 0)));
                    let ptys = params.iter().map(|(_, t)| t.clone()).collect();
                    let ret = match (&p.law, &p.body.tail) {
                        (Some(l), Some(t)) if l.is_effect => self.ety(&cx, t),
                        _ => IrType::Bool,
                    };
                    self.set_fn(fid, name, Some(format!("prop {:?}", p.name)), FnKind::Prop, vec![], params, ret, body, &cx, d.span);
                    self.prog.props.push(PropDef { name: p.name.clone(), func: fid, params: ptys, source: d.source.0, span: d.span, law: p.law.clone() });
                }
                _ => {}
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

    fn root_cx(&self, d: DefId, name: &str) -> FnCx {
        FnCx { name: name.to_string(), def: d, source: self.r.def(d).source.0, next: 0, env: HashMap::new(), mono: HashMap::new(), measure: None, fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() }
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

    /// v0.8 `Tensor[t, s]`: its dtype and static dims.
    fn tensor_ir(&self, args: &[Ty]) -> IrType {
        let dt = args.first().and_then(crate::tensor::lang::dtype_of_ty).unwrap_or(crate::tensor::DType::F64);
        let dims = args.get(1).map(|s| crate::tensor::lang::static_dims(self.r, s)).unwrap_or_default();
        IrType::Tensor(dt, dims)
    }

    fn ir_with(&self, t: &Ty, leaf: &dyn Fn(&Ty) -> Option<IrType>) -> IrType {
        if let Some(x) = leaf(t) {
            return x;
        }
        match t {
            Ty::Con(c, args) => {
                let a = |i: usize| args.get(i).map(|x| self.ir_with(x, leaf)).unwrap_or(IrType::Erased);
                match c {
                    TyCon::Int => IrType::Int,
                    TyCon::Float => IrType::Float,
                    TyCon::Bool => IrType::Bool,
                    TyCon::String => IrType::String,
                    TyCon::Unit => IrType::Unit,
                    TyCon::Array => IrType::Array(Box::new(a(0))),
                    TyCon::Adt(tid) => match self.type_map.get(tid) {
                        Some(id) => {
                            let mut xs: Vec<IrType> = args.iter().map(|x| self.ir_with(x, leaf)).collect();
                            // v1.1: `DeviceTensor[t, s, d]`'s session `d` is
                            // phantom (a rigid skolem, erased): represent it
                            // as `Unit` so native code sees a concrete type.
                            if xs.len() == 3 && self.r.types[tid.index()].name == "DeviceTensor" && self.r.modules[self.r.types[tid.index()].module].is_std() {
                                xs[2] = IrType::Unit;
                            }
                            // Only concrete instantiations: a declaration
                            // type's `Param`s (`Tree[k]` inside `Tree`) are
                            // not a use at other type arguments.
                            if !xs.is_empty() && !xs.iter().any(IrType::has_param) {
                                let mut seen = self.adt_insts.borrow_mut();
                                let v = seen.entry(*id).or_default();
                                if !v.contains(&xs) {
                                    v.push(xs.clone());
                                }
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
                    TyCon::Cap(e) if self.r.effect(*e).name == "Device" && self.r.modules[self.r.effect(*e).module].is_std() => IrType::Int,
                    // v1.2: `Bytes` is a runtime byte string (`Value::Bytes`
                    // in the evaluator, a `KT_DTYPE_BYTES` storage natively).
                    TyCon::Bytes => IrType::Bytes,
                    TyCon::Never | TyCon::Cap(_) => IrType::Erased,
                    // v0.8: index values are ordinals; BF16/F16 scalars are
                    // carried at F32 precision; tensors keep their dtype
                    // and static dims (`-1` for a runtime axis).
                    TyCon::Fin(_) | TyCon::DynFin => IrType::Int,
                    TyCon::BF16 | TyCon::F16 => IrType::F32,
                    TyCon::Tensor => self.tensor_ir(args),
                }
            }
            Ty::Tuple(items) if items.is_empty() => IrType::Unit,
            Ty::Tuple(items) => IrType::Tuple(items.iter().map(|x| self.ir_with(x, leaf)).collect()),
            Ty::Record(row) => {
                let (labels, _) = row.row_parts();
                let mut fs: Vec<(String, IrType)> = labels.into_iter().map(|(l, a)| (label_display(&l).to_string(), a.first().map(|x| self.ir_with(x, leaf)).unwrap_or(IrType::Erased))).collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                IrType::Record(fs)
            }
            Ty::Fn(ps, r, _) => IrType::Fn(ps.iter().map(|x| self.ir_with(x, leaf)).collect(), Box::new(self.ir_with(r, leaf))),
            _ => IrType::Erased,
        }
    }

    pub(super) fn cty(&self, cx: &FnCx, t: &Ty) -> IrType {
        self.ir(&self.conc(cx, t))
    }

    pub(super) fn ety(&self, cx: &FnCx, e: &Expr) -> IrType {
        match self.t.expr_types.get(&e.id) {
            Some(t) => self.cty(cx, t),
            None => IrType::Erased,
        }
    }

    pub(super) fn ety_surface(&self, cx: &FnCx, e: &Expr) -> Ty {
        match self.t.expr_types.get(&e.id) {
            Some(t) => self.conc(cx, t),
            None => Ty::Error,
        }
    }

    pub(super) fn binder_ty(&self, cx: &FnCx, id: NodeId) -> IrType {
        match self.t.binder_types.get(&id) {
            Some(t) => self.cty(cx, t),
            None => IrType::Erased,
        }
    }

    /// v1.1: the `F16` / `BF16` scalars of a binder's concrete type.
    pub(super) fn binder_half(&self, cx: &FnCx, id: NodeId) -> super::ad_pass::Half {
        match self.t.binder_types.get(&id) {
            Some(t) => half_of(&self.conc(cx, t)),
            None => super::ad_pass::Half::No,
        }
    }

    /// The effect's type arguments at a use of operation `o` (instantiated
    /// at `inst`): part of the perform's runtime identity.
    pub(super) fn op_effect_args(&self, cx: &FnCx, o: crate::resolve::OpId, inst: &Ty) -> Vec<IrType> {
        let r = self.r;
        let np = r.effect(r.op(o).effect).params.len();
        if np == 0 {
            return vec![];
        }
        let sc = &self.t.op_schemes[o.index()];
        let cinst = self.conc(cx, inst);
        let mut out = Vec::new();
        match_gen(&sc.ty, &cinst, &mut out);
        (0..np).map(|i| out.get(i).cloned().flatten().map(|t| self.ir(&t)).unwrap_or(IrType::Erased)).collect()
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

    /// Type arguments of definition `d` used at (caller-relative) type `inst`.
    pub(super) fn inst_args(&self, cx: &FnCx, d: DefId, inst: &Ty) -> Vec<Ty> {
        let Some(sc) = self.t.schemes.get(&d) else { return vec![] };
        let cty = self.conc(cx, inst);
        let mut out = Vec::new();
        match_gen(&sc.ty, &cty, &mut out);
        sc.kinds
            .iter()
            .enumerate()
            .map(|(i, k)| match k {
                Kind::RecordRow | Kind::EffectRow => Ty::RowEmpty,
                Kind::Type => out.get(i).cloned().flatten().filter(|t| !matches!(t, Ty::RowEmpty | Ty::RowExt(..))).unwrap_or(Ty::unit()),
            })
            .collect()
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
        let type_args: Vec<&Ty> = args.iter().zip(kinds.iter().chain(std::iter::repeat(&Kind::Type))).filter(|(_, k)| **k == Kind::Type).map(|(t, _)| t).collect();
        let targs: Vec<IrType> = type_args.iter().map(|t| self.ir(t)).collect();
        // rc2 (Fable FB1): the index sets are part of an instance's identity.
        let key = format!("{}|{}", d.0, targs.iter().zip(&type_args).map(|(t, s)| format!("{}{}", t, ix_key(s))).collect::<Vec<_>>().join(","));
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
        self.queue.push_back(Pending { fid, def: d, args });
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
        let mut cx = FnCx { name: name.clone(), def: d, source: r.def(d).source.0, next: 0, env: HashMap::new(), mono, measure: None, fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() };
        let fty = match self.t.schemes.get(&d) {
            Some(sc) => sc.ty.instantiate(&p.args),
            None => Ty::Error,
        };
        let (ptys, ret) = match self.conc(&cx, &fty) {
            Ty::Fn(ps, ret, _) => {
                // v1.1: record the signature's `F16` / `BF16` scalars.
                let fh = super::ad_pass::FnHalf { caps: vec![], params: ps.iter().map(half_of).collect(), ret: half_of(&ret) };
                if !fh.is_empty() {
                    self.halves.insert(p.fid, fh);
                }
                (ps.iter().map(|x| self.ir(x)).collect::<Vec<_>>(), self.ir(&ret))
            }
            _ => (f.params.iter().map(|p| self.binder_ty(&cx, p.id)).collect(), IrType::Erased),
        };
        let mut params = Vec::new();
        for (prm, ty) in f.params.iter().zip(ptys) {
            let l = cx.fresh();
            cx.env.insert(prm.id, Bind::Local(l, ty.clone()));
            params.push((l, ty));
        }
        let plocals: Vec<LocalId> = params.iter().map(|(l, _)| *l).collect();
        if f.ext.is_some() {
            let body = self.extern_body(&mut cx, d, &params, &ret, f.span);
            let origin = Some(r.def(d).qualified.clone());
            self.set_fn(p.fid, name, origin, FnKind::Def, vec![], params, ret, body, &cx, f.span);
            return;
        }
        let witnesses: Vec<Ty> = self.t.throw_witnesses.get(&d).map(|ws| ws.iter().map(|t| self.conc(&cx, t)).collect()).unwrap_or_default();
        // v1.0-rc2 (Sol task 03): the errors `main` lets escape end the
        // program with their `Display` text on both back ends. v1.0-final
        // (Fable FB-1): that conversion lives in a synthetic entry function
        // around `main` (below), never in `main`'s own body, so a caller of
        // `main` (`attempt(main)`, a `handle main() { throw(e) => ... }`)
        // still sees the errors `main` declares.
        let shown: Vec<Ty> = if self.prog.entry == Some(p.fid) { self.uncaught_throw_types(&cx, &fty) } else { Vec::new() };
        let body = if witnesses.is_empty() {
            self.fn_body(&mut cx, f, &plocals, &params, &ret, RecTarget::Def(d), Some(d), &[])
        } else {
            let ids: Vec<NodeId> = f.params.iter().map(|p| p.id).collect();
            let ptys: Vec<IrType> = params.iter().map(|(_, t)| t.clone()).collect();
            let ret2 = ret.clone();
            let ids2 = ids.clone();
            let body_in = move |s: &mut Lowerer<'r>, c: &mut FnCx| {
                let pl: Vec<LocalId> = ids2.iter().map(|id| match c.env.get(id) {
                    Some(Bind::Local(l, _)) => *l,
                    _ => LocalId(0),
                }).collect();
                let ps: Vec<(LocalId, IrType)> = pl.iter().copied().zip(ptys).collect();
                s.fn_body(c, f, &pl, &ps, &ret2, RecTarget::Def(d), Some(d), &[])
            };
            // Fable Twist C: one `Throw[t]` → `Throw[Error]` conversion
            // handler per witness, at this function's boundary.
            self.throw_boundary(&mut cx, witnesses, ThrowAs::Error, ids, ret.clone(), f.span, Box::new(body_in))
        };
        let kind = if r.def(d).kind == DefKind::ImplMethod { FnKind::Method } else { FnKind::Def };
        let origin = Some(r.def(d).qualified.clone());
        let span = f.span;
        self.set_fn(p.fid, name, origin, kind, vec![], params, ret.clone(), body, &cx, span);
        self.prog.functions[p.fid.index()].fbip = fbip_of(&f.attrs);
        self.prog.functions[p.fid.index()].tco = crate::core_ir::tco_of(&f.attrs);
        if !shown.is_empty() {
            self.entry_wrapper(p.fid, d, shown, ret, span);
        }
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
                let b = cx.fresh();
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
        let r = cx.fresh();
        lets.push((r, raw_ty.clone(), IrRhs::Builtin { op: BuiltinOp::FfiCall(idx as u32), args, arg_types }));
        let mut v = r;
        if opt {
            let IrType::Adt(oidx, _) = &kret else { unreachable!() };
            let ctors = &self.prog.types[oidx.index()].ctors;
            let tag_of = |n: &str| ctors.iter().find(|c| c.name == n).map(|c| c.tag);
            let (Some(none), Some(some)) = (tag_of("None"), tag_of("Some")) else {
                return IrExpr::Trap { message: "internal: Option has no None/Some".into(), source, span };
            };
            let z = cx.fresh();
            lets.push((z, IrType::Bool, IrRhs::Builtin { op: BuiltinOp::FfiIsNull, args: vec![Atom::Local(r)], arg_types: vec![raw_ty.clone()] }));
            let (o1, o2) = (cx.fresh(), cx.fresh());
            let mk = |o: LocalId, tag: u32, args: Vec<Atom>| IrExpr::Let { var: o, ty: kret.clone(), rhs: IrRhs::Construct { ty: *oidx, tag, args }, body: Box::new(IrExpr::Atom(Atom::Local(o))) };
            let sw = IrExpr::Switch {
                scrut: Atom::Local(z),
                ty: IrType::Bool,
                arms: vec![SwitchArm { pat: SwitchPat::Bool(true), bindings: vec![], body: mk(o1, none, vec![]) }],
                default: Some(Box::new(mk(o2, some, vec![Atom::Local(r)]))),
            };
            v = cx.fresh();
            lets.push((v, kret.clone(), IrRhs::Expr(Box::new(sw))));
        }
        let mut body = match buf {
            Some(b) if matches!(kret, IrType::Unit) => IrExpr::Atom(Atom::Local(b)),
            Some(b) => {
                let t = cx.fresh();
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
        let ret2 = ret.clone();
        let call = move |_: &mut Lowerer<'r>, c: &mut FnCx| {
            let l = c.fresh();
            IrExpr::Let { var: l, ty: ret2, rhs: IrRhs::CallDirect { func: main, args: vec![] }, body: Box::new(IrExpr::Atom(Atom::Local(l))) }
        };
        let body = self.throw_boundary(&mut cx, shown, ThrowAs::Text, vec![], ret.clone(), span, Box::new(call));
        self.set_fn(fid, name, None, FnKind::Def, vec![], vec![], ret, body, &cx, span);
        self.prog.entry = Some(fid);
    }

    /// v1.0-rc2 (Sol task 03): the error types `main` (of type `fty`) may
    /// let escape that are not already text: each `Throw[t]` of its row
    /// with `t` other than `String`. An uncaught `Throw[String]` reaches the
    /// top level as its text on both back ends; [`ThrowAs::Text`] boundaries
    /// turn every other one into that.
    fn uncaught_throw_types(&self, cx: &FnCx, fty: &Ty) -> Vec<Ty> {
        let r = self.r;
        let Some(label) = r.effects.iter().find(|e| e.name == "Throw" && r.modules[e.module].is_std()).map(|e| e.label.clone()) else {
            return Vec::new();
        };
        let Ty::Fn(_, _, row) = self.conc(cx, fty) else {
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
        let ty = self.t.def_types.get(&d).map(|t| self.cty(&cx, t)).unwrap_or(IrType::Erased);
        let fid = self.alloc_fn();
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
    pub(super) fn default_method(&mut self, cx: &FnCx, tr: TraitId, i: u32, inst: &Ty) -> Option<FnId> {
        let r = self.r;
        let td = r.trait_(tr).def?;
        let ItemKind::Trait(decl) = &r.item(td).kind else { return None };
        let op = decl.methods.get(i as usize)?;
        let body = op.default_body.as_ref()?;
        let ids = r.default_params.get(&(tr, i)).cloned().unwrap_or_default();
        let ms = self.t.method_schemes.get(&(tr, i))?;
        let cinst = self.conc(cx, inst);
        let mut targs = Vec::new();
        match_gen(&ms.ty, &cinst, &mut targs);
        // The generic body's own rigid variables: match the scheme against
        // the parameter types it was checked at.
        let pts: Vec<Ty> = ids.iter().map(|id| self.t.binder_types.get(id).map(|t| self.t.subst.zonk(t)).unwrap_or(Ty::Error)).collect();
        let mut rigid = Vec::new();
        if let Ty::Fn(sps, ..) = &ms.ty {
            for (sp, pt) in sps.iter().zip(&pts) {
                match_gen(sp, pt, &mut rigid);
            }
        }
        let mut mono = cx.mono.clone();
        for (j, rv) in rigid.iter().enumerate() {
            if let (Some(Ty::Rigid(v)), Some(Some(t))) = (rv, targs.get(j)) {
                mono.insert((true, *v), t.clone());
            }
        }
        let (ptys, ret) = match &cinst {
            Ty::Fn(ps, rt, _) => (ps.iter().map(|x| self.ir(x)).collect::<Vec<_>>(), self.ir(rt)),
            _ => (ids.iter().map(|_| IrType::Erased).collect(), IrType::Erased),
        };
        let key = format!("{}#{}|{}{}", tr.0, i, IrType::Fn(ptys.clone(), Box::new(ret.clone())), ix_key(&cinst));
        if let Some(f) = self.defaults.get(&key) {
            return Some(*f);
        }
        let fid = self.alloc_fn();
        self.defaults.insert(key, fid);
        let name = self.unique(&format!("{}.{}<{}>", r.trait_(tr).name, op.name, self.type_name(ptys.first().unwrap_or(&IrType::Unit))));
        let mut dcx = FnCx { name: name.clone(), def: td, source: r.def(td).source.0, next: 0, env: HashMap::new(), mono, measure: None, fn_keys: Vec::new(), vars: HashSet::new(), loops: Vec::new(), ret_loop: None, escape: None, cell_keys: Vec::new() };
        let mut params = Vec::new();
        for (id, t) in ids.iter().zip(&ptys) {
            let l = dcx.fresh();
            dcx.env.insert(*id, Bind::Local(l, t.clone()));
            params.push((l, t.clone()));
        }
        let b = self.fn_block(&mut dcx, body, ret.clone());
        self.set_fn(fid, name, Some(format!("{}.{} (default)", r.trait_(tr).name, op.name)), FnKind::Method, vec![], params, ret, b, &dcx, op.span);
        Some(fid)
    }

    /// Record the hand-written impls of core trait `tr` on the data types a
    /// value of type `t` can contain, through the fields of data types
    /// without one (for the structural comparison / `show`; see
    /// `Typed::reach_core`). False when one is generic (its instance depends
    /// on type arguments the runtime doesn't carry) or the search was
    /// incomplete. An impl for one instantiation of a generic type (`impl
    /// Eq[Box[Int]]`) is checked once lowering is done (`check_core_insts`);
    /// `site` is the function that asked.
    pub(super) fn register_core_impls(&mut self, tr: TraitId, ct: CoreTrait, t: &Ty, site: DefId) -> bool {
        let r = self.r;
        let mut found: Vec<Ty> = Vec::new();
        let complete = self.t.reach_core(r, tr, t, false, &mut |x| {
            if let Ty::Con(TyCon::Adt(_), _) = x {
                if !found.contains(x) {
                    found.push(x.clone());
                }
            }
        });
        let mname = match ct {
            CoreTrait::Eq => "eq",
            CoreTrait::Ord => "cmp",
            CoreTrait::Show => "show",
        };
        let mut ok = complete;
        for x in found {
            let Ty::Con(TyCon::Adt(tid), targs) = &x else { continue };
            let Some(Instance::Impl(imp, iargs)) = self.t.instance_for(r, tr, &x) else { continue };
            let Some((_, md)) = r.impls[imp.index()].methods.iter().find(|(n, _)| n == mname).cloned() else { continue };
            if !iargs.is_empty() {
                ok = false;
                continue;
            }
            let Some(ty) = self.type_map.get(tid).copied() else { continue };
            if !targs.is_empty() {
                let args = targs.iter().map(|a| self.ir(a)).collect();
                let quiet = r.def(site).name.starts_with("$law::eq");
                self.inst_impls.push((ty, args, r.impls[imp.index()].def, quiet));
            }
            if self.prog.core_impls.iter().any(|c| c.ty == ty && c.trait_ == ct) {
                continue;
            }
            let func = self.instance(md, iargs);
            self.prog.core_impls.push(CoreImpl { ty, trait_: ct, func });
        }
        ok
    }

    /// `Typed::mentions_core_override` at a structural compare/show site,
    /// recording each data-type instantiation the site's structural `tr`
    /// operation can reach (what the runtime may hand a registered core impl
    /// there; nothing inside a type whose own `tr` impl handles it).
    pub(super) fn core_override(&mut self, tr: TraitId, t: &Ty, below_head: bool) -> bool {
        let mut reached = Vec::new();
        self.t.reach_core(self.r, tr, t, below_head, &mut |x| {
            if matches!(x, Ty::Con(TyCon::Adt(_), a) if !a.is_empty()) {
                reached.push(x.clone());
            }
        });
        for x in reached {
            if let IrType::Adt(id, xs) = self.ir(&x) {
                let v = self.cmp_insts.entry(id).or_default();
                if !v.contains(&xs) {
                    v.push(xs);
                }
            }
        }
        self.t.mentions_core_override(self.r, tr, t, below_head)
    }

    /// The runtime keys core impls by data type, not by its arguments, so
    /// an impl for one instantiation (`impl Eq[Box[Int]]`, or an alias of
    /// it) is only sound while no other instantiation of that type reaches
    /// a structural comparison or `show`: one the program's structural
    /// sites reach or, when effect laws compare whole observations (handler
    /// states, closure captures) at run time, any the program lowers.
    /// Otherwise it is dropped (values of the type compare structurally),
    /// and a comparison the user wrote that needed it is reported as
    /// unsupported; the law harness's speculative registration is dropped
    /// silently, which only makes the law stricter.
    pub(super) fn check_core_insts(&mut self) {
        let effect_laws = self.prog.props.iter().any(|p| p.law.as_ref().is_some_and(|l| l.is_effect));
        let seen = if effect_laws { self.adt_insts.borrow().clone() } else { self.cmp_insts.clone() };
        let mut reported = HashSet::new();
        for (ty, args, def, quiet) in std::mem::take(&mut self.inst_impls) {
            let others = seen.get(&ty).is_some_and(|v| v.iter().any(|a| !type_args_match(a, &args)));
            if !others {
                continue;
            }
            self.prog.core_impls.retain(|c| c.ty != ty);
            if !quiet && reported.insert(def) {
                let d = self.r.def(def);
                let name = self.prog.types.get(ty.index()).map(|t| t.name.clone()).unwrap_or_default();
                self.diags.push(
                    Diagnostic::error("E_UNSUPPORTED_RUNTIME", d.source, d.span, format!("This impl covers one instantiation of `{}`, but the program also uses `{}` at other type arguments, and the evaluator cannot tell them apart inside a container.", name, name))
                        .with_hint("Compare the value itself, not inside an array, tuple or record."),
                );
            }
        }
    }
}

/// v0.8 (rc2, Fable FB1): the index sets inside a (concrete) type, by
/// position, for instance keys. Core IR erases `Fin[n]` and runtime sets to
/// `Int`, so two instantiations of a shape-generic function (`Fin[1]` and
/// `Fin[3]`, a tuple shape, a runtime set) would otherwise share one
/// specialization and its baked-in sizes. Empty when `t` mentions no index
/// set, so the keys of other programs are unchanged.
pub(super) fn ix_key(t: &Ty) -> String {
    fn mentions(t: &Ty) -> bool {
        match t {
            Ty::Con(TyCon::Fin(_) | TyCon::DynFin, _) => true,
            Ty::Con(_, a) | Ty::Tuple(a) => a.iter().any(mentions),
            Ty::Fn(p, r, _) => p.iter().any(mentions) || mentions(r),
            Ty::Record(r) => mentions(r),
            Ty::RowExt(_, a, r) => a.iter().any(mentions) || mentions(r),
            _ => false,
        }
    }
    fn go(t: &Ty, out: &mut String) {
        match t {
            Ty::Con(TyCon::Fin(n), _) => out.push_str(&format!("F{}", n)),
            Ty::Con(TyCon::DynFin, args) => match args.first() {
                Some(Ty::Rigid(v)) => out.push_str(&format!("D{}", v)),
                _ => out.push_str("D?"),
            },
            Ty::Con(TyCon::Array | TyCon::Adt(_) | TyCon::Tensor | TyCon::Cont, a) | Ty::Tuple(a) => {
                out.push('(');
                for x in a {
                    go(x, out);
                    out.push(',');
                }
                out.push(')');
            }
            Ty::Fn(p, r, _) => {
                out.push('(');
                for x in p {
                    go(x, out);
                    out.push(',');
                }
                out.push_str("->");
                go(r, out);
                out.push(')');
            }
            Ty::Record(row) => {
                let (labels, _) = row.row_parts();
                let mut fs: Vec<(String, Option<Ty>)> = labels.into_iter().map(|(l, a)| (label_display(&l).to_string(), a.into_iter().next())).collect();
                fs.sort_by(|a, b| a.0.cmp(&b.0));
                out.push('{');
                for (n, x) in fs {
                    out.push_str(&n);
                    out.push(':');
                    if let Some(x) = x {
                        go(&x, out);
                    }
                    out.push(',');
                }
                out.push('}');
            }
            _ => out.push('.'),
        }
    }
    let mut out = String::new();
    if mentions(t) {
        go(t, &mut out);
    }
    out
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
