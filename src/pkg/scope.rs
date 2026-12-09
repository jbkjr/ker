//! Run-time enforcement of `ker.caps` directory scopes (A4/F-B3).
//!
//! A grant's `read_dirs` / `write_dirs` narrow what a dependency's code may
//! touch. The capability check (`check_caps`) only sees effect rows, so the
//! scope is enforced when the program runs: [`instrument`] rewrites the core
//! IR so that every file-system operation a dependency performs (a host
//! `read_file` / `write_file`, `fs::open_read_dir` / `open_write_dir`, also
//! inside the standard-library wrappers it calls) first asks the host, through
//! a *probe* (see [`crate::host::caps_probe`]), whether the path lies under a
//! granted directory. The probe is a host `ReadFS.read_file` on a synthetic
//! effect nothing handles, so the reference evaluator (`StdHost`) and the
//! native runtime (`kt_host_read_file`) answer it alike, and a handler the
//! program installs cannot intercept it. A denied path is replaced by a
//! marker every host file operation refuses with `PermissionDenied`.
//!
//! Attribution is by the source a function was lowered from: `pkg:NAME/..`
//! (a package's own modules) and `kiface:NAME/..` (a dependency's templates
//! specialized in a client). The root package is never restricted.
//!
//! v0.6: `net_hosts` scopes `Net` the same way. Every `net_connect` /
//! `net_listen` a dependency performs first probes the host with the
//! dependency's host patterns (mode `connect to` / `listen on`); a host
//! outside them is replaced by a denial marker that the host's network
//! layer refuses with `E_NET_DENIED` before any socket is created. A
//! dependency without a `Net` grant, or with no `net_hosts`, reaches no
//! host (deny by default).

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use super::caps::{Capability, CapsFile, CAPS_FILE};
use super::lock::DepGraph;
use super::PkgResult;
use crate::core_ir::{Atom, BuiltinOp, EffectDef, EffectIdx, FnId, IrExpr, IrRhs, IrType, LocalId, OpDef, Program, SwitchArm, SwitchPat, TypeIdx};
use crate::host::{CAPS_DENIED_PREFIX, CAPS_PROBE_MAGIC};

/// Where one package's file operations may go, per path-scoped capability:
/// `None` = anywhere (granted without a directory list), `Some(dirs)` = only
/// under these absolute directories (empty: nowhere).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DirScope {
    pub scopes: BTreeMap<Capability, Option<Vec<String>>>,
}

impl DirScope {
    fn of(&self, cap: Capability) -> Option<&Vec<String>> {
        match self.scopes.get(&cap) {
            Some(s) => s.as_ref(),
            None => None,
        }
    }

    fn restricted(&self) -> bool {
        self.scopes.values().any(|s| s.is_some())
    }
}

/// The root's `ker.caps` directory scopes for every other package.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScopePolicy {
    pub packages: BTreeMap<String, DirScope>,
}

const PATH_CAPS: [Capability; 4] = [Capability::ReadFS, Capability::WriteFS, Capability::ReadDir, Capability::WriteDir];

impl ScopePolicy {
    /// The policy of the workspace `graph`: a dependency without a grant, or
    /// without the capability, may touch no file; a grant with a directory
    /// list reaches only those directories (resolved against the root
    /// package's directory).
    pub fn for_graph(graph: &DepGraph) -> PkgResult<ScopePolicy> {
        let root = &graph.packages[&graph.root];
        let caps = if root.dir.join(CAPS_FILE).is_file() { CapsFile::load(&root.dir)? } else { CapsFile::default() };
        let base = std::fs::canonicalize(&root.dir).unwrap_or_else(|_| root.dir.clone());
        let mut packages = BTreeMap::new();
        for (name, p) in &graph.packages {
            if *name == graph.root {
                continue;
            }
            let grant = caps.grants.get(name).filter(|g| g.dep_digest == p.digest);
            let mut scopes = BTreeMap::new();
            for cap in PATH_CAPS {
                // `fs::open_read_dir` / `open_write_dir` are typed `ReadFS` /
                // `WriteFS` (the handle they mint is a scoped `ReadDir@s` /
                // `WriteDir@s`), so a `ReadFS` grant also opens directory
                // handles, scoped by the same `read_dirs` (section 1.3;
                // Fable rc2 High).
                let file_cap = match cap {
                    Capability::ReadDir => Capability::ReadFS,
                    Capability::WriteDir => Capability::WriteFS,
                    c => c,
                };
                let s = match grant {
                    Some(g) if g.caps.contains(&cap) || g.caps.contains(&file_cap) => {
                        let dirs = if cap.writes() { &g.write_dirs } else { &g.read_dirs };
                        if dirs.is_empty() {
                            None
                        } else {
                            Some(dirs.iter().filter_map(|d| scope_dir(&base, d)).collect())
                        }
                    }
                    _ => Some(Vec::new()),
                };
                scopes.insert(cap, s);
            }
            // v0.6 `Net`: a dependency reaches only its grant's `net_hosts`
            // (deny by default: no grant, or a grant without hosts, reaches
            // nothing).
            let hosts = match grant {
                Some(g) if g.caps.contains(&Capability::Net) => g.net_hosts.clone(),
                _ => Vec::new(),
            };
            scopes.insert(Capability::Net, Some(hosts));
            packages.insert(name.clone(), DirScope { scopes });
        }
        Ok(ScopePolicy { packages })
    }

    /// A digest of the policy (part of a dependency object's stamp, since
    /// the object carries the probes).
    pub fn digest(&self) -> String {
        let mut h = super::HashBuf::new("ker.caps.scope/v1");
        h.u64(self.packages.len() as u64);
        for (name, s) in &self.packages {
            h.str(name);
            for (cap, dirs) in &s.scopes {
                h.str(cap.as_str());
                match dirs {
                    None => {
                        h.str("*");
                    }
                    Some(ds) => {
                        h.u64(ds.len() as u64);
                        for d in ds {
                            h.str(d);
                        }
                    }
                }
            }
        }
        h.digest()
    }
}

/// `dir` (relative to the root package, which it must not leave) as an
/// absolute path, canonical when it exists.
fn scope_dir(base: &Path, dir: &str) -> Option<String> {
    let mut out = base.to_path_buf();
    for c in Path::new(dir).components() {
        match c {
            Component::CurDir => {}
            Component::Normal(s) => out.push(s),
            _ => return None,
        }
    }
    let out: PathBuf = std::fs::canonicalize(&out).unwrap_or(out);
    let s = out.to_str()?.to_string();
    if s.contains(['\u{0}', '\u{1}', '\u{2}']) {
        return None;
    }
    Some(s)
}

/// The package a source name belongs to (`pkg:NAME/..`, `kiface:NAME/..`).
pub fn source_package(source: &str) -> Option<&str> {
    let rest = source.strip_prefix("pkg:").or_else(|| source.strip_prefix("kiface:"))?;
    Some(rest.split('/').next().unwrap_or(rest))
}

struct Probe {
    effect: EffectIdx,
    res: TypeIdx,
    res_ty: IrType,
    ok_tag: u32,
    err_tag: u32,
    ioe_ty: IrType,
}

/// The file-system operation `rhs` performs, if any: its capability.
fn site(p: &Program, probe: EffectIdx, rhs: &IrRhs) -> Option<Capability> {
    match rhs {
        IrRhs::Perform { effect, op, target: None, args, .. } if *effect != probe && !args.is_empty() => {
            let ed = p.effects.get(effect.index())?;
            let name = ed.ops.get(*op as usize).map(|o| o.name.as_str());
            match (ed.host, ed.name.as_str(), name) {
                (true, "ReadFS", Some("read_file")) => Some(Capability::ReadFS),
                (true, "WriteFS", Some("write_file")) => Some(Capability::WriteFS),
                (true, "Net", Some("net_connect" | "net_listen")) => Some(Capability::Net),
                _ => None,
            }
        }
        IrRhs::Builtin { op: BuiltinOp::OpenReadDir, args, .. } if !args.is_empty() => Some(Capability::ReadDir),
        IrRhs::Builtin { op: BuiltinOp::OpenWriteDir, args, .. } if !args.is_empty() => Some(Capability::WriteDir),
        IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => site(p, probe, body),
        _ => None,
    }
}

/// Whether the `Net` operation in `rhs` (see [`site`]) is `net_listen`.
fn net_listen_site(p: &Program, rhs: &IrRhs) -> bool {
    match rhs {
        IrRhs::Perform { effect, op, .. } => p.effects.get(effect.index()).and_then(|e| e.ops.get(*op as usize)).is_some_and(|o| o.name == "net_listen"),
        IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => net_listen_site(p, body),
        _ => false,
    }
}

/// The path argument of the operation in `rhs` (see [`site`]).
fn path_arg(rhs: &mut IrRhs) -> Option<&mut Atom> {
    match rhs {
        IrRhs::Perform { args, .. } | IrRhs::Builtin { args, .. } => args.first_mut(),
        IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => path_arg(body),
        _ => None,
    }
}

/// Function ids an rhs refers to statically.
fn rhs_refs(r: &IrRhs, out: &mut Vec<FnId>) {
    match r {
        IrRhs::CallDirect { func, .. } | IrRhs::MakeClosure { func, .. } => out.push(*func),
        IrRhs::Handle(h) => {
            out.push(h.body.func);
            out.extend(h.ret.as_ref().map(|c| c.func));
            out.extend(h.finally.as_ref().map(|c| c.func));
            out.extend(h.clauses.iter().map(|c| c.handler.func));
        }
        IrRhs::Expr(e) | IrRhs::Loop { body: e, .. } => expr_refs(e, out),
        IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => rhs_refs(body, out),
        _ => {}
    }
}

fn expr_refs(e: &IrExpr, out: &mut Vec<FnId>) {
    match e {
        IrExpr::Let { rhs, body, .. } => {
            rhs_refs(rhs, out);
            expr_refs(body, out);
        }
        IrExpr::Switch { arms, default, .. } => {
            arms.iter().for_each(|a| expr_refs(&a.body, out));
            if let Some(d) = default {
                expr_refs(d, out);
            }
        }
        _ => {}
    }
}

fn expr_has_site(p: &Program, probe: EffectIdx, e: &IrExpr) -> bool {
    fn rhs_has(p: &Program, probe: EffectIdx, r: &IrRhs) -> bool {
        site(p, probe, r).is_some()
            || match r {
                IrRhs::Expr(e) | IrRhs::Loop { body: e, .. } => expr_has_site(p, probe, e),
                IrRhs::Mask { body, .. } | IrRhs::Dup { body, .. } => rhs_has(p, probe, body),
                _ => false,
            }
    }
    match e {
        IrExpr::Let { rhs, body, .. } => rhs_has(p, probe, rhs) || expr_has_site(p, probe, body),
        IrExpr::Switch { arms, default, .. } => arms.iter().any(|a| expr_has_site(p, probe, &a.body)) || default.as_deref().is_some_and(|d| expr_has_site(p, probe, d)),
        _ => false,
    }
}

/// Instrument `p` for `policy` (see the module documentation). Returns the
/// number of probes inserted.
pub fn instrument(p: &mut Program, policy: &ScopePolicy) -> usize {
    let restricted: BTreeMap<&str, &DirScope> = policy.packages.iter().filter(|(_, s)| s.restricted()).map(|(n, s)| (n.as_str(), s)).collect();
    if restricted.is_empty() {
        return 0;
    }
    let (Some(res), Some(ioe)) = (p.std_type("Result"), p.std_type("IoError")) else { return 0 };
    let tags = |name: &str| p.types[res.index()].ctors.iter().find(|c| c.name == name || c.name.ends_with(&format!("::{}", name))).map(|c| c.tag);
    let (Some(ok_tag), Some(err_tag)) = (tags("Ok"), tags("Err")) else { return 0 };
    let ioe_ty = IrType::Adt(ioe, vec![]);
    let res_ty = IrType::Adt(res, vec![IrType::String, ioe_ty.clone()]);
    let effect = EffectIdx(p.effects.len() as u32);
    let probe = Probe { effect, res, res_ty: res_ty.clone(), ok_tag, err_tag, ioe_ty };
    // Which functions belong to a restricted package, and which others (the
    // standard library) reach a file operation.
    let owner: Vec<Option<String>> = p.functions.iter().map(|f| p.sources.get(f.source as usize).and_then(|s| source_package(s)).filter(|n| restricted.contains_key(n)).map(str::to_string)).collect();
    let is_pkg: Vec<bool> = p.functions.iter().map(|f| p.sources.get(f.source as usize).and_then(|s| source_package(s)).is_some()).collect();
    let refs: Vec<Vec<FnId>> = p.functions.iter().map(|f| {
        let mut v = Vec::new();
        expr_refs(&f.body, &mut v);
        v
    }).collect();
    let mut reach: Vec<bool> = p.functions.iter().enumerate().map(|(i, f)| !is_pkg[i] && expr_has_site(p, effect, &f.body)).collect();
    loop {
        let mut changed = false;
        for i in 0..reach.len() {
            if !reach[i] && !is_pkg[i] && refs[i].iter().any(|g| reach.get(g.index()).copied().unwrap_or(false)) {
                reach[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    p.effects.push(EffectDef {
        id: effect,
        name: "ReadFS".to_string(),
        params: vec![],
        ops: vec![OpDef { name: "read_file".to_string(), params: vec![IrType::String], ret: res_ty, multi: false, abort: false }],
        host: true,
        cap: false,
    });
    let mut clones: BTreeMap<(String, u32), FnId> = BTreeMap::new();
    let mut work: Vec<(FnId, String)> = Vec::new();
    for (i, o) in owner.iter().enumerate() {
        if let Some(pkg) = o {
            work.push((FnId(i as u32), pkg.clone()));
        }
    }
    let mut probes = 0;
    while let Some((fid, pkg)) = work.pop() {
        let scope = restricted[pkg.as_str()];
        let mut f = std::mem::replace(&mut p.functions[fid.index()].body, IrExpr::Atom(Atom::Unit));
        let mut next = p.functions[fid.index()].num_locals;
        // Redirect references to standard-library functions that reach a
        // file operation to this package's instrumented clones.
        let mut wanted = Vec::new();
        expr_refs(&f, &mut wanted);
        wanted.retain(|g| reach.get(g.index()).copied().unwrap_or(false));
        let mut map: BTreeMap<u32, FnId> = BTreeMap::new();
        for g in wanted {
            let key = (pkg.clone(), g.0);
            let id = match clones.get(&key) {
                Some(id) => *id,
                None => {
                    let id = FnId(p.functions.len() as u32);
                    let mut c = p.functions[g.index()].clone();
                    c.id = id;
                    c.name = format!("{}#caps_{}", c.name, pkg);
                    c.origin = None;
                    p.functions.push(c);
                    reach.push(false);
                    clones.insert(key, id);
                    work.push((id, pkg.clone()));
                    id
                }
            };
            map.insert(g.0, id);
        }
        let mut redirect = |g: FnId| map.get(&g.0).copied().unwrap_or(g);
        let mut cx = Rewriter { p, probe: &probe, scope, pkg: &pkg, next_local: &mut next, probes: 0, redirect: &mut redirect };
        f = cx.expr(f);
        probes += cx.probes;
        let func = &mut p.functions[fid.index()];
        func.body = f;
        func.num_locals = next;
    }
    probes
}

struct Rewriter<'a> {
    p: &'a Program,
    probe: &'a Probe,
    scope: &'a DirScope,
    pkg: &'a str,
    next_local: &'a mut u32,
    probes: usize,
    redirect: &'a mut dyn FnMut(FnId) -> FnId,
}

impl Rewriter<'_> {
    fn local(&mut self) -> LocalId {
        let l = LocalId(*self.next_local);
        *self.next_local += 1;
        l
    }

    fn expr(&mut self, e: IrExpr) -> IrExpr {
        match e {
            IrExpr::Let { var, ty, rhs, body } => {
                let mut rhs = self.rhs(rhs);
                let body = Box::new(self.expr(*body));
                let Some(cap) = site(self.p, self.probe.effect, &rhs) else { return IrExpr::Let { var, ty, rhs, body } };
                let Some(dirs) = self.scope.of(cap) else { return IrExpr::Let { var, ty, rhs, body } };
                let Some(path) = path_arg(&mut rhs) else { return IrExpr::Let { var, ty, rhs, body } };
                let orig = std::mem::replace(path, Atom::Unit);
                let (s, r, x, err, p2) = (self.local(), self.local(), self.local(), self.local(), self.local());
                *path_arg(&mut rhs).expect("path argument") = Atom::Local(p2);
                self.probes += 1;
                let mode = if cap == Capability::Net {
                    if net_listen_site(self.p, &rhs) { "listen on" } else { "connect to" }
                } else if cap.writes() {
                    "write"
                } else {
                    "read"
                };
                let prefix = format!("{}{}\u{1}{}\u{1}{}\u{1}", CAPS_PROBE_MAGIC, self.pkg, mode, dirs.join("\u{2}"));
                let denied = format!("{}dependency `{}`: the scope probe failed", CAPS_DENIED_PREFIX, self.pkg);
                let pr = self.probe;
                let switch = IrExpr::Switch {
                    scrut: Atom::Local(r),
                    ty: pr.res_ty.clone(),
                    arms: vec![
                        SwitchArm { pat: SwitchPat::Ctor { ty: pr.res, tag: pr.ok_tag }, bindings: vec![(x, IrType::String)], body: IrExpr::Atom(Atom::Local(x)) },
                        SwitchArm { pat: SwitchPat::Ctor { ty: pr.res, tag: pr.err_tag }, bindings: vec![(err, pr.ioe_ty.clone())], body: IrExpr::Atom(Atom::Str(denied)) },
                    ],
                    default: None,
                };
                let op = IrExpr::Let { var, ty, rhs, body };
                let resolved = IrExpr::Let { var: p2, ty: IrType::String, rhs: IrRhs::Expr(Box::new(switch)), body: Box::new(op) };
                let probe = IrExpr::Let {
                    var: r,
                    ty: pr.res_ty.clone(),
                    rhs: IrRhs::Perform { effect: pr.effect, op: 0, args: vec![Atom::Local(s)], effect_args: vec![], target: None },
                    body: Box::new(resolved),
                };
                IrExpr::Let {
                    var: s,
                    ty: IrType::String,
                    rhs: IrRhs::Builtin { op: BuiltinOp::StrConcat, args: vec![Atom::Str(prefix), orig], arg_types: vec![IrType::String, IrType::String] },
                    body: Box::new(probe),
                }
            }
            IrExpr::Switch { scrut, ty, arms, default } => IrExpr::Switch {
                scrut,
                ty,
                arms: arms.into_iter().map(|a| SwitchArm { pat: a.pat, bindings: a.bindings, body: self.expr(a.body) }).collect(),
                default: default.map(|d| Box::new(self.expr(*d))),
            },
            other => other,
        }
    }

    fn rhs(&mut self, r: IrRhs) -> IrRhs {
        match r {
            IrRhs::CallDirect { func, args } => IrRhs::CallDirect { func: (self.redirect)(func), args },
            IrRhs::MakeClosure { func, captures } => IrRhs::MakeClosure { func: (self.redirect)(func), captures },
            IrRhs::Handle(mut h) => {
                h.body.func = (self.redirect)(h.body.func);
                if let Some(c) = h.ret.as_mut() {
                    c.func = (self.redirect)(c.func);
                }
                if let Some(c) = h.finally.as_mut() {
                    c.func = (self.redirect)(c.func);
                }
                for c in &mut h.clauses {
                    c.handler.func = (self.redirect)(c.handler.func);
                }
                IrRhs::Handle(h)
            }
            IrRhs::Expr(e) => IrRhs::Expr(Box::new(self.expr(*e))),
            IrRhs::Loop { id, body } => IrRhs::Loop { id, body: Box::new(self.expr(*body)) },
            IrRhs::Mask { label, behind, body } => IrRhs::Mask { label, behind, body: Box::new(self.rhs(*body)) },
            IrRhs::Dup { label, body } => IrRhs::Dup { label, body: Box::new(self.rhs(*body)) },
            other => other,
        }
    }
}
