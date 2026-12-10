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
//!
//! v1.2: scopes follow the call chain, not just the package whose code
//! performs the operation (the confused deputy: `app -> dep_a -> dep_b`,
//! where `dep_b` is granted more than `dep_a`). Every function a
//! restricted package reaches is instrumented for the *set* of restricted
//! packages on the static call chain (cloned per chain, as standard-library
//! code is cloned per package), and an operation needs the grant of every
//! one of them: a file or `net_connect` / `net_listen` operation probes
//! once per package in the chain (a path the first refuses stays refused);
//! `Env.env_var`, `Net.net_dial` and `Process.spawn` ask the synthetic
//! host effect `CapsScope` (never handled, never recorded), whose answer
//! carries the whole chain's `env_vars` / `net_hosts` (see
//! [`crate::host::caps_scope_env`], [`crate::host::caps_scope_dial`] and
//! [`crate::host::caps_scope_spawn`]). Environment names never go into a
//! `ReadFS` probe path.

use std::collections::{BTreeMap, BTreeSet};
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
            // v1.2 `Env`: only the grant's exact `env_vars` (deny by
            // default, as `net_hosts`).
            let vars = match grant {
                Some(g) if g.caps.contains(&Capability::Env) => caps.env_vars(name).to_vec(),
                _ => Vec::new(),
            };
            scopes.insert(Capability::Env, Some(vars));
            packages.insert(name.clone(), DirScope { scopes });
        }
        Ok(ScopePolicy { packages })
    }

    /// A digest of the policy (part of a dependency object's stamp, since
    /// the object carries the probes).
    pub fn digest(&self) -> String {
        let mut h = super::HashBuf::new("ker.caps.scope/v2");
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
    /// The synthetic `CapsScope` effect (`scope_env`, `scope_dial`,
    /// `scope_spawn`).
    scope: EffectIdx,
}

/// What a scoped operation needs before it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Site {
    /// A `ReadFS` probe of the path (or host) argument per package.
    Probe(Capability),
    /// `CapsScope.scope_env` on the name argument.
    Env,
    /// `CapsScope.scope_dial` on the host argument.
    Dial,
    /// `CapsScope.scope_spawn` before the spawn.
    Spawn,
}

/// The scoped operation `rhs` performs, if any.
fn site(p: &Program, probe: &[EffectIdx], rhs: &IrRhs) -> Option<Site> {
    match rhs {
        IrRhs::Perform { effect, op, target: None, args, .. } if !probe.contains(effect) && !args.is_empty() => {
            let ed = p.effects.get(effect.index())?;
            let name = ed.ops.get(*op as usize).map(|o| o.name.as_str());
            match (ed.host, ed.name.as_str(), name) {
                (true, "ReadFS", Some("read_file")) => Some(Site::Probe(Capability::ReadFS)),
                (true, "WriteFS", Some("write_file")) => Some(Site::Probe(Capability::WriteFS)),
                (true, "Net", Some("net_connect" | "net_listen")) => Some(Site::Probe(Capability::Net)),
                (true, "Net", Some("net_dial")) => Some(Site::Dial),
                (true, "Env", Some("env_var")) => Some(Site::Env),
                (true, "Process", Some("spawn")) => Some(Site::Spawn),
                _ => None,
            }
        }
        IrRhs::Builtin { op: BuiltinOp::OpenReadDir, args, .. } if !args.is_empty() => Some(Site::Probe(Capability::ReadDir)),
        IrRhs::Builtin { op: BuiltinOp::OpenWriteDir, args, .. } if !args.is_empty() => Some(Site::Probe(Capability::WriteDir)),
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

/// The path (or host, or variable name) argument of the operation in
/// `rhs` (see [`site`]).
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

fn expr_has_site(p: &Program, probe: &[EffectIdx], e: &IrExpr) -> bool {
    fn rhs_has(p: &Program, probe: &[EffectIdx], r: &IrRhs) -> bool {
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

/// A set of restricted packages on a static call chain (sorted).
type Chain = Vec<String>;

/// Instrument `p` for `policy` (see the module documentation). Returns the
/// number of scope checks inserted.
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
    let scope_eff = EffectIdx(p.effects.len() as u32 + 1);
    let synthetic = [effect, scope_eff];
    let probe = Probe { effect, res, res_ty: res_ty.clone(), ok_tag, err_tag, ioe_ty, scope: scope_eff };
    // The restricted package each function belongs to (its home chain),
    // and which functions reach a scoped operation (directly, or through
    // functions they refer to).
    let home: Vec<Chain> = p
        .functions
        .iter()
        .map(|f| p.sources.get(f.source as usize).and_then(|s| source_package(s)).filter(|n| restricted.contains_key(n)).map(|n| vec![n.to_string()]).unwrap_or_default())
        .collect();
    let refs: Vec<Vec<FnId>> = p
        .functions
        .iter()
        .map(|f| {
            let mut v = Vec::new();
            expr_refs(&f.body, &mut v);
            v
        })
        .collect();
    let mut reach: Vec<bool> = p.functions.iter().map(|f| expr_has_site(p, &synthetic, &f.body)).collect();
    loop {
        let mut changed = false;
        for i in 0..reach.len() {
            if !reach[i] && refs[i].iter().any(|g| reach.get(g.index()).copied().unwrap_or(false)) {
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
    p.effects.push(EffectDef {
        id: scope_eff,
        name: "CapsScope".to_string(),
        params: vec![],
        ops: vec![
            OpDef { name: "scope_env".to_string(), params: vec![IrType::String, IrType::String], ret: IrType::String, multi: false, abort: false },
            OpDef { name: "scope_dial".to_string(), params: vec![IrType::String, IrType::String], ret: IrType::String, multi: false, abort: false },
            OpDef { name: "scope_spawn".to_string(), params: vec![IrType::String], ret: IrType::Unit, multi: false, abort: false },
        ],
        host: true,
        cap: false,
    });
    // Clones start from the functions as lowered (a package's own functions
    // are instrumented in place for their home chain below).
    let originals: BTreeMap<u32, crate::core_ir::Function> = reach.iter().enumerate().filter(|(_, r)| **r).map(|(i, _)| (i as u32, p.functions[i].clone())).collect();
    let mut clones: BTreeMap<(Chain, u32), FnId> = BTreeMap::new();
    let mut work: Vec<(FnId, Chain)> = Vec::new();
    for (i, h) in home.iter().enumerate() {
        if !h.is_empty() && reach[i] {
            work.push((FnId(i as u32), h.clone()));
        }
    }
    let mut probes = 0;
    while let Some((fid, chain)) = work.pop() {
        let mut f = std::mem::replace(&mut p.functions[fid.index()].body, IrExpr::Atom(Atom::Unit));
        let mut next = p.functions[fid.index()].num_locals;
        // Redirect references to functions that reach a scoped operation to
        // their clones for the chain they would run under: this chain plus
        // their own package.
        let mut wanted = Vec::new();
        expr_refs(&f, &mut wanted);
        wanted.retain(|g| originals.contains_key(&g.0));
        let mut map: BTreeMap<u32, FnId> = BTreeMap::new();
        for g in wanted {
            let own = &home[g.index()];
            let mut set: BTreeSet<String> = chain.iter().cloned().collect();
            set.extend(own.iter().cloned());
            let target: Chain = set.into_iter().collect();
            if target == *own {
                // `g` itself, instrumented in place for its own package.
                continue;
            }
            let key = (target.clone(), g.0);
            let id = match clones.get(&key) {
                Some(id) => *id,
                None => {
                    let id = FnId(p.functions.len() as u32);
                    let mut c = originals[&g.0].clone();
                    c.id = id;
                    c.name = format!("{}#caps_{}", c.name, target.join("+"));
                    c.origin = None;
                    p.functions.push(c);
                    clones.insert(key, id);
                    work.push((id, target));
                    id
                }
            };
            map.insert(g.0, id);
        }
        let mut redirect = |g: FnId| map.get(&g.0).copied().unwrap_or(g);
        let mut cx = Rewriter { p, probe: &probe, synthetic: &synthetic, restricted: &restricted, chain: &chain, next_local: &mut next, probes: 0, redirect: &mut redirect };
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
    synthetic: &'a [EffectIdx],
    restricted: &'a BTreeMap<&'a str, &'a DirScope>,
    chain: &'a [String],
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

    /// The chain's grants of a scoped capability for a `CapsScope` check:
    /// `pkg\1item\2item...` per package, joined by `\3`.
    fn chain_spec(&self, cap: Capability) -> String {
        let mut out = Vec::new();
        for pkg in self.chain {
            let items = self.restricted.get(pkg.as_str()).and_then(|s| s.of(cap)).map(|v| v.join("\u{2}")).unwrap_or_default();
            out.push(format!("{}\u{1}{}", pkg, items));
        }
        out.join("\u{3}")
    }

    fn expr(&mut self, e: IrExpr) -> IrExpr {
        match e {
            IrExpr::Let { var, ty, rhs, body } => {
                let mut rhs = self.rhs(rhs);
                let body = Box::new(self.expr(*body));
                let Some(site) = site(self.p, self.synthetic, &rhs) else { return IrExpr::Let { var, ty, rhs, body } };
                // Bindings evaluated before the operation, innermost last.
                let mut pre: Vec<(LocalId, IrType, IrRhs)> = Vec::new();
                let pr = self.probe;
                match site {
                    Site::Probe(cap) => {
                        let scoped: Vec<(&str, &Vec<String>)> = self.chain.iter().filter_map(|pkg| self.restricted.get(pkg.as_str()).and_then(|s| s.of(cap)).map(|d| (pkg.as_str(), d))).collect();
                        if scoped.is_empty() {
                            return IrExpr::Let { var, ty, rhs, body };
                        }
                        let Some(path) = path_arg(&mut rhs) else { return IrExpr::Let { var, ty, rhs, body } };
                        let mut cur = std::mem::replace(path, Atom::Unit);
                        let mode = if cap == Capability::Net {
                            if net_listen_site(self.p, &rhs) { "listen on" } else { "connect to" }
                        } else if cap.writes() {
                            "write"
                        } else {
                            "read"
                        };
                        for (pkg, dirs) in scoped {
                            let (s, r, x, err, p2) = (self.local(), self.local(), self.local(), self.local(), self.local());
                            self.probes += 1;
                            let prefix = format!("{}{}\u{1}{}\u{1}{}\u{1}", CAPS_PROBE_MAGIC, pkg, mode, dirs.join("\u{2}"));
                            let denied = format!("{}dependency `{}`: the scope probe failed", CAPS_DENIED_PREFIX, pkg);
                            let switch = IrExpr::Switch {
                                scrut: Atom::Local(r),
                                ty: pr.res_ty.clone(),
                                arms: vec![
                                    SwitchArm { pat: SwitchPat::Ctor { ty: pr.res, tag: pr.ok_tag }, bindings: vec![(x, IrType::String)], body: IrExpr::Atom(Atom::Local(x)) },
                                    SwitchArm { pat: SwitchPat::Ctor { ty: pr.res, tag: pr.err_tag }, bindings: vec![(err, pr.ioe_ty.clone())], body: IrExpr::Atom(Atom::Str(denied)) },
                                ],
                                default: None,
                            };
                            pre.push((s, IrType::String, IrRhs::Builtin { op: BuiltinOp::StrConcat, args: vec![Atom::Str(prefix), cur], arg_types: vec![IrType::String, IrType::String] }));
                            pre.push((r, pr.res_ty.clone(), IrRhs::Perform { effect: pr.effect, op: 0, args: vec![Atom::Local(s)], effect_args: vec![], target: None }));
                            pre.push((p2, IrType::String, IrRhs::Expr(Box::new(switch))));
                            cur = Atom::Local(p2);
                        }
                        *path_arg(&mut rhs).expect("path argument") = cur;
                    }
                    Site::Env | Site::Dial => {
                        if self.chain.is_empty() {
                            return IrExpr::Let { var, ty, rhs, body };
                        }
                        let (cap, op) = if site == Site::Env { (Capability::Env, 0) } else { (Capability::Net, 1) };
                        let spec = self.chain_spec(cap);
                        let Some(arg) = path_arg(&mut rhs) else { return IrExpr::Let { var, ty, rhs, body } };
                        let orig = std::mem::replace(arg, Atom::Unit);
                        let checked = self.local();
                        *path_arg(&mut rhs).expect("scoped argument") = Atom::Local(checked);
                        self.probes += 1;
                        pre.push((checked, IrType::String, IrRhs::Perform { effect: pr.scope, op, args: vec![Atom::Str(spec), orig], effect_args: vec![], target: None }));
                    }
                    Site::Spawn => {
                        if self.chain.is_empty() {
                            return IrExpr::Let { var, ty, rhs, body };
                        }
                        let spec = self.chain_spec(Capability::Env);
                        let u = self.local();
                        self.probes += 1;
                        pre.push((u, IrType::Unit, IrRhs::Perform { effect: pr.scope, op: 2, args: vec![Atom::Str(spec)], effect_args: vec![], target: None }));
                    }
                }
                let mut out = IrExpr::Let { var, ty, rhs, body };
                for (v, t, r) in pre.into_iter().rev() {
                    out = IrExpr::Let { var: v, ty: t, rhs: r, body: Box::new(out) };
                }
                out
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
