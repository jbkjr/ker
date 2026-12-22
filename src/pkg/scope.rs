//! Run-time enforcement of `ker.caps` directory scopes (A4/F-B3).
//!
//! A grant's `read_dirs` / `write_dirs` narrow what a dependency's code may
//! touch. The capability check (`check_caps`) only sees effect rows, so the
//! scope is enforced when the program runs: [`lower_confined`] lowers every
//! package program through [`instrument`], which rewrites the core
//! IR so that every file-system operation a dependency performs (a host
//! `read_file` / `write_file`, `fs::open_read_dir` / `open_write_dir`, also
//! inside the standard-library wrappers it calls) first asks the host, through
//! a *probe* (see [`crate::host::caps_probe_spec`]), whether the path lies
//! under a granted directory. The probe is the operation `scope_probe` of the
//! host effect `CapsScope`, which exists only in the rewritten core IR: no
//! program can name it, so no handler a program installs answers it. The
//! reference evaluator (`HostEnv::check_path_scope`) and the native runtime
//! (`kt_caps_probe`) answer it alike. A denied path is replaced by a
//! marker that the operation refuses with `PermissionDenied` before any
//! host sees it (the evaluator before calling its `HostEnv`, the native
//! runtime in its host functions).
//!
//! Attribution is by the source a function was lowered from: `pkg:NAME/..`
//! (a package's own modules) and `kiface:NAME/..` (a dependency's templates
//! specialized in a client). The root package is never restricted.
//!
//! v0.6: `net_hosts` scopes `Net` the same way. Every `net_connect` /
//! `net_listen` a dependency performs first probes the host with the
//! dependency's host patterns (mode `connect to` / `listen on`); a host
//! outside them is replaced by a denial marker that the operation refuses
//! with `E_NET_DENIED` before any socket is created. A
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
use crate::core_ir::{Atom, BuiltinOp, EffectDef, EffectIdx, FnId, GlobalId, IrExpr, IrRhs, IrType, LocalId, OpDef, Program, SwitchArm, SwitchPat};
use crate::diag::Diagnostic;
use crate::driver::Checked;
use crate::resolve::DefId;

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
                        dirs.as_ref().map(|ds| ds.iter().filter_map(|d| scope_dir(&base, d)).collect())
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
    if s.chars().any(char::is_control) {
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
    /// The synthetic `CapsScope` effect (`scope_env`, `scope_dial`,
    /// `scope_spawn`, `scope_enter`, `scope_leave`, `scope_path`,
    /// `scope_view`, `scope_probe`).
    scope: EffectIdx,
}

/// What a scoped operation needs before it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Site {
    /// `CapsScope.scope_probe` on the path (or host) argument, per package.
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
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => site(p, probe, body),
        _ => None,
    }
}

/// Whether the `Net` operation in `rhs` (see [`site`]) is `net_listen`.
fn net_listen_site(p: &Program, rhs: &IrRhs) -> bool {
    match rhs {
        IrRhs::Perform { effect, op, .. } => p.effects.get(effect.index()).and_then(|e| e.ops.get(*op as usize)).is_some_and(|o| o.name == "net_listen"),
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => net_listen_site(p, body),
        _ => false,
    }
}

/// The path (or host, or variable name) argument of the operation in
/// `rhs` (see [`site`]).
fn path_arg(rhs: &mut IrRhs) -> Option<&mut Atom> {
    match rhs {
        IrRhs::Perform { args, .. } | IrRhs::Builtin { args, .. } => args.first_mut(),
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => path_arg(body),
        _ => None,
    }
}

/// How an rhs of restricted code changes the dynamic scope (Wave 6A DB-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dyn {
    /// Code the static chain cannot see runs inside it (a closure call or
    /// a user effect's handler): the function's chain joins the dynamic
    /// scope around it. (`par_map`, `isolate::run` and `task::spawn` take
    /// pure callbacks, which perform no scoped operation; their child
    /// contexts start with a copy of the caller's scope all the same.)
    Enter,
    /// A non-tail `resume`: its own entry marks where the resumer's scope
    /// ends, so that nothing the continuation leaves behind outlives it.
    Mark,
}

/// The dynamic-scope change `rhs` needs in restricted code, if any.
fn dyn_site(p: &Program, synthetic: &[EffectIdx], rhs: &IrRhs) -> Option<Dyn> {
    match rhs {
        IrRhs::CallIndirect { .. } => Some(Dyn::Enter),
        // Any non-synthetic effect (user or host) may be intercepted by a
        // handler in a more-privileged caller (compiler-internal `#var` /
        // `#with` / `#finally` prompts excepted).
        IrRhs::Perform { effect, .. } if !synthetic.contains(effect) && p.effects.get(effect.index()).is_some_and(|e| !e.name.contains('#')) => Some(Dyn::Enter),
        IrRhs::Resume { .. } => Some(Dyn::Mark),
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => dyn_site(p, synthetic, body),
        _ => None,
    }
}

/// Visit every atom an rhs reads directly (not nested expressions).
/// The globals an rhs reads directly or in its nested expressions.
fn rhs_globals(r: &IrRhs, out: &mut Vec<GlobalId>) {
    let mut push = |a: &Atom| {
        if let Atom::Global(g) = a {
            out.push(*g);
        }
    };
    match r {
        IrRhs::Atom(a) | IrRhs::FieldGet { base: a, .. } | IrRhs::ContractCheck { cond: a, .. } | IrRhs::Assign { value: a, .. } | IrRhs::Break { value: a, .. } => push(a),
        IrRhs::Construct { args, .. } | IrRhs::Tuple(args) | IrRhs::ArrayLit(args) | IrRhs::CallDirect { args, .. } | IrRhs::Builtin { args, .. } | IrRhs::MakeClosure { captures: args, .. } => args.iter().for_each(push),
        IrRhs::Record(fs) => fs.iter().for_each(|(_, a)| push(a)),
        IrRhs::RecordUpdate { base, fields } => {
            push(base);
            fields.iter().for_each(|(_, a)| push(a));
        }
        IrRhs::CallIndirect { callee: a, args } | IrRhs::Resume { k: a, args } => {
            push(a);
            args.iter().for_each(push);
        }
        IrRhs::Perform { args, target, .. } => {
            args.iter().for_each(&mut push);
            target.iter().for_each(push);
        }
        IrRhs::Handle(h) => {
            h.state.iter().for_each(|(_, a)| push(a));
            for c in std::iter::once(&h.body).chain(h.ret.iter()).chain(h.clauses.iter().map(|c| &c.handler)).chain(h.finally.iter()) {
                c.captures.iter().for_each(&mut push);
            }
        }
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => rhs_globals(body, out),
        IrRhs::Expr(e) | IrRhs::Loop { body: e, .. } => expr_globals(e, out),
        IrRhs::Continue { .. } => {}
    }
}

/// The globals an expression reads (F1: a package-level constant whose
/// initializer builds a closure over a scoped operation).
fn expr_globals(e: &IrExpr, out: &mut Vec<GlobalId>) {
    match e {
        IrExpr::Atom(Atom::Global(g)) => out.push(*g),
        IrExpr::Let { rhs, body, .. } => {
            rhs_globals(rhs, out);
            expr_globals(body, out);
        }
        IrExpr::Switch { scrut, arms, default, .. } => {
            if let Atom::Global(g) = scrut {
                out.push(*g);
            }
            arms.iter().for_each(|a| expr_globals(&a.body, out));
            if let Some(d) = default {
                expr_globals(d, out);
            }
        }
        _ => {}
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
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => rhs_refs(body, out),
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

/// Handler clause functions (`h.clauses[i].handler.func`), the only functions
/// whose top-level tail `resume` can be tail-resumptive.
fn collect_clause_fns(p: &Program) -> BTreeSet<FnId> {
    fn rhs(r: &IrRhs, out: &mut BTreeSet<FnId>) {
        match r {
            IrRhs::Handle(h) => {
                for c in &h.clauses {
                    out.insert(c.handler.func);
                }
            }
            IrRhs::Expr(e) | IrRhs::Loop { body: e, .. } => expr(e, out),
            IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => rhs(body, out),
            _ => {}
        }
    }
    fn expr(e: &IrExpr, out: &mut BTreeSet<FnId>) {
        match e {
            IrExpr::Let { rhs: r, body, .. } => {
                rhs(r, out);
                expr(body, out);
            }
            IrExpr::Switch { arms, default, .. } => {
                arms.iter().for_each(|a| expr(&a.body, out));
                if let Some(d) = default {
                    expr(d, out);
                }
            }
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    for f in &p.functions {
        expr(&f.body, &mut out);
    }
    out
}

fn expr_has_site(p: &Program, probe: &[EffectIdx], e: &IrExpr) -> bool {
    fn rhs_has(p: &Program, probe: &[EffectIdx], r: &IrRhs) -> bool {
        site(p, probe, r).is_some()
            || dyn_site(p, probe, r).is_some()
            || match r {
                IrRhs::Expr(e) | IrRhs::Loop { body: e, .. } => expr_has_site(p, probe, e),
                IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => rhs_has(p, probe, body),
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

/// Lower a program checked in package mode, to run or compile it, with
/// every dependency's operations confined to its `ker.caps` grants
/// ([`instrument`]). Every program lowered from a package graph goes through
/// here, so none runs or compiles unconfined. `roots` are the functions a
/// package object exports ([`crate::lower::lower_program_rooted`]).
pub fn lower_confined(c: &Checked, policy: &ScopePolicy, release: bool, verify_proved: bool, roots: &[DefId]) -> Result<Program, Vec<Diagnostic>> {
    let mut p = crate::lower::lower_program_rooted(c, release, verify_proved, roots)?;
    instrument(&mut p, policy);
    Ok(p)
}

/// Instrument `p` for `policy` (see the module documentation). Returns the
/// number of scope checks inserted.
fn instrument(p: &mut Program, policy: &ScopePolicy) -> usize {
    let restricted: BTreeMap<&str, &DirScope> = policy.packages.iter().filter(|(_, s)| s.restricted()).map(|(n, s)| (n.as_str(), s)).collect();
    if restricted.is_empty() {
        return 0;
    }
    let scope_eff = EffectIdx(p.effects.len() as u32);
    let synthetic = [scope_eff];
    let probe = Probe { scope: scope_eff };
    // The restricted package each function belongs to (its home chain),
    // and which functions reach a scoped operation (directly, or through
    // functions they refer to).
    let home: Vec<Chain> = p
        .functions
        .iter()
        .map(|f| p.sources.get(f.source as usize).and_then(|s| source_package(s)).filter(|n| restricted.contains_key(n)).map(|n| vec![n.to_string()]).unwrap_or_default())
        .collect();
    // F1: a function reading a package-level constant also reaches what the
    // constant's initializer reaches (a closure over a scoped operation).
    let refs: Vec<Vec<FnId>> = p
        .functions
        .iter()
        .map(|f| {
            let mut v = Vec::new();
            expr_refs(&f.body, &mut v);
            let mut gs = Vec::new();
            expr_globals(&f.body, &mut gs);
            v.extend(gs.into_iter().filter_map(|g| p.globals.get(g.index()).map(|g| g.init)));
            v
        })
        .collect();
    let direct_site: Vec<bool> = p.functions.iter().map(|f| expr_has_site(p, &synthetic, &f.body)).collect();
    let mut reach: Vec<bool> = direct_site.clone();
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
        id: scope_eff,
        name: "CapsScope".to_string(),
        params: vec![],
        ops: vec![
            OpDef { name: "scope_env".to_string(), params: vec![IrType::String, IrType::String], ret: IrType::String, multi: false, abort: false },
            OpDef { name: "scope_dial".to_string(), params: vec![IrType::String, IrType::String], ret: IrType::String, multi: false, abort: false },
            OpDef { name: "scope_spawn".to_string(), params: vec![IrType::String], ret: IrType::Unit, multi: false, abort: false },
            // Wave 6A (DB-1): the dynamic scope (`crate::caps_scope`).
            // `scope_enter(pkgs)` adds packages and answers a token, with
            // which `scope_leave(token)` removes them; `scope_path(table,
            // mode, path)` probes `path` for every active package `table`
            // restricts; `scope_view(table)` gives their chain-spec entries;
            // `scope_probe(spec, path)` runs one static path/host probe.
            OpDef { name: "scope_enter".to_string(), params: vec![IrType::String], ret: IrType::String, multi: false, abort: false },
            OpDef { name: "scope_leave".to_string(), params: vec![IrType::String], ret: IrType::Unit, multi: false, abort: false },
            OpDef { name: "scope_path".to_string(), params: vec![IrType::String, IrType::String, IrType::String], ret: IrType::String, multi: false, abort: false },
            OpDef { name: "scope_view".to_string(), params: vec![IrType::String], ret: IrType::String, multi: false, abort: false },
            OpDef { name: "scope_probe".to_string(), params: vec![IrType::String, IrType::String], ret: IrType::String, multi: false, abort: false },
        ],
        host: true,
        cap: false,
        is_std: false,
    });
    // Each scoped capability's grants for the dynamic checks: every
    // restricted package with a list for it (`pkg \1 item \2 item`, `\3`).
    let tables: BTreeMap<Capability, String> = [Capability::ReadFS, Capability::WriteFS, Capability::ReadDir, Capability::WriteDir, Capability::Net, Capability::Env]
        .into_iter()
        .map(|cap| {
            let entries: Vec<String> = restricted.iter().filter_map(|(pkg, s)| s.of(cap).map(|items| format!("{}\u{1}{}", pkg, items.join("\u{2}")))).collect();
            (cap, entries.join("\u{3}"))
        })
        .collect();
    // Clones start from the functions as lowered (a package's own functions
    // are instrumented in place for their home chain below).
    let originals: BTreeMap<u32, crate::core_ir::Function> = reach.iter().enumerate().filter(|(_, r)| **r).map(|(i, _)| (i as u32, p.functions[i].clone())).collect();
    let mut clones: BTreeMap<(Chain, u32), FnId> = BTreeMap::new();
    let mut work: Vec<(FnId, Chain)> = Vec::new();
    for (i, h) in home.iter().enumerate() {
        if (!h.is_empty() && reach[i]) || direct_site[i] {
            work.push((FnId(i as u32), h.clone()));
        }
    }
    let mut clause_fns = collect_clause_fns(p);
    let mut probes = 0;
    while let Some((fid, chain)) = work.pop() {
        let mut f = std::mem::replace(&mut p.functions[fid.index()].body, IrExpr::Atom(Atom::Unit));
        let mut next = p.functions[fid.index()].num_locals;
        // Redirect references to functions that reach a scoped operation to
        // their clones for the chain they would run under: this chain plus
        // their own package.
        let mut wanted = Vec::new();
        expr_refs(&f, &mut wanted);
        // F1: the initializer of a constant this function reads, cloned for
        // this chain (the rewriter computes such a constant per use).
        let mut gs = Vec::new();
        expr_globals(&f, &mut gs);
        wanted.extend(gs.into_iter().filter_map(|g| p.globals.get(g.index()).map(|g| g.init)));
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
                    if clause_fns.contains(&g) {
                        clause_fns.insert(id);
                    }
                    clones.insert(key, id);
                    work.push((id, target));
                    id
                }
            };
            map.insert(g.0, id);
        }
        let mut redirect = |g: FnId| map.get(&g.0).copied().unwrap_or(g);
        let mut cx = Rewriter { p, probe: &probe, synthetic: &synthetic, restricted: &restricted, tables: &tables, chain: &chain, next_local: &mut next, probes: 0, redirect: &mut redirect };
        f = cx.expr(f, clause_fns.contains(&fid));
        probes += cx.probes;
        let func = &mut p.functions[fid.index()];
        func.body = f;
        func.num_locals = next;
    }
    // DB-1: every `handle` (in any package, the root's too) restores the
    // dynamic scope when it completes, so an effect that aborts out of
    // restricted code (a `Throw`, an `escape`) never leaves that code's
    // packages active.
    for i in 0..p.functions.len() {
        let body = std::mem::replace(&mut p.functions[i].body, IrExpr::Atom(Atom::Unit));
        let mut next = p.functions[i].num_locals;
        let body = mark_handles(body, scope_eff, &mut next);
        let func = &mut p.functions[i];
        func.body = body;
        func.num_locals = next;
    }
    probes
}

/// `token = scope_enter(spec); var = rhs; _ = scope_leave(token); body`.
fn scoped_let(scope: EffectIdx, spec: String, next: &mut u32, var: LocalId, ty: IrType, rhs: IrRhs, body: IrExpr) -> IrExpr {
    let (token, u) = (LocalId(*next), LocalId(*next + 1));
    *next += 2;
    let enter = IrRhs::Perform { effect: scope, op: 3, args: vec![Atom::Str(spec)], effect_args: vec![], target: None };
    let leave = IrRhs::Perform { effect: scope, op: 4, args: vec![Atom::Local(token)], effect_args: vec![], target: None };
    IrExpr::Let {
        var: token,
        ty: IrType::String,
        rhs: enter,
        body: Box::new(IrExpr::Let { var, ty, rhs, body: Box::new(IrExpr::Let { var: u, ty: IrType::Unit, rhs: leave, body: Box::new(body) }) }),
    }
}

/// Wrap every `handle` of `e` in a scope mark (see [`instrument`]).
fn mark_handles(e: IrExpr, scope: EffectIdx, next: &mut u32) -> IrExpr {
    fn rhs(r: IrRhs, scope: EffectIdx, next: &mut u32) -> IrRhs {
        match r {
            IrRhs::Expr(e) => IrRhs::Expr(Box::new(mark_handles(*e, scope, next))),
            IrRhs::Loop { id, body } => IrRhs::Loop { id, body: Box::new(mark_handles(*body, scope, next)) },
            other => other,
        }
    }
    fn is_handle(r: &IrRhs) -> bool {
        match r {
            IrRhs::Handle(_) => true,
            IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => is_handle(body),
            _ => false,
        }
    }
    match e {
        IrExpr::Let { var, ty, rhs: r, body } => {
            let r = rhs(r, scope, next);
            let body = mark_handles(*body, scope, next);
            if is_handle(&r) {
                scoped_let(scope, String::new(), next, var, ty, r, body)
            } else {
                IrExpr::Let { var, ty, rhs: r, body: Box::new(body) }
            }
        }
        IrExpr::Switch { scrut, ty, arms, default } => IrExpr::Switch {
            scrut,
            ty,
            arms: arms.into_iter().map(|a| SwitchArm { pat: a.pat, bindings: a.bindings, body: mark_handles(a.body, scope, next) }).collect(),
            default: default.map(|d| Box::new(mark_handles(*d, scope, next))),
        },
        other => other,
    }
}

/// A `Result[ok, err]` whose `err` is `IoError`, with `IoError`'s fields.
struct IoResult {
    res: crate::core_ir::TypeIdx,
    ioe: crate::core_ir::TypeIdx,
    ok: IrType,
    err: IrType,
    fields: Vec<IrType>,
}

struct Rewriter<'a> {
    p: &'a Program,
    probe: &'a Probe,
    synthetic: &'a [EffectIdx],
    restricted: &'a BTreeMap<&'a str, &'a DirScope>,
    /// The dynamic checks' grant tables, per capability.
    tables: &'a BTreeMap<Capability, String>,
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

    /// F1: a constant whose initializer reaches a scoped operation is
    /// computed per use from the initializer's clone for this chain (a
    /// constant is pure and total, so the value is the same; its closures
    /// carry this chain's checks). Binds the clones' results in `pre` and
    /// reads them instead.
    fn hoist_globals(&mut self, rhs: &mut IrRhs, pre: &mut Vec<(LocalId, IrType, IrRhs)>) {
        let mut gs: Vec<GlobalId> = Vec::new();
        rhs.atoms_mut(&mut |a| {
            if let Atom::Global(g) = a {
                if !gs.contains(g) {
                    gs.push(*g);
                }
            }
        });
        let mut repl: Vec<(GlobalId, LocalId)> = Vec::new();
        for g in gs {
            let Some(gd) = self.p.globals.get(g.index()) else { continue };
            let init = (self.redirect)(gd.init);
            if init != gd.init {
                let t = self.local();
                pre.push((t, gd.ty.clone(), IrRhs::CallDirect { func: init, args: vec![] }));
                repl.push((g, t));
            }
        }
        if !repl.is_empty() {
            rhs.atoms_mut(&mut |a| {
                if let Atom::Global(g) = a {
                    if let Some((_, t)) = repl.iter().find(|(x, _)| x == g) {
                        *a = Atom::Local(*t);
                    }
                }
            });
        }
    }

    /// `a` itself, or (F1, see [`Self::hoist_globals`]) a local bound in
    /// `pre` to its constant's value computed for this chain.
    fn hoist_atom(&mut self, a: Atom, pre: &mut Vec<(LocalId, IrType, IrRhs)>) -> Atom {
        let mut r = IrRhs::Atom(a);
        self.hoist_globals(&mut r, pre);
        match r {
            IrRhs::Atom(a) => a,
            _ => unreachable!("an atom stays an atom"),
        }
    }

    fn wrap_pre(pre: Vec<(LocalId, IrType, IrRhs)>, mut out: IrExpr) -> IrExpr {
        for (v, t, r) in pre.into_iter().rev() {
            out = IrExpr::Let { var: v, ty: t, rhs: r, body: Box::new(out) };
        }
        out
    }

    fn expr(&mut self, e: IrExpr, in_tail: bool) -> IrExpr {
        match e {
            IrExpr::Let { var, ty, rhs, body } => {
                let mut rhs = self.rhs(rhs);
                let body = self.expr(*body, in_tail);
                // Bindings evaluated before the operation, innermost last.
                let mut pre: Vec<(LocalId, IrType, IrRhs)> = Vec::new();
                self.hoist_globals(&mut rhs, &mut pre);
                let site = site(self.p, self.synthetic, &rhs);
                let given = site.and_then(|site| self.check_site(site, &mut rhs, &mut pre));
                // DB-1: code the static chain cannot see runs under this
                // function's chain too (see [`Dyn`]). A handler clause's own
                // tail `resume` (not one in an inner lambda) needs no entry:
                // nothing runs after it, and the continuation brings back the
                // scope it was performed in, which this package's handler is
                // part of. Wrapping it would make the clause capture a
                // continuation for every operation.
                let tail = in_tail && matches!(&body, IrExpr::Atom(Atom::Local(x)) if *x == var);
                // The operation saw the checked path (resolved, or a denial
                // marker); its `IoError` reports the path the caller gave. A
                // directory open's result holds a capability, which native
                // code cannot store: it is matched where it is bound, so its
                // matches' `Err` arms are fixed instead of the result.
                let (var, body) = match (given, self.io_result(&ty)) {
                    (Some(g), Some(io)) if matches!(site, Some(Site::Probe(Capability::ReadDir | Capability::WriteDir))) => (var, self.fix_err_arms(body, var, &io, &g)),
                    (Some(g), Some(io)) => {
                        let (op, err, fixed, out) = (self.local(), self.local(), self.local(), self.local());
                        let rebuild = IrExpr::Let { var: out, ty: ty.clone(), rhs: IrRhs::Construct { ty: io.res, tag: 1, args: vec![Atom::Local(fixed)] }, body: Box::new(IrExpr::Atom(Atom::Local(out))) };
                        let on_err = self.with_path(&io, err, fixed, &g, rebuild);
                        let ok = self.local();
                        let restore = IrExpr::Switch {
                            scrut: Atom::Local(op),
                            ty: ty.clone(),
                            arms: vec![
                                SwitchArm { pat: SwitchPat::Ctor { ty: io.res, tag: 0 }, bindings: vec![(ok, io.ok.clone())], body: IrExpr::Atom(Atom::Local(op)) },
                                SwitchArm { pat: SwitchPat::Ctor { ty: io.res, tag: 1 }, bindings: vec![(err, io.err.clone())], body: on_err },
                            ],
                            default: None,
                        };
                        (op, IrExpr::Let { var, ty: ty.clone(), rhs: IrRhs::Expr(Box::new(restore)), body: Box::new(body) })
                    }
                    _ => (var, body),
                };
                let out = match dyn_site(self.p, self.synthetic, &rhs) {
                    Some(Dyn::Enter) if !self.chain.is_empty() => scoped_let(self.probe.scope, self.chain.join("\u{1}"), self.next_local, var, ty, rhs, body),
                    Some(Dyn::Mark) if !tail => scoped_let(self.probe.scope, self.chain.join("\u{1}"), self.next_local, var, ty, rhs, body),
                    _ => IrExpr::Let { var, ty, rhs, body: Box::new(body) },
                };
                Self::wrap_pre(pre, out)
            }
            IrExpr::Switch { scrut, ty, arms, default } => {
                let mut pre = Vec::new();
                let scrut = self.hoist_atom(scrut, &mut pre);
                let out = IrExpr::Switch {
                    scrut,
                    ty,
                    arms: arms.into_iter().map(|a| SwitchArm { pat: a.pat, bindings: a.bindings, body: self.expr(a.body, in_tail) }).collect(),
                    default: default.map(|d| Box::new(self.expr(*d, in_tail))),
                };
                Self::wrap_pre(pre, out)
            }
            IrExpr::Atom(a) => {
                let mut pre = Vec::new();
                let a = self.hoist_atom(a, &mut pre);
                Self::wrap_pre(pre, IrExpr::Atom(a))
            }
            other => other,
        }
    }

    /// `ty` as a `Result[_, IoError]`, if it is one.
    fn io_result(&self, ty: &IrType) -> Option<IoResult> {
        let (res, ioe) = (self.p.std_type("Result")?, self.p.std_type("IoError")?);
        let IrType::Adt(t, args) = ty else { return None };
        if *t != res || args.len() != 2 || args[1] != IrType::Adt(ioe, vec![]) {
            return None;
        }
        let fields = self.p.types[ioe.index()].ctors.first()?.fields.clone();
        (fields.len() == 3 && fields[1] == IrType::String).then(|| IoResult { res, ioe, ok: args[0].clone(), err: args[1].clone(), fields })
    }

    /// `body` with `into` bound to the `IoError` `from` with path `path`.
    fn with_path(&mut self, io: &IoResult, from: LocalId, into: LocalId, path: &Atom, body: IrExpr) -> IrExpr {
        let parts: Vec<(LocalId, IrType)> = io.fields.iter().map(|f| (self.local(), f.clone())).collect();
        let mut args: Vec<Atom> = parts.iter().map(|(l, _)| Atom::Local(*l)).collect();
        args[1] = path.clone();
        let rebuilt = IrExpr::Let { var: into, ty: io.err.clone(), rhs: IrRhs::Construct { ty: io.ioe, tag: 0, args }, body: Box::new(body) };
        IrExpr::Switch { scrut: Atom::Local(from), ty: io.err.clone(), arms: vec![SwitchArm { pat: SwitchPat::Ctor { ty: io.ioe, tag: 0 }, bindings: parts, body: rebuilt }], default: None }
    }

    /// `e` with the `Err` arm of every match on `var` seeing its `IoError`
    /// with path `path`.
    fn fix_err_arms(&mut self, e: IrExpr, var: LocalId, io: &IoResult, path: &Atom) -> IrExpr {
        match e {
            IrExpr::Let { var: v, ty, rhs, body } => {
                let rhs = match rhs {
                    IrRhs::Expr(x) => IrRhs::Expr(Box::new(self.fix_err_arms(*x, var, io, path))),
                    other => other,
                };
                IrExpr::Let { var: v, ty, rhs, body: Box::new(self.fix_err_arms(*body, var, io, path)) }
            }
            IrExpr::Switch { scrut, ty, arms, default } => {
                let on_var = scrut == Atom::Local(var);
                let arms = arms
                    .into_iter()
                    .map(|mut a| {
                        a.body = self.fix_err_arms(a.body, var, io, path);
                        if on_var && a.pat == (SwitchPat::Ctor { ty: io.res, tag: 1 }) {
                            if let Some((into, _)) = a.bindings.first_mut() {
                                let from = self.local();
                                let into = std::mem::replace(into, from);
                                a.body = self.with_path(io, from, into, path, a.body);
                            }
                        }
                        a
                    })
                    .collect();
                let default = default.map(|d| Box::new(self.fix_err_arms(*d, var, io, path)));
                IrExpr::Switch { scrut, ty, arms, default }
            }
            other => other,
        }
    }

    /// The checks of scoped operation `site` (the rhs `rhs`): one static
    /// probe per restricted package of the chain, then (DB-1) one dynamic
    /// check of the packages active on the stack. Bindings go to `pre`.
    /// Returns the path argument as given when the checks replaced it.
    fn check_site(&mut self, site: Site, rhs: &mut IrRhs, pre: &mut Vec<(LocalId, IrType, IrRhs)>) -> Option<Atom> {
        let pr = self.probe;
        let table = |me: &Self, cap: Capability| me.tables.get(&cap).cloned().unwrap_or_default();
        match site {
            Site::Probe(cap) => {
                let scoped: Vec<(&str, &Vec<String>)> = self.chain.iter().filter_map(|pkg| self.restricted.get(pkg.as_str()).and_then(|s| s.of(cap)).map(|d| (pkg.as_str(), d))).collect();
                let dyn_table = table(self, cap);
                if scoped.is_empty() && dyn_table.is_empty() {
                    return None;
                }
                let mode = if cap == Capability::Net {
                    if net_listen_site(self.p, rhs) { "listen on" } else { "connect to" }
                } else if cap.writes() {
                    "write"
                } else {
                    "read"
                };
                let path = path_arg(rhs)?;
                let given = std::mem::replace(path, Atom::Unit);
                let mut cur = given.clone();
                for (pkg, dirs) in scoped {
                    let p2 = self.local();
                    self.probes += 1;
                    let spec = format!("{}\u{1}{}\u{1}{}", pkg, mode, dirs.join("\u{2}"));
                    pre.push((p2, IrType::String, IrRhs::Perform { effect: pr.scope, op: 7, args: vec![Atom::Str(spec), cur], effect_args: vec![], target: None }));
                    cur = Atom::Local(p2);
                }
                // DB-1: then every package active on the stack that the
                // table restricts (the static chain cannot see a closure's
                // caller).
                if !dyn_table.is_empty() {
                    let d = self.local();
                    self.probes += 1;
                    pre.push((d, IrType::String, IrRhs::Perform { effect: pr.scope, op: 5, args: vec![Atom::Str(dyn_table), Atom::Str(mode.to_string()), cur], effect_args: vec![], target: None }));
                    cur = Atom::Local(d);
                }
                *path_arg(rhs).expect("path argument") = cur;
                Some(given)
            }
            Site::Env | Site::Dial | Site::Spawn => {
                let (cap, op) = match site {
                    Site::Env => (Capability::Env, 0),
                    Site::Dial => (Capability::Net, 1),
                    _ => (Capability::Env, 2),
                };
                let dyn_table = table(self, cap);
                if self.chain.is_empty() && dyn_table.is_empty() {
                    return None;
                }
                // The static chain's grants, then (DB-1) those of every
                // package active on the stack.
                let mut spec = Atom::Str(self.chain_spec(cap));
                if !dyn_table.is_empty() {
                    let (v, s) = (self.local(), self.local());
                    pre.push((v, IrType::String, IrRhs::Perform { effect: pr.scope, op: 6, args: vec![Atom::Str(dyn_table)], effect_args: vec![], target: None }));
                    pre.push((s, IrType::String, IrRhs::Builtin { op: BuiltinOp::StrConcat, args: vec![spec, Atom::Local(v)], arg_types: vec![IrType::String, IrType::String] }));
                    spec = Atom::Local(s);
                }
                self.probes += 1;
                if site == Site::Spawn {
                    let u = self.local();
                    pre.push((u, IrType::Unit, IrRhs::Perform { effect: pr.scope, op, args: vec![spec], effect_args: vec![], target: None }));
                    return None;
                }
                let arg = path_arg(rhs)?;
                let orig = std::mem::replace(arg, Atom::Unit);
                let checked = self.local();
                *path_arg(rhs).expect("scoped argument") = Atom::Local(checked);
                pre.push((checked, IrType::String, IrRhs::Perform { effect: pr.scope, op, args: vec![spec, orig], effect_args: vec![], target: None }));
                None
            }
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
            IrRhs::Expr(e) => IrRhs::Expr(Box::new(self.expr(*e, false))),
            IrRhs::Loop { id, body } => IrRhs::Loop { id, body: Box::new(self.expr(*body, false)) },
            IrRhs::Mask { label, behind, body } => IrRhs::Mask { label, behind, body: Box::new(self.rhs(*body)) },
            IrRhs::Reindex { label, map, tail_base, body } => IrRhs::Reindex { label, map, tail_base, body: Box::new(self.rhs(*body)) },
            other => other,
        }
    }
}
