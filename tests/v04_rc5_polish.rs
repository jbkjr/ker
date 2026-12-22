//! v0.4-rc5 polish regressions (Fable and Astra v0.4-rc4 audits).
//!
//! 1. Laws compare handler state unless the test says `without state` or
//!    `by obs` (no implicit opt-out for a `return` that projects state);
//!    `ker audit` shows the opt-outs.
//! 2. A hand-written `impl Eq` covers exactly its instantiated type.
//! 3. Closure keys renumber loop ids and `break` / `continue` targets.
//! 4. `E::replay` checks `I64` / `F64` beside a user type of that name.
//! 5. Cross-module laws qualify the effect rows of function types.
//! 6. kerd: encoded dependency URIs, open root and dependency buffers in
//!    the package phase, a malformed `ker.toml`, config buffers, package
//!    errors without loose-file noise, definition spans from current text.
//! 7. Symlink guards (`ker init lnk/`, `ker doc --out ../X/api`), dev
//!    dependencies in `ker audit`, short link temporaries, non-UTF-8
//!    symlink targets.
//! 8. docgen comment and tab handling; `--perf` unconditional overwrites.

use std::{
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use ker::ide::{docgen, kerd::KerdDb};
use ker::json::Json;

const KER: &str = env!("CARGO_BIN_EXE_ker");

// ---------------------------------------------------------------------------
// Harness

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A fresh scratch directory under Cargo's target tmp dir, removed on drop.
struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("rc5-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();
        Self(p.canonicalize().unwrap())
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn file(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, src).unwrap();
        p
    }
    /// The `file://` URI of `name`, percent-encoded like an editor's.
    fn uri(&self, name: &str) -> String {
        let mut s = String::from("file://");
        for b in self.0.join(name).to_str().unwrap().bytes() {
            if b.is_ascii_alphanumeric() || b"-._~/".contains(&b) {
                s.push(b as char);
            } else {
                s.push_str(&format!("%{b:02X}"));
            }
        }
        s
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

impl Run {
    fn all(&self) -> String {
        format!("{}{}", self.out, self.err)
    }
}

fn ker_at(t: &Temp, dir: &Path, args: &[&str]) -> Run {
    let o = Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("HOME", t.0.join(".home"))
        .env("KER_HOME", t.0.join(".kerhome"))
        .env_remove("KER_TARGET_DIR")
        .output()
        .expect("run ker");
    Run { code: o.status.code().unwrap_or(-1), out: String::from_utf8_lossy(&o.stdout).into_owned(), err: String::from_utf8_lossy(&o.stderr).into_owned() }
}

fn ker(t: &Temp, dir: &str, args: &[&str]) -> Run {
    ker_at(t, &t.path(dir), args)
}

/// `ker test --no-cache` on one file.
fn test_file(t: &Temp, name: &str, src: &str) -> Run {
    let p = t.file(name, src);
    ker(t, "", &["test", "--no-cache", p.to_str().unwrap()])
}

fn passes(r: &Run, name: &str) {
    assert!(r.all().contains(&format!("ok    {name} (")), "expected `{name}` to pass:\n{}", r.all());
}

fn fails(r: &Run, name: &str) {
    assert!(r.all().contains(&format!("FAIL  {name} (")), "expected `{name}` to fail:\n{}", r.all());
}

fn mani(name: &str, deps: &[(&str, &str)], dev: &[(&str, &str)]) -> String {
    let mut s = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    for (d, p) in deps {
        s.push_str(&format!("{d} = {{ path = \"{p}\" }}\n"));
    }
    if !dev.is_empty() {
        s.push_str("\n[dev-dependencies]\n");
        for (d, p) in dev {
            s.push_str(&format!("{d} = {{ path = \"{p}\" }}\n"));
        }
    }
    s
}

/// Pin `dep`'s digest in `app/ker.caps` with the grant `body`.
fn grant(t: &Temp, app: &str, dep: &str, body: &str) {
    t.file(&format!("{app}/ker.caps"), &format!("[grant.{dep}]\ndigest = \"sha256:{}\"\n{body}", "0".repeat(64)));
    let e = ker(t, app, &["check"]).all();
    let i = e.find("is now sha256:").unwrap_or_else(|| panic!("no digest hint:\n{e}")) + "is now ".len();
    t.file(&format!("{app}/ker.caps"), &format!("[grant.{dep}]\ndigest = \"{}\"\n{body}", &e[i..i + 71]));
}

fn codes(db: &mut KerdDb, uri: &str) -> Vec<String> {
    let mut v: Vec<String> = db.diagnostics(uri).into_iter().filter(|d| d.is_error()).map(|d| d.code).collect();
    v.sort();
    v.dedup();
    v
}

/// The error codes of package-mode `ker check --json` in `dir`.
fn batch_codes(t: &Temp, dir: &str) -> Vec<String> {
    let r = ker(t, dir, &["check", "--json"]);
    let j = Json::parse(&r.out).unwrap_or_else(|e| panic!("{e}: {}", r.all()));
    let mut v: Vec<String> = j
        .get("diagnostics")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter(|d| d.get("severity").and_then(Json::as_str) == Some("error"))
        .filter_map(|d| d.get("code").and_then(Json::as_str).map(str::to_owned))
        .collect();
    v.sort();
    v.dedup();
    v
}

const MAIN: &str = "use lib\n\nfn main() ! Console {\n  println(show(lib::twice(21)))\n}\n";

/// `app` depends on `lib` at `lib_dir`.
fn workspace(t: &Temp, lib_dir: &str) {
    t.file(&format!("{lib_dir}/ker.toml"), &mani("lib", &[], &[]));
    t.file(&format!("{lib_dir}/src/lib.ker"), "pub fn twice(x: Int) -> Int = x * 2\n");
    t.file("app/ker.toml", &mani("app", &[("lib", &format!("../{lib_dir}"))], &[]));
    t.file("app/src/main.ker", MAIN);
}

// ---------------------------------------------------------------------------
// 1. Handler state is compared unless the test opts out

const STATE: &str = "effect State {\n  get() -> Int\n  put(v: Int) -> Unit\n  law put_put(a: Int, b: Int) { put(a); put(b) } == { put(b) }\n}\n";

fn additive(ret: &str) -> String {
    format!("fn h(body: () -> a ! {{State | e}}) -> a ! e {{\n  handle body() state s = 0 {{\n    get() => resume(s),\n    put(v) => {{\n      s = s + v\n      resume(())\n    }},\n    {ret}\n  }}\n}}\n")
}

#[test]
fn laws_compare_state_unless_the_test_opts_out() {
    let t = Temp::new("optout");
    // A `return` that shadows or partly projects the state no longer hides it.
    for (name, ret) in [("shadow", "return(x) => { let s = x; s },"), ("partial", "return(x) => if s > 100 { x } else { x },"), ("ret_s", "return(s) => s,")] {
        let r = test_file(&t, &format!("{name}.ker"), &format!("{STATE}{}test laws State for h\n", additive(ret)));
        fails(&r, "law State::put_put for h");
    }
    // The explicit opt-outs still work.
    let obs = "fn zero() -> Int ! {State} = 0\n";
    let r = test_file(&t, "explicit.ker", &format!("{STATE}{}{obs}test laws State for h without state\ntest laws State for h by zero\n", additive("return(x) => x,")));
    passes(&r, "law State::put_put for h without state");
    passes(&r, "law State::put_put for h by zero");
}

#[test]
fn audit_shows_law_observation_opt_outs() {
    let t = Temp::new("audit-observe");
    let obs = "pub fn zero() -> Int ! {State} = 0\n";
    t.file("app/ker.toml", &mani("app", &[], &[]));
    t.file(
        "app/src/lib.ker",
        &format!("pub {STATE}pub {}{obs}test laws State for h\ntest laws State for h without state\ntest laws State for h by zero\n", additive("return(x) => x,")),
    );
    let r = ker(&t, "app", &["audit"]);
    assert!(r.out.contains("without state: handler state not compared"), "{}", r.all());
    assert!(r.out.contains("by zero: compares zero() instead of the handler state"), "{}", r.all());
    let r = ker(&t, "app", &["audit", "--json"]);
    let j = Json::parse(&r.out).unwrap_or_else(|e| panic!("{e}: {}", r.all()));
    let mut seen: Vec<String> = Vec::new();
    collect_observe(&j, &mut seen);
    seen.sort();
    assert_eq!(seen, ["by zero", "null", "without state"], "{}", r.out);
}

/// Every `"observe"` value in an audit document, `null` spelled out.
fn collect_observe(j: &Json, out: &mut Vec<String>) {
    if let Some(o) = j.get("observe") {
        out.push(o.as_str().map(str::to_owned).unwrap_or_else(|| "null".into()));
    }
    if let Some(a) = j.as_array() {
        a.iter().for_each(|x| collect_observe(x, out));
    }
    if let Json::Object(m) = j {
        m.iter().filter(|(k, _)| k.as_str() != "observe").for_each(|(_, v)| collect_observe(v, out));
    }
}

// ---------------------------------------------------------------------------
// 2. `impl Eq` is keyed on its instantiated type

const IB: &str = "struct Box[t] { x: t }\nalias IB = Box[Int]\nimpl Eq[IB] {\n  fn eq(a: IB, b: IB) -> Bool = true\n}\n";

#[test]
fn an_instantiated_eq_impl_never_covers_another_instantiation() {
    let t = Temp::new("ib");
    // Ordinary `==`: `Box[Int]` uses the impl, `Box[String]` compares fields.
    let p = t.file("ok.ker", &format!("{IB}fn main() ! Console {{\n  println(show(Box {{ x: 1 }} == Box {{ x: 3 }}))\n  println(show(Box {{ x: \"a\" }} == Box {{ x: \"b\" }}))\n}}\n"));
    let r = ker(&t, "", &["run", p.to_str().unwrap()]);
    assert_eq!((r.code, r.out.as_str()), (0, "true\nfalse\n"), "{}", r.all());
    // Inside a container too, each instantiation finds its own impl.
    let p = t.file("arr.ker", &format!("{IB}fn main() ! Console {{\n  println(show([Box {{ x: 1 }}] == [Box {{ x: 3 }}]))\n  println(show([Box {{ x: \"a\" }}] == [Box {{ x: \"b\" }}]))\n}}\n"));
    for b in ["--eval", "--native"] {
        let r = ker(&t, "", &["run", b, p.to_str().unwrap()]);
        assert_eq!((r.code, r.out.as_str()), (0, "true\nfalse\n"), "{b}: {}", r.all());
    }
    // Laws: a `Box[String]` state is compared field by field.
    let r = test_file(
        &t,
        "law.ker",
        &format!("{IB}effect Put {{\n  get() -> String\n  put(s: String) -> Unit\n  law pp(a: String, b: String) {{ put(a); put(b) }} == {{ put(b) }}\n}}\nfn h(body: () -> a ! {{Put | e}}) -> a ! e {{\n  handle body() state s = (Box {{ x: \"\" }}) {{\n    get() => resume(s.x),\n    put(v) => {{\n      s = Box {{ x: s.x ++ v }}\n      resume(())\n    }},\n  }}\n}}\ntest laws Put for h\n"),
    );
    fails(&r, "law Put::pp for h");
}

#[test]
fn an_instantiated_eq_impl_decides_handler_state_on_its_own() {
    let t = Temp::new("geneq");
    // No other code compares `Box[Int]`: the impl still decides the state.
    let r = test_file(
        &t,
        "geneq.ker",
        &format!("struct Box[t] {{ v: t, ver: Int }}\nimpl Eq[Box[Int]] {{\n  fn eq(a: Box[Int], b: Box[Int]) -> Bool = a.v == b.v\n}}\n{STATE}fn h(body: () -> a ! {{State | e}}) -> a ! e {{\n  handle body() state s = (Box {{ v: 0, ver: 0 }}) {{\n    get() => resume(s.v),\n    put(x) => {{\n      s = Box {{ v: x, ver: s.ver + 1 }}\n      resume(())\n    }},\n  }}\n}}\ntest laws State for h\n"),
    );
    assert_eq!(r.code, 0, "{}", r.all());
    passes(&r, "law State::put_put for h");
}

#[test]
fn equality_calls_eq_and_never_an_ord_impl() {
    // `Row` orders by `k` alone and derives `Eq`: `==` compares every field,
    // at the top and inside an array, tuple and dict, directly and through
    // a bound, whether or not other code orders `Row`.
    let t = Temp::new("eqord");
    let row = "struct Row { k: Int, note: Int }\nimpl Ord[Row] { total fn cmp(a: Row, b: Row) -> Ordering { cmp(a.k, b.k) } }\nfn gen(a: t, b: t) -> Bool where Eq[t] { a == b }\nfn main() ! Console {\n  let a = Row { k: 1, note: 1 }\n  let b = Row { k: 1, note: 2 }\n";
    let eqs = "  println(\"{a == b} {[a] == [b]} {gen(a, b)} {gen((a, 0), (b, 0))} {[a: 0] == [b: 0]} {a != b}\")\n}\n";
    let plain = t.file("plain.ker", &format!("{row}{eqs}"));
    let ordered = t.file("ordered.ker", &format!("{row}  println(show(([a] < [b], cmp(a, b))))\n{eqs}"));
    let row_eqs = "false false false false false true\n";
    for b in ["--eval", "--native"] {
        let r = ker(&t, "", &["run", b, plain.to_str().unwrap()]);
        assert_eq!((r.code, r.out.as_str()), (0, row_eqs), "{b}: {}", r.all());
        let r = ker(&t, "", &["run", b, ordered.to_str().unwrap()]);
        assert_eq!((r.code, r.out.as_str()), (0, format!("(false, Equal)\n{row_eqs}").as_str()), "{b} beside an order: {}", r.all());
    }
    // So an `@exact` function that only compares `X`s for equality never
    // runs the fast reduction in `X`'s order, and one that shows a `Wrap`
    // never runs `X`'s `Show`, which `Wrap`'s own `Show` doesn't call.
    let fast = "total fn fast() -> Float { let v: Tensor[Float, Fin[2]] = tensor::from_array([1.0, 2.0]); tensor::reduce_sum(v) }\n";
    let exact = t.file(
        "exact.ker",
        &format!(
            "{fast}struct X {{ x: Int }}\nstruct Wrap {{ v: X }}\nimpl Ord[X] {{ total fn cmp(a: X, b: X) -> Ordering {{ let _ = fast(); cmp(a.x, b.x) }} }}\nimpl Show[X] {{ total fn show(a: X) -> String {{ let _ = fast(); \"x\" }} }}\nimpl Show[Wrap] {{ total fn show(w: Wrap) -> String = \"hidden\" }}\n@exact\nfn same(a: X, b: X) -> Bool {{ [a] == [b] }}\n@exact\nfn hidden(a: X) -> String {{ show([Wrap {{ v: a }}]) }}\nfn main() ! Console {{\n  println(show(same(X {{ x: 1 }}, X {{ x: 1 }})))\n  println(hidden(X {{ x: 1 }}))\n  println(show(([X {{ x: 2 }}] < [X {{ x: 3 }}], [X {{ x: 2 }}])))\n}}\n"
        ),
    );
    for b in ["--eval", "--native"] {
        let r = ker(&t, "", &["run", b, exact.to_str().unwrap()]);
        assert_eq!((r.code, r.out.as_str()), (0, "true\n[hidden]\n(true, [x])\n"), "{b}: {}", r.all());
    }
}

#[test]
fn float_leaves_answer_the_same_beside_an_unrelated_core_impl() {
    // NaN and signed zero under every comparison, bare and inside an array,
    // tuple, record and data type. A hand-written impl elsewhere in the
    // program (so structural sites run its walker) must not change a thing.
    let t = Temp::new("floatleaves");
    let body = r#"struct W { f: Float }
fn row(x: t, y: t) -> String where Eq[t], Ord[t] = show((x == y, x != y, x < y, x <= y, x > y, x >= y, cmp(x, y)))
fn rows(a: Float, b: Float) ! Console {
  println(row(a, b) ++ " " ++ row([a], [b]) ++ " " ++ row((a, 1), (b, 1)) ++ " " ++ row({ x: a }, { x: b }) ++ " " ++ row(W { f: a }, W { f: b }))
}
fn main() ! Console {
  let nan = 0.0 / 0.0
  rows(nan, nan)
  rows(nan, 1.0)
  rows(1.0, nan)
  rows(0.0, -0.0)
  rows(-0.0, 0.0)
"#;
    let (eq, gt, lt) = ("(true, false, false, true, false, true, Equal)", "(false, true, false, false, true, true, Greater)", "(false, true, true, true, false, false, Less)");
    let table: String = [eq, gt, lt, eq, eq].iter().map(|r| format!("{}\n", [*r; 5].join(" "))).collect();
    let plain = t.file("plain.ker", &format!("{body}}}\n"));
    let other = t.file("other.ker", &format!("struct Other {{ n: Int }}\nimpl Eq[Other] {{ total fn eq(a: Other, b: Other) -> Bool = true }}\n{body}  println(show([Other {{ n: 1 }}] == [Other {{ n: 2 }}]))\n}}\n"));
    for b in ["--eval", "--native"] {
        let r = ker(&t, "", &["run", b, plain.to_str().unwrap()]);
        assert_eq!((r.code, r.out.as_str()), (0, table.as_str()), "{b}: {}", r.all());
        let r = ker(&t, "", &["run", b, other.to_str().unwrap()]);
        assert_eq!((r.code, r.out.as_str()), (0, format!("{table}true\n").as_str()), "{b} beside an impl: {}", r.all());
    }
}

// ---------------------------------------------------------------------------
// 3. Loop-bearing closures

#[test]
fn closures_with_loops_compare_by_code() {
    let t = Temp::new("loops");
    let law = |a: &str, b: &str| {
        format!("effect Cell {{\n  ping(n: Int) -> Int\n  law same(n: Int) {{ let k = ping(n); fn() {{ {a} }} }} == {{ let k = ping(n); fn() {{ {b} }} }}\n}}\nfn h(body: () -> a ! {{Cell | e}}) -> a ! e {{ handle body() {{ ping(n) => resume(n) }} }}\ntest laws Cell for h\n")
    };
    let w = "var i = 0\n while i < 3 { i = i + 1 }\n i";
    let f = "var s = 0\n for j in range(0, 3) { if j == 1 { continue }\n s = s + j }\n s";
    let b = "var i = 0\n while true { if i > 2 { break }\n i = i + 1 }\n i";
    // A loop ahead of the law shifts the program-wide loop counter.
    let pad = "fn pad() -> Int { var q = 0\n while q < 1 { q = q + 1 }\n q }\n";
    for (name, body) in [("while", w), ("for", f), ("break", b)] {
        let r = test_file(&t, &format!("{name}.ker"), &format!("{pad}{}", law(body, body)));
        assert_eq!(r.code, 0, "{name}: {}", r.all());
        passes(&r, "law Cell::same for h");
    }
    let r = test_file(&t, "diff.ker", &law(w, "var i = 0\n while i < 4 { i = i + 1 }\n i"));
    fails(&r, "law Cell::same for h");
}

// ---------------------------------------------------------------------------
// 4. Built-in type names in `E::replay`

#[test]
fn replay_checks_i64_and_f64_beside_a_user_type_of_that_name() {
    let t = Temp::new("prim64");
    for (ty, one, two) in [("I64", "1", "2"), ("F64", "1.0", "2.0")] {
        t.file(&format!("{ty}/other.ker"), &format!("pub struct {ty} {{ f: () -> String }}\n"));
        let p = t.file(
            &format!("{ty}/main.ker"),
            &format!("use other\neffect E {{ ping(n: {ty}) -> {ty} }}\nfn h(body: () -> a ! {{E | e}}) -> a ! e {{ handle body() {{ ping(n) => resume(n) }} }}\nfn main() ! Console {{\n  let (r, tr) = h(fn() {{ E::record(fn() {{ ping({one}) }}) }})\n  println(show(E::replay(tr, fn() {{ ping({two}) }})))\n}}\n"),
        );
        let r = ker(&t, "", &["run", p.to_str().unwrap()]);
        assert_eq!(r.code, 3, "{ty}: {}", r.all());
        assert!(r.all().contains("replay_follows_the_recorded_transcript"), "{ty}: {}", r.all());
    }
}

// ---------------------------------------------------------------------------
// 5. Cross-module function-type effect rows

#[test]
fn cross_module_laws_qualify_function_type_effect_rows() {
    let t = Temp::new("rows");
    t.file(
        "aa.ker",
        "pub effect Ask { ask() -> Int }\npub total fn get() -> Int ! {Ask} { ask() }\npub fn run(k: () -> Int ! {Ask, Div}) -> Int ! Div { handle k() { ask() => resume(7) } }\npub trait Rule[a] {\n  fn pick(x: a) -> a\n  law annot(x: a) {\n    let f: () -> Int ! {Ask, Div} = get\n    run(f) == 7\n  }\n}\n",
    );
    // The client declares its own, unrelated `Ask`.
    let r = test_file(&t, "main.ker", "use aa\neffect Ask { other() -> Int }\nimpl aa::Rule[Int] { fn pick(x: Int) -> Int = x }\n");
    assert_eq!(r.code, 0, "{}", r.all());
    passes(&r, "law aa::Rule[Int]::annot");
}

// ---------------------------------------------------------------------------
// 6. kerd / LSP

#[test]
fn lsp_dependency_uris_are_percent_encoded() {
    for dir in ["my lib", "dep%20folder"] {
        let t = Temp::new("enc");
        workspace(&t, dir);
        let (main, lib) = (t.uri("app/src/main.ker"), t.uri(&format!("{dir}/src/lib.ker")));
        assert!(!lib.contains(' ') && (dir != "dep%20folder" || lib.contains("dep%2520folder")), "{lib}");
        let mut db = KerdDb::new();
        db.set_file(main.clone(), MAIN);
        assert!(codes(&mut db, &main).is_empty(), "{dir}: {:?}", db.diagnostics(&main));
        // Definition lands in the dependency under its encoded URI.
        let line = MAIN.lines().position(|l| l.contains("lib::twice")).unwrap();
        let col = MAIN.lines().nth(line).unwrap().find("twice").unwrap() + 1;
        let loc = db.goto_definition(&main, line, col).unwrap_or_else(|| panic!("{dir}: no definition"));
        assert_eq!(loc.uri, lib, "{dir}");
        // The dependency's unsaved buffer, opened under that URI, is read.
        db.set_file(lib.clone(), "pub fn twice(x: String) -> Int = 1\n");
        assert!(codes(&mut db, &main).contains(&"E_TYPE_MISMATCH".to_string()), "{dir}: {:?}", db.diagnostics(&main));
        db.set_file(lib.clone(), "pub fn twice(x: Int) -> Int = x * 2\n");
        assert!(codes(&mut db, &main).is_empty(), "{dir}: {:?}", db.diagnostics(&main));
    }
}

#[test]
fn lsp_malformed_manifest_keeps_the_package_and_config_buffers_parse_clean() {
    let t = Temp::new("toml");
    workspace(&t, "lib");
    let main = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(main.clone(), MAIN);
    assert!(codes(&mut db, &main).is_empty());
    t.file("app/ker.toml", "[package\nname = \"app\"\n");
    let lsp = codes(&mut db, &main);
    assert_eq!(lsp, batch_codes(&t, "app"), "{:?}", db.diagnostics(&main));
    assert!(lsp.contains(&"E_TOML_SYNTAX".to_string()), "{lsp:?}");
    t.file("app/ker.toml", &mani("app", &[("lib", "../lib")], &[]));
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    // Config files opened in the editor are not Ker source.
    t.file("app/trust.ker", "");
    t.file("app/ker.caps", "");
    for (name, text) in [("app/ker.toml", mani("app", &[("lib", "../lib")], &[])), ("app/ker.caps", String::new()), ("app/trust.ker", String::new())] {
        let uri = t.uri(name);
        db.set_file(uri.clone(), text);
        assert!(!db.diagnostics(&uri).iter().any(|d| d.code == "E_PARSE"), "{name}: {:?}", db.diagnostics(&uri));
    }
}

#[test]
fn lsp_open_root_and_dependency_buffers_feed_the_package_phase() {
    // An unsaved root buffer importing a transitive dependency.
    let t = Temp::new("undecl");
    t.file("base/ker.toml", &mani("base", &[], &[]));
    t.file("base/src/lib.ker", "pub fn one() -> Int = 1\n");
    workspace(&t, "lib");
    t.file("lib/ker.toml", &mani("lib", &[("base", "../base")], &[]));
    let main = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(main.clone(), MAIN);
    assert!(codes(&mut db, &main).is_empty());
    db.set_file(main.clone(), "use base\nuse lib\n\nfn main() ! Console {\n  println(show(lib::twice(base::one())))\n}\n");
    assert!(codes(&mut db, &main).contains(&"E_BUILD_UNDECLARED_DEP".to_string()), "{:?}", db.diagnostics(&main));

    // A new dependency module that exists only as an open buffer.
    let t = Temp::new("depnew");
    workspace(&t, "lib");
    let src = "use lib\nuse lib::extra\n\nfn main() ! Console {\n  println(show(lib::twice(21) + extra::e()))\n}\n";
    t.file("app/src/main.ker", src);
    let (main, extra) = (t.uri("app/src/main.ker"), t.uri("lib/src/extra.ker"));
    let mut db = KerdDb::new();
    db.set_file(main.clone(), src);
    assert!(!codes(&mut db, &main).is_empty());
    db.set_file(extra.clone(), "pub fn e() -> Int = 1\n");
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    db.set_file(extra.clone(), "pub fn e() -> String = \"s\"\n");
    assert!(codes(&mut db, &main).contains(&"E_TYPE_MISMATCH".to_string()), "{:?}", db.diagnostics(&main));
    db.close_file(&extra);
    assert_eq!(codes(&mut db, &main), batch_codes(&t, "app"), "{:?}", db.diagnostics(&main));
}

#[test]
fn lsp_open_root_buffer_is_hashed_for_trust() {
    let t = Temp::new("trustbuf");
    workspace(&t, "lib");
    t.file("app/src/geo.ker", "pub fn g() -> Int = 1\n");
    let trust = |dg: &str| format!("trusted pure g {{\n  symbol = \"g\"\n  foreign_lib_digest = \"sha256:{}\"\n  source_digest = \"{dg}\"\n  reviewer = \"x\"\n  note = \"y\"\n}}\n", "0".repeat(64));
    t.file("app/trust.ker", &trust(&format!("sha256:{}", "0".repeat(64))));
    let e = ker(&t, "app", &["check"]).all();
    let zero = format!("sha256:{}", "0".repeat(64));
    let dg = e.match_indices("sha256:").map(|(i, _)| &e[i..i + 71]).find(|d| *d != zero).unwrap_or_else(|| panic!("{e}")).to_string();
    t.file("app/trust.ker", &trust(&dg));
    let (main, geo) = (t.uri("app/src/main.ker"), t.uri("app/src/geo.ker"));
    let mut db = KerdDb::new();
    db.set_file(main.clone(), MAIN);
    db.set_file(geo.clone(), "pub fn g() -> Int = 1\n");
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
    db.set_file(geo.clone(), "pub fn g() -> Int = 2\n");
    assert!(codes(&mut db, &main).contains(&"E_TRUST_DIGEST_MISMATCH".to_string()), "{:?}", db.diagnostics(&main));
    db.set_file(geo.clone(), "pub fn g() -> Int = 1\n");
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
}

#[test]
fn lsp_package_errors_come_without_loose_file_noise() {
    let t = Temp::new("selfimport");
    t.file("base/ker.toml", &mani("base", &[], &[]));
    t.file("base/src/lib.ker", "pub fn one() -> Int = 1\npub fn tick() -> Int ! Clock { 1 }\n");
    t.file("lib/ker.toml", &mani("lib", &[("base", "../base")], &[]));
    let src = "use base\nuse lib::more\npub fn twice(x: Int) -> Int = more::m(x)\n";
    t.file("lib/src/lib.ker", src);
    let uri = t.uri("lib/src/lib.ker");
    let mut db = KerdDb::new();
    db.set_file(uri.clone(), src);
    assert_eq!(codes(&mut db, &uri), batch_codes(&t, "lib"), "{:?}", db.diagnostics(&uri));
    t.file("lib/src/more.ker", "pub fn m(x: Int) -> Int = x\n");
    assert_eq!(codes(&mut db, &uri), batch_codes(&t, "lib"), "{:?}", db.diagnostics(&uri));
}

#[test]
fn lsp_restored_dependency_directory_clears_not_found() {
    let t = Temp::new("rmdep");
    workspace(&t, "lib");
    let main = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(main.clone(), MAIN);
    assert!(codes(&mut db, &main).is_empty());
    std::fs::rename(t.path("lib"), t.path("lib.gone")).unwrap();
    assert!(codes(&mut db, &main).contains(&"E_DEP_NOT_FOUND".to_string()), "{:?}", db.diagnostics(&main));
    std::fs::rename(t.path("lib.gone"), t.path("lib")).unwrap();
    assert!(codes(&mut db, &main).is_empty(), "{:?}", db.diagnostics(&main));
}

#[test]
fn lsp_definition_spans_follow_the_current_dependency_source() {
    let t = Temp::new("defshift");
    workspace(&t, "lib");
    let main = t.uri("app/src/main.ker");
    let mut db = KerdDb::new();
    db.set_file(main.clone(), MAIN);
    assert!(codes(&mut db, &main).is_empty());
    let line = MAIN.lines().position(|l| l.contains("lib::twice")).unwrap();
    let col = MAIN.lines().nth(line).unwrap().find("twice").unwrap() + 1;
    let loc = db.goto_definition(&main, line, col).unwrap();
    assert_eq!((loc.span.start, loc.span.end), (7, 12));
    // A comment-only edit on disk (the interface is unchanged).
    let prefix = "// moved\n\n";
    t.file("lib/src/lib.ker", &format!("{prefix}pub fn twice(x: Int) -> Int = x * 2\n"));
    let loc = db.goto_definition(&main, line, col).unwrap();
    assert_eq!((loc.span.start, loc.span.end), (prefix.len() + 7, prefix.len() + 12));
}

// ---------------------------------------------------------------------------
// 7. Package, CLI and runtime

#[cfg(unix)]
#[test]
fn symlink_guards_see_trailing_slashes_and_dotdot() {
    use std::os::unix::fs::symlink;
    let t = Temp::new("guards");
    std::fs::create_dir_all(t.path("outside")).unwrap();
    symlink("outside", t.path("lnk")).unwrap();
    let r = ker(&t, "", &["init", "lnk/"]);
    assert_ne!(r.code, 0);
    assert!(r.all().contains("E_TREE_SYMLINK"), "{}", r.all());
    // `--out ../X/api` from a working directory beside the link.
    t.file("pkg/ker.toml", &mani("pkg", &[], &[]));
    t.file("pkg/src/lib.ker", "/// Adds one.\npub total fn add_one(n: Int) -> Int = n + 1\n");
    std::fs::create_dir_all(t.path("work")).unwrap();
    symlink("outside", t.path("X")).unwrap();
    let r = ker(&t, "work", &["doc", "../pkg", "--out", "../X/api"]);
    assert_ne!(r.code, 0);
    assert!(r.all().contains("E_TREE_SYMLINK"), "{}", r.all());
    assert_eq!(std::fs::read_dir(t.path("outside")).unwrap().count(), 0);
}

#[test]
fn audit_lists_dev_dependencies() {
    let t = Temp::new("audit-dev");
    workspace(&t, "lib");
    t.file("fx/ker.toml", &mani("fx", &[], &[]));
    t.file("fx/src/lib.ker", "pub fn fixture() -> Int { 7 }\n");
    t.file("app/ker.toml", &mani("app", &[("lib", "../lib")], &[("fx", "../fx")]));
    let r = ker(&t, "app", &["audit"]);
    assert_eq!(r.code, 0, "{}", r.all());
    assert!(r.out.contains("fx 0.1.0 [dev-dependencies]"), "{}", r.all());
    let r = ker(&t, "app", &["audit", "--json"]);
    let j = Json::parse(&r.out).unwrap_or_else(|e| panic!("{e}: {}", r.all()));
    let deps = j.get("dependencies").and_then(Json::as_array).unwrap_or_else(|| panic!("{}", r.out));
    let dev = |n: &str| deps.iter().find(|d| d.get("name").and_then(Json::as_str) == Some(n)).and_then(|d| d.get("dev")).and_then(Json::as_bool);
    assert_eq!((dev("fx"), dev("lib")), (Some(true), Some(false)), "{}", r.out);
}

#[test]
fn long_output_names_link_through_short_temporaries() {
    let t = Temp::new("longout");
    let p = t.file("hello.ker", "fn main() ! Console {\n  println(\"hi\")\n}\n");
    let name = "x".repeat(235);
    let r = ker(&t, "", &["build", p.to_str().unwrap(), "-o", &name]);
    assert_eq!(r.code, 0, "{}", r.all());
    let o = Command::new(t.path(&name)).output().unwrap();
    assert_eq!(String::from_utf8_lossy(&o.stdout), "hi\n");
    let left: Vec<_> = std::fs::read_dir(&t.0).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(".ker-link-")).collect();
    assert!(left.is_empty(), "{left:?}");
}

#[cfg(unix)]
#[test]
fn non_utf8_and_empty_symlink_targets_are_denied_on_both_backends() {
    use std::os::unix::{ffi::OsStrExt, fs::symlink};
    let t = Temp::new("nonutf8");
    t.file("leak/ker.toml", &mani("leak", &[], &[]));
    t.file("leak/src/lib.ker", "pub fn rd(p: String) -> String ! ReadFS {\n  match read_file(p) {\n    Ok(s) => \"OK \" ++ s,\n    Err(e) => {\n      let k = show(e.kind())\n      \"ERR {k}\"\n    },\n  }\n}\n");
    t.file("app/ker.toml", &mani("app", &[("leak", "../leak")], &[]));
    t.file("app/src/main.ker", "use leak\n\nfn main() ! {Console, FS} {\n  println(leak::rd(\".d/ok.txt\"))\n  println(leak::rd(\".d/e\"))\n  println(leak::rd(\".d/u\"))\n}\n");
    t.file("app/.d/ok.txt", "fine");
    let has_empty = symlink("", t.path("app/.d/e")).is_ok();
    symlink(std::ffi::OsStr::from_bytes(b"\xff.txt"), t.path("app/.d/u")).unwrap();
    grant(&t, "app", "leak", "caps = [\"ReadFS\"]\nread_dirs = [\".d\"]\n");
    let want = if has_empty {
        "OK fine\nERR PermissionDenied\nERR PermissionDenied\n"
    } else {
        // Linux kernels reject creating empty-target symlinks (ENOENT); still check ok.txt + non-UTF-8 link.
        "OK fine\nERR NotFound\nERR PermissionDenied\n"
    };
    for b in ["--eval", "--native"] {
        let r = ker(&t, "app", &["run", b]);
        assert_eq!((r.code, r.out.as_str()), (0, want), "{b}: {}", r.all());
    }
}

// ---------------------------------------------------------------------------
// 8. docgen and --perf

#[test]
fn doc_comments_end_at_their_container_and_tabs_indent() {
    let f = "test \"must fail\" { assert(1 == 2) }";
    // (markdown, Ker fences CommonMark sees: checked against pandoc 3)
    let cases = [
        (format!("# T\n\n- <!-- note\n- second\n\n```ker\n{f}\n```\n"), 1),
        (format!("# T\n\n1. a\n\n   <!-- note\n\n2. b\n\n```ker\n{f}\n```\n"), 1),
        (format!("# T\n\n> <!-- note\n\npara\n\n```ker\n{f}\n```\n"), 1),
        (format!("# T\n\n<div>\n<!--\n</div>\n\n```ker\n{f}\n```\n"), 1),
        (format!("# T\n\n<!--\n```ker\n{f}\n```\n-->\n"), 0),
        (format!("# T\n\n- item\n\n\t```ker\n\t{f}\n\t```\n"), 1),
        (format!("# T\n\n```ker\n\t{f}\n```\n"), 1),
    ];
    for (md, want) in &cases {
        let got = docgen::markdown_doctests("t.md", md).iter().filter(|d| !d.source.starts_with("E_DOCTEST_UNTERMINATED")).count();
        assert_eq!(got, *want, "{md}");
    }
}

#[test]
fn perf_respects_an_unconditional_overwrite() {
    let t = Temp::new("perf");
    let src = |overwrite: &str| {
        format!("fn fill(n: Int) -> Int {{\n  var xs = [0, 0, 0, 0]\n  var prev = [1]\n  var scratch = [1]\n  var acc = 0\n  for i in range(0, n) {{\n    scratch = xs\n{overwrite}    xs[0] = i\n    acc += scratch[0]\n  }}\n  acc + xs[0]\n}}\nfn main() ! Console {{ println(show(fill(10))) }}\n")
    };
    for (name, overwrite, want) in [("overwritten", "    scratch = prev\n", false), ("live", "", true), ("conditional", "    if i > 3 { scratch = prev }\n", true)] {
        let p = t.file(&format!("{name}.ker"), &src(overwrite));
        let r = ker(&t, "", &["check", "--perf", "--json", p.to_str().unwrap()]);
        assert_eq!(r.all().contains("W_PERF_COPY_IN_LOOP"), want, "{name}: {}", r.all());
    }
}
