//! File and package CLI regression checks. All fixtures and build outputs are local.
use ker::json::Json;
use ker::pkg::{digest_of, lock::resolve_workspace};
use std::{fs, path::PathBuf, process::Command};

struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("cli-{tag}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path.canonicalize().unwrap())
    }

    fn write(&self, path: &str, text: &str) {
        let p = self.0.join(path);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }

    fn package(&self, name: &str, extra: &str, src: &str) {
        self.write(
            &format!("{name}/ker.toml"),
            &format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n{extra}"),
        );
        self.write(&format!("{name}/src/lib.ker"), src);
    }

    #[track_caller]
    fn ker(&self, args: &[&str], code: i32) -> String {
        let o = Command::new(env!("CARGO_BIN_EXE_ker"))
            .current_dir(&self.0)
            .env("KER_TARGET_DIR", "env-target")
            .env("KER_DEMO_MODE", "demo-value")
            .args(args)
            .output()
            .unwrap();
        let out = String::from_utf8(o.stdout).unwrap();
        assert_eq!(o.status.code(), Some(code), "{args:?}\n{out}\n{}", String::from_utf8_lossy(&o.stderr));
        out
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn file_test_json_uses_the_selected_profile() {
    let t = Temp::new("release");
    t.write(
        "case.ker",
        "fn pos(n: Int) -> Int\n  spec requires n > 0\n{\n  n\n}\ntest \"spec\" { assert pos(0) == 0 }\n",
    );
    assert!(t.ker(&["test", "--json", "case.ker"], 1).contains("E_CONTRACT_REQUIRES"));
    t.ker(&["test", "--release", "case.ker"], 0);
    let report = Json::parse(&t.ker(&["test", "--json", "--release", "case.ker"], 0)).unwrap();
    assert_eq!(report.get("passed").and_then(Json::as_i64), Some(1));
}

#[test]
fn directory_tools_distinguish_metadata_from_modules() {
    let t = Temp::new("walk");
    t.package("app", "", "pub fn one() -> Int { 1 }\n");
    let skipped = ["app/trust.ker", "app/target/bad.ker", "app/ker-target/bad.ker"];
    let sources = ["app/src/trust.ker", "app/src/target/keep.ker", "app/src/ker-target/keep.ker", "plain/trust.ker"];
    for file in skipped {
        t.write(file, "not source {");
    }
    let src = "fn inc(x:Int)->Int{x+1}\n";
    for file in sources {
        t.write(file, src);
    }
    for dir in ["app", "plain"] {
        let ms = t.ker(&["mutate", "--list", dir], 0);
        t.ker(&["fmt", "--write", dir], 0);
        t.ker(&["fmt", "--check", dir], 0);
        for file in sources.iter().filter(|f| f.starts_with(dir)) {
            assert!(ms.contains(file.split_once('/').unwrap().1), "{ms}");
            assert_ne!(fs::read_to_string(t.0.join(file)).unwrap(), src);
        }
    }
    for file in skipped {
        assert_eq!(fs::read_to_string(t.0.join(file)).unwrap(), "not source {");
    }
}

#[test]
fn audit_distinguishes_grants_from_checked_device_names() {
    let t = Temp::new("audit");
    t.package(
        "dep",
        "",
        "pub fn run() -> Int ! {DeviceOpen, Throw[DeviceError]} {\n  with gpu <- device::open(\"reference\")\n  device::sync(gpu)\n  1\n}\n",
    );
    t.package("app", "[dependencies]\ndep = { path = \"../dep\" }\n", "pub fn one() -> Int { 1 }\n");
    let audit = || {
        let out = t.ker(&["audit", "--json", "app"], 0);
        assert!(!out.contains("demo-value"));
        Json::parse(&out).unwrap().get("dependencies").unwrap().as_array().unwrap()[0].clone()
    };
    let ungranted = audit();
    assert_eq!(ungranted.get("devices").unwrap().to_compact(), "[]");
    assert_eq!(ungranted.get("required_devices").unwrap().to_compact(), r#"["reference"]"#);
    assert!(t.ker(&["audit", "app"], 0).contains("required_devices: reference"));
    let digest = ungranted.get("digest").unwrap().as_str().unwrap();
    t.write(
        "app/ker.caps",
        &format!("[grant.dep]\ndigest = \"{digest}\"\ncaps = [\"Device\", \"Env\"]\ndevices = [\"reference\"]\nenv_vars = [\"KER_DEMO_MODE\"]\n"),
    );
    let granted = audit();
    let text = t.ker(&["audit", "app"], 0);
    assert!(!text.contains("demo-value"));
    for (field, name) in [("env_vars", "KER_DEMO_MODE"), ("devices", "reference"), ("required_devices", "reference")] {
        assert_eq!(granted.get(field), Some(&Json::Array(vec![Json::from(name)])));
        assert!(text.lines().any(|l| l.trim() == format!("{field}: {name}")), "{text}");
    }
}

#[test]
fn a_library_package_digest_follows_its_content_in_every_tool() {
    let t = Temp::new("pkg-digest");
    t.package("one", "", "pub fn one() -> Int { 1 }\n");
    t.package("two", "", "pub fn two() -> Int { 2 }\n");
    t.write("app/ker.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.write("app/src/main.ker", "fn main() -> Unit { () }\n");
    let digest = |pkg: &str| {
        let of = |tool: &str| Json::parse(&t.ker(&[tool, "--json", pkg], 0)).unwrap().get("source_digest").unwrap().as_str().unwrap().to_string();
        let digest = of("audit");
        for tool in ["check", "hash", "graph", "iface"] {
            assert_eq!(of(tool), digest, "{pkg}: `ker {tool}` and `ker audit` name the same source");
        }
        assert!(t.ker(&["audit", pkg], 0).contains(&format!("source digest: {digest} ")));
        digest
    };
    let one = digest("one");
    assert_ne!(one, digest("two"));
    t.write("one/src/util.ker", "pub fn util() -> Int { 3 }\n");
    let added = digest("one");
    assert_ne!(added, one, "adding a module changes the digest");
    t.write("one/src/util.ker", "pub fn util() -> Int { 4 }\n");
    assert_ne!(digest("one"), added, "editing a module changes the digest");
    // A binary package's entry is its `main.ker`, and the digest is that file's.
    let main = digest_of(&fs::read(t.0.join("app/src/main.ker")).unwrap());
    assert_eq!(Some(digest("app").as_str()), main.strip_prefix("sha256:"));
}

#[test]
fn http_readme_compiles_the_https_example_without_running_it() {
    use ker::ide::docgen::{markdown_doctests, DocTestMode};
    let t = Temp::new("http-doc");
    let page = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("packages/ker-http/README.md");
    let path = page.to_str().unwrap();
    let examples = markdown_doctests(path, &fs::read_to_string(&page).unwrap());
    let https = examples.iter().find(|e| e.source.contains("https://")).unwrap();
    assert_eq!(https.mode, DocTestMode::NoRun);
    assert!(t.ker(&["doc", "--test", "--json", path], 0).contains("compiled (no_run)"));
}

#[test]
fn package_docs_and_iface_include_checked_foreign_metadata() {
    let t = Temp::new("docs");
    let wrapper = "pub total fn one() -> Int {\n  const_one()\n}";
    let snippet = "use math\nfn example() -> Int { math::one() }";
    let doc = format!("```ker,no_run\n{snippet}\n```");
    let comments = doc.lines().map(|l| format!("/// {l}\n")).collect::<String>();
    t.package("dep", "", "pub fn two() -> Int { 2 }\n");
    t.package(
        "math",
        "[dependencies]\ndep = { path = \"../dep\" }\n[native]\nc_sources = [\"csrc/one.c\"]\nheaders = [\"csrc/one.h\"]\n",
        &format!("pub extern \"C\" {{\n  fn const_one() -> Int ! Foreign\n}}\n{comments}{wrapper}\n"),
    );
    t.write("math/csrc/one.h", "#include <stdint.h>\nint64_t const_one(void);\n");
    t.write("math/csrc/one.c", "#include \"one.h\"\nint64_t const_one(void) { return 1; }\n");
    let root = t.0.join("math");
    let graph = resolve_workspace(&root, &Default::default()).unwrap();
    let native = graph.packages["math"].native_digest.as_ref().unwrap();
    let source = digest_of(wrapper.as_bytes());
    t.write("math/trust.ker", &format!("trusted pure one {{\n  symbol = \"const_one\"\n  foreign_lib_digest = \"{native}\"\n  source_digest = \"{source}\"\n  reviewer = \"fixture\"\n  note = \"constant\"\n}}\n"));
    t.write("math/docs/demo.md", &doc);

    let md = t.ker(&["doc", "--test", "--json", "--target-dir", "flag-target", "math/docs/demo.md"], 0);
    assert!(md.contains("compiled (no_run)"), "{md}");
    assert!(t.0.join("flag-target/dep/dep.kiface").is_file());
    assert!(!t.0.join("env-target").exists());
    let pkg = t.ker(&["doc", "--test", "--json", "math"], 0);
    assert!(pkg.contains("compiled (no_run)"), "{pkg}");
    assert!(t.0.join("env-target/dep/dep.kiface").is_file());
    assert!(!root.join("target").exists());

    let iface = Json::parse(&t.ker(&["iface", "--json", "math"], 0)).unwrap();
    let k = iface.get("kiface").unwrap();
    assert_eq!(k.get("native").unwrap().get("digest").unwrap().as_str(), Some(native.as_str()));
    assert!(k.get("capabilities").unwrap().as_array().unwrap().contains(&Json::from("NativeFFI")));
    assert_eq!(k.get("trusted").unwrap().as_array().unwrap()[0].get("wrapper").unwrap().as_str(), Some("one"));
    let text = t.ker(&["iface", "math"], 0);
    assert!(text.contains(native) && text.contains("trusted: one"), "{text}");
}

#[test]
fn a_package_query_reads_names_in_its_root_module_and_through_its_name() {
    let t = Temp::new("query-scope");
    t.package("units", "", "pub use units::dim::{Meter}\npub use units::qty::{Qty, val}\n");
    t.write("units/src/dim.ker", "pub struct Meter {}\npub effect Tick { step() -> Unit }\npub total fn step_once() -> Unit ! {Tick} { step() }\n");
    t.write(
        "units/src/qty.ker",
        "pub struct Qty[u] { v: Float }\npub fn val(q: Qty[u]) -> Float = q.v\npub effect Tick { tick() -> Unit }\npub alias Clocked = {Tick}\npub total fn tick_twice() -> Unit ! {Tick} { tick(); tick() }\n",
    );
    for q in ["(Qty[Meter]) -> Float", "(units::Qty[units::Meter]) -> Float", "(units::qty::Qty[units::dim::Meter]) -> Float"] {
        assert!(t.ker(&["query", q, "units"], 0).contains("fn val(q: Qty[u]) -> Float"), "{q}");
    }
    // Two effects named `Tick` stay apart, and an alias's `Tick` is the one
    // in scope where the alias is declared.
    for (q, hit, miss) in [
        ("! {units::qty::Tick}", "tick_twice", "step_once"),
        ("! {units::dim::Tick}", "step_once", "tick_twice"),
        ("! {units::qty::Clocked}", "tick_twice", "step_once"),
        ("exact ! {units::qty::Tick}", "tick_twice", "step_once"),
        ("subset ! {units::dim::Tick}", "step_once", "tick_twice"),
    ] {
        let out = t.ker(&["query", q, "units"], 0);
        assert!(out.contains(hit) && !out.contains(miss), "{q}: {out}");
    }
    t.ker(&["query", "(units::Nope) -> Float", "units"], 2);
}
