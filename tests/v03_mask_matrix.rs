//! v0.3 Wave 3-2B gates.
//!
//! * A combinatorial `Mask` / `Dup` / `MaskBehind` matrix (Fable co-lead,
//!   v0.2b-rc4 sign-off): caller handler stacks × library forwarder and
//!   swallow layers × hiding layers (rigid and contracted) × the library's
//!   own operations. The expected handler of every operation comes from the
//!   lexical row-position model alone (see [`expected`]); `--eval` must
//!   print exactly that, and `--native-only --asan` must print the same with
//!   an empty heap at exit.
//! * The Fable rc3 forwarder reproducers S1–S9, pinned (S3, a stateful
//!   forwarder with its own `finally` under `OneShot[e]`, used to be
//!   rejected).
//! * Deep data in the evaluator: building, comparing, showing, keying and
//!   dropping long chains no longer overflows the host stack (`exit 134`).

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};

const KER: &str = env!("CARGO_BIN_EXE_ker");

static NEXT: AtomicU64 = AtomicU64::new(0);

/// A scratch directory removed on drop.
struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("ker-v03m-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn file(&self, name: &str, src: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, src).unwrap();
        p
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn ker(args: &[&str], file: &Path) -> Output {
    Command::new(KER)
        .args(args)
        .arg(file)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .unwrap()
}

fn assert_clean(what: &str, err: &str) {
    for bad in ["AddressSanitizer", "runtime error:", "LeakSanitizer", "UndefinedBehaviorSanitizer"] {
        assert!(!err.contains(bad), "{what}: sanitizer report:\n{err}");
    }
}

/// The program's own output: stats lines from either back end removed.
fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ") && !l.starts_with("[stats ")).map(|l| format!("{l}\n")).collect()
}

/// `ker run --eval`: exit code, program output, stderr.
fn eval(file: &Path) -> (i32, String, String) {
    let o = ker(&["run", "--eval"], file);
    (o.status.code().unwrap_or(-1), program_output(&text(&o.stdout)), text(&o.stderr))
}

/// `ker run --native-only --asan --stats`: exit code, raw stdout, stderr.
fn native_asan(file: &Path) -> (i32, String, String) {
    let o = ker(&["run", "--native-only", "--asan", "--stats"], file);
    let (out, err) = (text(&o.stdout), text(&o.stderr));
    assert_clean(&file.display().to_string(), &err);
    (o.status.code().unwrap_or(-1), out, err)
}

/// The `live_bytes` counter of the native exit `STATS` line.
fn live_bytes(stdout: &str) -> i64 {
    let line = stdout.lines().find(|l| l.starts_with("STATS label=exit ")).unwrap_or_else(|| panic!("no exit STATS line in:\n{stdout}"));
    line.split_whitespace().find_map(|kv| kv.strip_prefix("live_bytes=")).unwrap().parse().unwrap()
}

/// Both back ends exit 0 with identical output and an empty native heap.
/// Returns the program output.
fn parity(file: &Path) -> String {
    let (ec, eo, ee) = eval(file);
    assert_eq!(ec, 0, "{}: eval failed:\n{eo}\n{ee}", file.display());
    let (nc, no, ne) = native_asan(file);
    assert_eq!(nc, 0, "{}: native failed:\n{no}\n{ne}", file.display());
    assert_eq!(eo, program_output(&no), "{}: eval and native disagree", file.display());
    assert_eq!(live_bytes(&no), 0, "{}: native leaked:\n{no}", file.display());
    eo
}

/// Output split at `== <case>` header lines.
fn per_case(out: &str) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    let mut cur: Option<String> = None;
    for l in out.lines() {
        if let Some(n) = l.strip_prefix("== ") {
            cur = Some(n.to_string());
            m.insert(n.to_string(), String::new());
        } else if let Some(c) = &cur {
            let e = m.get_mut(c).unwrap();
            e.push_str(l);
            e.push('\n');
        }
    }
    m
}

/// Run `job` over `items` on at most `threads` worker threads.
fn pool<T: Sync, R: Send>(items: &[T], threads: usize, job: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, R)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.min(items.len()).max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(it) = items.get(i) else { break };
                        mine.push((i, job(it)));
                    }
                    mine
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    out.sort_by_key(|(i, _)| *i);
    out.into_iter().map(|(_, r)| r).collect()
}

/// Build the native runtime archive once before parallel native runs.
fn prewarm_runtime(t: &Temp) {
    let f = t.file("prewarm.ker", "fn main() ! Console {\n  println(\"warm\")\n}\n");
    let (code, out, err) = native_asan(&f);
    assert_eq!(code, 0, "prewarm:\n{out}\n{err}");
}

// ===========================================================================
// The Mask / Dup / MaskBehind matrix

/// A handler the caller installs around the library call (innermost first).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Caller {
    /// Prints `C<k> got <p>` and resumes.
    Catch,
    /// Prints `C<k> fwd <p>`, performs `op(p)` again (reaching the next
    /// caller handler) and resumes.
    Fwd,
}

/// A layer the library puts between its own handler and the callback
/// (outermost first). Every forwarder prints `F<k> fwd <p>` and re-performs.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layer {
    /// `fwd_plain("F<k>", fn() { .. })`.
    Plain,
    /// `fwd_state`: a stateful forwarder whose `finally` performs
    /// `op("F<k>.fin n=<forwarded>")` (needs `where OneShot[e]`).
    State,
    /// `fwd_helper`: forwards through a helper function.
    Helper,
    /// `with fwd_plain("F<k>")`: the with-form.
    With,
    /// `apply_fwd("F<k>", fwd_plain, fn() { .. })`: a forwarder passed as a
    /// function value.
    Apply,
    /// `swallow("S<k>", fn() { .. })`: prints `S<k> ate <p>`, does not
    /// forward.
    Swallow,
}

/// A hiding wrapper around the callback (outermost first).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Hide {
    /// `hide_p(f)`: adds `L` to the row without performing it.
    Plain,
    /// `hide_l("H<j>", f)`: performs its own `op("H<j> own")` first.
    Leaky,
}

/// The library's own operations.
#[derive(Clone, Copy, Debug, PartialEq)]
struct LibOps {
    /// `op("lib-outer")` directly under the library handler, outside every
    /// layer.
    outer: bool,
    /// `op("lib-pre")` inside every layer, before the callback.
    pre: bool,
    /// Perform `lib-pre` through `hide_p(fn() { op("lib-pre") })`: a
    /// flexible row contracted onto the library's `L` (`Dup`).
    pre_hidden: bool,
    /// `op("lib-post")` inside every layer, after the callback.
    post: bool,
}

const LIB_OPS: [LibOps; 4] = [
    LibOps { outer: false, pre: false, pre_hidden: false, post: false },
    LibOps { outer: false, pre: true, pre_hidden: false, post: true },
    LibOps { outer: true, pre: true, pre_hidden: true, post: true },
    LibOps { outer: true, pre: true, pre_hidden: false, post: false },
];

#[derive(Clone, Debug)]
struct MCase {
    name: String,
    callers: Vec<Caller>,
    layers: Vec<Layer>,
    hides: Vec<Hide>,
    ops: LibOps,
    /// The caller's callback hides its own `op("secret")` behind
    /// `hide_p` (a contracted `{L, L}` row: both labels are the caller's).
    caller_hide: bool,
}

/// Helpers shared by every generated file.
const MATRIX_PRELUDE: &str = r#"effect L { op(p: String) -> Unit }

fn relay(p: String) -> Unit ! L { op(p) }

fn fwd_plain(tag: String, body: () -> a ! {L | e}) -> a ! {L, Console | e} {
  handle body() {
    op(p) => { println("{tag} fwd {p}"); op(p); resume() },
  }
}

fn fwd_state(tag: String, body: () -> a ! {L | e}) -> a ! {L, Console | e} where OneShot[e] {
  handle body() state n = 0 {
    op(p) => { n += 1; println("{tag} fwd {p}"); op(p); resume() },
    finally => op("{tag}.fin n={n}"),
  }
}

fn fwd_helper(tag: String, body: () -> a ! {L | e}) -> a ! {L, Console | e} {
  handle body() {
    op(p) => { println("{tag} fwd {p}"); relay(p); resume() },
  }
}

fn apply_fwd(tag: String, h: (String, () -> a ! {L | e}) -> a ! {L, Console | e}, b: () -> a ! {L | e}) -> a ! {L, Console | e} {
  h(tag, b)
}

fn swallow(tag: String, body: () -> a ! {L | e}) -> a ! {Console | e} {
  handle body() {
    op(p) => { println("{tag} ate {p}"); resume() },
  }
}

fn hide_p(f: () -> a ! e) -> a ! {L | e} {
  f()
}

fn hide_l(tag: String, f: () -> a ! e) -> a ! {L | e} {
  op("{tag} own")
  f()
}

"#;

impl MCase {
    /// The library and caller functions of this case (suffix `s`).
    fn decls(&self, s: &str) -> String {
        let n = self.layers.len();
        // Innermost statements: the library's own ops around the callback.
        let mut stmts: Vec<String> = Vec::new();
        if self.ops.pre {
            stmts.push(if self.ops.pre_hidden { "hide_p(fn() { op(\"lib-pre\") })".into() } else { "op(\"lib-pre\")".into() });
        }
        let mut call = String::from("f()");
        for (j, h) in self.hides.iter().enumerate().rev() {
            let arg = if call == "f()" { "f".to_string() } else { format!("fn() {{ {call} }}") };
            call = match h {
                Hide::Plain => format!("hide_p({arg})"),
                Hide::Leaky => format!("hide_l(\"H{j}\", {arg})"),
            };
        }
        stmts.push(call);
        if self.ops.post {
            stmts.push("op(\"lib-post\")".into());
        }
        let mut body = stmts.join("\n");
        for k in (0..n).rev() {
            body = match self.layers[k] {
                Layer::Plain => format!("fwd_plain(\"F{k}\", fn() {{\n{body}\n}})"),
                Layer::State => format!("fwd_state(\"F{k}\", fn() {{\n{body}\n}})"),
                Layer::Helper => format!("fwd_helper(\"F{k}\", fn() {{\n{body}\n}})"),
                Layer::Apply => format!("apply_fwd(\"F{k}\", fwd_plain, fn() {{\n{body}\n}})"),
                Layer::With => format!("with fwd_plain(\"F{k}\")\n{body}"),
                Layer::Swallow => format!("swallow(\"S{k}\", fn() {{\n{body}\n}})"),
            };
        }
        if self.ops.outer {
            body = format!("op(\"lib-outer\")\n{body}");
        }
        let one_shot = if self.layers.contains(&Layer::State) { " where OneShot[e]" } else { "" };
        let mut src = format!(
            "fn lib_{s}(f: () -> Unit ! e) -> Unit ! {{Console | e}}{one_shot} {{\n  handle {{\n{body}\n  }} {{\n    op(p) => {{ println(\"LIB saw {{p}}\"); resume() }},\n  }}\n}}\n\n"
        );
        let secret = if self.caller_hide { "fn() { hide_p(fn() { op(\"secret\") }) }" } else { "fn() { op(\"secret\") }" };
        let mut run = format!("lib_{s}({secret})");
        for (k, c) in self.callers.iter().enumerate() {
            let clause = match c {
                Caller::Catch => format!("op(p) => {{ println(\"C{k} got {{p}}\"); resume() }}"),
                Caller::Fwd => format!("op(p) => {{ println(\"C{k} fwd {{p}}\"); op(p); resume() }}"),
            };
            run = format!("handle {{\n{run}\n}} {{\n  {clause},\n}}");
        }
        src.push_str(&format!("fn run_{s}() -> Unit ! Console {{\n{run}\n}}\n\n"));
        src
    }
}

/// The expected trace of a case from the lexical row-position model alone:
///
/// * An operation the library performs at layer depth `pos` (the layers
///   `0..pos` enclose it) belongs to the library: it reaches the nearest
///   enclosing library handler, walking outward through forwarders (each
///   prints and re-performs) until a swallow or the library's own handler.
///   Hidden (`hide_p` over a closure) and leaked (`hide_l`) library ops
///   are still the library's.
/// * The caller's `secret` belongs to the caller whatever the library wraps
///   around it: it skips every library layer and reaches the innermost
///   caller handler, walking outward through caller forwarders.
/// * A stateful forwarder's `finally` runs when its handler exits (inner
///   layers first) and performs at its own layer depth, reporting how many
///   operations it forwarded (library ops only, never the secret).
fn expected(c: &MCase) -> String {
    let n = c.layers.len();
    let mut out: Vec<String> = Vec::new();
    let mut fwd_count = vec![0usize; n];
    let lib_op = |out: &mut Vec<String>, pos: usize, p: &str, fwd_count: &mut Vec<usize>| {
        for k in (0..pos).rev() {
            match c.layers[k] {
                Layer::Swallow => {
                    out.push(format!("S{k} ate {p}"));
                    return;
                }
                _ => {
                    fwd_count[k] += 1;
                    out.push(format!("F{k} fwd {p}"));
                }
            }
        }
        out.push(format!("LIB saw {p}"));
    };
    if c.ops.outer {
        lib_op(&mut out, 0, "lib-outer", &mut fwd_count);
    }
    if c.ops.pre {
        lib_op(&mut out, n, "lib-pre", &mut fwd_count);
    }
    for (j, h) in c.hides.iter().enumerate() {
        if *h == Hide::Leaky {
            lib_op(&mut out, n, &format!("H{j} own"), &mut fwd_count);
        }
    }
    for (k, cl) in c.callers.iter().enumerate() {
        match cl {
            Caller::Fwd => out.push(format!("C{k} fwd secret")),
            Caller::Catch => {
                out.push(format!("C{k} got secret"));
                break;
            }
        }
    }
    if c.ops.post {
        lib_op(&mut out, n, "lib-post", &mut fwd_count);
    }
    for k in (0..n).rev() {
        if c.layers[k] == Layer::State {
            let p = format!("F{k}.fin n={}", fwd_count[k]);
            lib_op(&mut out, k, &p, &mut fwd_count);
        }
    }
    out.iter().map(|l| format!("{l}\n")).collect()
}

/// Every layer sequence of length 0–2 × every hiding shape, with the
/// caller stack, the library's own ops and the caller-side contraction
/// rotated deterministically across the cases.
fn matrix_cases() -> Vec<MCase> {
    use Caller::*;
    use Layer::*;
    let kinds = [Plain, State, Helper, With, Apply, Swallow];
    let mut layer_seqs: Vec<Vec<Layer>> = vec![vec![]];
    layer_seqs.extend(kinds.iter().map(|k| vec![*k]));
    for a in kinds {
        for b in kinds {
            layer_seqs.push(vec![a, b]);
        }
    }
    let hides: [&[Hide]; 6] = [&[], &[Hide::Plain], &[Hide::Leaky], &[Hide::Plain, Hide::Plain], &[Hide::Leaky, Hide::Plain], &[Hide::Plain, Hide::Leaky]];
    let callers: [&[Caller]; 7] = [&[Catch], &[Catch, Catch], &[Fwd, Catch], &[Catch, Catch, Catch], &[Fwd, Catch, Catch], &[Catch, Fwd, Catch], &[Fwd, Fwd, Catch]];
    let short = |l: &Layer| match l {
        Plain => "p",
        State => "st",
        Helper => "he",
        With => "w",
        Apply => "ap",
        Swallow => "sw",
    };
    let mut cases = Vec::new();
    for (li, ls) in layer_seqs.iter().enumerate() {
        for (hi, hs) in hides.iter().enumerate() {
            let i = cases.len();
            let ci = (i * 5 + li) % callers.len();
            let oi = (i * 3 + hi + li) % LIB_OPS.len();
            let caller_hide = (i / 3) % 2 == 1;
            let lname = if ls.is_empty() { "none".to_string() } else { ls.iter().map(short).collect::<Vec<_>>().join("-") };
            let hname = if hs.is_empty() { "none".to_string() } else { hs.iter().map(|h| if *h == Hide::Plain { "p" } else { "l" }).collect::<String>() };
            let cname: String = callers[ci].iter().map(|c| if *c == Catch { 'c' } else { 'f' }).collect();
            cases.push(MCase {
                name: format!("m{i:03}_L{lname}_H{hname}_C{cname}_O{oi}{}", if caller_hide { "_ch" } else { "" }),
                callers: callers[ci].to_vec(),
                layers: ls.clone(),
                hides: hs.to_vec(),
                ops: LIB_OPS[oi],
                caller_hide,
            });
        }
    }
    cases
}

/// The model itself, on hand-checked shapes (so a model bug can't hide a
/// back-end bug).
#[test]
fn mask_matrix_model_matches_hand_checked_traces() {
    let c = MCase {
        name: "hand".into(),
        callers: vec![Caller::Fwd, Caller::Catch],
        layers: vec![Layer::State, Layer::Swallow],
        hides: vec![Hide::Leaky],
        ops: LibOps { outer: true, pre: true, pre_hidden: false, post: true },
        caller_hide: false,
    };
    assert_eq!(
        expected(&c),
        "LIB saw lib-outer\nS1 ate lib-pre\nS1 ate H0 own\nC0 fwd secret\nC1 got secret\nS1 ate lib-post\nLIB saw F0.fin n=0\n"
    );
    let c = MCase { layers: vec![Layer::Swallow, Layer::State], ..c };
    assert_eq!(
        expected(&c),
        "LIB saw lib-outer\nF1 fwd lib-pre\nS0 ate lib-pre\nF1 fwd H0 own\nS0 ate H0 own\nC0 fwd secret\nC1 got secret\nF1 fwd lib-post\nS0 ate lib-post\nS0 ate F1.fin n=3\n"
    );
    let c = MCase { layers: vec![Layer::State, Layer::State], callers: vec![Caller::Catch], ..c };
    assert_eq!(
        expected(&c),
        "LIB saw lib-outer\nF1 fwd lib-pre\nF0 fwd lib-pre\nLIB saw lib-pre\nF1 fwd H0 own\nF0 fwd H0 own\nLIB saw H0 own\nC0 got secret\nF1 fwd lib-post\nF0 fwd lib-post\nLIB saw lib-post\nF0 fwd F1.fin n=3\nLIB saw F1.fin n=3\nLIB saw F0.fin n=4\n"
    );
}

#[test]
fn v03_mask_dup_maskbehind_matrix_zero_divergences() {
    let cases = matrix_cases();
    assert_eq!(cases.len(), 43 * 6);
    assert!(cases.iter().map(|c| &c.name).collect::<std::collections::BTreeSet<_>>().len() == cases.len());
    let t = Temp::new("matrix");
    prewarm_runtime(&t);
    let files: Vec<(PathBuf, Vec<&MCase>)> = cases
        .chunks(24)
        .enumerate()
        .map(|(gi, cs)| {
            let mut src = String::from(MATRIX_PRELUDE);
            let mut main = String::from("fn main() ! Console {\n");
            for (i, c) in cs.iter().enumerate() {
                src.push_str(&c.decls(&i.to_string()));
                main.push_str(&format!("  println(\"== {}\")\n  run_{i}()\n", c.name));
            }
            src.push_str(&main);
            src.push_str("}\n");
            (t.file(&format!("g{gi:02}.ker"), &src), cs.iter().collect())
        })
        .collect();
    let failures: Vec<String> = pool(&files, 8, |(f, cs)| {
        let (ec, eo, ee) = eval(f);
        if ec != 0 {
            return vec![format!("{}: eval exit {ec}:\n{eo}\n{ee}", f.display())];
        }
        let (nc, no, ne) = native_asan(f);
        if nc != 0 {
            return vec![format!("{}: native exit {nc}:\n{no}\n{ne}", f.display())];
        }
        let mut bad = Vec::new();
        if live_bytes(&no) != 0 {
            bad.push(format!("{}: native leaked:\n{no}", f.display()));
        }
        let (e, n) = (per_case(&eo), per_case(&program_output(&no)));
        if e.len() != cs.len() {
            bad.push(format!("{}: eval ran {} of {} cases", f.display(), e.len(), cs.len()));
        }
        for c in cs {
            let want = expected(c);
            let (ge, gn) = (e.get(&c.name), n.get(&c.name));
            if ge != Some(&want) {
                bad.push(format!("MODEL≠EVAL {}\n  model: {want:?}\n  eval:  {ge:?}", c.name));
            }
            if ge != gn {
                bad.push(format!("EVAL≠NATIVE {}\n  eval:   {ge:?}\n  native: {gn:?}", c.name));
            }
        }
        bad
    })
    .into_iter()
    .flatten()
    .collect();
    assert!(failures.is_empty(), "{} divergence(s):\n{}", failures.len(), failures.join("\n"));
}

// ===========================================================================
// Fable rc3 forwarder reproducers S1–S9

const FWD_WITH_FINALLY: &str = r#"effect Vfs { write(p: String) -> Unit }

fn fwd_w(body: () -> a ! {Vfs | e}) -> a ! {Vfs | e} {
  handle body() {
    write(p) => { write(p); resume() },
  }
}

// Forwarder with state and a finally that also writes.
fn fwd_state(body: () -> a ! {Vfs | e}) -> a ! {Vfs | e} where OneShot[e] {
  handle body() state n = 0 {
    write(p) => { n += 1; write(p); resume() },
    finally => write("fwd_state.finally"),
  }
}

// Forwarder whose clause forwards through a helper.
fn relay(p: String) -> Unit ! Vfs { write(p) }
fn fwd_helper(body: () -> a ! {Vfs | e}) -> a ! {Vfs | e} {
  handle body() {
    write(p) => { relay(p); resume() },
  }
}

fn hide_w(f: () -> a ! e) -> a ! {Vfs | e} {
  f()
}

fn apply(h: (() -> a ! {Vfs | e}) -> a ! {Vfs | e}, b: () -> a ! {Vfs | e}) -> a ! {Vfs | e} {
  h(b)
}

// S1: two forwarder layers.
fn s1(f: () -> a ! e) -> a ! {Console | e} {
  handle { fwd_w(fn() { fwd_w(fn() { hide_w(f) }) }) } {
    write(p) => { println("S1 STOLE {p}"); resume() },
  }
}

// S2: two hiding layers (contracted with Dup) under one forwarder.
fn s2(f: () -> a ! e) -> a ! {Console | e} {
  handle { fwd_w(fn() { hide_w(fn() { hide_w(f) }) }) } {
    write(p) => { println("S2 STOLE {p}"); resume() },
  }
}

// S3: forwarder with state and finally.
fn s3(f: () -> a ! e) -> a ! {Console | e} where OneShot[e] {
  handle { fwd_state(fn() { hide_w(f) }) } {
    write(p) => { println("S3 library saw {p}"); resume() },
  }
}

// S4: forwarder that forwards through a helper function.
fn s4(f: () -> a ! e) -> a ! {Console | e} {
  handle { fwd_helper(fn() { hide_w(f) }) } {
    write(p) => { println("S4 STOLE {p}"); resume() },
  }
}

// S5: forwarder passed as a function value.
fn s5(f: () -> a ! e) -> a ! {Console | e} {
  handle { apply(fwd_w, fn() { hide_w(f) }) } {
    write(p) => { println("S5 STOLE {p}"); resume() },
  }
}

// S6: the with-form.
fn s6(f: () -> a ! e) -> a ! {Console | e} {
  handle {
    with fwd_w()
    hide_w(f)
  } {
    write(p) => { println("S6 STOLE {p}"); resume() },
  }
}

// S7: the library performs its own write next to the callback: that one
// (and only that one) belongs to the library's handler.
fn s7(f: () -> Unit ! e) -> Unit ! {Console | e} {
  handle {
    fwd_w(fn() {
      write("library-own")
      hide_w(f)
      write("library-own-2")
    })
  } {
    write(p) => { println("S7 library saw {p}"); resume() },
  }
}

// S8: hiding handler in the middle (no forward), then a forwarder.
fn swallow(body: () -> a ! {Vfs | e}) -> a ! e {
  handle body() {
    write(p) => resume(),
  }
}
fn s8(f: () -> a ! e) -> a ! {Console | e} {
  handle { fwd_w(fn() { swallow(fn() { hide_w(f) }) }) } {
    write(p) => { println("S8 STOLE {p}"); resume() },
  }
}

fn main() ! Console {
  println("-- S1")
  handle { s1(fn() { write("secret-1") }) } { write(p) => { println("caller got {p}"); resume() } }
  println("-- S2")
  handle { s2(fn() { write("secret-2") }) } { write(p) => { println("caller got {p}"); resume() } }
  println("-- S3 (library should see only fwd_state.finally)")
  handle { s3(fn() { write("secret-3") }) } { write(p) => { println("caller got {p}"); resume() } }
  println("-- S4")
  handle { s4(fn() { write("secret-4") }) } { write(p) => { println("caller got {p}"); resume() } }
  println("-- S5")
  handle { s5(fn() { write("secret-5") }) } { write(p) => { println("caller got {p}"); resume() } }
  println("-- S6")
  handle { s6(fn() { write("secret-6") }) } { write(p) => { println("caller got {p}"); resume() } }
  println("-- S7 (library sees its own two, caller gets secret-7)")
  handle { s7(fn() { write("secret-7") }) } { write(p) => { println("caller got {p}"); resume() } }
  println("-- S8")
  handle { s8(fn() { write("secret-8") }) } { write(p) => { println("caller got {p}"); resume() } }
  println("-- S9 two caller handlers: secret goes to the nearer caller handler")
  handle {
    handle { s1(fn() { write("secret-9") }) } { write(p) => { println("caller-near got {p}"); resume() } }
  } {
    write(p) => { println("caller-far got {p}"); resume() },
  }
}
"#;

#[test]
fn rc3_forwarders_s1_to_s9_pinned_on_both_backends() {
    let t = Temp::new("s1s9");
    let f = t.file("s3_fwd_with_finally.ker", FWD_WITH_FINALLY);
    let out = parity(&f);
    let want = "-- S1\ncaller got secret-1\n\
-- S2\ncaller got secret-2\n\
-- S3 (library should see only fwd_state.finally)\ncaller got secret-3\nS3 library saw fwd_state.finally\n\
-- S4\ncaller got secret-4\n\
-- S5\ncaller got secret-5\n\
-- S6\ncaller got secret-6\n\
-- S7 (library sees its own two, caller gets secret-7)\nS7 library saw library-own\ncaller got secret-7\nS7 library saw library-own-2\n\
-- S8\ncaller got secret-8\n\
-- S9 two caller handlers: secret goes to the nearer caller handler\ncaller-near got secret-9\n";
    assert_eq!(out, want);
}

/// S3's fix accepts a stateful forwarder's `OneShot[e]` by discharging the
/// queued tail goal first; it must still reject the unsound shapes.
#[test]
fn rc3_s3_fix_still_rejects_non_oneshot_rows() {
    let base = "effect Vfs { write(p: String) -> Unit }\neffect Amb { multi flip() -> Bool }\n\
fn fwd_state(body: () -> a ! {Vfs | e}) -> a ! {Vfs | e} where OneShot[e] {\n  handle body() state n = 0 {\n    write(p) => { n += 1; write(p); resume() },\n    finally => write(\"fin\"),\n  }\n}\n\
fn hide_w(f: () -> a ! e) -> a ! {Vfs | e} { f() }\n";
    let t = Temp::new("s3neg");
    let check = |name: &str, tail: &str| -> (i32, String) {
        let f = t.file(name, &format!("{base}{tail}fn main() ! Console {{ () }}\n"));
        let o = Command::new(KER).args(["check"]).arg(&f).output().unwrap();
        (o.status.code().unwrap_or(-1), text(&o.stdout) + &text(&o.stderr))
    };
    // No `OneShot[e]` given for the rigid tail the closure binds.
    let (c, o) = check("no_given.ker", "fn s3(f: () -> a ! e) -> a ! {Console | e} {\n  handle { fwd_state(fn() { hide_w(f) }) } { write(p) => { println(p); resume() } }\n}\n");
    assert!(c != 0 && o.contains("NOT ONESHOT") && o.contains("Add `where OneShot[e]`"), "{o}");
    // A `multi` operation in the closure itself.
    let (c, o) = check("multi_in_body.ker", "fn s3(f: () -> a ! e) -> a ! {Console | e} where OneShot[e] {\n  handle { fwd_state(fn() { let _ = flip(); hide_w(f) }) } { write(p) => { println(p); resume() } }\n}\n");
    assert!(c != 0 && o.contains("NOT ONESHOT") && o.contains("flip"), "{o}");
    // A `multi` operation in the callback's own row.
    let (c, o) = check("multi_in_callback.ker", "fn g(f: () -> Unit ! {Amb | e}) -> Unit ! {Console, Amb | e} where OneShot[e] {\n  handle { fwd_state(fn() { hide_w(f) }) } { write(p) => { println(p); resume() } }\n}\n");
    assert!(c != 0 && o.contains("NOT ONESHOT") && o.contains("flip"), "{o}");
    // `multi` only in the enclosing row, never inside the one-shot region:
    // accepted.
    let (c, o) = check("multi_outside.ker", "fn s3(f: () -> a ! e) -> a ! {Console, Amb | e} where OneShot[e] {\n  handle { fwd_state(fn() { hide_w(f) }) } { write(p) => { println(p); resume() } }\n}\n");
    assert_eq!(c, 0, "{o}");
}

// ===========================================================================
// Deep data in the evaluator

const DEEP_PARITY: &str = r#"use std::list::{List, Cons, Nil}

type T = Leaf | Node(T, Int)
struct W { v: Int }
impl Show[W] { fn show(w) { "w{w.v}" } }
impl Eq[W] { fn eq(a, b) { a.v == b.v } }

fn build(n: Int, k: Int) -> List[Int] {
  var xs: List[Int] = Nil
  var i = 0
  while i < n {
    xs = Cons(i + k, xs)
    i += 1
  }
  xs
}

fn build_w(n: Int) -> List[W] {
  var xs: List[W] = Nil
  var i = 0
  while i < n {
    xs = Cons(W { v: i }, xs)
    i += 1
  }
  xs
}

fn nest(n: Int) -> T {
  var x = Leaf
  var i = 0
  while i < n {
    x = Node(x, i)
    i += 1
  }
  x
}

fn pairs(n: Int) -> List[(Int, Int)] {
  var xs: List[(Int, Int)] = Nil
  var i = 0
  while i < n {
    xs = Cons((i, i * 2), xs)
    i += 1
  }
  xs
}

fn main() ! Console {
  let n = 20000
  let a = build(n, 0)
  let b = build(n, 0)
  let c = build(n, 1)
  println("eq {a == b} {a == c} {a != c}")
  println("cmp {cmp(a, b)} {cmp(a, c)} {cmp(c, a)} {a < c} {a <= b}")
  let s = show(a)
  println("show len {s.len()}")
  let d = [a: 1, c: 2]
  println("dict {d.get_or(b, 0)} {d.get_or(c, 0)} {d.len()}")
  let st = set::from_array([a, b, c])
  println("set {st.len()} {st.contains(b)}")
  let t1 = nest(n)
  let t2 = nest(n)
  println("tree eq {t1 == t2} cmp {cmp(t1, t2)} show len {show(t1).len()}")
  let w1 = build_w(n)
  let w2 = build_w(n)
  println("hooked eq {w1 == w2} show len {show(w1).len()}")
  let ps = pairs(n)
  println("pairs show len {show(ps).len()} eq {ps == pairs(n)}")
  println("done")
}
"#;

/// 20,000-node lists, left-nested trees, tuple lists and lists of a type
/// with hand-written `Show`/`Eq`: built, compared (`==`, `cmp`, `<`),
/// shown, used as `Dict`/`Set` keys and dropped, identically on both back
/// ends with an empty native heap.
#[test]
fn v03_deep_list_build_compare_show_key_drop_parity() {
    let t = Temp::new("deep");
    let f = t.file("deep.ker", DEEP_PARITY);
    let out = parity(&f);
    assert_eq!(
        out,
        "eq true false true\ncmp Equal Less Greater true true\nshow len 248893\ndict 1 2 2\nset 2 true\n\
tree eq true cmp Equal show len 248894\nhooked eq true show len 268893\npairs show len 423338 eq true\ndone\n"
    );
}

/// Chains deep enough that the evaluator used to abort with a host stack
/// overflow (`exit 134`) while dropping them, even on its 512 MiB thread:
/// 2,000,000-node lists and closure chains, 1,200,000 nested arrays. They
/// now drop iteratively (and lists still compare along their spine).
#[test]
fn v03_eval_drops_very_deep_values_without_host_stack_overflow() {
    let progs = [
        (
            "list",
            "use std::list::{List, Cons, Nil}\nfn build(n: Int) -> List[Int] {\n  var xs: List[Int] = Nil\n  var i = 0\n  while i < n {\n    xs = Cons(i, xs)\n    i += 1\n  }\n  xs\n}\nfn main() ! Console {\n  let a = build(2000000)\n  println(\"list {a == a}\")\n}\n",
            "list true\n",
        ),
        (
            "arrays",
            "type N = N(Array[N])\nfn build(n: Int) -> N {\n  var t = N([])\n  var i = 0\n  while i < n {\n    t = N([t])\n    i += 1\n  }\n  t\n}\nfn main() ! Console {\n  let a = build(1200000)\n  println(\"built\")\n}\n",
            "built\n",
        ),
        (
            "closures",
            "fn build(n: Int) -> (Int) -> Int {\n  var f = fn(x: Int) { x }\n  var i = 0\n  while i < n {\n    let g = f\n    f = fn(x: Int) { g(x) }\n    i += 1\n  }\n  f\n}\nfn main() ! Console {\n  let a = build(2000000)\n  println(\"built\")\n}\n",
            "built\n",
        ),
    ];
    let t = Temp::new("deepdrop");
    let results = pool(&progs, 3, |(name, src, want)| {
        let f = t.file(&format!("{name}.ker"), src);
        let (code, out, err) = eval(&f);
        (name.to_string(), code, out, err, want.to_string())
    });
    for (name, code, out, err, want) in results {
        assert_eq!((code, out.as_str()), (0, want.as_str()), "{name}:\n{err}");
        assert!(!err.contains("overflowed its stack"), "{name}:\n{err}");
    }
}
