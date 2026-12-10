//! v0.6-rc2 Stream B verification tests covering all 9 checklist items:
//! 1. FB4: unguessable 63-bit random Net handles + bracketed IPv6 `[::1]`
//! 2. Fable H6 + Neon H9: process group timeout (grandchild holding stdout) +
//!    case-insensitive shell refusal in both std::process and host::run_process
//! 3. FB5 / Neon H4: never record or replay ker.caps scope probes
//! 4. FB6 / Neon B6 / Astra #1: ReadDir/WriteDir routed through HostEnv for
//!    --record/--replay with zero real FS access on replay
//! 5. Fable H2, H3, H4 & Astra #10: --trace-mask enforcement + accumulation,
//!    program_hash verification, immediate abort on first divergence,
//!    same_file overwrite guard, and exact interleaved Stdout/Stderr order
//! 6. Fable H5 / Neon H6 / Astra #6: ker mutate path-dep packages, sibling
//!    .ker imports, scratch baseline check, and E_MUTATE_ALL_UNVIABLE
//! 7. Neon H5 / Astra #5: [native] recursive header/.inc hashing, -MMD -MF
//!    E_NATIVE_PATH_ESCAPE guard, and warm object cache validation
//! 8. Stdlib correctness: bytes (-0.0 & overflow), regex (class range escapes,
//!    oversized {m,n}, instruction cap), fs (join_within empty base), time
//!    (negative-year ISO-8601 & INT64_MIN format_duration)
//! 9. Hygiene: test-only stdlib oracle gating (verified by compilation & unit tests)

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ker::host::{net_addr, run_process, CaptureHost, NetTable};
use ker::json::Json;
use ker::mutate::{self, MutateOptions};
use ker::native::link::{compile_native_sources, CSourceInput, HomebrewFlags, NativeCompileInput, PkgConfigFlags};
use ker::native::NativeOptions;
use ker::pkg::hash::native_digest;
use ker::pkg::kiface::BuildCoordinator;
use ker::pkg::lock::{resolve_workspace, ResolveOptions};
use ker::pkg::manifest::load_manifest;
use ker::stdlib;
use ker::trace::{RecordingHost, ReplayHost, TracePolicy};

const KER: &str = env!("CARGO_BIN_EXE_ker");

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("ker-v06-rc2b-{}-{}-{}", tag, std::process::id(), n));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    fn write(&self, rel: &str, text: &str) {
        let p = self.path(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(p, text).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ker_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(KER).args(args).current_dir(dir).stdin(Stdio::null()).output().unwrap()
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn grant_dep(t: &TempDir, dep: &str, body: &str) {
    let g = resolve_workspace(&t.path("app"), &ResolveOptions::default()).unwrap();
    let digest = &g.packages[dep].digest;
    t.write("app/ker.caps", &format!("[grant.{dep}]\ndigest = \"{digest}\"\n{body}"));
}

// ---------------------------------------------------------------------------
// 1. FB4: unguessable 63-bit random Net handles & bracketed IPv6 literals

#[test]
fn item1_net_handles_are_random_63bit_and_bracketed_ipv6_parses() {
    // Bracketed IPv6 parses cleanly; bracketed IPv4 is rejected.
    let addr6 = net_addr("[::1]", 8080).unwrap();
    assert_eq!(addr6.ip(), std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST));
    assert_eq!(addr6.port(), 8080);
    assert_eq!(net_addr("::1", 8080).unwrap(), addr6);
    assert!(net_addr("[127.0.0.1]", 8080).unwrap_err().message.starts_with("E_NET_INVALID"));

    // Listeners receive positive 63-bit random handles, never sequential 1, 2, 3.
    let mut net = NetTable::default();
    let mut handles = Vec::new();
    for _ in 0..8 {
        let h = net.op("net_listen", &[Json::Str("127.0.0.1".into()), Json::Int(0)]).unwrap().as_i64().unwrap();
        assert!(h > 0, "handle must be positive 63-bit int: {h}");
        assert!(!handles.contains(&h), "handles must be unique: {handles:?}");
        handles.push(h);
    }
    assert_ne!(handles, vec![1, 2, 3, 4, 5, 6, 7, 8], "handles must not be sequential");
    assert!(handles.iter().any(|&h| h > 1_000_000), "handles should span 63-bit range: {handles:?}");
    for h in handles {
        let _ = net.op("net_close", &[Json::Int(h)]);
    }
}

// ---------------------------------------------------------------------------
// 2. Fable H6 + Neon H9: process group timeout + case-insensitive shell defense

#[test]
fn item2_process_timeout_kills_grandchild_and_host_refuses_shells_case_insensitively() {
    // Direct child spawns a grandchild (`sleep(10)`) inheriting stdout, then
    // exits immediately. A 600ms timeout must kill the process group and return
    // E_PROCESS_TIMEOUT promptly (not wait 10s for the grandchild!).
    let t = TempDir::new("proc-gc");
    t.write(
        "spawn_gc.c",
        "#include <unistd.h>\nint main(void) { if (fork() == 0) { sleep(10); _exit(0); } _exit(0); }\n",
    );
    let src = t.path("spawn_gc.c");
    let helper = t.path("spawn_gc");
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let build = Command::new(&cc).arg(&src).arg("-o").arg(&helper).output().unwrap();
    assert!(build.status.success(), "cc helper failed: {}", text(&build.stderr));

    let req = Json::obj()
        .with("program", helper.to_str().unwrap())
        .with("args", Json::Array(vec![]))
        .with("env", Json::Array(vec![]))
        .with("clear_env", false)
        .with("cwd", Json::Null)
        .with("stdin", "")
        .with("timeout_ms", 600i64);
    let t0 = Instant::now();
    let err = run_process(&req).unwrap_err();
    let elapsed = t0.elapsed();
    assert!(err.message.starts_with("E_PROCESS_TIMEOUT"), "unexpected error: {}", err.message);
    assert!(elapsed < Duration::from_secs(3), "grandchild hung past timeout: {elapsed:?}");

    // Host boundary refuses shells case-insensitively even when bypassing std::process::validate.
    for sh in ["/bin/sh", "/bin/SH", "/usr/bin/Bash", "ZSH", "CMD.EXE", "/usr/bin/Env"] {
        let req = Json::obj()
            .with("program", sh)
            .with("args", Json::Array(vec![]))
            .with("env", Json::Array(vec![]))
            .with("clear_env", false)
            .with("cwd", Json::Null)
            .with("stdin", "")
            .with("timeout_ms", 1000i64);
        let e = run_process(&req).unwrap_err();
        assert!(e.message.starts_with("E_PROCESS_SHELL"), "{sh}: {}", e.message);
    }

    // Raw `process::spawn` in Ker code also hits host E_PROCESS_SHELL.
    let t = TempDir::new("raw-shell");
    t.write(
        "raw.ker",
        "use std::process\nfn main() ! {Console, process::Process} {\n  match process::spawn(process::command(\"/bin/SH\"), 1000) {\n    Ok(_) => println(\"unexpected ok\"),\n    Err(e) => println(e.code),\n  }\n}\n",
    );
    let o = ker_in(&t.0, &["run", "raw.ker"]);
    assert_eq!(code(&o), 0, "stderr: {}", text(&o.stderr));
    assert_eq!(text(&o.stdout).trim(), "E_PROCESS_SHELL");
}

// ---------------------------------------------------------------------------
// 3. FB5 / Neon H4: never record or replay ker.caps scope probes

#[test]
fn item3_caps_probes_are_never_recorded_and_always_enforced_live() {
    let t = TempDir::new("caps-probes");
    t.write("dep/ker.toml", "[package]\nname = \"dep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.write(
        "dep/src/lib.ker",
        "pub fn save(path: String, data: String) -> String ! WriteFS {\n  match write_file(path, data) {\n    Ok(_) => \"ok\",\n    Err(e) => show(e.kind()),\n  }\n}\n",
    );
    t.write(
        "app/ker.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\ndep = { path = \"../dep\" }\n",
    );
    t.write(
        "app/src/main.ker",
        "use dep\nfn main() ! {Console, WriteFS} {\n  println(dep::save(\".allowed/out.txt\", \"hi\"))\n}\n",
    );
    t.write("app/.allowed/keep.txt", "x");
    t.write("outside.txt", "secret");
    grant_dep(&t, "dep", "caps = [\"WriteFS\"]\nwrite_dirs = [\".allowed\"]\n");

    // Record with --trace-mask WriteFS (ReadFS is NOT masked!): zero kercaps probes may enter trace.
    let app = t.path("app");
    let rec = ker_in(&app, &["run", "--record", "../tr.ndjson", "--trace-mask", "WriteFS", "."]);
    assert_eq!(code(&rec), 0, "record failed: {}", text(&rec.stderr));
    assert_eq!(text(&rec.stdout).trim(), "ok");
    let trace_text = std::fs::read_to_string(t.path("tr.ndjson")).unwrap();
    assert!(!trace_text.contains("kercaps"), "scope probe leaked into trace:\n{trace_text}");
    assert!(!trace_text.contains("\"effect\":\"ReadFS\""), "probe recorded as ReadFS:\n{trace_text}");

    // Replace .allowed/out.txt with a symlink pointing outside `.allowed/` before replay.
    // Because WriteFS is masked and scope probes run LIVE, replay MUST refuse the write!
    let _ = std::fs::remove_file(t.path("app/.allowed/out.txt"));
    std::os::unix::fs::symlink(t.path("outside.txt"), t.path("app/.allowed/out.txt")).unwrap();
    let rep = ker_in(&app, &["run", "--replay", "../tr.ndjson", "--trace-mask", "WriteFS", "."]);
    // The program now prints PermissionDenied instead of "ok", which diverges at Stdout!
    assert_eq!(code(&rep), 1, "replay should fail when live scope probe denies symlink escape");
    assert!(text(&rep.stderr).contains("ker.caps: denied:"), "stderr: {}", text(&rep.stderr));
    assert_eq!(std::fs::read_to_string(t.path("outside.txt")).unwrap(), "secret", "outside file must never be overwritten");

    // Also verify --trace-mask Net writes ZERO kercaps probes and cannot bypass net_hosts.
    let tn = TempDir::new("caps-net-probes");
    tn.write("netdep/ker.toml", "[package]\nname = \"netdep\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    tn.write(
        "netdep/src/lib.ker",
        "pub fn try_conn(host: String) -> String ! Net {\n  match net_connect(host, 1) {\n    Ok(_) => \"ok\",\n    Err(e) => show(e.kind()),\n  }\n}\n",
    );
    tn.write(
        "app/ker.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nnetdep = { path = \"../netdep\" }\n",
    );
    tn.write(
        "app/src/main.ker",
        "use netdep\nfn main() ! {Console, Net} {\n  println(netdep::try_conn(\"127.0.0.2\"))\n}\n",
    );
    grant_dep(&tn, "netdep", "caps = [\"Net\"]\nnet_hosts = [\"127.0.0.1\"]\n");
    let napp = tn.path("app");
    let nrec = ker_in(&napp, &["run", "--record", "../net.ndjson", "--trace-mask", "Net", "."]);
    assert_eq!(code(&nrec), 0, "net record failed: {}", text(&nrec.stderr));
    assert_eq!(text(&nrec.stdout).trim(), "PermissionDenied");
    let ntrace = std::fs::read_to_string(tn.path("net.ndjson")).unwrap();
    assert!(!ntrace.contains("kercaps"), "net scope probe leaked into trace:\n{ntrace}");
    assert!(!ntrace.contains("\"effect\":\"ReadFS\""), "net probe recorded as ReadFS:\n{ntrace}");
    let nrep = ker_in(&napp, &["run", "--replay", "../net.ndjson", "--trace-mask", "Net", "."]);
    assert_eq!(code(&nrep), 0, "net replay failed: {}", text(&nrep.stderr));
    assert!(text(&nrep.stderr).contains("ker.caps: denied:"), "net probe must run live on replay: {}", text(&nrep.stderr));
}

// ---------------------------------------------------------------------------
// 4. FB6 / Neon B6 / Astra #1: ReadDir/WriteDir routed through HostEnv

#[test]
fn item4_dir_capabilities_record_and_replay_with_zero_disk_access() {
    let t = TempDir::new("dir-replay");
    t.write("work/seed.txt", "alpha");
    t.write(
        "dircap.ker",
        "fn main() ! {Console, FS} {\n  let r = attempt(fn() {\n    let _ = fs::open_write_dir(\"work\", fn(w) { w.write_at(\"created.txt\", \"beta\") })\n    fs::open_read_dir(\"work\", fn(rd) {\n      let a = rd.read_at(\"seed.txt\")\n      let b = rd.read_at(\"created.txt\")\n      let ls = rd.list_at(\".\")\n      println(\"{show(a)}|{show(b)}|{show(ls)}\")\n    })\n  })\n  println(show(r))\n}\n",
    );

    let rec = ker_in(&t.0, &["run", "--record", "dir.ndjson", "dircap.ker"]);
    assert_eq!(code(&rec), 0, "record failed: {}", text(&rec.stderr));
    let trace_text = std::fs::read_to_string(t.path("dir.ndjson")).unwrap();
    for op in ["DirOpenWrite", "DirWriteAt", "DirOpenRead", "DirReadAt", "DirListAt"] {
        assert!(trace_text.contains(&format!("\"op\":\"{op}\"")), "missing {op} in trace:\n{trace_text}");
    }
    assert!(t.path("work/created.txt").is_file());

    // Delete the entire `work` directory from disk before replaying!
    std::fs::remove_dir_all(t.path("work")).unwrap();
    assert!(!t.path("work").exists());

    let rep = ker_in(&t.0, &["run", "--replay", "dir.ndjson", "dircap.ker"]);
    assert_eq!(code(&rep), 0, "replay failed: {}", text(&rep.stderr));
    assert_eq!(text(&rep.stdout), text(&rec.stdout));
    assert!(!t.path("work").exists(), "replay must NEVER touch or recreate files on disk");
}

// ---------------------------------------------------------------------------
// 5. Fable H2, H3, H4 & Astra #10: L5 record/replay hardening

#[test]
fn item5_replay_mask_verification_program_hash_abort_same_file_and_interleaving() {
    let t = TempDir::new("l5-harden");

    // (a) H4: same_file guard refuses overwriting the source file.
    t.write("p.ker", "fn main() ! Stdout { println(\"hi\") }\n");
    let o = ker_in(&t.0, &["run", "--record", "p.ker", "p.ker"]);
    assert_eq!(code(&o), 2, "stderr: {}", text(&o.stderr));
    assert!(text(&o.stderr).contains("overwrite the source file"), "stderr: {}", text(&o.stderr));
    assert_eq!(std::fs::read_to_string(t.path("p.ker")).unwrap(), "fn main() ! Stdout { println(\"hi\") }\n");
    let o2 = ker_in(&t.0, &["run", "--record", "./p.ker", "p.ker"]);
    assert_eq!(code(&o2), 2);

    // (b) H2: repeated --trace-mask accumulates + --replay enforces exact mask match + program_hash.
    t.write(
        "masked.ker",
        "fn main() ! {Stdout, Clock, Rand, WriteFS} {\n  let _ = now_ms()\n  let _ = rand_int(1, 10)\n  let _ = write_file(\"side.txt\", \"touched\")\n  println(\"done\")\n}\n",
    );
    let rec = ker_in(&t.0, &["run", "--record", "m.ndjson", "--trace-mask", "Clock", "--trace-mask", "Rand", "masked.ker"]);
    assert_eq!(code(&rec), 0, "stderr: {}", text(&rec.stderr));
    let mtext = std::fs::read_to_string(t.path("m.ndjson")).unwrap();
    let header = mtext.lines().next().unwrap();
    assert!(header.contains("\"masked\":[\"Clock\",\"Rand\"]"), "repeated --trace-mask must union: {header}");
    assert!(header.contains("\"program_hash\":\"sha256:"), "header must contain program_hash: {header}");

    // Replaying without --trace-mask refuses BEFORE running live effects.
    let bad_mask = ker_in(&t.0, &["run", "--replay", "m.ndjson", "masked.ker"]);
    assert_eq!(code(&bad_mask), 1);
    assert!(text(&bad_mask.stderr).contains("E_REPLAY_MASK_MISMATCH"), "stderr: {}", text(&bad_mask.stderr));

    // Replaying with partial --trace-mask refuses.
    let partial_mask = ker_in(&t.0, &["run", "--replay", "m.ndjson", "--trace-mask", "Clock", "masked.ker"]);
    assert_eq!(code(&partial_mask), 1);
    assert!(text(&partial_mask.stderr).contains("E_REPLAY_MASK_MISMATCH"), "stderr: {}", text(&partial_mask.stderr));

    // Replaying with matching repeated --trace-mask succeeds.
    let ok_mask = ker_in(&t.0, &["run", "--replay", "m.ndjson", "--trace-mask", "Rand", "--trace-mask", "Clock", "masked.ker"]);
    assert_eq!(code(&ok_mask), 0, "stderr: {}", text(&ok_mask.stderr));
    assert_eq!(text(&ok_mask.stdout), "done\n");

    // Modifying the program (even a comment, same host calls!) fails program_hash BEFORE running masked live effects.
    t.write(
        "masked_edit.ker",
        "// edited\nfn main() ! {Stdout, Clock, Rand, WriteFS} {\n  let _ = now_ms()\n  let _ = rand_int(1, 10)\n  let _ = write_file(\"side.txt\", \"touched\")\n  println(\"done\")\n}\n",
    );
    let bad_prog = ker_in(&t.0, &["run", "--replay", "m.ndjson", "--trace-mask", "Clock,Rand", "masked_edit.ker"]);
    assert_eq!(code(&bad_prog), 1);
    assert!(text(&bad_prog.stderr).contains("E_REPLAY_PROGRAM_MISMATCH"), "stderr: {}", text(&bad_prog.stderr));

    // Unmasked trace also refuses modified source with identical host calls.
    let rec_p = ker_in(&t.0, &["run", "--record", "p.ndjson", "p.ker"]);
    assert_eq!(code(&rec_p), 0);
    t.write("p_comment.ker", "// changed\nfn main() ! Stdout { println(\"hi\") }\n");
    let bad_p = ker_in(&t.0, &["run", "--replay", "p.ndjson", "p_comment.ker"]);
    assert_eq!(code(&bad_p), 1);
    assert!(text(&bad_p.stderr).contains("E_REPLAY_PROGRAM_MISMATCH"), "stderr: {}", text(&bad_p.stderr));
    assert!(text(&bad_p.stdout).is_empty(), "mismatched program should not leak stdout");

    // (c) H3: diverging infinite loop aborts immediately on first mismatch (never hangs).
    let prog_rec = "fn main() ! Clock { let _ = now_ms(); () }\n";
    let prog_loop = "fn main() ! {Clock, Diverge} {\n  var i = 0\n  while true {\n    let _ = now_ms()\n    i += 1\n  }\n}\n";
    let c1 = ker::driver::check_str("rec.ker", prog_rec);
    let p1 = ker::lower::lower_program(&c1).unwrap();
    let mut rhost = RecordingHost::new(CaptureHost::new(), "rec.ker", &TracePolicy::record_all());
    ker::eval::run_main_with(&p1, &mut rhost).unwrap();
    let (_, tr) = rhost.finish();

    let c2 = ker::driver::check_str("loop.ker", prog_loop);
    let p2 = ker::lower::lower_program(&c2).unwrap();
    let mut rep = ReplayHost::new(tr, CaptureHost::new()).unwrap();
    let t0 = Instant::now();
    let eval_err = ker::eval::run_main_with(&p2, &mut rep).unwrap_err();
    assert!(t0.elapsed() < Duration::from_secs(2), "diverging loop took {:?}", t0.elapsed());
    assert_eq!(eval_err.code, "E_REPLAY_MISMATCH");
    assert_eq!(rep.finish().unwrap_err().code, "E_REPLAY_MISMATCH");

    // (d) Astra #10: interleaved Stdout/Stderr replays in exact A B C order.
    t.write(
        "interleave.ker",
        "fn main() ! Console {\n  println(\"A\")\n  eprintln(\"B\")\n  println(\"C\")\n}\n",
    );
    let rec_i = ker_in(&t.0, &["run", "--record", "i.ndjson", "interleave.ker"]);
    assert_eq!(code(&rec_i), 0, "stderr: {}", text(&rec_i.stderr));

    let merged_path = t.path("merged.txt");
    let f_out = std::fs::File::create(&merged_path).unwrap();
    let f_err = f_out.try_clone().unwrap();
    let status = Command::new(KER)
        .args(["run", "--replay", "i.ndjson", "interleave.ker"])
        .current_dir(&t.0)
        .stdin(Stdio::null())
        .stdout(Stdio::from(f_out))
        .stderr(Stdio::from(f_err))
        .status()
        .unwrap();
    assert!(status.success());
    let merged = std::fs::read_to_string(&merged_path).unwrap();
    assert_eq!(merged, "A\nB\nC\n", "replay must preserve exact interleaved stdout/stderr order");
}

// ---------------------------------------------------------------------------
// 6. Fable H5 / Neon H6 / Astra #6: ker mutate fixes

#[test]
fn item6_mutate_supports_path_deps_sibling_modules_and_refuses_zero_viable() {
    let t = TempDir::new("mutate-fixes");

    // (a) Package with relative path dependency + ker.lock.
    t.write("mylib/ker.toml", "[package]\nname = \"mylib\"\nversion = \"0.1.0\"\nedition = \"2026\"\n");
    t.write("mylib/src/lib.ker", "pub fn twice(x: Int) -> Int { x + x }\n");
    t.write(
        "app/ker.toml",
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nmylib = { path = \"../mylib\" }\n",
    );
    t.write(
        "app/src/main.ker",
        "use mylib\n\npub fn compute(x: Int) -> Int {\n  if x > 0 { mylib::twice(x) + 1 } else { 0 }\n}\n\nfn main() ! Console { println(show(compute(3))) }\n\ntest \"compute\" {\n  let ok = compute(3) == 7 and compute(0) == 0 and compute(-2) == 0\n  assert ok\n}\n",
    );
    let g = resolve_workspace(&t.path("app"), &ResolveOptions { include_dev: true, ..ResolveOptions::default() }).unwrap();
    g.to_lockfile().write(&t.path("app")).unwrap();

    let mut opts = MutateOptions::new(KER);
    opts.jobs = 2;
    let rep = mutate::run(&t.path("app"), &opts).unwrap_or_else(|e| panic!("path-dep mutate failed: {e}"));
    assert!(rep.killed() > 0, "expected killed mutants in path-dep package: {}", rep.render());
    assert!(rep.kill_rate() >= 0.8, "{}", rep.render());

    // (b) Single-file target importing a sibling .ker module.
    t.write("single/helper.ker", "pub fn bonus() -> Int { 10 }\n");
    t.write(
        "single/main.ker",
        "use helper\n\nfn score(x: Int) -> Int {\n  if x > 0 { x + helper::bonus() } else { 0 }\n}\n\ntest \"score\" {\n  let ok = score(5) == 15 and score(0) == 0 and score(-1) == 0\n  assert ok\n}\n",
    );
    let rep_s = mutate::run(&t.path("single/main.ker"), &opts).unwrap_or_else(|e| panic!("sibling mutate failed: {e}"));
    assert!(rep_s.killed() > 0, "expected killed mutants in multi-file single target: {}", rep_s.render());

    // (c) All mutants unviable (mutants > 0 && viable == 0) -> E_MUTATE_ALL_UNVIABLE, non-zero exit!
    t.write(
        "unviable.ker",
        "fn answer() -> Int {\n  return 42\n}\n\ntest \"answer\" {\n  let ok = answer() == 42\n  assert ok\n}\n",
    );
    let e = mutate::run(&t.path("unviable.ker"), &opts).unwrap_err();
    assert_eq!(e.code, "E_MUTATE_ALL_UNVIABLE");
    let cli_o = ker_in(&t.0, &["mutate", "unviable.ker"]);
    assert_ne!(code(&cli_o), 0, "0-viable must exit non-zero");
    assert!(text(&cli_o.stderr).contains("E_MUTATE_ALL_UNVIABLE"), "stderr: {}", text(&cli_o.stderr));
    assert!(!text(&cli_o.stdout).contains("100.0%"), "must never report 100.0%: {}", text(&cli_o.stdout));
}

// ---------------------------------------------------------------------------
// 7. Neon H5 / Astra #5: [native] recursive header/.inc hashing & -MMD -MF guard

#[test]
fn item7_native_hashes_subdir_headers_and_inc_and_guards_outside_includes() {
    let t = TempDir::new("native-hdrs");
    t.write(
        "c_math/ker.toml",
        "[package]\nname = \"c_math\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/fast.c\"]\nheaders = [\"inc/pub.h\"]\n",
    );
    t.write("c_math/src/lib.ker", "pub fn one() -> Int { 1 }\n");
    t.write("c_math/csrc/detail/val.h", "#define VAL 10\n");
    t.write("c_math/csrc/ops.inc", "#define OP_ADD 1\n");
    t.write("c_math/inc/pub.h", "#include \"sub/inner.def\"\n");
    t.write("c_math/inc/sub/inner.def", "#define PUB_VER 1\n");
    t.write("c_math/csrc/fast.c", "#include \"detail/val.h\"\n#include \"ops.inc\"\nint ker_fast(void) { return VAL + OP_ADD; }\n");

    let spec = load_manifest(&t.path("c_math")).unwrap().native.unwrap();
    let d0 = native_digest(&t.path("c_math"), &spec).unwrap().digest;

    // Editing nested header under c_sources parent changes native_digest.
    t.write("c_math/csrc/detail/val.h", "#define VAL 20\n");
    let d1 = native_digest(&t.path("c_math"), &spec).unwrap().digest;
    assert_ne!(d0, d1, "editing csrc/detail/val.h must change native_digest");

    // Editing `.inc` file under c_sources parent changes native_digest.
    t.write("c_math/csrc/ops.inc", "#define OP_ADD 2\n");
    let d2 = native_digest(&t.path("c_math"), &spec).unwrap().digest;
    assert_ne!(d1, d2, "editing csrc/ops.inc must change native_digest");

    // Editing nested `.def` file under declared `headers` parent changes native_digest.
    t.write("c_math/inc/sub/inner.def", "#define PUB_VER 2\n");
    let d3 = native_digest(&t.path("c_math"), &spec).unwrap().digest;
    assert_ne!(d2, d3, "editing inc/sub/inner.def must change native_digest");

    // Out-of-package `#include` is refused by -MMD -MF inspection with E_NATIVE_PATH_ESCAPE.
    t.write("outside_secret.h", "#define SECRET 99\n");
    t.write("esc_pkg/ker.toml", "[package]\nname = \"esc_pkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/bad.c\"]\n");
    t.write("esc_pkg/src/lib.ker", "pub fn x() -> Int { 1 }\n");
    t.write("esc_pkg/csrc/bad.c", "#include \"../../outside_secret.h\"\nint ker_bad(void) { return SECRET; }\n");
    let esc_spec = load_manifest(&t.path("esc_pkg")).unwrap().native.unwrap();
    let esc_nd = native_digest(&t.path("esc_pkg"), &esc_spec).unwrap();
    let esc_in = NativeCompileInput {
        pkg: "esc_pkg".into(),
        sources: vec![CSourceInput {
            rel: "csrc/bad.c".into(),
            path: t.path("esc_pkg/csrc/bad.c"),
            digest: esc_nd.source_digest("csrc/bad.c").unwrap().to_string(),
        }],
        include_dirs: vec![],
        native_digest: esc_nd.digest,
        pkg_config: PkgConfigFlags::default(),
        homebrew: HomebrewFlags::default(),
    };
    let out_dir = t.path("obj-out");
    let err = compile_native_sources(&esc_in, &NativeOptions::default(), &out_dir).unwrap_err();
    assert_eq!(err.code, "E_NATIVE_PATH_ESCAPE", "expected E_NATIVE_PATH_ESCAPE, got {err:?}");

    // Warm build cache validation: an in-package header outside `csrc/` included via
    // `../extra/val.h` invalidates the cached object when edited!
    t.write("warm_pkg/ker.toml", "[package]\nname = \"warm_pkg\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[native]\nc_sources = [\"csrc/w.c\"]\n");
    t.write("warm_pkg/extra/val.h", "#define WARM_V 1\n");
    t.write("warm_pkg/csrc/w.c", "#include \"../extra/val.h\"\nint ker_warm(void) { return WARM_V; }\n");
    let w_spec = load_manifest(&t.path("warm_pkg")).unwrap().native.unwrap();
    let w_nd = native_digest(&t.path("warm_pkg"), &w_spec).unwrap();
    let w_in = NativeCompileInput {
        pkg: "warm_pkg".into(),
        sources: vec![CSourceInput {
            rel: "csrc/w.c".into(),
            path: t.path("warm_pkg/csrc/w.c"),
            digest: w_nd.source_digest("csrc/w.c").unwrap().to_string(),
        }],
        include_dirs: vec![],
        native_digest: w_nd.digest,
        pkg_config: PkgConfigFlags::default(),
        homebrew: HomebrewFlags::default(),
    };
    let w_out = t.path("warm-out");
    let r1 = compile_native_sources(&w_in, &NativeOptions::default(), &w_out).unwrap();
    assert!(r1[0].compiled, "cold compile");
    let r2 = compile_native_sources(&w_in, &NativeOptions::default(), &w_out).unwrap();
    assert!(!r2[0].compiled, "unchanged warm build should reuse object");
    t.write("warm_pkg/extra/val.h", "#define WARM_V 2\n");
    let r3 = compile_native_sources(&w_in, &NativeOptions::default(), &w_out).unwrap();
    assert!(r3[0].compiled, "editing discovered in-package header must recompile object");

    // Also verify end-to-end BuildCoordinator rejects out-of-package include.
    t.write("app/ker.toml", "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\nesc_pkg = { path = \"../esc_pkg\" }\n");
    t.write("app/src/main.ker", "use esc_pkg\nfn main() ! Console { println(show(esc_pkg::x())) }\n");
    grant_dep(&t, "esc_pkg", "caps = [\"NativeFFI\"]\n");
    let mut co = BuildCoordinator::new(&t.path("app/target"));
    let nopts = NativeOptions { output: t.path("app-bin"), opt_level: 1, ..NativeOptions::default() };
    let berr = co.build_native(&t.path("app"), &nopts).unwrap_err();
    assert!(berr.message.contains("E_NATIVE_PATH_ESCAPE"), "build error: {berr:?}");
}

// ---------------------------------------------------------------------------
// 8. Stdlib correctness fixes (bytes, regex, fs, time)

#[test]
fn item8_stdlib_bytes_regex_fs_time_fixes() {
    // bytes: -0.0 sign bit preserved for F32 & F64, INT64_MAX offset does not trap.
    let bm = stdlib::module("std::bytes").unwrap();
    let bout = stdlib::run_with_module(
        bm,
        "fn is_nz(o: Option[Float]) -> Bool { match o { Some(v) => v == 0.0 and 1.0 / v < 0.0, None => false } }\nfn main() ! Stdout {\n  let imax = 9223372036854775807\n  println(show(is_nz(unpack_float([128, 0, 0, 0], 0, F32, Big))))\n  println(show(is_nz(unpack_float([128, 0, 0, 0, 0, 0, 0, 0], 0, F64, Big))))\n  println(show(unpack_int([1, 2, 3, 4], imax, I32, Big) == None))\n  println(show(unpack_float([0, 0, 0, 0], imax, F32, Big) == None))\n}\n",
    )
    .unwrap();
    assert_eq!(bout, "true\ntrue\ntrue\ntrue\n");

    // regex: escaped range upper bound, oversized {m,n} -> Err, instruction cap fails fast.
    let rm = stdlib::module("std::regex").unwrap();
    let t0 = Instant::now();
    let rout = stdlib::run_with_module(
        rm,
        "fn is_err(p: String) -> Bool { match compile(p) { Ok(_) => false, Err(_) => true } }\nfn main() ! Stdout {\n  match compile(\"[\\\\t-\\\\r]\") {\n    Ok(r) => println(\"{show(is_match(r, \"\\n\"))} {show(is_match(r, \"A\"))}\"),\n    Err(_) => println(\"err\"),\n  }\n  match compile(\"[Z-\\\\]]\") {\n    Ok(r) => println(\"{show(is_match(r, \"]\"))} {show(is_match(r, \"a\"))}\"),\n    Err(_) => println(\"err\"),\n  }\n  println(show(is_err(\"[a-\\\\]]\")))\n  println(show(is_err(\"a{{1000000}}\")))\n  println(show(is_err(\"a{{99999999999999999999}}\")))\n  println(show(is_err(\"(?:(?:a{{100}}){{100}}){{100}}\")))\n}\n",
    )
    .unwrap();
    assert!(t0.elapsed() < Duration::from_secs(2), "oversized regex compile took {:?}", t0.elapsed());
    assert_eq!(rout, "true false\ntrue false\ntrue\ntrue\ntrue\ntrue\n");

    // fs: join_within("", "etc/passwd") returns Some("etc/passwd"), not Some("/etc/passwd").
    let fm = stdlib::module("std::fs").unwrap();
    let fout = stdlib::run_with_module(
        fm,
        "fn main() ! Stdout { println(show(join_within(\"\", \"etc/passwd\"))) }\n",
    )
    .unwrap();
    assert_eq!(fout, "Some(\"etc/passwd\")\n");

    // time: negative-year ISO-8601 formatting & INT64_MIN format_duration.
    let tm = stdlib::module("std::time").unwrap();
    let tout = stdlib::run_with_module(
        tm,
        "fn main() ! Stdout {\n  println(format_iso8601(from_unix_ms(days_from_civil(-1, 1, 1) * 86400000)))\n  let imin = -9223372036854775807 - 1\n  println(format_duration(millis(imin)))\n}\n",
    )
    .unwrap();
    assert_eq!(tout, "-0001-01-01T00:00:00.000Z\n-2562047788015h12m55.808s\n");
}
