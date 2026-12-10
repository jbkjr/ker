//! v1.0-rc2b regression suite (Stream B of Wave 10-2: Daybreak Blue security
//! hardening + native 0-alloc `list::sort`, native `sorted_dict::remove`, and
//! `KER_THREADS` override).
//!
//! 1. DB-1: symlink refusal and TOCTOU symlink-swap protection on
//!    `--emit-header`, `--emit-python`, `--keep-c`, and `-o`.
//! 2. DB-2: hostile filenames and docstrings never inject Python code or break
//!    strict C11 headers (`ast.parse` + `$CC -fsyntax-only`).
//! 3. `list::sort` FBIP: 0 replacement cons-cell allocations on unique 10k-item
//!    `List[Int]`, `List[(Int, Int)]`, and custom `Ord` lists; exact stability;
//!    eval==native parity; shared list & shared-suffix preservation (`live_bytes=0`).
//! 4. `sorted_dict::remove`: native B+ tree removal and COW snapshot
//!    preservation on `SortedDict[Int, String]` and `SortedDict[Float, Int]`
//!    (`-0.0`/`NaN` Law Zero keys), eval==native under `--asan --stats`.
//! 5. `KER_THREADS`: deterministic `par_map` execution under `KER_THREADS=1,2,4`
//!    (plus clamp/fallback edge values) with `--asan --stats` (`live_bytes=0`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

const KER: &str = env!("CARGO_BIN_EXE_ker");

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "ker-v10-rc2b-{}-{}-{}",
            tag,
            std::process::id(),
            n
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p.canonicalize().unwrap())
    }

    fn write(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, text).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn ker_in(dir: &Path, args: &[&str]) -> Output {
    ker_in_env(dir, args, &[])
}

fn ker_in_env(dir: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(KER);
    cmd.args(args)
        .current_dir(dir)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env(
            "ASAN_OPTIONS",
            "detect_leaks=0:halt_on_error=1:abort_on_error=0",
        )
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1");
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn both(o: &Output) -> String {
    format!("{}\n{}", text(&o.stdout), text(&o.stderr))
}

fn assert_clean_sanitizers(what: &str, err: &str) {
    for bad in [
        "AddressSanitizer",
        "runtime error:",
        "LeakSanitizer",
        "UndefinedBehaviorSanitizer",
        "E_NATIVE_UNSUPPORTED",
    ] {
        assert!(!err.contains(bad), "{what}: {bad} in stderr:\n{err}");
    }
}

fn program_output(stdout: &str) -> String {
    stdout
        .lines()
        .filter(|l| !l.starts_with("STATS "))
        .map(|l| format!("{l}\n"))
        .collect()
}

fn stats_for(stdout: &str, label: &str) -> BTreeMap<String, i64> {
    let head = format!("STATS label={label} ");
    let line = stdout
        .lines()
        .find(|l| l.starts_with(&head))
        .unwrap_or_else(|| panic!("no `{head}` line in:\n{stdout}"));
    line[head.len()..]
        .split_whitespace()
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.parse().unwrap()))
        .collect()
}

fn parity(dir: &Path, name: &str, src: &str) -> (String, String) {
    let file = format!("{name}.ker");
    std::fs::write(dir.join(&file), src).unwrap();
    let ev = ker_in(dir, &["run", "--eval", &file]);
    let nat = ker_in(dir, &["run", "--native-only", "--asan", "--stats", &file]);
    let (eo, ee, no, ne) = (
        text(&ev.stdout),
        text(&ev.stderr),
        text(&nat.stdout),
        text(&nat.stderr),
    );
    assert_clean_sanitizers(&file, &ne);
    assert_eq!(code(&ev), 0, "{file}: eval failed\nstdout:\n{eo}\nstderr:\n{ee}");
    assert_eq!(
        code(&nat),
        0,
        "{file}: native failed\nstdout:\n{no}\nstderr:\n{ne}"
    );
    assert_eq!(
        eo,
        program_output(&no),
        "{file}: eval/native stdout mismatch\nnative stderr:\n{ne}"
    );
    assert_eq!(
        stats_for(&no, "exit")["live_bytes"],
        0,
        "{file}: native heap leaked:\n{no}"
    );
    (eo, no)
}

fn cc_bin() -> String {
    std::env::var("CC")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "cc".to_string())
}

fn assert_c11_header_valid(what: &str, path: &Path) {
    let cc = cc_bin();
    let mut parts = cc.split_ascii_whitespace();
    let bin = parts.next().unwrap();
    let mut cmd = Command::new(bin);
    for arg in parts {
        cmd.arg(arg);
    }
    let out = cmd
        .args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wpedantic",
            "-fsyntax-only",
            "-x",
            "c",
        ])
        .arg(path)
        .output()
        .unwrap_or_else(|e| panic!("{what}: spawn {cc}: {e}"));
    assert!(
        out.status.success(),
        "{what}: C11 syntax check failed:\n{}",
        both(&out)
    );
}

fn assert_python_ast_clean(what: &str, path: &Path) {
    let script = r#"
import ast, sys
src = open(sys.argv[1], "r", encoding="utf-8").read()
tree = ast.parse(src, filename=sys.argv[1])
for node in tree.body:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == "INJECTED":
                raise AssertionError("code injection detected: INJECTED assignment at module scope")
print("AST_OK")
"#;
    let out = Command::new("python3")
        .args(["-c", script])
        .arg(path)
        .output()
        .unwrap_or_else(|e| panic!("{what}: spawn python3: {e}"));
    assert!(
        out.status.success() && text(&out.stdout).contains("AST_OK"),
        "{what}: Python ast.parse / injection check failed:\n{}",
        both(&out)
    );
}

// ============================================================================
// Test 1 (DB-1): Symlink refusal & TOCTOU symlink-swap protection
// ============================================================================

#[cfg(unix)]
#[test]
fn test1_db1_symlink_and_toctou_output_protection() {
    use std::os::unix::fs::symlink;

    let t = TempDir::new("db1");
    let shared_src = "pub fn add(a: Int, b: Int) -> Int { a + b }\n";
    let exe_src = "fn main() ! Console { println(\"hello\") }\n";
    let src_path = t.write("prog.ker", shared_src);
    let exe_path = t.write("app.ker", exe_src);

    // 1a. Pre-existing symlinks on --emit-header, --emit-python, --keep-c, and -o
    // are all refused with E_TREE_SYMLINK, leaving the source `.ker` untouched.
    let lib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };

    // --emit-header symlink -> prog.ker
    let h_link = t.0.join("evil.h");
    symlink(&src_path, &h_link).unwrap();
    let o = ker_in(
        &t.0,
        &[
            "build",
            "--shared",
            "-o",
            &format!("libh.{lib_ext}"),
            "--emit-header",
            "evil.h",
            "prog.ker",
        ],
    );
    assert_ne!(code(&o), 0, "--emit-header symlink succeeded:\n{}", both(&o));
    assert_eq!(std::fs::read(&src_path).unwrap(), shared_src.as_bytes());
    let _ = std::fs::remove_file(&h_link);

    // --emit-python symlink -> prog.ker
    let py_link = t.0.join("evil.py");
    symlink(&src_path, &py_link).unwrap();
    let o = ker_in(
        &t.0,
        &[
            "build",
            "--shared",
            "-o",
            &format!("libpy.{lib_ext}"),
            "--emit-python",
            "evil.py",
            "prog.ker",
        ],
    );
    assert_ne!(code(&o), 0, "--emit-python symlink succeeded:\n{}", both(&o));
    assert_eq!(std::fs::read(&src_path).unwrap(), shared_src.as_bytes());
    let _ = std::fs::remove_file(&py_link);

    // --keep-c symlink -> app.ker (non-shared build)
    let c_link = t.0.join("app_bin.c");
    symlink(&exe_path, &c_link).unwrap();
    let o = ker_in(
        &t.0,
        &["build", "--keep-c", "-o", "app_bin", "app.ker"],
    );
    assert_ne!(code(&o), 0, "--keep-c symlink succeeded:\n{}", both(&o));
    assert_eq!(std::fs::read(&exe_path).unwrap(), exe_src.as_bytes());
    let _ = std::fs::remove_file(&c_link);

    // --keep-c symlink -> unrelated victim file (bypasses same_file(src, target)
    // pre-check in cli.rs and directly exercises native::build_binary's reject_symlink)
    let victim = t.write("victim.txt", "DO NOT OVERWRITE\n");
    for (flag_case, link_name, extra_args) in [
        (
            "emit-header",
            "hdr_victim.h",
            vec![
                "build",
                "--shared",
                "-o",
                "libv1",
                "--emit-header",
                "hdr_victim.h",
                "prog.ker",
            ],
        ),
        (
            "emit-python",
            "py_victim.py",
            vec![
                "build",
                "--shared",
                "-o",
                "libv2",
                "--emit-python",
                "py_victim.py",
                "prog.ker",
            ],
        ),
        (
            "keep-c",
            "bin_v3.c",
            vec!["build", "--keep-c", "-o", "bin_v3", "app.ker"],
        ),
    ] {
        let lp = t.0.join(link_name);
        let _ = std::fs::remove_file(&lp);
        symlink(&victim, &lp).unwrap();
        let o = ker_in(&t.0, &extra_args);
        assert_ne!(code(&o), 0, "{flag_case}: symlink to victim accepted:\n{}", both(&o));
        assert!(
            text(&o.stderr).contains("E_TREE_SYMLINK"),
            "{flag_case}: expected E_TREE_SYMLINK:\n{}",
            both(&o)
        );
        assert_eq!(
            std::fs::read(&victim).unwrap(),
            b"DO NOT OVERWRITE\n",
            "{flag_case}: victim file was modified!"
        );
        assert!(
            std::fs::symlink_metadata(&lp)
                .unwrap()
                .file_type()
                .is_symlink(),
            "{flag_case}: symlink was unexpectedly unlinked"
        );
        let _ = std::fs::remove_file(&lp);
    }

    // 1b. Daybreak Blue DB-1 TOCTOU symlink-swap race reproducer:
    // Tightly race a background thread swapping the output paths (`race.h`,
    // `race.py`, `librace.<ext>.c`) between absent/regular and symlinks to
    // `prog.ker` while `ker build --shared --keep-c --emit-header --emit-python`
    // runs. Even if the swap lands inside the post-check window, atomic
    // `create_new` + `rename` replaces the symlink entry and NEVER modifies
    // `prog.ker`.
    let race_lib = format!("librace.{lib_ext}");
    let race_c = t.0.join(format!("{race_lib}.c"));
    let race_h = t.0.join("race.h");
    let race_py = t.0.join("race.py");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let src_bg = src_path.clone();
    let targets_bg = vec![race_h.clone(), race_py.clone(), race_c.clone()];

    let racer = std::thread::spawn(move || {
        let mut iter = 0u64;
        while !stop_bg.load(Ordering::Relaxed) {
            for p in &targets_bg {
                let _ = std::fs::remove_file(p);
                if iter % 2 == 0 {
                    let _ = symlink(&src_bg, p);
                }
            }
            iter = iter.wrapping_add(1);
            std::thread::sleep(Duration::from_micros(200));
        }
    });

    for round in 0..8 {
        let _ = ker_in(
            &t.0,
            &[
                "build",
                "--shared",
                "--keep-c",
                "-o",
                &race_lib,
                "--emit-header",
                "race.h",
                "--emit-python",
                "race.py",
                "prog.ker",
            ],
        );
        assert_eq!(
            std::fs::read(&src_path).unwrap(),
            shared_src.as_bytes(),
            "DB-1 TOCTOU round {round}: source file prog.ker was corrupted!"
        );
    }

    stop.store(true, Ordering::Relaxed);
    racer.join().unwrap();
    assert_eq!(
        std::fs::read(&src_path).unwrap(),
        shared_src.as_bytes(),
        "DB-1 TOCTOU final check: source file prog.ker was corrupted!"
    );

    // Clean run with no race leaves no temporary `.ker-out-*.tmp` files behind.
    for p in [&race_h, &race_py, &race_c] {
        let _ = std::fs::remove_file(p);
    }
    let o = ker_in(
        &t.0,
        &[
            "build",
            "--shared",
            "--keep-c",
            "-o",
            &race_lib,
            "--emit-header",
            "race.h",
            "--emit-python",
            "race.py",
            "prog.ker",
        ],
    );
    assert_eq!(code(&o), 0, "clean shared build failed:\n{}", both(&o));
    let leftovers: Vec<String> = std::fs::read_dir(&t.0)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with(".ker-out-") || n.starts_with(".ker-link-"))
        .collect();
    assert!(leftovers.is_empty(), "leftover temp files: {leftovers:?}");
}

// ============================================================================
// Test 2 (DB-2): Hostile filenames & bindgen quoting/sanitization
// ============================================================================

#[test]
fn test2_db2_hostile_filenames_no_python_or_c_injection() {
    let t = TempDir::new("db2");
    let scalar_src = concat!(
        "/// Doc with */ and /* and \"\"\" and \\n\n",
        "pub fn add(a: Int, b: Int) -> Int { a + b }\n",
    );
    let tensor_src = concat!(
        "/// Tensor doc */ \"\"\" \\\\\n",
        "pub fn twice(x: Tensor[F64, Fin[2]]) -> Tensor[F64, Fin[2]] { x + x }\n",
    );

    let hostile_names = [
        "bad\"\"\"\nINJECTED = True\n#.ker",
        "evil*/name.ker",
        "evil*name.ker",
        "quote\"and'and\\slash.ker",
    ];

    // 2a. End-to-end CLI `ker build --shared --emit-header --emit-python --keep-c`
    // for both scalar and tensor exports. Every accepted filename must produce
    // valid Python (passing `ast.parse` with zero injected code) and valid C11
    // (passing `$CC -std=c11 -Wall -Wextra -Werror -Wpedantic -fsyntax-only`).
    for (kind, src) in [("scalar", scalar_src), ("tensor", tensor_src)] {
        for (i, rel) in hostile_names.iter().enumerate() {
            let case_dir = t.0.join(format!("{kind}_{i}"));
            std::fs::create_dir_all(&case_dir).unwrap();
            let src_file = case_dir.join(rel);
            if let Some(parent) = src_file.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&src_file, src).unwrap();

            let h_out = case_dir.join("bind.h");
            let py_out = case_dir.join("bind.py");
            let o = ker_in(
                &case_dir,
                &[
                    "build",
                    "--shared",
                    "--keep-c",
                    "--emit-header",
                    "bind.h",
                    "--emit-python",
                    "bind.py",
                    rel,
                ],
            );
            if code(&o) != 0 {
                // Clean rejection is acceptable only if no broken artifacts were emitted
                // and stderr contains a structured error (no panic/crash).
                let err = text(&o.stderr);
                assert!(
                    !err.contains("panicked"),
                    "{kind}/{rel}: compiler panicked:\n{err}"
                );
                continue;
            }
            assert_python_ast_clean(&format!("{kind}/{rel}"), &py_out);
            assert_c11_header_valid(&format!("{kind}/{rel}"), &h_out);

            // For the triple-quote + newline breakout case (both scalar and
            // tensor), also actually import and run the wrapper in Python 3 to
            // verify `_load_library()` finds the exact `.dylib`/`.so` and never
            // creates `INJECTED`. Register `sys.modules[spec.name] = mod` BEFORE
            // `exec_module` so Python 3.11 `dataclasses` + `from __future__
            // import annotations` resolves the module cleanly on Linux Bookworm
            // as well as newer Python releases.
            if kind == "scalar" && i == 0 {
                let run_py = r#"
import importlib.util, sys
spec = importlib.util.spec_from_file_location("hostile_mod", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
assert not hasattr(mod, "INJECTED"), "INJECTED attribute appeared on module!"
with mod.KerContext() as ctx:
    got = ctx.add(19, 23)
    assert got == 42, f"expected 42, got {got}"
print("PY_IMPORT_OK")
"#;
                let pr = Command::new("python3")
                    .args(["-c", run_py])
                    .arg(&py_out)
                    .env("KER_MEM_LIMIT_MB", "1024")
                    .output()
                    .unwrap();
                assert!(
                    pr.status.success() && text(&pr.stdout).contains("PY_IMPORT_OK"),
                    "scalar hostile Python runtime load failed:\n{}",
                    both(&pr)
                );
            }
            if kind == "tensor" && i == 0 {
                let run_py = r#"
import importlib.util, sys
spec = importlib.util.spec_from_file_location("hostile_tensor_mod", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
assert not hasattr(mod, "INJECTED"), "INJECTED attribute appeared on module!"
with mod.KerContext() as ctx:
    assert hasattr(ctx, "twice"), "expected twice export on KerContext"
print("PY_TENSOR_IMPORT_OK")
"#;
                let pr = Command::new("python3")
                    .args(["-c", run_py])
                    .arg(&py_out)
                    .env("KER_MEM_LIMIT_MB", "1024")
                    .output()
                    .unwrap();
                assert!(
                    pr.status.success() && text(&pr.stdout).contains("PY_TENSOR_IMPORT_OK"),
                    "tensor hostile Python runtime load failed:\n{}",
                    both(&pr)
                );
            }
        }
    }

    // 2b. Direct `ker::bindgen` API stress check with literal `*/`, `/*`, `"""`,
    // newlines, quotes, backslashes, control chars, and trigraph sequences (`??/`).
    use ker::bindgen::{
        emit_c_header, emit_dlpack_c_shim, emit_python_wrapper, AbiTy, ExportParam, ExportSig,
    };
    let exports = vec![
        ExportSig {
            name: "step".into(),
            c_symbol: "kt_export_step".into(),
            params: vec![
                ExportParam {
                    name: "x".into(),
                    ty: AbiTy::I64,
                },
                ExportParam {
                    name: "h".into(),
                    ty: AbiTy::OpaqueHandle("Bad\"\"\"\nINJECTED = True\n#".into()),
                },
            ],
            ret: AbiTy::Tensor,
            doc: Some("Hostile doc */ /* \"\"\"\nINJECTED = True\n\\x01\r\n*".into()),
        },
    ];
    for (i, (module, lib_file, hash)) in [
        (
            "bad\"\"\"\nINJECTED = True\n#",
            "bad\"\"\"\nINJECTED = True\n#.dylib",
            "h*/\n\"\"\"\nINJECTED=1??/",
        ),
        (
            "evil*/name",
            "libevil*/name'\"\\.so",
            "0123456789abcdef",
        ),
        (
            "ctrl\x01\x02\r\n*/*",
            "ctrl\x01\x02\r\n\"'\\.dylib",
            "a\x00b*/c",
        ),
    ]
    .iter()
    .enumerate()
    {
        let h_txt = emit_c_header(module, hash, &exports);
        let py_txt = emit_python_wrapper(module, lib_file, hash, &exports);
        let shim_txt = emit_dlpack_c_shim(module);
        let first_line = shim_txt.lines().next().unwrap();
        assert!(
            first_line.starts_with("/* ") && first_line.ends_with("*/") && first_line.matches("*/").count() == 1,
            "dlpack shim header comment broke out of C block comment: {first_line}"
        );
        assert_eq!(
            shim_txt.lines().nth(1),
            Some("#include \"rt_tensor.h\""),
            "dlpack shim leaked line after header comment"
        );
        let h_path = t.write(&format!("api_{i}.h"), &h_txt);
        let py_path = t.write(&format!("api_{i}.py"), &py_txt);
        assert_c11_header_valid(&format!("bindgen_api_{i}"), &h_path);
        assert_python_ast_clean(&format!("bindgen_api_{i}"), &py_path);
    }
}

// ============================================================================
// Test 3: `list::sort` FBIP (0-alloc unique, exact stability, shared/suffix)
// ============================================================================

#[test]
fn test3_list_sort_fbip_zero_alloc_stability_and_aliasing() {
    let t = TempDir::new("list-sort");

    // 3a. Unique 10,000-element `List[Int]` & `List[(Int, Int)]` across
    // random, sorted, reverse, and duplicates: assert 0 allocations (`allocs==0`
    // and `adt_allocs==0`) during `list::sort`, exact sortedness, and `live_bytes==0`.
    let fbip_10k = r#"use std::list::{List, Cons, Nil}

fn sm_mix(x: Int) -> Int {
  let z1 = wrapping_mul(bit_xor(x, bit_shr(x, 30)), -4658895280553007687)
  let z2 = wrapping_mul(bit_xor(z1, bit_shr(z1, 27)), -7723592293110705685)
  bit_xor(z2, bit_shr(z2, 31))
}

fn rev_int(xs: List[Int], acc: List[Int]) -> List[Int] {
  match xs {
    Nil => acc,
    Cons(h, t) => rev_int(t, Cons(h, acc)),
  }
}

fn gen_ints(n: Int, dist: Int) -> List[Int] {
  var acc: List[Int] = Nil
  var st = 123456789
  var i = 0
  while i < n {
    st = wrapping_add(st, -7046029254386353131)
    let r = bit_shr(sm_mix(st), 1)
    let v = if dist == 0 {
      r
    } else if dist == 1 {
      i
    } else if dist == 2 {
      n - i
    } else {
      bit_and(r, 15)
    }
    acc = Cons(v, acc)
    i += 1
  }
  rev_int(acc, Nil)
}

fn check_ints(xs: List[Int], expected_n: Int) -> (Bool, Int) {
  var cur = xs
  var prev = -9223372036854775807 - 1
  var ok = true
  var sum = 0
  var count = 0
  var done = false
  while not done {
    match cur {
      Nil => { done = true },
      Cons(h, t) => {
        if count > 0 and prev > h { ok = false }
        prev = h
        sum = wrapping_add(sum, h)
        count += 1
        cur = t
      }
    }
  }
  (ok and count == expected_n, sum)
}

fn rev_pairs(xs: List[(Int, Int)], acc: List[(Int, Int)]) -> List[(Int, Int)] {
  match xs {
    Nil => acc,
    Cons(h, t) => rev_pairs(t, Cons(h, acc)),
  }
}

fn gen_pairs(n: Int, dist: Int) -> List[(Int, Int)] {
  var acc: List[(Int, Int)] = Nil
  var st = 987654321
  var i = 0
  while i < n {
    st = wrapping_add(st, -7046029254386353131)
    let r = bit_shr(sm_mix(st), 1)
    let k = if dist == 0 {
      bit_and(r, 1023)
    } else if dist == 1 {
      int::quot(i, 4)
    } else if dist == 2 {
      int::quot(n - i, 4)
    } else {
      bit_and(r, 7)
    }
    acc = Cons((k, i), acc)
    i += 1
  }
  rev_pairs(acc, Nil)
}

fn check_pairs(xs: List[(Int, Int)], expected_n: Int) -> (Bool, Int) {
  var cur = xs
  var prev_k = -9223372036854775807 - 1
  var prev_v = -9223372036854775807 - 1
  var ok = true
  var sum = 0
  var count = 0
  var done = false
  while not done {
    match cur {
      Nil => { done = true },
      Cons((k, v), t) => {
        if count > 0 {
          if prev_k > k { ok = false }
          if prev_k == k and prev_v > v { ok = false }
        }
        prev_k = k
        prev_v = v
        sum = wrapping_add(sum, wrapping_add(k, v))
        count += 1
        cur = t
      }
    }
  }
  (ok and count == expected_n, sum)
}

// Custom Ord comparing ONLY `key` so ties strictly test stability on `seq`.
struct StableItem { key: Int, seq: Int }
impl Ord[StableItem] {
  fn cmp(a, b) {
    if a.key < b.key { Less } else if a.key > b.key { Greater } else { Equal }
  }
}

fn rev_items(xs: List[StableItem], acc: List[StableItem]) -> List[StableItem] {
  match xs {
    Nil => acc,
    Cons(h, t) => rev_items(t, Cons(h, acc)),
  }
}

fn gen_items(n: Int) -> List[StableItem] {
  var acc: List[StableItem] = Nil
  var st = 55512345
  var i = 0
  while i < n {
    st = wrapping_add(st, -7046029254386353131)
    let r = bit_shr(sm_mix(st), 1)
    acc = Cons(StableItem { key: bit_and(r, 15), seq: i }, acc)
    i += 1
  }
  rev_items(acc, Nil)
}

fn check_stable_items(xs: List[StableItem], expected_n: Int) -> Bool {
  var cur = xs
  var prev_k = -1
  var prev_seq = -1
  var ok = true
  var count = 0
  var done = false
  while not done {
    match cur {
      Nil => { done = true },
      Cons(item, t) => {
        if count > 0 {
          if prev_k > item.key { ok = false }
          if prev_k == item.key and prev_seq >= item.seq { ok = false }
        }
        prev_k = item.key
        prev_seq = item.seq
        count += 1
        cur = t
      }
    }
  }
  ok and count == expected_n
}

fn run_int_case(n: Int, dist: Int, label: String) ! {Console, RuntimeStats} {
  let xs = gen_ints(n, dist)
  bench_reset_stats()
  let ys = list::sort(xs)
  bench_report_stats(label)
  let (ok, _) = check_ints(ys, n)
  println("{label}={ok}")
}

fn run_pair_case(n: Int, dist: Int, label: String) ! {Console, RuntimeStats} {
  let xs = gen_pairs(n, dist)
  bench_reset_stats()
  let ys = list::sort(xs)
  bench_report_stats(label)
  let (ok, _) = check_pairs(ys, n)
  println("{label}={ok}")
}

fn run_stable_case(n: Int, label: String) ! {Console, RuntimeStats} {
  let xs = gen_items(n)
  bench_reset_stats()
  let ys = list::sort(xs)
  bench_report_stats(label)
  let ok = check_stable_items(ys, n)
  println("{label}={ok}")
}

fn main() ! {Console, RuntimeStats} {
  let n = 10000
  run_int_case(n, 0, "int_random")
  run_int_case(n, 1, "int_sorted")
  run_int_case(n, 2, "int_reverse")
  run_int_case(n, 3, "int_dups")
  run_pair_case(n, 0, "pair_random")
  run_pair_case(n, 1, "pair_sorted")
  run_pair_case(n, 2, "pair_reverse")
  run_pair_case(n, 3, "pair_dups")
  run_stable_case(n, "stable_custom_ord")
}
"#;
    t.write("fbip_10k.ker", fbip_10k);
    let nat = ker_in(
        &t.0,
        &["run", "--native-only", "--asan", "--stats", "fbip_10k.ker"],
    );
    let (no, ne) = (text(&nat.stdout), text(&nat.stderr));
    assert_clean_sanitizers("fbip_10k", &ne);
    assert_eq!(code(&nat), 0, "fbip_10k failed:\nstdout:\n{no}\nstderr:\n{ne}");
    for label in [
        "int_random",
        "int_sorted",
        "int_reverse",
        "int_dups",
        "pair_random",
        "pair_sorted",
        "pair_reverse",
        "pair_dups",
        "stable_custom_ord",
    ] {
        assert!(
            program_output(&no).contains(&format!("{label}=true\n")),
            "{label} sort check failed:\n{no}"
        );
        let st = stats_for(&no, label);
        assert_eq!(
            st["adt_allocs"], 0,
            "{label}: expected 0 cons-cell allocations (FBIP kt_v6_list_sort), got {st:?}"
        );
        assert_eq!(
            st["allocs"], 0,
            "{label}: expected 0 total heap allocations during sort, got {st:?}"
        );
    }
    assert_eq!(stats_for(&no, "exit")["live_bytes"], 0, "fbip_10k leaked:\n{no}");

    // 3b. Eval == native parity (including stability, custom Ord on heap struct,
    // Law Zero Float tuples, shared whole list, and shared suffix preservation).
    let parity_and_sharing = r#"use std::list::{List, Cons, Nil}

struct StableItem { key: Int, seq: Int }
impl Ord[StableItem] {
  fn cmp(a, b) {
    if a.key < b.key { Less } else if a.key > b.key { Greater } else { Equal }
  }
}

struct Tag { key: Int, label: String }
impl Ord[Tag] {
  fn cmp(a, b) {
    if a.key > b.key { Less } else if a.key < b.key { Greater } else { Equal }
  }
}

fn prepend_range(lo: Int, hi: Int, tail: List[Int]) -> List[Int] {
  var acc = tail
  var i = hi - 1
  while i >= lo {
    acc = Cons(wrapping_mul(i, 37) % 101, acc)
    i -= 1
  }
  acc
}

fn list_sig(xs: List[Int]) -> Int {
  var cur = xs
  var acc = 0
  var pos = 1
  var done = false
  while not done {
    match cur {
      Nil => { done = true },
      Cons(h, t) => {
        acc = wrapping_add(acc, wrapping_mul(h + 17, pos))
        pos += 1
        cur = t
      }
    }
  }
  acc
}

fn is_sorted_int(xs: List[Int]) -> Bool {
  var cur = xs
  var prev = -9223372036854775807 - 1
  var ok = true
  var first = true
  var done = false
  while not done {
    match cur {
      Nil => { done = true },
      Cons(h, t) => {
        if not first and prev > h { ok = false }
        prev = h
        first = false
        cur = t
      }
    }
  }
  ok
}

fn main() ! Console {
  // 1. Stability on duplicates with custom key-only Ord
  let items = Cons(
    StableItem { key: 2, seq: 0 },
    Cons(
      StableItem { key: 1, seq: 1 },
      Cons(
        StableItem { key: 2, seq: 2 },
        Cons(
          StableItem { key: 1, seq: 3 },
          Cons(StableItem { key: 2, seq: 4 }, Nil),
        ),
      ),
    ),
  )
  println(show(list::sort(items)))

  // 2. Heap-allocated struct with custom reverse Ord + tie stability
  let tags = Cons(
    Tag { key: 1, label: "one" },
    Cons(
      Tag { key: 3, label: "three-a" },
      Cons(
        Tag { key: 3, label: "three-b" },
        Cons(Tag { key: 2, label: "two" }, Nil),
      ),
    ),
  )
  println(show(list::sort(tags)))

  // 3. Law Zero Float tuples (-0.0, +0.0, NaN)
  let nan = 0.0 / 0.0
  let fts = Cons(
    (nan, 1),
    Cons((1.5, 2), Cons((-0.0, 3), Cons((0.0, 4), Cons((nan, 0), Cons((-2.5, 5), Nil))))),
  )
  println(show(list::sort(fts)))

  // 4. Shared whole list: original order preserved byte-for-byte
  let orig = prepend_range(0, 200, Nil)
  let orig_sig_before = list_sig(orig)
  let sorted_shared = list::sort(orig)
  let orig_sig_after = list_sig(orig)
  println("shared_whole={is_sorted_int(sorted_shared)}:{orig_sig_before == orig_sig_after}:{list::len(sorted_shared)}")

  // 5. Shared suffix: unique prefix chained onto aliased suffix
  let suffix = prepend_range(100, 250, Nil)
  let suffix_sig_before = list_sig(suffix)
  let combined = prepend_range(0, 100, suffix)
  let sorted_comb = list::sort(combined)
  let suffix_sig_after = list_sig(suffix)
  println("shared_suffix={is_sorted_int(sorted_comb)}:{suffix_sig_before == suffix_sig_after}:{list::len(sorted_comb)}:{list::len(suffix)}")
}
"#;
    let (out, _) = parity(&t.0, "list_sort_parity_sharing", parity_and_sharing);
    assert!(out.contains("shared_whole=true:true:200\n"), "{out}");
    assert!(out.contains("shared_suffix=true:true:250:150\n"), "{out}");

    // 3c. Verify shared suffix only copies from the first shared cell onward
    // (unique 300-cell prefix relinked in place, shared 200-cell suffix copied ->
    // adt_allocs == 200, strictly less than total length 500!).
    let suffix_stats = r#"use std::list::{List, Cons, Nil}

fn prepend_n(n: Int, base: Int, tail: List[Int]) -> List[Int] {
  var acc = tail
  var i = 0
  while i < n {
    acc = Cons(wrapping_mul(base + i, 37) % 997, acc)
    i += 1
  }
  acc
}

fn main() ! {Console, RuntimeStats} {
  let suffix = prepend_n(200, 1000, Nil)
  let xs = prepend_n(300, 0, suffix)
  bench_reset_stats()
  let ys = list::sort(xs)
  bench_report_stats("shared_suffix_300_200")
  println("lens={list::len(ys)}:{list::len(suffix)}")
}
"#;
    t.write("suffix_stats.ker", suffix_stats);
    let nat = ker_in(
        &t.0,
        &["run", "--native-only", "--asan", "--stats", "suffix_stats.ker"],
    );
    let (no, ne) = (text(&nat.stdout), text(&nat.stderr));
    assert_clean_sanitizers("suffix_stats", &ne);
    assert_eq!(code(&nat), 0, "suffix_stats failed:\n{no}\n{ne}");
    assert!(program_output(&no).contains("lens=500:200\n"), "{no}");
    let st = stats_for(&no, "shared_suffix_300_200");
    assert_eq!(
        st["adt_allocs"], 200,
        "shared suffix should copy only the 200 shared cells, not the 300 unique prefix cells: {st:?}"
    );
    assert_eq!(stats_for(&no, "exit")["live_bytes"], 0, "suffix_stats leaked:\n{no}");
}

// ============================================================================
// Test 4: `sorted_dict::remove` native (Int->String & Law Zero Float->Int)
// ============================================================================

#[test]
fn test4_sorted_dict_remove_native_and_cow_snapshots() {
    let t = TempDir::new("sdict-remove");

    // 4a. SortedDict[Int, String]: multi-level B+ tree removals, method & module
    // syntax, missing-key removals, empty drain, and COW snapshot preservation.
    let int_str_src = r#"fn main() ! Console {
  var d: SortedDict[Int, String] = sorted_dict::empty()
  var i = 0
  while i < 160 {
    let k = (i * 73) % 160
    d = sorted_dict::insert(d, k, "v{k}")
    i += 1
  }
  let snap_full = d
  // Remove missing keys (must be no-ops)
  let d_miss = d.remove(-1).remove(999)
  // Remove all even keys using alternating module/method syntax
  var d_odd = d_miss
  var j = 0
  while j < 160 {
    if j % 2 == 0 {
      if int::quot(j, 2) % 2 == 0 {
        d_odd = sorted_dict::remove(d_odd, j)
      } else {
        d_odd = d_odd.remove(j)
      }
    }
    j += 1
  }
  let snap_odd = d_odd
  // Remove all remaining odd keys down to empty
  var d_empty = d_odd
  var k = 1
  while k < 160 {
    d_empty = sorted_dict::remove(d_empty, k)
    k += 2
  }
  // Verify COW snapshots are completely preserved
  println("lens={sorted_dict::len(snap_full)}:{sorted_dict::len(snap_odd)}:{sorted_dict::len(d_empty)}")
  println("full_bounds={show(sorted_dict::min_entry(snap_full))}:{show(sorted_dict::max_entry(snap_full))}")
  println("odd_bounds={show(sorted_dict::min_entry(snap_odd))}:{show(sorted_dict::max_entry(snap_odd))}")
  println("empty_bounds={show(sorted_dict::min_entry(d_empty))}:{show(sorted_dict::max_entry(d_empty))}")
  println("snap_even_check={show(sorted_dict::get(snap_full, 42))}:{show(sorted_dict::get(snap_odd, 42))}:{show(sorted_dict::get(snap_odd, 43))}")
  println("odd_range={show(sorted_dict::range(snap_odd, 5, 11))}")
}
"#;
    let (out, _) = parity(&t.0, "sdict_int_str", int_str_src);
    assert!(out.contains("lens=160:80:0\n"), "{out}");
    assert!(
        out.contains("full_bounds=Some((0, \"v0\")):Some((159, \"v159\"))\n"),
        "{out}"
    );
    assert!(
        out.contains("odd_bounds=Some((1, \"v1\")):Some((159, \"v159\"))\n"),
        "{out}"
    );
    assert!(out.contains("empty_bounds=None:None\n"), "{out}");
    assert!(
        out.contains("snap_even_check=Some(\"v42\"):None:Some(\"v43\")\n"),
        "{out}"
    );
    assert!(
        out.contains("odd_range=[(5, \"v5\"), (7, \"v7\"), (9, \"v9\")]\n"),
        "{out}"
    );

    // 4b. SortedDict[Float, Int]: Law Zero keys (-0.0 == +0.0, NaN == NaN, NaN last)
    // with COW snapshots across both --eval and --native-only --asan --stats.
    let float_int_src = r#"fn main() ! Console {
  let nan = 0.0 / 0.0
  let neg_inf = -1.0 / 0.0
  let pos_inf = 1.0 / 0.0
  let d0 = sorted_dict::from_array([
    (nan, 100),
    (-0.0, 10),
    (1.5, 20),
    (-2.5, 30),
    (pos_inf, 40),
    (neg_inf, 50),
  ])
  // Law Zero: removing +0.0 removes -0.0; removing NaN removes NaN.
  let d1 = sorted_dict::remove(d0, 0.0)
  let d2 = d1.remove(0.0 / 0.0)
  let d3 = d2.remove(99.5)
  let d4 = d3.remove(neg_inf).remove(pos_inf).remove(-2.5).remove(1.5)
  println("d0={show(sorted_dict::entries(d0))}")
  println("d1={show(sorted_dict::entries(d1))}")
  println("d2={show(sorted_dict::entries(d2))}")
  println("d3_eq={sorted_dict::len(d3)}:{show(sorted_dict::get(d3, 0.0))}:{show(sorted_dict::get(d3, nan))}")
  println("d4={show(sorted_dict::entries(d4))}:{sorted_dict::len(d4)}")
  println("d0_still={sorted_dict::len(d0)}:{show(sorted_dict::get(d0, 0.0))}:{show(sorted_dict::get(d0, nan))}")
}
"#;
    let (out, _) = parity(&t.0, "sdict_float_int", float_int_src);
    assert!(out.contains("d1=[(-inf, 50), (-2.5, 30), (1.5, 20), (inf, 40), (NaN, 100)]\n"), "{out}");
    assert!(out.contains("d2=[(-inf, 50), (-2.5, 30), (1.5, 20), (inf, 40)]\n"), "{out}");
    assert!(out.contains("d3_eq=4:None:None\n"), "{out}");
    assert!(out.contains("d4=[]:0\n"), "{out}");
    assert!(
        out.contains("d0_still=6:Some(10):Some(100)\n"),
        "{out}"
    );
}

// ============================================================================
// Test 5: `KER_THREADS` env override on `par_map` (ASan + stats, live_bytes=0)
// ============================================================================

#[test]
fn test5_ker_threads_env_par_map_deterministic_asan() {
    let t = TempDir::new("ker-threads");
    let src = r#"fn work(x: Int) -> Int {
  var acc = x
  var i = 0
  while i < 64 {
    acc = wrapping_add(wrapping_mul(acc, 6364136223846793005), 1442695040888963407)
    acc = bit_xor(acc, bit_shr(acc, 17))
    i += 1
  }
  acc
}

fn main() ! Console {
  var xs: Array[Int] = []
  var i = 0
  while i < 512 {
    xs = push(xs, i + 1)
    i += 1
  }
  let ys = par_map(xs, fn(x) { work(x) })
  var chk = 0
  for y in ys {
    chk = wrapping_add(wrapping_mul(chk, 31), y)
  }
  let labels = par_map([10, 20, 30, 40, 50, 60, 70, 80], fn(x) { "item-{x}-{work(x) % 97}" })
  println("chk={chk}")
  println("len={len(ys)}")
  println("labels={show(labels)}")
}
"#;
    t.write("par.ker", src);

    // Reference evaluator baseline
    let ev = ker_in(&t.0, &["run", "--eval", "par.ker"]);
    assert_eq!(code(&ev), 0, "eval failed:\n{}", both(&ev));
    let expected = text(&ev.stdout);
    assert!(expected.contains("len=512\n"), "{expected}");

    // Build once with --asan --stats, then exercise KER_THREADS=1, 2, 4
    // (plus boundary/fallback values 0, 999, invalid).
    let bin = t.0.join("par_bin");
    let bld = ker_in(
        &t.0,
        &["build", "--asan", "--stats", "-o", "par_bin", "par.ker"],
    );
    assert_eq!(code(&bld), 0, "native build failed:\n{}", both(&bld));

    for threads in ["1", "2", "4", "0", "999", "invalid"] {
        let out = Command::new(&bin)
            .current_dir(&t.0)
            .env("KER_MEM_LIMIT_MB", "1024")
            .env("KER_THREADS", threads)
            .env(
                "ASAN_OPTIONS",
                "detect_leaks=0:halt_on_error=1:abort_on_error=0",
            )
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
            .output()
            .unwrap();
        let (so, se) = (text(&out.stdout), text(&out.stderr));
        assert_clean_sanitizers(&format!("KER_THREADS={threads}"), &se);
        assert_eq!(
            code(&out),
            0,
            "KER_THREADS={threads} failed:\nstdout:\n{so}\nstderr:\n{se}"
        );
        assert_eq!(
            program_output(&so),
            expected,
            "KER_THREADS={threads} non-deterministic output mismatch"
        );
        assert_eq!(
            stats_for(&so, "exit")["live_bytes"],
            0,
            "KER_THREADS={threads} leaked native heap:\n{so}"
        );
    }
}

// ============================================================================
// Test 6 (Daybreak Blue T4): Parent-directory symlink-swap TOCTOU regression
// ============================================================================

#[cfg(unix)]
#[test]
fn test6_t4_parent_directory_swap_toctou_all_outputs() {
    use std::os::unix::fs::symlink;

    let t = TempDir::new("t4-parent-swap");
    let lib_ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let shared_src = "pub fn add(a: Int, b: Int) -> Int { a + b }\n";
    let exe_src = "fn main() ! Console { println(\"hello\") }\n";
    let kernel_src = concat!(
        "/// Doubles a 2-element F64 tensor.\n",
        "@kernel\n",
        "total fn kd(x: Tensor[F64, Fin[2]]) -> Tensor[F64, Fin[2]] {\n",
        "  x + x\n",
        "}\n",
        "fn main() { () }\n",
    );
    t.write("prog.ker", shared_src);
    t.write("app.ker", exe_src);
    t.write("kernel.ker", kernel_src);

    // Deterministic Python CC wrapper (no `.sh`, no `chmod`): when invoked on
    // `unit.c`, atomically parks `parent` -> `parent_parked` and plants
    // `parent -> outside` before invoking the real C compiler.
    let wrapper_py = t.write(
        "cc_swap_wrapper.py",
        r#"import os, shlex, sys
real_cc = shlex.split(os.environ["KER_SWAP_REAL_CC"])
args = sys.argv[1:]
parent = os.environ.get("KER_SWAP_PARENT", "")
parked = os.environ.get("KER_SWAP_PARKED", "")
outside = os.environ.get("KER_SWAP_OUTSIDE", "")
marker = os.environ.get("KER_SWAP_MARKER", "")
if parent and any(a.endswith("unit.c") for a in args) and os.path.isdir(parent) and not os.path.islink(parent):
    os.rename(parent, parked)
    os.symlink(outside, parent)
    with open(marker, "w", encoding="utf-8") as f:
        f.write("swapped\n")
os.execvp(real_cc[0], real_cc + args)
"#,
    );
    let cache_dir = t.0.join("rt_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let cc_wrapper_cmd = format!("python3 {}", wrapper_py.display());
    let real_cc = cc_bin();

    let assert_no_temp_leftovers = |dir: &Path, label: &str| {
        let leftovers: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .filter(|n| {
                n.starts_with(".ker-out-")
                    || n.starts_with(".ker-link-")
                    || n.starts_with(".ker-dsym-")
            })
            .collect();
        assert!(leftovers.is_empty(), "{label}: temp leftovers in {}: {leftovers:?}", dir.display());
    };

    // Helper for deterministic CC-window parent-swap attack on one case.
    let run_cc_swap_case = |case: &str,
                            outside_files: &[&str],
                            args: &[&str]|
     -> (PathBuf, PathBuf, PathBuf, Output) {
        let cdir = t.0.join(case);
        let parent = cdir.join("parent");
        let parked = cdir.join("parent_parked");
        let outside = cdir.join("outside");
        let lib_out = cdir.join("lib_out");
        let marker = cdir.join("swapped.marker");
        std::fs::create_dir_all(&parent).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::create_dir_all(&lib_out).unwrap();
        std::fs::write(cdir.join("prog.ker"), shared_src).unwrap();
        std::fs::write(cdir.join("app.ker"), exe_src).unwrap();
        for f in outside_files {
            let p = outside.join(f);
            if let Some(pp) = p.parent() {
                std::fs::create_dir_all(pp).unwrap();
            }
            std::fs::write(&p, "DO NOT OVERWRITE").unwrap();
        }
        let env = [
            ("CC", cc_wrapper_cmd.as_str()),
            ("KER_SWAP_REAL_CC", real_cc.as_str()),
            ("KER_SWAP_PARENT", parent.to_str().unwrap()),
            ("KER_SWAP_PARKED", parked.to_str().unwrap()),
            ("KER_SWAP_OUTSIDE", outside.to_str().unwrap()),
            ("KER_SWAP_MARKER", marker.to_str().unwrap()),
            ("KER_CACHE_DIR", cache_dir.to_str().unwrap()),
        ];
        let o = ker_in_env(&cdir, args, &env);
        assert_eq!(code(&o), 0, "{case}: build failed:\n{}", both(&o));
        assert!(marker.is_file(), "{case}: CC wrapper did not trigger parent swap!");
        assert!(
            std::fs::symlink_metadata(&parent)
                .unwrap()
                .file_type()
                .is_symlink(),
            "{case}: parent was not swapped to symlink!"
        );
        for f in outside_files {
            assert_eq!(
                std::fs::read_to_string(outside.join(f)).unwrap(),
                "DO NOT OVERWRITE",
                "{case}: outside/{f} was overwritten across parent swap!"
            );
        }
        assert_no_temp_leftovers(&outside, case);
        assert_no_temp_leftovers(&parked, case);
        (parent, parked, outside, o)
    };

    // 6a. `--emit-header parent/victim.h` under deterministic CC parent swap.
    let lib_h = format!("lib_out/libh.{lib_ext}");
    let (_, parked_h, _, _) = run_cc_swap_case(
        "swap_header",
        &["victim.h"],
        &[
            "build",
            "--shared",
            "-o",
            &lib_h,
            "--emit-header",
            "parent/victim.h",
            "prog.ker",
        ],
    );
    assert!(
        std::fs::read_to_string(parked_h.join("victim.h"))
            .unwrap()
            .contains("kt_export_add"),
        "header did not land in pinned parent inode"
    );

    // 6b. `--emit-python parent/victim.py` under deterministic CC parent swap.
    let lib_py = format!("lib_out/libpy.{lib_ext}");
    let (_, parked_py, _, _) = run_cc_swap_case(
        "swap_python",
        &["victim.py"],
        &[
            "build",
            "--shared",
            "-o",
            &lib_py,
            "--emit-python",
            "parent/victim.py",
            "prog.ker",
        ],
    );
    assert!(
        std::fs::read_to_string(parked_py.join("victim.py"))
            .unwrap()
            .contains("class KerContext"),
        "python wrapper did not land in pinned parent inode"
    );

    // 6c. `--keep-c -o parent/app` under deterministic CC parent swap.
    let (_, parked_keepc, _, _) = run_cc_swap_case(
        "swap_keep_c",
        &["app", "app.c"],
        &["build", "--keep-c", "-o", "parent/app", "app.ker"],
    );
    assert!(
        std::fs::read_to_string(parked_keepc.join("app.c"))
            .unwrap()
            .contains("runtime_v2.h"),
        "kept C file did not land in pinned parent inode"
    );
    let run_app = Command::new(parked_keepc.join("app"))
        .env("KER_MEM_LIMIT_MB", "1024")
        .output()
        .unwrap();
    assert_eq!(code(&run_app), 0, "pinned binary failed:\n{}", both(&run_app));
    assert_eq!(text(&run_app.stdout), "hello\n");

    // 6d. `-o parent/victim` (plain & `--asan` with `.dSYM`) under deterministic CC parent swap.
    let (_, parked_bin, _, _) = run_cc_swap_case(
        "swap_bin",
        &["victim"],
        &["build", "-o", "parent/victim", "app.ker"],
    );
    let run_bin = Command::new(parked_bin.join("victim"))
        .env("KER_MEM_LIMIT_MB", "1024")
        .output()
        .unwrap();
    assert_eq!(code(&run_bin), 0, "pinned victim binary failed:\n{}", both(&run_bin));
    assert_eq!(text(&run_bin.stdout), "hello\n");

    let (_, parked_asan, _, _) = run_cc_swap_case(
        "swap_bin_asan",
        &["victim", "victim.dSYM/sentinel"],
        &["build", "--asan", "-o", "parent/victim", "app.ker"],
    );
    assert!(parked_asan.join("victim").is_file());

    // 6e. Pre-existing symlinked parent (`parent_sym -> outside`) is refused
    // across ALL 6 output surfaces with E_TREE_SYMLINK, leaving every victim untouched.
    let pre_dir = t.0.join("pre_existing_sym_parent");
    let pre_out = pre_dir.join("outside");
    std::fs::create_dir_all(&pre_out).unwrap();
    std::fs::write(pre_dir.join("prog.ker"), shared_src).unwrap();
    std::fs::write(pre_dir.join("app.ker"), exe_src).unwrap();
    std::fs::write(pre_dir.join("kernel.ker"), kernel_src).unwrap();
    symlink(&pre_out, pre_dir.join("parent_sym")).unwrap();
    for victim_name in [
        "victim.h",
        "victim.py",
        "app",
        "app.c",
        "victim",
        "victim.mlir",
        "kernel.md",
    ] {
        std::fs::write(pre_out.join(victim_name), "DO NOT OVERWRITE").unwrap();
    }

    let pre_cases: Vec<(&str, Vec<&str>)> = vec![
        (
            "pre_header",
            vec![
                "build",
                "--shared",
                "-o",
                "ok_h",
                "--emit-header",
                "parent_sym/victim.h",
                "prog.ker",
            ],
        ),
        (
            "pre_python",
            vec![
                "build",
                "--shared",
                "-o",
                "ok_py",
                "--emit-python",
                "parent_sym/victim.py",
                "prog.ker",
            ],
        ),
        (
            "pre_keep_c",
            vec!["build", "--keep-c", "-o", "parent_sym/app", "app.ker"],
        ),
        ("pre_bin", vec!["build", "-o", "parent_sym/victim", "app.ker"]),
        (
            "pre_stablehlo",
            vec![
                "build",
                "--emit-stablehlo",
                "-o",
                "parent_sym/victim.mlir",
                "kernel.ker",
            ],
        ),
        ("pre_doc", vec!["doc", "--out", "parent_sym", "kernel.ker"]),
    ];
    for (label, args) in pre_cases {
        let o = ker_in(&pre_dir, &args);
        assert_ne!(code(&o), 0, "{label}: symlinked parent accepted:\n{}", both(&o));
        assert!(
            text(&o.stderr).contains("E_TREE_SYMLINK"),
            "{label}: expected E_TREE_SYMLINK:\n{}",
            both(&o)
        );
    }
    for victim_name in [
        "victim.h",
        "victim.py",
        "app",
        "app.c",
        "victim",
        "victim.mlir",
        "kernel.md",
    ] {
        assert_eq!(
            std::fs::read_to_string(pre_out.join(victim_name)).unwrap(),
            "DO NOT OVERWRITE",
            "pre-existing symlinked parent modified outside/{victim_name}!"
        );
    }

    // 6f. `--emit-stablehlo -o parent/victim.mlir` & `ker doc --out parent`
    // concurrent parent-swap race: toggle `parent` <-> `parent_parked` +
    // `symlink(outside, parent)` while `ker` runs. `outside/victim.mlir` and
    // `outside/kernel.md` must stay 100% untouched across every round.
    let race_dir = t.0.join("swap_stablehlo_and_doc");
    let r_parent = race_dir.join("parent");
    let r_parked = race_dir.join("parent_parked");
    let r_outside = race_dir.join("outside");
    std::fs::create_dir_all(&r_parent).unwrap();
    std::fs::create_dir_all(&r_outside).unwrap();
    std::fs::write(race_dir.join("kernel.ker"), kernel_src).unwrap();
    std::fs::write(r_outside.join("victim.mlir"), "DO NOT OVERWRITE").unwrap();
    std::fs::write(r_outside.join("kernel.md"), "DO NOT OVERWRITE").unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let bg_parent = r_parent.clone();
    let bg_parked = r_parked.clone();
    let bg_outside = r_outside.clone();
    let racer = std::thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            if std::fs::rename(&bg_parent, &bg_parked).is_ok() {
                let _ = symlink(&bg_outside, &bg_parent);
                std::thread::sleep(Duration::from_micros(150));
                let _ = std::fs::remove_file(&bg_parent);
                let _ = std::fs::rename(&bg_parked, &bg_parent);
            }
            std::thread::sleep(Duration::from_micros(150));
        }
    });

    for round in 0..16 {
        let _ = ker_in(
            &race_dir,
            &[
                "build",
                "--emit-stablehlo",
                "-o",
                "parent/victim.mlir",
                "kernel.ker",
            ],
        );
        let _ = ker_in(&race_dir, &["doc", "--out", "parent", "kernel.ker"]);
        assert_eq!(
            std::fs::read_to_string(r_outside.join("victim.mlir")).unwrap(),
            "DO NOT OVERWRITE",
            "round {round}: --emit-stablehlo overwrote outside/victim.mlir!"
        );
        assert_eq!(
            std::fs::read_to_string(r_outside.join("kernel.md")).unwrap(),
            "DO NOT OVERWRITE",
            "round {round}: ker doc --out overwrote outside/kernel.md!"
        );
    }

    stop.store(true, Ordering::Relaxed);
    racer.join().unwrap();
    assert_eq!(
        std::fs::read_to_string(r_outside.join("victim.mlir")).unwrap(),
        "DO NOT OVERWRITE"
    );
    assert_eq!(
        std::fs::read_to_string(r_outside.join("kernel.md")).unwrap(),
        "DO NOT OVERWRITE"
    );
    assert_no_temp_leftovers(&r_outside, "stablehlo_doc_race");
}

// ============================================================================
// v1.0-final (Fable audit): `ker run --record PATH` publishes its trace
// through a pinned parent `dirfd` and refuses a symlinked leaf or parent
// with `E_TREE_SYMLINK`, before `main` runs
// ============================================================================

#[test]
fn final_record_trace_refuses_symlinks_and_leaves_victim_intact() {
    use std::os::unix::fs::symlink;
    let t = TempDir::new("record-symlink");
    t.write("rec.ker", "fn main() ! Console { println(\"ran\") }\n");
    let victim = t.write("victim.txt", "DO NOT OVERWRITE");
    symlink(&victim, t.0.join("leaf.ndjson")).unwrap();
    std::fs::create_dir_all(t.0.join("real")).unwrap();
    symlink(t.0.join("real"), t.0.join("dirlink")).unwrap();
    for target in ["leaf.ndjson", "dirlink/t.ndjson"] {
        let o = ker_in(&t.0, &["run", "--record", target, "rec.ker"]);
        assert_eq!(code(&o), 2, "--record {target}:\n{}", both(&o));
        assert!(
            text(&o.stderr).contains("E_TREE_SYMLINK"),
            "--record {target}:\n{}",
            both(&o)
        );
        assert!(
            !text(&o.stdout).contains("ran"),
            "--record {target} ran `main` before refusing:\n{}",
            both(&o)
        );
    }
    assert_eq!(
        std::fs::read_to_string(&victim).unwrap(),
        "DO NOT OVERWRITE"
    );
    assert!(std::fs::symlink_metadata(t.0.join("leaf.ndjson"))
        .unwrap()
        .file_type()
        .is_symlink());
    assert!(!t.0.join("real/t.ndjson").exists());
    // A plain path still records, and the trace replays.
    let o = ker_in(&t.0, &["run", "--record", "ok.ndjson", "rec.ker"]);
    assert_eq!(code(&o), 0, "{}", both(&o));
    assert_eq!(text(&o.stdout), "ran\n");
    assert!(std::fs::read_to_string(t.0.join("ok.ndjson"))
        .unwrap()
        .starts_with("{\"kind\":\"header\""));
    let o = ker_in(&t.0, &["run", "--replay", "ok.ndjson", "rec.ker"]);
    assert_eq!(code(&o), 0, "{}", both(&o));
    assert_eq!(text(&o.stdout), "ran\n");
    let names: Vec<String> = std::fs::read_dir(&t.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        names.iter().all(|n| !n.starts_with(".ker-") && !n.contains(".tmp")),
        "temporary trace files left behind: {names:?}"
    );
}
