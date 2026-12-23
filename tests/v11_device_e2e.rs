//! v1.1 Wave 11-2A: End-to-End Live Metal GPU & OpenXLA PJRT Conformance Suite.
//!
//! Builds the real C11 / Objective-C++ accelerator plugins via
//! `python3 plugins/build_plugins.py --out <tmpdir>`, generates SHA-256-pinned
//! `ker.caps` files, and compiles & runs real `.ker` programs via
//! `ker run --native-only --asan --stats` against `ker run --eval`:
//!   1. Live Apple Silicon Metal / MPSGraph GPU (`#[cfg(target_os = "macos")]`):
//!      - F32 & F16 MLP forward + `ad::value_and_grad` 50-step training loops
//!      - F32 CNN (`conv2d` + `ad::grad`) & Transformer attention (`gather` +
//!        `matmul` + `softmax` + `layernorm` + `ad::grad`)
//!      - Out-of-bounds `gather` (`-1`, `dim`, `2^32 + 1 = 4294967297`) trapping
//!        with exit 3 (`bounds: tensor index`) before any subsequent `println`
//!      - F64 kernel & upload throwing `DeviceError::DtypeUnsupported` identically
//!        on `--eval` and `--native-only`
//!      - Loader security: tampered byte (`E_DEVICE_PLUGIN_DIGEST_MISMATCH`),
//!        symlinked plugin (`E_DEVICE_PLUGIN_SYMLINK`), group/world-writable
//!        plugin (`E_DEVICE_PLUGIN_MUTABLE`), and unpinned device
//!        (`E_DEVICE_PLUGIN_UNPINNED`)
//!   2. Real OpenXLA PJRT C-API v0 (`pjrt_ref`, macOS + Linux):
//!      - F64, F32, and F16 MLP forward + `ad::value_and_grad` 20-step training loops
//!      - Out-of-bounds `gather` (`-1`, `dim`, `4294967297`) trapping exit 3
//!   3. Zero-bloat non-`Device` binary linkage gate (`nm` / `nm -u`).

use std::collections::BTreeMap;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use ker::json::Json;

const KER: &str = env!("CARGO_BIN_EXE_ker");

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Temp(PathBuf);
impl Temp {
    fn new(tag: &str) -> Self {
        let base = std::env::temp_dir()
            .canonicalize()
            .unwrap_or_else(|_| std::env::temp_dir());
        let p = base.join(format!(
            "ker-v11-e2e-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).unwrap();
        // Ensure the temp dir itself is owner-only writable (0700) so rt_device's
        // directory walk never rejects it regardless of process umask.
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o700)).unwrap();
        Self(p.canonicalize().unwrap())
    }

    fn file(&self, name: &str, text: &str) -> PathBuf {
        let p = self.0.join(name);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, text).unwrap();
        p
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn dylib_ext() -> &'static str {
    if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    }
}

struct BuiltPlugins {
    dir: PathBuf,
}

fn built_plugins() -> &'static BuiltPlugins {
    static BUILT: OnceLock<BuiltPlugins> = OnceLock::new();
    BUILT.get_or_init(|| {
        let out_dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("v11-e2e-plugins-{}", std::process::id()));
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::set_permissions(&out_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let script = repo_root().join("plugins/build_plugins.py");
        let o = Command::new("python3")
            .arg(&script)
            .arg("--out")
            .arg(&out_dir)
            .output()
            .expect("spawn python3 plugins/build_plugins.py");
        assert!(
            o.status.success(),
            "plugins/build_plugins.py failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        BuiltPlugins {
            dir: out_dir.canonicalize().unwrap(),
        }
    })
}

fn sha256_path(path: &Path) -> String {
    let bytes = std::fs::read(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", path.display(), e));
    ker::sha256::sha256_hex(&bytes)
}

fn copy_owned_0644(src: &Path, dst: &Path) -> PathBuf {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).unwrap();
        std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    std::fs::copy(src, dst)
        .unwrap_or_else(|e| panic!("copy {} -> {}: {}", src.display(), dst.display(), e));
    std::fs::set_permissions(dst, std::fs::Permissions::from_mode(0o644)).unwrap();
    dst.canonicalize().unwrap()
}

#[cfg(target_os = "macos")]
fn stage_metal_caps(t: &Temp) -> (PathBuf, PathBuf) {
    let bp = built_plugins();
    let plugin = copy_owned_0644(
        &bp.dir.join("libker_metal.dylib"),
        &t.path("plugins/libker_metal.dylib"),
    );
    let manifest = copy_owned_0644(
        &repo_root().join("plugins/ker_metal/ker_metal.accel.toml"),
        &t.path("plugins/ker_metal.accel.toml"),
    );
    let caps = format!(
        "[device.metal]\n\
         plugin = \"{}\"\n\
         digest = \"sha256:{}\"\n\
         manifest = \"{}\"\n\
         manifest_digest = \"sha256:{}\"\n\
         abi = 1\n\
         target = \"metal:0\"\n",
        plugin.display(),
        sha256_path(&plugin),
        manifest.display(),
        sha256_path(&manifest),
    );
    t.file("ker.caps", &caps);
    (plugin, manifest)
}

fn stage_pjrt_ref_caps(t: &Temp) -> (PathBuf, PathBuf, PathBuf) {
    let bp = built_plugins();
    let ext = dylib_ext();
    let plugin = copy_owned_0644(
        &bp.dir.join(format!("libker_pjrt.{ext}")),
        &t.path(&format!("plugins/libker_pjrt.{ext}")),
    );
    let provider = copy_owned_0644(
        &bp.dir.join(format!("libker_pjrt_cpu_ref.{ext}")),
        &t.path(&format!("plugins/libker_pjrt_cpu_ref.{ext}")),
    );
    let manifest = copy_owned_0644(
        &repo_root().join("plugins/ker_pjrt/ker_pjrt_cpu_ref.accel.toml"),
        &t.path("plugins/ker_pjrt_cpu_ref.accel.toml"),
    );
    let caps = format!(
        "[device.pjrt_ref]\n\
         plugin = \"{}\"\n\
         digest = \"sha256:{}\"\n\
         manifest = \"{}\"\n\
         manifest_digest = \"sha256:{}\"\n\
         provider = \"{}\"\n\
         provider_digest = \"sha256:{}\"\n\
         abi = 1\n\
         target = \"pjrt:cpu_ref\"\n",
        plugin.display(),
        sha256_path(&plugin),
        manifest.display(),
        sha256_path(&manifest),
        provider.display(),
        sha256_path(&provider),
    );
    t.file("ker.caps", &caps);
    (plugin, provider, manifest)
}

fn ker_cmd(args: &[&str], dir: &Path) -> Output {
    Command::new(KER)
        .args(args)
        .current_dir(dir)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("KER_CACHE_DIR", std::env::temp_dir().join("ker-v11-e2e-cache"))
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .env_remove("KER_TARGET_DIR")
        .output()
        .unwrap_or_else(|e| panic!("spawn ker {args:?}: {e}"))
}

fn text(o: &Output) -> (String, String) {
    (
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

fn assert_no_sanitizer(label: &str, stderr: &str) {
    for bad in [
        "AddressSanitizer",
        "UndefinedBehaviorSanitizer",
        "LeakSanitizer",
        "runtime error:",
        "SUMMARY: AddressSanitizer",
        "SUMMARY: UndefinedBehaviorSanitizer",
    ] {
        assert!(!stderr.contains(bad), "{label}: sanitizer report ({bad}):\n{stderr}");
    }
}

#[derive(Debug)]
struct ExitStats {
    live_bytes: i64,
    device_live_bytes: i64,
    device_donations: i64,
    #[allow(dead_code)]
    device_donation_misses: i64,
}

fn parse_exit_stats(stdout: &str) -> (String, ExitStats) {
    let mut clean = String::new();
    let mut exit_line = None;
    for line in stdout.lines() {
        if line.starts_with("STATS ") {
            if line.starts_with("STATS label=exit ") {
                exit_line = Some(line);
            }
        } else {
            clean.push_str(line);
            clean.push('\n');
        }
    }
    let line = exit_line
        .unwrap_or_else(|| panic!("missing `STATS label=exit ` line in stdout:\n{stdout}"));
    let get = |key: &str| -> i64 {
        line.split_whitespace()
            .find_map(|kv| kv.strip_prefix(key))
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("missing `{key}` in stats line: {line}"))
    };
    let stats = ExitStats {
        live_bytes: get("live_bytes="),
        device_live_bytes: get("device_live_bytes="),
        device_donations: get("device_donations="),
        device_donation_misses: get("device_donation_misses="),
    };
    (clean, stats)
}

fn run_eval_and_native_asan(label: &str, dir: &Path, file: &str) -> (String, String, ExitStats) {
    let ev = ker_cmd(&["run", "--eval", file], dir);
    let (ev_out, ev_err) = text(&ev);
    assert!(
        ev.status.success(),
        "{label}: `ker run --eval` failed ({:?}):\nstdout:\n{ev_out}\nstderr:\n{ev_err}",
        ev.status.code()
    );

    let nat = ker_cmd(&["run", "--native-only", "--asan", "--stats", file], dir);
    let (nat_raw, nat_err) = text(&nat);
    assert_no_sanitizer(label, &nat_err);
    assert!(
        nat.status.success(),
        "{label}: `ker run --native-only --asan --stats` failed ({:?}):\nstdout:\n{nat_raw}\nstderr:\n{nat_err}",
        nat.status.code()
    );

    let (nat_out, stats) = parse_exit_stats(&nat_raw);
    assert_eq!(
        stats.live_bytes, 0,
        "{label}: host heap leak (live_bytes={})",
        stats.live_bytes
    );
    assert_eq!(
        stats.device_live_bytes, 0,
        "{label}: device memory leak (device_live_bytes={})",
        stats.device_live_bytes
    );
    (ev_out, nat_out, stats)
}

/// Extract all floating-point numbers from a line (handles `tensor([...])` and `key=val`).
fn extract_floats(s: &str) -> Vec<f64> {
    let mut nums = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        let starts_num = c.is_ascii_digit()
            || ((c == '-' || c == '+')
                && i + 1 < bytes.len()
                && (bytes[i + 1] as char).is_ascii_digit());
        if starts_num {
            let start = i;
            i += 1;
            while i < bytes.len() {
                let ch = bytes[i] as char;
                if ch.is_ascii_digit() || ch == '.' {
                    i += 1;
                } else if (ch == 'e' || ch == 'E') && i + 1 < bytes.len() {
                    i += 1;
                    if (bytes[i] as char) == '+' || (bytes[i] as char) == '-' {
                        i += 1;
                    }
                } else {
                    break;
                }
            }
            if let Ok(v) = s[start..i].parse::<f64>() {
                nums.push(v);
            }
        } else {
            i += 1;
        }
    }
    nums
}

fn assert_lines_close(label: &str, eval_out: &str, native_out: &str, tol: f64) {
    let el: Vec<&str> = eval_out.lines().collect();
    let nl: Vec<&str> = native_out.lines().collect();
    assert_eq!(
        el.len(),
        nl.len(),
        "{label}: line count mismatch\n--- eval ---\n{eval_out}\n--- native ---\n{native_out}"
    );
    for (idx, (a, b)) in el.iter().zip(nl.iter()).enumerate() {
        if a == b {
            continue;
        }
        let na = extract_floats(a);
        let nb = extract_floats(b);
        assert!(
            !na.is_empty() && na.len() == nb.len(),
            "{label} line {}: non-numeric mismatch:\n  eval:   {a}\n  native: {b}",
            idx + 1
        );
        for (j, (x, y)) in na.iter().zip(nb.iter()).enumerate() {
            let diff = (x - y).abs();
            let scale = x.abs().max(y.abs()).max(1.0);
            assert!(
                diff <= tol * scale,
                "{label} line {} num {}: eval={x} native={y} diff={diff} > tol={tol} (scale={scale})\n  eval:   {a}\n  native: {b}",
                idx + 1,
                j
            );
        }
    }
}

fn parse_key_f64(out: &str, key: &str) -> f64 {
    let line = out
        .lines()
        .find(|l| l.starts_with(key))
        .unwrap_or_else(|| panic!("missing `{key}` in:\n{out}"));
    line[key.len()..]
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("failed to parse `{line}`: {e}"))
}

/// Build an MLP forward + `ad::value_and_grad` training-loop program for any
/// `(device_name, dtype, cast, steps)`.
fn mlp_training_program(device: &str, dtype: &str, cast: &str, steps: usize) -> String {
    format!(
        r#"@kernel
total fn mlp_fwd(
  w1: Tensor[{dtype}, (Fin[4], Fin[6])],
  b1: Tensor[{dtype}, Fin[6]],
  w2: Tensor[{dtype}, (Fin[6], Fin[2])],
  b2: Tensor[{dtype}, Fin[2]],
  x: Tensor[{dtype}, (Fin[4], Fin[4])],
) -> Tensor[{dtype}, (Fin[4], Fin[2])] {{
  let b1_b: Tensor[{dtype}, (Fin[4], Fin[6])] = tensor::broadcast(b1)
  let h = tensor::relu(x @ w1 + b1_b)
  let b2_b: Tensor[{dtype}, (Fin[4], Fin[2])] = tensor::broadcast(b2)
  h @ w2 + b2_b
}}

total fn mlp_loss(
  p: (
    Tensor[{dtype}, (Fin[4], Fin[6])],
    Tensor[{dtype}, Fin[6]],
    Tensor[{dtype}, (Fin[6], Fin[2])],
    Tensor[{dtype}, Fin[2]],
  ),
) -> {dtype} {{
  let (w1, b1, w2, b2) = p
  let xf: Tensor[Float, (Fin[4], Fin[4])] = tensor::from_array([
    0.5, -0.25, 0.75, 0.1,
    -0.4, 0.8, -0.2, 0.3,
    0.2, 0.6, -0.5, 0.4,
    -0.7, -0.1, 0.9, -0.3,
  ])
  let tf: Tensor[Float, (Fin[4], Fin[2])] = tensor::from_array([
    1.0, -0.5,
    -0.5, 1.0,
    0.75, 0.25,
    -0.25, 0.5,
  ])
  let x: Tensor[{dtype}, (Fin[4], Fin[4])] = tensor::{cast}(xf)
  let target: Tensor[{dtype}, (Fin[4], Fin[2])] = tensor::{cast}(tf)
  let pred = mlp_fwd(w1, b1, w2, b2, x)
  let diff = pred - target
  let invf: Tensor[Float, (Fin[4], Fin[2])] = tensor::full(0.125)
  let inv: Tensor[{dtype}, (Fin[4], Fin[2])] = tensor::{cast}(invf)
  tensor::reduce_sum(diff * diff * inv)
}}

@kernel
total fn sgd_step(
  w1: Tensor[{dtype}, (Fin[4], Fin[6])],
  b1: Tensor[{dtype}, Fin[6]],
  w2: Tensor[{dtype}, (Fin[6], Fin[2])],
  b2: Tensor[{dtype}, Fin[2]],
  gw1: Tensor[{dtype}, (Fin[4], Fin[6])],
  gb1: Tensor[{dtype}, Fin[6]],
  gw2: Tensor[{dtype}, (Fin[6], Fin[2])],
  gb2: Tensor[{dtype}, Fin[2]],
) -> (
  Tensor[{dtype}, (Fin[4], Fin[6])],
  Tensor[{dtype}, Fin[6]],
  Tensor[{dtype}, (Fin[6], Fin[2])],
  Tensor[{dtype}, Fin[2]],
) {{
  let lr1: Tensor[{dtype}, (Fin[4], Fin[6])] = tensor::{cast}(tensor::full(0.05))
  let lrb1: Tensor[{dtype}, Fin[6]] = tensor::{cast}(tensor::full(0.05))
  let lr2: Tensor[{dtype}, (Fin[6], Fin[2])] = tensor::{cast}(tensor::full(0.05))
  let lrb2: Tensor[{dtype}, Fin[2]] = tensor::{cast}(tensor::full(0.05))
  (w1 - lr1 * gw1, b1 - lrb1 * gb1, w2 - lr2 * gw2, b2 - lrb2 * gb2)
}}

fn train() -> Unit ! {{Console, DeviceOpen, Throw[DeviceError]}} {{
  let w1f: Tensor[Float, (Fin[4], Fin[6])] = tensor::from_array([
    0.10, -0.20, 0.15, -0.05, 0.25, -0.15,
    -0.12, 0.18, -0.22, 0.08, -0.10, 0.20,
    0.05, 0.14, -0.08, 0.19, -0.16, 0.11,
    -0.18, -0.07, 0.21, -0.13, 0.09, 0.04,
  ])
  let b1f: Tensor[Float, Fin[6]] = tensor::from_array([0.02, -0.01, 0.03, -0.02, 0.01, 0.0])
  let w2f: Tensor[Float, (Fin[6], Fin[2])] = tensor::from_array([
    0.15, -0.10,
    -0.20, 0.12,
    0.08, 0.18,
    -0.14, 0.09,
    0.11, -0.16,
    0.06, 0.13,
  ])
  let b2f: Tensor[Float, Fin[2]] = tensor::from_array([0.01, -0.01])
  let xf: Tensor[Float, (Fin[4], Fin[4])] = tensor::from_array([
    0.5, -0.25, 0.75, 0.1,
    -0.4, 0.8, -0.2, 0.3,
    0.2, 0.6, -0.5, 0.4,
    -0.7, -0.1, 0.9, -0.3,
  ])
  with dev <- device::open("{device}")
  println("INFO={{device::info(dev)}}")
  let k_fwd = device::compile(dev, mlp_fwd)
  let k_vg = device::compile(dev, ad::value_and_grad(mlp_loss))
  let k_upd = device::compile(dev, sgd_step)

  var w1 = device::to_device(dev, tensor::{cast}(w1f))
  var b1 = device::to_device(dev, tensor::{cast}(b1f))
  var w2 = device::to_device(dev, tensor::{cast}(w2f))
  var b2 = device::to_device(dev, tensor::{cast}(b2f))
  let x = device::to_device(dev, tensor::{cast}(xf))

  let y0 = device::to_host(dev, k_fwd(w1, b1, w2, b2, x))
  println("FWD0={{show(tensor::cast_f64(y0))}}")

  let (lv0_d, _) = k_vg((w1, b1, w2, b2))
  let lv0 = tensor::reduce_sum(tensor::cast_f64(device::to_host(dev, lv0_d)))
  println("LOSS0={{show(lv0)}}")

  var last_lv = lv0
  for i in range(0, {steps}) {{
    let (lv_d, (gw1, gb1, gw2, gb2)) = k_vg((w1, b1, w2, b2))
    let (nw1, nb1, nw2, nb2) = k_upd(
      device::donate(w1),
      device::donate(b1),
      device::donate(w2),
      device::donate(b2),
      gw1,
      gb1,
      gw2,
      gb2,
    )
    w1 = nw1
    b1 = nb1
    w2 = nw2
    b2 = nb2
    if i == {last_idx} {{
      last_lv = tensor::reduce_sum(tensor::cast_f64(device::to_host(dev, lv_d)))
    }}
  }}

  let y1 = device::to_host(dev, k_fwd(w1, b1, w2, b2, x))
  device::sync(dev)
  println("LOSS_END={{show(last_lv)}}")
  println("FWD1={{show(tensor::cast_f64(y1))}}")
  println("W2={{show(tensor::cast_f64(device::to_host(dev, w2)))}}")
}}

fn main() -> Unit ! {{Console, DeviceOpen}} {{
  handle {{
    train()
  }} {{
    throw(e) => println("ERROR: {{show(e)}}"),
  }}
}}
"#,
        last_idx = steps - 1
    )
}

fn oob_gather_program(device: &str, bad_idx: i64) -> String {
    format!(
        r#"@kernel
total fn embed(
  table: Tensor[F32, (Fin[4], Fin[2])],
  ix: Tensor[Int, Fin[3]],
) -> Tensor[F32, (Fin[3], Fin[2])] {{
  tensor::gather(table, ix)
}}

fn run_one(i: Int) -> Tensor[F32, (Fin[3], Fin[2])] ! {{Console, DeviceOpen, Throw[DeviceError]}} {{
  let tf: Tensor[Float, (Fin[4], Fin[2])] = tensor::from_array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
  let ix: Tensor[Int, Fin[3]] = tensor::from_array([0, i, 3])
  with dev <- device::open("{device}")
  let k = device::compile(dev, embed)
  let out = k(device::to_device(dev, tensor::cast_f32(tf)), device::to_device(dev, ix))
  println("AFTER")
  device::to_host(dev, out)
}}

fn main() -> Unit ! {{Console, DeviceOpen}} {{
  handle {{
    println("BEFORE")
    println(show(run_one(2)))
    println(show(run_one({bad_idx})))
    println("AFTER_MAIN")
  }} {{
    throw(e) => println("ERROR: {{show(e)}}"),
  }}
}}
"#
    )
}

fn verify_oob_gather(label: &str, dir: &Path, device: &str) {
    for bad_idx in [-1_i64, 4_i64, 4294967297_i64] {
        let fname = format!("oob_{}.ker", bad_idx);
        let src = oob_gather_program(device, bad_idx);
        std::fs::write(dir.join(&fname), &src).unwrap();

        let ev = ker_cmd(&["run", "--eval", &fname], dir);
        let (ev_out, ev_err) = text(&ev);
        assert_eq!(
            ev.status.code(),
            Some(3),
            "{label} (idx={bad_idx}): --eval expected exit 3, got {:?}\nstdout:\n{ev_out}\nstderr:\n{ev_err}",
            ev.status.code()
        );
        assert!(
            ev_err.contains("bounds: tensor index"),
            "{label} (idx={bad_idx}): --eval stderr missing bounds message:\n{ev_err}"
        );

        let nat = ker_cmd(&["run", "--native-only", "--asan", "--stats", &fname], dir);
        let (nat_raw, nat_err) = text(&nat);
        assert_no_sanitizer(&format!("{label}(idx={bad_idx})"), &nat_err);
        assert_eq!(
            nat.status.code(),
            Some(3),
            "{label} (idx={bad_idx}): --native-only expected exit 3, got {:?}\nstdout:\n{nat_raw}\nstderr:\n{nat_err}",
            nat.status.code()
        );
        assert!(
            nat_err.contains("bounds: tensor index"),
            "{label} (idx={bad_idx}): --native-only stderr missing bounds message:\n{nat_err}"
        );
        let (nat_out, stats) = parse_exit_stats(&nat_raw);
        assert_eq!(stats.live_bytes, 0, "{label} (idx={bad_idx}): leaked host bytes on trap");
        assert_eq!(stats.device_live_bytes, 0, "{label} (idx={bad_idx}): leaked device bytes on trap");
        // The first (in-bounds) run prints AFTER once; the second (OOB) run MUST trap
        // before its println("AFTER") and before println("AFTER_MAIN").
        assert_eq!(
            nat_out.matches("AFTER").count(),
            1,
            "{label} (idx={bad_idx}): OOB run printed AFTER!\nstdout:\n{nat_out}"
        );
        assert!(
            !nat_out.contains("AFTER_MAIN"),
            "{label} (idx={bad_idx}): printed AFTER_MAIN!\nstdout:\n{nat_out}"
        );
        assert_eq!(
            nat_out, ev_out,
            "{label} (idx={bad_idx}): native stdout not byte-identical to --eval"
        );
    }
}

// ===========================================================================
// 1. Live Apple Silicon Metal / MPSGraph GPU (macOS only)
// ===========================================================================

#[cfg(target_os = "macos")]
#[test]
fn metal_f32_mlp_forward_and_50_step_training_loop() {
    let t = Temp::new("metal-mlp-f32");
    stage_metal_caps(&t);
    t.file("mlp_f32.ker", &mlp_training_program("metal", "F32", "cast_f32", 50));

    let (ev_out, nat_out, stats) = run_eval_and_native_asan("metal-mlp-f32", &t.0, "mlp_f32.ker");
    assert!(!nat_out.contains("ERROR:"), "{nat_out}");
    assert!(
        nat_out.contains("INFO=ker-metal-mpsgraph-v1;dtypes=f32,f16,bf16,i64,i32,i1;numerics=fast-v1;acc_f16=f32;acc_bf16=f32"),
        "unexpected Metal device::info:\n{nat_out}"
    );
    assert!(
        stats.device_donations >= 49,
        "expected device_donations >= 49, got {:?}",
        stats
    );
    let loss0 = parse_key_f64(&nat_out, "LOSS0=");
    let loss_end = parse_key_f64(&nat_out, "LOSS_END=");
    assert!(
        loss_end < loss0,
        "expected Metal F32 training loss to decrease: {loss0} -> {loss_end}"
    );
    assert_lines_close("metal-mlp-f32", &ev_out, &nat_out, 1e-4);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_f16_mlp_forward_and_50_step_training_loop() {
    let t = Temp::new("metal-mlp-f16");
    stage_metal_caps(&t);
    t.file("mlp_f16.ker", &mlp_training_program("metal", "F16", "cast_f16", 50));

    let (ev_out, nat_out, stats) = run_eval_and_native_asan("metal-mlp-f16", &t.0, "mlp_f16.ker");
    assert!(!nat_out.contains("ERROR:"), "{nat_out}");
    assert!(
        stats.device_donations >= 49,
        "expected device_donations >= 49, got {:?}",
        stats
    );
    let loss0 = parse_key_f64(&nat_out, "LOSS0=");
    let loss_end = parse_key_f64(&nat_out, "LOSS_END=");
    assert!(
        loss_end < loss0,
        "expected Metal F16 training loss to decrease: {loss0} -> {loss_end}"
    );
    assert_lines_close("metal-mlp-f16", &ev_out, &nat_out, 5e-3);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_f32_cnn_and_transformer_attention_match_eval() {
    let t = Temp::new("metal-cnn-attn");
    stage_metal_caps(&t);
    let src = r#"total fn cnn_loss(w: Tensor[F32, (Fin[2], Fin[1], Fin[2], Fin[2])]) -> F32 {
  let xf: Tensor[Float, (Fin[1], Fin[1], Fin[4], Fin[4])] = tensor::from_array([
    0.5, -0.25, 1.0, 0.75,
    0.1, -0.6, 0.2, 0.3,
    -0.4, 0.9, 0.05, -0.15,
    0.6, -0.7, 0.35, 0.45,
  ])
  let x: Tensor[F32, (Fin[1], Fin[1], Fin[4], Fin[4])] = tensor::cast_f32(xf)
  let y: Tensor[F32, (Fin[1], Fin[2], Fin[3], Fin[3])] = tensor::conv2d(x, w)
  tensor::reduce_sum(tensor::tanh(y) * y)
}

@kernel
total fn cnn_fwd(
  x: Tensor[F32, (Fin[1], Fin[1], Fin[4], Fin[4])],
  w: Tensor[F32, (Fin[2], Fin[1], Fin[2], Fin[2])],
) -> Tensor[F32, (Fin[1], Fin[2], Fin[3], Fin[3])] {
  tensor::conv2d(x, w)
}

total fn eps_f32() -> F32 {
  let ef: Tensor[Float, Fin[1]] = tensor::from_array([0.001])
  tensor::reduce_sum(tensor::cast_f32(ef))
}

total fn attn_loss(emb: Tensor[F32, (Fin[6], Fin[4])]) -> F32 {
  let ids: Tensor[Int, Fin[4]] = tensor::from_array([5, 1, 3, 0])
  let x = tensor::gather(emb, ids)
  let scores = x @ tensor::transpose(x)
  let probs = tensor::softmax(scores)
  let ctx = probs @ x
  let gamma: Tensor[F32, Fin[4]] = tensor::ones()
  let beta: Tensor[F32, Fin[4]] = tensor::zeros()
  let normed = tensor::layernorm(ctx, gamma, beta, eps_f32())
  tensor::reduce_sum(normed * x)
}

@kernel
total fn attn_fwd(
  emb: Tensor[F32, (Fin[6], Fin[4])],
  ids: Tensor[Int, Fin[4]],
) -> Tensor[F32, (Fin[4], Fin[4])] {
  let x = tensor::gather(emb, ids)
  let probs = tensor::softmax(x @ tensor::transpose(x))
  let ctx = probs @ x
  let gamma: Tensor[F32, Fin[4]] = tensor::ones()
  let beta: Tensor[F32, Fin[4]] = tensor::zeros()
  tensor::layernorm(ctx, gamma, beta, eps_f32())
}

fn run() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  let xf: Tensor[Float, (Fin[1], Fin[1], Fin[4], Fin[4])] = tensor::from_array([
    0.5, -0.25, 1.0, 0.75,
    0.1, -0.6, 0.2, 0.3,
    -0.4, 0.9, 0.05, -0.15,
    0.6, -0.7, 0.35, 0.45,
  ])
  let wf: Tensor[Float, (Fin[2], Fin[1], Fin[2], Fin[2])] = tensor::from_array([
    0.2, -0.3, 0.4, 0.1,
    -0.25, 0.35, -0.15, 0.5,
  ])
  let embf: Tensor[Float, (Fin[6], Fin[4])] = tensor::from_array([
    0.1, -0.2, 0.3, 0.4,
    -0.5, 0.25, 0.15, -0.1,
    0.35, 0.05, -0.45, 0.2,
    -0.15, 0.4, -0.2, 0.3,
    0.25, -0.35, 0.5, -0.05,
    0.45, 0.1, -0.3, 0.25,
  ])
  let ids: Tensor[Int, Fin[4]] = tensor::from_array([5, 1, 3, 0])

  with gpu <- device::open("metal")
  let kc_fwd = device::compile(gpu, cnn_fwd)
  let kc_grad = device::compile(gpu, ad::grad(cnn_loss))
  let ka_fwd = device::compile(gpu, attn_fwd)
  let ka_grad = device::compile(gpu, ad::grad(attn_loss))

  let dx = device::to_device(gpu, tensor::cast_f32(xf))
  let dw = device::to_device(gpu, tensor::cast_f32(wf))
  let demb = device::to_device(gpu, tensor::cast_f32(embf))
  let dids = device::to_device(gpu, ids)

  let cy = device::to_host(gpu, kc_fwd(dx, dw))
  let cg = device::to_host(gpu, kc_grad(dw))
  let ay = device::to_host(gpu, ka_fwd(demb, dids))
  let ag = device::to_host(gpu, ka_grad(demb))
  device::sync(gpu)

  println("CNN_FWD={show(tensor::cast_f64(cy))}")
  println("CNN_GRAD={show(tensor::cast_f64(cg))}")
  println("ATTN_FWD={show(tensor::cast_f64(ay))}")
  println("ATTN_GRAD={show(tensor::cast_f64(ag))}")
}

fn main() -> Unit ! {Console, DeviceOpen} {
  handle {
    run()
  } {
    throw(e) => println("ERROR: {show(e)}"),
  }
}
"#;
    t.file("cnn_attn.ker", src);
    let (ev_out, nat_out, _stats) = run_eval_and_native_asan("metal-cnn-attn", &t.0, "cnn_attn.ker");
    assert!(!nat_out.contains("ERROR:"), "{nat_out}");
    assert_lines_close("metal-cnn-attn", &ev_out, &nat_out, 1e-4);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_oob_gather_traps_exit_3_before_after_println() {
    let t = Temp::new("metal-oob");
    stage_metal_caps(&t);
    verify_oob_gather("metal-oob", &t.0, "metal");
}

#[cfg(target_os = "macos")]
#[test]
fn metal_f64_kernel_and_upload_throw_dtype_unsupported_identically() {
    let t = Temp::new("metal-f64");
    stage_metal_caps(&t);
    let src = r#"@kernel
total fn sq64(x: Tensor[Float, (Fin[2],)]) -> Tensor[Float, (Fin[2],)] {
  x * x
}

fn try_compile_f64() -> String ! {DeviceOpen} {
  handle {
    with gpu <- device::open("metal")
    let _k = device::compile(gpu, sq64)
    "UNEXPECTED_OK"
  } {
    throw(e) => match e {
      DtypeUnsupported(_) => "DtypeUnsupported",
      _ => "OTHER:{show(e)}",
    },
  }
}

fn try_upload_f64() -> String ! {DeviceOpen} {
  let x: Tensor[Float, (Fin[2],)] = tensor::from_array([1.5, -2.0])
  handle {
    with gpu <- device::open("metal")
    let _d = device::to_device(gpu, x)
    "UNEXPECTED_OK"
  } {
    throw(e) => match e {
      DtypeUnsupported(_) => "DtypeUnsupported",
      _ => "OTHER:{show(e)}",
    },
  }
}

fn main() -> Unit ! {Console, DeviceOpen} {
  println("COMPILE={try_compile_f64()}")
  println("UPLOAD={try_upload_f64()}")
}
"#;
    t.file("f64.ker", src);
    let (ev_out, nat_out, _stats) = run_eval_and_native_asan("metal-f64", &t.0, "f64.ker");
    assert_eq!(ev_out, "COMPILE=DtypeUnsupported\nUPLOAD=DtypeUnsupported\n");
    assert_eq!(nat_out, ev_out);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_loader_security_from_real_ker_run() {
    let prog = r#"fn run() -> String ! {DeviceOpen} {
  handle {
    with gpu <- device::open("metal")
    device::info(gpu)
  } {
    throw(e) => "THREW:{show(e)}",
  }
}

fn main() -> Unit ! {Console, DeviceOpen} {
  println(run())
}
"#;

    // 1. Unpinned device -> E_DEVICE_PLUGIN_UNPINNED at compile time
    {
        let t = Temp::new("sec-unpinned");
        t.file("u.ker", prog);
        let o = ker_cmd(&["run", "--native-only", "u.ker"], &t.0);
        let (out, err) = text(&o);
        assert!(!o.status.success(), "expected unpinned failure:\n{out}\n{err}");
        assert!(
            err.contains("DEVICE PLUGIN UNPINNED"),
            "missing DEVICE PLUGIN UNPINNED:\n{out}\n{err}"
        );
        let cj = ker_cmd(&["check", "--json", "u.ker"], &t.0);
        let (jout, jerr) = text(&cj);
        assert!(!cj.status.success(), "expected check --json failure:\n{jout}\n{jerr}");
        assert!(
            jout.contains("E_DEVICE_PLUGIN_UNPINNED"),
            "missing E_DEVICE_PLUGIN_UNPINNED in check --json:\n{jout}\n{jerr}"
        );
    }

    // 2a. Tampered plugin byte -> E_DEVICE_PLUGIN_DIGEST_MISMATCH at check/compile time
    // 2b. Post-build tampered plugin byte -> E_DEVICE_PLUGIN_DIGEST_MISMATCH inside rt_device.c!
    {
        let t = Temp::new("sec-tamper");
        let (plugin, _manifest) = stage_metal_caps(&t);
        t.file("m.ker", prog);

        // First build a valid binary while digest matches
        let b = ker_cmd(&["build", "--asan", "-o", "m_bin", "m.ker"], &t.0);
        assert!(
            b.status.success(),
            "build failed:\n{}\n{}",
            String::from_utf8_lossy(&b.stdout),
            String::from_utf8_lossy(&b.stderr)
        );

        // Now flip one byte in the plugin on disk
        let mut bytes = std::fs::read(&plugin).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&plugin, &bytes).unwrap();

        // 2a: `ker run --native-only` catches tampered byte at check time
        let o = ker_cmd(&["run", "--native-only", "m.ker"], &t.0);
        let (out, err) = text(&o);
        assert!(!o.status.success(), "expected tampered failure:\n{out}\n{err}");
        assert!(
            err.contains("DEVICE PLUGIN DIGEST MISMATCH"),
            "missing DEVICE PLUGIN DIGEST MISMATCH:\n{out}\n{err}"
        );
        let cj = ker_cmd(&["check", "--json", "m.ker"], &t.0);
        let (jout, jerr) = text(&cj);
        assert!(!cj.status.success(), "expected check --json failure:\n{jout}\n{jerr}");
        assert!(
            jout.contains("E_DEVICE_PLUGIN_DIGEST_MISMATCH"),
            "missing E_DEVICE_PLUGIN_DIGEST_MISMATCH in check --json:\n{jout}\n{jerr}"
        );

        // 2b: running the already-built binary catches tampered byte in rt_device's verified loader
        let r = Command::new(t.path("m_bin"))
            .current_dir(&t.0)
            .env("KER_MEM_LIMIT_MB", "1024")
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
            .output()
            .expect("run m_bin");
        let (rout, rerr) = text(&r);
        assert_no_sanitizer("sec-tamper-runtime", &rerr);
        assert!(r.status.success(), "{rout}\n{rerr}");
        assert!(
            rout.contains("E_DEVICE_PLUGIN_DIGEST_MISMATCH"),
            "runtime loader missed tampered plugin:\n{rout}\n{rerr}"
        );
    }

    // 3. Symlinked plugin -> E_DEVICE_PLUGIN_SYMLINK from real `ker run --native-only --asan`
    {
        let t = Temp::new("sec-symlink");
        let bp = built_plugins();
        let real_plugin = copy_owned_0644(
            &bp.dir.join("libker_metal.dylib"),
            &t.path("plugins/real_metal.dylib"),
        );
        let link_plugin = t.path("plugins/link_metal.dylib");
        std::os::unix::fs::symlink(&real_plugin, &link_plugin).unwrap();
        let manifest = copy_owned_0644(
            &repo_root().join("plugins/ker_metal/ker_metal.accel.toml"),
            &t.path("plugins/ker_metal.accel.toml"),
        );
        let caps = format!(
            "[device.metal]\n\
             plugin = \"{}\"\n\
             digest = \"sha256:{}\"\n\
             manifest = \"{}\"\n\
             manifest_digest = \"sha256:{}\"\n\
             abi = 1\n\
             target = \"metal:0\"\n",
            link_plugin.display(),
            sha256_path(&real_plugin),
            manifest.display(),
            sha256_path(&manifest),
        );
        t.file("ker.caps", &caps);
        t.file("s.ker", prog);

        let o = ker_cmd(&["run", "--native-only", "--asan", "s.ker"], &t.0);
        let (out, err) = text(&o);
        assert_no_sanitizer("sec-symlink", &err);
        assert!(o.status.success(), "{out}\n{err}");
        assert!(
            out.contains("E_DEVICE_PLUGIN_SYMLINK"),
            "expected E_DEVICE_PLUGIN_SYMLINK:\n{out}\n{err}"
        );
    }

    // 4. Group/world-writable plugin -> E_DEVICE_PLUGIN_MUTABLE from real `ker run --native-only --asan`
    {
        let t = Temp::new("sec-mutable");
        let (plugin, _manifest) = stage_metal_caps(&t);
        std::fs::set_permissions(&plugin, std::fs::Permissions::from_mode(0o666)).unwrap();
        t.file("w.ker", prog);

        let o = ker_cmd(&["run", "--native-only", "--asan", "w.ker"], &t.0);
        let (out, err) = text(&o);
        assert_no_sanitizer("sec-mutable", &err);
        assert!(o.status.success(), "{out}\n{err}");
        assert!(
            out.contains("E_DEVICE_PLUGIN_MUTABLE"),
            "expected E_DEVICE_PLUGIN_MUTABLE:\n{out}\n{err}"
        );
    }
}

// ===========================================================================
// 2. Real OpenXLA PJRT C-API v0 (`pjrt_ref`, runs on BOTH macOS AND Linux!)
// ===========================================================================

#[test]
fn pjrt_ref_f64_f32_f16_mlp_20_step_training_loops() {
    let t = Temp::new("pjrt-mlp");
    stage_pjrt_ref_caps(&t);

    for (dtype, cast, tol) in [
        ("Float", "cast_f64", 1e-9),
        ("F32", "cast_f32", 1e-5),
        ("F16", "cast_f16", 5e-3),
    ] {
        let fname = format!("pjrt_mlp_{dtype}.ker");
        t.file(&fname, &mlp_training_program("pjrt_ref", dtype, cast, 20));

        let label = format!("pjrt-mlp-{dtype}");
        let (ev_out, nat_out, stats) = run_eval_and_native_asan(&label, &t.0, &fname);
        assert!(!nat_out.contains("ERROR:"), "{label}:\n{nat_out}");
        assert!(
            nat_out.contains("INFO=ker-pjrt-v0;dtypes=f64,f32,bf16,f16,i64,i32,i1;numerics=exact-oracle;acc_f16=f64;acc_bf16=f64"),
            "{label}: unexpected PJRT device::info:\n{nat_out}"
        );
        assert!(
            stats.device_donations >= 19,
            "{label}: expected device_donations >= 19, got {:?}",
            stats
        );
        let loss0 = parse_key_f64(&nat_out, "LOSS0=");
        let loss_end = parse_key_f64(&nat_out, "LOSS_END=");
        assert!(
            loss_end < loss0,
            "{label}: expected PJRT training loss to decrease: {loss0} -> {loss_end}"
        );
        assert_lines_close(&label, &ev_out, &nat_out, tol);
    }
}

#[test]
fn pjrt_ref_oob_gather_traps_exit_3_before_after_println() {
    let t = Temp::new("pjrt-oob");
    stage_pjrt_ref_caps(&t);
    verify_oob_gather("pjrt-oob", &t.0, "pjrt_ref");
}


#[test]
fn pjrt_ref_loader_security_from_real_ker_run() {
    let prog = r#"fn run() -> String ! {DeviceOpen} {
  handle {
    with dev <- device::open("pjrt_ref")
    device::info(dev)
  } {
    throw(e) => "THREW:{show(e)}",
  }
}

fn main() -> Unit ! {Console, DeviceOpen} {
  println(run())
}
"#;

    // 1. Unpinned -> E_DEVICE_PLUGIN_UNPINNED
    {
        let t = Temp::new("pjrt-sec-unpinned");
        t.file("u.ker", prog);
        let o = ker_cmd(&["run", "--native-only", "u.ker"], &t.0);
        let (out, err) = text(&o);
        assert!(!o.status.success(), "{out}\n{err}");
        assert!(err.contains("DEVICE PLUGIN UNPINNED"), "{out}\n{err}");
        let cj = ker_cmd(&["check", "--json", "u.ker"], &t.0);
        assert!(String::from_utf8_lossy(&cj.stdout).contains("E_DEVICE_PLUGIN_UNPINNED"));
    }

    // 2. Post-build tampered PJRT provider byte -> E_DEVICE_PLUGIN_DIGEST_MISMATCH
    {
        let t = Temp::new("pjrt-sec-tamper");
        let (_plugin, provider, _manifest) = stage_pjrt_ref_caps(&t);
        t.file("p.ker", prog);
        let b = ker_cmd(&["build", "--asan", "-o", "p_bin", "p.ker"], &t.0);
        assert!(b.status.success(), "{}\n{}", String::from_utf8_lossy(&b.stdout), String::from_utf8_lossy(&b.stderr));
        let mut bytes = std::fs::read(&provider).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&provider, &bytes).unwrap();
        let r = Command::new(t.path("p_bin"))
            .current_dir(&t.0)
            .env("KER_MEM_LIMIT_MB", "1024")
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
            .output()
            .expect("run p_bin");
        let (rout, rerr) = text(&r);
        assert_no_sanitizer("pjrt-sec-tamper-runtime", &rerr);
        assert!(r.status.success(), "{rout}\n{rerr}");
        assert!(rout.contains("E_DEVICE_PLUGIN_DIGEST_MISMATCH"), "{rout}\n{rerr}");
    }

    // 3. Symlinked plugin -> E_DEVICE_PLUGIN_SYMLINK
    {
        let t = Temp::new("pjrt-sec-symlink");
        let bp = built_plugins();
        let ext = dylib_ext();
        let real_plugin = copy_owned_0644(
            &bp.dir.join(format!("libker_pjrt.{ext}")),
            &t.path(&format!("plugins/real_pjrt.{ext}")),
        );
        let link_plugin = t.path(&format!("plugins/link_pjrt.{ext}"));
        std::os::unix::fs::symlink(&real_plugin, &link_plugin).unwrap();
        let provider = copy_owned_0644(
            &bp.dir.join(format!("libker_pjrt_cpu_ref.{ext}")),
            &t.path(&format!("plugins/libker_pjrt_cpu_ref.{ext}")),
        );
        let manifest = copy_owned_0644(
            &repo_root().join("plugins/ker_pjrt/ker_pjrt_cpu_ref.accel.toml"),
            &t.path("plugins/ker_pjrt_cpu_ref.accel.toml"),
        );
        let caps = format!(
            "[device.pjrt_ref]\nplugin = \"{}\"\ndigest = \"sha256:{}\"\nmanifest = \"{}\"\nmanifest_digest = \"sha256:{}\"\nprovider = \"{}\"\nprovider_digest = \"sha256:{}\"\nabi = 1\ntarget = \"pjrt:cpu_ref\"\n",
            link_plugin.display(),
            sha256_path(&real_plugin),
            manifest.display(),
            sha256_path(&manifest),
            provider.display(),
            sha256_path(&provider),
        );
        t.file("ker.caps", &caps);
        t.file("s.ker", prog);
        let o = ker_cmd(&["run", "--native-only", "--asan", "s.ker"], &t.0);
        let (out, err) = text(&o);
        assert_no_sanitizer("pjrt-sec-symlink", &err);
        assert!(o.status.success(), "{out}\n{err}");
        assert!(out.contains("E_DEVICE_PLUGIN_SYMLINK"), "{out}\n{err}");
    }

    // 4. Group/world-writable plugin -> E_DEVICE_PLUGIN_MUTABLE
    {
        let t = Temp::new("pjrt-sec-mutable");
        let (plugin, _provider, _manifest) = stage_pjrt_ref_caps(&t);
        std::fs::set_permissions(&plugin, std::fs::Permissions::from_mode(0o666)).unwrap();
        t.file("w.ker", prog);
        let o = ker_cmd(&["run", "--native-only", "--asan", "w.ker"], &t.0);
        let (out, err) = text(&o);
        assert_no_sanitizer("pjrt-sec-mutable", &err);
        assert!(o.status.success(), "{out}\n{err}");
        assert!(out.contains("E_DEVICE_PLUGIN_MUTABLE"), "{out}\n{err}");
    }
}

// ===========================================================================
// 3. Zero-Bloat Non-Device Binary Linkage Gate (macOS + Linux)
// ===========================================================================

#[test]
fn non_device_binary_has_zero_device_or_dlopen_symbols() {
    let t = Temp::new("zero-bloat");
    t.file(
        "plain.ker",
        r#"total fn sq(x: Tensor[F32, (Fin[2], Fin[2])]) -> F32 {
  tensor::reduce_sum(x * x)
}

fn main() -> Unit ! Console {
  let x: Tensor[F32, (Fin[2], Fin[2])] = tensor::cast_f32(tensor::from_array([1.0, 2.0, 3.0, 4.0]))
  println(show(ad::grad(sq)(x)))
}
"#,
    );
    let bin = t.path("plain_bin");
    let build = ker_cmd(&["build", "--release", "-o", bin.to_str().unwrap(), "plain.ker"], &t.0);
    let (bout, berr) = text(&build);
    assert!(
        build.status.success(),
        "ker build --release failed:\nstdout:\n{bout}\nstderr:\n{berr}"
    );

    // Sanity check that the compiled binary actually runs cleanly.
    let run = Command::new(&bin)
        .env("KER_MEM_LIMIT_MB", "1024")
        .output()
        .expect("run plain_bin");
    assert!(run.status.success(), "plain_bin failed: {}", String::from_utf8_lossy(&run.stderr));

    for nm_args in [&[][..], &["-u"][..]] {
        let nm = Command::new("nm")
            .args(nm_args)
            .arg(&bin)
            .output()
            .expect("spawn nm");
        let (nout, nerr) = text(&nm);
        assert!(
            nm.status.success(),
            "nm {nm_args:?} failed:\nstdout:\n{nout}\nstderr:\n{nerr}"
        );
        for forbidden in [
            "kt_device_",
            "dlopen",
            "MTLCreateSystemDefaultDevice",
            "MPSGraph",
        ] {
            let hits: Vec<&str> = nout.lines().filter(|l| l.contains(forbidden)).collect();
            assert!(
                hits.is_empty(),
                "non-Device binary linked forbidden symbol `{forbidden}` (nm {nm_args:?}):\n{}",
                hits.join("\n")
            );
        }
    }
}

// ===========================================================================
// 4. v1.1-rc2 Regression Suite: Metal F16/BF16 Specials, NaN Propagation,
//    f64 Round-Once Parity, Native O(1) scatter_add K=4096 & INT64_MAX Traps
// ===========================================================================

#[cfg(target_os = "macos")]
fn run_native_asan(label: &str, dir: &Path, file: &str) -> (String, ExitStats) {
    let nat = ker_cmd(&["run", "--native-only", "--asan", "--stats", file], dir);
    let (nat_raw, nat_err) = text(&nat);
    assert_no_sanitizer(label, &nat_err);
    assert!(
        nat.status.success(),
        "{label}: `ker run --native-only --asan --stats` failed ({:?}):\nstdout:\n{nat_raw}\nstderr:\n{nat_err}",
        nat.status.code()
    );
    let (nat_out, stats) = parse_exit_stats(&nat_raw);
    assert_eq!(
        stats.live_bytes, 0,
        "{label}: host heap leak (live_bytes={})",
        stats.live_bytes
    );
    assert_eq!(
        stats.device_live_bytes, 0,
        "{label}: device memory leak (device_live_bytes={})",
        stats.device_live_bytes
    );
    (nat_out, stats)
}

#[cfg(target_os = "macos")]
fn stage_metal_and_pjrt_caps(t: &Temp) {
    let bp = built_plugins();
    let metal_plugin = copy_owned_0644(
        &bp.dir.join("libker_metal.dylib"),
        &t.path("plugins/libker_metal.dylib"),
    );
    let metal_manifest = copy_owned_0644(
        &repo_root().join("plugins/ker_metal/ker_metal.accel.toml"),
        &t.path("plugins/ker_metal.accel.toml"),
    );
    let pjrt_plugin = copy_owned_0644(
        &bp.dir.join("libker_pjrt.dylib"),
        &t.path("plugins/libker_pjrt.dylib"),
    );
    let pjrt_provider = copy_owned_0644(
        &bp.dir.join("libker_pjrt_cpu_ref.dylib"),
        &t.path("plugins/libker_pjrt_cpu_ref.dylib"),
    );
    let pjrt_manifest = copy_owned_0644(
        &repo_root().join("plugins/ker_pjrt/ker_pjrt_cpu_ref.accel.toml"),
        &t.path("plugins/ker_pjrt_cpu_ref.accel.toml"),
    );
    let caps = format!(
        "[device.metal]\n\
         plugin = \"{}\"\n\
         digest = \"sha256:{}\"\n\
         manifest = \"{}\"\n\
         manifest_digest = \"sha256:{}\"\n\
         abi = 1\n\
         target = \"metal:0\"\n\n\
         [device.pjrt_ref]\n\
         plugin = \"{}\"\n\
         digest = \"sha256:{}\"\n\
         manifest = \"{}\"\n\
         manifest_digest = \"sha256:{}\"\n\
         provider = \"{}\"\n\
         provider_digest = \"sha256:{}\"\n\
         abi = 1\n\
         target = \"pjrt:cpu_ref\"\n",
        metal_plugin.display(),
        sha256_path(&metal_plugin),
        metal_manifest.display(),
        sha256_path(&metal_manifest),
        pjrt_plugin.display(),
        sha256_path(&pjrt_plugin),
        pjrt_manifest.display(),
        sha256_path(&pjrt_manifest),
        pjrt_provider.display(),
        sha256_path(&pjrt_provider),
    );
    t.file("ker.caps", &caps);
}

fn oob_scatter_program(device: &str, bad_idx: i64) -> String {
    format!(
        r#"@kernel
total fn scat(
  base: Tensor[F32, (Fin[4], Fin[2])],
  ix: Tensor[Int, Fin[3]],
  upd: Tensor[F32, (Fin[3], Fin[2])],
) -> Tensor[F32, (Fin[4], Fin[2])] {{
  tensor::scatter_add(base, ix, upd)
}}

fn run_one(i: Int) -> Tensor[F32, (Fin[4], Fin[2])] ! {{Console, DeviceOpen, Throw[DeviceError]}} {{
  let base: Tensor[F32, (Fin[4], Fin[2])] = tensor::zeros()
  let ix: Tensor[Int, Fin[3]] = tensor::from_array([0, i, 3])
  let upd: Tensor[F32, (Fin[3], Fin[2])] = tensor::ones()
  with dev <- device::open("{device}")
  let k = device::compile(dev, scat)
  let out = k(
    device::to_device(dev, base),
    device::to_device(dev, ix),
    device::to_device(dev, upd),
  )
  println("AFTER")
  device::to_host(dev, out)
}}

fn main() -> Unit ! {{Console, DeviceOpen}} {{
  handle {{
    println("BEFORE")
    println(show(run_one(2)))
    println(show(run_one({bad_idx})))
    println("AFTER_MAIN")
  }} {{
    throw(e) => println("ERROR: {{show(e)}}"),
  }}
}}
"#
    )
}

fn verify_oob_scatter(label: &str, dir: &Path, device: &str, bad_indices: &[i64]) {
    for &bad_idx in bad_indices {
        let fname = format!("oob_scat_{device}_{bad_idx}.ker");
        let src = oob_scatter_program(device, bad_idx);
        std::fs::write(dir.join(&fname), &src).unwrap();

        let nat = ker_cmd(&["run", "--native-only", "--asan", "--stats", &fname], dir);
        let (nat_raw, nat_err) = text(&nat);
        assert_no_sanitizer(&format!("{label}(idx={bad_idx})"), &nat_err);
        assert_eq!(
            nat.status.code(),
            Some(3),
            "{label} (idx={bad_idx}): --native-only expected exit 3, got {:?}\nstdout:\n{nat_raw}\nstderr:\n{nat_err}",
            nat.status.code()
        );
        assert!(
            nat_err.contains("bounds: tensor index"),
            "{label} (idx={bad_idx}): --native-only stderr missing bounds message:\n{nat_err}"
        );
        let (nat_out, stats) = parse_exit_stats(&nat_raw);
        assert_eq!(stats.live_bytes, 0, "{label} (idx={bad_idx}): leaked host bytes on trap");
        assert_eq!(stats.device_live_bytes, 0, "{label} (idx={bad_idx}): leaked device bytes on trap");
        assert_eq!(
            nat_out.matches("AFTER").count(),
            1,
            "{label} (idx={bad_idx}): OOB scatter printed AFTER!\nstdout:\n{nat_out}"
        );
        assert!(
            !nat_out.contains("AFTER_MAIN"),
            "{label} (idx={bad_idx}): printed AFTER_MAIN!\nstdout:\n{nat_out}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn metal_f16_bf16_specials_nan_prop_and_f64_parity_e2e() {
    let t = Temp::new("metal-rc2-numerics");
    stage_metal_and_pjrt_caps(&t);
    let src = r#"@kernel
total fn sum_f16_4096(x: Tensor[F16, Fin[4096]]) -> F16 {
  tensor::reduce_sum(x)
}

@kernel
total fn sum_bf16_512(x: Tensor[BF16, Fin[512]]) -> BF16 {
  tensor::reduce_sum(x)
}

@kernel
total fn dot_f16_4096(
  a: Tensor[F16, (Fin[1], Fin[4096])],
  b: Tensor[F16, (Fin[4096], Fin[1])],
) -> Tensor[F16, (Fin[1], Fin[1])] {
  a @ b
}

@kernel
total fn f16_select_k(
  c: Tensor[Bool, Fin[3]],
  a: Tensor[F16, Fin[3]],
  b: Tensor[F16, Fin[3]],
) -> Tensor[F16, Fin[3]] {
  tensor::select(c, a, b)
}

@kernel
total fn f16_reshape_k(x: Tensor[F16, Fin[4]]) -> Tensor[F16, (Fin[2], Fin[2])] {
  tensor::reshape(x)
}

@kernel
total fn f16_neg_k(x: Tensor[F16, Fin[4]]) -> Tensor[F16, Fin[4]] {
  tensor::neg(x)
}

@kernel
total fn f16_div_k(a: Tensor[F16, Fin[2]], b: Tensor[F16, Fin[2]]) -> Tensor[F16, Fin[2]] {
  tensor::div(a, b)
}

@kernel
total fn f32_relu_k(x: Tensor[F32, Fin[3]]) -> Tensor[F32, Fin[3]] {
  tensor::relu(x)
}

@kernel
total fn f32_tanh_k(x: Tensor[F32, Fin[3]]) -> Tensor[F32, Fin[3]] {
  tensor::tanh(x)
}

@kernel
total fn f32_softmax_k(x: Tensor[F32, Fin[3]]) -> Tensor[F32, Fin[3]] {
  tensor::softmax(x)
}

fn is_nan(v: Float) -> Bool {
  not float::ieee_eq(v, v)
}

fn run_parity_and_specials() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  let ones4096: Tensor[F16, Fin[4096]] = tensor::ones()
  let pt1_4096: Tensor[F16, Fin[4096]] = tensor::cast_f16(tensor::full(0.1))
  let bf512: Tensor[BF16, Fin[512]] = tensor::ones()
  let row4096: Tensor[F16, (Fin[1], Fin[4096])] = tensor::ones()
  let col4096: Tensor[F16, (Fin[4096], Fin[1])] = tensor::ones()

  // Host native baseline
  let h_s1 = tensor::reduce_sum(ones4096)
  let h_s01 = tensor::reduce_sum(pt1_4096)
  let h_bf = tensor::reduce_sum(bf512)
  let h_dot = tensor::reduce_sum(tensor::cast_f64(row4096 @ col4096))
  println("HOST=s1:{show(h_s1)}:s01:{show(h_s01)}:bf:{show(h_bf)}:dot:{show(h_dot)}")

  // Reference device
  with rdev <- device::open("reference")
  let rs1 = tensor::reduce_sum(tensor::cast_f64(device::to_host(rdev, device::compile(rdev, sum_f16_4096)(device::to_device(rdev, ones4096)))))
  let rs01 = tensor::reduce_sum(tensor::cast_f64(device::to_host(rdev, device::compile(rdev, sum_f16_4096)(device::to_device(rdev, pt1_4096)))))
  let rbf = tensor::reduce_sum(tensor::cast_f64(device::to_host(rdev, device::compile(rdev, sum_bf16_512)(device::to_device(rdev, bf512)))))
  let rdot = tensor::reduce_sum(tensor::cast_f64(device::to_host(rdev, device::compile(rdev, dot_f16_4096)(device::to_device(rdev, row4096), device::to_device(rdev, col4096)))))
  println("REF=s1:{show(rs1)}:s01:{show(rs01)}:bf:{show(rbf)}:dot:{show(rdot)}")

  // PJRT ref device
  with pdev <- device::open("pjrt_ref")
  let ps1 = tensor::reduce_sum(tensor::cast_f64(device::to_host(pdev, device::compile(pdev, sum_f16_4096)(device::to_device(pdev, ones4096)))))
  let ps01 = tensor::reduce_sum(tensor::cast_f64(device::to_host(pdev, device::compile(pdev, sum_f16_4096)(device::to_device(pdev, pt1_4096)))))
  let pbf = tensor::reduce_sum(tensor::cast_f64(device::to_host(pdev, device::compile(pdev, sum_bf16_512)(device::to_device(pdev, bf512)))))
  let pdot = tensor::reduce_sum(tensor::cast_f64(device::to_host(pdev, device::compile(pdev, dot_f16_4096)(device::to_device(pdev, row4096), device::to_device(pdev, col4096)))))
  println("PJRT=s1:{show(ps1)}:s01:{show(ps01)}:bf:{show(pbf)}:dot:{show(pdot)}")

  // Live Metal GPU
  with gpu <- device::open("metal")
  let ms1 = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, sum_f16_4096)(device::to_device(gpu, ones4096)))))
  let ms01 = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, sum_f16_4096)(device::to_device(gpu, pt1_4096)))))
  let mbf = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, sum_bf16_512)(device::to_device(gpu, bf512)))))
  let mdot = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, dot_f16_4096)(device::to_device(gpu, row4096), device::to_device(gpu, col4096)))))
  println("METAL=s1:{show(ms1)}:s01:{show(ms01)}:bf:{show(mbf)}:dot:{show(mdot)}")

  let nan = 0.0 / 0.0
  let inf = 1.0 / 0.0
  let ninf = -1.0 / 0.0

  // Metal F16 select([-0, NaN, NaN], [NaN, -0, 1]) with [true, false, true] -> [-0, -0, NaN]
  let sc: Tensor[Bool, Fin[3]] = tensor::from_array([true, false, true])
  let sa: Tensor[F16, Fin[3]] = tensor::cast_f16(tensor::from_array([-0.0, nan, nan]))
  let sb: Tensor[F16, Fin[3]] = tensor::cast_f16(tensor::from_array([nan, -0.0, 1.0]))
  let sel_out = tensor::to_array(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, f16_select_k)(device::to_device(gpu, sc), device::to_device(gpu, sa), device::to_device(gpu, sb)))))
  println("SEL={show((float::same_bits(sel_out[0], -0.0), float::same_bits(sel_out[1], -0.0), is_nan(sel_out[2])))}")

  // Metal F16 reshape([NaN, -0.0, inf, -1.0]) -> [[NaN, -0.0], [inf, -1.0]]
  let rx: Tensor[F16, Fin[4]] = tensor::cast_f16(tensor::from_array([nan, -0.0, inf, -1.0]))
  let r_out = tensor::to_array(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, f16_reshape_k)(device::to_device(gpu, rx)))))
  println("RESHAPE={show((is_nan(r_out[0]), float::same_bits(r_out[1], -0.0), float::same_bits(r_out[2], inf), float::same_bits(r_out[3], -1.0)))}")

  // Metal F16 neg([NaN, -0.0, inf, 1.0]) -> [NaN, +0.0, -inf, -1.0]
  let nx: Tensor[F16, Fin[4]] = tensor::cast_f16(tensor::from_array([nan, -0.0, inf, 1.0]))
  let n_out = tensor::to_array(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, f16_neg_k)(device::to_device(gpu, nx)))))
  println("NEG={show((is_nan(n_out[0]), float::same_bits(n_out[1], 0.0), float::same_bits(n_out[2], ninf), float::same_bits(n_out[3], -1.0)))}")

  // Metal F16 [inf, -inf] / [2.0, 2.0] -> [inf, -inf] (NOT 32768.0)
  let da: Tensor[F16, Fin[2]] = tensor::cast_f16(tensor::from_array([inf, ninf]))
  let db: Tensor[F16, Fin[2]] = tensor::cast_f16(tensor::from_array([2.0, 2.0]))
  let d_out = tensor::to_array(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, f16_div_k)(device::to_device(gpu, da), device::to_device(gpu, db)))))
  println("DIV={show((float::same_bits(d_out[0], inf), float::same_bits(d_out[1], ninf)))}")

  // Metal F32 NaN propagation: relu, tanh, softmax
  let fx: Tensor[F32, Fin[3]] = tensor::cast_f32(tensor::from_array([nan, -2.0, 3.0]))
  let relu_out = tensor::to_array(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, f32_relu_k)(device::to_device(gpu, fx)))))
  println("RELU={show((is_nan(relu_out[0]), relu_out[1] == 0.0, relu_out[2] == 3.0))}")

  let tx: Tensor[F32, Fin[3]] = tensor::cast_f32(tensor::from_array([nan, 0.0, 1.0]))
  let tanh_out = tensor::to_array(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, f32_tanh_k)(device::to_device(gpu, tx)))))
  println("TANH={show((is_nan(tanh_out[0]), tanh_out[1] == 0.0, tanh_out[2] > 0.7))}")

  let sm_out = tensor::to_array(tensor::cast_f64(device::to_host(gpu, device::compile(gpu, f32_softmax_k)(device::to_device(gpu, tx)))))
  println("SOFTMAX={show((is_nan(sm_out[0]), is_nan(sm_out[1]), is_nan(sm_out[2])))}")
  device::sync(gpu)
}

fn main() -> Unit ! {Console, DeviceOpen} {
  handle {
    run_parity_and_specials()
  } {
    throw(e) => println("ERROR: {show(e)}"),
  }
}
"#;
    t.file("rc2_numerics.ker", src);
    let (out, _stats) = run_native_asan("metal-rc2-numerics", &t.0, "rc2_numerics.ker");
    assert!(!out.contains("ERROR:"), "{out}");
    let expected = "\
HOST=s1:4096.0:s01:409.5:bf:512.0:dot:4096.0
REF=s1:4096.0:s01:409.5:bf:512.0:dot:4096.0
PJRT=s1:4096.0:s01:409.5:bf:512.0:dot:4096.0
METAL=s1:4096.0:s01:409.5:bf:512.0:dot:4096.0
SEL=(true, true, true)
RESHAPE=(true, true, true, true)
NEG=(true, true, true, true)
DIV=(true, true)
RELU=(true, true, true)
TANH=(true, true, true)
SOFTMAX=(true, true, true)
";
    assert_eq!(out, expected, "unexpected Metal rc2 numerics output:\n{out}");
}

/// Clock-free O(1)-lowering gate: emit StableHLO for `K=16` and `K=4096` and
/// verify that neither op counts nor MLIR module size grow with `K` for
/// `scatter_add` (F32 & F16), `gather`, or `ad::grad` through `gather`.
fn assert_scatter_and_gather_stablehlo_o1() {
    #[derive(Debug)]
    struct KernelStats {
        op_counts: BTreeMap<String, i64>,
        gathers: i64,
        guarded_gathers: i64,
        scatters: i64,
        guarded_scatters: i64,
        mlir_len: usize,
    }

    let emit = |k: usize| -> BTreeMap<String, KernelStats> {
        let t = Temp::new(&format!("stablehlo-o1-k{k}"));
        let src = format!(
            r#"@kernel
total fn scat(
  base: Tensor[F32, (Fin[64], Fin[4])],
  ix: Tensor[Int, Fin[{k}]],
  upd: Tensor[F32, (Fin[{k}], Fin[4])],
) -> Tensor[F32, (Fin[64], Fin[4])] {{
  tensor::scatter_add(base, ix, upd)
}}

@kernel
total fn scat_f16(
  base: Tensor[F16, (Fin[64], Fin[4])],
  ix: Tensor[Int, Fin[{k}]],
  upd: Tensor[F16, (Fin[{k}], Fin[4])],
) -> Tensor[F16, (Fin[64], Fin[4])] {{
  tensor::scatter_add(base, ix, upd)
}}

@kernel
total fn gather_fwd(
  emb: Tensor[F32, (Fin[64], Fin[4])],
  ix: Tensor[Int, Fin[{k}]],
) -> Tensor[F32, (Fin[{k}], Fin[4])] {{
  tensor::gather(emb, ix)
}}

@kernel
total fn gather_grad(
  emb: Tensor[F32, (Fin[64], Fin[4])],
  ix: Tensor[Int, Fin[{k}]],
) -> Tensor[F32, (Fin[64], Fin[4])] {{
  ad::grad(fn(e) {{ tensor::reduce_sum(tensor::gather(e, ix)) }})(emb)
}}

fn main() -> Unit {{ () }}
"#
        );
        t.file("o1.ker", &src);
        let out = ker_cmd(&["build", "--emit-stablehlo", "--json", "o1.ker"], &t.0);
        let (stdout, stderr) = text(&out);
        assert!(
            out.status.success(),
            "emit-stablehlo failed for K={k}:\n{stdout}\n{stderr}"
        );
        let doc = Json::parse(&stdout)
            .unwrap_or_else(|e| panic!("invalid --emit-stablehlo JSON for K={k}: {e}\n{stdout}"));
        let kernels = doc
            .get("kernels")
            .and_then(Json::as_array)
            .expect("kernels array in --emit-stablehlo JSON");
        let mut by_name = BTreeMap::new();
        for item in kernels {
            assert_eq!(item.get("validated").and_then(Json::as_bool), Some(true));
            let name = item.get("name").and_then(Json::as_str).unwrap().to_string();
            let mut op_counts = BTreeMap::new();
            if let Some(Json::Object(fields)) = item.get("op_counts") {
                for (op, cnt) in fields {
                    op_counts.insert(op.clone(), cnt.as_i64().unwrap());
                }
            }
            let mlir = item.get("mlir").and_then(Json::as_str).unwrap();
            by_name.insert(
                name,
                KernelStats {
                    op_counts,
                    gathers: item.get("gathers").and_then(Json::as_i64).unwrap(),
                    guarded_gathers: item.get("guarded_gathers").and_then(Json::as_i64).unwrap(),
                    scatters: item.get("scatters").and_then(Json::as_i64).unwrap(),
                    guarded_scatters: item.get("guarded_scatters").and_then(Json::as_i64).unwrap(),
                    mlir_len: mlir.len(),
                },
            );
        }
        by_name
    };

    let small = emit(16);
    let large = emit(4096);
    for (name, exp_gathers, exp_scatters) in [
        ("scat", 0_i64, 1_i64),
        ("scat_f16", 0_i64, 1_i64),
        ("gather_fwd", 1_i64, 0_i64),
        // The forward gather stays: it traps on an index out of bounds.
        ("gather_grad", 1_i64, 1_i64),
    ] {
        let s = &small[name];
        let l = &large[name];
        assert_eq!(
            (l.gathers, l.guarded_gathers, l.scatters, l.guarded_scatters),
            (exp_gathers, exp_gathers, exp_scatters, exp_scatters),
            "{name} at K=4096 must emit O(1) guarded gather/scatter ops: {l:?}"
        );
        assert_eq!(
            l.op_counts, s.op_counts,
            "{name} StableHLO op_counts grew between K=16 and K=4096 (unrolled?):\nK=16:   {:?}\nK=4096: {:?}",
            s.op_counts, l.op_counts
        );
        // Changing `16` -> `4096` adds 2 bytes per dimension mention (~30 bytes total).
        assert!(
            l.mlir_len <= s.mlir_len + 64,
            "{name} StableHLO MLIR size grew with K (K=16: {} bytes, K=4096: {} bytes)",
            s.mlir_len,
            l.mlir_len
        );
    }
}

#[test]
fn scatter_add_and_gather_grad_stablehlo_is_o1_in_k() {
    assert_scatter_and_gather_stablehlo_o1();
}

#[cfg(target_os = "macos")]
#[test]
fn metal_native_scatter_add_k4096_gather_grad_and_oob_traps() {
    // 1. Clock-free compiler/AD/StableHLO gate: ops and MLIR size do not grow with K.
    assert_scatter_and_gather_stablehlo_o1();

    let t = Temp::new("metal-scatter-k4096");
    stage_metal_caps(&t);

    // Deterministic K=4096 indices mapping each of 64 rows exactly 64 times:
    // (i * 7) % 64 is a bijection on Z/64Z per block of 64 -> every row hit 64 times.
    let ids_lit = (0..4096)
        .map(|i| ((i * 7) % 64).to_string())
        .collect::<Vec<_>>()
        .join(",");
    let src = format!(
        r#"@kernel
total fn scat4096(
  base: Tensor[F32, (Fin[64], Fin[4])],
  ix: Tensor[Int, Fin[4096]],
  upd: Tensor[F32, (Fin[4096], Fin[4])],
) -> Tensor[F32, (Fin[64], Fin[4])] {{
  tensor::scatter_add(base, ix, upd)
}}

@kernel
total fn scat4096_f16(
  base: Tensor[F16, (Fin[64], Fin[4])],
  ix: Tensor[Int, Fin[4096]],
  upd: Tensor[F16, (Fin[4096], Fin[4])],
) -> Tensor[F16, (Fin[64], Fin[4])] {{
  tensor::scatter_add(base, ix, upd)
}}

total fn gather4096_loss(emb: Tensor[F32, (Fin[64], Fin[4])]) -> F32 {{
  let ix: Tensor[Int, Fin[4096]] = tensor::from_array([{ids_lit}])
  tensor::reduce_sum(tensor::gather(emb, ix))
}}

@kernel
total fn gather4096_grad(
  emb: Tensor[F32, (Fin[64], Fin[4])],
  ix: Tensor[Int, Fin[4096]],
) -> Tensor[F32, (Fin[64], Fin[4])] {{
  ad::grad(fn(e) {{ tensor::reduce_sum(tensor::gather(e, ix)) }})(emb)
}}

fn run() -> Unit ! {{Console, Clock, DeviceOpen, Throw[DeviceError]}} {{
  let ix: Tensor[Int, Fin[4096]] = tensor::from_array([{ids_lit}])
  let base: Tensor[F32, (Fin[64], Fin[4])] = tensor::ones()
  let upd: Tensor[F32, (Fin[4096], Fin[4])] = tensor::ones()
  let base16: Tensor[F16, (Fin[64], Fin[4])] = tensor::ones()
  let upd16: Tensor[F16, (Fin[4096], Fin[4])] = tensor::ones()
  let emb: Tensor[F32, (Fin[64], Fin[4])] = tensor::zeros()

  with gpu <- device::open("metal")
  // Time only Metal MPSGraph lowering (`device::compile`) after `device::open`
  // so ASan/loader startup, dlopen, open-time GPU canaries, and shared-VM
  // Metal shader JIT contention are excluded while catching K=4096 MPSGraph unrolling.
  let t_comp0 = now_ms()
  let ks = device::compile(gpu, scat4096)
  let ks16 = device::compile(gpu, scat4096_f16)
  let kg = device::compile(gpu, ad::grad(gather4096_loss))
  let kg_rt = device::compile(gpu, gather4096_grad)
  let t_comp1 = now_ms()
  let compile_ms = t_comp1 - t_comp0
  println("COMPILE_MS={{show(compile_ms)}}")
  if compile_ms < 2000 {{
    let out32 = device::to_host(gpu, ks(device::to_device(gpu, base), device::to_device(gpu, ix), device::to_device(gpu, upd)))
    let out16 = device::to_host(gpu, ks16(device::to_device(gpu, base16), device::to_device(gpu, ix), device::to_device(gpu, upd16)))
    let grad = device::to_host(gpu, kg(device::to_device(gpu, emb)))
    let grad_rt = device::to_host(gpu, kg_rt(device::to_device(gpu, emb), device::to_device(gpu, ix)))
    device::sync(gpu)

    // Every cell of out32/out16 is 1 + 64 = 65; 256 cells -> sum = 16640.
    // Every cell of gather grad is 64; 256 cells -> sum = 16384.
    let s32 = tensor::reduce_sum(tensor::cast_f64(out32))
    let s16 = tensor::reduce_sum(tensor::cast_f64(out16))
    let sg = tensor::reduce_sum(tensor::cast_f64(grad))
    let sgr = tensor::reduce_sum(tensor::cast_f64(grad_rt))
    let a32 = tensor::to_array(tensor::cast_f64(out32))
    let ag = tensor::to_array(tensor::cast_f64(grad))
    let agr = tensor::to_array(tensor::cast_f64(grad_rt))
    println("SCAT32={{show(s32)}}:r0={{show(a32[0])}}:rlast={{show(a32[255])}}")
    println("SCAT16={{show(s16)}}")
    println("GATHER_GRAD={{show(sg)}}:r0={{show(ag[0])}}:rlast={{show(ag[255])}}")
    println("GATHER_GRAD_RT={{show(sgr)}}:r0={{show(agr[0])}}:rlast={{show(agr[255])}}")
  }} else {{
    ()
  }}
}}

fn main() -> Unit ! {{Console, Clock, DeviceOpen}} {{
  handle {{
    run()
  }} {{
    throw(e) => println("ERROR: {{show(e)}}"),
  }}
}}
"#
    );
    t.file("scat4096.ker", &src);

    let bin = t.path("scat4096_bin");
    let build = ker_cmd(&["build", "--asan", "-o", bin.to_str().unwrap(), "scat4096.ker"], &t.0);
    let (bout, berr) = text(&build);
    assert!(build.status.success(), "build scat4096 failed:\n{bout}\n{berr}");

    let run = Command::new(&bin)
        .current_dir(&t.0)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .expect("run scat4096_bin");
    let (rout, rerr) = text(&run);
    assert_no_sanitizer("metal-scatter-k4096", &rerr);
    assert!(run.status.success(), "scat4096_bin failed:\n{rout}\n{rerr}");

    let mut lines = rout.lines();
    let compile_line = lines.next().unwrap_or("");
    let compile_ms: i64 = compile_line
        .strip_prefix("COMPILE_MS=")
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("missing COMPILE_MS line in output:\n{rout}"));
    assert!(
        compile_ms < 2000,
        "Metal MPSGraph lowering for K=4096 scatter_add + gather_grad took {compile_ms}ms (>= 2000ms; unrolled in ker_metal.m?):\n{rout}"
    );
    let body = lines.collect::<Vec<_>>().join("\n");
    assert_eq!(
        body,
        "SCAT32=16640.0:r0=65.0:rlast=65.0\nSCAT16=16640.0\nGATHER_GRAD=16384.0:r0=64.0:rlast=64.0\nGATHER_GRAD_RT=16384.0:r0=64.0:rlast=64.0",
        "unexpected K=4096 scatter/gather_grad output:\n{rout}"
    );

    // OOB scatter on Metal: 2^32 + 1, INT64_MAX, INT64_MAX - 1 -> clean exit 3.
    verify_oob_scatter(
        "metal-oob-scatter",
        &t.0,
        "metal",
        &[4294967297_i64, i64::MAX, i64::MAX - 1],
    );
}

#[test]
fn reference_and_pjrt_ref_int64_max_scatter_oob_traps_exit_3() {
    let t = Temp::new("pjrt-oob-scatter");
    stage_pjrt_ref_caps(&t);
    verify_oob_scatter(
        "ref-oob-scatter",
        &t.0,
        "reference",
        &[i64::MAX, i64::MAX - 1],
    );
    verify_oob_scatter(
        "pjrt-oob-scatter",
        &t.0,
        "pjrt_ref",
        &[i64::MAX, i64::MAX - 1],
    );
}


#[cfg(target_os = "macos")]
#[test]
fn metal_fb3_f16_matmul_cast_empty_gather_and_h3_bf16_scatter_parity() {
    let t = Temp::new("metal-final-fb3-h3");
    stage_metal_and_pjrt_caps(&t);

    let zeros_1024 = std::iter::repeat("0").take(1024).collect::<Vec<_>>().join(",");
    let src = format!(
        r#"@kernel
total fn f16_dot3(
  a: Tensor[F16, (Fin[1], Fin[3])],
  b: Tensor[F16, (Fin[3], Fin[1])],
) -> Tensor[F16, (Fin[1], Fin[1])] {{
  a @ b
}}

@kernel
total fn bare_cast_f16(x: Tensor[F32, Fin[3]]) -> Tensor[F16, Fin[3]] {{
  tensor::cast_f16(x)
}}

@kernel
total fn empty_gather_k(
  tbl: Tensor[F32, (Fin[4], Fin[2])],
  ix: Tensor[Int, Fin[0]],
) -> Tensor[F32, (Fin[0], Fin[2])] {{
  tensor::gather(tbl, ix)
}}

@kernel
total fn scatter_bf16_1024(
  base: Tensor[BF16, (Fin[4], Fin[1])],
  ix: Tensor[Int, Fin[1024]],
  upd: Tensor[BF16, (Fin[1024], Fin[1])],
) -> Tensor[BF16, (Fin[4], Fin[1])] {{
  tensor::scatter_add(base, ix, upd)
}}

@kernel
total fn f16_softmax_16(x: Tensor[F16, (Fin[1], Fin[16])]) -> Tensor[F16, (Fin[1], Fin[16])] {{
  tensor::softmax(x)
}}

@kernel
total fn f16_layernorm_16(
  x: Tensor[F16, (Fin[1], Fin[16])],
  g: Tensor[F16, Fin[16]],
  b: Tensor[F16, Fin[16]],
) -> Tensor[F16, (Fin[1], Fin[16])] {{
  let ef: Tensor[Float, Fin[1]] = tensor::from_array([0.001])
  let eps: F16 = tensor::reduce_sum(tensor::cast_f16(ef))
  tensor::layernorm(x, g, b, eps)
}}

fn is_nan(v: Float) -> Bool {{
  not float::ieee_eq(v, v)
}}

fn run_all() -> Unit ! {{Console, DeviceOpen, Throw[DeviceError]}} {{
  let nan = 0.0 / 0.0

  // 1. Live Metal FB-3 F16 matmul (all 4 Fable cases) + bare cast_f16 + empty gather
  with gpu <- device::open("metal")
  let kd = device::compile(gpu, f16_dot3)
  let kc = device::compile(gpu, bare_cast_f16)
  let kg = device::compile(gpu, empty_gather_k)
  let ks_m = device::compile(gpu, scatter_bf16_1024)

  let b_ones: Tensor[F16, (Fin[3], Fin[1])] = tensor::cast_f16(tensor::from_array([1.0, 1.0, 1.0]))
  let db_ones = device::to_device(gpu, b_ones)

  let a1: Tensor[F16, (Fin[1], Fin[3])] = tensor::cast_f16(tensor::from_array([30000.0, 30000.0, 0.0]))
  let r1 = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, kd(device::to_device(gpu, a1), db_ones))))

  let a2: Tensor[F16, (Fin[1], Fin[3])] = tensor::cast_f16(tensor::from_array([20000.0, 20000.0, -20000.0]))
  let r2 = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, kd(device::to_device(gpu, a2), db_ones))))

  let a3: Tensor[F16, (Fin[1], Fin[3])] = tensor::cast_f16(tensor::from_array([256.0, 256.0, 1.0]))
  let b3: Tensor[F16, (Fin[3], Fin[1])] = tensor::cast_f16(tensor::from_array([256.0, -256.0, 3.0]))
  let r3 = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, kd(device::to_device(gpu, a3), device::to_device(gpu, b3)))))

  let a4: Tensor[F16, (Fin[1], Fin[3])] = tensor::cast_f16(tensor::from_array([nan, 1.0, 0.0]))
  let r4 = tensor::reduce_sum(tensor::cast_f64(device::to_host(gpu, kd(device::to_device(gpu, a4), db_ones))))

  println("FB3_DOT={{show((r1 == 60000.0, r2 == 20000.0, r3 == 3.0, is_nan(r4)))}}")

  let cin: Tensor[F32, Fin[3]] = tensor::cast_f32(tensor::from_array([nan, -0.0, 2049.0]))
  let cout = tensor::to_array(tensor::cast_f64(device::to_host(gpu, kc(device::to_device(gpu, cin)))))
  println("FB3_CAST={{show((is_nan(cout[0]), float::same_bits(cout[1], -0.0), float::same_bits(cout[2], 2048.0)))}}")

  let tbl: Tensor[F32, (Fin[4], Fin[2])] = tensor::zeros()
  let eix: Tensor[Int, Fin[0]] = tensor::zeros()
  let eg = device::to_host(gpu, kg(device::to_device(gpu, tbl), device::to_device(gpu, eix)))
  println("FB3_EMPTY_GATHER={{show(eg)}}")

  // 2. H3: 1,024 BF16 duplicate-index scatter_add -> exact 73.5 across host, reference, pjrt_ref, metal!
  let sbase: Tensor[BF16, (Fin[4], Fin[1])] = tensor::zeros()
  let six: Tensor[Int, Fin[1024]] = tensor::from_array([{zeros_1024}])
  let supd: Tensor[BF16, (Fin[1024], Fin[1])] = tensor::cast_bf16(tensor::full(0.072))

  let h_sc = tensor::to_array(tensor::cast_f64(tensor::scatter_add(sbase, six, supd)))
  let m_sc = tensor::to_array(tensor::cast_f64(device::to_host(gpu, ks_m(device::to_device(gpu, sbase), device::to_device(gpu, six), device::to_device(gpu, supd)))))
  device::sync(gpu)

  with rdev <- device::open("reference")
  let ks_r = device::compile(rdev, scatter_bf16_1024)
  let r_sc = tensor::to_array(tensor::cast_f64(device::to_host(rdev, ks_r(device::to_device(rdev, sbase), device::to_device(rdev, six), device::to_device(rdev, supd)))))

  with pdev <- device::open("pjrt_ref")
  let ks_p = device::compile(pdev, scatter_bf16_1024)
  let p_sc = tensor::to_array(tensor::cast_f64(device::to_host(pdev, ks_p(device::to_device(pdev, sbase), device::to_device(pdev, six), device::to_device(pdev, supd)))))

  println("H3_SCAT={{show((h_sc[0] == 73.5, r_sc[0] == 73.5, p_sc[0] == 73.5, m_sc[0] == 73.5))}}")

  // 3. FB-2: host native vs reference vs pjrt_ref bit-identical F16 softmax & layernorm
  let sm_in: Tensor[F16, (Fin[1], Fin[16])] = tensor::cast_f16(tensor::from_array([
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
    -0.1, -0.2, -0.3, -0.4, 0.15, 0.25, 0.35, 0.45,
  ]))
  let g16: Tensor[F16, Fin[16]] = tensor::ones()
  let b16: Tensor[F16, Fin[16]] = tensor::zeros()
  let ef16: Tensor[Float, Fin[1]] = tensor::from_array([0.001])
  let eps16: F16 = tensor::reduce_sum(tensor::cast_f16(ef16))

  let h_sm = show(tensor::cast_f64(tensor::softmax(sm_in)))
  let r_sm = show(tensor::cast_f64(device::to_host(rdev, device::compile(rdev, f16_softmax_16)(device::to_device(rdev, sm_in)))))
  let p_sm = show(tensor::cast_f64(device::to_host(pdev, device::compile(pdev, f16_softmax_16)(device::to_device(pdev, sm_in)))))

  let h_ln = show(tensor::cast_f64(tensor::layernorm(sm_in, g16, b16, eps16)))
  let r_ln = show(tensor::cast_f64(device::to_host(rdev, device::compile(rdev, f16_layernorm_16)(device::to_device(rdev, sm_in), device::to_device(rdev, g16), device::to_device(rdev, b16)))))
  let p_ln = show(tensor::cast_f64(device::to_host(pdev, device::compile(pdev, f16_layernorm_16)(device::to_device(pdev, sm_in), device::to_device(pdev, g16), device::to_device(pdev, b16)))))

  println("FB2_PARITY={{show((h_sm == r_sm, h_sm == p_sm, h_ln == r_ln, h_ln == p_ln))}}")
}}

fn main() -> Unit ! {{Console, DeviceOpen}} {{
  handle {{
    run_all()
  }} {{
    throw(e) => println("ERROR: {{show(e)}}"),
  }}
}}
"#
    );
    t.file("fb3_h3.ker", &src);
    let (out, _stats) = run_native_asan("metal-final-fb3-h3", &t.0, "fb3_h3.ker");
    assert!(!out.contains("ERROR:"), "{out}");
    let expected = "\
FB3_DOT=(true, true, true, true)
FB3_CAST=(true, true, true)
FB3_EMPTY_GATHER=tensor([])
H3_SCAT=(true, true, true, true)
FB2_PARITY=(true, true, true, true)
";
    assert_eq!(out, expected, "unexpected FB-3 / H3 / FB-2 output:\n{out}");
}

#[cfg(target_os = "macos")]
#[test]
fn metal_kernels_fill_more_than_64_duplicate_outputs() {
    let t = Temp::new("metal-dup65");
    stage_metal_caps(&t);
    let src = r#"alias T = Tensor[F32, Fin[2]]
alias T8 = (T, T, T, T, T, T, T, T)
alias T64 = (T8, T8, T8, T8, T8, T8, T8, T8)

@kernel
total fn fill_secret(x: T) -> T { x + x }

@kernel
total fn dup65(x: T) -> (T64, T) {
  let y = x + x
  let a = (y, y, y, y, y, y, y, y)
  ((a, a, a, a, a, a, a, a), y)
}

fn main() -> Unit ! {Console, DeviceOpen, Throw[DeviceError]} {
  with gpu <- device::open("metal")
  let kf = device::compile(gpu, fill_secret)
  let k65 = device::compile(gpu, dup65)
  let x: T = tensor::cast_f32(tensor::from_array([3.0, 5.0]))
  let dx = device::to_device(gpu, x)

  // 1. Fresh buffers: >64 duplicated outputs must all receive y = x + x.
  let (((a0, a1, _, _, _, _, _, _), _, _, _, _, _, _, _), a64) = k65(dx)
  println("A0=" ++ show(tensor::cast_f64(device::to_host(gpu, a0))))
  println("A1=" ++ show(tensor::cast_f64(device::to_host(gpu, a1))))
  println("A64=" ++ show(tensor::cast_f64(device::to_host(gpu, a64))))

  // 2. Stale pooled donated buffer: recycled buffers must never leak into o0..o63.
  let secret: T = tensor::cast_f32(tensor::from_array([999.0, 777.0]))
  let ds = device::to_device(gpu, secret)
  let _ = kf(device::donate(ds))
  device::sync(gpu)
  let (((o0, o1, _, _, _, _, _, _), _, _, _, _, _, _, _), o64) = k65(dx)
  println("O0=" ++ show(tensor::cast_f64(device::to_host(gpu, o0))))
  println("O1=" ++ show(tensor::cast_f64(device::to_host(gpu, o1))))
  println("O64=" ++ show(tensor::cast_f64(device::to_host(gpu, o64))))
}
"#;
    t.file("dup65.ker", src);
    let (ev_out, nat_out, _stats) = run_eval_and_native_asan("metal-dup65", &t.0, "dup65.ker");
    let want = "\
A0=tensor([6.0, 10.0])
A1=tensor([6.0, 10.0])
A64=tensor([6.0, 10.0])
O0=tensor([6.0, 10.0])
O1=tensor([6.0, 10.0])
O64=tensor([6.0, 10.0])
";
    assert_eq!(ev_out, want);
    assert_eq!(nat_out, ev_out, "Metal >64 duplicate outputs diverged:\n{nat_out}");
}

