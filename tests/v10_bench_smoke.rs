//! Ker v1.0 Adversarial Benchmark Harness Smoke Gate (PLAN_V1.md §2.3 & §5).
//!
//! Runs `python3 benches/run_benchmarks.py --smoke --ker <ker>` with
//! `KER_MEM_LIMIT_MB=1024`, a <= 30s wall timeout, and Markdown report rendering
//! to a temporary path to verify that EVERY benchmark program across Ker
//! (reference & accelerate), C (`cc -O2`), Rust (`rustc -O`), and Python 3 / NumPy
//! compiles cleanly and produces identical verified checksums with `live_bytes=0`.

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const KER: &str = env!("CARGO_BIN_EXE_ker");
const SMOKE_TIMEOUT: Duration = Duration::from_secs(30);

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn v10_benchmark_harness_smoke_all_8_suites_verified() {
    let tmp_dir = std::env::temp_dir().join(format!("ker-v10-bench-smoke-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let md_out = tmp_dir.join("smoke_report.md");
    let json_out = tmp_dir.join("smoke_report.json");

    let mut cmd = Command::new("python3");
    cmd.arg(root().join("benches/run_benchmarks.py"))
        .arg("--smoke")
        .arg("--ker")
        .arg(KER)
        .arg("--out")
        .arg(&md_out)
        .arg("--json")
        .arg(&json_out)
        .current_dir(root())
        .env("KER_MEM_LIMIT_MB", "1024")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().expect("spawn python3 benches/run_benchmarks.py --smoke");
    let mut out_pipe = child.stdout.take().unwrap();
    let mut err_pipe = child.stderr.take().unwrap();
    let out_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out_pipe.read_to_end(&mut buf);
        buf
    });
    let err_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err_pipe.read_to_end(&mut buf);
        buf
    });

    let t0 = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait().expect("try_wait bench smoke") {
            break st;
        }
        if t0.elapsed() > SMOKE_TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_dir_all(&tmp_dir);
            panic!(
                "benches/run_benchmarks.py --smoke exceeded {:?} timeout",
                SMOKE_TIMEOUT
            );
        }
        std::thread::sleep(Duration::from_millis(25));
    };

    let stdout = String::from_utf8_lossy(&out_reader.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&err_reader.join().unwrap_or_default()).into_owned();

    assert!(
        status.success(),
        "benches/run_benchmarks.py --smoke failed (code={:?}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        status.code()
    );

    // Verify all 8 suites passed and were reported in JSON + rendered Markdown
    for suite in [
        "array_sort",
        "list_sort",
        "dict",
        "sorted_dict",
        "regex",
        "effects_fbip",
        "par_map",
        "tensor_ad",
    ] {
        assert!(
            stdout.contains(&format!("\"{suite}\"")),
            "missing suite `{suite}` in smoke stdout:\n{stdout}"
        );
    }

    let md = std::fs::read_to_string(&md_out).expect("read generated smoke Markdown report");
    for heading in [
        "# Ker v1.2 Adversarial Benchmark Report",
        "## 1. `Array::sort`",
        "## 2. `List::sort`",
        "## 3. `Dict[Int, Int]`",
        "## 4. `SortedDict[Int, Int]`",
        "## 5. `std::regex`",
        "## 6. Algebraic Effects & Perceus FBIP",
        "## 7. Multi-Core `par_map` Scaling",
        "## 8. CPU `Tensor` `matmul` & Compile-Time Reverse AD",
    ] {
        assert!(md.contains(heading), "generated Markdown missing `{heading}`:\n{md}");
    }

    let json_text = std::fs::read_to_string(&json_out).expect("read generated smoke JSON report");
    assert!(json_text.contains("\"suites_passed\": 8"), "expected 8 suites in JSON:\n{json_text}");

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
