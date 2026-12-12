#[cfg(target_os = "macos")]
use ker::sha256::sha256_hex;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const KER: &str = env!("CARGO_BIN_EXE_ker");
const ROOT: &str = env!("CARGO_MANIFEST_DIR");
static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = Path::new(ROOT)
            .join("target")
            .join(format!("v12-nn-gpt-{}-{id}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn stage(&self, package: &str) -> PathBuf {
        let source = Path::new(ROOT).join("packages").join(package);
        let local = self.0.join(package);
        fs::create_dir_all(local.join("src")).unwrap();
        fs::copy(source.join("ker.toml"), local.join("ker.toml")).unwrap();
        for entry in fs::read_dir(source.join("src")).unwrap() {
            let entry = entry.unwrap();
            fs::copy(entry.path(), local.join("src").join(entry.file_name())).unwrap();
        }
        local
    }

    fn ker(&self, args: &[&str], package: &Path, argv: &[&str]) -> Output {
        let mut command = Command::new(KER);
        command
            .current_dir(&self.0)
            .args(args)
            .arg(package)
            .env("KER_TARGET_DIR", self.0.join("build"))
            .env("KER_CACHE_DIR", self.0.join("cache"))
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1")
            .env("UBSAN_OPTIONS", "halt_on_error=1");
        if !argv.is_empty() {
            command.arg("--").args(argv);
        }
        command.output().unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn success(output: &Output) -> String {
    let out = String::from_utf8(output.stdout.clone()).unwrap();
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{}\n{out}\n{err}", output.status);
    for symptom in [
        "AddressSanitizer",
        "UndefinedBehaviorSanitizer",
        "runtime error:",
    ] {
        assert!(!err.contains(symptom), "{err}");
    }
    out
}

fn stat(out: &str, key: &str) -> u64 {
    out.lines()
        .find(|line| line.starts_with("STATS label=exit "))
        .unwrap_or_else(|| panic!("missing exit stats\n{out}"))
        .split_whitespace()
        .find_map(|part| part.split_once('=').filter(|(name, _)| *name == key))
        .unwrap_or_else(|| panic!("missing exit stat {key}\n{out}"))
        .1
        .parse()
        .unwrap()
}

fn empty_heap(out: &str) {
    assert_eq!(stat(out, "live_bytes"), 0, "{out}");
    assert_eq!(stat(out, "device_live_bytes"), 0, "{out}");
}

fn field<'a>(out: &'a str, key: &str) -> &'a str {
    out.lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix('='))
        .unwrap_or_else(|| panic!("missing {key}\n{out}"))
}

fn vector<T: std::str::FromStr>(out: &str, key: &str) -> Vec<T>
where
    T::Err: std::fmt::Debug,
{
    field(out, key)
        .trim_matches(['[', ']'])
        .split(',')
        .map(|n| n.trim().parse().unwrap())
        .collect()
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().chain(b).all(|n| n.is_finite()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn ker_nn_fmt_check_strict_and_tests() {
    let fixture = Fixture::new();
    let nn = fixture.stage("ker-nn");
    success(&fixture.ker(&["fmt", "--check"], &nn, &[]));
    success(&fixture.ker(&["check", "--strict"], &nn, &[]));
    let audit = success(&fixture.ker(&["audit", "--json"], &nn, &[]));
    assert!(audit.contains("\"program\": []"), "{audit}");
    assert!(audit.contains("\"native\": null"), "{audit}");
    let eval = success(&fixture.ker(&["test", "--no-cache"], &nn, &[]));
    assert!(eval.contains("4 passed (0 cached), 0 failed"), "{eval}");

    // The v1.2 test command uses the evaluator for pure test blocks and
    // accepts no --eval/--native-only/--asan flags. Run the same bodies
    // through a native package entry point to exercise ASan and exit stats.
    fs::write(
        nn.join("src/main.ker"),
        r#"
use ker_nn::bpe
use ker_nn::ops
use ker_nn::safetensors

fn main() {
  bpe::check_json_escapes()
  bpe::check_byte_mapping()
  safetensors::check_safetensors()
  ops::check_causal_loss()
}
"#,
    )
    .unwrap();
    let native = success(&fixture.ker(&["run", "--native-only", "--asan", "--stats"], &nn, &[]));
    assert_eq!(stat(&native, "live_bytes"), 0, "{native}");
}

#[test]
fn cross_entropy_matches_analytic_loss_and_logit_gradients() {
    let fixture = Fixture::new();
    let nn = fixture.stage("ker-nn");
    fs::write(nn.join("src/main.ker"), r#"
use ker_nn::ops

@kernel
total fn loss(x: Tensor[F32, (Fin[1], Fin[3])]) -> F32 {
  let y: Tensor[Float, (Fin[1], Fin[3])] = tensor::from_array([1.0, 0.0, 0.0])
  let one: Tensor[F32, Fin[1]] = tensor::ones()
  ops::cross_entropy_loss(x, tensor::cast_f32(y), one[0])
}

fn run() ! {DeviceOpen, Console, Throw[DeviceError]} {
  with cpu <- device::open("reference")
  let op = device::compile(cpu, ad::value_and_grad(loss))
  for row in [
    [0.0, 0.0, 0.0], [1e10, 1e10, 1e10], [-1e10, -1e10, -1e10],
    [1e10, 10000001024.0, 1e10], [3e38, -3e38, 3e38], [1.0, -1e50, 1.0],
    [1e50, 0.0, 0.0], [-1e50, -1e50, -1e50], [0.0, 0.0 / 0.0, 0.0],
  ] {
    let x: Tensor[F32, (Fin[1], Fin[3])] = tensor::cast_f32(tensor::from_array(row))
    let (l, g) = ad::value_and_grad(loss)(x)
    let (dl, dg) = op(device::to_device(cpu, x))
    println(show(loss(x)))
    println(show(l))
    println(show(tensor::to_array(g)))
    println(show(tensor::reduce_sum(device::to_host(cpu, dl))))
    println(show(tensor::to_array(device::to_host(cpu, dg))))
  }
}
fn main() ! {DeviceOpen, Console} {
  handle { run() } { throw(e) => println(show(e)), }
}
"#).unwrap();
    let equal = (3.0_f64.ln(), [-2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
    let tie = (2.0_f64.ln(), [-0.5, 0.0, 0.5]);
    let invalid = (f64::NAN, [f64::NAN; 3]);
    let expected = [
        equal, equal, equal, (1024.0, [-1.0, 1.0, 0.0]), tie, tie,
        invalid, invalid, invalid,
    ];
    for mode in ["--eval", "--native-only"] {
        let out = success(&fixture.ker(&["run", mode], &nn, &[]));
        let mut lines = out.lines();
        for (loss, grad) in expected {
            let check = |actual: &str, want: f64| {
                let value: f64 = actual.trim().parse().unwrap();
                assert!(
                    (value - want).abs() < 2e-7 || (want.is_nan() && value.is_nan()),
                    "{mode} expected {want}, got {value}\n{out}"
                );
            };
            check(lines.next().unwrap(), loss);
            for _ in 0..2 {
                check(lines.next().unwrap(), loss);
                let row = lines.next().unwrap().trim_matches(['[', ']']);
                let values: Vec<_> = row.split(',').collect();
                assert_eq!(values.len(), grad.len());
                for (entry, want) in values.iter().zip(grad) {
                    check(entry, want);
                }
            }
        }
        assert_eq!(lines.next(), None);
    }
}

fn tiny_fixture(path: &Path) {
    fs::create_dir(path).unwrap();
    let mut vocab = vec![
        "a".into(),
        "b".into(),
        "ab".into(),
        "Ġ".into(),
        "Ġab".into(),
        "Ċ".into(),
    ];
    vocab.extend(
        (b'!'..=b'~')
            .filter(|&b| b != b'a' && b != b'b')
            .take(58)
            .map(|b| char::from(b).to_string()),
    );
    let json = vocab
        .iter()
        .enumerate()
        .map(|(i, k)| format!("{k:?}:{i}"))
        .collect::<Vec<_>>()
        .join(",");
    fs::write(path.join("vocab.json"), format!("{{{json}}}")).unwrap();
    fs::write(path.join("merges.txt"), "#version: 0.2\na b\nĠ ab\n").unwrap();

    let mut tensors = vec![
        ("wte.weight".to_string(), vec![64, 16]),
        ("wpe.weight".to_string(), vec![8, 16]),
        ("ln_f.weight".to_string(), vec![16]),
        ("ln_f.bias".to_string(), vec![16]),
    ];
    for i in 0..2 {
        for (name, dims) in [
            ("ln_1.weight", vec![16]),
            ("ln_1.bias", vec![16]),
            ("attn.c_attn.weight", vec![16, 48]),
            ("attn.c_attn.bias", vec![48]),
            ("attn.c_proj.weight", vec![16, 16]),
            ("attn.c_proj.bias", vec![16]),
            ("ln_2.weight", vec![16]),
            ("ln_2.bias", vec![16]),
            ("mlp.c_fc.weight", vec![16, 64]),
            ("mlp.c_fc.bias", vec![64]),
            ("mlp.c_proj.weight", vec![64, 16]),
            ("mlp.c_proj.bias", vec![16]),
        ] {
            tensors.push((format!("h.{i}.{name}"), dims));
        }
    }
    let mut header = Vec::new();
    let mut payload = Vec::new();
    let mut seed = 42_u32;
    for (name, dims) in tensors {
        let start = payload.len();
        for _ in 0..dims.iter().product::<usize>() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let random = ((seed >> 24) as f32 - 127.5) / 1024.0;
            let value = if name.contains("ln_") && name.ends_with(".weight") {
                1.0 + random
            } else {
                random
            };
            payload.extend(value.to_le_bytes());
        }
        let end = payload.len();
        header.push(format!(
            "{name:?}:{{\"dtype\":\"F32\",\"shape\":{dims:?},\"data_offsets\":[{start},{end}]}}"
        ));
    }
    let mut json = format!("{{{}}}", header.join(","));
    while json.len() % 8 != 0 {
        json.push(' ');
    }
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json.as_bytes());
    file.extend(payload);
    fs::write(path.join("model.safetensors"), file).unwrap();
}

#[cfg(target_os = "macos")]
fn stage_metal(package: &Path) -> bool {
    let root = Path::new(ROOT);
    let plugin = std::env::var_os("KER_NN_GPT_METAL_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("plugins/build/libker_metal.dylib"));
    if !plugin.is_file() {
        assert!(
            std::env::var_os("KER_NN_GPT_METAL_PLUGIN").is_none(),
            "missing requested Metal plugin {plugin:?}"
        );
        eprintln!("Metal plugin was not built; CPU checks ran");
        return false;
    }
    let manifest = root.join("plugins/ker_metal/ker_metal.accel.toml");
    let pin = |path: &Path| {
        let path = path.canonicalize().unwrap();
        let digest = sha256_hex(&fs::read(&path).unwrap());
        (path.to_string_lossy().into_owned(), digest)
    };
    let (plugin, plugin_digest) = pin(&plugin);
    let (manifest, manifest_digest) = pin(&manifest);
    fs::write(
        package.join("ker.caps"),
        format!(
            "[device.metal]\nplugin = {plugin:?}\ndigest = \"sha256:{plugin_digest}\"\nmanifest = {manifest:?}\nmanifest_digest = \"sha256:{manifest_digest}\"\nabi = 1\ntarget = \"metal:0\"\n"
        ),
    )
    .unwrap();
    true
}

#[cfg(not(target_os = "macos"))]
fn stage_metal(_: &Path) -> bool {
    false
}

fn metal_output(output: &Output) -> Option<String> {
    if !output.status.success()
        && String::from_utf8_lossy(&output.stderr).contains("no Metal GPU device available")
        && std::env::var_os("KER_NN_GPT_METAL_PLUGIN").is_none()
    {
        eprintln!("Metal runner has no GPU; CPU checks ran");
        return None;
    }
    let out = success(output);
    assert!(field(&out, "device").starts_with("ker-metal-"), "{out}");
    Some(out)
}

fn stage_gpt(fixture: &Fixture, main: &str) -> PathBuf {
    fixture.stage("ker-nn");
    let gpt = fixture.stage("ker-gpt");
    fs::write(gpt.join("src/main.ker"), main).unwrap();
    gpt
}

const TINY: &str = r#"
use ker_gpt::tiny

fn main() {
  let a = args()
  if a[0] == "host" {
    tiny::run_host(a[1], "ab ab")
  } else {
    with gpu <- device::open("BACKEND")
    tiny::run_device(gpu, a[1], "ab ab")
  }
}
"#;

fn check_tiny(expected: &str, actual: &str) {
    for key in ["prompt_ids", "generated_ids", "generated_text"] {
        assert_eq!(field(expected, key), field(actual, key), "{actual}");
    }
    let expected = vector::<f64>(expected, "logits");
    let actual = vector::<f64>(actual, "logits");
    assert_eq!(expected.len(), 64);
    let difference = max_diff(&expected, &actual);
    assert!(difference < 1e-5, "tiny logits differ by {difference}");
}

#[test]
fn ker_gpt_tiny_safetensors_bpe_and_metal_parity() {
    let fixture = Fixture::new();
    let data = fixture.0.join("weights");
    tiny_fixture(&data);
    let dir = data.to_str().unwrap();
    let gpt = stage_gpt(&fixture, &TINY.replace("BACKEND", "reference"));
    let host = success(&fixture.ker(&["run", "--eval"], &gpt, &["host", dir]));
    assert_eq!(vector::<i64>(&host, "prompt_ids"), [2, 4]);
    assert_eq!(vector::<i64>(&host, "generated_ids").len(), 3);
    for mode in ["host", "reference"] {
        let native = success(&fixture.ker(
            &["run", "--native-only", "--asan", "--stats"],
            &gpt,
            &[mode, dir],
        ));
        empty_heap(&native);
        check_tiny(&host, &native);
    }
    let reference = success(&fixture.ker(&["run", "--eval"], &gpt, &["reference", dir]));
    assert!(field(&reference, "device").starts_with("ker-reference-"));
    check_tiny(&host, &reference);
    if stage_metal(&gpt) {
        fs::write(gpt.join("src/main.ker"), TINY.replace("BACKEND", "metal")).unwrap();
        let metal = fixture.ker(
            &["run", "--native-only", "--asan", "--stats"],
            &gpt,
            &["metal", dir],
        );
        if let Some(metal) = metal_output(&metal) {
            empty_heap(&metal);
            check_tiny(&host, &metal);
        }
    }
}

const TRAIN: &str = r#"
use ker_gpt::nanogpt_train

fn main() {
  with gpu <- device::open("BACKEND")
  nanogpt_train::run(gpu)
}
"#;

fn losses(out: &str) -> Vec<f64> {
    let losses: Vec<f64> = out
        .lines()
        .filter_map(|line| line.strip_prefix("step "))
        .enumerate()
        .map(|(i, row)| {
            let (step, value) = row.split_once(" loss ").unwrap();
            assert_eq!(step.parse::<usize>().unwrap(), i);
            value.parse().unwrap()
        })
        .collect();
    assert_eq!(losses.len(), 50);
    assert!(losses.iter().all(|n| n.is_finite() && *n >= 0.0), "{out}");
    assert!(losses[49] < losses[0] * 0.5, "{out}");
    assert_eq!(stat(out, "device_donations"), 150, "{out}");
    empty_heap(out);
    losses
}

#[test]
fn ker_gpt_nanogpt_adamw_training_convergence_and_metal_parity() {
    let fixture = Fixture::new();
    let gpt = stage_gpt(&fixture, &TRAIN.replace("BACKEND", "reference"));
    let reference = success(&fixture.ker(&["run", "--native-only", "--stats"], &gpt, &[]));
    assert!(field(&reference, "device").starts_with("ker-reference-"));
    let reference = losses(&reference);
    if stage_metal(&gpt) {
        fs::write(gpt.join("src/main.ker"), TRAIN.replace("BACKEND", "metal")).unwrap();
        let metal = fixture.ker(&["run", "--native-only", "--stats"], &gpt, &[]);
        if let Some(metal) = metal_output(&metal) {
            assert_eq!(stat(&metal, "device_donation_misses"), 0, "{metal}");
            let metal = losses(&metal);
            let difference = max_diff(&reference[..3], &metal[..3]);
            assert!(
                difference < 1e-4,
                "steps 0–2 Metal loss differs by {difference}"
            );
            eprintln!("steps 0–2 Metal loss max_abs_diff={difference}");
        }
    }
}
