//! v1.1 `std::device`: what a program's accelerator use carries from the
//! checker to both back ends.
//!
//! * **Pins** ([`DevicePin`]): every device a program opens other than the
//!   built-in `"reference"` CPU oracle must be pinned in the root's
//!   `ker.caps` (`[device.<name>]`: plugin, manifest and optional PJRT
//!   provider, each by SHA-256). The checker reads and verifies the
//!   manifest and plugin digests and parses the manifest (`.accel.toml`)
//!   once, at build time, so neither back end reads the environment: the
//!   evaluator checks a kernel's dtypes against the manifest and runs it on
//!   the CPU tensor oracle; native code bakes the pins into a static
//!   `KtDevicePin[]` that `rt_device` re-verifies before `dlopen`.
//! * **Kernel specs** ([`DeviceKernelSpec`]): each `device::compile`d
//!   kernel's StableHLO, emitted and validated at compile time, with its
//!   SHA-256, input / output counts, index guard and alias pairs.

use std::path::{Path, PathBuf};

use crate::tensor::DType;

/// The accelerator ABI this compiler speaks (`KER_ACCEL_ABI_MAJOR`).
pub const ACCEL_ABI_VERSION: u32 = 1;

/// The built-in deterministic CPU oracle (needs no pin).
pub const REFERENCE_DEVICE: &str = crate::pkg::caps::REFERENCE_DEVICE;

/// A program's device use (empty when it opens no device).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DeviceUnit {
    /// The program performs `std::device` operations (native code then
    /// includes `rt_device.h` and links `rt_device`).
    pub used: bool,
    /// The device names `device::open` is called with, sorted.
    pub names: Vec<String>,
    /// The pinned devices among them (from the root's `ker.caps`).
    pub pins: Vec<DevicePin>,
    /// One spec per compiled kernel, by key.
    pub kernels: Vec<DeviceKernelSpec>,
}

impl DeviceUnit {
    pub fn pin(&self, name: &str) -> Option<&DevicePin> {
        self.pins.iter().find(|p| p.name == name)
    }

    pub fn kernel(&self, key: &str) -> Option<&DeviceKernelSpec> {
        self.kernels.iter().find(|k| k.key == key)
    }

    /// Every device opened is the deterministic CPU oracle or a pin whose
    /// verified manifest declares `deterministic_cpu = true` (never the
    /// `ker.caps` target string): a test using only these is hermetic and
    /// cacheable.
    pub fn deterministic(&self) -> bool {
        self.names.iter().all(|n| n == REFERENCE_DEVICE || self.pin(n).is_some_and(|p| p.manifest.deterministic_cpu))
    }
}

/// One verified `[device.<name>]` pin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DevicePin {
    pub name: String,
    /// Absolute paths, resolved against the application root.
    pub plugin_path: String,
    /// 64 lowercase hex digits (no `sha256:` prefix).
    pub plugin_sha256: String,
    pub manifest_path: String,
    pub manifest_sha256: String,
    pub provider_path: Option<String>,
    pub provider_sha256: Option<String>,
    pub target: String,
    pub abi_major: u32,
    /// The parsed manifest.
    pub manifest: AccelManifest,
}

/// A plugin's capability manifest (`<plugin>.accel.toml`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AccelManifest {
    /// The capability string the plugin reports (`KerAccelV1::caps`).
    pub caps: Option<String>,
    /// Supported dtypes (`f64`, `f32`, `f16`, `bf16`, `i64`, `i32`, `bool`).
    pub dtypes: Vec<String>,
    /// StableHLO ops the plugin cannot run (none listed: all of them).
    pub unsupported_ops: Vec<String>,
    /// `fast-v1` (reassociating, F32-accumulated half precision) or absent.
    pub numerics: Option<String>,
    pub acc_f16: Option<String>,
    pub acc_bf16: Option<String>,
    /// The target the plugin serves (`metal:0`, `pjrt:cpu_ref`); a pin's
    /// `ker.caps` target must equal it.
    pub target: Option<String>,
    /// The plugin computes deterministically on the CPU (bit-identical
    /// across runs), so tests on it stay hermetic and cacheable.
    pub deterministic_cpu: bool,
}

impl AccelManifest {
    pub fn supports(&self, d: DType) -> bool {
        self.dtypes.iter().any(|x| x == dtype_name(d))
    }
}

/// The manifest spelling of a dtype.
pub fn dtype_name(d: DType) -> &'static str {
    match d {
        DType::F64 => "f64",
        DType::F32 => "f32",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::I64 => "i64",
        DType::I32 => "i32",
        DType::Bool => "bool",
    }
}

/// Parse an `.accel.toml` manifest. Its keys may sit at the top level or in
/// one `[accel]` section; `dtypes` is required.
pub fn parse_accel_manifest(file: &str, text: &str) -> Result<AccelManifest, String> {
    use crate::pkg::manifest::{parse_toml, TomlVal};
    let doc = parse_toml(file, text).map_err(|e| e.to_string())?;
    let mut m = AccelManifest::default();
    let mut saw_dtypes = false;
    for (sec, s) in &doc.sections {
        if !(sec.is_empty() || sec == "accel") {
            continue;
        }
        for (k, e) in &s.entries {
            let st = |v: &TomlVal| v.as_str().map(str::to_string).ok_or_else(|| format!("{file}: `{k}` must be a string"));
            let arr = |v: &TomlVal| match v {
                TomlVal::Array(xs) => xs.iter().map(|x| x.as_str().map(str::to_string).ok_or_else(|| format!("{file}: `{k}` must be an array of strings"))).collect::<Result<Vec<_>, _>>(),
                _ => Err(format!("{file}: `{k}` must be an array of strings")),
            };
            match k.as_str() {
                "caps" => m.caps = Some(st(&e.val)?),
                "dtypes" => {
                    saw_dtypes = true;
                    for d in arr(&e.val)? {
                        let d = d.to_ascii_lowercase();
                        if !matches!(d.as_str(), "f64" | "f32" | "f16" | "bf16" | "i64" | "i32" | "bool") {
                            return Err(format!("{file}: unknown dtype `{d}` in `dtypes`"));
                        }
                        m.dtypes.push(d);
                    }
                }
                "unsupported_ops" => m.unsupported_ops = arr(&e.val)?,
                "numerics" => m.numerics = Some(st(&e.val)?),
                "acc_f16" => m.acc_f16 = Some(st(&e.val)?),
                "acc_bf16" => m.acc_bf16 = Some(st(&e.val)?),
                "target" => m.target = Some(st(&e.val)?),
                "deterministic_cpu" => match e.val {
                    TomlVal::Bool(b) => m.deterministic_cpu = b,
                    _ => return Err(format!("{file}: `deterministic_cpu` must be true or false")),
                },
                // Descriptive keys a plugin may carry (name, abi, version).
                _ => {}
            }
        }
    }
    if !saw_dtypes {
        return Err(format!("{file}: the manifest must list its `dtypes`"));
    }
    if m.target.is_none() {
        return Err(format!("{file}: the manifest must declare the `target` its plugin serves"));
    }
    m.dtypes.sort();
    m.dtypes.dedup();
    Ok(m)
}

/// The application root a program's `ker.caps` lives in: the nearest
/// directory at or above the entry file holding a `ker.toml`, else the
/// entry file's own directory.
pub fn caps_root(entry: &Path) -> PathBuf {
    let start = entry.parent().map(Path::to_path_buf).unwrap_or_default();
    let start = if start.as_os_str().is_empty() { PathBuf::from(".") } else { start };
    let mut dir = start.clone();
    loop {
        if dir.join(crate::pkg::manifest::MANIFEST_FILE).is_file() {
            return dir;
        }
        match dir.parent() {
            Some(p) if !p.as_os_str().is_empty() => dir = p.to_path_buf(),
            _ => return start,
        }
    }
}

/// A pin failure: its diagnostic code and message.
pub type PinError = (&'static str, String);

fn hex_of(digest: &str) -> String {
    digest.strip_prefix("sha256:").unwrap_or(digest).to_string()
}

/// Verify and load the pins of the non-reference devices in `names` from
/// the `ker.caps` at `root` (each plugin, manifest and provider is read
/// and checked against its digest, and the manifest parsed).
pub fn load_pins(root: &Path, names: &[String]) -> Result<Vec<DevicePin>, Vec<PinError>> {
    let wanted: Vec<&String> = names.iter().filter(|n| n.as_str() != REFERENCE_DEVICE).collect();
    if wanted.is_empty() {
        return Ok(Vec::new());
    }
    let caps_path = root.join(crate::pkg::caps::CAPS_FILE);
    let caps = if caps_path.is_file() {
        match std::fs::read_to_string(&caps_path).map_err(|e| e.to_string()).and_then(|t| crate::pkg::caps::parse_caps(&t).map_err(|e| e.to_string())) {
            Ok(c) => c,
            Err(m) => return Err(vec![("E_CAPS_SYNTAX", m)]),
        }
    } else {
        crate::pkg::caps::CapsFile::default()
    };
    let mut pins = Vec::new();
    let mut errs = Vec::new();
    for n in wanted {
        let Some(spec) = caps.devices.get(n.as_str()) else {
            errs.push(("E_DEVICE_PLUGIN_UNPINNED", format!("device \"{n}\" is not pinned: add a [device.{n}] section (plugin, digest, manifest, manifest_digest, abi, target) to {}", caps_path.display())));
            continue;
        };
        match load_pin(root, spec) {
            Ok(p) => pins.push(p),
            Err(e) => errs.push(e),
        }
    }
    if errs.is_empty() {
        Ok(pins)
    } else {
        Err(errs)
    }
}

/// v1.2: verify and load every `[device.<name>]` pin declared in the `ker.caps`
/// at `root` (returning `Ok(vec![])` when no `ker.caps` file exists). Used by
/// `ker build --shared` so a shared library exposing `@kernel`s / `KerDeviceSession`
/// carries all verified device pins from the project root without needing a
/// Ker-side `device::open("metal")` literal.
pub fn load_all_pins(root: &Path) -> Result<Vec<DevicePin>, Vec<PinError>> {
    let caps_path = root.join(crate::pkg::caps::CAPS_FILE);
    if !caps_path.is_file() {
        return Ok(Vec::new());
    }
    let caps = match std::fs::read_to_string(&caps_path)
        .map_err(|e| e.to_string())
        .and_then(|t| crate::pkg::caps::parse_caps(&t).map_err(|e| e.to_string()))
    {
        Ok(c) => c,
        Err(m) => return Err(vec![("E_CAPS_SYNTAX", m)]),
    };
    let mut pins = Vec::new();
    let mut errs = Vec::new();
    for (name, spec) in &caps.devices {
        if name == REFERENCE_DEVICE {
            continue;
        }
        match load_pin(root, spec) {
            Ok(p) => pins.push(p),
            Err(e) => errs.push(e),
        }
    }
    if errs.is_empty() {
        Ok(pins)
    } else {
        Err(errs)
    }
}

fn resolve(root: &Path, p: &str) -> PathBuf {
    let path = Path::new(p);
    let abs = if path.is_absolute() { path.to_path_buf() } else { root.join(path) };
    std::path::absolute(&abs).unwrap_or(abs)
}

/// Read `p` and check it hashes to `digest`.
fn verified(root: &Path, p: &str, digest: &str, what: &str, code: &'static str) -> Result<(PathBuf, Vec<u8>), PinError> {
    let path = resolve(root, p);
    let bytes = std::fs::read(&path).map_err(|e| ("E_DEVICE_PLUGIN_MISSING", format!("cannot read the pinned {what} {}: {e}", path.display())))?;
    let got = crate::sha256::sha256_hex(&bytes);
    if got != hex_of(digest) {
        return Err((code, format!("the pinned {what} {} has SHA-256 {got}, but ker.caps pins {}", path.display(), hex_of(digest))));
    }
    Ok((path, bytes))
}

fn load_pin(root: &Path, spec: &crate::pkg::caps::DeviceSpec) -> Result<DevicePin, PinError> {
    let (mpath, mbytes) = verified(root, &spec.manifest, &spec.manifest_digest, "manifest", "E_DEVICE_MANIFEST_DIGEST_MISMATCH")?;
    let text = String::from_utf8(mbytes).map_err(|_| ("E_DEVICE_MANIFEST_INVALID", format!("the manifest {} is not UTF-8", mpath.display())))?;
    let manifest = parse_accel_manifest(&mpath.display().to_string(), &text).map_err(|m| ("E_DEVICE_MANIFEST_INVALID", m))?;
    // The pin's target is a claim about the plugin; the verified manifest
    // is what the plugin says it serves. They must agree.
    if manifest.target.as_deref() != Some(spec.target.as_str()) {
        return Err((
            "E_DEVICE_TARGET_MISMATCH",
            format!(
                "ker.caps pins device \"{}\" with target \"{}\", but its verified manifest {} declares target \"{}\"",
                spec.name,
                spec.target,
                mpath.display(),
                manifest.target.as_deref().unwrap_or("")
            ),
        ));
    }
    let (ppath, _) = verified(root, &spec.plugin, &spec.digest, "plugin", "E_DEVICE_PLUGIN_DIGEST_MISMATCH")?;
    let provider = match (&spec.provider, &spec.provider_digest) {
        (Some(p), Some(d)) => Some(verified(root, p, d, "provider", "E_DEVICE_PLUGIN_DIGEST_MISMATCH")?.0),
        _ => None,
    };
    Ok(DevicePin {
        name: spec.name.clone(),
        plugin_path: ppath.display().to_string(),
        plugin_sha256: hex_of(&spec.digest),
        manifest_path: mpath.display().to_string(),
        manifest_sha256: hex_of(&spec.manifest_digest),
        provider_path: provider.map(|p| p.display().to_string()),
        provider_sha256: spec.provider_digest.as_deref().map(hex_of),
        target: spec.target.clone(),
        abi_major: spec.abi as u32,
        manifest,
    })
}

/// One compiled kernel, baked at compile time.
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceKernelSpec {
    /// The kernel's function (`grad:` / `value_and_grad:` for a derivative).
    pub key: String,
    /// Validated StableHLO MLIR text.
    pub mlir: String,
    /// SHA-256 of `mlir` (64 lowercase hex digits).
    pub sha256: String,
    /// Flattened inputs and user outputs: dtype and static dims.
    pub inputs: Vec<(DType, Vec<usize>)>,
    pub outputs: Vec<(DType, Vec<usize>)>,
    /// The module returns a trailing `tensor<i1>` index-validity guard.
    pub has_guard: bool,
    /// Guarded gathers and scatters.
    pub guarded_ops: usize,
    /// (input, output) buffers a run may reuse in place: each input paired
    /// with the first unused output of the same dtype and static shape.
    pub aliases: Vec<(u32, u32)>,
    /// v1.1-rc2: every dtype any value in the module has (intermediates,
    /// casts and constants included).
    pub module_dtypes: Vec<DType>,
    /// The StableHLO ops the module uses (`add`, `dot_general`, ...).
    pub ops: Vec<String>,
}

impl DeviceKernelSpec {
    pub fn n_inputs(&self) -> u32 {
        self.inputs.len() as u32
    }

    pub fn n_user_outputs(&self) -> u32 {
        self.outputs.len() as u32
    }

    /// The dtypes the kernel computes in: its inputs and outputs and every
    /// value inside the module.
    pub fn dtypes(&self) -> Vec<DType> {
        let mut v: Vec<DType> = Vec::new();
        for d in self.inputs.iter().chain(self.outputs.iter()).map(|(d, _)| d).chain(&self.module_dtypes) {
            if !v.contains(d) {
                v.push(*d);
            }
        }
        v
    }
}

/// Alias pairs: input `i` → the first output not yet taken with the same
/// dtype and static shape.
pub fn alias_pairs(inputs: &[(DType, Vec<usize>)], outputs: &[(DType, Vec<usize>)]) -> Vec<(u32, u32)> {
    let mut used = vec![false; outputs.len()];
    let mut out = Vec::new();
    for (i, x) in inputs.iter().enumerate() {
        if let Some(j) = (0..outputs.len()).find(|j| !used[*j] && outputs[*j] == *x) {
            used[j] = true;
            out.push((i as u32, j as u32));
        }
    }
    out
}
