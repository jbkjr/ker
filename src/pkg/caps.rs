//! `ker.caps` capability grants and `trust.ker` audited foreign wrappers.
//!
//! **ker.caps.** A dependency gets no capability unless the root package
//! grants it. Each grant pins the dependency's `ker.lock` digest
//! (`E_CAPS_DIGEST_MISMATCH` when it differs, so an upgraded or tampered
//! dependency never inherits an older grant), lists capabilities, and
//! attenuates the scoped ones: file-system capabilities reach only the
//! listed directories and `Net` only the listed hosts (deny by default).
//!
//! ```text
//! [grant.http_client]
//! digest = "sha256:..."
//! caps = ["Net", "Clock"]
//! net_hosts = ["api.example.com", "*.cdn.example.com"]
//! read_dirs = ["data"]
//! write_dirs = ["out/cache"]
//!
//! [grant.config_loader]
//! digest = "sha256:..."
//! caps = ["Env", "Args"]
//! env_vars = ["HOME", "APP_MODE"]
//! ```
//!
//! v1.2: `Env` is scoped by `env_vars`, exact case-sensitive names (no
//! wildcards); an `Env` grant without names reads no variable. `Args` is a
//! plain boolean grant.
//!
//! **trust.ker.** Each `trusted pure` foreign wrapper is pinned to the
//! symbol it wraps, the digest of the foreign library, the digest of the
//! wrapper's own source, a reviewer and a note. A wrapper whose library or
//! source changed since review is rejected (`E_TRUST_DIGEST_MISMATCH`).
//!
//! ```text
//! trusted pure fast_sqrt {
//!   symbol = "sqrt"
//!   foreign_lib_digest = "sha256:..."
//!   source_digest = "sha256:..."
//!   reviewer = "jack"
//!   note = "libm sqrt: pure, total on all doubles"
//! }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Component, Path};

use super::lock::Lockfile;
use super::manifest::{parse_toml, toml_quote, toml_str_array, valid_package_name, want_str, want_str_array, TomlVal};
use super::{is_sha256_digest, PkgError, PkgResult};

pub const CAPS_FILE: &str = "ker.caps";
pub const TRUST_FILE: &str = "trust.ker";

// ===========================================================================
// Capabilities
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Capability {
    ReadFS,
    WriteFS,
    ReadDir,
    WriteDir,
    Net,
    Clock,
    Rand,
    Env,
    Console,
    Foreign,
    /// `RuntimeStats` (allocation counters): observes the runtime, so a
    /// dependency needs a grant like any other host effect (audit F-L2).
    RuntimeStats,
    /// `NativeFFI` (v0.6): the package ships C code or links a C library
    /// (a non-empty `[native]` table). C runs with the whole process's
    /// authority, outside every Ker guarantee, so a consumer must grant it
    /// explicitly: no effect row can show what C code does.
    NativeFFI,
    /// `Process` (v0.6): spawning a program (`std::process`, argv only,
    /// never a shell).
    Process,
    /// `Sync` (v0.6-rc2): the `std::shared` cells, mutable state whose
    /// value depends on when other code swapped it.
    Sync,
    /// `Device` (v1.1): accelerator sessions (`DeviceOpen` and the scoped
    /// `Device@d`). A plugin is native code with the process's authority,
    /// so `ker audit` reports it as non-erasable `Foreign` TCB; any device
    /// but the built-in "reference" oracle is pinned in `[device.<name>]`.
    Device,
    /// `Args` (v1.2): reading the command-line arguments. Not scoped; the
    /// grant is all-or-nothing and `ker audit` lists it.
    Args,
}

impl Capability {
    pub const ALL: [Capability; 16] = [
        Capability::ReadFS,
        Capability::WriteFS,
        Capability::ReadDir,
        Capability::WriteDir,
        Capability::Net,
        Capability::Clock,
        Capability::Rand,
        Capability::Env,
        Capability::Console,
        Capability::Foreign,
        Capability::RuntimeStats,
        Capability::NativeFFI,
        Capability::Process,
        Capability::Sync,
        Capability::Device,
        Capability::Args,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Capability::ReadFS => "ReadFS",
            Capability::WriteFS => "WriteFS",
            Capability::ReadDir => "ReadDir",
            Capability::WriteDir => "WriteDir",
            Capability::Net => "Net",
            Capability::Clock => "Clock",
            Capability::Rand => "Rand",
            Capability::Env => "Env",
            Capability::Console => "Console",
            Capability::Foreign => "Foreign",
            Capability::RuntimeStats => "RuntimeStats",
            Capability::NativeFFI => "NativeFFI",
            Capability::Process => "Process",
            Capability::Sync => "Sync",
            Capability::Device => "Device",
            Capability::Args => "Args",
        }
    }

    pub fn parse(s: &str) -> Option<Capability> {
        Capability::ALL.iter().copied().find(|c| c.as_str() == s)
    }

    /// Capabilities scoped by directory lists.
    pub fn is_path_scoped(self) -> bool {
        matches!(self, Capability::ReadFS | Capability::WriteFS | Capability::ReadDir | Capability::WriteDir)
    }

    pub fn writes(self) -> bool {
        matches!(self, Capability::WriteFS | Capability::WriteDir)
    }
}

impl fmt::Display for Capability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The capability an effect label requires, if it is a host capability.
/// `Stdout`, `Stderr` and `Stdin` (and their alias `Console`) map to
/// `Console`; scoped instances (`ReadDir@s`) map to their base effect.
/// `NativeFFI` is never an effect: it comes from a package's `[native]`
/// table ([`native_ffi_requirement`]), so no effect label maps to it.
pub fn capability_for_effect(label: &str) -> Option<Capability> {
    let base = label.split('@').next().unwrap_or(label);
    // A standard-library module's host effect (`std::process::Process`)
    // maps like its bare name.
    let base = match base.strip_prefix("std::").and_then(|r| r.split_once("::")) {
        Some((_, name)) => name,
        None => base,
    };
    match base {
        "Stdout" | "Stderr" | "Stdin" | "Console" => Some(Capability::Console),
        "NativeFFI" => None,
        // v1.1: opening a session and running on it (`Device@d`).
        "DeviceOpen" => Some(Capability::Device),
        other => Capability::parse(other),
    }
}

/// The capability a package's `[native]` table requires: `NativeFFI` when
/// it declares any C source, header, include directory, library or
/// pkg-config name.
pub fn native_ffi_requirement(spec: Option<&super::manifest::NativeSpec>) -> Option<Capability> {
    spec.filter(|s| s.requires_native_ffi()).map(|_| Capability::NativeFFI)
}

/// [`capability_for_effect`], also expanding the standard row alias `FS`
/// (written in source type annotations).
pub fn capabilities_for_label(label: &str) -> Vec<Capability> {
    match label.split('@').next().unwrap_or(label) {
        "FS" => vec![Capability::ReadFS, Capability::WriteFS],
        _ => capability_for_effect(label).into_iter().collect(),
    }
}

/// One `[grant.<dep>]` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grant {
    pub dep: String,
    pub dep_digest: String,
    pub caps: BTreeSet<Capability>,
    pub read_dirs: Option<Vec<String>>,
    pub write_dirs: Option<Vec<String>>,
    pub net_hosts: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapsFile {
    pub grants: BTreeMap<String, Grant>,
    /// v1.1: `[device.<name>]` plugin pins, by device name.
    pub devices: BTreeMap<String, DeviceSpec>,
    /// v1.1: each grant's `devices = [...]` (the pinned devices the
    /// dependency may open), by dependency.
    pub grant_devices: BTreeMap<String, Vec<String>>,
    /// v1.2: each `Env` grant's `env_vars = [...]` (the exact variable
    /// names the dependency may read), by dependency. An `Env` grant with
    /// no entry here reads nothing (deny by default).
    pub grant_env_vars: BTreeMap<String, Vec<String>>,
}

/// v1.1: one `[device.<name>]` section: the accelerator plugin a device
/// name opens, pinned by digest, with its capability manifest.
///
/// ```text
/// [device.metal]
/// plugin = "plugins/ker_metal/libker_metal.dylib"
/// digest = "sha256:..."
/// manifest = "plugins/ker_metal/ker_metal.accel.toml"
/// manifest_digest = "sha256:..."
/// abi = 1
/// target = "metal:0"
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceSpec {
    pub name: String,
    /// Paths are relative to the application root (or absolute).
    pub plugin: String,
    pub digest: String,
    pub manifest: String,
    pub manifest_digest: String,
    pub abi: i64,
    pub target: String,
    /// A PJRT provider library the host loader verifies and hands the plugin.
    pub provider: Option<String>,
    pub provider_digest: Option<String>,
}

/// The device every program may open without a pin: the deterministic CPU
/// tensor oracle built into the compiler and the runtime.
pub const REFERENCE_DEVICE: &str = "reference";

/// A valid device name: lowercase letters, digits and `_`, starting with a letter.
pub fn valid_device_name(n: &str) -> bool {
    n.chars().next().is_some_and(|c| c.is_ascii_lowercase()) && n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// A pinned path may not depend on the environment (`~`, `$VAR`) or
/// climb with `..`: the native loader walks the path component by component
/// and refuses `..`, so `--eval` must refuse it too (the same pin may not
/// load under one backend and fail under the other).
fn valid_pin_path(p: &str) -> bool {
    !p.is_empty()
        && !p.starts_with('~')
        && !p.contains('$')
        && !p.chars().any(char::is_control)
        && !p.contains('\\')
        && !Path::new(p).components().any(|c| c == Component::ParentDir)
}

fn parse_device(doc: &super::manifest::TomlDoc, name: &str, sec: &super::manifest::TomlSection, sec_name: &str) -> PkgResult<DeviceSpec> {
    if !valid_device_name(name) {
        return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, sec.line, sec.col, format!("invalid device name `{}` (lowercase letters, digits and `_`)", name)));
    }
    if name == REFERENCE_DEVICE {
        return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, sec.line, sec.col, "the \"reference\" device is built in and cannot be pinned to a plugin"));
    }
    for (k, e) in &sec.entries {
        if !matches!(k.as_str(), "plugin" | "digest" | "manifest" | "manifest_digest" | "abi" | "target" | "provider" | "provider_digest") {
            return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.key_line, e.key_col, format!("unknown key `{}` in [{}]", k, sec_name)));
        }
    }
    let need = |k: &str| sec.entries.get(k).ok_or_else(|| PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, sec.line, sec.col, format!("[{}] must set `{}`", sec_name, k)));
    let path = |k: &str| -> PkgResult<String> {
        let e = need(k)?;
        let p = want_str(doc, e, k)?.to_string();
        if !valid_pin_path(&p) {
            return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.line, e.col, format!("`{}` = {:?} must be a fixed path (no `~`, `$VAR`, `\\`, control characters or `..` component)", k, p)));
        }
        Ok(p)
    };
    let digest = |k: &str| -> PkgResult<String> {
        let e = need(k)?;
        let d = want_str(doc, e, k)?.to_string();
        if !is_sha256_digest(&d) {
            return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.line, e.col, format!("`{}` = {:?} is not a sha256: digest (64 lowercase hex digits)", k, d)));
        }
        Ok(d)
    };
    let abi_e = need("abi")?;
    let abi = match &abi_e.val {
        TomlVal::Int(n) => *n,
        other => return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, abi_e.line, abi_e.col, format!("`abi` must be an integer, found {}", other.type_name()))),
    };
    if abi != 1 {
        return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, abi_e.line, abi_e.col, format!("`abi` = {} is not a supported accelerator ABI (this compiler speaks ABI 1)", abi)));
    }
    let te = need("target")?;
    let target = want_str(doc, te, "target")?.to_string();
    if target.is_empty() || target.chars().any(|c| c.is_whitespace() || c.is_control() || c == '$') {
        return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, te.line, te.col, format!("`target` = {:?} is not a device target such as \"metal:0\"", target)));
    }
    let (provider, provider_digest) = match (sec.entries.contains_key("provider"), sec.entries.contains_key("provider_digest")) {
        (true, true) => (Some(path("provider")?), Some(digest("provider_digest")?)),
        (false, false) => (None, None),
        _ => return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, sec.line, sec.col, format!("[{}] must set both `provider` and `provider_digest`, or neither", sec_name))),
    };
    Ok(DeviceSpec { name: name.to_string(), plugin: path("plugin")?, digest: digest("digest")?, manifest: path("manifest")?, manifest_digest: digest("manifest_digest")?, abi, target, provider, provider_digest })
}

/// A concrete use of a capability by a dependency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapRequest<'a> {
    /// The effect itself (unscoped part of the check).
    Effect(Capability),
    /// A path for a path-scoped capability, relative to the application root.
    Path(Capability, &'a str),
    /// A network host (`host` or `host:port`).
    NetHost(&'a str),
}

/// Lexically normalize a relative path. `None` if it is absolute or
/// climbs above its root.
pub fn normalize_rel_path(p: &str) -> Option<Vec<String>> {
    let path = Path::new(p);
    if path.is_absolute() || p.contains('\\') || p.chars().any(char::is_control) {
        return None;
    }
    let mut out: Vec<String> = Vec::new();
    for c in path.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop()?;
            }
            Component::Normal(s) => out.push(s.to_string_lossy().to_string()),
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(out)
}

/// The IP address a host names literally: an IPv4 dotted quad, or an IPv6
/// literal written bare (`::1`) or bracketed (`[::1]`).
fn host_ip(h: &str) -> Option<std::net::IpAddr> {
    match h.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        Some(inner) => inner.parse::<std::net::Ipv6Addr>().ok().map(std::net::IpAddr::V6),
        None => h.parse().ok(),
    }
}

/// Whether a DNS label is numeric — all ASCII digits (decimal or octal) or
/// a `0x...` / `0X...` hex literal (which POSIX `inet_aton` / BSD
/// `getaddrinfo` may parse as an IPv4 component rather than a DNS TLD).
pub(crate) fn is_numeric_host_label(l: &str) -> bool {
    if l.is_empty() {
        return false;
    }
    if l.bytes().all(|c| c.is_ascii_digit()) {
        return true;
    }
    if let Some(hex) = l.strip_prefix("0x").or_else(|| l.strip_prefix("0X")) {
        return !hex.is_empty() && hex.bytes().all(|c| c.is_ascii_hexdigit());
    }
    false
}

/// Whether `host` matches a `net_hosts` pattern. IP literals compare as
/// addresses, so `[::1]`, `::1` and `0:0:0:0:0:0:0:1` are one host; a
/// `*.suffix` pattern matches any proper subdomain of a name (never an IP
/// literal or a numeric final label); any other name must be equal, ignoring
/// ASCII case. The C runtime's `kt_host_matches` is the same rule; both run
/// the cases of runtime/test_host_cases.h.
pub fn host_matches(pattern: &str, host: &str) -> bool {
    match (host_ip(pattern), host_ip(host)) {
        (Some(p), Some(h)) => return p == h,
        (_, Some(_)) => return false,
        _ => {}
    }
    let pattern = pattern.to_ascii_lowercase();
    let host = host.to_ascii_lowercase();
    match pattern.strip_prefix("*.") {
        Some(suffix) => {
            if host.rsplit('.').next().is_some_and(is_numeric_host_label) {
                return false;
            }
            host.len() > suffix.len() + 1 && host.ends_with(&format!(".{}", suffix))
        }
        None => host == pattern,
    }
}

/// The host part of a `NetHost` request, without an optional `:port`
/// (`api.example.com:443`, `[::1]:8080`). A bare IPv6 literal's colons are
/// part of the address, not a port.
fn net_request_host(h: &str) -> &str {
    let port_ok = |p: &str| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit());
    if h.starts_with('[') {
        return match h.split_once("]:") {
            Some((a, port)) if port_ok(port) => &h[..a.len() + 1],
            _ => h,
        };
    }
    match h.split_once(':') {
        Some((a, port)) if !port.contains(':') && port_ok(port) => a,
        _ => h,
    }
}

/// A valid `net_hosts` entry: a DNS name (at most 253 bytes; labels of
/// 1..=63 `[A-Za-z0-9-]` bytes without leading or trailing `-`; final label
/// neither all digits nor a `0x...` hex literal), optionally under a `*.`
/// wildcard, or an IPv4/IPv6 literal (bare or bracketed).
fn valid_host_pattern(h: &str) -> bool {
    if host_ip(h).is_some() {
        return true;
    }
    let body = h.strip_prefix("*.").unwrap_or(h);
    if body.is_empty() || body.len() > 253 {
        return false;
    }
    let mut last = "";
    for l in body.split('.') {
        let b = l.as_bytes();
        if b.is_empty()
            || b.len() > 63
            || b[0] == b'-'
            || b[b.len() - 1] == b'-'
            || !b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'-')
        {
            return false;
        }
        last = l;
    }
    !is_numeric_host_label(last)
}

impl Grant {
    fn dirs_for(&self, cap: Capability) -> Option<&[String]> {
        if cap.writes() {
            self.write_dirs.as_deref()
        } else {
            self.read_dirs.as_deref()
        }
    }

    /// Whether this grant covers `cap` on its own. A `ReadFS` grant also
    /// opens read directory handles (`ReadDir`), and a `WriteFS` grant
    /// writable ones (`WriteDir`), scoped by the same `read_dirs` /
    /// `write_dirs` (03-packages-and-tools: "a `ReadFS` (or `ReadDir`)
    /// grant opens a directory handle"; Fable rc3 Medium).
    pub fn allows(&self, cap: Capability) -> bool {
        self.caps.contains(&cap)
            || match cap {
                Capability::ReadDir => self.caps.contains(&Capability::ReadFS),
                Capability::WriteDir => self.caps.contains(&Capability::WriteFS),
                _ => false,
            }
    }

    /// Whether this grant covers every capability of `required` (a
    /// package's whole requirement). Besides [`Self::allows`], a standalone
    /// `ReadDir` (`WriteDir`) grant covers the `ReadFS` (`WriteFS`) that
    /// `fs::open_read_dir` (`open_write_dir`) is typed with, when the
    /// package does use directory handles: opening one is how the handle is
    /// minted. Such a grant still confines plain `read_file` (`write_file`)
    /// calls to nowhere at run time ([`super::scope::ScopePolicy`] scopes
    /// `ReadFS` only by a `ReadFS` grant), so it opens directory handles
    /// inside `read_dirs` (`write_dirs`) and nothing else.
    pub fn allows_in(&self, cap: Capability, required: &BTreeSet<Capability>) -> bool {
        self.allows(cap)
            || match cap {
                Capability::ReadFS => self.caps.contains(&Capability::ReadDir) && required.contains(&Capability::ReadDir),
                Capability::WriteFS => self.caps.contains(&Capability::WriteDir) && required.contains(&Capability::WriteDir),
                _ => false,
            }
    }
}

/// Parse `ker.caps` text.
pub fn parse_caps(text: &str) -> PkgResult<CapsFile> {
    let doc = parse_toml(CAPS_FILE, text)?;
    let mut grants = BTreeMap::new();
    let mut devices = BTreeMap::new();
    let mut grant_devices: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut grant_env_vars: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut device_lists = Vec::new();
    for (sec_name, sec) in &doc.sections {
        if sec_name.is_empty() {
            if let Some((k, e)) = sec.entries.iter().next() {
                return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.key_line, e.key_col, format!("`{}` must be inside a [grant.<dependency>] section", k)));
            }
            continue;
        }
        // v1.1: `[device.<name>]` pins an accelerator plugin.
        if let Some(name) = sec_name.strip_prefix("device.") {
            devices.insert(name.to_string(), parse_device(&doc, name, sec, sec_name)?);
            continue;
        }
        let Some(dep) = sec_name.strip_prefix("grant.") else {
            return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, sec.line, sec.col, format!("unknown section [{}] (expected [grant.<dependency>] or [device.<name>])", sec_name)));
        };
        if !valid_package_name(dep) {
            return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, sec.line, sec.col, format!("invalid dependency name `{}`", dep)));
        }
        for (k, e) in &sec.entries {
            if !matches!(k.as_str(), "digest" | "caps" | "read_dirs" | "write_dirs" | "net_hosts" | "devices" | "env_vars") {
                return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.key_line, e.key_col, format!("unknown key `{}` in [{}]", k, sec_name)));
            }
        }
        let de = sec
            .entries
            .get("digest")
            .ok_or_else(|| PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, sec.line, sec.col, format!("[{}] must pin the dependency's ker.lock `digest`", sec_name)))?;
        let dep_digest = want_str(&doc, de, "digest")?.to_string();
        if !is_sha256_digest(&dep_digest) {
            return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, de.line, de.col, format!("`{}` is not a sha256: digest", dep_digest)));
        }
        let opt_list = |k: &str| -> PkgResult<Option<Vec<String>>> { sec.entries.get(k).map(|e| want_str_array(&doc, e, k)).transpose() };
        let list = |k: &str| -> PkgResult<Vec<String>> { opt_list(k).map(Option::unwrap_or_default) };
        let mut caps = BTreeSet::new();
        if let Some(e) = sec.entries.get("caps") {
            for c in want_str_array(&doc, e, "caps")? {
                let cap = Capability::parse(&c).ok_or_else(|| PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.line, e.col, format!("unknown capability `{}`", c)))?;
                caps.insert(cap);
            }
        }
        let mut read_dirs = opt_list("read_dirs")?;
        let mut write_dirs = opt_list("write_dirs")?;
        let mut net_hosts = list("net_hosts")?;
        for (key, dirs) in [("read_dirs", &read_dirs), ("write_dirs", &write_dirs)] {
            if let Some(dirs) = dirs {
                let e = &sec.entries[key];
                for d in dirs {
                    if d.is_empty() {
                        return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.line, e.col, format!("`{}` entry may not be empty (use `.` for the application root, or `[]` for no directory)", key)));
                    }
                    if d.chars().any(char::is_control) {
                        return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.line, e.col, format!("`{}` entry {:?} may not contain control characters", key, d)));
                    }
                    if normalize_rel_path(d).is_none() {
                        return Err(PkgError::at("E_CAPS_SCOPE_ESCAPE", CAPS_FILE, e.line, e.col, format!("`{}` must be a relative directory inside the application root", d)));
                    }
                }
            }
        }
        for h in &net_hosts {
            if h.chars().any(char::is_control) {
                let e = &sec.entries["net_hosts"];
                return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.line, e.col, format!("`net_hosts` entry {:?} may not contain control characters", h)));
            }
            if !valid_host_pattern(h) {
                let e = &sec.entries["net_hosts"];
                return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.line, e.col, format!("`{}` is not a host or `*.domain` pattern", h)));
            }
        }
        if !net_hosts.is_empty() && !caps.contains(&Capability::Net) {
            let e = &sec.entries["net_hosts"];
            return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.key_line, e.key_col, "`net_hosts` scopes `Net`, which this grant does not list"));
        }
        // v1.1: `devices` scopes `Device` to the listed pinned devices.
        if let Some(e) = sec.entries.get("devices") {
            let mut ds = want_str_array(&doc, e, "devices")?;
            if !caps.contains(&Capability::Device) {
                return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.key_line, e.key_col, "`devices` scopes `Device`, which this grant does not list"));
            }
            for d in &ds {
                if !valid_device_name(d) {
                    return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.line, e.col, format!("invalid device name `{}`", d)));
                }
            }
            ds.sort();
            ds.dedup();
            device_lists.push((ds.clone(), e.line, e.col));
            grant_devices.insert(dep.to_string(), ds);
        }
        // v1.2: `env_vars` scopes `Env` to exact, case-sensitive names.
        if let Some(e) = sec.entries.get("env_vars") {
            let mut vs = want_str_array(&doc, e, "env_vars")?;
            if !caps.contains(&Capability::Env) {
                return Err(PkgError::at("E_CAPS_SYNTAX", CAPS_FILE, e.key_line, e.key_col, "`env_vars` scopes `Env`, which this grant does not list"));
            }
            for v in &vs {
                if !valid_env_var_name(v) {
                    return Err(PkgError::at(
                        "E_CAPS_SYNTAX",
                        CAPS_FILE,
                        e.line,
                        e.col,
                        format!("`env_vars` entry {:?} must be an exact variable name (non-empty; no `=`, control characters or wildcard such as `*`)", v),
                    ));
                }
            }
            vs.sort();
            vs.dedup();
            grant_env_vars.insert(dep.to_string(), vs);
        }
        if let Some(ds) = &mut read_dirs {
            ds.sort();
            ds.dedup();
        }
        if let Some(ds) = &mut write_dirs {
            ds.sort();
            ds.dedup();
        }
        net_hosts.sort();
        net_hosts.dedup();
        grants.insert(dep.to_string(), Grant { dep: dep.to_string(), dep_digest, caps, read_dirs, write_dirs, net_hosts });
    }
    // A granted device must be pinned (or be the built-in oracle).
    for (ds, line, col) in device_lists {
        if let Some(d) = ds.iter().find(|d| *d != REFERENCE_DEVICE && !devices.contains_key(*d)) {
            return Err(PkgError::at("E_DEVICE_PLUGIN_UNPINNED", CAPS_FILE, line, col, format!("device `{}` is granted but not pinned: add a [device.{}] section with its plugin and digests", d, d)));
        }
    }
    Ok(CapsFile { grants, devices, grant_devices, grant_env_vars })
}

/// A valid `env_vars` entry: an exact environment variable name. Names are
/// matched byte-for-byte (case-sensitive), so wildcard and glob characters
/// are refused rather than given a meaning.
pub fn valid_env_var_name(v: &str) -> bool {
    !v.is_empty() && !v.chars().any(|c| c.is_control() || matches!(c, '=' | '*' | '?' | '[' | ']'))
}

impl CapsFile {
    pub fn load(dir: &Path) -> PkgResult<CapsFile> {
        parse_caps(&super::read_text(&dir.join(CAPS_FILE), "E_CAPS_MISSING")?)
    }

    /// Canonical text (round-trips through [`parse_caps`]).
    pub fn to_toml(&self) -> String {
        let mut s = String::from("# ker.caps: capability grants (deny by default).\n");
        for g in self.grants.values() {
            s.push_str(&format!("\n[grant.{}]\n", g.dep));
            s.push_str(&format!("digest = {}\n", toml_quote(&g.dep_digest)));
            let caps: Vec<String> = g.caps.iter().map(|c| c.as_str().to_string()).collect();
            s.push_str(&format!("caps = {}\n", toml_str_array(&caps)));
            if let Some(ds) = &g.read_dirs {
                s.push_str(&format!("read_dirs = {}\n", toml_str_array(ds)));
            }
            if let Some(ds) = &g.write_dirs {
                s.push_str(&format!("write_dirs = {}\n", toml_str_array(ds)));
            }
            if !g.net_hosts.is_empty() {
                s.push_str(&format!("net_hosts = {}\n", toml_str_array(&g.net_hosts)));
            }
            if let Some(ds) = self.grant_devices.get(&g.dep) {
                s.push_str(&format!("devices = {}\n", toml_str_array(ds)));
            }
            if let Some(vs) = self.grant_env_vars.get(&g.dep) {
                s.push_str(&format!("env_vars = {}\n", toml_str_array(vs)));
            }
        }
        for d in self.devices.values() {
            s.push_str(&format!("\n[device.{}]\n", d.name));
            s.push_str(&format!("plugin = {}\n", toml_quote(&d.plugin)));
            s.push_str(&format!("digest = {}\n", toml_quote(&d.digest)));
            s.push_str(&format!("manifest = {}\n", toml_quote(&d.manifest)));
            s.push_str(&format!("manifest_digest = {}\n", toml_quote(&d.manifest_digest)));
            if let (Some(p), Some(pd)) = (&d.provider, &d.provider_digest) {
                s.push_str(&format!("provider = {}\n", toml_quote(p)));
                s.push_str(&format!("provider_digest = {}\n", toml_quote(pd)));
            }
            s.push_str(&format!("abi = {}\n", d.abi));
            s.push_str(&format!("target = {}\n", toml_quote(&d.target)));
        }
        s
    }

    /// v1.1: may `dep` open device `name`? The "reference" oracle needs only
    /// the `Device` capability; any other device must be pinned here and
    /// listed in the dependency's `devices`.
    pub fn check_device(&self, dep: &str, actual_digest: &str, name: &str) -> PkgResult<()> {
        self.check(dep, actual_digest, CapRequest::Effect(Capability::Device))?;
        if name == REFERENCE_DEVICE {
            return Ok(());
        }
        if !self.devices.contains_key(name) {
            return Err(PkgError::new("E_DEVICE_PLUGIN_UNPINNED", format!("dependency `{}` opens device `{}`, which ker.caps does not pin ([device.{}])", dep, name, name)));
        }
        if !self.grant_devices.get(dep).is_some_and(|ds| ds.iter().any(|d| d == name)) {
            return Err(PkgError::new("E_CAPS_UNGRANTED", format!("dependency `{}` opens device `{}`, which its ker.caps grant does not list in `devices`", dep, name)));
        }
        Ok(())
    }

    /// v1.2: the environment variables `dep` may read (empty: none).
    pub fn env_vars(&self, dep: &str) -> &[String] {
        self.grant_env_vars.get(dep).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The grant for `dep`, after checking it pins `actual_digest`.
    pub fn grant_for(&self, dep: &str, actual_digest: &str) -> PkgResult<&Grant> {
        let g = self
            .grants
            .get(dep)
            .ok_or_else(|| PkgError::new("E_CAPS_UNGRANTED", format!("dependency `{}` has no grant in ker.caps; it may use no capabilities", dep)))?;
        if g.dep_digest != actual_digest {
            return Err(PkgError::new(
                "E_CAPS_DIGEST_MISMATCH",
                format!("the ker.caps grant for `{}` pins {} but the dependency is now {}; review the new version and re-grant", dep, g.dep_digest, actual_digest),
            ));
        }
        Ok(g)
    }

    /// Check one capability use by `dep` (whose current digest is `actual_digest`).
    pub fn check(&self, dep: &str, actual_digest: &str, req: CapRequest) -> PkgResult<()> {
        let cap = match req {
            CapRequest::Effect(c) | CapRequest::Path(c, _) => c,
            CapRequest::NetHost(_) => Capability::Net,
        };
        let g = match self.grant_for(dep, actual_digest) {
            Err(e) if e.code == "E_CAPS_UNGRANTED" => {
                return Err(PkgError::new("E_CAPS_UNGRANTED", format!("dependency `{}` uses `{}`, which ker.caps does not grant", dep, cap)));
            }
            other => other?,
        };
        if !g.allows(cap) {
            return Err(PkgError::new("E_CAPS_UNGRANTED", format!("dependency `{}` uses `{}`, which ker.caps does not grant", dep, cap)));
        }
        match req {
            CapRequest::Effect(_) => Ok(()),
            CapRequest::Path(c, p) => {
                if !c.is_path_scoped() {
                    return Err(PkgError::new("E_CAPS_SYNTAX", format!("`{}` is not a path-scoped capability", c)));
                }
                let want = normalize_rel_path(p).ok_or_else(|| PkgError::new("E_CAPS_SCOPE_ESCAPE", format!("`{}` (for `{}`) leaves the application root", p, dep)))?;
                let allowed = match g.dirs_for(c) {
                    None => true,
                    Some(dirs) => dirs.iter().filter_map(|d| normalize_rel_path(d)).any(|d| want.len() >= d.len() && want[..d.len()] == d[..]),
                };
                if allowed {
                    Ok(())
                } else {
                    Err(PkgError::new(
                        "E_CAPS_SCOPE_DENIED",
                        format!("`{}` may use `{}` only under {:?}, not `{}`", dep, c, g.dirs_for(c).unwrap_or(&[]), p),
                    ))
                }
            }
            CapRequest::NetHost(h) => {
                let host = net_request_host(h);
                if g.net_hosts.iter().any(|pat| host_matches(pat, host)) {
                    Ok(())
                } else {
                    Err(PkgError::new("E_CAPS_SCOPE_DENIED", format!("`{}` may reach only {:?}, not `{}`", dep, g.net_hosts, h)))
                }
            }
        }
    }

    /// Check that every capability in `required` is granted to `dep`.
    pub fn check_required(&self, dep: &str, actual_digest: &str, required: &BTreeSet<Capability>) -> PkgResult<()> {
        for cap in required {
            // A standalone `ReadDir` / `WriteDir` grant covers the `ReadFS` /
            // `WriteFS` row of opening a directory handle (see
            // [`Grant::allows_in`]).
            if let Some(g) = self.grants.get(dep).filter(|g| g.dep_digest == actual_digest) {
                if g.allows_in(*cap, required) {
                    continue;
                }
            }
            self.check(dep, actual_digest, CapRequest::Effect(*cap))?;
        }
        Ok(())
    }

    /// Every grant must name a locked dependency and pin its locked digest.
    pub fn verify_against_lock(&self, lock: &Lockfile) -> PkgResult<()> {
        for g in self.grants.values() {
            let l = lock.get(&g.dep).ok_or_else(|| PkgError::new("E_CAPS_UNKNOWN_DEP", format!("ker.caps grants `{}`, which is not a locked dependency", g.dep)))?;
            if l.digest != g.dep_digest {
                return Err(PkgError::new(
                    "E_CAPS_DIGEST_MISMATCH",
                    format!("the ker.caps grant for `{}` pins {} but ker.lock has {}", g.dep, g.dep_digest, l.digest),
                ));
            }
        }
        Ok(())
    }
}

// ===========================================================================
// trust.ker
// ===========================================================================

/// Equality ignores `line` (where the record was written).
#[derive(Clone, Debug, Eq)]
pub struct TrustRecord {
    /// The Ker wrapper's name.
    pub wrapper: String,
    pub symbol: String,
    pub foreign_lib_digest: String,
    pub source_digest: String,
    pub reviewer: String,
    pub note: String,
    /// v1.2: optional `thread_safe = true`: the reviewer also vouches that
    /// the C code may run on several threads at once (`par_map`,
    /// `isolate::run`, `task::spawn`). Pure is not thread-safe.
    pub thread_safe: bool,
    pub line: usize,
}

impl PartialEq for TrustRecord {
    fn eq(&self, o: &TrustRecord) -> bool {
        (&self.wrapper, &self.symbol, &self.foreign_lib_digest, &self.source_digest, &self.reviewer, &self.note, self.thread_safe) == (&o.wrapper, &o.symbol, &o.foreign_lib_digest, &o.source_digest, &o.reviewer, &o.note, o.thread_safe)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TrustFile {
    pub records: BTreeMap<String, TrustRecord>,
}

const TRUST_FIELDS: [&str; 5] = ["symbol", "foreign_lib_digest", "source_digest", "reviewer", "note"];

fn is_ident(s: &str) -> bool {
    let mut cs = s.chars();
    matches!(cs.next(), Some(c) if c.is_ascii_lowercase() || c == '_') && cs.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// A wrapper name: `name`, or v1.2 qualified `pkg::module::name`.
fn is_wrapper_name(s: &str) -> bool {
    !s.is_empty() && s.split("::").all(is_ident)
}

/// Parse `trust.ker`.
pub fn parse_trust(text: &str) -> PkgResult<TrustFile> {
    let err = |code: &'static str, line: usize, col: usize, msg: String| PkgError::at(code, TRUST_FILE, line, col, msg);
    let mut records = BTreeMap::new();
    let mut open: Option<(String, usize, BTreeMap<String, String>)> = None;
    for (i, raw) in text.lines().enumerate() {
        let line_no = i + 1;
        let indent = raw.len() - raw.trim_start().len();
        let line = raw.trim();
        let col = indent + 1;
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        match &mut open {
            None => {
                let words: Vec<&str> = line.split_whitespace().collect();
                match words.as_slice() {
                    ["trusted", "pure", name, "{"] if is_wrapper_name(name) => {
                        if records.contains_key(*name) {
                            return Err(err("E_TRUST_DUPLICATE", line_no, col, format!("wrapper `{}` is audited twice", name)));
                        }
                        open = Some((name.to_string(), line_no, BTreeMap::new()));
                    }
                    ["trusted", other, ..] if *other != "pure" => {
                        return Err(err("E_TRUST_SYNTAX", line_no, col, "only `trusted pure` wrappers can be audited in trust.ker".into()));
                    }
                    _ => return Err(err("E_TRUST_SYNTAX", line_no, col, "expected `trusted pure <wrapper> {`".into())),
                }
            }
            Some((name, start, fields)) => {
                if line == "}" {
                    for f in TRUST_FIELDS {
                        if !fields.contains_key(f) {
                            return Err(err("E_TRUST_SYNTAX", *start, 1, format!("`{}` is missing `{}`", name, f)));
                        }
                    }
                    for f in ["foreign_lib_digest", "source_digest"] {
                        if !is_sha256_digest(&fields[f]) {
                            return Err(err("E_TRUST_SYNTAX", *start, 1, format!("`{}.{}` is not a sha256: digest", name, f)));
                        }
                    }
                    if fields["reviewer"].trim().is_empty() {
                        return Err(err("E_TRUST_SYNTAX", *start, 1, format!("`{}` needs a reviewer", name)));
                    }
                    let rec = TrustRecord {
                        wrapper: name.clone(),
                        symbol: fields["symbol"].clone(),
                        foreign_lib_digest: fields["foreign_lib_digest"].clone(),
                        source_digest: fields["source_digest"].clone(),
                        reviewer: fields["reviewer"].clone(),
                        note: fields["note"].clone(),
                        thread_safe: fields.get("thread_safe").is_some_and(|v| v == "true"),
                        line: *start,
                    };
                    records.insert(name.clone(), rec);
                    open = None;
                    continue;
                }
                let Some((k, v)) = line.split_once('=') else {
                    return Err(err("E_TRUST_SYNTAX", line_no, col, "expected `field = \"value\"` or `}`".into()));
                };
                let k = k.trim();
                if !TRUST_FIELDS.contains(&k) && k != "thread_safe" {
                    return Err(err("E_TRUST_SYNTAX", line_no, col, format!("unknown field `{}`", k)));
                }
                // Reuse the TOML string grammar for the value.
                let doc = parse_toml(TRUST_FILE, &format!("v = {}\n", v.trim())).map_err(|e| err("E_TRUST_SYNTAX", line_no, col, e.message))?;
                let value = match (&doc.sections[""].entries["v"].val, k) {
                    (TomlVal::Bool(b), "thread_safe") => b.to_string(),
                    (other, "thread_safe") => return Err(err("E_TRUST_SYNTAX", line_no, col, format!("`thread_safe` must be true or false, found {}", other.type_name()))),
                    (TomlVal::Str(s), _) => s.clone(),
                    (other, _) => return Err(err("E_TRUST_SYNTAX", line_no, col, format!("`{}` must be a string, found {}", k, other.type_name()))),
                };
                if fields.insert(k.to_string(), value).is_some() {
                    return Err(err("E_TRUST_SYNTAX", line_no, col, format!("`{}` given twice", k)));
                }
            }
        }
    }
    if let Some((name, start, _)) = open {
        return Err(err("E_TRUST_SYNTAX", start, 1, format!("`{}` is not closed with `}}`", name)));
    }
    Ok(TrustFile { records })
}

impl TrustFile {
    pub fn load(dir: &Path) -> PkgResult<TrustFile> {
        parse_trust(&super::read_text(&dir.join(TRUST_FILE), "E_TRUST_MISSING")?)
    }

    /// Canonical text (round-trips through [`parse_trust`]).
    pub fn to_text(&self) -> String {
        let mut s = String::from("// trust.ker: audited `trusted pure` foreign wrappers.\n");
        for r in self.records.values() {
            s.push_str(&format!("\ntrusted pure {} {{\n", r.wrapper));
            s.push_str(&format!("  symbol = {}\n", toml_quote(&r.symbol)));
            s.push_str(&format!("  foreign_lib_digest = {}\n", toml_quote(&r.foreign_lib_digest)));
            s.push_str(&format!("  source_digest = {}\n", toml_quote(&r.source_digest)));
            s.push_str(&format!("  reviewer = {}\n", toml_quote(&r.reviewer)));
            s.push_str(&format!("  note = {}\n", toml_quote(&r.note)));
            if r.thread_safe {
                s.push_str("  thread_safe = true\n");
            }
            s.push_str("}\n");
        }
        s
    }

    /// Accept a wrapper only if its symbol, library digest and source
    /// digest all still match what was reviewed.
    pub fn verify_wrapper(&self, wrapper: &str, symbol: &str, foreign_lib_digest: &str, source_digest: &str) -> PkgResult<&TrustRecord> {
        let r = self
            .records
            .get(wrapper)
            .ok_or_else(|| PkgError::new("E_TRUST_UNKNOWN", format!("`{}` is not an audited `trusted pure` wrapper in trust.ker", wrapper)))?;
        if r.symbol != symbol {
            return Err(PkgError::new("E_TRUST_SYMBOL_MISMATCH", format!("`{}` was reviewed wrapping `{}`, not `{}`", wrapper, r.symbol, symbol)));
        }
        if r.foreign_lib_digest != foreign_lib_digest {
            return Err(PkgError::new(
                "E_TRUST_DIGEST_MISMATCH",
                format!("the foreign library behind `{}` changed since {} reviewed it ({} != {})", wrapper, r.reviewer, foreign_lib_digest, r.foreign_lib_digest),
            ));
        }
        if r.source_digest != source_digest {
            return Err(PkgError::new(
                "E_TRUST_DIGEST_MISMATCH",
                format!("the source of `{}` changed since {} reviewed it ({} != {})", wrapper, r.reviewer, source_digest, r.source_digest),
            ));
        }
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_normalization_and_hosts() {
        assert_eq!(normalize_rel_path("a/./b/../c"), Some(vec!["a".to_string(), "c".to_string()]));
        assert_eq!(normalize_rel_path("../x"), None);
        assert_eq!(normalize_rel_path("/etc"), None);
        assert!(host_matches("*.example.com", "a.example.com"));
        assert!(!host_matches("*.example.com", "example.com"));
        assert!(!host_matches("*.example.com", "evilexample.com"));
        assert!(host_matches("API.example.com", "api.EXAMPLE.com"));
    }

    /// `kt_host_matches`, the C runtime's side of the rule, runs the same
    /// table in runtime/test_runtime_v2.c.
    #[test]
    fn host_matches_agrees_with_the_shared_case_table() {
        let mut n = 0;
        for line in include_str!("../../runtime/test_host_cases.h").lines() {
            let Some(rest) = line.strip_prefix("HOST_CASE(") else { continue };
            let parts: Vec<&str> = rest.split('"').collect();
            let [_, pattern, _, host, answer] = parts[..] else { panic!("one case a line: {line}") };
            let want = match answer {
                ", 1)" => true,
                ", 0)" => false,
                _ => panic!("an answer of 0 or 1: {line}"),
            };
            assert_eq!(host_matches(pattern, host), want, "{line}");
            n += 1;
        }
        assert!(n > 50, "only {n} cases read");
    }

    #[test]
    fn ipv6_host_patterns_and_request_hosts_are_read() {
        for p in ["::1", "[::1]", "fe80::1", "[2001:db8::42]", "127.0.0.1", "*.example.com"] {
            assert!(valid_host_pattern(p), "{p}");
        }
        for p in ["[::1", "::1]", "[127.0.0.1]", "[]", "*.[::1]", ""] {
            assert!(!valid_host_pattern(p), "{p}");
        }
        assert_eq!(net_request_host("[::1]:8080"), "[::1]");
        assert_eq!(net_request_host("[::1]"), "[::1]");
        assert_eq!(net_request_host("::1"), "::1");
        assert_eq!(net_request_host("fe80::1:80"), "fe80::1:80");
        assert_eq!(net_request_host("api.example.com:443"), "api.example.com");
        assert_eq!(net_request_host("127.0.0.1"), "127.0.0.1");
    }

    #[test]
    fn effect_labels_map_to_capabilities() {
        assert_eq!(capability_for_effect("Stdout"), Some(Capability::Console));
        assert_eq!(capability_for_effect("ReadDir@s"), Some(Capability::ReadDir));
        assert_eq!(capability_for_effect("Clock"), Some(Capability::Clock));
        assert_eq!(capability_for_effect("Throw"), None);
        // A user effect named `NativeFFI` cannot stand in for the grant.
        assert_eq!(capability_for_effect("NativeFFI"), None);
    }

    #[test]
    fn native_ffi_is_a_grantable_capability_required_by_native_tables() {
        use super::super::manifest::{NativeSpec, PkgConfigNames};
        assert_eq!(Capability::parse("NativeFFI"), Some(Capability::NativeFFI));
        assert_eq!(native_ffi_requirement(None), None);
        assert_eq!(native_ffi_requirement(Some(&NativeSpec::default())), None);
        let spec = NativeSpec { libs: vec!["m".into()], ..NativeSpec::default() };
        assert_eq!(native_ffi_requirement(Some(&spec)), Some(Capability::NativeFFI));
        let spec = NativeSpec { pkg_config: PkgConfigNames(vec!["libpq".into()]), ..NativeSpec::default() };
        assert_eq!(native_ffi_requirement(Some(&spec)), Some(Capability::NativeFFI));
        let digest = format!("sha256:{}", "ab".repeat(32));
        let caps = parse_caps(&format!("[grant.c_math]\ndigest = \"{}\"\ncaps = [\"NativeFFI\"]\n", digest)).unwrap();
        let required: BTreeSet<Capability> = [Capability::NativeFFI].into_iter().collect();
        caps.check_required("c_math", &digest, &required).unwrap();
        let none = parse_caps(&format!("[grant.c_math]\ndigest = \"{}\"\ncaps = []\n", digest)).unwrap();
        assert_eq!(none.check_required("c_math", &digest, &required).unwrap_err().code, "E_CAPS_UNGRANTED");
        assert_eq!(CapsFile::default().check_required("c_math", &digest, &required).unwrap_err().code, "E_CAPS_UNGRANTED");
    }
}
