//! The hermetic test cache (PLAN_V1.md §2.4).
//!
//! A test result may be reused only when *everything* that could change it
//! is identical. The key has fourteen fields:
//!
//! `(semantic_dep_hash, compiler_build_id, runtime_abi_hash, target_triple,
//!   backend, profile_opt_level, cc_id_and_flags_incl_sanitizers,
//!   contract_mode, caps_scope, run_env, foreign_lib_digests,
//!   fixture_digests, seed, samples)`
//!
//! A live host integration test (`itest`) observes the outside world, so
//! it is never cacheable: [`HermeticTestKey::eligibility`] returns
//! [`CacheEligibility::NeverCache`] and [`TestCache`] neither reads nor
//! writes the disk for it. Entries are written atomically (temp + rename)
//! and verified on read (key echo and SHA-256 checksum); a damaged entry is
//! a miss, never a wrong hit.

use std::path::{Path, PathBuf};

use super::{digest_of, write_atomic, HashBuf, PkgError, PkgResult};

/// The complete cache key of one test run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HermeticTestKey {
    pub semantic_dep_hash: String,
    pub compiler_build_id: String,
    pub runtime_abi_hash: String,
    pub target_triple: String,
    pub backend: String,
    pub profile_opt_level: String,
    pub cc_id_and_flags_incl_sanitizers: String,
    pub contract_mode: String,
    /// Digest of the scopes (directories, network hosts, environment
    /// variables) the root's `ker.caps` grants its dependencies (empty
    /// without one).
    pub caps_scope: String,
    /// `NAME=value` settings of the run that can change an outcome
    /// (order-insensitive): `KER_MEM_LIMIT_MB`, and for a native test the
    /// working directory relative to the package root and the dynamic-loader
    /// variables.
    pub run_env: Vec<String>,
    /// Digests of linked foreign libraries (order-insensitive).
    pub foreign_lib_digests: Vec<String>,
    /// Digests of test fixtures read by the test (order-insensitive).
    pub fixture_digests: Vec<String>,
    pub seed: u64,
    pub samples: u32,
    /// A live host integration test: never cached.
    pub is_itest: bool,
}

/// Names of the key fields, in encoding order.
pub const KEY_FIELDS: [&str; 14] = [
    "semantic_dep_hash",
    "compiler_build_id",
    "runtime_abi_hash",
    "target_triple",
    "backend",
    "profile_opt_level",
    "cc_id_and_flags_incl_sanitizers",
    "contract_mode",
    "caps_scope",
    "run_env",
    "foreign_lib_digests",
    "fixture_digests",
    "seed",
    "samples",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheEligibility {
    /// Cacheable under this `sha256:` key.
    Cacheable(String),
    /// Must run every time.
    NeverCache(&'static str),
}

impl HermeticTestKey {
    fn sorted(v: &[String]) -> Vec<String> {
        let mut v = v.to_vec();
        v.sort();
        v.dedup();
        v
    }

    /// The key digest over every field (`None` for an `itest`).
    pub fn digest(&self) -> Option<String> {
        if self.is_itest {
            return None;
        }
        let mut h = HashBuf::new("ker.test-cache-key/v2");
        h.u64(KEY_FIELDS.len() as u64);
        h.str(KEY_FIELDS[0]).str(&self.semantic_dep_hash);
        h.str(KEY_FIELDS[1]).str(&self.compiler_build_id);
        h.str(KEY_FIELDS[2]).str(&self.runtime_abi_hash);
        h.str(KEY_FIELDS[3]).str(&self.target_triple);
        h.str(KEY_FIELDS[4]).str(&self.backend);
        h.str(KEY_FIELDS[5]).str(&self.profile_opt_level);
        h.str(KEY_FIELDS[6]).str(&self.cc_id_and_flags_incl_sanitizers);
        h.str(KEY_FIELDS[7]).str(&self.contract_mode);
        h.str(KEY_FIELDS[8]).str(&self.caps_scope);
        for (name, list) in [(KEY_FIELDS[9], &self.run_env), (KEY_FIELDS[10], &self.foreign_lib_digests), (KEY_FIELDS[11], &self.fixture_digests)] {
            let list = Self::sorted(list);
            h.str(name).u64(list.len() as u64);
            for d in &list {
                h.str(d);
            }
        }
        h.str(KEY_FIELDS[12]).u64(self.seed);
        h.str(KEY_FIELDS[13]).u64(self.samples as u64);
        Some(h.digest())
    }

    pub fn eligibility(&self) -> CacheEligibility {
        match self.digest() {
            Some(k) => CacheEligibility::Cacheable(k),
            None => CacheEligibility::NeverCache("live host integration tests (itest) observe the outside world and are never cached"),
        }
    }
}

/// A cached test outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedTestResult {
    pub passed: bool,
    /// One-line summary (e.g. `ok: 100 samples`).
    pub summary: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheOutcome {
    Hit,
    /// Ran and stored.
    Miss,
    /// Ran; never cacheable.
    Uncached,
}

/// Disk-backed cache under one directory.
#[derive(Debug)]
pub struct TestCache {
    dir: PathBuf,
    pub disk_reads: u64,
    pub disk_writes: u64,
    pub hits: u64,
    pub misses: u64,
}

const ENTRY_HEADER: &str = "ker-test-cache v1";

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n")
}

fn unescape(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c == '\\' {
            match it.next() {
                Some('n') => out.push('\n'),
                Some(o) => out.push(o),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

impl TestCache {
    pub fn open(dir: &Path) -> PkgResult<TestCache> {
        std::fs::create_dir_all(dir).map_err(|e| PkgError::new("E_IO", format!("{}: {}", dir.display(), e)))?;
        Ok(TestCache { dir: dir.to_path_buf(), disk_reads: 0, disk_writes: 0, hits: 0, misses: 0 })
    }

    fn entry_path(&self, key: &str) -> PathBuf {
        let hex = key.strip_prefix("sha256:").unwrap_or(key);
        self.dir.join(&hex[..2]).join(format!("{}.ktc", hex))
    }

    fn encode(key: &str, r: &CachedTestResult) -> String {
        let body = format!("{}\nkey={}\npassed={}\nsummary={}\n", ENTRY_HEADER, key, r.passed, escape(&r.summary));
        format!("{}checksum={}\n", body, digest_of(body.as_bytes()))
    }

    fn decode(key: &str, text: &str) -> Option<CachedTestResult> {
        let (body, last) = text.trim_end_matches('\n').rsplit_once('\n')?;
        let body = format!("{}\n", body);
        if last.strip_prefix("checksum=")? != digest_of(body.as_bytes()) {
            return None;
        }
        let mut lines = body.lines();
        if lines.next()? != ENTRY_HEADER || lines.next()?.strip_prefix("key=")? != key {
            return None;
        }
        let passed = match lines.next()?.strip_prefix("passed=")? {
            "true" => true,
            "false" => false,
            _ => return None,
        };
        let summary = unescape(lines.next()?.strip_prefix("summary=")?);
        Some(CachedTestResult { passed, summary })
    }

    /// Look a result up. An `itest` key never touches the disk.
    pub fn lookup(&mut self, key: &HermeticTestKey) -> PkgResult<Option<CachedTestResult>> {
        let CacheEligibility::Cacheable(k) = key.eligibility() else { return Ok(None) };
        let path = self.entry_path(&k);
        self.disk_reads += 1;
        let found = match std::fs::read_to_string(&path) {
            Ok(text) => Self::decode(&k, &text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(PkgError::new("E_IO", format!("{}: {}", path.display(), e))),
        };
        if found.is_some() {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        Ok(found)
    }

    /// Store a result atomically. Returns `false` (and writes nothing) for
    /// an `itest` key.
    pub fn store(&mut self, key: &HermeticTestKey, result: &CachedTestResult) -> PkgResult<bool> {
        let CacheEligibility::Cacheable(k) = key.eligibility() else { return Ok(false) };
        write_atomic(&self.entry_path(&k), Self::encode(&k, result).as_bytes())?;
        self.disk_writes += 1;
        Ok(true)
    }

    /// Reuse a cached result or run the test (and cache it when allowed).
    pub fn run_cached(&mut self, key: &HermeticTestKey, run: impl FnOnce() -> CachedTestResult) -> PkgResult<(CachedTestResult, CacheOutcome)> {
        if key.is_itest {
            return Ok((run(), CacheOutcome::Uncached));
        }
        if let Some(r) = self.lookup(key)? {
            return Ok((r, CacheOutcome::Hit));
        }
        let r = run();
        self.store(key, &r)?;
        Ok((r, CacheOutcome::Miss))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let r = CachedTestResult { passed: true, summary: "ok\\n 3 \nsamples".into() };
        let k = digest_of(b"k");
        let text = TestCache::encode(&k, &r);
        assert_eq!(TestCache::decode(&k, &text), Some(r));
        assert_eq!(TestCache::decode(&digest_of(b"other"), &text), None);
        assert_eq!(TestCache::decode(&k, &text.replace("passed=true", "passed=fals")), None);
    }
}
