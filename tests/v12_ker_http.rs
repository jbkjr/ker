//! Ker v1.2 Wave 4A integration gate: official `packages/ker-http` companion
//! package (Sans-I/O OpenSSL 3 TLS + hardened pure-Ker HTTP/1.1 & HTTPS).
//!
//! 100% zero-internet loopback CI suite (identical on macOS and Linux):
//!  1. Hermetic pure-Ker `ker test`, `ker check`, and `ker fmt --check` on
//!     `packages/ker-http`.
//!  2. Hard `nm -u` symbol audit gate on compiled `kh_tls-*.o` (zero forbidden
//!     socket/DNS/env/file/dlopen/exec symbols) + strict C11
//!     `-Wall -Wextra -Werror -Wpedantic -DOPENSSL_NO_DEPRECATED` + ASan/UBSan
//!     compilation.
//!  3. Live loopback HTTP/1.1 client + Ker `serve_once` / `serve_raw_once`
//!     server round-trip (GET, binary POST with embedded NULs, chunked
//!     response, `--asan --stats` with `live_bytes=0`).
//!  4. Live loopback TLS 1.3 and TLS 1.2 HTTPS against an ephemeral local
//!     OpenSSL ECDSA P-256 test PKI + local Python stdlib `ssl` server:
//!     valid IP & DNS SANs, ALPN `http/1.1`, custom CA `Bytes`, binary POST,
//!     chunked response, ASan `live_bytes=0`, plus rejection of untrusted CA,
//!     wrong CA, corrupt CA PEM, wrong SAN, and expired cert.
//!  5. Live loopback redirect enforcement: off by default, opt-in cross-origin
//!     port-change credential stripping (`Authorization`, `Cookie`,
//!     `Proxy-Authorization`), and HTTPS -> HTTP downgrade refusal (0 hits on
//!     downgrade target).
//!  6. Capability, SSRF, confused-deputy (`app -> helper_dep -> ker_http`),
//!     and `ker audit` (text + JSON) gates.

use std::fs;
use std::io::{BufRead, BufReader};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use ker::json::Json;
use ker::pkg::lock::{resolve_workspace, ResolveOptions};

const KER: &str = env!("CARGO_BIN_EXE_ker");
const REPO_ROOT: &str = env!("CARGO_MANIFEST_DIR");

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Temp(PathBuf);

impl Temp {
    fn new(tag: &str) -> Self {
        let base = std::env::temp_dir().canonicalize().unwrap_or_else(|_| std::env::temp_dir());
        let p = base.join(format!("ker-v12-w4a-{tag}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p.canonicalize().unwrap())
    }

    fn write(&self, rel: &str, text: &str) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&p, text).unwrap();
        p
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Run {
    code: i32,
    out: String,
    err: String,
}

impl Run {
    fn dump(&self) -> String {
        format!("exit {}\n--- stdout ---\n{}\n--- stderr ---\n{}", self.code, self.out, self.err)
    }

    #[track_caller]
    fn ok(&self) -> &Self {
        assert_eq!(self.code, 0, "expected success:\n{}", self.dump());
        self
    }

    #[track_caller]
    fn fails(&self, code: i32, needle: &str) -> &Self {
        assert_eq!(self.code, code, "expected exit {code} containing {needle:?}:\n{}", self.dump());
        assert!(self.all().contains(needle), "expected {needle:?}:\n{}", self.dump());
        self
    }

    #[track_caller]
    fn mentions(&self, needle: &str) -> &Self {
        assert!(self.all().contains(needle), "expected {needle:?}:\n{}", self.dump());
        self
    }

    fn all(&self) -> String {
        format!("{}{}", self.out, self.err)
    }

    #[track_caller]
    fn assert_clean_sanitizers(&self) {
        for bad in ["AddressSanitizer", "UndefinedBehaviorSanitizer", "LeakSanitizer", "runtime error:"] {
            assert!(!self.err.contains(bad), "sanitizer finding ({bad}):\n{}", self.dump());
        }
    }
}

fn ker_env(cwd: &Path, args: &[&str], envs: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(KER);
    cmd.current_dir(cwd)
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .env_remove("KER_TEST_RESOLVE")
        .env_remove("KER_TEST_RESOLVE_LOG")
        .env_remove("KER_TARGET_DIR")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let o = cmd.output().expect("spawn ker");
    Run {
        code: o.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&o.stdout).into_owned(),
        err: String::from_utf8_lossy(&o.stderr).into_owned(),
    }
}

fn ker(cwd: &Path, args: &[&str]) -> Run {
    ker_env(cwd, args, &[])
}

fn live_bytes(stdout: &str) -> i64 {
    let head = "STATS label=exit ";
    let line = stdout.lines().find(|l| l.starts_with(head)).unwrap_or_else(|| panic!("no exit STATS line in:\n{stdout}"));
    line[head.len()..]
        .split_whitespace()
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == "live_bytes")
        .map(|(_, v)| v.parse().unwrap())
        .unwrap()
}

fn program_output(stdout: &str) -> String {
    stdout.lines().filter(|l| !l.starts_with("STATS ")).map(|l| format!("{l}\n")).collect()
}

fn copy_dir_filtered(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if name == "target" || name == ".DS_Store" {
            continue;
        }
        let sp = entry.path();
        let dp = dst.join(&name);
        if sp.is_dir() {
            copy_dir_filtered(&sp, &dp);
        } else {
            fs::copy(&sp, &dp).unwrap();
        }
    }
}

/// Copy the real committed `packages/ker-http` tree into `t.path("ker-http")`
/// so tests exercise the exact official package without writing `target/` into
/// the repository.
fn copy_ker_http(t: &Temp) {
    let src = Path::new(REPO_ROOT).join("packages/ker-http");
    copy_dir_filtered(&src, &t.path("ker-http"));
}

fn write_pkg_manifest(t: &Temp, dir: &str, name: &str, deps: &[(&str, &str)]) {
    let mut toml = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2026\"\n\n[dependencies]\n");
    for (dep_name, dep_path) in deps {
        toml.push_str(&format!("{dep_name} = {{ path = \"{dep_path}\" }}\n"));
    }
    t.write(&format!("{dir}/ker.toml"), &toml);
}

fn grant_caps(t: &Temp, app: &str, grants: &[(&str, &str)]) {
    let app_dir = t.path(app);
    let _ = fs::remove_file(app_dir.join("ker.caps"));
    let resolved = resolve_workspace(&app_dir, &ResolveOptions::default()).expect("resolve_workspace");
    let mut text = String::new();
    for (dep, body) in grants {
        let digest = &resolved.packages[*dep].digest;
        text.push_str(&format!("[grant.{dep}]\ndigest = \"{digest}\"\n{body}\n\n"));
    }
    t.write(&format!("{app}/ker.caps"), &text);
}

fn openssl_bin() -> &'static str {
    for cand in ["/opt/homebrew/opt/openssl@3/bin/openssl", "/usr/local/opt/openssl@3/bin/openssl"] {
        if Path::new(cand).is_file() {
            return cand;
        }
    }
    "openssl"
}

fn openssl_include_dir() -> Option<PathBuf> {
    for cand in ["/opt/homebrew/opt/openssl@3/include", "/usr/local/opt/openssl@3/include"] {
        let p = PathBuf::from(cand);
        if p.join("openssl/ssl.h").is_file() {
            return Some(p);
        }
    }
    None
}

fn c_compiler() -> &'static str {
    for cand in ["clang", "cc", "gcc"] {
        if Command::new(cand).arg("--version").output().is_ok_and(|o| o.status.success()) {
            return cand;
        }
    }
    panic!("no C compiler found")
}

/// Extract undefined symbols from an object file via `nm -u`, normalized by
/// stripping leading `_` (macOS Mach-O) and `@...` version suffixes (ELF).
fn nm_undefined_symbols(obj: &Path) -> Vec<String> {
    let o = Command::new("nm").args(["-u"]).arg(obj).output().expect("run nm -u");
    assert!(o.status.success(), "nm -u {} failed: {}", obj.display(), String::from_utf8_lossy(&o.stderr));
    let mut out = Vec::new();
    for line in String::from_utf8_lossy(&o.stdout).lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.ends_with(':') {
            continue;
        }
        // ELF `nm -u` prints `                 U sym` or `U sym`; macOS prints `_sym`.
        let sym = trimmed.split_whitespace().last().unwrap_or("");
        let sym = sym.split('@').next().unwrap_or(sym);
        let sym = sym.strip_prefix('_').unwrap_or(sym);
        if !sym.is_empty() {
            out.push(sym.to_string());
        }
    }
    out
}

const FORBIDDEN_SYMBOLS: &[&str] = &[
    "socket",
    "connect",
    "bind",
    "listen",
    "accept",
    "getaddrinfo",
    "gethostbyname",
    "getenv",
    "secure_getenv",
    "fopen",
    "open",
    "openat",
    "dlopen",
    "execve",
    "execvp",
    "execl",
    "system",
    "popen",
];

fn assert_no_forbidden_symbols(obj: &Path) {
    let syms = nm_undefined_symbols(obj);
    assert!(
        syms.iter().any(|s| s == "SSL_new") && syms.iter().any(|s| s == "BIO_s_mem"),
        "expected OpenSSL memory-BIO symbols in {} (got {:?})",
        obj.display(),
        syms
    );
    let bad: Vec<&String> = syms
        .iter()
        .filter(|s| FORBIDDEN_SYMBOLS.contains(&s.as_str()))
        .collect();
    assert!(bad.is_empty(), "FORBIDDEN undefined symbols in {}: {:?}\nall symbols: {:?}", obj.display(), bad, syms);
}

/// Ephemeral ECDSA P-256 test PKI built inside a Temp directory.
struct TestPki {
    ca_pem: PathBuf,
    other_ca_pem: PathBuf,
    valid_cert: PathBuf,
    valid_key: PathBuf,
    wrong_san_cert: PathBuf,
    wrong_san_key: PathBuf,
    expired_cert: PathBuf,
    expired_key: PathBuf,
}

impl TestPki {
    fn generate(t: &Temp) -> Self {
        let dir = t.path("pki");
        fs::create_dir_all(dir.join("certs")).unwrap();
        let ossl = openssl_bin();
        let run = |args: &[&str]| {
            let o = Command::new(ossl).current_dir(&dir).args(args).output().expect("run openssl");
            assert!(
                o.status.success(),
                "openssl {:?} failed:\nstdout: {}\nstderr: {}",
                args,
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
        };
        t.write("pki/index.txt", "");
        t.write("pki/serial", "1000\n");
        t.write(
            "pki/ca.cnf",
            "[ca]\ndefault_ca = test_ca\n\
             [test_ca]\ndir = .\ndatabase = index.txt\nnew_certs_dir = certs\n\
             certificate = ca.pem\nserial = serial\nprivate_key = ca.key\n\
             default_md = sha256\npolicy = policy_any\nunique_subject = no\ncopy_extensions = copy\n\
             [policy_any]\ncommonName = supplied\n\
             [req]\ndistinguished_name = dn\nprompt = no\n\
             [dn]\nCN = KerTestCA\n\
             [v3_ca]\nbasicConstraints = critical,CA:TRUE\nkeyUsage = critical,keyCertSign,cRLSign\nsubjectKeyIdentifier = hash\n",
        );
        run(&["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", "ca.key"]);
        run(&["req", "-new", "-x509", "-key", "ca.key", "-out", "ca.pem", "-days", "2", "-config", "ca.cnf", "-extensions", "v3_ca"]);

        // Second unrelated CA for untrusted-CA negative control.
        t.write(
            "pki/other_ca.cnf",
            "[req]\ndistinguished_name = dn\nprompt = no\n[dn]\nCN = KerOtherCA\n\
             [v3_ca]\nbasicConstraints = critical,CA:TRUE\nkeyUsage = critical,keyCertSign,cRLSign\nsubjectKeyIdentifier = hash\n",
        );
        run(&["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", "other_ca.key"]);
        run(&["req", "-new", "-x509", "-key", "other_ca.key", "-out", "other_ca.pem", "-days", "2", "-config", "other_ca.cnf", "-extensions", "v3_ca"]);

        let leaf_cnf = |cn: &str, san: &str| {
            format!(
                "[req]\ndistinguished_name = dn\nprompt = no\nreq_extensions = v3_req\n\
                 [dn]\nCN = {cn}\n\
                 [v3_req]\nbasicConstraints = CA:FALSE\nkeyUsage = critical,digitalSignature\n\
                 extendedKeyUsage = serverAuth\nsubjectAltName = {san}\n"
            )
        };

        // Valid leaf: SAN IP:127.0.0.1 + DNS:localhost.
        t.write("pki/valid.cnf", &leaf_cnf("localhost", "IP:127.0.0.1,DNS:localhost"));
        run(&["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", "valid.key"]);
        run(&["req", "-new", "-key", "valid.key", "-out", "valid.csr", "-config", "valid.cnf"]);
        run(&["ca", "-batch", "-config", "ca.cnf", "-in", "valid.csr", "-out", "valid.pem", "-days", "2"]);

        // Wrong-SAN leaf: SAN DNS:wrong.invalid.
        t.write("pki/wrong_san.cnf", &leaf_cnf("wrong.invalid", "DNS:wrong.invalid"));
        run(&["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", "wrong_san.key"]);
        run(&["req", "-new", "-key", "wrong_san.key", "-out", "wrong_san.csr", "-config", "wrong_san.cnf"]);
        run(&["ca", "-batch", "-config", "ca.cnf", "-in", "wrong_san.csr", "-out", "wrong_san.pem", "-days", "2"]);

        // Expired leaf: SAN IP:127.0.0.1 + DNS:localhost, expired in 2020.
        t.write("pki/expired.cnf", &leaf_cnf("localhost", "IP:127.0.0.1,DNS:localhost"));
        run(&["ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", "expired.key"]);
        run(&["req", "-new", "-key", "expired.key", "-out", "expired.csr", "-config", "expired.cnf"]);
        run(&["ca", "-batch", "-config", "ca.cnf", "-in", "expired.csr", "-out", "expired.pem", "-startdate", "20200101000000Z", "-enddate", "20200102000000Z"]);

        TestPki {
            ca_pem: dir.join("ca.pem"),
            other_ca_pem: dir.join("other_ca.pem"),
            valid_cert: dir.join("valid.pem"),
            valid_key: dir.join("valid.key"),
            wrong_san_cert: dir.join("wrong_san.pem"),
            wrong_san_key: dir.join("wrong_san.key"),
            expired_cert: dir.join("expired.pem"),
            expired_key: dir.join("expired.key"),
        }
    }
}

/// Python stdlib HTTP/HTTPS loopback server used to test TLS 1.3, TLS 1.2,
/// chunked transfer encoding, and redirects with zero internet access.
const PY_SERVER: &str = r#"import json, socket, ssl, sys

mode = sys.argv[1]
tls_ver = sys.argv[2]
cert = sys.argv[3]
key = sys.argv[4]
max_reqs = int(sys.argv[5])
log_path = sys.argv[6]
extra = sys.argv[7] if len(sys.argv) > 7 else ""

ctx = None
if tls_ver != "plain":
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=cert, keyfile=key)
    ctx.set_alpn_protocols(["http/1.1"])
    if tls_ver == "1.3":
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    elif tls_ver == "1.2":
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    else:
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 0))
srv.listen(16)
port = srv.getsockname()[1]
print(f"READY {port}", flush=True)

def read_req(conn):
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = conn.recv(16384)
        if not chunk:
            return None
        buf += chunk
    head, rest = buf.split(b"\r\n\r\n", 1)
    lines = head.decode("ascii", errors="replace").split("\r\n")
    parts = lines[0].split(" ")
    method, target = parts[0], parts[1]
    hdrs = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    cl = int(hdrs.get("content-length", "0"))
    while len(rest) < cl:
        chunk = conn.recv(cl - len(rest))
        if not chunk:
            break
        rest += chunk
    return method, target, hdrs, rest[:cl]

handled = 0
while handled < max_reqs:
    raw, _ = srv.accept()
    raw.settimeout(10.0)
    conn = raw
    try:
        if ctx is not None:
            conn = ctx.wrap_socket(raw, server_side=True)
        req = read_req(conn)
        if req is not None:
            method, target, hdrs, body = req
            rec = {
                "method": method,
                "target": target,
                "headers": hdrs,
                "body_hex": body.hex(),
                "tls_version": conn.version() if ctx is not None else "plain",
                "alpn": conn.selected_alpn_protocol() if ctx is not None else "",
            }
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")
            if mode == "redirect":
                resp = f"HTTP/1.1 302 Found\r\nLocation: {extra}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".encode("ascii")
            elif target == "/chunked":
                resp = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n6\r\nchunk-\r\n5\r\nhello\r\n0\r\n\r\n"
            elif target == "/echo-bin":
                resp = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\nX-Tls: {rec['tls_version']}\r\nConnection: close\r\n\r\n".encode("ascii") + body
            else:
                payload = f"ok:{method}:{target}:{rec['tls_version']}:{rec['alpn']}".encode("utf-8")
                resp = f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\nX-Tls: {rec['tls_version']}\r\nConnection: close\r\n\r\n".encode("ascii") + payload
            conn.sendall(resp)
            if ctx is not None:
                try:
                    conn.unwrap()
                except Exception:
                    pass
    except Exception as e:
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps({"handshake_error": str(e)}) + "\n")
    finally:
        try:
            conn.close()
        except Exception:
            pass
    handled += 1

srv.close()
"#;

struct PyServer {
    child: Child,
    port: u16,
    log_path: PathBuf,
}

impl PyServer {
    fn spawn(t: &Temp, name: &str, mode: &str, tls_ver: &str, cert: &Path, key: &Path, max_reqs: usize, extra: &str) -> Self {
        let script = t.write("py_srv.py", PY_SERVER);
        let log_path = t.path(&format!("{name}.jsonl"));
        let mut child = Command::new("python3")
            .arg(&script)
            .args([mode, tls_ver, cert.to_str().unwrap(), key.to_str().unwrap(), &max_reqs.to_string(), log_path.to_str().unwrap(), extra])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn python3 loopback server");
        let mut reader = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).expect("read READY line");
        let port: u16 = line
            .trim()
            .strip_prefix("READY ")
            .unwrap_or_else(|| panic!("python server failed to print READY: {line:?}"))
            .parse()
            .expect("parse port");
        PyServer { child, port, log_path }
    }

    fn finish(mut self) -> Vec<Json> {
        let _ = self.child.wait();
        self.read_log()
    }

    fn read_log(&self) -> Vec<Json> {
        let Ok(text) = fs::read_to_string(&self.log_path) else { return Vec::new() };
        text.lines().filter(|l| !l.trim().is_empty()).map(|l| Json::parse(l).expect("valid server log json")).collect()
    }
}

impl Drop for PyServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Counting loopback TCP listener that proves 0 connections arrived on denied dials.
struct ZeroHitListener {
    port: u16,
    hits: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl ZeroHitListener {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let hits_c = Arc::clone(&hits);
        let stop_c = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((_stream, _)) => {
                        hits_c.fetch_add(1, Ordering::SeqCst);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        ZeroHitListener { port, hits, stop, handle: Some(handle) }
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }
}

impl Drop for ZeroHitListener {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let _ = TcpStream::connect(("127.0.0.1", self.port));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// ===========================================================================
// 1. Hermetic pure-Ker tests, fmt, and check on packages/ker-http
// ===========================================================================

#[test]
fn hermetic_ker_http_unit_tests_fmt_and_check() {
    let t = Temp::new("hermetic");
    let pkg = Path::new(REPO_ROOT).join("packages/ker-http");
    let src_dir = pkg.join("src");
    let target = t.path("target");
    let target_s = target.to_str().unwrap();

    ker(Path::new(REPO_ROOT), &["fmt", "--check", src_dir.to_str().unwrap()]).ok();
    ker(Path::new(REPO_ROOT), &["check", "--target-dir", target_s, pkg.to_str().unwrap()]).ok();
    let r = ker(Path::new(REPO_ROOT), &["test", "--contracts=verify-proved", "--target-dir", target_s, pkg.to_str().unwrap()]);
    r.ok().mentions("0 failed").mentions("0 itest").mentions("17 passed");
    assert!(!r.all().contains("E_PROVER_SOUNDNESS_BUG"), "{}", r.dump());
}

// ===========================================================================
// 2. Hard nm -u symbol audit + strict C11 ASan/UBSan compilation
// ===========================================================================

#[test]
fn kh_tls_nm_symbol_audit_and_strict_c11_asan_ubsan_compile() {
    let t = Temp::new("nmaudit");
    copy_ker_http(&t);
    write_pkg_manifest(&t, "app", "app", &[("ker_http", "../ker-http")]);
    t.write(
        "app/src/main.ker",
        "use ker_http\n\nfn main() -> () ! {Console, Net, Foreign, Diverge} {\n  let _ = ker_http::with_net(fn() { ker_http::get(\"http://127.0.0.1:1/\", ker_http::default_config()) })\n  println(\"built\")\n}\n",
    );
    grant_caps(
        &t,
        "app",
        &[("ker_http", "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\"]")],
    );

    let bin = t.path("app-bin");
    ker(&t.path("app"), &["build", ".", "--out", bin.to_str().unwrap()]).ok();

    // Locate the compiled csrc_kh_tls-*.o object produced by Ker's build.
    let mut found_objs = Vec::new();
    let mut stack = vec![t.path("app/target")];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "o") && p.file_name().is_some_and(|n| n.to_string_lossy().contains("kh_tls")) {
                found_objs.push(p);
            }
        }
    }
    assert!(!found_objs.is_empty(), "expected compiled kh_tls-*.o in app/target");
    for obj in &found_objs {
        assert_no_forbidden_symbols(obj);
    }

    // Strict C11 compilation + ASan/UBSan compilation of packages/ker-http/csrc/kh_tls.c.
    let cc = c_compiler();
    let c_src = Path::new(REPO_ROOT).join("packages/ker-http/csrc/kh_tls.c");
    let strict_obj = t.path("kh_tls_strict.o");
    let san_obj = t.path("kh_tls_san.o");
    let inc = openssl_include_dir();

    for (out_obj, sanitize) in [(&strict_obj, false), (&san_obj, true)] {
        let mut cmd = Command::new(cc);
        cmd.args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-Wpedantic", "-DOPENSSL_NO_DEPRECATED"]);
        if sanitize {
            cmd.args(["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-g"]);
        }
        if let Some(ref d) = inc {
            cmd.arg("-I").arg(d);
        }
        cmd.arg("-c").arg(&c_src).arg("-o").arg(out_obj);
        let o = cmd.output().expect("compile kh_tls.c");
        assert!(
            o.status.success(),
            "strict C11 compile (sanitize={sanitize}) failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
    }
    assert_no_forbidden_symbols(&strict_obj);
}

// ===========================================================================
// 3. Live loopback HTTP/1.1 client + Ker server (serve_once / serve_raw_once)
// ===========================================================================

const KER_SERVER_MAIN: &str = r#"use ker_http

fn main() -> () ! {Console, Net, Diverge} {
  match net::listen("127.0.0.1", 0) {
    Err(e) => println("listen-err: {show(e)}"),
    Ok(l) => {
      let port = net::port(l)
      eprintln("READY {port}")
      // 1. GET handler via serve_once
      let r1 = ker_http::serve_once(l, fn(req) {
        let hdr = match ker_http::header_get(req.headers, "x-client") {
          Some(v) => v,
          None => "missing",
        }
        ker_http::Response {
          status: 200,
          reason: "OK",
          headers: [ker_http::Header { name: "X-Server", value: "ker-h1" }],
          body: bytes::from_string("got:{req.method}:{req.target}:{hdr}"),
        }
      })
      // 2. Binary POST echo via serve_once
      let r2 = ker_http::serve_once(l, fn(req) {
        ker_http::Response {
          status: 201,
          reason: "Created",
          headers: [ker_http::Header { name: "X-Method", value: req.method }],
          body: req.body,
        }
      })
      // 3. Chunked response via serve_raw_once
      let r3 = ker_http::serve_raw_once(l, fn(_req) {
        match ker_http::serialize_chunked_response(200, "OK", [ker_http::Header { name: "X-Chunked", value: "1" }], [bytes::from_string("part1-"), bytes::from_string("part2")]) {
          Ok(wire) => wire,
          Err(_) => bytes::from_string(""),
        }
      })
      net::close_listener(l)
      println("server-done:{r1 == Ok(())}:{r2 == Ok(())}:{r3 == Ok(())}")
    },
  }
}
"#;

const KER_HTTP_CLIENT_MAIN: &str = r#"use ker_http

fn main() -> () ! {Console, Args, Net, Foreign, Diverge} {
  let argv = args()
  let port = argv[0]
  let base = "http://127.0.0.1:{port}"
  let cfg = ker_http::ClientConfig { ..ker_http::default_config(), public_only: false }
  ker_http::with_net(fn() {
    match ker_http::get_with_headers("{base}/hello?a=1", [ker_http::Header { name: "X-Client", value: "ker" }], cfg) {
      Ok(r) => println("get:{r.status}:{show(ker_http::header_get(r.headers, "x-server"))}:{show(bytes::to_string(r.body))}"),
      Err(e) => println("get-err:{show(e)}"),
    }
    let bin = match bytes::from_array([0, 1, 255, 0, 65, 13, 10, 0]) {
      Some(b) => b,
      None => bytes::from_string(""),
    }
    match ker_http::post("{base}/bin", bin, [ker_http::Header { name: "Content-Type", value: "application/octet-stream" }], cfg) {
      Ok(r) => println("post:{r.status}:{show(bytes::to_array(r.body))}"),
      Err(e) => println("post-err:{show(e)}"),
    }
    match ker_http::get("{base}/chunked", cfg) {
      Ok(r) => println("chunked:{r.status}:{show(ker_http::header_get(r.headers, "x-chunked"))}:{show(bytes::to_string(r.body))}"),
      Err(e) => println("chunked-err:{show(e)}"),
    }
  })
}
"#;

#[test]
fn live_loopback_http_client_and_ker_server_round_trip() {
    let t = Temp::new("http-loop");
    copy_ker_http(&t);
    write_pkg_manifest(&t, "srv", "srv", &[("ker_http", "../ker-http")]);
    t.write("srv/src/main.ker", KER_SERVER_MAIN);
    grant_caps(
        &t,
        "srv",
        &[("ker_http", "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\"]")],
    );
    let srv_bin = t.path("srv-bin");
    ker(&t.path("srv"), &["build", ".", "--out", srv_bin.to_str().unwrap()]).ok();

    write_pkg_manifest(&t, "cli", "cli", &[("ker_http", "../ker-http")]);
    t.write("cli/src/main.ker", KER_HTTP_CLIENT_MAIN);
    grant_caps(
        &t,
        "cli",
        &[("ker_http", "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\"]")],
    );
    let cli_bin = t.path("cli-bin");
    ker(&t.path("cli"), &["build", "--asan", "--stats", ".", "--out", cli_bin.to_str().unwrap()]).ok();

    let mut srv = Command::new(&srv_bin)
        .env("KER_MEM_LIMIT_MB", "1024")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ker server");
    let mut reader = BufReader::new(srv.stderr.take().unwrap());
    let mut ready = String::new();
    reader.read_line(&mut ready).expect("read READY");
    let port: u16 = ready.trim().strip_prefix("READY ").unwrap_or_else(|| panic!("bad READY: {ready:?}")).parse().unwrap();

    let out = Command::new(&cli_bin)
        .arg(port.to_string())
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .expect("run ker http client");
    let run = Run {
        code: out.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&out.stdout).into_owned(),
        err: String::from_utf8_lossy(&out.stderr).into_owned(),
    };
    let srv_out = srv.wait_with_output().expect("wait ker server");
    assert!(srv_out.status.success(), "ker server failed: {}", String::from_utf8_lossy(&srv_out.stdout));
    assert!(String::from_utf8_lossy(&srv_out.stdout).contains("server-done:true:true:true"), "ker server stdout: {}", String::from_utf8_lossy(&srv_out.stdout));

    run.ok().assert_clean_sanitizers();
    assert_eq!(live_bytes(&run.out), 0, "native heap leak:\n{}", run.dump());
    let prog = program_output(&run.out);
    let lines: Vec<&str> = prog.lines().collect();
    assert_eq!(lines[0], "get:200:Some(\"ker-h1\"):Some(\"got:GET:/hello?a=1:ker\")", "{}", run.dump());
    assert_eq!(lines[1], "post:201:[0, 1, 255, 0, 65, 13, 10, 0]", "{}", run.dump());
    assert_eq!(lines[2], "chunked:200:Some(\"1\"):Some(\"part1-part2\")", "{}", run.dump());
}

// ===========================================================================
// 4. Live loopback TLS 1.3 & TLS 1.2 HTTPS + cert verification failures
// ===========================================================================

const TLS_CLIENT_MAIN: &str = r#"use ker_http

fn read_ca(path: String) -> Bytes ! ReadFS {
  if path == "" {
    bytes::from_string("")
  } else if path == "CORRUPT" {
    bytes::from_string("-----BEGIN CERTIFICATE-----\nnot-valid-base64!!\n-----END CERTIFICATE-----\n")
  } else {
    match read_file(path) {
      Ok(s) => bytes::from_string(s),
      Err(_) => bytes::from_string(""),
    }
  }
}

fn main() -> () ! {Console, Args, ReadFS, Net, Foreign, Diverge} {
  let argv = args()
  let mode = argv[0]
  let url = argv[1]
  let ca_path = argv[2]
  let ca_pem = read_ca(ca_path)
  let cfg = ker_http::ClientConfig { ..ker_http::default_config(), public_only: false, ca_pem }
  ker_http::with_net(fn() {
    if mode == "get" {
      match ker_http::get(url, cfg) {
        Ok(r) => println("ok:{r.status}:{show(bytes::to_string(r.body))}"),
        Err(e) => println("err:{show(e)}"),
      }
    } else if mode == "post-bin" {
      let bin = match bytes::from_array([0, 2, 255, 0, 66, 127, 0]) {
        Some(b) => b,
        None => bytes::from_string(""),
      }
      match ker_http::post(url, bin, [ker_http::Header { name: "X-Bin", value: "1" }], cfg) {
        Ok(r) => println("ok:{r.status}:{show(bytes::to_array(r.body))}"),
        Err(e) => println("err:{show(e)}"),
      }
    }
  })
}
"#;

#[test]
fn live_loopback_tls13_and_tls12_https_verification_and_failures() {
    let t = Temp::new("tls-loop");
    copy_ker_http(&t);
    let pki = TestPki::generate(&t);

    write_pkg_manifest(&t, "cli", "cli", &[("ker_http", "../ker-http")]);
    t.write("cli/src/main.ker", TLS_CLIENT_MAIN);
    grant_caps(
        &t,
        "cli",
        &[("ker_http", "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\", \"::1\", \"localhost\"]")],
    );
    let bin = t.path("tls-cli");
    ker(&t.path("cli"), &["build", "--asan", "--stats", ".", "--out", bin.to_str().unwrap()]).ok();

    let run_cli = |mode: &str, url: &str, ca: &str| -> Run {
        let o = Command::new(&bin)
            .args([mode, url, ca])
            .env("KER_MEM_LIMIT_MB", "1024")
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
            .output()
            .expect("run tls-cli");
        Run {
            code: o.status.code().unwrap_or(-1),
            out: String::from_utf8_lossy(&o.stdout).into_owned(),
            err: String::from_utf8_lossy(&o.stderr).into_owned(),
        }
    };

    // (a) TLS 1.3 valid server: IP SAN GET, binary POST, chunked GET, DNS SAN (`localhost`) GET.
    {
        let srv = PyServer::spawn(&t, "tls13", "normal", "1.3", &pki.valid_cert, &pki.valid_key, 4, "");
        let ca = pki.ca_pem.to_str().unwrap();

        let r1 = run_cli("get", &format!("https://127.0.0.1:{}/hello", srv.port), ca);
        r1.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r1.out), 0, "{}", r1.dump());
        assert_eq!(program_output(&r1.out).trim(), "ok:200:Some(\"ok:GET:/hello:TLSv1.3:http/1.1\")");

        let r2 = run_cli("post-bin", &format!("https://127.0.0.1:{}/echo-bin", srv.port), ca);
        r2.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r2.out), 0, "{}", r2.dump());
        assert_eq!(program_output(&r2.out).trim(), "ok:200:[0, 2, 255, 0, 66, 127, 0]");

        let r3 = run_cli("get", &format!("https://127.0.0.1:{}/chunked", srv.port), ca);
        r3.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r3.out), 0, "{}", r3.dump());
        assert_eq!(program_output(&r3.out).trim(), "ok:200:Some(\"chunk-hello\")");

        let r4 = run_cli("get", &format!("https://localhost:{}/dns-san", srv.port), ca);
        r4.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r4.out), 0, "{}", r4.dump());
        assert_eq!(program_output(&r4.out).trim(), "ok:200:Some(\"ok:GET:/dns-san:TLSv1.3:http/1.1\")");

        let logs = srv.finish();
        assert_eq!(logs.len(), 4);
        assert_eq!(logs[1].get("body_hex").and_then(Json::as_str), Some("0002ff00427f00"));
        assert_eq!(logs[3].get("tls_version").and_then(Json::as_str), Some("TLSv1.3"));
        assert_eq!(logs[3].get("alpn").and_then(Json::as_str), Some("http/1.1"));
    }

    // (b) TLS 1.2-only server with custom CA Bytes succeeds.
    {
        let srv = PyServer::spawn(&t, "tls12", "normal", "1.2", &pki.valid_cert, &pki.valid_key, 1, "");
        let r = run_cli("get", &format!("https://127.0.0.1:{}/tls12", srv.port), pki.ca_pem.to_str().unwrap());
        r.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r.out), 0, "{}", r.dump());
        assert_eq!(program_output(&r.out).trim(), "ok:200:Some(\"ok:GET:/tls12:TLSv1.2:http/1.1\")");
        let logs = srv.finish();
        assert_eq!(logs[0].get("tls_version").and_then(Json::as_str), Some("TLSv1.2"));
    }

    // (c) Untrusted CA: default system roots (even with SSL_CERT_FILE/OPENSSL_CONF
    //     poisoned in env!), wrong custom CA, and corrupt CA PEM all fail closed!
    {
        let srv = PyServer::spawn(&t, "untrusted", "normal", "1.3", &pki.valid_cert, &pki.valid_key, 4, "");
        let r_sys = run_cli("get", &format!("https://127.0.0.1:{}/sys", srv.port), "");
        r_sys.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r_sys.out), 0, "{}", r_sys.dump());
        assert!(program_output(&r_sys.out).starts_with("err:TlsError("), "expected TlsError for default roots:\n{}", r_sys.dump());

        // Poisoning SSL_CERT_FILE with our test CA and OPENSSL_CONF with a bogus path
        // MUST NOT override compiled-in roots or load env-selected config!
        let o_env = Command::new(&bin)
            .args(["get", &format!("https://127.0.0.1:{}/env-poison", srv.port), ""])
            .env("KER_MEM_LIMIT_MB", "1024")
            .env("SSL_CERT_FILE", &pki.ca_pem)
            .env("SSL_CERT_DIR", pki.ca_pem.parent().unwrap())
            .env("OPENSSL_CONF", "/nonexistent/ker-poison-openssl.cnf")
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
            .output()
            .expect("run tls-cli with SSL_CERT_FILE");
        let r_env = Run {
            code: o_env.status.code().unwrap_or(-1),
            out: String::from_utf8_lossy(&o_env.stdout).into_owned(),
            err: String::from_utf8_lossy(&o_env.stderr).into_owned(),
        };
        r_env.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r_env.out), 0, "{}", r_env.dump());
        assert!(
            program_output(&r_env.out).starts_with("err:TlsError("),
            "SSL_CERT_FILE env var must NEVER inject a trusted CA:\n{}",
            r_env.dump()
        );

        let r_other = run_cli("get", &format!("https://127.0.0.1:{}/other", srv.port), pki.other_ca_pem.to_str().unwrap());
        r_other.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r_other.out), 0, "{}", r_other.dump());
        assert!(program_output(&r_other.out).starts_with("err:TlsError("), "expected TlsError for wrong CA:\n{}", r_other.dump());

        let r_bad_pem = run_cli("get", &format!("https://127.0.0.1:{}/corrupt", srv.port), "CORRUPT");
        r_bad_pem.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r_bad_pem.out), 0, "{}", r_bad_pem.dump());
        assert!(program_output(&r_bad_pem.out).starts_with("err:TlsError("), "expected TlsError for corrupt CA PEM:\n{}", r_bad_pem.dump());
    }

    // (d) Wrong-SAN leaf (`DNS:wrong.invalid`) rejected for both IP and DNS dials.
    {
        let srv = PyServer::spawn(&t, "wrongsan", "normal", "1.3", &pki.wrong_san_cert, &pki.wrong_san_key, 2, "");
        let ca = pki.ca_pem.to_str().unwrap();
        for url in [format!("https://127.0.0.1:{}/a", srv.port), format!("https://localhost:{}/b", srv.port)] {
            let r = run_cli("get", &url, ca);
            r.ok().assert_clean_sanitizers();
            assert_eq!(live_bytes(&r.out), 0, "{}", r.dump());
            let out = program_output(&r.out);
            assert!(out.starts_with("err:TlsError("), "{url} must fail with TlsError:\n{}", r.dump());
        }
    }

    // (e) Expired leaf certificate rejected.
    {
        let srv = PyServer::spawn(&t, "expired", "normal", "1.3", &pki.expired_cert, &pki.expired_key, 1, "");
        let r = run_cli("get", &format!("https://127.0.0.1:{}/exp", srv.port), pki.ca_pem.to_str().unwrap());
        r.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r.out), 0, "{}", r.dump());
        let out = program_output(&r.out);
        assert!(out.starts_with("err:TlsError(") && out.to_ascii_lowercase().contains("expired"), "expected expired cert TlsError:\n{}", r.dump());
    }
}

// ===========================================================================
// 5. Live loopback redirects: default off, cross-origin cred strip, downgrade refusal
// ===========================================================================

const REDIRECT_MAIN: &str = r#"use ker_http

fn main() -> () ! {Console, Args, ReadFS, Net, Foreign, Diverge} {
  let argv = args()
  let follow = argv[0] == "on"
  let url = argv[1]
  let ca_path = argv[2]
  let ca_pem = if ca_path == "" {
    bytes::from_string("")
  } else {
    match read_file(ca_path) {
      Ok(s) => bytes::from_string(s),
      Err(_) => bytes::from_string(""),
    }
  }
  let cfg = ker_http::ClientConfig {
    ..ker_http::default_config(),
    public_only: false,
    follow_redirects: follow,
    ca_pem,
  }
  let hdrs = [
    ker_http::Header { name: "Authorization", value: "Bearer topsecret" },
    ker_http::Header { name: "Cookie", value: "session=abc123" },
    ker_http::Header { name: "Proxy-Authorization", value: "Basic secret" },
    ker_http::Header { name: "X-Trace", value: "trace-42" },
  ]
  ker_http::with_net(fn() {
    match ker_http::get_with_headers(url, hdrs, cfg) {
      Ok(r) => println("ok:{r.status}:{show(bytes::to_string(r.body))}"),
      Err(e) => println("err:{show(e)}"),
    }
  })
}
"#;

#[test]
fn live_loopback_redirects_strip_credentials_and_refuse_downgrade() {
    let t = Temp::new("redir");
    copy_ker_http(&t);
    let pki = TestPki::generate(&t);

    write_pkg_manifest(&t, "cli", "cli", &[("ker_http", "../ker-http")]);
    t.write("cli/src/main.ker", REDIRECT_MAIN);
    grant_caps(
        &t,
        "cli",
        &[("ker_http", "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\"]")],
    );
    let bin = t.path("redir-cli");
    ker(&t.path("cli"), &["build", "--asan", "--stats", ".", "--out", bin.to_str().unwrap()]).ok();

    let run_redir = |follow: &str, url: &str, ca: &str| -> Run {
        let o = Command::new(&bin)
            .args([follow, url, ca])
            .env("KER_MEM_LIMIT_MB", "1024")
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
            .output()
            .expect("run redir-cli");
        Run {
            code: o.status.code().unwrap_or(-1),
            out: String::from_utf8_lossy(&o.stdout).into_owned(),
            err: String::from_utf8_lossy(&o.stderr).into_owned(),
        }
    };

    // (a) Default follow_redirects = false returns 302 untouched; target gets 0 hits.
    {
        let target = ZeroHitListener::start();
        let loc = format!("http://127.0.0.1:{}/final", target.port);
        let hop1 = PyServer::spawn(&t, "r_off", "redirect", "plain", &pki.valid_cert, &pki.valid_key, 1, &loc);
        let r = run_redir("off", &format!("http://127.0.0.1:{}/start", hop1.port), "");
        r.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r.out), 0, "{}", r.dump());
        assert_eq!(program_output(&r.out).trim(), "ok:302:Some(\"\")");
        assert_eq!(target.hits(), 0, "redirect-off client must not dial redirect target");
    }

    // (b) Opt-in follow_redirects = true across two local ports strips Authorization,
    //     Cookie, and Proxy-Authorization while preserving X-Trace!
    {
        let hop2 = PyServer::spawn(&t, "r_hop2", "normal", "plain", &pki.valid_cert, &pki.valid_key, 1, "");
        let loc = format!("http://127.0.0.1:{}/final", hop2.port);
        let hop1 = PyServer::spawn(&t, "r_hop1", "redirect", "plain", &pki.valid_cert, &pki.valid_key, 1, &loc);
        let r = run_redir("on", &format!("http://127.0.0.1:{}/start", hop1.port), "");
        r.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r.out), 0, "{}", r.dump());
        assert_eq!(program_output(&r.out).trim(), "ok:200:Some(\"ok:GET:/final:plain:\")");

        let log1 = hop1.finish();
        let log2 = hop2.finish();
        let h1 = log1[0].get("headers").unwrap();
        let h2 = log2[0].get("headers").unwrap();
        assert_eq!(h1.get("authorization").and_then(Json::as_str), Some("Bearer topsecret"));
        assert_eq!(h1.get("cookie").and_then(Json::as_str), Some("session=abc123"));
        assert_eq!(h1.get("proxy-authorization").and_then(Json::as_str), Some("Basic secret"));
        assert_eq!(h1.get("x-trace").and_then(Json::as_str), Some("trace-42"));

        assert_eq!(h2.get("authorization"), None, "Authorization leaked across ports: {h2:?}");
        assert_eq!(h2.get("cookie"), None, "Cookie leaked across ports: {h2:?}");
        assert_eq!(h2.get("proxy-authorization"), None, "Proxy-Authorization leaked across ports: {h2:?}");
        assert_eq!(h2.get("x-trace").and_then(Json::as_str), Some("trace-42"));
    }

    // (c) HTTPS -> HTTP redirect downgrade refused with 0 hits on plain HTTP target!
    {
        let plain_target = ZeroHitListener::start();
        let loc = format!("http://127.0.0.1:{}/downgraded", plain_target.port);
        let https_hop = PyServer::spawn(&t, "r_down", "redirect", "1.3", &pki.valid_cert, &pki.valid_key, 1, &loc);
        let r = run_redir("on", &format!("https://127.0.0.1:{}/secure", https_hop.port), pki.ca_pem.to_str().unwrap());
        r.ok().assert_clean_sanitizers();
        assert_eq!(live_bytes(&r.out), 0, "{}", r.dump());
        let out = program_output(&r.out);
        assert!(out.starts_with("err:RedirectError(") && out.contains("downgrade"), "expected downgrade RedirectError:\n{}", r.dump());
        assert_eq!(plain_target.hits(), 0, "HTTPS->HTTP downgrade target received a connection!");
    }
}

// ===========================================================================
// 6. Capability, SSRF, confused-deputy, and ker audit gates
// ===========================================================================

#[test]
fn capability_ssrf_confused_deputy_and_audit_gates() {
    let t = Temp::new("sec-gates");
    copy_ker_http(&t);

    // (a) Missing NativeFFI / Foreign / Net in ker.caps -> E_CAPS_UNGRANTED.
    write_pkg_manifest(&t, "app", "app", &[("ker_http", "../ker-http")]);
    t.write(
        "app/src/main.ker",
        "use ker_http\n\nfn main() -> () ! {Console, Args, Net, Foreign, Diverge} {\n  let argv = args()\n  let url = argv[0]\n  let pub_only = argv[1] == \"pub\"\n  let cfg = ker_http::ClientConfig { ..ker_http::default_config(), public_only: pub_only }\n  ker_http::with_net(fn() {\n    match ker_http::get(url, cfg) {\n      Ok(r) => println(\"ok:{r.status}\"),\n      Err(e) => println(\"err:{show(e)}\"),\n    }\n  })\n}\n",
    );
    for (body, missing) in [
        ("caps = [\"Net\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\"]", "NativeFFI"),
        ("caps = [\"Net\", \"NativeFFI\"]\nnet_hosts = [\"127.0.0.1\"]", "Foreign"),
        ("caps = [\"NativeFFI\", \"Foreign\"]", "Net"),
    ] {
        grant_caps(&t, "app", &[("ker_http", body)]);
        ker(&t.path("app"), &["build", "."]).fails(1, "E_CAPS_UNGRANTED").mentions(missing);
    }

    // (b) `net_hosts = ["allowed.test"]` denies `127.0.0.1` BEFORE connect (0 hits!)
    //     and denies disallowed DNS names with 0 DNS queries!
    {
        let sink = ZeroHitListener::start();
        grant_caps(
            &t,
            "app",
            &[("ker_http", "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"allowed.test\"]")],
        );
        let bin = t.path("cap-deny-bin");
        ker(&t.path("app"), &["build", ".", "--out", bin.to_str().unwrap()]).ok();

        let run_one = |url: &str| -> Run {
            let o = Command::new(&bin)
                .args([url, "any"])
                .env("KER_MEM_LIMIT_MB", "1024")
                .output()
                .expect("run cap-deny-bin");
            Run {
                code: o.status.code().unwrap_or(-1),
                out: String::from_utf8_lossy(&o.stdout).into_owned(),
                err: String::from_utf8_lossy(&o.stderr).into_owned(),
            }
        };

        let r_ip = run_one(&format!("http://127.0.0.1:{}/secret", sink.port));
        r_ip.ok().mentions("E_NET_DENIED");
        let r_dns = run_one(&format!("http://denied.test:{}/secret", sink.port));
        r_dns.ok().mentions("E_NET_DENIED");
        assert_eq!(sink.hits(), 0, "denied net_hosts dial reached loopback listener!");
    }

    // (c) SSRF with `public_only = true`: loopback, metadata, RFC1918, and IPv4-mapped IPv6
    //     all denied with E_NET_DENIED and 0 hits on loopback listener!
    {
        let sink = ZeroHitListener::start();
        grant_caps(
            &t,
            "app",
            &[(
                "ker_http",
                "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\", \"169.254.169.254\", \"10.0.0.1\", \"::ffff:127.0.0.1\"]",
            )],
        );
        let bin = t.path("ssrf-bin");
        ker(&t.path("app"), &["build", ".", "--out", bin.to_str().unwrap()]).ok();

        for target_url in [
            format!("http://127.0.0.1:{}/", sink.port),
            "http://169.254.169.254/latest/meta-data/".to_string(),
            "http://10.0.0.1/admin".to_string(),
            format!("http://[::ffff:127.0.0.1]:{}/", sink.port),
        ] {
            let o = Command::new(&bin)
                .args([&target_url, "pub"])
                .env("KER_MEM_LIMIT_MB", "1024")
                .output()
                .expect("run ssrf-bin");
            let r = Run {
                code: o.status.code().unwrap_or(-1),
                out: String::from_utf8_lossy(&o.stdout).into_owned(),
                err: String::from_utf8_lossy(&o.stderr).into_owned(),
            };
            r.ok().mentions("E_NET_DENIED");
        }
        assert_eq!(sink.hits(), 0, "SSRF-blocked dial reached loopback listener!");
    }

    // (d) Confused-deputy gate:
    //     `deputy_app` -> `helper_dep` (net_hosts = ["allowed.test"])
    //                  -> `ker_http`   (net_hosts = ["127.0.0.1", "allowed.test"])
    //     Calling `helper_dep` to fetch `http://127.0.0.1:<port>/` MUST fail with
    //     E_NET_DENIED (0 connections!), while `deputy_app` calling `ker_http`
    //     directly succeeds!
    {
        write_pkg_manifest(&t, "helper_dep", "helper_dep", &[("ker_http", "../ker-http")]);
        t.write(
            "helper_dep/src/lib.ker",
            "use ker_http\n\npub fn fetch(url: String) -> String ! {Net, Foreign, Diverge} {\n  let cfg = ker_http::ClientConfig { ..ker_http::default_config(), public_only: false }\n  ker_http::with_net(fn() {\n    match ker_http::get(url, cfg) {\n      Ok(r) => \"ok:{r.status}\",\n      Err(e) => \"err:{show(e)}\",\n    }\n  })\n}\n",
        );
        write_pkg_manifest(&t, "deputy_app", "deputy_app", &[("helper_dep", "../helper_dep"), ("ker_http", "../ker-http")]);
        t.write(
            "deputy_app/src/main.ker",
            "use helper_dep\nuse ker_http\n\nfn main() -> () ! {Console, Args, Net, Foreign, Diverge} {\n  let argv = args()\n  let denied_url = argv[0]\n  let ok_url = argv[1]\n  println(\"helper:{helper_dep::fetch(denied_url)}\")\n  let cfg = ker_http::ClientConfig { ..ker_http::default_config(), public_only: false }\n  let direct = ker_http::with_net(fn() {\n    match ker_http::get(ok_url, cfg) {\n      Ok(r) => \"ok:{r.status}\",\n      Err(e) => \"err:{show(e)}\",\n    }\n  })\n  println(\"direct:{direct}\")\n}\n",
        );
        grant_caps(
            &t,
            "deputy_app",
            &[
                ("helper_dep", "caps = [\"Net\", \"Foreign\"]\nnet_hosts = [\"allowed.test\"]"),
                ("ker_http", "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\", \"allowed.test\"]"),
            ],
        );

        let bin = t.path("deputy-bin");
        ker(&t.path("deputy_app"), &["build", ".", "--out", bin.to_str().unwrap()]).ok();

        let sink = ZeroHitListener::start();
        let pki = TestPki::generate(&t);
        let ok_srv = PyServer::spawn(&t, "dep_ok", "normal", "plain", &pki.valid_cert, &pki.valid_key, 1, "");

        let o = Command::new(&bin)
            .args([format!("http://127.0.0.1:{}/secret", sink.port), format!("http://127.0.0.1:{}/ok", ok_srv.port)])
            .env("KER_MEM_LIMIT_MB", "1024")
            .output()
            .expect("run deputy-bin");
        let r = Run {
            code: o.status.code().unwrap_or(-1),
            out: String::from_utf8_lossy(&o.stdout).into_owned(),
            err: String::from_utf8_lossy(&o.stderr).into_owned(),
        };
        r.ok();
        let lines: Vec<&str> = r.out.lines().collect();
        assert!(
            lines[0].starts_with("helper:err:") && lines[0].contains("E_NET_DENIED") && lines[0].contains("helper_dep"),
            "confused deputy was not denied for helper_dep:\n{}",
            r.dump()
        );
        assert_eq!(sink.hits(), 0, "confused-deputy dial reached loopback listener!");
        assert_eq!(lines[1], "direct:ok:200", "direct root call to ker_http should succeed:\n{}", r.dump());
    }

    // (e) `ker audit` (text and JSON) reports non-erasable Foreign + NativeFFI + Net
    //     and lists all `kh_tls_*` extern symbols.
    {
        let a = ker(&t.path("deputy_app"), &["audit", "."]);
        a.ok()
            .mentions("Foreign")
            .mentions("NativeFFI")
            .mentions("Net")
            .mentions("non-erasable");
        for sym in [
            "kh_tls_new",
            "kh_tls_feed_in",
            "kh_tls_take_out",
            "kh_tls_handshake",
            "kh_tls_write_plain",
            "kh_tls_read_plain",
            "kh_tls_shutdown",
            "kh_tls_last_error",
        ] {
            a.mentions(sym);
        }

        let j = ker(&t.path("deputy_app"), &["audit", "--json", "."]);
        j.ok()
            .mentions("\"erasable\": false")
            .mentions("\"native_ffi\": true")
            .mentions("\"NativeFFI\"")
            .mentions("\"Net\"")
            .mentions("\"symbol\": \"kh_tls_new\"")
            .mentions("\"symbol\": \"kh_tls_handshake\"")
            .mentions("\"symbol\": \"kh_tls_read_plain\"")
            .mentions("\"symbol\": \"kh_tls_write_plain\"");
    }
}

// ===========================================================================
// 7. Live loopback 1xx interim responses (A2/F8) & 1-byte fragmented TLS (A3)
// ===========================================================================

#[test]
fn live_loopback_1xx_interim_responses_and_101_rejection() {
    use std::io::{Read, Write};

    let t = Temp::new("interim-1xx");
    copy_ker_http(&t);
    write_pkg_manifest(&t, "cli", "cli", &[("ker_http", "../ker-http")]);
    t.write("cli/src/main.ker", TLS_CLIENT_MAIN);
    grant_caps(
        &t,
        "cli",
        &[("ker_http", "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\"]")],
    );
    let bin = t.path("interim-cli");
    ker(&t.path("cli"), &["build", "--asan", "--stats", ".", "--out", bin.to_str().unwrap()]).ok();

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind 1xx server");
    let port = listener.local_addr().unwrap().port();
    let srv_thread = thread::spawn(move || {
        for _ in 0..4 {
            let (mut sock, _) = listener.accept().expect("accept 1xx client");
            let _ = sock.set_read_timeout(Some(Duration::from_secs(5)));
            let mut req = Vec::new();
            let mut buf = [0u8; 4096];
            while !req.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = sock.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                req.extend_from_slice(&buf[..n]);
            }
            let head = String::from_utf8_lossy(&req);
            let target = head.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("/");
            match target {
                "/early-combined" => {
                    let wire = b"HTTP/1.1 103 Early Hints\r\nLink: </style.css>; rel=preload\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nhints-ok";
                    let _ = sock.write_all(wire);
                }
                "/continue-split" => {
                    let _ = sock.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
                    let _ = sock.flush();
                    thread::sleep(Duration::from_millis(15));
                    let _ = sock.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\ncontinue-ok",
                    );
                }
                "/multi-chunked" => {
                    let _ = sock.write_all(b"HTTP/1.1 103 Early Hints\r\nLink: </a>\r\n\r\n");
                    let _ = sock.flush();
                    thread::sleep(Duration::from_millis(10));
                    let _ = sock.write_all(
                        b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n2\r\nab\r\n2\r\ncd\r\n0\r\n\r\n",
                    );
                }
                "/upgrade-101" => {
                    let _ = sock.write_all(
                        b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n",
                    );
                }
                _ => {
                    let _ = sock.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                }
            }
            let _ = sock.flush();
        }
    });

    let run_get = |path: &str| -> Run {
        let url = format!("http://127.0.0.1:{port}{path}");
        let o = Command::new(&bin)
            .args(["get", &url, ""])
            .env("KER_MEM_LIMIT_MB", "1024")
            .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
            .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
            .output()
            .expect("run interim-cli");
        Run {
            code: o.status.code().unwrap_or(-1),
            out: String::from_utf8_lossy(&o.stdout).into_owned(),
            err: String::from_utf8_lossy(&o.stderr).into_owned(),
        }
    };

    let r1 = run_get("/early-combined");
    r1.ok().assert_clean_sanitizers();
    assert_eq!(live_bytes(&r1.out), 0, "{}", r1.dump());
    assert_eq!(program_output(&r1.out).trim(), "ok:200:Some(\"hints-ok\")", "{}", r1.dump());

    let r2 = run_get("/continue-split");
    r2.ok().assert_clean_sanitizers();
    assert_eq!(live_bytes(&r2.out), 0, "{}", r2.dump());
    assert_eq!(program_output(&r2.out).trim(), "ok:200:Some(\"continue-ok\")", "{}", r2.dump());

    let r3 = run_get("/multi-chunked");
    r3.ok().assert_clean_sanitizers();
    assert_eq!(live_bytes(&r3.out), 0, "{}", r3.dump());
    assert_eq!(program_output(&r3.out).trim(), "ok:200:Some(\"abcd\")", "{}", r3.dump());

    let r4 = run_get("/upgrade-101");
    r4.ok().assert_clean_sanitizers();
    assert_eq!(live_bytes(&r4.out), 0, "{}", r4.dump());
    let out4 = program_output(&r4.out);
    assert!(
        out4.starts_with("err:ProtocolError(") && out4.contains("101"),
        "expected ProtocolError for 101 Switching Protocols:\n{}",
        r4.dump()
    );

    srv_thread.join().expect("join 1xx server");
}

const PY_FRAG_TLS_SERVER: &str = r#"import json, socket, ssl, sys, time

cert, key, log_path = sys.argv[1], sys.argv[2], sys.argv[3]
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(certfile=cert, keyfile=key)
ctx.set_alpn_protocols(["http/1.1"])
ctx.minimum_version = ssl.TLSVersion.TLSv1_3
ctx.maximum_version = ssl.TLSVersion.TLSv1_3

srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
srv.bind(("127.0.0.1", 0))
srv.listen(4)
port = srv.getsockname()[1]
print(f"READY {port}", flush=True)

def drip_one_byte(raw, data, counter):
    for i in range(len(data)):
        raw.sendall(data[i:i+1])
        counter[0] += 1
        time.sleep(0.0001)

raw, _ = srv.accept()
raw.settimeout(30.0)
raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

in_bio = ssl.MemoryBIO()
out_bio = ssl.MemoryBIO()
tls = ctx.wrap_bio(in_bio, out_bio, server_side=True)

hs_bytes = [0]
app_bytes = [0]

try:
    while True:
        try:
            tls.do_handshake()
            out = out_bio.read()
            if out:
                drip_one_byte(raw, out, hs_bytes)
            break
        except ssl.SSLWantReadError:
            out = out_bio.read()
            if out:
                drip_one_byte(raw, out, hs_bytes)
            chunk = raw.recv(4096)
            if not chunk:
                raise RuntimeError("EOF during handshake")
            in_bio.write(chunk)
        except ssl.SSLWantWriteError:
            out = out_bio.read()
            if out:
                drip_one_byte(raw, out, hs_bytes)

    req_buf = b""
    while b"\r\n\r\n" not in req_buf:
        try:
            piece = tls.read(4096)
            if not piece:
                break
            req_buf += piece
        except ssl.SSLWantReadError:
            out = out_bio.read()
            if out:
                drip_one_byte(raw, out, hs_bytes)
            chunk = raw.recv(4096)
            if not chunk:
                break
            in_bio.write(chunk)

    payload = b"frag-" * 260  # 1300 bytes (> 1150)
    resp = (
        f"HTTP/1.1 200 OK\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode("ascii")
        + payload
    )
    tls.write(resp)
    out = out_bio.read()
    if out:
        drip_one_byte(raw, out, app_bytes)

    try:
        tls.unwrap()
    except (ssl.SSLWantReadError, ssl.SSLWantWriteError, OSError):
        pass
    out = out_bio.read()
    if out:
        try:
            drip_one_byte(raw, out, app_bytes)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(json.dumps({"ok": True, "hs_bytes": hs_bytes[0], "app_bytes": app_bytes[0]}) + "\n")
except Exception as e:
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write(json.dumps({"ok": False, "error": str(e), "hs_bytes": hs_bytes[0], "app_bytes": app_bytes[0]}) + "\n")
finally:
    try:
        raw.close()
    except Exception:
        pass
    srv.close()
"#;

#[test]
fn live_loopback_fragmented_one_byte_tls_handshake_and_response() {
    let t = Temp::new("frag-tls");
    copy_ker_http(&t);
    let pki = TestPki::generate(&t);

    write_pkg_manifest(&t, "cli", "cli", &[("ker_http", "../ker-http")]);
    t.write("cli/src/main.ker", TLS_CLIENT_MAIN);
    grant_caps(
        &t,
        "cli",
        &[("ker_http", "caps = [\"Net\", \"NativeFFI\", \"Foreign\"]\nnet_hosts = [\"127.0.0.1\"]")],
    );
    let bin = t.path("frag-tls-cli");
    ker(&t.path("cli"), &["build", "--asan", "--stats", ".", "--out", bin.to_str().unwrap()]).ok();

    let script = t.write("frag_tls_srv.py", PY_FRAG_TLS_SERVER);
    let log_path = t.path("frag_tls.json");
    let mut child = Command::new("python3")
        .arg(&script)
        .args([
            pki.valid_cert.to_str().unwrap(),
            pki.valid_key.to_str().unwrap(),
            log_path.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn fragmented TLS server");
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).expect("read READY line");
    let port: u16 = line
        .trim()
        .strip_prefix("READY ")
        .unwrap_or_else(|| panic!("frag tls server failed to print READY: {line:?}"))
        .parse()
        .expect("parse port");

    let url = format!("https://127.0.0.1:{port}/frag");
    let o = Command::new(&bin)
        .args(["get", &url, pki.ca_pem.to_str().unwrap()])
        .env("KER_MEM_LIMIT_MB", "1024")
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .output()
        .expect("run frag-tls-cli");
    let r = Run {
        code: o.status.code().unwrap_or(-1),
        out: String::from_utf8_lossy(&o.stdout).into_owned(),
        err: String::from_utf8_lossy(&o.stderr).into_owned(),
    };
    let _ = child.wait();

    let log_text = fs::read_to_string(&log_path).expect("read frag tls server log");
    let log_json = Json::parse(log_text.trim()).expect("parse frag tls server log");
    assert_eq!(log_json.get("ok").and_then(Json::as_bool), Some(true), "server log: {log_text}");
    assert!(
        log_json.get("hs_bytes").and_then(Json::as_i64).unwrap_or(0) > 600,
        "expected >600 1-byte handshake writes: {log_text}"
    );
    assert!(
        log_json.get("app_bytes").and_then(Json::as_i64).unwrap_or(0) > 1300,
        "expected >1300 1-byte response writes: {log_text}"
    );

    r.ok().assert_clean_sanitizers();
    assert_eq!(live_bytes(&r.out), 0, "{}", r.dump());
    let expected_body = "frag-".repeat(260);
    assert_eq!(
        program_output(&r.out).trim(),
        format!("ok:200:Some(\"{expected_body}\")"),
        "{}",
        r.dump()
    );
}
