# `ker_http` — Official Ker HTTP/1.1 & HTTPS Companion Package

`ker_http` pairs a pure-Ker, hardened HTTP/1.1 client/server with a minimal
**Sans-I/O OpenSSL 3 memory-BIO TLS shim** (`csrc/kh_tls.{h,c}`).

## Security Architecture

- **Zero socket / DNS / env I/O in C (and no file I/O except default CA roots):**
  `csrc/kh_tls.c` touches only OpenSSL memory BIOs (`BIO_new(BIO_s_mem())`), with
  no file I/O in C except OpenSSL's compiled-in default CA locations when
  `ca_pem` is empty (zero file I/O when `ca_pem` bytes are supplied). All
  dialing, DNS resolution, SSRF filtering (`public_only = true` by default), and
  `ker.caps` `net_hosts` enforcement stay inside Ker's capability-checked `Net`
  layer (`net::dial`).
- **Strict TLS 1.2+ with mandatory peer verification:** initializes OpenSSL
  with `OPENSSL_INIT_NO_LOAD_CONFIG`, loads compiled-in system root locations
  (never `SSL_CERT_FILE`), loads custom CA PEM bundles strictly from `Bytes`
  in memory, enforces `SSL_VERIFY_PEER` (no insecure off switch), sets SNI and
  strict SAN hostname/IP verification (`X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS`
  / `X509_VERIFY_PARAM_set1_ip_asc`), disables renegotiation and session
  tickets, and never ignores unexpected EOF.
- **Hardened HTTP/1.1:** client owns `Host`, `Content-Length`,
  `Transfer-Encoding`, and `Connection: close` (one request per connection).
  Rejects CRLF injection, `TE`+`CL` smuggling, duplicate/overflowing
  `Content-Length` (parsed via `Checked[Int]`), obs-fold, bare LF/CR, and
  enforces 64 KiB header / 100 header / `max_body` caps before allocation.
- **Safe redirects:** off by default (`follow_redirects = false`); when
  enabled, capped at 10 hops, refuses HTTPS → HTTP downgrades, strips
  `Authorization`, `Cookie`, and `Proxy-Authorization` on any scheme/host/port
  change, and performs a fresh `net::dial` on every hop.

## `ker.toml` & `ker.caps`

Add `ker_http` as a path dependency in your `ker.toml`:

```toml
[dependencies]
ker_http = { path = "../packages/ker-http" }
```

Grant `ker_http` its required capabilities and explicit host allowlist in
`ker.caps` (pinning its package digest from `ker audit --json`):

```toml
[grant.ker_http]
digest = "sha256:<digest-from-ker-audit>"
caps = ["Net", "NativeFFI", "Foreign"]
net_hosts = ["api.example.com"]
```

## Example

```ker,no_run
use ker_http

fn main() -> () ! {Console, Net, Foreign, Diverge} {
  let cfg = ker_http::default_config()
  let res = ker_http::with_net(fn() {
    ker_http::get("https://api.example.com/status", cfg)
  })
  match res {
    Ok(resp) => println("status={resp.status} bytes={len(resp.body)}"),
    Err(err) => println("http error: {show(err)}"),
  }
}
```

## Hermetic Testing

Pure HTTP/1.1, URL, smuggling, chunked, and redirect tests run hermetically on
the reference evaluator via `ker_http::with_mock`:

```sh
KER_MEM_LIMIT_MB=1024 ker test packages/ker-http
```
