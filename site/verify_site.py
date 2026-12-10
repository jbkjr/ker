#!/usr/bin/env python3
"""Automated verification harness for the Ker v1.2 static website.

Zero external dependencies (Python 3 stdlib only).

Checks:
  1. Every `site/snippets/*.ker` file passes:
     - `ker fmt --check`
     - `ker check --strict`
     - `ker test --no-cache` (when `test ` or `law ` is present)
     - `ker run --eval` == `ker run --native-only --asan --stats`
       with zero ASan/UBSan findings and `live_bytes=0` (and `device_live_bytes=0` if present)
     - All invocations bounded by KER_MEM_LIMIT_MB=1024 and 30s timeout.
  2. With `--emit-outputs`, writes verbatim compiler outputs, `ker audit`,
     and native `--stats` lines to `site/snippets/outputs.json`.
  3. When `site/*.html` files exist:
     - Every `<pre data-snippet="NAME.ker"><code>...</code></pre>` is an exact
       contiguous slice (or full copy) of `site/snippets/NAME.ker`.
     - Every local `href` / `src` resolves to a real file and `#id` anchor.
     - Zero `TODO` / `TBD` / `Lorem ipsum` placeholders.
     - Every `data-bench` datum appears verbatim in `BENCHMARKS.md`.
  4. When `site/assets/app.js` exists, verifies syntax with `node --check`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from urllib.parse import urlsplit

SITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SITE_DIR.parent
SNIPPETS_DIR = SITE_DIR / "snippets"
OUTPUTS_JSON = SNIPPETS_DIR / "outputs.json"
APP_JS = SITE_DIR / "assets" / "app.js"
BENCHMARKS_MD = REPO_ROOT / "BENCHMARKS.md"

SANITIZER_MARKERS = (
    "AddressSanitizer",
    "LeakSanitizer",
    "UndefinedBehaviorSanitizer",
    "runtime error:",
)
PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD)\b|lorem\s+ipsum", re.IGNORECASE)
HAS_TESTS_RE = re.compile(r'^(?:test\s+"|test\s+laws\s+|itest\s+"|\s*law\s+)', re.M)
HAS_MAIN_RE = re.compile(r"^fn\s+main\s*\(", re.M)
TEST_RESULT_RE = re.compile(r"^result:\s+(\d+)\s+passed,\s+(\d+)\s+failed", re.M)


@dataclass
class RunResult:
    args: list[str]
    code: int | None
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.code == 0

    def combined(self) -> str:
        text = (self.stdout + ("\n" if self.stdout and self.stderr else "") + self.stderr).strip()
        return text or "(no output)"


def run_bounded(
    cmd: list[str],
    timeout: float,
    cwd: Path,
    env: dict[str, str],
) -> tuple[int | None, str, str]:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, err = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
            proc.wait()
            out, err = "", ""
        return None, out or "", err or ""
    return proc.returncode, out, err


class KerRunner:
    def __init__(self, binary: Path, timeout: float = 30.0) -> None:
        self.binary = binary
        self.timeout = timeout

    def run(self, *args: str, extra_env: dict[str, str] | None = None) -> RunResult:
        env = dict(os.environ)
        env["KER_MEM_LIMIT_MB"] = "1024"
        if extra_env:
            env.update(extra_env)
        cmd = [str(self.binary), *args]
        code, out, err = run_bounded(cmd, self.timeout, cwd=REPO_ROOT, env=env)
        if code is None:
            return RunResult(
                list(args),
                None,
                out,
                f"timed out after {self.timeout:g}s: {' '.join(cmd)}",
            )
        return RunResult(list(args), code, out, err)


def resolve_ker_binary(raw: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        candidate = REPO_ROOT / p
        if candidate.is_file():
            return candidate.resolve()
    if p.is_file():
        return p.resolve()
    found = shutil.which(raw)
    if found:
        return Path(found).resolve()
    print(f"error: ker binary not found: {raw}", file=sys.stderr)
    sys.exit(2)


def strip_stats_lines(text: str, *, eval_mode: bool) -> tuple[str, list[str]]:
    clean_lines: list[str] = []
    stats_lines: list[str] = []
    for line in text.splitlines():
        if eval_mode and line.startswith("[stats "):
            stats_lines.append(line)
        elif not eval_mode and line.startswith("STATS "):
            stats_lines.append(line)
        else:
            clean_lines.append(line)
    clean = ("\n".join(clean_lines) + "\n") if clean_lines else ""
    return clean, stats_lines


def verify_snippet(ker: KerRunner, path: Path) -> tuple[str, list[str], dict[str, object]]:
    rel = str(path.relative_to(REPO_ROOT))
    src = path.read_text(encoding="utf-8")
    errors: list[str] = []
    record: dict[str, object] = {
        "file": path.name,
        "path": rel,
        "lines": len(src.splitlines()),
        "fmt": False,
        "check_strict": False,
        "has_tests": bool(HAS_TESTS_RE.search(src)),
        "tests_passed": 0,
        "test_output": "",
        "eval_stdout": "",
        "native_stdout": "",
        "eval_native_match": False,
        "stats_lines": [],
        "exit_stats": "",
        "live_bytes": None,
        "device_live_bytes": None,
        "audit": "",
    }

    # 1. ker fmt --check
    r_fmt = ker.run("fmt", "--check", rel)
    if r_fmt.ok:
        record["fmt"] = True
    else:
        errors.append(f"ker fmt --check failed:\n{r_fmt.combined()}")

    # 2. ker check --strict
    r_chk = ker.run("check", "--strict", rel)
    if r_chk.ok:
        record["check_strict"] = True
    else:
        errors.append(f"ker check --strict failed:\n{r_chk.combined()}")

    if errors:
        return path.name, errors, record

    # 3. ker test (when tests or executable laws appear)
    if record["has_tests"]:
        r_test = ker.run("test", "--no-cache", rel)
        record["test_output"] = r_test.stdout.strip()
        if not r_test.ok:
            errors.append(f"ker test failed:\n{r_test.combined()}")
        else:
            m = TEST_RESULT_RE.search(r_test.stdout)
            if not m or int(m.group(1)) < 1 or int(m.group(2)) != 0:
                errors.append(f"ker test reported unexpected summary:\n{r_test.stdout.strip()}")
            else:
                record["tests_passed"] = int(m.group(1))

    # 4. ker run --eval vs ker run --native-only --asan --stats
    if HAS_MAIN_RE.search(src):
        r_eval = ker.run("run", "--eval", rel)
        if not r_eval.ok:
            errors.append(f"ker run --eval failed:\n{r_eval.combined()}")
        else:
            eval_clean, _ = strip_stats_lines(r_eval.stdout, eval_mode=True)
            record["eval_stdout"] = eval_clean

            r_nat = ker.run(
                "run",
                "--native-only",
                "--asan",
                "--stats",
                rel,
                extra_env={
                    "ASAN_OPTIONS": "detect_leaks=0:halt_on_error=1:abort_on_error=0",
                    "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
                },
            )
            for marker in SANITIZER_MARKERS:
                if marker in r_nat.stderr or marker in r_nat.stdout:
                    errors.append(f"sanitizer triggered ({marker}):\n{r_nat.stderr.strip()}")
            if not r_nat.ok:
                errors.append(f"ker run --native-only --asan --stats failed:\n{r_nat.combined()}")
            else:
                nat_clean, stats_lines = strip_stats_lines(r_nat.stdout, eval_mode=False)
                record["native_stdout"] = nat_clean
                record["stats_lines"] = stats_lines
                if nat_clean != eval_clean:
                    errors.append(
                        f"--eval and --native-only outputs differ:\n--- eval ---\n{eval_clean}--- native ---\n{nat_clean}"
                    )
                else:
                    record["eval_native_match"] = True

                exits = [line for line in stats_lines if line.startswith("STATS label=exit ")]
                if not exits:
                    errors.append(f"missing `STATS label=exit` line in native output:\n{r_nat.stdout}")
                else:
                    exit_line = exits[-1]
                    record["exit_stats"] = exit_line
                    m_live = re.search(r"\blive_bytes=(-?\d+)", exit_line)
                    if not m_live or int(m_live.group(1)) != 0:
                        errors.append(f"memory leak detected on exit: {exit_line}")
                    else:
                        record["live_bytes"] = int(m_live.group(1))
                    m_dev = re.search(r"\bdevice_live_bytes=(-?\d+)", exit_line)
                    if m_dev:
                        dev_live = int(m_dev.group(1))
                        record["device_live_bytes"] = dev_live
                        if dev_live != 0:
                            errors.append(f"device memory leak detected on exit: {exit_line}")
    else:
        errors.append("snippet is missing `fn main(...)`")

    # 5. ker audit
    r_audit = ker.run("audit", rel)
    if r_audit.ok:
        record["audit"] = r_audit.stdout.strip()
    else:
        errors.append(f"ker audit failed:\n{r_audit.combined()}")

    return path.name, errors, record


# ---------------------------------------------------------------------------
# HTML / Link / Snippet / Benchmark / JS verification


class SiteHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.ids: set[str] = set()
        self.links: list[tuple[str, str, int]] = []  # (attr, url, line)
        self.snippets: list[tuple[str, str, int]] = []  # (filename, raw_code, line)
        self.bench_tags: list[tuple[str | None, str, int]] = []  # (attr_val, text, line)

        self._in_snippet_pre: str | None = None
        self._snippet_line: int = 0
        self._in_snippet_code: bool = False
        self._snippet_buf: list[str] = []
        self._code_depth: int = 0

        self._bench_stack: list[tuple[str | None, int, list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        line = self.getpos()[0]

        if "id" in attr_map and attr_map["id"]:
            self.ids.add(attr_map["id"])

        for link_attr in ("href", "src"):
            val = attr_map.get(link_attr)
            if val is not None:
                self.links.append((link_attr, val, line))

        if tag == "pre" and "data-snippet" in attr_map and attr_map["data-snippet"]:
            self._in_snippet_pre = attr_map["data-snippet"]
            self._snippet_line = line
            self._snippet_buf = []
            self._in_snippet_code = False
            self._code_depth = 0
        elif tag == "code" and self._in_snippet_pre is not None:
            self._in_snippet_code = True
            self._code_depth += 1

        if "data-bench" in attr_map:
            self._bench_stack.append((attr_map["data-bench"], line, []))

    def handle_endtag(self, tag: str) -> None:
        if tag == "code" and self._in_snippet_code:
            self._code_depth -= 1
            if self._code_depth <= 0:
                self._in_snippet_code = False
        elif tag == "pre" and self._in_snippet_pre is not None:
            raw = html.unescape("".join(self._snippet_buf))
            self.snippets.append((self._in_snippet_pre, raw, self._snippet_line))
            self._in_snippet_pre = None
            self._in_snippet_code = False
            self._snippet_buf = []

        if self._bench_stack:
            # Close topmost bench tag when its matching element ends?
            # Simple text capture for leaf bench spans/cells: pop on endtag if non-void.
            pass

    def handle_data(self, data: str) -> None:
        if self._in_snippet_code:
            self._snippet_buf.append(data)
        if self._bench_stack:
            self._bench_stack[-1][2].append(data)

    def handle_entityref(self, name: str) -> None:
        text = f"&{name};"
        if self._in_snippet_code:
            self._snippet_buf.append(text)
        if self._bench_stack:
            self._bench_stack[-1][2].append(html.unescape(text))

    def handle_charref(self, name: str) -> None:
        text = f"&#{name};"
        if self._in_snippet_code:
            self._snippet_buf.append(text)
        if self._bench_stack:
            self._bench_stack[-1][2].append(html.unescape(text))


class BenchTagParser(HTMLParser):
    """Exact depth-tracked extractor for elements carrying `data-bench`."""

    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[tuple[str | None, str, int]] = []
        self._stack: list[tuple[str, str | None, int, list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if "data-bench" in attr_map:
            line = self.getpos()[0]
            if tag in self.VOID_TAGS:
                self.items.append((attr_map["data-bench"], "", line))
            else:
                self._stack.append((tag, attr_map["data-bench"], line, []))

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == tag:
                _, attr_val, line, buf = self._stack.pop(idx)
                self.items.append((attr_val, "".join(buf).strip(), line))
                break

    def handle_data(self, data: str) -> None:
        for entry in self._stack:
            entry[3].append(data)


def normalize_code_block(text: str) -> str:
    text = text.replace("\r\n", "\n")
    if text.startswith("\n"):
        text = text[1:]
    if text.endswith("\n"):
        text = text[:-1]
    return text


def verify_html_files(html_files: list[Path]) -> list[str]:
    errors: list[str] = []
    parsed: dict[Path, SiteHTMLParser] = {}
    bench_text = BENCHMARKS_MD.read_text(encoding="utf-8") if BENCHMARKS_MD.is_file() else ""

    for html_path in html_files:
        raw = html_path.read_text(encoding="utf-8")
        p = SiteHTMLParser()
        p.feed(raw)
        p.close()
        parsed[html_path] = p

        # Placeholder check
        for m in PLACEHOLDER_RE.finditer(raw):
            line_no = raw.count("\n", 0, m.start()) + 1
            errors.append(f"{html_path.name}:{line_no}: forbidden placeholder `{m.group(0)}`")

        # Snippet exactness check
        for snippet_name, code_raw, line_no in p.snippets:
            snippet_path = SNIPPETS_DIR / snippet_name
            if not snippet_path.is_file():
                errors.append(f"{html_path.name}:{line_no}: data-snippet `{snippet_name}` not found in site/snippets/")
                continue
            canonical = normalize_code_block(snippet_path.read_text(encoding="utf-8"))
            shown = normalize_code_block(code_raw)
            if not shown:
                errors.append(f"{html_path.name}:{line_no}: empty snippet block for `{snippet_name}`")
                continue
            if shown != canonical and shown not in canonical:
                errors.append(
                    f"{html_path.name}:{line_no}: snippet `{snippet_name}` drifted from site/snippets/{snippet_name}"
                )

        # Benchmark data verification
        bp = BenchTagParser()
        bp.feed(raw)
        bp.close()
        for attr_val, text_val, line_no in bp.items:
            needle = (attr_val or "").strip() or text_val.strip()
            if not needle:
                errors.append(f"{html_path.name}:{line_no}: empty data-bench tag")
            elif needle not in bench_text:
                errors.append(
                    f"{html_path.name}:{line_no}: data-bench `{needle}` not found verbatim in BENCHMARKS.md"
                )

    # Link & anchor check
    for html_path, p in parsed.items():
        for attr, url, line_no in p.links:
            if not url or url.startswith(("http://", "https://", "mailto:", "tel:", "data:", "javascript:")):
                continue
            parts = urlsplit(url)
            target_path = html_path if not parts.path else (html_path.parent / parts.path).resolve()
            if not target_path.exists():
                errors.append(f"{html_path.name}:{line_no}: broken local {attr}=`{url}`")
                continue
            if parts.fragment:
                if target_path in parsed:
                    if parts.fragment not in parsed[target_path].ids:
                        errors.append(
                            f"{html_path.name}:{line_no}: missing anchor `#{parts.fragment}` in {target_path.name}"
                        )
                elif target_path.suffix == ".html":
                    tp = SiteHTMLParser()
                    tp.feed(target_path.read_text(encoding="utf-8"))
                    tp.close()
                    if parts.fragment not in tp.ids:
                        errors.append(
                            f"{html_path.name}:{line_no}: missing anchor `#{parts.fragment}` in {target_path.name}"
                        )

    return errors


def verify_assets() -> list[str]:
    errors: list[str] = []
    if APP_JS.is_file():
        node = shutil.which("node")
        if node:
            code, out, err = run_bounded([node, "--check", str(APP_JS)], 15.0, cwd=REPO_ROOT, env=dict(os.environ))
            if code != 0:
                errors.append(f"node --check {APP_JS.relative_to(REPO_ROOT)} failed:\n{(out + err).strip()}")
        else:
            errors.append("`node` not found on PATH; cannot run `node --check site/assets/app.js`")
    return errors


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Verify Ker v1.2 website snippets, links, benchmarks, and assets.")
    ap.add_argument("--ker", default="target/debug/ker", help="Path to ker binary (default: target/debug/ker)")
    ap.add_argument("--emit-outputs", action="store_true", help="Write verified outputs to site/snippets/outputs.json")
    ap.add_argument("--timeout", type=float, default=30.0, help="Per-command timeout in seconds (default: 30)")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel snippet workers (default: 4)")
    args = ap.parse_args(argv)

    ker_bin = resolve_ker_binary(args.ker)
    ker = KerRunner(ker_bin, timeout=args.timeout)

    snippets = sorted(SNIPPETS_DIR.glob("*.ker"))
    if not snippets:
        print(f"error: no snippets found in {SNIPPETS_DIR}", file=sys.stderr)
        return 2

    ver_res = ker.run("--version")
    ker_version = ver_res.stdout.strip() if ver_res.ok else "unknown"

    all_errors: list[str] = []
    outputs: dict[str, dict[str, object]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        results = list(pool.map(lambda p: verify_snippet(ker, p), snippets))

    for name, errs, record in results:
        outputs[name] = record
        if errs:
            print(f"FAIL  {name}")
            for e in errs:
                print(f"      {e}")
                all_errors.append(f"{name}: {e}")
        else:
            t_info = f"tests={record['tests_passed']}" if record["has_tests"] else "no-tests"
            dev_info = (
                f", device_live_bytes={record['device_live_bytes']}"
                if record["device_live_bytes"] is not None
                else ""
            )
            print(f"OK    {name:<26} fmt strict {t_info:<9} eval==native-asan live_bytes={record['live_bytes']}{dev_info}")

    if args.emit_outputs and not all_errors:
        payload = {
            "ker_version": ker_version,
            "snippet_count": len(snippets),
            "snippets": outputs,
        }
        OUTPUTS_JSON.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        print(f"\nWrote verified outputs to {OUTPUTS_JSON.relative_to(REPO_ROOT)}")

    html_files = sorted(SITE_DIR.glob("*.html"))
    if html_files:
        html_errs = verify_html_files(html_files)
        if html_errs:
            for e in html_errs:
                print(f"FAIL  HTML: {e}")
                all_errors.append(f"HTML: {e}")
        else:
            print(f"OK    HTML verification ({len(html_files)} page(s): snippets, links, anchors, benchmarks, placeholders)")
    else:
        print("INFO  No site/*.html files present yet; skipped HTML checks.")

    asset_errs = verify_assets()
    if asset_errs:
        for e in asset_errs:
            print(f"FAIL  ASSET: {e}")
            all_errors.append(f"ASSET: {e}")
    elif APP_JS.is_file():
        print("OK    node --check site/assets/app.js")

    print()
    if all_errors:
        print(f"verify_site: FAILED ({len(all_errors)} error(s))")
        return 1
    print(f"verify_site: PASSED ({len(snippets)}/{len(snippets)} snippets verified on {ker_version})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
