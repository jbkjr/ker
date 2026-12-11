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
  3. When `site/*.html` files exist (unless `--skip-html` is passed):
     - Every `<pre data-snippet="NAME.ker"><code>...</code></pre>` is an exact
       contiguous slice (or full copy) of `site/snippets/NAME.ker`.
     - Every local `href` / `src` resolves to a real file and `#id` anchor, and
       stays inside `site/` (GitHub Pages serves only that folder).
     - Every `https://github.com/jbkjr/ker/blob|tree/main/PATH` link names a
       real file (`blob`) or directory (`tree`) in this repository.
     - Zero `TODO` / `TBD` / `FIXME` / `Lorem ipsum` placeholders in decoded HTML
       (exempting Ker's exact lowercase typed-hole token `?todo`).
     - Every `data-bench` datum appears verbatim in `BENCHMARKS.md` AND matches
       the element's normalized visible text.
  4. When `site/assets/app.js` exists, verifies syntax with `node --check` AND
     verifies every chart bar in `BENCH_CHARTS` against `BENCHMARKS.md`.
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
from urllib.parse import unquote, urlsplit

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
PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|FIXME)\b|lorem\s+ipsum", re.IGNORECASE)
# Public-repository links the site uses for docs outside site/.
REPO_LINK_RE = re.compile(r"^https://github\.com/jbkjr/ker/(blob|tree)/main/([^?#]+)")
FIRST_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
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
        # (attr_val, visible_text, line, is_void)
        self.items: list[tuple[str | None, str, int, bool]] = []
        self._stack: list[tuple[str, str | None, int, list[str]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if "data-bench" in attr_map:
            line = self.getpos()[0]
            if tag in self.VOID_TAGS:
                self.items.append((attr_map["data-bench"], "", line, True))
            else:
                self._stack.append((tag, attr_map["data-bench"], line, []))

    def handle_endtag(self, tag: str) -> None:
        for idx in range(len(self._stack) - 1, -1, -1):
            if self._stack[idx][0] == tag:
                _, attr_val, line, buf = self._stack.pop(idx)
                self.items.append((attr_val, "".join(buf).strip(), line, False))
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


def _is_word_char(ch: str) -> bool:
    return bool(ch) and (ch.isalnum() or ch == "_")


def find_forbidden_placeholders(raw_html: str) -> list[tuple[int, str]]:
    """Scan decoded HTML text for forbidden placeholders (`TODO`, `TBD`, `FIXME`,
    `lorem ipsum`), cleanly exempting Ker's exact lowercase typed-hole token
    `?todo` when preceded by start/non-word and followed by end/non-word.
    """
    decoded = html.unescape(raw_html)
    hits: list[tuple[int, str]] = []
    for m in PLACEHOLDER_RE.finditer(decoded):
        token = m.group(0)
        if token == "todo":
            start = m.start()
            end = m.end()
            if start > 0 and decoded[start - 1] == "?":
                before_q = decoded[start - 2] if start >= 2 else ""
                after_t = decoded[end] if end < len(decoded) else ""
                if not _is_word_char(before_q) and not _is_word_char(after_t):
                    continue
        line_no = decoded.count("\n", 0, m.start()) + 1
        hits.append((line_no, token))
    return hits


def normalize_bench_text(text: str) -> str:
    """Normalize visible text and `data-bench` values for comparison
    (Markdown code/bold delimiters, whitespace, ×↔x, −↔-, –↔-, µ↔u).
    """
    s = text.replace("`", "").replace("**", "")
    s = (
        s.replace("\u00d7", "x")   # × -> x
         .replace("\u2212", "-")   # − -> -
         .replace("\u2013", "-")   # – -> -
         .replace("\u00b5", "u")   # µ -> u
         .replace("\u03bc", "u")   # μ -> u
         .replace("\u00a0", " ")   # nbsp -> space
    )
    return re.sub(r"\s+", " ", s).strip()


def verify_html_bench_tags(raw_html: str, source_name: str, bench_text: str) -> list[str]:
    errors: list[str] = []
    bp = BenchTagParser()
    bp.feed(raw_html)
    bp.close()
    for attr_val, text_val, line_no, is_void in bp.items:
        attr_clean = (attr_val or "").strip()
        vis_clean = text_val.strip()
        needle = attr_clean or vis_clean
        if not needle:
            errors.append(f"{source_name}:{line_no}: empty data-bench tag")
            continue
        if needle not in bench_text:
            errors.append(
                f"{source_name}:{line_no}: data-bench `{needle}` not found verbatim in BENCHMARKS.md"
            )
        if attr_clean and not is_void:
            norm_attr = normalize_bench_text(attr_clean)
            norm_vis = normalize_bench_text(vis_clean)
            if not norm_vis or (norm_attr != norm_vis and norm_attr not in norm_vis):
                errors.append(
                    f"{source_name}:{line_no}: data-bench `{attr_clean}` does not match visible text `{vis_clean}`"
                )
    return errors


def leaves_site(target: Path) -> bool:
    """True when a resolved local link target sits outside `site/`, which is all
    GitHub Pages serves (`https://jbkjr.me/ker/`)."""
    return target != SITE_DIR and SITE_DIR not in target.parents


def check_repo_link(url: str) -> str | None:
    """Return why a `github.com/jbkjr/ker/(blob|tree)/main/PATH` link is dead in
    this checkout, or None when it is fine or not a repository link."""
    m = REPO_LINK_RE.match(url)
    if not m:
        return None
    kind, rel = m.group(1), unquote(m.group(2)).rstrip("/")
    target = (REPO_ROOT / rel).resolve()
    if target != REPO_ROOT and REPO_ROOT not in target.parents:
        return f"`{rel}` is outside the repository"
    if kind == "blob" and not target.is_file():
        return f"no file `{rel}` in the repository"
    if kind == "tree" and not target.is_dir():
        return f"no directory `{rel}` in the repository"
    return None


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

        # Placeholder check (decoded HTML, exempting exact lowercase `?todo`)
        for line_no, token in find_forbidden_placeholders(raw):
            errors.append(f"{html_path.name}:{line_no}: forbidden placeholder `{token}`")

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

        # Benchmark data verification (verbatim in BENCHMARKS.md + visible text check)
        errors.extend(verify_html_bench_tags(raw, html_path.name, bench_text))

    # Link & anchor check
    for html_path, p in parsed.items():
        for attr, url, line_no in p.links:
            repo_err = check_repo_link(url)
            if repo_err:
                errors.append(f"{html_path.name}:{line_no}: dead repository {attr}=`{url}`: {repo_err}")
                continue
            if not url or url.startswith(("http://", "https://", "mailto:", "tel:", "data:", "javascript:")):
                continue
            parts = urlsplit(url)
            target_path = html_path if not parts.path else (html_path.parent / parts.path).resolve()
            if leaves_site(target_path):
                errors.append(
                    f"{html_path.name}:{line_no}: local {attr}=`{url}` leaves site/ and breaks on GitHub Pages; "
                    "link https://github.com/jbkjr/ker/blob/main/... instead"
                )
                continue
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


def verify_bench_datasets_obj(datasets: object, bench_text: str) -> list[str]:
    """Verify every bar in `BENCH_CHARTS` (`window.KerSite.datasets`) against `BENCHMARKS.md`."""
    errors: list[str] = []
    if not isinstance(datasets, dict) or not datasets:
        return ["BENCH_CHARTS in app.js is missing or empty"]

    bar_count = 0
    for cat_key, cat in datasets.items():
        charts = cat.get("charts") if isinstance(cat, dict) else None
        if not isinstance(charts, list) or not charts:
            errors.append(f"BENCH_CHARTS.{cat_key}: missing or empty charts list")
            continue
        for c_idx, chart in enumerate(charts):
            bars = chart.get("bars") if isinstance(chart, dict) else None
            if not isinstance(bars, list) or not bars:
                errors.append(f"BENCH_CHARTS.{cat_key}.charts[{c_idx}]: missing or empty bars")
                continue
            for b_idx, bar in enumerate(bars):
                bar_count += 1
                loc = f"BENCH_CHARTS.{cat_key}.charts[{c_idx}].bars[{b_idx}]"
                if not isinstance(bar, dict):
                    errors.append(f"{loc}: bar is not an object")
                    continue
                bench_ref = bar.get("benchRef")
                extra_refs = bar.get("benchRefs")
                if not isinstance(bench_ref, str) or not bench_ref.strip():
                    errors.append(f"{loc} ({bar.get('label', '?')}): missing non-empty `benchRef`")
                    continue
                refs = [bench_ref]
                if isinstance(extra_refs, list):
                    refs.extend(r for r in extra_refs if isinstance(r, str) and r.strip())
                for ref in refs:
                    if ref not in bench_text:
                        errors.append(
                            f"{loc} ({bar.get('label', '?')}): benchRef `{ref}` not found verbatim in BENCHMARKS.md"
                        )
                val = bar.get("value")
                disp = str(bar.get("display", ""))
                if not isinstance(val, (int, float)):
                    errors.append(f"{loc} ({bar.get('label', '?')}): numeric `value` missing")
                    continue
                ref_s = bench_ref.strip()
                if ref_s.startswith("<"):
                    m_ref = FIRST_NUM_RE.search(ref_s)
                    if m_ref and not (0 < float(val) <= float(m_ref.group(0))):
                        errors.append(
                            f"{loc}: value {val} out of range for benchRef `{ref_s}`"
                        )
                    if "<" not in disp:
                        errors.append(
                            f"{loc}: display `{disp}` does not reflect `<` bound in benchRef `{ref_s}`"
                        )
                else:
                    m_ref = FIRST_NUM_RE.search(ref_s)
                    if m_ref:
                        expected = float(m_ref.group(0))
                        if abs(float(val) - expected) > 1e-6:
                            errors.append(
                                f"{loc} ({bar.get('label', '?')}): value {val} disagrees with benchRef `{ref_s}` ({expected})"
                            )
                        disp_nums = [float(x) for x in FIRST_NUM_RE.findall(disp)]
                        if not any(abs(d - expected) <= 1e-6 for d in disp_nums):
                            errors.append(
                                f"{loc} ({bar.get('label', '?')}): display `{disp}` does not contain numeric value {expected} from benchRef `{ref_s}`"
                            )
    if bar_count == 0:
        errors.append("BENCH_CHARTS contains zero bars")
    return errors


def load_bench_charts_from_js(app_js: Path, node: str) -> tuple[object | None, str | None]:
    loader = (
        "const fs=require('fs'), vm=require('vm');"
        "const src=fs.readFileSync(process.argv[1],'utf8');"
        "const window={};"
        "const document={readyState:'loading',addEventListener(){}};"
        "vm.runInNewContext(src,{window,document,console});"
        "if(!window.KerSite||!window.KerSite.datasets){process.stderr.write('missing KerSite.datasets');process.exit(2);}"
        "process.stdout.write(JSON.stringify(window.KerSite.datasets));"
    )
    code, out, err = run_bounded([node, "-e", loader, str(app_js)], 15.0, cwd=REPO_ROOT, env=dict(os.environ))
    if code != 0:
        return None, (err or out or f"node exited {code}").strip()
    try:
        return json.loads(out), None
    except json.JSONDecodeError as exc:
        return None, f"failed to parse BENCH_CHARTS JSON: {exc}"


def verify_assets() -> list[str]:
    errors: list[str] = []
    if APP_JS.is_file():
        node = shutil.which("node")
        if node:
            code, out, err = run_bounded([node, "--check", str(APP_JS)], 15.0, cwd=REPO_ROOT, env=dict(os.environ))
            if code != 0:
                errors.append(f"node --check {APP_JS.relative_to(REPO_ROOT)} failed:\n{(out + err).strip()}")
            elif BENCHMARKS_MD.is_file():
                bench_text = BENCHMARKS_MD.read_text(encoding="utf-8")
                datasets, load_err = load_bench_charts_from_js(APP_JS, node)
                if load_err:
                    errors.append(f"failed to inspect BENCH_CHARTS in app.js: {load_err}")
                else:
                    errors.extend(verify_bench_datasets_obj(datasets, bench_text))
        else:
            errors.append("`node` not found on PATH; cannot run `node --check site/assets/app.js`")
    return errors


def run_self_test() -> int:
    """Self-test placeholder exemption (`?todo` vs `TODO`/`TBD`/`FIXME`),
    `data-bench` visible-cell verification, and `BENCH_CHARTS` datum validation.
    """
    failures: list[str] = []

    # 1. Placeholder checks
    must_fail = [
        ("TODO prose", "<p>TODO: fill this in</p>"),
        ("lowercase bare todo", "<p>todo: fill this in</p>"),
        ("TBD prose", "<p>Results are TBD.</p>"),
        ("FIXME prose", "<p>FIXME later</p>"),
        ("lorem ipsum", "<p>Lorem ipsum dolor sit amet</p>"),
        ("HTML entity TODO", "<p>&#84;ODO: hidden</p>"),
        ("uppercase ?TODO", "<code>?TODO</code>"),
        ("word-attached foo?todo", "<code>foo?todo</code>"),
    ]
    for label, sample in must_fail:
        hits = find_forbidden_placeholders(sample)
        if not hits:
            failures.append(f"placeholder self-test expected FAIL for {label}: {sample!r}")

    must_pass = [
        ("bare ?todo", "?todo"),
        ("inline code ?todo", "<p>Use <code>?todo</code> as a typed hole.</p>"),
        ("expr ?todo", "<pre><code>let x = ?todo</code></pre>"),
        ("entity-encoded ?todo", "<p><code>?to&#100;o</code></p>"),
        ("backtick ?todo", "Replace each `?todo` typed hole."),
        ("unrelated word todos", "<p>Manage your todos cleanly.</p>"),
    ]
    for label, sample in must_pass:
        hits = find_forbidden_placeholders(sample)
        if hits:
            failures.append(f"placeholder self-test expected PASS for {label}, got {hits}: {sample!r}")

    # 2. data-bench visible cell verification
    bench_sample = "| 4096 | F32 | 9.85 ms | 13.95 TF/s | 55.79x | `2026-12-10 05:03:25 UTC` | <1 ms | 2.000 ms |"
    ok_html = (
        '<div data-bench="13.95 TF/s">13.95 TF/s</div>'
        '<span data-bench="55.79x">55.79\u00d7</span>'
        '<td data-bench="`2026-12-10 05:03:25 UTC`"><code>2026-12-10 05:03:25 UTC</code></td>'
    )
    ok_errs = verify_html_bench_tags(ok_html, "self-test-ok.html", bench_sample)
    if ok_errs:
        failures.append(f"data-bench self-test expected PASS, got: {ok_errs}")

    bad_vis_html = '<div data-bench="13.95 TF/s">99 TF/s</div>'
    if not verify_html_bench_tags(bad_vis_html, "self-test-mismatch.html", bench_sample):
        failures.append("data-bench self-test expected FAIL when visible text `99 TF/s` != data-bench `13.95 TF/s`")

    bad_ref_html = '<div data-bench="999 TF/s">999 TF/s</div>'
    if not verify_html_bench_tags(bad_ref_html, "self-test-missing.html", bench_sample):
        failures.append("data-bench self-test expected FAIL when data-bench is absent from BENCHMARKS.md")

    # 3. BENCH_CHARTS verification
    good_ds = {
        "gpu": {
            "charts": [
                {
                    "bars": [
                        {"label": "Metal", "value": 13.95, "display": "13.95 TF/s", "benchRef": "13.95 TF/s"},
                        {"label": "Tail", "value": 2.0, "display": "2 ms (1 ms clock)", "benchRef": "2.000 ms"},
                        {"label": "FBIP", "value": 0.5, "display": "<1 ms", "benchRef": "<1 ms"},
                    ]
                }
            ]
        }
    }
    good_ds_errs = verify_bench_datasets_obj(good_ds, bench_sample)
    if good_ds_errs:
        failures.append(f"BENCH_CHARTS self-test expected PASS, got: {good_ds_errs}")

    bad_ds = {
        "gpu": {
            "charts": [
                {
                    "bars": [
                        {"label": "Stale", "value": 99.0, "display": "99 TF/s", "benchRef": "13.95 TF/s"},
                    ]
                }
            ]
        }
    }
    if not verify_bench_datasets_obj(bad_ds, bench_sample):
        failures.append("BENCH_CHARTS self-test expected FAIL when value/display disagree with benchRef")

    # 4. Links: public-repository targets exist; local links stay inside site/
    repo = "https://github.com/jbkjr/ker"
    for label, url in [
        ("blob file", f"{repo}/blob/main/site/verify_site.py"),
        ("blob file with fragment", f"{repo}/blob/main/site/verify_site.py#L1"),
        ("tree directory", f"{repo}/tree/main/site/snippets"),
        ("repository root", repo),
        ("unrelated https", "https://jbkjr.me/"),
    ]:
        err = check_repo_link(url)
        if err:
            failures.append(f"repo-link self-test expected PASS for {label}, got: {err}")
    for label, url in [
        ("missing file", f"{repo}/blob/main/site/no-such-file.md"),
        ("blob on a directory", f"{repo}/blob/main/site/snippets"),
        ("tree on a file", f"{repo}/tree/main/site/verify_site.py"),
        ("escape via ..", f"{repo}/blob/main/../etc/passwd"),
    ]:
        if not check_repo_link(url):
            failures.append(f"repo-link self-test expected FAIL for {label}: {url}")
    if not leaves_site((SITE_DIR / "../README.md").resolve()):
        failures.append("leaves_site self-test expected `../README.md` to leave site/")
    if leaves_site((SITE_DIR / "snippets/outputs.json").resolve()):
        failures.append("leaves_site self-test expected `snippets/outputs.json` to stay in site/")

    if failures:
        for f in failures:
            print(f"FAIL  {f}", file=sys.stderr)
        return 1
    print(
        "verify_site --self-test: PASSED (placeholders, ?todo exemption, data-bench visible cell, BENCH_CHARTS, "
        "repository links, site/ confinement)"
    )
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Verify Ker v1.2 website snippets, links, benchmarks, and assets.")
    ap.add_argument("--ker", default="target/debug/ker", help="Path to ker binary (default: target/debug/ker)")
    ap.add_argument("--emit-outputs", action="store_true", help="Write verified outputs to site/snippets/outputs.json")
    ap.add_argument("--skip-html", action="store_true", help="Skip site/*.html verification checks")
    ap.add_argument("--self-test", action="store_true", help="Run verifier self-tests and exit")
    ap.add_argument("--timeout", type=float, default=30.0, help="Per-command timeout in seconds (default: 30)")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel snippet workers (default: 4)")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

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
    if args.skip_html:
        print("INFO  Skipped HTML checks (--skip-html).")
    elif html_files:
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
        print("OK    node --check site/assets/app.js + BENCH_CHARTS verified against BENCHMARKS.md")

    print()
    if all_errors:
        print(f"verify_site: FAILED ({len(all_errors)} error(s))")
        return 1
    print(f"verify_site: PASSED ({len(snippets)}/{len(snippets)} snippets verified on {ker_version})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
