/**
 * Ker v1.2 Static Website — Zero-Dependency Interactive Engine
 * Vanilla ES2020, works cleanly over both file:// and static HTTP hosting.
 *
 * Modules:
 *  1. Dual-Lens switcher (`simple` | `deep`, URL `?lens=fp|deep|simple`, localStorage)
 *  2. Theme switcher (`light` | `dark`, prefers-color-scheme fallback, localStorage)
 *  3. Ker syntax highlighter (matched to src/lexer.rs) + python/rust/haskell/toml/shell
 *  4. Generic accessible tabs (`[data-tabs]` with keyboard arrow navigation)
 *  5. Interactive Perceus Memory / Aliasing Visualizer (`[data-memory-demo]`)
 *  6. Interactive Handler-Order Transaction Simulator (`[data-handler-demo]`)
 *  7. Interactive SVG Benchmark Chart Renderer (`[data-bench-charts]`, exact BENCHMARKS.md data)
 *  8. Copy-to-clipboard & mobile navigation drawer
 *  9. Appearance (`editorial` | `jbkjr`, URL `?style=`, localStorage `ker-style`):
 *     jbkjr.me subsite look (assets/theme-jbkjr.css), scroll aids, wayfinding
 */

(function () {
  "use strict";

  const STORAGE_LENS = "ker-site-lens";
  const STORAGE_THEME = "ker-site-theme";
  const STORAGE_STYLE = "ker-style";

  function safeGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (_) {
      return null;
    }
  }

  function safeSet(key, value) {
    try {
      window.localStorage.setItem(key, value);
    } catch (_) {
      // Ignored in restricted file:// contexts
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // =========================================================================
  // 1. Dual-Lens Switcher (`Start Simple` ⇄ `Go Deep`)
  // =========================================================================

  function normalizeLens(raw) {
    if (!raw) return null;
    const v = String(raw).toLowerCase().trim();
    if (v === "deep" || v === "fp" || v === "plt") return "deep";
    if (v === "simple" || v === "start") return "simple";
    return null;
  }

  function readUrlLens() {
    try {
      const params = new URLSearchParams(window.location.search);
      return normalizeLens(params.get("lens"));
    } catch (_) {
      return null;
    }
  }

  function syncUrlLens(resolved) {
    try {
      const url = new URL(window.location.href);
      if (resolved === "deep") {
        url.searchParams.set("lens", "fp");
      } else {
        url.searchParams.delete("lens");
      }
      window.history.replaceState(null, "", url.toString());
    } catch (_) {
      // Ignore restricted file:// or sandboxed history contexts
    }
  }

  function applyLens(lens, animate, syncUrl) {
    const resolved = lens === "deep" ? "deep" : "simple";
    const root = document.documentElement;
    root.setAttribute("data-lens", resolved);
    safeSet(STORAGE_LENS, resolved);

    if (animate) {
      root.classList.remove("lens-just-switched");
      void root.offsetWidth;
      root.classList.add("lens-just-switched");
      window.setTimeout(() => root.classList.remove("lens-just-switched"), 280);
    }

    document.querySelectorAll("[data-lens-btn]").forEach((btn) => {
      const target = normalizeLens(btn.getAttribute("data-lens-btn")) || "simple";
      const active = target === resolved;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });

    document.querySelectorAll("[data-lens-label]").forEach((el) => {
      el.textContent = resolved === "deep" ? "Go Deep · PLT & FP" : "Start Simple";
    });

    if (syncUrl) {
      syncUrlLens(resolved);
    }
  }

  function initLens() {
    const initial =
      readUrlLens() ||
      normalizeLens(safeGet(STORAGE_LENS)) ||
      normalizeLens(document.documentElement.getAttribute("data-lens")) ||
      "simple";
    applyLens(initial, false, false);

    document.querySelectorAll("[data-lens-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = normalizeLens(btn.getAttribute("data-lens-btn")) || "simple";
        applyLens(next, true, true);
      });
    });
  }

  // =========================================================================
  // 2. Light / Dark Theme Switcher
  // =========================================================================

  const ICON_SUN =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<circle cx="12" cy="12" r="4"/>' +
    '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/>' +
    "</svg>";

  const ICON_MOON =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>' +
    "</svg>";

  function applyTheme(theme, persist) {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", resolved);
    if (persist) safeSet(STORAGE_THEME, resolved);

    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      const isDark = resolved === "dark";
      btn.setAttribute("aria-pressed", isDark ? "true" : "false");
      btn.setAttribute("aria-label", isDark ? "Switch to light archival theme" : "Switch to dark theme");
      btn.setAttribute("title", isDark ? "Light theme" : "Dark theme");
      btn.innerHTML = isDark ? ICON_SUN : ICON_MOON;
    });
  }

  function initTheme() {
    const saved = safeGet(STORAGE_THEME);
    let initial = "light";
    if (saved === "light" || saved === "dark") {
      initial = saved;
    } else if (document.documentElement.getAttribute("data-theme") === "dark") {
      initial = "dark";
    } else if (
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches
    ) {
      initial = "dark";
    }
    applyTheme(initial, false);

    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const curr = document.documentElement.getAttribute("data-theme");
        applyTheme(curr === "dark" ? "light" : "dark", true);
      });
    });
  }

  // =========================================================================
  // 3. Ker Syntax Highlighter (faithful to src/lexer.rs) + Bridge Languages
  // =========================================================================

  const KER_HARD_KW = new Set([
    "fn", "let", "match", "if", "else", "type", "alias", "return",
    "trait", "impl", "where", "requires", "ensures", "decreases",
    "test", "assert", "use", "pub", "opaque", "not", "and", "or",
    "for", "while", "break", "continue", "var", "in", "as", "struct",
    "extern",
  ]);

  const KER_EFF_KW = new Set([
    "effect", "handle", "with", "resume", "ctl", "multi", "finally", "cap",
  ]);

  const KER_CTX_KW = new Set([
    "state", "law", "derive", "spec", "invariant", "pkg",
    "result", "itest", "trusted", "pure",
  ]);

  const KER_BOOL = new Set(["true", "false"]);

  function isAlpha(ch) {
    return (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_";
  }

  function isAlnum(ch) {
    return isAlpha(ch) || (ch >= "0" && ch <= "9");
  }

  function isDigit(ch) {
    return ch >= "0" && ch <= "9";
  }

  function isUpper(ch) {
    return ch >= "A" && ch <= "Z";
  }

  function isLower(ch) {
    return (ch >= "a" && ch <= "z") || ch === "_";
  }

  function skipBracedExpr(src, i) {
    let depth = 1;
    const n = src.length;
    while (i < n) {
      const ch = src[i];
      if (ch === "\n") return -1;
      if (ch === '"') {
        i += 1;
        while (i < n && src[i] !== '"' && src[i] !== "\n") {
          if (src[i] === "\\") i += 2;
          else i += 1;
        }
        if (i < n && src[i] === '"') i += 1;
        continue;
      }
      if (ch === "{") {
        depth += 1;
        i += 1;
      } else if (ch === "}") {
        depth -= 1;
        if (depth === 0) return i;
        i += 1;
      } else {
        i += 1;
      }
    }
    return -1;
  }

  function highlightInterpContent(inner) {
    // Split optional trailing format spec (e.g. `cents % 100:02d`, `cost:.2f`, `word:>8`)
    // Only treat `:` as format spec if not part of `::` and at top-level nesting.
    let depth = 0;
    let fmtIdx = -1;
    for (let k = 0; k < inner.length; k++) {
      const c = inner[k];
      if (c === "(" || c === "[" || c === "{") depth += 1;
      else if (c === ")" || c === "]" || c === "}") depth = Math.max(0, depth - 1);
      else if (c === '"') {
        k += 1;
        while (k < inner.length && inner[k] !== '"') {
          if (inner[k] === "\\") k += 2;
          else k += 1;
        }
      } else if (depth === 0 && c === ":" && inner[k + 1] !== ":" && inner[k - 1] !== ":") {
        fmtIdx = k;
        break;
      }
    }
    if (fmtIdx !== -1) {
      const exprPart = inner.slice(0, fmtIdx);
      const specPart = inner.slice(fmtIdx);
      return highlightKer(exprPart) + '<span class="tok-attr">' + escapeHtml(specPart) + "</span>";
    }
    return highlightKer(inner);
  }

  function highlightKer(src) {
    const out = [];
    const n = src.length;
    let i = 0;
    let prevEndsValue = false;
    let prevEndsValueOnLine = false;
    let lastValueEnd = -1;
    let inEffectRow = 0;
    let afterBang = false;

    while (i < n) {
      const c = src[i];

      // Shebang on byte 0
      if (i === 0 && c === "#" && src[1] === "!") {
        let j = i;
        while (j < n && src[j] !== "\n") j += 1;
        out.push('<span class="tok-cm">' + escapeHtml(src.slice(i, j)) + "</span>");
        i = j;
        continue;
      }

      // Whitespace
      if (c === " " || c === "\t" || c === "\r" || c === "\n") {
        let j = i + 1;
        let sawNewline = c === "\n";
        while (j < n && (src[j] === " " || src[j] === "\t" || src[j] === "\r" || src[j] === "\n")) {
          if (src[j] === "\n") sawNewline = true;
          j += 1;
        }
        if (sawNewline) {
          afterBang = false;
          prevEndsValueOnLine = false;
        }
        out.push(src.slice(i, j));
        i = j;
        continue;
      }

      // Line comments (`///` doc comment vs `//` comment)
      if (c === "/" && src[i + 1] === "/") {
        let j = i + 2;
        while (j < n && src[j] !== "\n") j += 1;
        const text = src.slice(i, j);
        const cls = text.startsWith("///") && !text.startsWith("////") ? "tok-doc" : "tok-cm";
        out.push('<span class="' + cls + '">' + escapeHtml(text) + "</span>");
        i = j;
        prevEndsValue = false;
        prevEndsValueOnLine = false;
        continue;
      }

      // Raw strings: r"..." or r#"..."#
      if (c === "r") {
        let j = i + 1;
        while (j < n && src[j] === "#") j += 1;
        if (j < n && src[j] === '"') {
          const hashes = j - (i + 1);
          let k = j + 1;
          while (k < n) {
            if (src[k] === '"') {
              let h = 0;
              while (h < hashes && src[k + 1 + h] === "#") h += 1;
              if (h === hashes) {
                k = k + 1 + hashes;
                break;
              }
            }
            k += 1;
          }
          out.push('<span class="tok-str">' + escapeHtml(src.slice(i, k)) + "</span>");
          i = k;
          prevEndsValue = true;
          prevEndsValueOnLine = true;
          lastValueEnd = k;
          afterBang = false;
          continue;
        }
      }

      // Strings with `{expr}` interpolation
      if (c === '"') {
        let k = i + 1;
        let segStart = i;
        while (k < n && src[k] !== "\n") {
          if (src[k] === "\\") {
            k += 2;
            continue;
          }
          if (src[k] === '"') {
            k += 1;
            out.push('<span class="tok-str">' + escapeHtml(src.slice(segStart, k)) + "</span>");
            segStart = k;
            break;
          }
          if (src[k] === "{" && src[k + 1] === "{") {
            k += 2;
            continue;
          }
          if (src[k] === "}" && src[k + 1] === "}") {
            k += 2;
            continue;
          }
          if (src[k] === "{") {
            const close = skipBracedExpr(src, k + 1);
            if (close !== -1) {
              if (k > segStart) {
                out.push('<span class="tok-str">' + escapeHtml(src.slice(segStart, k)) + "</span>");
              }
              const inner = src.slice(k + 1, close);
              out.push(
                '<span class="tok-interp">{</span>' +
                  highlightInterpContent(inner) +
                  '<span class="tok-interp">}</span>'
              );
              k = close + 1;
              segStart = k;
              continue;
            }
          }
          k += 1;
        }
        if (segStart < k) {
          out.push('<span class="tok-str">' + escapeHtml(src.slice(segStart, k)) + "</span>");
        }
        i = k;
        prevEndsValue = true;
        prevEndsValueOnLine = true;
        lastValueEnd = k;
        afterBang = false;
        continue;
      }

      // Attributes (`@fbip`, `@kernel`, `@exact`, `@tco`, `@unlawful`) vs infix matrix `@`
      // After an identifier/number/)/]/string on the same line (`A@B`, `a @ b`), `@` is matmul!
      if (c === "@" && !prevEndsValueOnLine && i + 1 < n && isAlpha(src[i + 1])) {
        let j = i + 1;
        while (j < n && isAlnum(src[j])) j += 1;
        out.push('<span class="tok-attr">' + escapeHtml(src.slice(i, j)) + "</span>");
        i = j;
        prevEndsValue = false;
        prevEndsValueOnLine = false;
        afterBang = false;
        continue;
      }

      // Typed holes `?name` vs postfix `?` (matches src/lexer.rs: adjacent `expr?` only)
      if (c === "?") {
        const adjacentToValue = prevEndsValue && lastValueEnd === i;
        const namesHole = i + 1 < n && isLower(src[i + 1]);
        if (!adjacentToValue && namesHole) {
          let j = i + 1;
          while (j < n && isAlnum(src[j])) j += 1;
          out.push('<span class="tok-hole">' + escapeHtml(src.slice(i, j)) + "</span>");
          i = j;
          prevEndsValue = true;
          prevEndsValueOnLine = true;
          lastValueEnd = j;
        } else {
          out.push('<span class="tok-op">?</span>');
          i += 1;
          prevEndsValue = true;
          prevEndsValueOnLine = true;
          lastValueEnd = i;
        }
        afterBang = false;
        continue;
      }

      // Numbers
      if (isDigit(c)) {
        let j = i + 1;
        while (j < n && (isDigit(src[j]) || src[j] === "_")) j += 1;
        if (src[j] === "." && isDigit(src[j + 1])) {
          j += 1;
          while (j < n && (isDigit(src[j]) || src[j] === "_")) j += 1;
        }
        if (src[j] === "e" || src[j] === "E") {
          let e = j + 1;
          if (src[e] === "+" || src[e] === "-") e += 1;
          if (isDigit(src[e])) {
            j = e + 1;
            while (j < n && isDigit(src[j])) j += 1;
          }
        }
        out.push('<span class="tok-num">' + escapeHtml(src.slice(i, j)) + "</span>");
        i = j;
        prevEndsValue = true;
        prevEndsValueOnLine = true;
        lastValueEnd = j;
        afterBang = false;
        continue;
      }

      // Identifiers, keywords, types, effects
      if (isAlpha(c)) {
        let j = i + 1;
        while (j < n && isAlnum(src[j])) j += 1;
        const word = src.slice(i, j);
        const rest = src.slice(j);
        const nextNonWs = rest.match(/^\s*(.)/)?.[1] || "";
        // Contextual `total`: only a keyword before `fn` (e.g. `total fn`) or in `total (...) ->`
        const isTotalKw =
          word === "total" &&
          (/^[ \t]+fn(?![A-Za-z0-9_])/.test(rest) || /^[ \t]+\([^)\n]*\)\s*->/.test(rest));

        if (KER_EFF_KW.has(word)) {
          out.push('<span class="tok-eff">' + escapeHtml(word) + "</span>");
          prevEndsValue = false;
          prevEndsValueOnLine = false;
        } else if (KER_HARD_KW.has(word) || isTotalKw) {
          out.push('<span class="tok-kw">' + escapeHtml(word) + "</span>");
          prevEndsValue = false;
          prevEndsValueOnLine = false;
        } else if (KER_CTX_KW.has(word) && src[j] !== "(") {
          out.push('<span class="tok-kw">' + escapeHtml(word) + "</span>");
          prevEndsValue = false;
          prevEndsValueOnLine = false;
        } else if (KER_BOOL.has(word)) {
          out.push('<span class="tok-num">' + escapeHtml(word) + "</span>");
          prevEndsValue = true;
          prevEndsValueOnLine = true;
          lastValueEnd = j;
        } else if (isUpper(word[0])) {
          const cls = afterBang || inEffectRow > 0 ? "tok-eff" : "tok-ty";
          out.push('<span class="' + cls + '">' + escapeHtml(word) + "</span>");
          prevEndsValue = true;
          prevEndsValueOnLine = true;
          lastValueEnd = j;
        } else if (src[j] === "(") {
          out.push('<span class="tok-fn">' + escapeHtml(word) + "</span>");
          prevEndsValue = true;
          prevEndsValueOnLine = true;
          lastValueEnd = j;
        } else if (nextNonWs === "(" && src[j] === ":") {
          out.push(escapeHtml(word));
          prevEndsValue = true;
          prevEndsValueOnLine = true;
          lastValueEnd = j;
        } else {
          out.push(escapeHtml(word));
          prevEndsValue = true;
          prevEndsValueOnLine = true;
          lastValueEnd = j;
        }
        afterBang = false;
        i = j;
        continue;
      }

      // Two-char operators
      const two = src.slice(i, i + 2);
      if (
        two === "|>" || two === "->" || two === "=>" || two === "<-" ||
        two === "::" || two === "++" || two === "==" || two === "!=" ||
        two === "<=" || two === ">=" || two === "+=" || two === "-=" ||
        two === "*=" || two === "/=" || two === ".."
      ) {
        out.push('<span class="tok-op">' + escapeHtml(two) + "</span>");
        i += 2;
        prevEndsValue = false;
        prevEndsValueOnLine = false;
        afterBang = false;
        continue;
      }

      // Single-char punctuation & operators
      if (c === "!") {
        out.push('<span class="tok-eff">!</span>');
        afterBang = true;
        prevEndsValue = false;
        prevEndsValueOnLine = false;
        i += 1;
        continue;
      }

      if (c === "{") {
        if (afterBang) {
          inEffectRow = 1;
          afterBang = false;
        } else if (inEffectRow > 0) {
          inEffectRow += 1;
        }
        out.push('<span class="tok-punct">{</span>');
        prevEndsValue = false;
        prevEndsValueOnLine = false;
        i += 1;
        continue;
      }

      if (c === "}") {
        if (inEffectRow > 0) inEffectRow -= 1;
        out.push('<span class="tok-punct">}</span>');
        prevEndsValue = false;
        prevEndsValueOnLine = false;
        i += 1;
        continue;
      }

      if ("()[].,;:".includes(c)) {
        out.push('<span class="tok-punct">' + escapeHtml(c) + "</span>");
        const ends = c === ")" || c === "]";
        prevEndsValue = ends;
        prevEndsValueOnLine = ends;
        if (ends) lastValueEnd = i + 1;
        if (c === "," || c === ")" || c === ";") afterBang = false;
        i += 1;
        continue;
      }

      if ("+-*/=<>|@%".includes(c)) {
        out.push('<span class="tok-op">' + escapeHtml(c) + "</span>");
        prevEndsValue = false;
        prevEndsValueOnLine = false;
        afterBang = false;
        i += 1;
        continue;
      }

      out.push(escapeHtml(c));
      prevEndsValue = false;
      prevEndsValueOnLine = false;
      i += 1;
    }

    return out.join("");
  }

  function highlightSimpleLang(src, lang) {
    const kwSets = {
      python: new Set([
        "def", "return", "for", "in", "if", "elif", "else", "while", "with", "as",
        "import", "from", "class", "assert", "and", "or", "not", "try", "except",
        "raise", "lambda", "pass", "break", "continue", "True", "False", "None",
      ]),
      rust: new Set([
        "fn", "let", "mut", "struct", "enum", "impl", "trait", "for", "in", "if",
        "else", "match", "return", "pub", "use", "where", "async", "await", "ref",
        "move", "const", "type", "true", "false", "unsafe", "dyn",
      ]),
      haskell: new Set([
        "data", "type", "newtype", "class", "instance", "where", "do", "let", "in",
        "case", "of", "if", "then", "else", "import", "module", "deriving", "forall",
        "True", "False",
      ]),
    };

    if (lang === "toml") {
      return src
        .split("\n")
        .map((line) => {
          const trimmed = line.trim();
          if (trimmed.startsWith("#")) {
            return '<span class="tok-cm">' + escapeHtml(line) + "</span>";
          }
          if (/^\[.+\]$/.test(trimmed)) {
            return '<span class="tok-attr">' + escapeHtml(line) + "</span>";
          }
          const eq = line.indexOf("=");
          if (eq !== -1) {
            const k = line.slice(0, eq);
            const v = line.slice(eq + 1);
            const hlV = escapeHtml(v)
              .replace(/(&quot;[^&]*?&quot;)/g, '<span class="tok-str">$1</span>')
              .replace(/\b(true|false|\d+)\b/g, '<span class="tok-num">$1</span>');
            return '<span class="tok-fn">' + escapeHtml(k) + '</span><span class="tok-op">=</span>' + hlV;
          }
          return escapeHtml(line);
        })
        .join("\n");
    }

    if (lang === "shell" || lang === "sh" || lang === "bash") {
      return src
        .split("\n")
        .map((line) => {
          if (line.trim().startsWith("#")) {
            return '<span class="tok-cm">' + escapeHtml(line) + "</span>";
          }
          const escaped = escapeHtml(line);
          return escaped
            .replace(/^(\$\s+)/, '<span class="tok-eff">$1</span>')
            .replace(/\b(ker|cargo|python3|git|nm|alias)\b/g, '<span class="tok-kw">$1</span>')
            .replace(/(--?[a-zA-Z0-9_-]+)/g, '<span class="tok-attr">$1</span>');
        })
        .join("\n");
    }

    const kws = kwSets[lang] || new Set();
    const commentStart = lang === "python" ? "#" : lang === "haskell" ? "--" : "//";
    const out = [];
    let i = 0;
    const n = src.length;
    while (i < n) {
      if (src.startsWith(commentStart, i)) {
        let j = i;
        while (j < n && src[j] !== "\n") j += 1;
        out.push('<span class="tok-cm">' + escapeHtml(src.slice(i, j)) + "</span>");
        i = j;
        continue;
      }
      if (src[i] === '"' || (lang === "python" && src[i] === "'")) {
        const q = src[i];
        let j = i + 1;
        while (j < n && src[j] !== q && src[j] !== "\n") {
          if (src[j] === "\\") j += 2;
          else j += 1;
        }
        if (j < n && src[j] === q) j += 1;
        out.push('<span class="tok-str">' + escapeHtml(src.slice(i, j)) + "</span>");
        i = j;
        continue;
      }
      if (lang === "rust" && src[i] === "#" && src[i + 1] === "[") {
        let j = i + 2;
        while (j < n && src[j] !== "]" && src[j] !== "\n") j += 1;
        if (src[j] === "]") j += 1;
        out.push('<span class="tok-attr">' + escapeHtml(src.slice(i, j)) + "</span>");
        i = j;
        continue;
      }
      if (isDigit(src[i])) {
        let j = i + 1;
        while (j < n && (isDigit(src[j]) || src[j] === "." || src[j] === "_")) j += 1;
        out.push('<span class="tok-num">' + escapeHtml(src.slice(i, j)) + "</span>");
        i = j;
        continue;
      }
      if (isAlpha(src[i])) {
        let j = i + 1;
        while (j < n && (isAlnum(src[j]) || (lang === "haskell" && src[j] === "'"))) j += 1;
        const w = src.slice(i, j);
        if (kws.has(w)) {
          out.push('<span class="tok-kw">' + escapeHtml(w) + "</span>");
        } else if (isUpper(w[0])) {
          out.push('<span class="tok-ty">' + escapeHtml(w) + "</span>");
        } else if (src[j] === "(") {
          out.push('<span class="tok-fn">' + escapeHtml(w) + "</span>");
        } else {
          out.push(escapeHtml(w));
        }
        i = j;
        continue;
      }
      out.push(escapeHtml(src[i]));
      i += 1;
    }
    return out.join("");
  }

  function detectLang(pre, code) {
    if (pre && pre.hasAttribute("data-snippet")) return "ker";
    const dataLang =
      (pre && pre.getAttribute("data-lang")) || (code && code.getAttribute("data-lang"));
    if (dataLang) return dataLang.toLowerCase();
    const cls = ((pre && pre.className) || "") + " " + ((code && code.className) || "");
    const m = cls.match(/(?:language|lang)-([a-z0-9]+)/i);
    return m ? m[1].toLowerCase() : null;
  }

  function initHighlighting() {
    document.querySelectorAll("pre > code").forEach((code) => {
      const pre = code.parentElement;
      const lang = detectLang(pre, code);
      if (!lang || code.dataset.highlighted === "1") return;

      const raw = code.textContent || "";
      code.dataset.rawCode = raw;
      let html = raw;
      if (lang === "ker") {
        html = highlightKer(raw);
      } else if (
        lang === "python" ||
        lang === "rust" ||
        lang === "haskell" ||
        lang === "toml" ||
        lang === "shell" ||
        lang === "sh" ||
        lang === "bash"
      ) {
        html = highlightSimpleLang(raw, lang);
      } else {
        return;
      }

      if (pre && pre.classList.contains("has-lines")) {
        const startRaw = parseInt(pre.dataset.lineStart || "1", 10);
        const startLine = Number.isFinite(startRaw) && startRaw > 0 ? startRaw : 1;
        if (startLine !== 1) {
          pre.style.counterReset = "line " + (startLine - 1);
        }
        const trimmed = html.endsWith("\n") ? html.slice(0, -1) : html;
        code.innerHTML = trimmed
          .split("\n")
          .map((line) => '<span class="code-line">' + (line || " ") + "</span>")
          .join("");
      } else {
        code.innerHTML = html;
      }
      code.dataset.highlighted = "1";
    });
  }

  // =========================================================================
  // 4. Generic Accessible Tab Controller (`[data-tabs]`)
  // =========================================================================

  const FOCUSABLE_SEL =
    'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])';

  function initTabs() {
    let groupIdx = 0;
    document.querySelectorAll("[data-tabs]").forEach((container) => {
      // Scope buttons and panels strictly to THIS container (supporting nested tabs!)
      const buttons = Array.from(container.querySelectorAll("[data-tab]")).filter(
        (el) => el.closest("[data-tabs]") === container
      );
      const panels = Array.from(container.querySelectorAll("[data-tab-panel]")).filter(
        (el) => el.closest("[data-tabs]") === container
      );
      if (!buttons.length || !panels.length) return;

      const groupPrefix = container.id
        ? container.id.replace(/[^a-zA-Z0-9_-]/g, "-")
        : "ker-tabs-" + groupIdx;
      groupIdx += 1;

      const tabListEl = buttons[0].parentElement;
      if (tabListEl && !tabListEl.hasAttribute("role")) {
        tabListEl.setAttribute("role", "tablist");
      }

      const panelByKey = new Map();
      panels.forEach((panel, pIdx) => {
        const key = panel.getAttribute("data-tab-panel") || String(pIdx);
        panelByKey.set(key, panel);
      });

      buttons.forEach((btn, idx) => {
        const tabKey = btn.getAttribute("data-tab") || String(idx);
        const safeKey = tabKey.replace(/[^a-zA-Z0-9_-]/g, "-");
        if (!btn.id) {
          btn.id = groupPrefix + "-tab-" + safeKey + "-" + idx;
        }
        btn.setAttribute("role", "tab");

        const panel = panelByKey.get(tabKey);
        if (panel) {
          if (!panel.id) {
            panel.id = groupPrefix + "-panel-" + safeKey + "-" + idx;
          }
          btn.setAttribute("aria-controls", panel.id);
          panel.setAttribute("role", "tabpanel");
          panel.setAttribute("aria-labelledby", btn.id);
          if (!panel.hasAttribute("tabindex") && !panel.querySelector(FOCUSABLE_SEL)) {
            panel.setAttribute("tabindex", "0");
          }
        }
      });

      function activate(tabId, focusBtn) {
        buttons.forEach((btn) => {
          const match = btn.getAttribute("data-tab") === tabId;
          btn.classList.toggle("is-active", match);
          btn.setAttribute("aria-selected", match ? "true" : "false");
          btn.setAttribute("tabindex", match ? "0" : "-1");
          if (match && focusBtn) btn.focus();
        });
        panels.forEach((panel) => {
          const match = panel.getAttribute("data-tab-panel") === tabId;
          panel.hidden = !match;
          panel.classList.toggle("is-active", match);
        });
      }

      const initialBtn =
        buttons.find((b) => b.classList.contains("is-active") || b.getAttribute("aria-selected") === "true") ||
        buttons[0];
      activate(initialBtn.getAttribute("data-tab"), false);

      buttons.forEach((btn, idx) => {
        btn.addEventListener("click", () => activate(btn.getAttribute("data-tab"), false));
        btn.addEventListener("keydown", (e) => {
          let nextIdx = -1;
          if (e.key === "ArrowRight") nextIdx = (idx + 1) % buttons.length;
          else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + buttons.length) % buttons.length;
          else if (e.key === "Home") nextIdx = 0;
          else if (e.key === "End") nextIdx = buttons.length - 1;
          if (nextIdx !== -1) {
            e.preventDefault();
            activate(buttons[nextIdx].getAttribute("data-tab"), true);
          }
        });
      });
    });
  }

  // =========================================================================
  // 5. Interactive Perceus Memory / Aliasing Visualizer
  // =========================================================================

  const MEMORY_STEP_LABELS = [
    "1. let a = [10, 20, 30]",
    "2. var b = a",
    "3. b[0] = 99",
    "4. b[1] = 88",
  ];

  const MEMORY_STEPS_ALIASED = [
    {
      stmt: "let a = [10, 20, 30]",
      noteHtml: "One array in both languages. <code>a</code> is the sole owner (<code>rc = 1</code>).",
      liveText: "Step 1: let a = [10, 20, 30]. One array in both languages; a is sole owner with rc = 1.",
      pyVars: [{ name: "a", ptr: "0x7f1a" }],
      pyCells: [{ addr: "0x7f1a", vals: [10, 20, 30], badge: "mutable list", state: "", changed: [] }],
      pyVerdict: { cls: "", html: "Fresh mutable list allocated at <code>0x7f1a</code>." },
      kerVars: [{ name: "a", ptr: "0x40a0" }],
      kerCells: [{ addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [10, 20, 30], badge: "unique owner", state: "", changed: [] }],
      kerVerdict: { cls: "is-ok", html: "Immutable array allocated at <code>0x40a0</code> with refcount <code>rc = 1</code>." },
      stats: { liveArrays: 1, cows: 0, inPlace: 0, aVal: "[10, 20, 30]" },
    },
    {
      stmt: "var b = a",
      noteHtml: "Zero copy on binding in both languages. Ker shares the pointer and bumps <code>rc</code> to 2 because <code>a</code> stays live.",
      liveText: "Step 2 (aliased): var b = a. Zero copy on binding; Ker shares 0x40a0 and sets rc = 2.",
      pyVars: [
        { name: "a", ptr: "0x7f1a" },
        { name: "b", ptr: "0x7f1a" },
      ],
      pyCells: [{ addr: "0x7f1a", vals: [10, 20, 30], badge: "aliased (2 refs)", state: "", changed: [] }],
      pyVerdict: { cls: "", html: "<code>a</code> and <code>b</code> point to the same mutable list object." },
      kerVars: [
        { name: "a", ptr: "0x40a0" },
        { name: "b", ptr: "0x40a0" },
      ],
      kerCells: [{ addr: "0x40a0", rc: 2, rcCls: "rc-shared", vals: [10, 20, 30], badge: "O(1) pointer share", state: "", changed: [] }],
      kerVerdict: { cls: "is-ok", html: "O(1) snapshot: zero bytes copied; Perceus increments <code>rc</code> to 2." },
      stats: { liveArrays: 1, cows: 0, inPlace: 0, aVal: "[10, 20, 30]" },
    },
    {
      stmt: "b[0] = 99",
      noteHtml: "Python mutates through the alias. Ker sees <code>rc == 2</code> and performs one COW copy because <code>a</code> is still live.",
      liveText: "Step 3 (aliased): b[0] = 99. Python mutates a through the alias; Ker sees rc = 2 and makes 1 COW copy.",
      pyVars: [
        { name: "a", ptr: "0x7f1a" },
        { name: "b", ptr: "0x7f1a" },
      ],
      pyCells: [{ addr: "0x7f1a", vals: [99, 20, 30], badge: "mutated via alias", state: "is-mutated", changed: [0], isBug: true }],
      pyVerdict: { cls: "is-warn", html: "Aliasing bug: <code>a</code> silently changed to <code>[99, 20, 30]</code> even though only <code>b</code> was written." },
      kerVars: [
        { name: "a", ptr: "0x40a0" },
        { name: "b", ptr: "0x40e8" },
      ],
      kerCells: [
        { addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [10, 20, 30], badge: "untouched (rc -> 1)", state: "", changed: [] },
        { addr: "0x40e8", rc: 1, rcCls: "rc-unique", vals: [99, 20, 30], badge: "COW copy (was rc=2)", state: "is-copied", changed: [0] },
      ],
      kerVerdict: { cls: "is-ok", html: "Copy-on-write fires once because <code>a</code> still holds <code>[10, 20, 30]</code>. Both arrays now have <code>rc = 1</code>." },
      stats: { liveArrays: 2, cows: 1, inPlace: 0, aVal: "[10, 20, 30]" },
    },
    {
      stmt: "b[1] = 88",
      noteHtml: "Now <code>b</code> is uniquely owned (<code>rc == 1</code>): Perceus updates <code>0x40e8</code> in place with no allocation.",
      liveText: "Step 4 (aliased): b[1] = 88. b now has rc = 1, so Ker updates 0x40e8 in place with no allocation while a stays [10, 20, 30].",
      pyVars: [
        { name: "a", ptr: "0x7f1a" },
        { name: "b", ptr: "0x7f1a" },
      ],
      pyCells: [{ addr: "0x7f1a", vals: [99, 88, 30], badge: "both mutated", state: "is-mutated", changed: [0, 1], isBug: true }],
      pyVerdict: { cls: "is-warn", html: "<code>a</code> is now <code>[99, 88, 30]</code>. Defensive <code>.copy()</code> was required everywhere." },
      kerVars: [
        { name: "a", ptr: "0x40a0" },
        { name: "b", ptr: "0x40e8" },
      ],
      kerCells: [
        { addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [10, 20, 30], badge: "still untouched", state: "", changed: [] },
        { addr: "0x40e8", rc: 1, rcCls: "rc-unique", vals: [99, 88, 30], badge: "written in place, no allocation", state: "is-reused", changed: [1] },
      ],
      kerVerdict: { cls: "is-ok", html: "<code>rc == 1</code>: updated in place at <code>0x40e8</code> with no allocation, while <code>a</code> remains <code>[10, 20, 30]</code>." },
      stats: { liveArrays: 2, cows: 1, inPlace: 1, aVal: "[10, 20, 30]" },
    },
  ];

  const MEMORY_STEPS_UNIQUE = [
    {
      stmt: "let a = [10, 20, 30]",
      noteHtml: "One array in both languages. <code>a</code> is the sole owner (<code>rc = 1</code>).",
      liveText: "Step 1 (sole owner): let a = [10, 20, 30]. One array in both languages; a is sole owner with rc = 1.",
      pyVars: [{ name: "a", ptr: "0x7f1a" }],
      pyCells: [{ addr: "0x7f1a", vals: [10, 20, 30], badge: "mutable list", state: "", changed: [] }],
      pyVerdict: { cls: "", html: "Fresh mutable list allocated at <code>0x7f1a</code>." },
      kerVars: [{ name: "a", ptr: "0x40a0" }],
      kerCells: [{ addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [10, 20, 30], badge: "unique owner", state: "", changed: [] }],
      kerVerdict: { cls: "is-ok", html: "Immutable array allocated at <code>0x40a0</code> with refcount <code>rc = 1</code>." },
      stats: { liveArrays: 1, cows: 0, inPlace: 0, aVal: "[10, 20, 30]" },
    },
    {
      stmt: "var b = a",
      noteHtml: "<code>a</code> is not used after this binding: Perceus transfers sole ownership directly to <code>b</code> (<code>rc</code> stays 1).",
      liveText: "Step 2 (sole owner): var b = a. Last use of a transfers unique ownership directly to b with rc = 1.",
      pyVars: [
        { name: "a", ptr: "0x7f1a" },
        { name: "b", ptr: "0x7f1a" },
      ],
      pyCells: [{ addr: "0x7f1a", vals: [10, 20, 30], badge: "aliased (2 refs)", state: "", changed: [] }],
      pyVerdict: { cls: "", html: "Python still keeps both <code>a</code> and <code>b</code> pointing to <code>0x7f1a</code> until unbound." },
      kerVars: [
        { name: "a", ptr: "moved (last use)", muted: true },
        { name: "b", ptr: "0x40a0" },
      ],
      kerCells: [{ addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [10, 20, 30], badge: "sole owner transferred", state: "is-reused", changed: [] }],
      kerVerdict: { cls: "is-ok", html: "Last use of <code>a</code>: zero copy, no refcount bump, and <code>b</code> holds <code>0x40a0</code> uniquely with <code>rc = 1</code>." },
      stats: { liveArrays: 1, cows: 0, inPlace: 0, aVal: "moved (not kept)" },
    },
    {
      stmt: "b[0] = 99",
      noteHtml: "<code>b</code> is already the sole owner (<code>rc == 1</code>): Ker writes directly in place on the first write (0 COW copies, 0 extra arrays).",
      liveText: "Step 3 (sole owner): b[0] = 99. Because rc = 1, Ker writes directly in place at 0x40a0 with 0 COW copies and 0 extra arrays.",
      pyVars: [
        { name: "a", ptr: "0x7f1a" },
        { name: "b", ptr: "0x7f1a" },
      ],
      pyCells: [{ addr: "0x7f1a", vals: [99, 20, 30], badge: "mutated via alias", state: "is-mutated", changed: [0], isBug: true }],
      pyVerdict: { cls: "is-warn", html: "Python mutates <code>0x7f1a</code> in place; any surviving alias to <code>a</code> observes <code>[99, 20, 30]</code>." },
      kerVars: [
        { name: "a", ptr: "moved (last use)", muted: true },
        { name: "b", ptr: "0x40a0" },
      ],
      kerCells: [
        { addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [99, 20, 30], badge: "written in place, no allocation", state: "is-reused", changed: [0] },
      ],
      kerVerdict: { cls: "is-ok", html: "<code>rc == 1</code> on the first write: updated directly in place at <code>0x40a0</code> with 0 COW copies and 0 extra arrays." },
      stats: { liveArrays: 1, cows: 0, inPlace: 1, aVal: "moved (not kept)" },
    },
    {
      stmt: "b[1] = 88",
      noteHtml: "Still uniquely owned (<code>rc == 1</code>): the second write also updates <code>0x40a0</code> in place with no allocation.",
      liveText: "Step 4 (sole owner): b[1] = 88. Still rc = 1: two writes, one array, zero COW copies.",
      pyVars: [
        { name: "a", ptr: "0x7f1a" },
        { name: "b", ptr: "0x7f1a" },
      ],
      pyCells: [{ addr: "0x7f1a", vals: [99, 88, 30], badge: "both mutated", state: "is-mutated", changed: [0, 1], isBug: true }],
      pyVerdict: { cls: "is-warn", html: "<code>a</code> and <code>b</code> both see <code>[99, 88, 30]</code> through the shared mutable list." },
      kerVars: [
        { name: "a", ptr: "moved (last use)", muted: true },
        { name: "b", ptr: "0x40a0" },
      ],
      kerCells: [
        { addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [99, 88, 30], badge: "written in place, no allocation", state: "is-reused", changed: [1] },
      ],
      kerVerdict: { cls: "is-ok", html: "Two writes, one live array, zero copies: <code>0x40a0</code> is updated in place throughout because <code>rc == 1</code>." },
      stats: { liveArrays: 1, cows: 0, inPlace: 2, aVal: "moved (not kept)" },
    },
  ];

  function renderHeapCell(cell, isKer) {
    const rcHtml = isKer
      ? '<span class="rc-pill ' + cell.rcCls + '">rc=' + cell.rc + " · " + escapeHtml(cell.badge) + "</span>"
      : '<span class="rc-pill ' + (cell.isBug ? "rc-alias" : "rc-shared") + '">' + escapeHtml(cell.badge) + "</span>";
    const slots = cell.vals
      .map((v, idx) => {
        const isCh = cell.changed.includes(idx);
        const cls = isCh ? (cell.isBug ? " is-bug" : " is-changed") : "";
        return '<div class="heap-slot' + cls + '">' + v + "</div>";
      })
      .join("");
    return (
      '<div class="heap-cell ' + cell.state + '">' +
      '<div class="heap-cell-meta"><span class="heap-addr">heap ' + cell.addr + "</span>" + rcHtml + "</div>" +
      '<div class="heap-slots">' + slots + "</div>" +
      "</div>"
    );
  }

  function renderMemVars(vars) {
    return vars
      .map((v) =>
        v.muted
          ? '<span class="mem-var" style="opacity:.62;border-style:dashed"><span class="mem-var-name">' +
            escapeHtml(v.name) +
            '</span><span class="mem-var-ptr" style="color:var(--ink-muted)">' +
            escapeHtml(v.ptr) +
            "</span></span>"
          : '<span class="mem-var"><span class="mem-var-name">' +
            escapeHtml(v.name) +
            '</span><span class="mem-var-ptr">-&gt; ' +
            escapeHtml(v.ptr) +
            "</span></span>"
      )
      .join("");
  }

  function initMemoryDemo() {
    document.querySelectorAll("[data-memory-demo]").forEach((root) => {
      let stepIdx = 0;
      let keepSnapshot = true; // default ON: Aliased (rc = 2)
      let timer = null;

      // Mount controls ONCE so clicking never destroys buttons or drops focus
      const stepBtnsHtml = MEMORY_STEP_LABELS.map(
        (label, idx) =>
          '<button type="button" class="viz-step-btn' +
          (idx === 0 ? " is-active" : "") +
          '" data-mem-step="' +
          idx +
          '" aria-pressed="' +
          (idx === 0 ? "true" : "false") +
          '">' +
          escapeHtml(label) +
          "</button>"
      ).join("");

      root.innerHTML =
        '<div class="viz-shell">' +
        '<div class="viz-toolbar">' +
        '<div class="viz-steps" role="group" aria-label="Execution steps">' +
        stepBtnsHtml +
        "</div>" +
        '<div class="viz-actions">' +
        '<button type="button" class="btn btn-primary btn-sm" data-mem-play aria-pressed="false">Play</button>' +
        '<button type="button" class="btn btn-secondary btn-sm" data-mem-reset>Reset</button>' +
        "</div>" +
        "</div>" +
        '<div class="viz-mode-bar">' +
        '<button type="button" role="switch" aria-checked="true" class="viz-toggle-btn" data-mem-alias-toggle>' +
        '<span class="viz-toggle-track" aria-hidden="true"><span class="viz-toggle-thumb"></span></span>' +
        '<span>Keep original snapshot <code>a</code></span>' +
        '<span class="viz-toggle-state" data-mem-alias-state>Aliased (rc = 2)</span>' +
        "</button>" +
        '<span class="viz-mode-hint" data-mem-alias-hint></span>' +
        "</div>" +
        '<div class="sr-only" aria-live="polite" aria-atomic="true" data-mem-live></div>' +
        '<div data-mem-stage></div>' +
        "</div>";

      const stepBtns = Array.from(root.querySelectorAll("[data-mem-step]"));
      const playBtn = root.querySelector("[data-mem-play]");
      const resetBtn = root.querySelector("[data-mem-reset]");
      const aliasToggle = root.querySelector("[data-mem-alias-toggle]");
      const aliasState = root.querySelector("[data-mem-alias-state]");
      const aliasHint = root.querySelector("[data-mem-alias-hint]");
      const liveRegion = root.querySelector("[data-mem-live]");
      const stage = root.querySelector("[data-mem-stage]");

      function updatePlayUi() {
        if (!playBtn) return;
        const playing = timer !== null;
        playBtn.textContent = playing ? "Pause" : "Play";
        playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
      }

      function stopPlay() {
        if (timer !== null) {
          window.clearInterval(timer);
          timer = null;
        }
        updatePlayUi();
      }

      function updateStage(announce) {
        const seq = keepSnapshot ? MEMORY_STEPS_ALIASED : MEMORY_STEPS_UNIQUE;
        const s = seq[stepIdx];

        stepBtns.forEach((btn, idx) => {
          const active = idx === stepIdx;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });

        if (aliasToggle) {
          aliasToggle.setAttribute("aria-checked", keepSnapshot ? "true" : "false");
        }
        if (aliasState) {
          aliasState.textContent = keepSnapshot ? "Aliased (rc = 2)" : "Sole owner (rc = 1)";
        }
        if (aliasHint) {
          aliasHint.innerHTML = keepSnapshot
            ? "<code>a</code> is read later, so step 3 copies once before writing."
            : "<code>a</code> is not kept after step 2, so step 3 writes directly in place (0 copies).";
        }

        stage.innerHTML =
          '<div class="mem-stmt-bar">' +
          "<span>" +
          highlightKer(s.stmt) +
          "</span>" +
          '<span class="mem-stmt-note">' +
          s.noteHtml +
          "</span>" +
          "</div>" +
          '<div class="mem-grid">' +
          '<div class="mem-panel is-alias">' +
          '<div class="mem-panel-head"><span class="mem-panel-title">Python / JavaScript</span><span class="pill pill-warn">Shared Mutable Ref</span></div>' +
          '<div class="mem-bindings">' +
          renderMemVars(s.pyVars) +
          "</div>" +
          '<div class="mem-heap-list">' +
          s.pyCells.map((c) => renderHeapCell(c, false)).join("") +
          "</div>" +
          '<div class="mem-verdict ' +
          s.pyVerdict.cls +
          '">' +
          s.pyVerdict.html +
          "</div>" +
          "</div>" +
          '<div class="mem-panel is-perceus">' +
          '<div class="mem-panel-head"><span class="mem-panel-title">Ker (Perceus RC)</span><span class="pill pill-ok">Value Semantics + FBIP</span></div>' +
          '<div class="mem-bindings">' +
          renderMemVars(s.kerVars) +
          "</div>" +
          '<div class="mem-heap-list">' +
          s.kerCells.map((c) => renderHeapCell(c, true)).join("") +
          "</div>" +
          '<div class="mem-verdict ' +
          s.kerVerdict.cls +
          '">' +
          s.kerVerdict.html +
          "</div>" +
          "</div>" +
          "</div>" +
          '<div class="mem-counters">' +
          "<span>Live arrays: <strong>" +
          s.stats.liveArrays +
          "</strong></span>" +
          "<span>COW copies: <strong>" +
          s.stats.cows +
          "</strong></span>" +
          "<span>In-place writes: <strong>" +
          s.stats.inPlace +
          "</strong></span>" +
          "<span>Snapshot <code>a</code>: <strong>" +
          escapeHtml(s.stats.aVal) +
          "</strong></span>" +
          "</div>";

        if (announce && liveRegion) {
          liveRegion.textContent = s.liveText;
        }
      }

      stepBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
          stopPlay();
          stepIdx = Number(btn.getAttribute("data-mem-step")) || 0;
          updateStage(true);
        });
      });

      if (aliasToggle) {
        aliasToggle.addEventListener("click", () => {
          stopPlay();
          keepSnapshot = !keepSnapshot;
          updateStage(true);
        });
      }

      if (playBtn) {
        playBtn.addEventListener("click", () => {
          if (timer !== null) {
            stopPlay();
            return;
          }
          if (stepIdx === MEMORY_STEP_LABELS.length - 1) stepIdx = 0;
          updateStage(true);
          timer = window.setInterval(() => {
            if (stepIdx < MEMORY_STEP_LABELS.length - 1) {
              stepIdx += 1;
              updateStage(true);
            } else {
              stopPlay();
            }
          }, 1500);
          updatePlayUi();
        });
      }

      if (resetBtn) {
        resetBtn.addEventListener("click", () => {
          stopPlay();
          stepIdx = 0;
          updateStage(true);
        });
      }

      updateStage(false);
    });
  }

  // =========================================================================
  // 6. Interactive Handler-Order Transaction Simulator
  // =========================================================================

  function initHandlerDemo() {
    document.querySelectorAll("[data-handler-demo]").forEach((root) => {
      let mode = "atomic"; // "atomic" | "leaky"
      let amount = 140; // 140 (overdraft) | 60 (valid)

      // Mount controls ONCE so clicking never destroys buttons or drops focus
      root.innerHTML =
        '<div class="viz-shell">' +
        '<div class="viz-toolbar">' +
        '<div class="viz-steps" role="group" aria-label="Handler nesting order">' +
        '<button type="button" class="viz-step-btn is-active" data-h-mode="atomic" aria-pressed="true">Fail outer -&gt; Store inner (atomic)</button>' +
        '<button type="button" class="viz-step-btn" data-h-mode="leaky" aria-pressed="false">Store outer -&gt; Fail inner (leaky)</button>' +
        "</div>" +
        '<div class="viz-actions" role="group" aria-label="Transfer amount">' +
        '<button type="button" class="viz-step-btn is-active" data-h-amt="140" aria-pressed="true">Transfer 140 (overdraft)</button>' +
        '<button type="button" class="viz-step-btn" data-h-amt="60" aria-pressed="false">Transfer 60 (ok)</button>' +
        "</div>" +
        "</div>" +
        '<div class="sr-only" aria-live="polite" aria-atomic="true" data-h-live></div>' +
        '<div class="handler-grid" data-h-stage></div>' +
        "</div>";

      const modeBtns = Array.from(root.querySelectorAll("[data-h-mode]"));
      const amtBtns = Array.from(root.querySelectorAll("[data-h-amt]"));
      const liveRegion = root.querySelector("[data-h-live]");
      const stage = root.querySelector("[data-h-stage]");

      function updateStage(announce) {
        const isAtomic = mode === "atomic";
        const isOverdraft = amount > 100;
        const aliceAfterWrite = 100 - amount;
        const bobAfterWrite = amount;

        modeBtns.forEach((btn) => {
          const active = btn.getAttribute("data-h-mode") === mode;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });
        amtBtns.forEach((btn) => {
          const active = Number(btn.getAttribute("data-h-amt")) === amount;
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", active ? "true" : "false");
        });

        const coreBlock =
          '<div class="stack-layer layer-core">' +
          '<div class="layer-header"><span>transfer("alice", "bob", ' +
          amount +
          ')</span><span class="pill pill-mono" style="background:rgba(103,232,249,.12);border-color:rgba(103,232,249,.35);color:#67E8F9">! {Store, Fail}</span></div>' +
          'save("alice", ' +
          aliceAfterWrite +
          ")\n" +
          'save("bob", ' +
          bobAfterWrite +
          ")\n" +
          'if load("alice") &lt; 0 { fail("overdraft: alice") }' +
          "</div>";

        const stackHtml = isAtomic
          ? '<div class="stack-layer layer-fail">' +
            '<div class="layer-header"><span>Outer: refusable (handles Fail)</span><span class="layer-tag">Catches abort outside Store</span></div>' +
            '<div class="stack-layer layer-store">' +
            '<div class="layer-header"><span>Inner: in_memory(bank) (handles Store)</span><span class="layer-tag">Local state: bank</span></div>' +
            coreBlock +
            "</div>" +
            "</div>"
          : '<div class="stack-layer layer-store">' +
            '<div class="layer-header"><span>Outer: in_memory(bank) (handles Store)</span><span class="layer-tag">State survives inner Fail</span></div>' +
            '<div class="stack-layer layer-fail">' +
            '<div class="layer-header"><span>Inner: refusable (handles Fail)</span><span class="layer-tag">Turns fail() into Err</span></div>' +
            coreBlock +
            "</div>" +
            "</div>";

        let steps = [];
        let resultVal = "";
        let bankVal = "";
        let outcomeCls = "is-ok";

        if (!isOverdraft) {
          steps = [
            { cls: "", text: 'save("alice", 40) updates in_memory handler state: alice = 40.' },
            { cls: "", text: 'save("bob", 60) updates in_memory handler state: bob = 60.' },
            { cls: "is-ok", text: 'load("alice") is 40 >= 0; transfer finishes normally without calling fail().' },
            {
              cls: "is-ok",
              text: isAtomic
                ? "in_memory returns updated bank; refusable wraps it in Ok(bank)."
                : "refusable returns Ok(()); outer in_memory pairs it with updated bank.",
            },
          ];
          resultVal = isAtomic
            ? 'Ok(["alice": 40, "bob": 60])'
            : '(Ok(()), ["alice": 40, "bob": 60])';
          bankVal = "alice = 40, bob = 60";
          outcomeCls = "is-ok";
        } else if (isAtomic) {
          steps = [
            { cls: "", text: 'save("alice", -40) updates the inner in_memory state (tentative).' },
            { cls: "", text: 'save("bob", 140) updates the inner in_memory state (tentative).' },
            { cls: "is-abort", text: 'load("alice") is -40 < 0 -> performs fail("overdraft: alice") -> Never.' },
            { cls: "is-ok", text: "Unwinds past inner in_memory to outer refusable: tentative state is discarded (atomic rollback)." },
          ];
          resultVal = 'Err("overdraft: alice")';
          bankVal = "rolled back (alice = 100, bob = 0)";
          outcomeCls = "is-ok";
        } else {
          steps = [
            { cls: "", text: 'save("alice", -40) writes directly into outer in_memory state.' },
            { cls: "", text: 'save("bob", 140) writes directly into outer in_memory state.' },
            { cls: "is-abort", text: 'load("alice") is -40 < 0 -> inner refusable catches fail() and returns Err("overdraft: alice").' },
            { cls: "is-abort", text: "Outer in_memory never unwound, so partial writes persist: alice = -40, bob = 140." },
          ];
          resultVal = '(Err("overdraft: alice"), bank)';
          bankVal = "LEAKED: alice = -40, bob = 140";
          outcomeCls = "is-warn";
        }

        const mtlNote = isAtomic
          ? "Same composition as <code>runExcept (runStateT m s)</code> vs <code>runState (runExceptT m) s</code> in Haskell — and defining your own effect takes one declaration instead of an mtl class plus instances per transformer. Here <code>Fail</code> sits outside <code>Store</code>, so aborting discards tentative state."
          : "Same composition as <code>runExcept (runStateT m s)</code> vs <code>runState (runExceptT m) s</code> in Haskell — and defining your own effect takes one declaration instead of an mtl class plus instances per transformer. Here <code>Store</code> sits outside <code>Fail</code>, so state persists across failure.";

        stage.innerHTML =
          "<div>" +
          '<div class="outcome-label" style="margin-bottom:.6rem">Active Handler Stack (same <code>transfer</code> function)</div>' +
          stackHtml +
          '<div class="callout callout-accent lens-deep" style="margin-top:.9rem;font-size:.84rem">' +
          '<div class="callout-title">PLT / Haskell mtl Correspondence</div>' +
          mtlNote +
          "</div>" +
          "</div>" +
          "<div>" +
          '<div class="outcome-label" style="margin-bottom:.6rem">Execution Trace (start: alice = 100, bob = 0)</div>' +
          '<ol class="trace-list">' +
          steps
            .map(
              (st, idx) =>
                '<li class="trace-step ' +
                st.cls +
                '"><span class="trace-num">' +
                (idx + 1) +
                "</span><span>" +
                escapeHtml(st.text) +
                "</span></li>"
            )
            .join("") +
          "</ol>" +
          '<div class="outcome-grid">' +
          '<div class="outcome-card ' +
          outcomeCls +
          '"><div class="outcome-label">Return Value</div><div class="outcome-val">' +
          escapeHtml(resultVal) +
          "</div></div>" +
          '<div class="outcome-card ' +
          outcomeCls +
          '"><div class="outcome-label">Bank State After Call</div><div class="outcome-val">' +
          escapeHtml(bankVal) +
          "</div></div>" +
          "</div>" +
          "</div>";

        if (announce && liveRegion) {
          liveRegion.textContent =
            (isAtomic ? "Atomic order (Fail outer, Store inner)" : "Leaky order (Store outer, Fail inner)") +
            ", transfer " +
            amount +
            ": return " +
            resultVal +
            ", bank state " +
            bankVal +
            ".";
        }
      }

      modeBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
          mode = btn.getAttribute("data-h-mode") || "atomic";
          updateStage(true);
        });
      });
      amtBtns.forEach((btn) => {
        btn.addEventListener("click", () => {
          amount = Number(btn.getAttribute("data-h-amt")) || 140;
          updateStage(true);
        });
      });

      updateStage(false);
    });
  }

  // =========================================================================
  // 7. Interactive SVG Benchmark Chart Renderer (exact BENCHMARKS.md figures)
  // =========================================================================

  const BENCH_CHARTS = {
    gpu: {
      title: "Apple M5 Max Metal GPU vs. MLX, PyTorch MPS & CPU",
      method: "Apple M5 Max · Ker 1.2.0, MLX 0.32.5, PyTorch 2.15.0 MPS",
      subtitle: "SHA-256-pinned libker_metal.dylib via dlopen · live_bytes=0, device_live_bytes=0 · honest MLX & PyTorch MPS baselines (§9a–9c)",
      charts: [
        {
          title: "4096 × 4096 F32 Matrix Multiply Throughput",
          unit: "TF/s (higher is better · resident / chained GPU)",
          maxVal: 40.0,
          bars: [
            {
              label: "MLX 0.32.5 (reduced-prec F32)",
              value: 38.32,
              display: "38.32 TF/s (3.59 ms · 1.47e-3 diff)",
              benchRef: "38.32 TF/s",
              benchRefs: ["3.59 ms", "1.47e-3"],
              kind: "other",
            },
            {
              label: "Ker Metal GPU (Resident)",
              value: 14.02,
              display: "14.02 TF/s (9.80 ms · IEEE F32)",
              benchRef: "14.02 TF/s",
              benchRefs: ["9.80 ms"],
              kind: "ker",
            },
            {
              label: "PyTorch 2.15 MPS",
              value: 13.26,
              display: "13.26 TF/s (10.36 ms · IEEE F32)",
              benchRef: "13.26 TF/s",
              benchRefs: ["10.36 ms"],
              kind: "other",
            },
            {
              label: "Ker CPU Accelerate",
              value: 2.48,
              display: "2.48 TF/s (55.50 ms)",
              benchRef: "2.48 TF/s",
              benchRefs: ["55.50 ms"],
              kind: "ker-alt",
            },
          ],
        },
        {
          title: "GPT-2 124M Forward Pass (F32, T=64, no KV cache)",
          unit: "ms/tok (lower is better · pure Ker ker-nn + ker-gpt vs PyTorch & MLX)",
          maxVal: 7.5,
          bars: [
            {
              label: "MLX (@mx.compile)",
              value: 3.32,
              display: "3.32 ms/tok (301.4 tok/s)",
              benchRef: "3.32 ms/tok",
              benchRefs: ["301.4 tok/s"],
              kind: "other",
            },
            {
              label: "MLX (Eager)",
              value: 4.24,
              display: "4.24 ms/tok (236.0 tok/s)",
              benchRef: "4.24 ms/tok",
              benchRefs: ["236.0 tok/s"],
              kind: "muted",
            },
            {
              label: "PyTorch MPS",
              value: 5.42,
              display: "5.42 ms/tok (184.5 tok/s)",
              benchRef: "5.42 ms/tok",
              benchRefs: ["184.5 tok/s"],
              kind: "other",
            },
            {
              label: "Ker Metal (0 Python)",
              value: 6.89,
              display: "6.89 ms/tok (145.0 tok/s · 240 donations)",
              benchRef: "6.89 ms/tok",
              benchRefs: ["145.0 tok/s", "device_donations=240"],
              kind: "ker",
            },
          ],
        },
        {
          title: "2-Layer NanoGPT Training (50 steps AdamW, F32)",
          unit: "ms/step (lower is better · compile-time ad::value_and_grad + donate)",
          maxVal: 6.5,
          bars: [
            {
              label: "MLX (@mx.compile)",
              value: 1.212,
              display: "1.212 ms/step (60.61 ms total)",
              benchRef: "1.212 ms/step",
              benchRefs: ["60.61 ms"],
              kind: "other",
            },
            {
              label: "PyTorch MPS",
              value: 2.841,
              display: "2.841 ms/step (142.06 ms total)",
              benchRef: "2.841 ms/step",
              benchRefs: ["142.06 ms"],
              kind: "other",
            },
            {
              label: "Ker Metal (150 donations)",
              value: 5.82,
              display: "5.82 ms/step (291.0 ms · 0 misses)",
              benchRef: "5.82 ms/step",
              benchRefs: ["291.0 ms", "device_donations=150"],
              kind: "ker",
            },
          ],
        },
      ],
      honestNote:
        "MLX (@mx.compile) leads by 2.08× on GPT-2 124M forward (3.32 vs 6.89 ms/tok) and 4.80× on 2-layer NanoGPT training (1.212 vs 5.82 ms/step), and PyTorch MPS leads by 1.27× and 2.05×; both also ship native F16 matmul (54.7–57.0 TF/s vs Ker Metal 13.62 TF/s with F32 accumulation). On M5 Max, MLX 0.32.5 uses reduced-precision F32 by default (1.47e-3 max diff vs NumPy), whereas Ker Metal, Ker CPU, and PyTorch MPS match full IEEE F32. On the §9b 20-step MLP, Ker Metal (15.0 ms) is 52.20× faster than Ker CPU (783.0 ms) and slightly ahead of eager MLX (15.49 ms), behind PyTorch MPS (11.60 ms) and compiled MLX (12.81 ms).",
    },
    effects: {
      title: "Algebraic Effects & Perceus FBIP Reuse",
      method: "Apple M5 Max · median of 5 (Ker 1.2.0 · 1 ms clock)",
      subtitle: "Direct-call compilation for tail-resumptive handlers (continuation_allocs=0) & compile-time @fbip(0)",
      charts: [
        {
          title: "Tail-Resumptive State Effect Loop (1,000,000 steps)",
          unit: "ms (lower is better · Ker uses 1 ms integer clock)",
          maxVal: 42,
          bars: [
            {
              label: "C (-O2 baseline)",
              value: 0.781,
              display: "0.781 ms",
              benchRef: "0.781 ms",
              kind: "other",
            },
            {
              label: "Ker Native (Tail effect)",
              value: 2.0,
              display: "2 ms (1 ms clock · continuation_allocs=0)",
              benchRef: "2.000 ms",
              benchRefs: ["continuation_allocs=0"],
              kind: "ker",
            },
            {
              label: "Python 3.15",
              value: 38.61,
              display: "38.61 ms (~19× slower than Ker)",
              benchRef: "38.61 ms",
              kind: "muted",
            },
          ],
        },
        {
          title: "Per-Operation Handler Dispatch Cost (Native)",
          unit: "ns/op (lower is better · cost scales with handler shape)",
          maxVal: 1100,
          bars: [
            {
              label: "Once (ctl) depth 1",
              value: 11.0,
              display: "11.0 ns/op (continuation_allocs=0)",
              benchRef: "11.0 ns/op",
              benchRefs: ["continuation_allocs=0"],
              kind: "ker",
            },
            {
              label: "Once (ctl) depth 32",
              value: 40.0,
              display: "40.0 ns/op (continuation_allocs=0)",
              benchRef: "40.0 ns/op",
              benchRefs: ["continuation_allocs=0"],
              kind: "ker",
            },
            {
              label: "Many (multi) depth 1",
              value: 73.3,
              display: "73.3 ns/op (heap continuation)",
              benchRef: "73.3 ns/op",
              kind: "ker-alt",
            },
            {
              label: "Many (multi) depth 32",
              value: 1033.3,
              display: "1033.3 ns/op (deep multi-shot capture)",
              benchRef: "1033.3 ns/op",
              kind: "cow",
            },
          ],
        },
        {
          title: "List Reverse: @fbip(0) Unique vs. Unannotated Aliased COW (100,000 cells)",
          unit: "ms (lower is better · 1 ms clock · rev_cow_acc aliased)",
          maxVal: 2.5,
          bars: [
            {
              label: "@fbip(0) unique (in-place)",
              value: 1.0,
              display: "1 ms (adt_allocs=0, adt_reuses=100000)",
              benchRef: "1.000 ms",
              benchRefs: ["adt_allocs=0", "adt_reuses=100000"],
              kind: "ker",
            },
            {
              label: "Aliased COW (rev_cow_acc)",
              value: 2.0,
              display: "2 ms (adt_allocs=100000, adt_reuses=0)",
              benchRef: "2.000 ms",
              benchRefs: ["adt_allocs=100000", "adt_reuses=0"],
              kind: "cow",
            },
          ],
        },
      ],
      honestNote:
        "Honest worst-case: @fbip(0) list reverse verifies zero fresh allocations at build time when unique (adt_allocs=0, adt_reuses=10000 in site/snippets/09_fbip_reverse.ker; 1.000 ms and adt_reuses=100000 at 100,000 cells), whereas unannotated aliased COW (rev_cow_acc) allocates every cell (2 ms on 1 ms clock, adt_allocs=100000). On 50,000 functional Red-Black Tree inserts, bounded cross-call helper inlining reaches adt_allocs=50001 and adt_reuses=854114 in 20.00 ms unique (27.00 ms keeping every snapshot: adt_reuses=115588, adt_allocs=788527), while Rust's mutable cache-packed BTreeSet takes 2.982 ms.",
    },
    multicore: {
      title: "Deterministic Multi-Core par_map Scaling",
      method: "Apple M5 Max · median of 5 (Ker 1.2.0)",
      subtitle: "N = 2,048 items × 25,000 iters on Apple M5 Max (18 logical cores) — pure functions only, order-preserving",
      charts: [
        {
          title: "Ker par_map Wall Time Across Thread Counts",
          unit: "ms (lower is better · up to 13.77× end-to-end on 18 cores)",
          maxVal: 190,
          bars: [
            {
              label: "1 thread (baseline)",
              value: 179.0,
              display: "179.00 ms (1.00×)",
              benchRef: "179.00 ms",
              benchRefs: ["1.00x"],
              kind: "muted",
            },
            {
              label: "2 threads",
              value: 92.0,
              display: "92.00 ms (1.95×)",
              benchRef: "92.00 ms",
              benchRefs: ["1.95x"],
              kind: "ker-alt",
            },
            {
              label: "4 threads",
              value: 47.0,
              display: "47.00 ms (3.81×)",
              benchRef: "47.00 ms",
              benchRefs: ["3.81x"],
              kind: "ker-alt",
            },
            {
              label: "8 threads",
              value: 24.0,
              display: "24.00 ms (7.46× · Rust 8T: 20.15 ms)",
              benchRef: "24.00 ms",
              benchRefs: ["7.46x", "20.15 ms"],
              kind: "ker",
            },
            {
              label: "18 cores (end-to-end)",
              value: 13.0,
              display: "13.00 ms (13.77× vs sequential map)",
              benchRef: "13.00 ms",
              benchRefs: ["13.77x"],
              kind: "ker",
            },
          ],
        },
      ],
      honestNote:
        "Honest note: Rust std::thread::scope starts from a lower 1-thread baseline (150.30 ms vs Ker's 179.00 ms) and matches scaling (7.46× at 8 threads vs Ker's 7.46×). Ker guarantees identical input-ordered outputs across all thread counts because callbacks are statically pure and Send.",
    },
    collections: {
      title: "Persistent Value-Semantics Collections vs. Mutable C, Rust & Python",
      method: "Apple M5 Max · median of 5 (Ker 1.2.0)",
      subtitle: "N = 1,000,000 items · Ker preserves immutable snapshots via wide-paged COW and SipHash-1-3",
      charts: [
        {
          title: "Array::sort (N = 1,000,000 random Ints)",
          unit: "ms (lower is better · striped bar = aliased COW worst-case)",
          maxVal: 210,
          bars: [
            {
              label: "Rust slice::sort (mutable)",
              value: 10.85,
              display: "10.85 ms",
              benchRef: "10.85 ms",
              kind: "other",
            },
            {
              label: "C Stable Merge (mutable)",
              value: 35.49,
              display: "35.49 ms",
              benchRef: "35.49 ms",
              kind: "other",
            },
            {
              label: "Ker Aliased (COW snapshot)",
              value: 54.0,
              display: "54.00 ms (snapshot preserved)",
              benchRef: "54.00 ms",
              kind: "cow",
            },
            {
              label: "Ker Unique (in-place)",
              value: 54.0,
              display: "54.00 ms (Timsort)",
              benchRef: "54.00 ms",
              kind: "ker",
            },
            {
              label: "C qsort (mutable)",
              value: 61.26,
              display: "61.26 ms",
              benchRef: "61.26 ms",
              kind: "muted",
            },
            {
              label: "Python sorted",
              value: 199.28,
              display: "199.28 ms",
              benchRef: "199.28 ms",
              kind: "muted",
            },
          ],
        },
        {
          title: "Dict[Int, Int] Adversarial Insert (N = 1,000,000 keys i << 32)",
          unit: "ms (lower is better · SipHash-1-3 resilience + O(1) snapshots)",
          maxVal: 325,
          bars: [
            {
              label: "Rust HashMap (unordered)",
              value: 33.46,
              display: "33.46 ms",
              benchRef: "33.46 ms",
              kind: "other",
            },
            {
              label: "Ker Dict (ordered + COW)",
              value: 66.0,
              display: "66.00 ms (0.61 µs/op shared)",
              benchRef: "66.00 ms",
              benchRefs: ["0.61 us/op"],
              kind: "ker",
            },
            {
              label: "Python dict",
              value: 297.92,
              display: "297.92 ms",
              benchRef: "297.92 ms",
              kind: "muted",
            },
          ],
        },
      ],
      honestNote:
        "Honest tradeoffs: Rust's mutable slice::sort and SwissTable HashMap lead on raw in-place throughput because they do not maintain persistent snapshots or insertion order. Similarly, on simple non-backtracking regex scans, C-backed Python re (0.712 ms) beats pure-Ker Thompson NFA std::regex (69.00 ms), whereas on ReDoS (a+)+b at a^50,000c, Ker finishes linearly in 83.00 ms while Python times out (>3000 ms).",
    },
  };

  const BENCH_DATASETS = BENCH_CHARTS;

  const BENCH_CATEGORIES = [
    ["gpu", "Metal GPU & AD"],
    ["effects", "Effects & FBIP"],
    ["multicore", "Multi-Core par_map"],
    ["collections", "Collections & Regex"],
  ];

  function buildBenchSvg(chart, uid) {
    const labelW = 225;
    const barAreaW = 250;
    const rightTextW = 325;
    const width = labelW + barAreaW + rightTextW; // 800px viewBox: >= 24px right margin on longest label
    const rowH = 34;
    const topPad = 12;
    const bottomPad = 14;
    const height = topPad + chart.bars.length * rowH + bottomPad;

    const patternId = "cow-stripe-" + uid;
    const gridTicks = [0, 0.25, 0.5, 0.75, 1.0];
    const gridLines = gridTicks
      .map((t) => {
        const x = (labelW + t * barAreaW).toFixed(1);
        return (
          '<line x1="' +
          x +
          '" y1="' +
          (topPad - 4) +
          '" x2="' +
          x +
          '" y2="' +
          (height - bottomPad + 4) +
          '" stroke="var(--border)" stroke-dasharray="' +
          (t === 0 ? "none" : "3 3") +
          '" stroke-width="1"/>'
        );
      })
      .join("");

    const rows = chart.bars
      .map((bar, idx) => {
        const y = topPad + idx * rowH;
        const barH = 20;
        const barY = y + 5;
        const ratio = Math.max(0.015, Math.min(1, bar.value / chart.maxVal));
        const bw = (ratio * barAreaW).toFixed(1);

        let fill = "var(--ink-faint)";
        let stroke = "none";
        if (bar.kind === "ker") fill = "var(--accent)";
        else if (bar.kind === "ker-alt") fill = "var(--ok)";
        else if (bar.kind === "cow") {
          fill = "url(#" + patternId + ")";
          stroke = "var(--warn)";
        } else if (bar.kind === "other") {
          fill = "var(--ink-muted)";
        }

        const labelWeight = bar.kind === "ker" || bar.kind === "ker-alt" ? "600" : "500";
        const labelColor = bar.kind === "ker" ? "var(--ink)" : "var(--ink-2)";

        return (
          "<g>" +
          '<text x="' +
          (labelW - 12) +
          '" y="' +
          (barY + 14) +
          '" text-anchor="end" font-size="12" font-weight="' +
          labelWeight +
          '" fill="' +
          labelColor +
          '">' +
          escapeHtml(bar.label) +
          "</text>" +
          '<rect x="' +
          labelW +
          '" y="' +
          barY +
          '" width="' +
          bw +
          '" height="' +
          barH +
          '" rx="4" fill="' +
          fill +
          '" stroke="' +
          stroke +
          '" stroke-width="' +
          (stroke === "none" ? "0" : "1.2") +
          '"/>' +
          '<text x="' +
          (labelW + Number(bw) + 8).toFixed(1) +
          '" y="' +
          (barY + 14) +
          '" font-size="11.5" font-family="var(--font-mono)" fill="var(--ink-2)">' +
          escapeHtml(bar.display) +
          "</text>" +
          "</g>"
        );
      })
      .join("");

    return (
      '<svg class="bench-svg" viewBox="0 0 ' +
      width +
      " " +
      height +
      '" role="img" aria-label="' +
      escapeHtml(chart.title + " (" + chart.unit + ")") +
      '">' +
      "<defs>" +
      '<pattern id="' +
      patternId +
      '" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">' +
      '<rect width="8" height="8" fill="var(--warn-soft)"/>' +
      '<line x1="0" y1="0" x2="0" y2="8" stroke="var(--warn)" stroke-width="3.5"/>' +
      "</pattern>" +
      "</defs>" +
      gridLines +
      rows +
      "</svg>"
    );
  }

  function buildBenchTable(chart) {
    const rows = chart.bars
      .map((bar) => {
        const dotCls = "cmt-dot cmt-dot-" + (bar.kind || "muted");
        return (
          "<tr>" +
          '<th scope="row" class="cmt-label"><span class="' +
          dotCls +
          '" aria-hidden="true"></span>' +
          escapeHtml(bar.label) +
          "</th>" +
          '<td class="cmt-val">' +
          escapeHtml(bar.display) +
          "</td>" +
          "</tr>"
        );
      })
      .join("");
    return (
      '<table class="chart-mobile-table">' +
      "<caption>" +
      escapeHtml(chart.title + " — " + chart.unit) +
      "</caption>" +
      '<thead><tr><th scope="col">Benchmark</th><th scope="col" style="text-align:right">Result</th></tr></thead>' +
      "<tbody>" +
      rows +
      "</tbody>" +
      "</table>"
    );
  }

  const benchControllers = new WeakMap();
  let benchUidCounter = 0;

  function mountBenchChartRoot(root, initialKey) {
    const tabsHtml = BENCH_CATEGORIES.map(
      ([k, label]) =>
        '<button type="button" class="viz-step-btn" data-bench-key="' +
        k +
        '" aria-pressed="false">' +
        escapeHtml(label) +
        "</button>"
    ).join("");

    // Mount toolbar ONCE so clicking category buttons never destroys them or drops focus
    root.innerHTML =
      '<div class="bench-panel">' +
      '<div class="viz-toolbar">' +
      '<div class="viz-steps" role="group" aria-label="Benchmark category">' +
      tabsHtml +
      "</div>" +
      '<span class="pill pill-mono bench-method-pill" data-bench-method></span>' +
      "</div>" +
      '<div class="sr-only" aria-live="polite" aria-atomic="true" data-bench-live></div>' +
      '<div class="bench-chart-body" data-bench-stage></div>' +
      "</div>";

    const keyBtns = Array.from(root.querySelectorAll("[data-bench-key]"));
    const methodEl = root.querySelector("[data-bench-method]");
    const liveRegion = root.querySelector("[data-bench-live]");
    const stage = root.querySelector("[data-bench-stage]");

    function selectKey(key, announce) {
      const resolvedKey = BENCH_CHARTS[key] ? key : "gpu";
      const ds = BENCH_CHARTS[resolvedKey];
      benchUidCounter += 1;
      const uidBase = resolvedKey + "-" + benchUidCounter;

      keyBtns.forEach((btn) => {
        const active = btn.getAttribute("data-bench-key") === resolvedKey;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", active ? "true" : "false");
      });

      if (methodEl) {
        methodEl.textContent = ds.method;
      }

      const chartsHtml = ds.charts
        .map(
          (chart, idx) =>
            '<div class="bench-chart-card">' +
            '<div class="bench-chart-head">' +
            '<span class="bench-chart-title">' +
            escapeHtml(chart.title) +
            "</span>" +
            '<span class="bench-chart-unit">' +
            escapeHtml(chart.unit) +
            "</span>" +
            "</div>" +
            '<div class="bench-svg-wrap">' +
            buildBenchSvg(chart, uidBase + "-" + idx) +
            "</div>" +
            buildBenchTable(chart) +
            "</div>"
        )
        .join("");

      stage.innerHTML =
        "<div>" +
        "<h3>" +
        escapeHtml(ds.title) +
        "</h3>" +
        '<p class="muted" style="font-size:.88rem">' +
        escapeHtml(ds.subtitle) +
        "</p>" +
        "</div>" +
        chartsHtml +
        '<div class="bench-legend">' +
        '<span class="bench-legend-item"><span class="bench-swatch" style="background:var(--accent)"></span>Ker primary</span>' +
        '<span class="bench-legend-item"><span class="bench-swatch" style="background:var(--ok)"></span>Ker secondary / scaling</span>' +
        '<span class="bench-legend-item"><span class="bench-swatch bench-swatch-striped"></span>Aliased COW / deep multi-shot</span>' +
        '<span class="bench-legend-item"><span class="bench-swatch" style="background:var(--ink-muted)"></span>C / Rust / NumPy / Python baseline</span>' +
        "</div>" +
        '<div class="bench-honest"><strong>Methodology &amp; honest worst-case:</strong> ' +
        escapeHtml(ds.honestNote) +
        "</div>";

      if (announce && liveRegion) {
        liveRegion.textContent = ds.title + " (" + ds.method + ").";
      }
    }

    keyBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextKey = btn.getAttribute("data-bench-key") || "gpu";
        selectKey(nextKey, true);
      });
    });

    const controller = { selectKey };
    benchControllers.set(root, controller);
    selectKey(initialKey, false);
    return controller;
  }

  function renderBenchDataset(root, key) {
    const existing = benchControllers.get(root);
    if (existing) {
      existing.selectKey(key, false);
    } else {
      mountBenchChartRoot(root, key);
    }
  }

  function initBenchCharts() {
    document.querySelectorAll("[data-bench-charts]").forEach((root) => {
      const initial = root.getAttribute("data-bench-default") || "gpu";
      mountBenchChartRoot(root, initial);
    });
  }

  // =========================================================================
  // 8. Copy-to-Clipboard & Mobile Navigation Drawer
  // =========================================================================

  function copyText(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      return navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
    }
    return fallbackCopy(text);
  }

  function fallbackCopy(text) {
    return new Promise((resolve, reject) => {
      const prevFocus = document.activeElement;
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      try {
        ta.focus({ preventScroll: true });
        ta.select();
        const ok = typeof document.execCommand === "function" && document.execCommand("copy");
        if (ok) {
          resolve();
        } else {
          reject(new Error("document.execCommand('copy') returned false"));
        }
      } catch (err) {
        reject(err);
      } finally {
        if (ta.parentNode) {
          ta.parentNode.removeChild(ta);
        }
        if (prevFocus && typeof prevFocus.focus === "function") {
          try {
            prevFocus.focus({ preventScroll: true });
          } catch (_) {
            // Ignore focus restore errors
          }
        }
      }
    });
  }

  function selectCodeElement(codeEl) {
    if (!codeEl || typeof window.getSelection !== "function") return;
    try {
      const range = document.createRange();
      range.selectNodeContents(codeEl);
      const sel = window.getSelection();
      if (sel) {
        sel.removeAllRanges();
        sel.addRange(range);
      }
    } catch (_) {
      // Ignore selection errors
    }
  }

  function initCopyButtons() {
    const copyTimers = new WeakMap();

    document.querySelectorAll("[data-copy], [data-copy-code]").forEach((btn) => {
      if (!btn.dataset.origLabel) {
        btn.dataset.origLabel = btn.textContent || "Copy";
      }

      function flashStatus(label, cls, durationMs) {
        const prevTimer = copyTimers.get(btn);
        if (prevTimer) {
          window.clearTimeout(prevTimer);
        }
        btn.classList.remove("is-copied", "is-copy-error");
        if (cls) btn.classList.add(cls);
        btn.textContent = label;
        const id = window.setTimeout(() => {
          btn.classList.remove("is-copied", "is-copy-error");
          btn.textContent = btn.dataset.origLabel || "Copy";
          copyTimers.delete(btn);
        }, durationMs);
        copyTimers.set(btn, id);
      }

      btn.addEventListener("click", () => {
        let codeEl = null;
        let text = btn.getAttribute("data-copy");
        if (!text) {
          const targetSel = btn.getAttribute("data-copy-code");
          if (targetSel && targetSel !== "true" && targetSel !== "") {
            codeEl = document.querySelector(targetSel);
          } else {
            const card = btn.closest(".code-card, .workbench, .install-bar");
            if (card) {
              const visiblePanel = card.querySelector("[data-tab-panel]:not([hidden]) code");
              codeEl = visiblePanel || card.querySelector("code");
            }
          }
          text = codeEl ? codeEl.dataset.rawCode || codeEl.textContent || "" : "";
        } else {
          const bar = btn.closest(".install-bar");
          if (bar) codeEl = bar.querySelector("code");
        }
        if (!text) return;

        copyText(text.trimEnd() + "\n").then(
          () => {
            flashStatus("Copied", "is-copied", 1600);
          },
          () => {
            selectCodeElement(codeEl);
            flashStatus("Copy failed", "is-copy-error", 2400);
          }
        );
      });
    });
  }

  function initMobileNav() {
    const toggle = document.querySelector("[data-nav-toggle]");
    const drawer = document.querySelector("[data-nav-drawer]");
    if (!toggle || !drawer) return;

    function setOpen(open) {
      drawer.classList.toggle("is-open", open);
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    }

    toggle.addEventListener("click", () => {
      setOpen(!drawer.classList.contains("is-open"));
    });

    drawer.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => setOpen(false));
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && drawer.classList.contains("is-open")) {
        setOpen(false);
        toggle.focus();
      }
    });

    if (typeof window.matchMedia === "function") {
      const desktopMq = window.matchMedia("(min-width: 861px)");
      const handleDesktop = (e) => {
        if (e.matches && drawer.classList.contains("is-open")) {
          setOpen(false);
        }
      };
      if (typeof desktopMq.addEventListener === "function") {
        desktopMq.addEventListener("change", handleDesktop);
      } else if (typeof desktopMq.addListener === "function") {
        desktopMq.addListener(handleDesktop);
      }
    }
  }

  // =========================================================================
  // 9. Appearance: editorial (default) ⇄ jbkjr.me subsite style
  // =========================================================================
  //
  // The page default is <html data-style>; the inline pre-paint script has
  // already applied ?style= or the saved choice before this runs. Charts need
  // no re-render on a switch: their bars fill with var(--accent), which the
  // cascade recolors for both style and theme.

  const SITE_PAGE_RE = /^(?:\.\/)?(?:index|fp|learn|benchmarks)\.html(?:[?#]|$)/;

  const ICON_ARROW_UP =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M12 19V5"/><path d="m5 12 7-7 7 7"/>' +
    "</svg>";

  // assets/ker-mark.svg with the accent leg in jbkjr.me violet, for the tab icon.
  const KER_MARK_JBKJR =
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32" fill="none">' +
    '<rect x="5" y="4" width="4.5" height="24" rx="1" fill="#111827"/>' +
    '<path d="M10.5 16L21.5 4.5H27L16 16H10.5Z" fill="#111827"/>' +
    '<path d="M14.2 17.5H19.6L27.2 27.5H21.7L14.2 17.5Z" fill="#9333ea"/>' +
    '<circle cx="11.8" cy="16" r="1.6" fill="#9333ea"/>' +
    "</svg>";

  function normalizeStyle(raw) {
    if (!raw) return null;
    const v = String(raw).toLowerCase().trim();
    if (v === "jbkjr" || v === "jbkjr.me") return "jbkjr";
    if (v === "editorial") return "editorial";
    return null;
  }

  function readUrlStyle() {
    try {
      return normalizeStyle(new URLSearchParams(window.location.search).get("style"));
    } catch (_) {
      return null;
    }
  }

  function syncUrlStyle(style) {
    try {
      const url = new URL(window.location.href);
      if (url.searchParams.get("style") === style) return;
      url.searchParams.set("style", style);
      window.history.replaceState(null, "", url.toString());
    } catch (_) {
      // Ignore restricted file:// or sandboxed history contexts
    }
  }

  // Sets ?style= on a relative page link, keeping its other params and fragment.
  function withStyleParam(href, style) {
    const hashAt = href.indexOf("#");
    const hash = hashAt >= 0 ? href.slice(hashAt) : "";
    const rest = hashAt >= 0 ? href.slice(0, hashAt) : href;
    const queryAt = rest.indexOf("?");
    const path = queryAt >= 0 ? rest.slice(0, queryAt) : rest;
    const params = new URLSearchParams(queryAt >= 0 ? rest.slice(queryAt + 1) : "");
    params.set("style", style);
    return path + "?" + params.toString() + hash;
  }

  // Carries an explicit choice to the other pages even where file:// pages
  // cannot share localStorage.
  function decorateSiteLinks(style) {
    document.querySelectorAll("a[href]").forEach((a) => {
      const href = a.getAttribute("href");
      if (href && SITE_PAGE_RE.test(href)) {
        a.setAttribute("href", withStyleParam(href, style));
      }
    });
  }

  let faviconHref = null;

  function syncFavicon(style) {
    const link = document.querySelector('link[rel="icon"]');
    if (!link) return;
    if (faviconHref === null) faviconHref = link.getAttribute("href");
    link.setAttribute(
      "href",
      style === "jbkjr" ? "data:image/svg+xml," + encodeURIComponent(KER_MARK_JBKJR) : faviconHref
    );
  }

  // jbkjr.me ScrollAids: a 2px reading-progress bar and a back-to-top button.
  // Active only on pages with more than one extra viewport to scroll; the
  // button appears once the reader is past the first viewport.
  function createScrollAids() {
    const container = document.createElement("div");
    container.className = "ker-scroll-aids";
    container.hidden = true;
    container.innerHTML =
      '<div class="reading-progress" aria-hidden="true"><div class="reading-progress-bar"></div></div>' +
      '<button type="button" class="back-to-top" aria-label="Scroll back to top" title="Back to top">' +
      ICON_ARROW_UP +
      "</button>";
    document.body.appendChild(container);

    const bar = container.querySelector(".reading-progress-bar");
    const button = container.querySelector(".back-to-top");
    let enabled = false;
    let scrollable = 0;
    let frame = 0;

    function update() {
      frame = 0;
      if (!enabled) return;
      const y = window.scrollY || window.pageYOffset || 0;
      const progress = scrollable > 0 ? Math.min(1, Math.max(0, y / scrollable)) : 0;
      bar.style.transform = "scaleX(" + progress.toFixed(4) + ")";
      button.classList.toggle("is-visible", y > window.innerHeight);
    }

    function schedule() {
      if (!enabled || frame) return;
      frame = window.requestAnimationFrame(update);
    }

    function measure() {
      if (!enabled) return;
      scrollable = document.documentElement.scrollHeight - window.innerHeight;
      container.classList.toggle("is-active", scrollable > window.innerHeight);
      schedule();
    }

    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", measure, { passive: true });
    // Lens switches and late font loads change the page height.
    if (typeof window.ResizeObserver === "function") {
      new window.ResizeObserver(measure).observe(document.body);
    }

    button.addEventListener("click", () => {
      const reduce =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      // style.css forces scroll-behavior: auto under reduced motion, so "auto" jumps.
      window.scrollTo({ top: 0, behavior: reduce ? "auto" : "smooth" });
    });

    return {
      setEnabled(on) {
        enabled = on;
        container.hidden = !on;
        if (on) {
          measure();
        } else {
          button.classList.remove("is-visible");
        }
      },
    };
  }

  let scrollAids = null;
  let styleExplicit = false;

  function applyStyle(style, explicit) {
    const resolved = style === "jbkjr" ? "jbkjr" : "editorial";
    document.documentElement.setAttribute("data-style", resolved);

    // An explicit choice (?style=, a saved one, or a click) persists and
    // travels with the page links; the page default leaves URLs untouched.
    if (explicit) {
      styleExplicit = true;
      safeSet(STORAGE_STYLE, resolved);
    }
    if (styleExplicit) {
      syncUrlStyle(resolved);
      decorateSiteLinks(resolved);
    }

    document.querySelectorAll("[data-style-btn]").forEach((btn) => {
      const active = normalizeStyle(btn.getAttribute("data-style-btn")) === resolved;
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });

    document.querySelectorAll(".jbkjr-only").forEach((el) => {
      el.hidden = resolved !== "jbkjr";
    });

    if (resolved === "jbkjr" && !scrollAids) {
      scrollAids = createScrollAids();
    }
    if (scrollAids) {
      scrollAids.setEnabled(resolved === "jbkjr");
    }

    syncFavicon(resolved);
  }

  function initStyle() {
    const fromUrl = readUrlStyle();
    const saved = normalizeStyle(safeGet(STORAGE_STYLE));
    const initial =
      fromUrl ||
      saved ||
      normalizeStyle(document.documentElement.getAttribute("data-style")) ||
      "jbkjr";
    applyStyle(initial, Boolean(fromUrl || saved));

    document.querySelectorAll("[data-style-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        applyStyle(normalizeStyle(btn.getAttribute("data-style-btn")) || "editorial", true);
      });
    });
  }

  // =========================================================================
  // Boot
  // =========================================================================

  function boot() {
    initTheme();
    initStyle();
    initLens();
    initHighlighting();
    initTabs();
    initMemoryDemo();
    initHandlerDemo();
    initBenchCharts();
    initCopyButtons();
    initMobileNav();
  }

  if (typeof window !== "undefined") {
    window.KerSite = {
      version: "1.2.0",
      setLens: (l) => applyLens(normalizeLens(l) || "simple", true, true),
      setTheme: (t) => applyTheme(t, true),
      setStyle: (s) => applyStyle(normalizeStyle(s) || "editorial", true),
      highlightKer,
      renderBenchChart: renderBenchDataset,
      datasets: BENCH_DATASETS,
    };

    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", boot);
    } else {
      boot();
    }
  }
})();
