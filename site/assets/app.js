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
 */

(function () {
  "use strict";

  const STORAGE_LENS = "ker-site-lens";
  const STORAGE_THEME = "ker-site-theme";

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

  function applyLens(lens, animate) {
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
  }

  function initLens() {
    const initial =
      readUrlLens() ||
      normalizeLens(safeGet(STORAGE_LENS)) ||
      normalizeLens(document.documentElement.getAttribute("data-lens")) ||
      "simple";
    applyLens(initial, false);

    document.querySelectorAll("[data-lens-btn]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const next = normalizeLens(btn.getAttribute("data-lens-btn")) || "simple";
        applyLens(next, true);
        try {
          const url = new URL(window.location.href);
          if (url.protocol === "http:" || url.protocol === "https:") {
            url.searchParams.set("lens", next === "deep" ? "fp" : "simple");
            window.history.replaceState(null, "", url.toString());
          }
        } catch (_) {
          // Ignore on file://
        }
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
    "total", "state", "law", "derive", "spec", "invariant", "pkg",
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
        while (j < n && (src[j] === " " || src[j] === "\t" || src[j] === "\r" || src[j] === "\n")) {
          if (src[j] === "\n") afterBang = false;
          j += 1;
        }
        if (c === "\n") afterBang = false;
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
        afterBang = false;
        continue;
      }

      // Attributes (`@fbip`, `@kernel`, `@exact`, `@tco`, `@unlawful`) vs matrix `@`
      if (c === "@" && i + 1 < n && isAlpha(src[i + 1])) {
        let j = i + 1;
        while (j < n && isAlnum(src[j])) j += 1;
        out.push('<span class="tok-attr">' + escapeHtml(src.slice(i, j)) + "</span>");
        i = j;
        prevEndsValue = false;
        afterBang = false;
        continue;
      }

      // Typed holes `?name` vs postfix `?`
      if (c === "?") {
        if (!prevEndsValue && i + 1 < n && isLower(src[i + 1])) {
          let j = i + 1;
          while (j < n && isAlnum(src[j])) j += 1;
          out.push('<span class="tok-hole">' + escapeHtml(src.slice(i, j)) + "</span>");
          i = j;
          prevEndsValue = true;
        } else {
          out.push('<span class="tok-op">?</span>');
          i += 1;
          prevEndsValue = true;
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
        afterBang = false;
        continue;
      }

      // Identifiers, keywords, types, effects
      if (isAlpha(c)) {
        let j = i + 1;
        while (j < n && isAlnum(src[j])) j += 1;
        const word = src.slice(i, j);
        const nextNonWs = src.slice(j).match(/^\s*(.)/)?.[1] || "";

        if (KER_EFF_KW.has(word)) {
          out.push('<span class="tok-eff">' + escapeHtml(word) + "</span>");
          prevEndsValue = false;
        } else if (KER_HARD_KW.has(word) || KER_CTX_KW.has(word)) {
          out.push('<span class="tok-kw">' + escapeHtml(word) + "</span>");
          prevEndsValue = false;
        } else if (KER_BOOL.has(word)) {
          out.push('<span class="tok-num">' + escapeHtml(word) + "</span>");
          prevEndsValue = true;
        } else if (isUpper(word[0])) {
          const cls = afterBang || inEffectRow > 0 ? "tok-eff" : "tok-ty";
          out.push('<span class="' + cls + '">' + escapeHtml(word) + "</span>");
          prevEndsValue = true;
        } else if (src[j] === "(") {
          out.push('<span class="tok-fn">' + escapeHtml(word) + "</span>");
          prevEndsValue = true;
        } else if (nextNonWs === "(" && src[j] === ":") {
          out.push(escapeHtml(word));
          prevEndsValue = true;
        } else {
          out.push(escapeHtml(word));
          prevEndsValue = true;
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
        afterBang = false;
        continue;
      }

      // Single-char punctuation & operators
      if (c === "!") {
        out.push('<span class="tok-eff">!</span>');
        afterBang = true;
        prevEndsValue = false;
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
        i += 1;
        continue;
      }

      if (c === "}") {
        if (inEffectRow > 0) inEffectRow -= 1;
        out.push('<span class="tok-punct">}</span>');
        prevEndsValue = false;
        i += 1;
        continue;
      }

      if ("()[].,;:".includes(c)) {
        out.push('<span class="tok-punct">' + escapeHtml(c) + "</span>");
        prevEndsValue = c === ")" || c === "]";
        if (c === "," || c === ")" || c === ";") afterBang = false;
        i += 1;
        continue;
      }

      if ("+-*/=<>|@%".includes(c)) {
        out.push('<span class="tok-op">' + escapeHtml(c) + "</span>");
        prevEndsValue = false;
        afterBang = false;
        i += 1;
        continue;
      }

      out.push(escapeHtml(c));
      prevEndsValue = false;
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

  function initTabs() {
    document.querySelectorAll("[data-tabs]").forEach((container) => {
      // Scope buttons and panels strictly to THIS container (supporting nested tabs!)
      const buttons = Array.from(container.querySelectorAll("[data-tab]")).filter(
        (el) => el.closest("[data-tabs]") === container
      );
      const panels = Array.from(container.querySelectorAll("[data-tab-panel]")).filter(
        (el) => el.closest("[data-tabs]") === container
      );
      if (!buttons.length || !panels.length) return;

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

  const MEMORY_STEPS = [
    {
      label: "1. let a = [10, 20, 30]",
      stmt: "let a = [10, 20, 30]",
      note: "One heap allocation in both languages. `a` is the sole owner (`rc = 1`).",
      pyVars: [{ name: "a", ptr: "0x7f1a" }],
      pyCells: [{ addr: "0x7f1a", vals: [10, 20, 30], badge: "mutable list", state: "", changed: [] }],
      pyVerdict: { cls: "", text: "Fresh mutable list allocated at 0x7f1a." },
      kerVars: [{ name: "a", ptr: "0x40a0" }],
      kerCells: [{ addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [10, 20, 30], badge: "unique owner", state: "", changed: [] }],
      kerVerdict: { cls: "is-ok", text: "Immutable array allocated at 0x40a0 with refcount rc=1." },
      stats: { allocs: 1, cows: 0, reuses: 0, aVal: "[10, 20, 30]" },
    },
    {
      label: "2. var b = a",
      stmt: "var b = a",
      note: "Zero copy on binding in both languages. Ker shares the pointer and bumps `rc` to 2.",
      pyVars: [
        { name: "a", ptr: "0x7f1a" },
        { name: "b", ptr: "0x7f1a" },
      ],
      pyCells: [{ addr: "0x7f1a", vals: [10, 20, 30], badge: "aliased (2 refs)", state: "", changed: [] }],
      pyVerdict: { cls: "", text: "`a` and `b` point to the exact same mutable list object." },
      kerVars: [
        { name: "a", ptr: "0x40a0" },
        { name: "b", ptr: "0x40a0" },
      ],
      kerCells: [{ addr: "0x40a0", rc: 2, rcCls: "rc-shared", vals: [10, 20, 30], badge: "O(1) pointer share", state: "", changed: [] }],
      kerVerdict: { cls: "is-ok", text: "O(1) snapshot: zero bytes copied; Perceus increments rc -> 2." },
      stats: { allocs: 1, cows: 0, reuses: 0, aVal: "[10, 20, 30]" },
    },
    {
      label: "3. b[0] = 99",
      stmt: "b[0] = 99",
      note: "Divergence! Python mutates through the alias. Ker sees `rc == 2` and copies once (COW).",
      pyVars: [
        { name: "a", ptr: "0x7f1a" },
        { name: "b", ptr: "0x7f1a" },
      ],
      pyCells: [{ addr: "0x7f1a", vals: [99, 20, 30], badge: "mutated via alias!", state: "is-mutated", changed: [0], isBug: true }],
      pyVerdict: { cls: "is-warn", text: "Aliasing bug: `a` silently mutated to [99, 20, 30] even though only `b` was written." },
      kerVars: [
        { name: "a", ptr: "0x40a0" },
        { name: "b", ptr: "0x40e8" },
      ],
      kerCells: [
        { addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [10, 20, 30], badge: "untouched (rc -> 1)", state: "", changed: [] },
        { addr: "0x40e8", rc: 1, rcCls: "rc-unique", vals: [99, 20, 30], badge: "COW copy (was rc=2)", state: "is-copied", changed: [0] },
      ],
      kerVerdict: { cls: "is-ok", text: "Copy-on-write fires once because `a` still needs [10, 20, 30]. Both arrays are now rc=1." },
      stats: { allocs: 2, cows: 1, reuses: 0, aVal: "[10, 20, 30]" },
    },
    {
      label: "4. b[1] = 88",
      stmt: "b[1] = 88",
      note: "Now `b` is uniquely owned (`rc == 1`): Perceus updates 0x40e8 in place with 0 allocations!",
      pyVars: [
        { name: "a", ptr: "0x7f1a" },
        { name: "b", ptr: "0x7f1a" },
      ],
      pyCells: [{ addr: "0x7f1a", vals: [99, 88, 30], badge: "both mutated", state: "is-mutated", changed: [0, 1], isBug: true }],
      pyVerdict: { cls: "is-warn", text: "`a` is now [99, 88, 30]. Defensive `.copy()` was required everywhere." },
      kerVars: [
        { name: "a", ptr: "0x40a0" },
        { name: "b", ptr: "0x40e8" },
      ],
      kerCells: [
        { addr: "0x40a0", rc: 1, rcCls: "rc-unique", vals: [10, 20, 30], badge: "still untouched", state: "", changed: [] },
        { addr: "0x40e8", rc: 1, rcCls: "rc-unique", vals: [99, 88, 30], badge: "IN-PLACE REUSE (0 allocs)", state: "is-reused", changed: [1] },
      ],
      kerVerdict: { cls: "is-ok", text: "rc == 1 -> mutated in place at 0x40e8 with zero heap allocations. Value semantics at C speed." },
      stats: { allocs: 2, cows: 1, reuses: 1, aVal: "[10, 20, 30]" },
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

  function initMemoryDemo() {
    document.querySelectorAll("[data-memory-demo]").forEach((root) => {
      let stepIdx = 0;
      let timer = null;

      function stopPlay() {
        if (timer !== null) {
          window.clearInterval(timer);
          timer = null;
        }
        const playBtn = root.querySelector("[data-mem-play]");
        if (playBtn) {
          playBtn.textContent = "Play";
          playBtn.setAttribute("aria-pressed", "false");
        }
      }

      function render() {
        const s = MEMORY_STEPS[stepIdx];
        const stepsHtml = MEMORY_STEPS.map(
          (st, idx) =>
            '<button type="button" class="viz-step-btn' +
            (idx === stepIdx ? " is-active" : "") +
            '" data-mem-step="' +
            idx +
            '" aria-pressed="' +
            (idx === stepIdx ? "true" : "false") +
            '">' +
            escapeHtml(st.label) +
            "</button>"
        ).join("");

        const pyVarsHtml = s.pyVars
          .map(
            (v) =>
              '<span class="mem-var"><span class="mem-var-name">' +
              v.name +
              '</span><span class="mem-var-ptr">-&gt; ' +
              v.ptr +
              "</span></span>"
          )
          .join("");
        const kerVarsHtml = s.kerVars
          .map(
            (v) =>
              '<span class="mem-var"><span class="mem-var-name">' +
              v.name +
              '</span><span class="mem-var-ptr">-&gt; ' +
              v.ptr +
              "</span></span>"
          )
          .join("");

        root.innerHTML =
          '<div class="viz-shell">' +
          '<div class="viz-toolbar">' +
          '<div class="viz-steps" role="group" aria-label="Execution steps">' +
          stepsHtml +
          "</div>" +
          '<div class="viz-actions">' +
          '<button type="button" class="btn btn-primary btn-sm" data-mem-play aria-pressed="' +
          (timer !== null ? "true" : "false") +
          '">' +
          (timer !== null ? "Pause" : "Play") +
          "</button>" +
          '<button type="button" class="btn btn-secondary btn-sm" data-mem-reset>Reset</button>' +
          "</div>" +
          "</div>" +
          '<div class="mem-stmt-bar">' +
          "<span>" +
          highlightKer(s.stmt) +
          "</span>" +
          '<span class="mem-stmt-note">' +
          escapeHtml(s.note) +
          "</span>" +
          "</div>" +
          '<div class="mem-grid">' +
          '<div class="mem-panel is-alias">' +
          '<div class="mem-panel-head"><span class="mem-panel-title">Python / JavaScript</span><span class="pill pill-warn">Shared Mutable Ref</span></div>' +
          '<div class="mem-bindings">' +
          pyVarsHtml +
          "</div>" +
          '<div class="mem-heap-list">' +
          s.pyCells.map((c) => renderHeapCell(c, false)).join("") +
          "</div>" +
          '<div class="mem-verdict ' +
          s.pyVerdict.cls +
          '">' +
          escapeHtml(s.pyVerdict.text) +
          "</div>" +
          "</div>" +
          '<div class="mem-panel is-perceus">' +
          '<div class="mem-panel-head"><span class="mem-panel-title">Ker (Perceus RC)</span><span class="pill pill-ok">Value Semantics + FBIP</span></div>' +
          '<div class="mem-bindings">' +
          kerVarsHtml +
          "</div>" +
          '<div class="mem-heap-list">' +
          s.kerCells.map((c) => renderHeapCell(c, true)).join("") +
          "</div>" +
          '<div class="mem-verdict ' +
          s.kerVerdict.cls +
          '">' +
          escapeHtml(s.kerVerdict.text) +
          "</div>" +
          "</div>" +
          "</div>" +
          '<div class="mem-counters">' +
          "<span>Ker heap allocs: <strong>" +
          s.stats.allocs +
          "</strong></span>" +
          "<span>COW copies: <strong>" +
          s.stats.cows +
          "</strong></span>" +
          "<span>In-place reuses: <strong>" +
          s.stats.reuses +
          "</strong></span>" +
          "<span>Snapshot <code>a</code>: <strong>" +
          s.stats.aVal +
          "</strong></span>" +
          "</div>" +
          "</div>";

        root.querySelectorAll("[data-mem-step]").forEach((btn) => {
          btn.addEventListener("click", () => {
            stopPlay();
            stepIdx = Number(btn.getAttribute("data-mem-step")) || 0;
            render();
          });
        });

        const playBtn = root.querySelector("[data-mem-play]");
        if (playBtn) {
          playBtn.addEventListener("click", () => {
            if (timer !== null) {
              stopPlay();
              return;
            }
            if (stepIdx === MEMORY_STEPS.length - 1) stepIdx = 0;
            timer = window.setInterval(() => {
              if (stepIdx < MEMORY_STEPS.length - 1) {
                stepIdx += 1;
                render();
              } else {
                stopPlay();
              }
            }, 1500);
            render();
          });
        }

        const resetBtn = root.querySelector("[data-mem-reset]");
        if (resetBtn) {
          resetBtn.addEventListener("click", () => {
            stopPlay();
            stepIdx = 0;
            render();
          });
        }
      }

      render();
    });
  }

  // =========================================================================
  // 6. Interactive Handler-Order Transaction Simulator
  // =========================================================================

  function initHandlerDemo() {
    document.querySelectorAll("[data-handler-demo]").forEach((root) => {
      let mode = "atomic"; // "atomic" | "leaky"
      let amount = 140; // 140 (overdraft) | 60 (valid)

      function render() {
        const isAtomic = mode === "atomic";
        const isOverdraft = amount > 100;
        const aliceAfterWrite = 100 - amount;
        const bobAfterWrite = amount;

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
            { cls: "is-ok", text: "Unwinds straight past inner in_memory to outer refusable: tentative state dies automatically. Atomic rollback!" },
          ];
          resultVal = 'Err("overdraft: alice")';
          bankVal = "rolled back (alice = 100, bob = 0)";
          outcomeCls = "is-ok";
        } else {
          steps = [
            { cls: "", text: 'save("alice", -40) writes directly into outer in_memory state.' },
            { cls: "", text: 'save("bob", 140) writes directly into outer in_memory state.' },
            { cls: "is-abort", text: 'load("alice") is -40 < 0 -> inner refusable catches fail() and returns Err("overdraft: alice").' },
            { cls: "is-abort", text: "Outer in_memory never unwound! Partial writes leak out: alice = -40, bob = 140." },
          ];
          resultVal = '(Err("overdraft: alice"), bank)';
          bankVal = "LEAKED: alice = -40, bob = 140";
          outcomeCls = "is-warn";
        }

        const mtlNote = isAtomic
          ? "Equivalent to Haskell <code>runExcept (runStateT transfer bank)</code> -> <code>Either String ((), Bank)</code>, chosen at the call site without monad transformers or <code>lift</code>."
          : "Equivalent to Haskell <code>runState (runExceptT transfer) bank</code> -> <code>(Either String (), Bank)</code>: state persists across failure because <code>Store</code> sits outside <code>Fail</code>.";

        root.innerHTML =
          '<div class="viz-shell">' +
          '<div class="viz-toolbar">' +
          '<div class="viz-steps" role="group" aria-label="Handler nesting order">' +
          '<button type="button" class="viz-step-btn' +
          (isAtomic ? " is-active" : "") +
          '" data-h-mode="atomic" aria-pressed="' +
          (isAtomic ? "true" : "false") +
          '">Fail outer -&gt; Store inner (atomic)</button>' +
          '<button type="button" class="viz-step-btn' +
          (!isAtomic ? " is-active" : "") +
          '" data-h-mode="leaky" aria-pressed="' +
          (!isAtomic ? "true" : "false") +
          '">Store outer -&gt; Fail inner (leaky)</button>' +
          "</div>" +
          '<div class="viz-actions" role="group" aria-label="Transfer amount">' +
          '<button type="button" class="viz-step-btn' +
          (amount === 140 ? " is-active" : "") +
          '" data-h-amt="140" aria-pressed="' +
          (amount === 140 ? "true" : "false") +
          '">Transfer 140 (overdraft)</button>' +
          '<button type="button" class="viz-step-btn' +
          (amount === 60 ? " is-active" : "") +
          '" data-h-amt="60" aria-pressed="' +
          (amount === 60 ? "true" : "false") +
          '">Transfer 60 (ok)</button>' +
          "</div>" +
          "</div>" +
          '<div class="handler-grid">' +
          "<div>" +
          '<div class="outcome-label" style="margin-bottom:.6rem">Active Handler Stack (same <code>transfer</code> function!)</div>' +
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
          "</div>" +
          "</div>" +
          "</div>";

        root.querySelectorAll("[data-h-mode]").forEach((btn) => {
          btn.addEventListener("click", () => {
            mode = btn.getAttribute("data-h-mode") || "atomic";
            render();
          });
        });
        root.querySelectorAll("[data-h-amt]").forEach((btn) => {
          btn.addEventListener("click", () => {
            amount = Number(btn.getAttribute("data-h-amt")) || 140;
            render();
          });
        });
      }

      render();
    });
  }

  // =========================================================================
  // 7. Interactive SVG Benchmark Chart Renderer (exact BENCHMARKS.md figures)
  // =========================================================================

  const BENCH_DATASETS = {
    gpu: {
      title: "Apple M5 Max Metal GPU vs. CPU Accelerate & NumPy",
      subtitle: "Verified SHA-256-pinned libker_metal.dylib (dlopen), live_bytes=0, device_live_bytes=0",
      charts: [
        {
          title: "4096 × 4096 F32 Matrix Multiply Throughput",
          unit: "TF/s (higher is better)",
          maxVal: 15.0,
          bars: [
            { label: "Ker Metal GPU (Resident)", value: 13.95, display: "13.95 TF/s  (9.85 ms · 5.38× vs CPU)", kind: "ker" },
            { label: "Ker CPU Accelerate", value: 2.59, display: "2.59 TF/s  (53.00 ms)", kind: "ker-alt" },
            { label: "NumPy 2.5.5 (Accelerate)", value: 1.34, display: "1.34 TF/s  (102.9 ms)", kind: "other" },
          ],
        },
        {
          title: "20-Step Resident MLP Training (B=256, D=1024, F32 ad::value_and_grad)",
          unit: "Total ms (lower is better · 55.79× GPU speedup)",
          maxVal: 820,
          bars: [
            { label: "Ker Metal GPU (88 donations)", value: 14.0, display: "14.0 ms  (0.70 ms/step · 55.79×)", kind: "ker" },
            { label: "Ker CPU Accelerate", value: 781.0, display: "781.0 ms  (39.05 ms/step)", kind: "other" },
          ],
        },
      ],
      honestNote:
        "Honest tradeoffs: Apple Silicon Metal has no native F64, so Ker rejects F64 cleanly on Metal with DtypeUnsupported (live_bytes=0). On small 512×512 matrices, end-to-end Metal dispatch (0.800 ms) is slower than CPU AMX/BLAS (0.167 ms); resident batches win cleanly (0.039 ms, 6.82 TF/s).",
    },
    effects: {
      title: "Algebraic Effects & Perceus FBIP Reuse",
      subtitle: "Direct-call compilation for tail-resumptive handlers (continuation_allocs=0) & compile-time @fbip(0)",
      charts: [
        {
          title: "Tail-Resumptive State Effect Loop (1,000,000 steps)",
          unit: "ms (lower is better)",
          maxVal: 40,
          bars: [
            { label: "C (-O2 baseline)", value: 0.872, display: "0.872 ms", kind: "other" },
            { label: "Ker Native (Tail effect)", value: 2.0, display: "2.000 ms  (continuation_allocs=0)", kind: "ker" },
            { label: "Python 3.15", value: 36.03, display: "36.03 ms  (18× slower than Ker)", kind: "muted" },
          ],
        },
        {
          title: "Per-Operation Handler Dispatch Cost (Native)",
          unit: "ns/op (lower is better · cost scales transparently with handler shape)",
          maxVal: 1050,
          bars: [
            { label: "Once (ctl) depth 1", value: 11.0, display: "11.0 ns/op  (continuation_allocs=0)", kind: "ker" },
            { label: "Once (ctl) depth 32", value: 40.0, display: "40.0 ns/op  (continuation_allocs=0)", kind: "ker" },
            { label: "Many (multi) depth 1", value: 70.0, display: "70.0 ns/op  (heap continuation)", kind: "ker-alt" },
            { label: "Many (multi) depth 32", value: 966.7, display: "966.7 ns/op  (deep multi-shot capture)", kind: "cow" },
          ],
        },
      ],
      honestNote:
        "Honest worst-case: @fbip(0) list reverse (100,000 cells) runs in <1 ms with adt_allocs=0, adt_reuses=100,000 when unique, vs 2.000 ms (adt_allocs=100,000) when aliased. Red-Black Tree FBIP (50,000 inserts) takes 28.00 ms unique (35.00 ms keeping every snapshot) vs Rust mutable BTreeSet at 3.125 ms.",
    },
    multicore: {
      title: "Deterministic Multi-Core par_map Scaling",
      subtitle: "N = 2,048 items × 25,000 iters on Apple M5 Max (18 logical cores) — pure functions only, order-preserving",
      charts: [
        {
          title: "Ker par_map Wall Time Across Thread Counts",
          unit: "ms (lower is better · up to 15.91× end-to-end on 18 cores)",
          maxVal: 190,
          bars: [
            { label: "1 thread (baseline)", value: 176.0, display: "176.00 ms  (1.00×)", kind: "muted" },
            { label: "2 threads", value: 89.0, display: "89.00 ms  (1.98×)", kind: "ker-alt" },
            { label: "4 threads", value: 47.0, display: "47.00 ms  (3.74×)", kind: "ker-alt" },
            { label: "8 threads", value: 24.0, display: "24.00 ms  (7.33× · Rust 8T: 20.09 ms)", kind: "ker" },
            { label: "18 cores (end-to-end)", value: 11.0, display: "11.00 ms  (15.91× vs sequential map)", kind: "ker" },
          ],
        },
      ],
      honestNote:
        "Honest note: Rust std::thread::scope starts from a lower 1-thread baseline (147.78 ms vs Ker's 176.00 ms) and scales almost identically (7.35× at 8 threads vs Ker's 7.33×). Ker guarantees identical input-ordered outputs across all thread counts because callbacks are statically pure and Send.",
    },
    collections: {
      title: "Persistent Value-Semantics Collections vs. Mutable C, Rust & Python",
      subtitle: "N = 1,000,000 items · Ker preserves immutable snapshots via wide-paged COW and SipHash-1-3",
      charts: [
        {
          title: "Array::sort (N = 1,000,000 random Ints)",
          unit: "ms (lower is better · striped bar = aliased COW worst-case)",
          maxVal: 190,
          bars: [
            { label: "Rust slice::sort (mutable)", value: 10.45, display: "10.45 ms", kind: "other" },
            { label: "C Stable Merge (mutable)", value: 34.67, display: "34.67 ms", kind: "other" },
            { label: "Ker Aliased (COW snapshot)", value: 54.0, display: "54.00 ms  (snapshot preserved)", kind: "cow" },
            { label: "Ker Unique (in-place)", value: 55.0, display: "55.00 ms  (Timsort)", kind: "ker" },
            { label: "C qsort (mutable)", value: 60.03, display: "60.03 ms", kind: "muted" },
            { label: "Python sorted", value: 176.04, display: "176.04 ms", kind: "muted" },
          ],
        },
        {
          title: "Dict[Int, Int] Adversarial Insert (N = 1,000,000 keys i << 32)",
          unit: "ms (lower is better · SipHash-1-3 resilience + O(1) snapshots)",
          maxVal: 345,
          bars: [
            { label: "Rust HashMap (unordered)", value: 31.94, display: "31.94 ms", kind: "other" },
            { label: "Ker Dict (ordered + COW)", value: 49.0, display: "49.00 ms  (0.45 µs/op shared overwrite)", kind: "ker" },
            { label: "Python dict", value: 321.55, display: "321.55 ms", kind: "muted" },
          ],
        },
      ],
      honestNote:
        "Honest tradeoffs: Rust's mutable slice::sort and SwissTable HashMap lead on raw in-place throughput because they do not maintain persistent snapshots or insertion order. Similarly, on simple non-backtracking regex scans, C-backed Python re (0.723 ms) beats pure-Ker Thompson NFA std::regex (59.00 ms), whereas on ReDoS (a+)+b at a^50,000c, Ker finishes linearly in 69.00 ms while Python times out (>3000 ms).",
    },
  };

  function buildBenchSvg(chart, uid) {
    const labelW = 205;
    const barAreaW = 285;
    const rightTextW = 230;
    const width = labelW + barAreaW + rightTextW;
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

  function renderBenchDataset(root, key) {
    const ds = BENCH_DATASETS[key] || BENCH_DATASETS.gpu;
    const uidBase = key + "-" + Math.floor(Math.random() * 10000);

    const tabsHtml = [
      ["gpu", "Metal GPU & AD"],
      ["effects", "Effects & FBIP"],
      ["multicore", "Multi-Core par_map"],
      ["collections", "Collections & Regex"],
    ]
      .map(
        ([k, label]) =>
          '<button type="button" class="viz-step-btn' +
          (k === key ? " is-active" : "") +
          '" data-bench-key="' +
          k +
          '" aria-pressed="' +
          (k === key ? "true" : "false") +
          '">' +
          label +
          "</button>"
      )
      .join("");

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
          "</div>"
      )
      .join("");

    root.innerHTML =
      '<div class="bench-panel">' +
      '<div class="viz-toolbar">' +
      '<div class="viz-steps" role="group" aria-label="Benchmark category">' +
      tabsHtml +
      "</div>" +
      '<span class="pill pill-mono">Apple M5 Max · 64 GiB · median of 5</span>' +
      "</div>" +
      '<div class="bench-chart-body">' +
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
      "</div>" +
      "</div>" +
      "</div>";

    root.querySelectorAll("[data-bench-key]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextKey = btn.getAttribute("data-bench-key") || "gpu";
        renderBenchDataset(root, nextKey);
      });
    });
  }

  function initBenchCharts() {
    document.querySelectorAll("[data-bench-charts]").forEach((root) => {
      const initial = root.getAttribute("data-bench-default") || "gpu";
      renderBenchDataset(root, initial);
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
      try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.top = "-9999px";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        resolve();
      } catch (err) {
        reject(err);
      }
    });
  }

  function initCopyButtons() {
    document.querySelectorAll("[data-copy], [data-copy-code]").forEach((btn) => {
      btn.addEventListener("click", () => {
        let text = btn.getAttribute("data-copy");
        if (!text) {
          const targetSel = btn.getAttribute("data-copy-code");
          let codeEl = null;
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
        }
        if (!text) return;

        const original = btn.textContent;
        copyText(text.trimEnd() + "\n").then(() => {
          btn.classList.add("is-copied");
          btn.textContent = "Copied";
          window.setTimeout(() => {
            btn.classList.remove("is-copied");
            btn.textContent = original;
          }, 1600);
        });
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
  }

  // =========================================================================
  // Boot
  // =========================================================================

  function boot() {
    initTheme();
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
      setLens: (l) => applyLens(normalizeLens(l) || "simple", true),
      setTheme: (t) => applyTheme(t, true),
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
