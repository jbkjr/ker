// Static checks on grammar.js and the Zed queries, without the tree-sitter
// CLI: the grammar is evaluated against a stand-in for tree-sitter's DSL,
// every rule it references exists, its patterns use only regex features
// tree-sitter supports, and every node type, literal and field the queries
// in editors/zed/languages/ker name is one the grammar defines.
// Run with `node --test editors/tree-sitter-ker/test/grammar_check.mjs`.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const dir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const queries = path.resolve(dir, "../zed/languages/ker");
const repo = path.resolve(dir, "../..");

function loadGrammar() {
  const literals = new Set();
  const fields = new Set();
  const aliases = new Set();
  const refs = new Set();
  const patterns = [];
  const visit = (x) => {
    if (typeof x === "string") literals.add(x);
    else if (x instanceof RegExp) patterns.push(x);
    else if (x === undefined) throw new Error("undefined grammar member");
    return x;
  };
  const many = (...xs) => ({ members: xs.map(visit) });
  const one = (a, b) => ({ content: visit(b === undefined ? a : b) });
  const dsl = {
    seq: many,
    choice: many,
    optional: (x) => ({ content: visit(x) }),
    repeat: (x) => ({ content: visit(x) }),
    repeat1: (x) => ({ content: visit(x) }),
    field: (name, x) => {
      fields.add(name);
      return { content: visit(x) };
    },
    alias: (x, name) => {
      if (typeof name === "string") literals.add(name);
      else aliases.add(name.name);
      return { content: visit(x) };
    },
    token: Object.assign((x) => ({ content: visit(x) }), { immediate: (x) => ({ content: visit(x) }) }),
    prec: Object.assign(one, { left: one, right: one, dynamic: one }),
    blank: () => ({}),
    grammar: (g) => g,
  };
  const module = { exports: {} };
  vm.runInNewContext(fs.readFileSync(path.join(dir, "grammar.js"), "utf8"), { ...dsl, module, exports: module.exports });
  const g = module.exports;
  const $ = new Proxy({}, { get: (_, name) => (refs.add(name), { symbol: name }) });
  for (const [name, rule] of Object.entries(g.rules)) visit(rule($)), void name;
  g.extras($).forEach(visit);
  g.word($);
  const rules = new Set(Object.keys(g.rules));
  const named = new Set([...rules].filter((r) => !r.startsWith("_")).concat([...aliases]));
  return { g, rules, named, literals, fields, refs, patterns };
}

/** Node types, literals and fields a query file names (predicates aside). */
function queryNames(text) {
  // Drop `; comments` (outside strings), then predicates.
  let code = "";
  for (let i = 0, inString = false; i < text.length; i++) {
    const c = text[i];
    if (inString) {
      code += c;
      if (c === "\\") code += text[++i];
      else if (c === '"') inString = false;
    } else if (c === ";") {
      while (i < text.length && text[i] !== "\n") i++;
      code += "\n";
    } else {
      inString = c === '"';
      code += c;
    }
  }
  code = code.replace(/\(#[^()]*\)/g, "");
  const strings = [...code.matchAll(/"((?:[^"\\]|\\.)*)"/g)].map((m) => m[1].replace(/\\(.)/g, "$1"));
  const bare = code.replace(/"((?:[^"\\]|\\.)*)"/g, '""');
  const nodes = [...bare.matchAll(/\(\s*([A-Za-z_][A-Za-z0-9_]*)/g)].map((m) => m[1]);
  const fields = [...bare.matchAll(/([A-Za-z_][A-Za-z0-9_]*):/g)].map((m) => m[1]);
  return { strings, nodes, fields };
}

test("grammar.js evaluates and references only defined rules", () => {
  const { g, rules, refs, patterns } = loadGrammar();
  assert.equal(g.name, "ker");
  for (const r of refs) assert.ok(rules.has(r), `$.${r} is not a rule`);
  for (const p of patterns) {
    assert.doesNotThrow(() => new RegExp(p.source), p.source);
    assert.ok(!/\(\?[=!<]/.test(p.source), `tree-sitter has no lookaround: ${p.source}`);
  }
});

// A10: the raw-string token, under tree-sitter's longest-match lexing (the
// longest prefix any of its patterns matches in full), is exactly the
// literal the Ker lexer reads, so none of these leaves an ERROR node.
test("raw strings end at their first closing delimiter, and only there", () => {
  const { g } = loadGrammar();
  const pats = [];
  const collect = (x) => {
    // The grammar runs in its own realm: its RegExps are not `instanceof RegExp` here.
    if (Object.prototype.toString.call(x) === "[object RegExp]") pats.push(new RegExp(`^(${x.source})$`));
    else if (x && typeof x === "object") for (const v of Object.values(x)) [].concat(v).forEach(collect);
  };
  collect(g.rules.raw_string({}));
  assert.equal(pats.length, 3);
  const token = (s) => {
    for (let n = s.length; n > 0; n--) if (pats.some((p) => p.test(s.slice(0, n)))) return s.slice(0, n);
    return null;
  };
  const whole = ['r"a"', 'r""', 'r#"a""#', 'r#""#', 'r#"a"b"#', 'r#"a"""#', 'r#"say "hi"!"#', 'r#"a\n"b"#', 'r##"a"#b"##', 'r##""##', 'r##"a"#"##', 'r##"""##', 'r##"x"#"#y"##'];
  for (const s of whole) assert.equal(token(s), s, JSON.stringify(s));
  // Followed by more text: the token stops at the first delimiter.
  for (const [s, t] of [['r#"a"#b"#', 'r#"a"#'], ['r#"a""#"#', 'r#"a""#'], ['r##"x"##"##', 'r##"x"##'], ['r"a"b"', 'r"a"']]) assert.equal(token(s), t, JSON.stringify(s));
  // Unterminated: no raw-string token at all.
  for (const s of ['r#"a"', 'r##"a"#', 'r#"a']) assert.equal(token(s), null, JSON.stringify(s));
});

test("the Zed queries name only nodes, literals and fields of the grammar", () => {
  const { named, literals, fields } = loadGrammar();
  for (const file of ["highlights.scm", "brackets.scm", "outline.scm", "indents.scm"]) {
    const q = queryNames(fs.readFileSync(path.join(queries, file), "utf8"));
    assert.ok(q.strings.length > 0 && (file === "brackets.scm" || q.nodes.length > 0), `${file}: nothing found to check`);
    for (const n of q.nodes) assert.ok(named.has(n) || n === "_" || n === "ERROR", `${file}: (${n}) is not a node type`);
    for (const s of q.strings) assert.ok(literals.has(s), `${file}: "${s}" is not a token of the grammar`);
    for (const f of q.fields) assert.ok(fields.has(f), `${file}: ${f}: is not a field`);
  }
});

test("every lexer keyword is a token or a contextual keyword", () => {
  const { literals } = loadGrammar();
  const lexer = fs.readFileSync(path.join(repo, "src/lexer.rs"), "utf8");
  const table = lexer.slice(lexer.indexOf("pub fn from_str"), lexer.indexOf("_ => return None"));
  const hard = [...table.matchAll(/^\s*"([a-z_]+)" =>/gm)].map((m) => m[1]);
  assert.ok(hard.includes("extern") && hard.length > 30);
  for (const k of [...hard, "true", "false"]) assert.ok(literals.has(k), `grammar.js misses the keyword ${k}`);
  const src = fs.readFileSync(path.join(dir, "grammar.js"), "utf8");
  const ctx = /CONTEXTUAL_KEYWORDS: &\[&str\] =\s*&\[([^\]]*)\]/.exec(lexer)[1].match(/"[a-z_]+"/g).map((s) => s.slice(1, -1));
  const listed = /const CONTEXTUAL_KEYWORDS = \[([^\]]*)\]/.exec(src)[1].match(/"[a-z_]+"/g).map((s) => s.slice(1, -1));
  assert.deepEqual([...listed].sort(), [...ctx, "itest"].sort());
});

test("TextMate and Zed reserve decorator highlighting for annotations", () => {
  const { repository } = JSON.parse(fs.readFileSync(path.join(repo, "editors/vscode/syntaxes/ker.tmLanguage.json"), "utf8"));
  const attributes = repository.attributes.patterns.map((p) => new RegExp(p.match));
  const arithmetic = repository.operators.patterns.find((p) => p.name === "keyword.operator.arithmetic.ker");
  assert.ok(new RegExp(arithmetic.match).test("@"));
  for (const s of ["a @ b", "a@b", "a @b", "a@ b", "a@b @ c", "a@b @c", "(a)@kernel", "xs[0]@b"]) {
    assert.ok(!attributes.some((r) => r.test(s)), s);
  }
  for (const s of ["@kernel total fn mm", "  @tco fn f", "type Event = @tag(1) Idle", "struct X { @codec n: Int }"]) {
    assert.ok(attributes.some((r) => r.exec(s)?.[1] === "@"), s);
  }
  assert.equal(attributes[1].exec("@kernel @fbip(1) @tco fn f")?.[2], "kernel");
  const highlights = fs.readFileSync(path.join(queries, "highlights.scm"), "utf8");
  assert.match(highlights, /\(attribute\) @attribute/);
  assert.match(highlights, /\(matrix_operator\)[^\]]*\] @operator/);
});
