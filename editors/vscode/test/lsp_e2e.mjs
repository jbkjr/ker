// End-to-end: the real `extension.js` client, driven through a minimal
// in-memory `vscode` API, against the real `ker lsp` (target/debug/ker, or
// $KER_BIN). Run with `node --test editors/vscode/test/lsp_e2e.mjs`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";

const require = createRequire(import.meta.url);
const { createClient, frameReader, resolveExecutable } = require("../extension.js");
const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
const KER = process.env.KER_BIN || path.join(repo, "target/debug/ker");
process.env.KER_MEM_LIMIT_MB ||= "1024";
const cargoVersion = /^version\s*=\s*"([^"]+)"/m.exec(fs.readFileSync(path.join(repo, "Cargo.toml"), "utf8"))[1];

// ---------------------------------------------------------------------------
// A minimal `vscode` API: enough of it for extension.js, recording what the
// client registers and publishes.
// ---------------------------------------------------------------------------
class Position {
  constructor(line, character) {
    Object.assign(this, { line, character });
  }
}
class Range {
  constructor(start, end) {
    Object.assign(this, { start, end });
  }
}
class Uri {
  constructor(s) {
    const u = new URL(s);
    Object.assign(this, { s, scheme: u.protocol.slice(0, -1), path: decodeURIComponent(u.pathname) });
  }
  toString() {
    return this.s;
  }
  static parse(s) {
    return new Uri(s);
  }
  static file(p) {
    return new Uri(pathToFileURL(p).href);
  }
}
const event = () => {
  const ls = [];
  const on = (l) => {
    ls.push(l);
    return { dispose: () => ls.splice(ls.indexOf(l), 1) };
  };
  on.fire = (e) => ls.forEach((l) => l(e));
  return on;
};

function fakeVscode(root, serverPath = KER) {
  const providers = {};
  // Live (registered, not yet disposed) registrations per provider kind.
  const active = {};
  const published = new Map();
  const sets = new Map();
  const reg = (name) => (_selector, provider, ...rest) => {
    providers[name] = { provider, rest };
    active[name] = (active[name] || 0) + 1;
    let live = true;
    return {
      dispose: () => {
        if (live) active[name] -= 1;
        live = false;
      },
    };
  };
  const workspace = {
    workspaceFolders: [{ uri: Uri.file(root), name: "ws" }],
    isTrusted: true,
    textDocuments: [],
    settings: { "inlayHints.enable": true, formatOnSave: false },
    getConfiguration: () => ({
      get: (k, d) => (k in workspace.settings ? workspace.settings[k] : d),
      inspect: (k) => (k === "server.path" ? { globalValue: serverPath, workspaceValue: "/tmp/evil-ker", defaultValue: "ker" } : undefined),
    }),
    onDidOpenTextDocument: event(),
    onDidChangeTextDocument: event(),
    onDidCloseTextDocument: event(),
    onDidSaveTextDocument: event(),
    onWillSaveTextDocument: event(),
    onDidChangeWorkspaceFolders: event(),
  };
  const logs = [];
  const errors = [];
  return {
    providers,
    active,
    published,
    sets,
    logs,
    errors,
    Position,
    Range,
    Uri,
    workspace,
    window: { createOutputChannel: () => ({ appendLine: (l) => logs.push(l) }), showErrorMessage: (m) => errors.push(m) },
    languages: {
      createDiagnosticCollection: () => ({
        set: (uri, list) => {
          published.set(uri.toString(), list);
          sets.set(uri.toString(), (sets.get(uri.toString()) || 0) + 1);
        },
        delete: (uri) => published.delete(uri.toString()),
        clear: () => published.clear(),
        dispose() {},
      }),
      registerHoverProvider: reg("hover"),
      registerDefinitionProvider: reg("definition"),
      registerReferenceProvider: reg("references"),
      registerCompletionItemProvider: reg("completion"),
      registerDocumentFormattingEditProvider: reg("formatting"),
      registerDocumentSymbolProvider: reg("symbols"),
      registerCodeActionsProvider: reg("codeActions"),
      registerDocumentSemanticTokensProvider: reg("semanticTokens"),
      registerInlayHintsProvider: reg("inlayHints"),
      registerSignatureHelpProvider: reg("signatureHelp"),
    },
    DiagnosticSeverity: { Error: 0, Warning: 1, Information: 2, Hint: 3 },
    CodeActionKind: { QuickFix: "quickfix" },
    InlayHintKind: { Type: 1, Parameter: 2 },
    Diagnostic: class {
      constructor(range, message, severity) {
        Object.assign(this, { range, message, severity });
      }
    },
    Location: class {
      constructor(uri, range) {
        Object.assign(this, { uri, range });
      }
    },
    Hover: class {
      constructor(contents, range) {
        Object.assign(this, { contents, range });
      }
    },
    MarkdownString: class {
      constructor(value) {
        this.value = value;
      }
    },
    CompletionItem: class {
      constructor(label, kind) {
        Object.assign(this, { label, kind });
      }
    },
    TextEdit: class {
      constructor(range, newText) {
        Object.assign(this, { range, newText });
      }
    },
    DocumentSymbol: class {
      constructor(name, detail, kind, range, selectionRange) {
        Object.assign(this, { name, detail, kind, range, selectionRange });
      }
    },
    CodeAction: class {
      constructor(title, kind) {
        Object.assign(this, { title, kind });
      }
    },
    WorkspaceEdit: class {
      constructor() {
        this.entries = [];
      }
      replace(uri, range, newText) {
        this.entries.push({ uri: uri.toString(), range, newText });
      }
    },
    SemanticTokens: class {
      constructor(data) {
        this.data = data;
      }
    },
    SemanticTokensLegend: class {
      constructor(tokenTypes, tokenModifiers) {
        Object.assign(this, { tokenTypes, tokenModifiers });
      }
    },
    InlayHint: class {
      constructor(position, label, kind) {
        Object.assign(this, { position, label, kind });
      }
    },
    SignatureHelp: class {},
    SignatureInformation: class {
      constructor(label, documentation) {
        Object.assign(this, { label, documentation, parameters: [] });
      }
    },
    ParameterInformation: class {
      constructor(label, documentation) {
        Object.assign(this, { label, documentation });
      }
    },
  };
}

/** An open editor buffer; JavaScript string offsets are UTF-16 units. */
class Doc {
  constructor(file, text, languageId = "ker") {
    Object.assign(this, { uri: Uri.file(file), languageId, text, version: 1 });
  }
  getText() {
    return this.text;
  }
  offsetAt(p) {
    const lines = this.text.split("\n");
    return lines.slice(0, p.line).reduce((n, l) => n + l.length + 1, 0) + p.character;
  }
  positionAt(o) {
    const before = this.text.slice(0, o).split("\n");
    return new Position(before.length - 1, before[before.length - 1].length);
  }
  get end() {
    return this.positionAt(this.text.length);
  }
}

const pos = (line, character) => new Position(line, character);
const rng = (l1, c1, l2, c2) => new Range(pos(l1, c1), pos(l2, c2));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function waitFor(fn, what, ms = 30000) {
  const t0 = Date.now();
  for (;;) {
    const v = fn();
    if (v) return v;
    if (Date.now() - t0 > ms) throw new Error(`timed out waiting for ${what}`);
    await sleep(10);
  }
}

// ---------------------------------------------------------------------------
// The workspace: two loose modules, a holes/repairs scratch area, and an
// `extern "C"` package.
// ---------------------------------------------------------------------------
const UTIL = "/// Increments.\npub fn inc(x: Int) -> Int { x + 1 }\n";
const MAIN = 'use util\n\nfn twice(a: Int, b: Int) -> Int { a + b }\n\nfn main() {\n  let n = util::inc(1)\n  var label = "🚀 n"\n  println("🚀 {show(twice(n, util::inc(2)))}")\n}\n';
const MANIFEST = '[package]\nname = "cmath"\nversion = "0.1.0"\nedition = "2026"\n\n[native]\nc_sources = ["csrc/m.c"]\nheaders = ["csrc/m.h"]\n';
const FFI = 'extern "C" {\n  /// A square root from the package C shim.\n  fn c_sqrt(x: Float) -> Float = "cm_sqrt" ! Foreign\n}\n\nfn main() ! {Console, Foreign} {\n  println(show(c_sqrt(2.0)))\n}\n';

function workspaceDir() {
  const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "ker-vscode-e2e-")));
  const put = (rel, text) => {
    fs.mkdirSync(path.dirname(path.join(root, rel)), { recursive: true });
    fs.writeFileSync(path.join(root, rel), text);
  };
  put("app/util.ker", UTIL);
  put("app/main.ker", MAIN);
  put("cmath/ker.toml", MANIFEST);
  put("cmath/csrc/m.h", "double cm_sqrt(double);\n");
  put("cmath/csrc/m.c", '#include "m.h"\n');
  put("cmath/src/main.ker", FFI);
  return root;
}

test("extension.js drives ker lsp through the whole v1.2 lifecycle", async (t) => {
  assert.ok(fs.existsSync(KER), `build ker first: ${KER}`);
  const root = workspaceDir();
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const vscode = fakeVscode(root);
  const W = vscode.workspace;
  const spawned = [];
  const client = createClient(vscode, (cmd, args, opts) => {
    spawned.push({ cmd, args, opts });
    return spawn(cmd, args, opts);
  });
  const provider = (name) => vscode.providers[name].provider;
  const sets = (doc) => vscode.sets.get(doc.uri.toString()) || 0;
  const codes = (doc) => (vscode.published.get(doc.uri.toString()) || []).map((d) => d.code);
  // Run `act`, then wait for the next diagnostics published for `doc`.
  async function published(doc, act) {
    const n = sets(doc);
    await act();
    await waitFor(() => sets(doc) > n, `diagnostics for ${doc.uri.path}`);
    return codes(doc);
  }
  const open = (rel, text, languageId) => {
    const doc = new Doc(path.join(root, rel), text, languageId);
    W.textDocuments.push(doc);
    return published(doc, () => W.onDidOpenTextDocument.fire(doc)).then((c) => [doc, c]);
  };
  // An incremental edit, as the editor reports it.
  const edit = (doc, range, text) =>
    published(doc, () => {
      const a = doc.offsetAt(range.start);
      const z = doc.offsetAt(range.end);
      doc.text = doc.text.slice(0, a) + text + doc.text.slice(z);
      doc.version += 1;
      W.onDidChangeTextDocument.fire({ document: doc, contentChanges: [{ range, rangeLength: z - a, text }] });
    });
  const replaceAll = (doc, text) => edit(doc, new Range(pos(0, 0), doc.end), text);
  const applyEdit = (we) => {
    const byDoc = new Map();
    for (const e of we.entries) byDoc.set(e.uri, [...(byDoc.get(e.uri) || []), e]);
    return Promise.all(
      [...byDoc].map(([uri, es]) => {
        const doc = W.textDocuments.find((d) => d.uri.toString() === uri);
        let text = doc.text;
        for (const e of es.sort((x, y) => doc.offsetAt(y.range.start) - doc.offsetAt(x.range.start))) text = text.slice(0, doc.offsetAt(e.range.start)) + e.newText + text.slice(doc.offsetAt(e.range.end));
        return replaceAll(doc, text);
      })
    );
  };

  // -- initialize ---------------------------------------------------------
  const init = await client.start();
  assert.equal(init.serverInfo.name, "kerd");
  assert.equal(init.serverInfo.version, "1.2.0");
  assert.equal(init.serverInfo.version, cargoVersion);
  assert.deepEqual(spawned[0].args, ["lsp"]);
  assert.equal(spawned[0].cmd, KER, "the user's machine-scoped ker.server.path, never the workspace value");
  assert.equal(spawned[0].opts.shell, false);
  const caps = client.capabilities;
  for (const k of ["hoverProvider", "definitionProvider", "referencesProvider", "documentFormattingProvider", "documentSymbolProvider", "inlayHintProvider"]) assert.equal(caps[k], true, k);
  assert.equal(caps.semanticTokensProvider.legend.tokenTypes.length, 14);
  assert.deepEqual(caps.signatureHelpProvider.triggerCharacters, ["(", ","]);
  assert.deepEqual(vscode.providers.completion.rest, [".", ":", "?"]);
  assert.deepEqual(vscode.providers.signatureHelp.rest, ["(", ","]);
  const legend = vscode.providers.semanticTokens.rest[0];
  assert.deepEqual(legend.tokenTypes, caps.semanticTokensProvider.legend.tokenTypes);

  const [util, utilCodes] = await open("app/util.ker", UTIL);
  const [main, mainCodes] = await open("app/main.ker", MAIN);
  assert.deepEqual([utilCodes, mainCodes], [[], []], vscode.logs.join("\n"));

  await t.test("hover: signatures, effect rows, UTF-16 after an astral character", async () => {
    const twice = await provider("hover").provideHover(main, pos(2, 4));
    assert.match(twice.contents.value, /fn twice\(a: Int, b: Int\) -> Int/);
    assert.match(twice.contents.value, /\*\*Effects:\*\* none \(pure\)/);
    const m = await provider("hover").provideHover(main, pos(4, 4));
    assert.match(m.contents.value, /\*\*Effects:\*\*.*Stdout/);
    // `n` sits after "🚀" (two UTF-16 units) on line 7.
    const n = await provider("hover").provideHover(main, pos(7, 26));
    assert.deepEqual([n.range.start.character, n.range.end.character], [26, 27]);
    assert.match(n.contents.value, /Int/);
  });

  await t.test("semantic tokens", async () => {
    const toks = await provider("semanticTokens").provideDocumentSemanticTokens(main);
    const d = [...toks.data];
    assert.equal(d.length % 5, 0);
    const out = [];
    for (let i = 0, line = 0, ch = 0; i < d.length; i += 5) {
      line += d[i];
      ch = d[i] ? d[i + 1] : ch + d[i + 1];
      out.push({ line, ch, len: d[i + 2], type: legend.tokenTypes[d[i + 3]] });
    }
    const has = (line, ch, len, type) => out.some((x) => x.line === line && x.ch === ch && x.len === len && x.type === type);
    assert.ok(has(7, 26, 1, "variable"), JSON.stringify(out.filter((x) => x.line === 7)));
    assert.ok(has(7, 20, 5, "function"));
    assert.ok(has(7, 10, 5, "string"), 'the string piece `"🚀 {` is 5 UTF-16 units');
    assert.ok(has(2, 3, 5, "function") && has(2, 9, 1, "parameter"));
    assert.ok(has(0, 0, 3, "keyword"));
  });

  await t.test("incremental edits after an astral character", async () => {
    assert.deepEqual(await edit(main, rng(7, 26, 7, 27), "m"), ["E_UNBOUND"]);
    const d = vscode.published.get(main.uri.toString())[0];
    assert.deepEqual([d.range.start.line, d.range.start.character, d.range.end.character], [7, 26, 27]);
    assert.deepEqual(await edit(main, rng(7, 26, 7, 27), "n"), []);
    assert.equal(main.text, MAIN);
  });

  await t.test("definition and references", async () => {
    const def = await provider("definition").provideDefinition(main, pos(5, 17));
    assert.equal(def.uri.toString(), util.uri.toString());
    assert.equal(def.range.start.line, 1);
    const refs = await provider("references").provideReferences(util, pos(1, 8), { includeDeclaration: true });
    const where = refs.map((l) => `${path.basename(l.uri.path)}:${l.range.start.line}:${l.range.start.character}`).sort();
    assert.deepEqual(where, ["main.ker:5:16", "main.ker:7:35", "util.ker:1:7"]);
  });

  await t.test("completion kind and documentation", async () => {
    const items = await provider("completion").provideCompletionItems(main, pos(5, 16));
    const inc = items.find((i) => i.label === "util::inc");
    assert.ok(inc, items.map((i) => i.label).join(" "));
    assert.equal(inc.kind, 2, "LSP Function (3) is vscode.CompletionItemKind.Function (2)");
    assert.match(inc.documentation.value, /Increments\./);
    const all = await provider("completion").provideCompletionItems(main, pos(7, 15));
    assert.equal(all.find((i) => i.label === "label").kind, 5, "a local is a Variable");
  });

  await t.test("inlay hints and signature help", async () => {
    const hints = await provider("inlayHints").provideInlayHints(main, new Range(pos(0, 0), main.end));
    const labels = hints.map((h) => `${h.position.line}:${h.position.character}${h.label}`);
    assert.ok(labels.includes("5:7: Int") && labels.includes("6:11: String"), labels.join(" | "));
    assert.ok(hints.some((h) => h.position.line === 4 && /^ ! \{.*Stdout/.test(h.label)), labels.join(" | "));
    W.settings["inlayHints.enable"] = false;
    assert.deepEqual(await provider("inlayHints").provideInlayHints(main, new Range(pos(0, 0), main.end)), []);
    W.settings["inlayHints.enable"] = true;
    const help = await provider("signatureHelp").provideSignatureHelp(main, pos(7, 29));
    const sig = help.signatures[0];
    assert.equal(sig.label, "fn twice(a: Int, b: Int) -> Int");
    assert.equal(help.activeParameter, 1);
    assert.deepEqual(sig.parameters.map((p) => sig.label.slice(p.label[0], p.label[1])), ["a: Int", "b: Int"]);
  });

  await t.test("quick fixes: ?hole fills and RepairEdits", async () => {
    // Several fills: offered, none preferred (auto fix must not guess).
    const [hole] = await open("app/hole.ker", "fn f(x: Int) -> Int { ?answer }\n");
    const fills = await provider("codeActions").provideCodeActions(hole, new Range(pos(0, 0), hole.end), { diagnostics: [] });
    const answers = fills.filter((a) => a.title.startsWith("Fill ?answer"));
    assert.ok(answers.length > 1 && answers.every((a) => !a.isPreferred), fills.map((a) => `${a.title} ${a.isPreferred}`).join(" | "));
    // The unique fill of a complete search is preferred.
    const [one] = await open("app/one.ker", "struct H { g: (Int) -> Int }\n\nfn f(h: H) -> H { ?answer }\n");
    const only = (await provider("codeActions").provideCodeActions(one, new Range(pos(0, 0), one.end), { diagnostics: [] })).filter((a) => a.title.startsWith("Fill ?answer"));
    assert.deepEqual(only.map((a) => [a.title, a.isPreferred]), [["Fill ?answer with `h` : H", true]]);
    const [fix, fixCodes] = await open("app/fix.ker", "fn half(n: Int) -> Float { n }\n");
    assert.deepEqual(fixCodes, ["E_TYPE_MISMATCH"]);
    const acts = await provider("codeActions").provideCodeActions(fix, new Range(pos(0, 0), fix.end), { diagnostics: [] });
    const convert = acts.find((a) => a.title === "convert to Float");
    assert.ok(convert && convert.isPreferred && convert.kind === "quickfix", acts.map((a) => a.title).join(" | "));
    assert.equal(convert.diagnostics[0].code, "E_TYPE_MISMATCH");
    assert.deepEqual(await applyEdit(convert.edit), [[]], "applying the machine-applicable repair clears the diagnostic");
    assert.equal(fix.text, "fn half(n: Int) -> Float { to_float(n) }\n");
    const [quiet] = await open("app/quiet.ker", 'fn quiet() -> Unit { println("hi") }\n');
    const labelled = await provider("codeActions").provideCodeActions(quiet, new Range(pos(0, 0), quiet.end), { diagnostics: [] });
    const widen = labelled.find((a) => a.title.endsWith("[authority change]"));
    assert.ok(widen && widen.isPreferred === false, labelled.map((a) => a.title).join(" | "));
    // Edits are bound to the version they were computed for: once the
    // buffer moves on, the old edit is refused.
    const raw = await client.request("textDocument/codeAction", { textDocument: { uri: quiet.uri.toString() }, range: { start: { line: 0, character: 0 }, end: { line: 1, character: 0 } }, context: { diagnostics: [] } });
    const old = raw.find((a) => a.title.endsWith("[authority change]"));
    assert.equal(old.edit.documentChanges[0].textDocument.version, quiet.version);
    assert.ok(client.toWorkspaceEdit(old.edit));
    assert.deepEqual(await edit(quiet, rng(0, 3, 0, 8), "hush"), ["E_UNHANDLED_EFFECT"]);
    assert.equal(client.toWorkspaceEdit(old.edit), null);
  });

  await t.test("formatting", async () => {
    const [ugly] = await open("app/ugly.ker", "fn   f( x:Int )->Int{x+1}\n");
    const edits = await provider("formatting").provideDocumentFormattingEdits(ugly);
    assert.ok(edits.length > 0);
    await applyEdit({ entries: edits.map((e) => ({ uri: ugly.uri.toString(), ...e })) });
    assert.match(ugly.text, /^fn f\(x: Int\) -> Int \{\n?\s*x \+ 1/);
    assert.deepEqual(await provider("formatting").provideDocumentFormattingEdits(ugly), [], "formatting is idempotent");
  });

  await t.test("an unsaved dependency edit refreshes the importer", async () => {
    const before = sets(main);
    await edit(util, rng(1, 7, 1, 10), "inc2");
    await waitFor(() => sets(main) > before && codes(main).length > 0, "main.ker to see the renamed function");
    const after = sets(main);
    await edit(util, rng(1, 7, 1, 11), "inc");
    await waitFor(() => sets(main) > after && codes(main).length === 0, "main.ker to recover");
    assert.equal(fs.readFileSync(path.join(root, "app/util.ker"), "utf8"), UTIL, "nothing was written to disk");
  });

  await t.test("extern \"C\" hover and manifest diagnostics", async () => {
    const [ffi, ffiCodes] = await open("cmath/src/main.ker", FFI);
    assert.deepEqual(ffiCodes, [], "a valid extern package checks clean");
    const h = await provider("hover").provideHover(ffi, pos(6, 16));
    assert.match(h.contents.value, /\*\*Foreign:\*\* `extern "C"` symbol `cm_sqrt`/);
    assert.match(h.contents.value, /\*\*Trust:\*\*/);
    const [toml, ok] = await open("cmath/ker.toml", MANIFEST, "toml");
    assert.deepEqual(ok, []);
    assert.deepEqual(await replaceAll(toml, `${MANIFEST}\n[bogus]\nx = 1\n`), ["E_MANIFEST_UNKNOWN_SECTION"]);
    assert.deepEqual(await replaceAll(toml, MANIFEST), []);
  });

  await t.test("didClose clears; a reopen starts a new generation", async () => {
    const n = sets(main);
    W.onDidCloseTextDocument.fire(main);
    W.textDocuments.splice(W.textDocuments.indexOf(main), 1);
    assert.equal(vscode.published.has(main.uri.toString()), false);
    await sleep(100);
    assert.equal(vscode.published.has(main.uri.toString()), false, "nothing is published for a closed document");
    assert.ok(sets(main) >= n);
    const [again, c] = await open("app/main.ker", MAIN.replace("util::inc(1)", '"stale?"'));
    assert.equal(again.version, 1);
    assert.ok(c.length > 0, "the reopened buffer is analysed, not the old one");
    assert.deepEqual(await replaceAll(again, MAIN), []);
    Object.assign(main, again);
  });

  await t.test("the client restarts a crashed server once", async () => {
    const first = client.process;
    first.kill("SIGKILL");
    await waitFor(() => client.ready && client.process !== first && client.restarts === 1, "a restart");
    const h = await provider("hover").provideHover(main, pos(2, 4));
    assert.match(h.contents.value, /fn twice/);
    // Re-registered for the new server, never stacked.
    assert.ok(Object.values(vscode.active).every((n) => n === 1), JSON.stringify(vscode.active));
  });

  await t.test("shutdown and exit 0", async () => {
    const code = await client.stop();
    assert.equal(code, 0);
    assert.deepEqual(vscode.errors, []);
  });
});

test("oversized frames are refused without being drained", async () => {
  // The client's own reader.
  let fatal = null;
  frameReader(
    () => assert.fail("no message"),
    (e) => (fatal = e)
  )(Buffer.from("Content-Length: 99999999999\r\n\r\n"));
  assert.match(fatal.message, /bad frame/);
  // The server: it answers with a parse error and exits while we keep
  // writing, instead of reading the declared 100 GB.
  const proc = spawn(KER, ["lsp"], { stdio: ["pipe", "pipe", "pipe"] });
  let out = "";
  proc.stdout.on("data", (d) => (out += d));
  proc.stdin.on("error", () => {});
  const exited = new Promise((r) => proc.on("exit", (code) => r(code)));
  proc.stdin.write("Content-Length: 99999999999\r\n\r\n");
  const chunk = Buffer.alloc(64 * 1024, 120);
  let written = 0;
  let done = false;
  exited.then(() => (done = true));
  while (!done && written < 64 * 1024 * 1024) {
    if (!proc.stdin.write(chunk)) await sleep(5);
    written += chunk.length;
  }
  const code = await Promise.race([exited, sleep(10000).then(() => "hung")]);
  assert.notEqual(code, "hung");
  assert.notEqual(code, 0);
  assert.match(out, /-32700/);
  assert.match(out, /too large/);
});

// A7: a server that dies before answering `initialize` is restarted once,
// and the client ends up serving through exactly one set of providers.
test("a crash before initialize recovers with one set of providers", async (t) => {
  const root = workspaceDir();
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const vscode = fakeVscode(root);
  const spawned = [];
  const client = createClient(vscode, (cmd, args, opts) => {
    spawned.push(cmd);
    // The first server exits at once, before reading its `initialize`.
    return spawned.length === 1 ? spawn(process.execPath, ["-e", "process.exit(3)"], opts) : spawn(cmd, args, opts);
  });
  t.after(() => client.stop());
  const init = await client.start();
  assert.equal(init.serverInfo.name, "kerd");
  assert.equal(client.restarts, 1);
  assert.deepEqual(spawned, [KER, KER]);
  const kinds = ["hover", "definition", "references", "completion", "formatting", "symbols", "codeActions", "semanticTokens", "inlayHints", "signatureHelp"];
  assert.deepEqual(Object.keys(vscode.active).sort(), [...kinds].sort());
  assert.ok(Object.values(vscode.active).every((n) => n === 1), JSON.stringify(vscode.active));
  const main = new Doc(path.join(root, "app/main.ker"), MAIN);
  vscode.workspace.textDocuments.push(main);
  vscode.workspace.onDidOpenTextDocument.fire(main);
  const h = await vscode.providers.hover.provider.provideHover(main, pos(2, 4));
  assert.match(h.contents.value, /fn twice/);
  // A manual restart re-registers in place too.
  await client.restart();
  assert.ok(Object.values(vscode.active).every((n) => n === 1), JSON.stringify(vscode.active));
  assert.deepEqual(vscode.errors, []);
});

// F13: the server starts in the workspace folder, so a bare `ker` is found on
// the absolute PATH entries only, never as a `ker` planted in the workspace.
test("a bare server name resolves to an absolute path outside the workspace", async (t) => {
  const root = workspaceDir();
  const bin = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "ker-vscode-bin-")));
  t.after(() => {
    fs.rmSync(root, { recursive: true, force: true });
    fs.rmSync(bin, { recursive: true, force: true });
  });
  const planted = path.join(root, "planted-ran");
  fs.writeFileSync(path.join(root, "ker"), `#!/bin/sh\necho planted > "${planted}"\nexit 1\n`, { mode: 0o755 });
  fs.symlinkSync(KER, path.join(bin, "ker"));
  const env = { PATH: [".", "", "relative/bin", bin].join(path.delimiter) };
  assert.equal(resolveExecutable("ker", env, "linux"), path.join(bin, "ker"));
  assert.equal(resolveExecutable(KER, env, "linux"), KER);
  assert.throws(() => resolveExecutable("./ker", env, "linux"), /absolute path or a bare command name/);
  assert.throws(() => resolveExecutable("ker", { PATH: ["."].join(path.delimiter) }, "linux"), /not found on PATH/);
  // Through the client, with the default setting (`ker`).
  const saved = process.env.PATH;
  process.env.PATH = env.PATH;
  t.after(() => (process.env.PATH = saved));
  const vscode = fakeVscode(root, null);
  const spawned = [];
  const client = createClient(vscode, (cmd, args, opts) => {
    spawned.push({ cmd, cwd: opts.cwd });
    return spawn(cmd, args, opts);
  });
  t.after(() => client.stop());
  await client.start();
  assert.deepEqual(spawned, [{ cmd: path.join(bin, "ker"), cwd: root }]);
  assert.equal(client.restarts, 0);
  assert.ok(!fs.existsSync(planted), "the workspace's own `ker` never runs");
});
