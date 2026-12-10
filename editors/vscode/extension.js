"use strict";
// Ker for VS Code and Cursor: a zero-dependency LSP client for `ker lsp`.
//
// Only Node built-ins (`child_process`, `fs`, `path`, `url`) and the
// editor's `vscode` API. `createClient(vscodeApi, spawnFn)` takes both as
// arguments so `test/lsp_e2e.mjs` drives this exact code against the real
// server.
const childProcess = require("child_process");
const fs = require("fs");
const path = require("path");
const { fileURLToPath } = require("url");

const MAX_FRAME_BYTES = 64 * 1024 * 1024;
const MAX_HEADER_BYTES = 8 * 1024;
const REQUEST_TIMEOUT_MS = 15000;
const SHUTDOWN_TIMEOUT_MS = 3000;
const MANIFEST = /(^|\/)(ker\.toml|ker\.caps|trust\.ker)$/;

/** Content-Length framing over a byte stream. */
function frameReader(onMessage, onFatal) {
  let buf = Buffer.alloc(0);
  return (chunk) => {
    buf = Buffer.concat([buf, chunk]);
    for (;;) {
      const end = buf.indexOf("\r\n\r\n");
      if (end < 0) {
        if (buf.length > MAX_HEADER_BYTES) onFatal(new Error("ker lsp: header block too large"));
        return;
      }
      const m = /^content-length:\s*(\d+)\s*$/im.exec(buf.subarray(0, end).toString("ascii"));
      const len = m ? Number(m[1]) : -1;
      if (len < 0 || len > MAX_FRAME_BYTES) return onFatal(new Error(`ker lsp: bad frame (Content-Length ${m ? m[1] : "missing"})`));
      if (buf.length < end + 4 + len) return;
      const body = buf.subarray(end + 4, end + 4 + len).toString("utf8");
      buf = buf.subarray(end + 4 + len);
      let msg;
      try {
        msg = JSON.parse(body);
      } catch (e) {
        return onFatal(new Error(`ker lsp: unparsable message: ${e.message}`));
      }
      onMessage(msg);
    }
  };
}

function isKerDocument(doc) {
  return doc.languageId === "ker" || MANIFEST.test(doc.uri.path || "");
}

/**
 * The server executable as an absolute path. The server starts in the
 * workspace folder, so a bare name left to the OS could run a `ker` planted
 * there (a relative or empty PATH entry, or Windows' current-directory
 * lookup): it is looked up here on the absolute PATH entries only. A
 * relative path with a separator would resolve inside the workspace too, and
 * is refused.
 */
function resolveExecutable(cmd, env = process.env, platform = process.platform) {
  if (path.isAbsolute(cmd)) return cmd;
  if (cmd.includes("/") || cmd.includes("\\")) throw new Error(`"ker.server.path" must be an absolute path or a bare command name, not ${JSON.stringify(cmd)}`);
  const exts = platform === "win32" ? ["", ...(env.PATHEXT || ".EXE;.CMD;.BAT;.COM").split(";").filter(Boolean)] : [""];
  for (const dir of (env.PATH || "").split(path.delimiter)) {
    if (!dir || !path.isAbsolute(dir)) continue;
    for (const ext of exts) {
      const full = path.join(dir, cmd + ext);
      try {
        if (!fs.statSync(full).isFile()) continue;
        if (platform !== "win32") fs.accessSync(full, fs.constants.X_OK);
        return full;
      } catch (_) {}
    }
  }
  throw new Error(`\`${cmd}\` was not found on PATH`);
}

function createClient(vscode, spawnFn = childProcess.spawn) {
  const output = vscode.window.createOutputChannel("Ker");
  const diagnostics = vscode.languages.createDiagnosticCollection("ker");
  const st = { proc: null, nextId: 1, pending: new Map(), caps: {}, serverInfo: null, restarts: 0, stopping: false, exited: null, docs: new Map(), recovery: null };
  const subs = [];
  const log = (line) => output.appendLine(`[ker] ${line}`);

  // ---- conversions (LSP and VS Code both count UTF-16 code units) ----
  const pos = (p) => ({ line: p.line, character: p.character });
  const range = (r) => ({ start: pos(r.start), end: pos(r.end) });
  const vPos = (p) => new vscode.Position(p.line, p.character);
  const vRange = (r) => new vscode.Range(vPos(r.start), vPos(r.end));
  const vUri = (s) => vscode.Uri.parse(s);
  const md = (d) => (d == null ? undefined : new vscode.MarkdownString(typeof d === "string" ? d : d.value));
  const severities = () => [null, vscode.DiagnosticSeverity.Error, vscode.DiagnosticSeverity.Warning, vscode.DiagnosticSeverity.Information, vscode.DiagnosticSeverity.Hint];
  const vDiagnostic = (d) => {
    const out = new vscode.Diagnostic(vRange(d.range), d.message, severities()[d.severity || 1]);
    out.code = d.code;
    out.source = d.source || "ker";
    return out;
  };
  const vLocation = (l) => new vscode.Location(vUri(l.uri), vRange(l.range));
  const docParams = (doc) => ({ textDocument: { uri: doc.uri.toString() } });
  const at = (doc, p) => ({ textDocument: { uri: doc.uri.toString() }, position: pos(p) });

  // ---- transport ----
  function send(msg) {
    if (!st.proc || !st.proc.stdin.writable) throw new Error("ker lsp is not running");
    const body = JSON.stringify({ jsonrpc: "2.0", ...msg });
    st.proc.stdin.write(`Content-Length: ${Buffer.byteLength(body, "utf8")}\r\n\r\n${body}`);
  }
  function notify(method, params) {
    send({ method, params });
  }
  function request(method, params, timeoutMs = REQUEST_TIMEOUT_MS) {
    return new Promise((resolve, reject) => {
      const id = st.nextId++;
      const timer = setTimeout(() => {
        st.pending.delete(id);
        try {
          notify("$/cancelRequest", { id });
        } catch (_) {}
        reject(new Error(`ker lsp: ${method} timed out after ${timeoutMs} ms`));
      }, timeoutMs);
      st.pending.set(id, { resolve, reject, timer });
      try {
        send({ id, method, params });
      } catch (e) {
        clearTimeout(timer);
        st.pending.delete(id);
        reject(e);
      }
    });
  }
  function onMessage(msg) {
    if (msg.id != null && msg.method === undefined) {
      const p = st.pending.get(msg.id);
      if (!p) return;
      st.pending.delete(msg.id);
      clearTimeout(p.timer);
      return msg.error ? p.reject(Object.assign(new Error(msg.error.message), { code: msg.error.code })) : p.resolve(msg.result);
    }
    if (msg.id != null) {
      // A server request: answer what an editor client must, refuse the rest.
      const known = { "workspace/configuration": (msg.params && msg.params.items || []).map(() => null), "client/registerCapability": null, "window/workDoneProgress/create": null };
      return send(msg.method in known ? { id: msg.id, result: known[msg.method] } : { id: msg.id, error: { code: -32601, message: `unsupported: ${msg.method}` } });
    }
    if (msg.method === "textDocument/publishDiagnostics") return publish(msg.params);
    if (msg.method === "window/logMessage" || msg.method === "window/showMessage") log(msg.params.message);
  }
  // Diagnostics bind to the document version they were computed for: a
  // stale publish (another version, or for a closed document) is dropped.
  function publish({ uri, diagnostics: list, version }) {
    const open = st.docs.get(uri);
    if (!open || (version != null && version !== open.version)) return;
    diagnostics.set(vUri(uri), list.map(vDiagnostic));
  }

  // ---- lifecycle ----
  function serverPath() {
    const cfg = vscode.workspace.getConfiguration("ker");
    // Machine scope: only the user's own setting counts, never a workspace's.
    const info = cfg.inspect ? cfg.inspect("server.path") : undefined;
    return (info && (info.globalValue || info.defaultValue)) || "ker";
  }
  async function connect() {
    const folders = vscode.workspace.workspaceFolders || [];
    const cwd = folders.length && folders[0].uri.scheme === "file" ? fileURLToPath(folders[0].uri.toString()) : undefined;
    const cmd = resolveExecutable(serverPath());
    const proc = spawnFn(cmd, ["lsp"], { shell: false, stdio: ["pipe", "pipe", "pipe"], cwd });
    st.proc = proc;
    st.ready = false;
    st.exited = new Promise((resolve) => {
      let done = false;
      const finish = (code) => {
        if (done) return;
        done = true;
        resolve(code);
        onExit(proc, code);
      };
      proc.on("exit", (code, signal) => finish(code == null ? signal : code));
      proc.on("error", (e) => {
        log(`could not start ${cmd}: ${e.message}`);
        finish(-1);
      });
    });
    const fatal = (e) => {
      log(e.message);
      proc.kill();
    };
    // A server that dies early closes the pipe under a pending write (EPIPE):
    // its exit is handled above, and the write error must not throw.
    proc.stdin.on("error", (e) => log(`ker lsp stdin: ${e.message}`));
    proc.stdout.on("data", frameReader(onMessage, fatal));
    proc.stderr.on("data", (d) => log(String(d).trimEnd()));
    const init = await request("initialize", {
      processId: process.pid,
      clientInfo: { name: "ker-vscode", version: "1.2.0" },
      rootUri: folders.length ? folders[0].uri.toString() : null,
      workspaceFolders: folders.map((f) => ({ uri: f.uri.toString(), name: f.name })),
      initializationOptions: { trusted: vscode.workspace.isTrusted !== false },
      capabilities: {
        general: { positionEncodings: ["utf-16"] },
        workspace: { workspaceFolders: true },
        textDocument: {
          synchronization: { didSave: true, willSaveWaitUntil: true },
          publishDiagnostics: { versionSupport: true },
          completion: { completionItem: { documentationFormat: ["markdown"] } },
          hover: { contentFormat: ["markdown"] },
          signatureHelp: { signatureInformation: { parameterInformation: { labelOffsetSupport: true } } },
          codeAction: { isPreferredSupport: true, codeActionLiteralSupport: { codeActionKind: { valueSet: ["quickfix"] } } },
          semanticTokens: { requests: { full: true }, formats: ["relative"] },
          inlayHint: {},
        },
      },
    });
    st.caps = init.capabilities || {};
    st.serverInfo = init.serverInfo || null;
    notify("initialized", {});
    st.docs.clear();
    for (const doc of vscode.workspace.textDocuments) didOpen(doc);
    // After every successful `initialize` (the first start, a restart, and
    // the automatic recovery from a crash), so a server that died before
    // answering still ends up with exactly one set of providers, built from
    // the live server's capabilities (its semantic-token legend).
    register();
    st.ready = true;
    return init;
  }
  function onExit(proc, code) {
    for (const [, p] of st.pending) {
      clearTimeout(p.timer);
      p.reject(new Error(`ker lsp exited (${code})`));
    }
    st.pending.clear();
    if (proc !== st.proc || st.stopping) return;
    st.proc = null;
    if (st.restarts >= 1) {
      vscode.window.showErrorMessage(`ker lsp exited (${code}) again; not restarting. Run "Ker: Restart Language Server" after fixing it.`);
      return;
    }
    st.restarts += 1;
    log(`ker lsp exited (${code}); restarting once`);
    st.recovery = connect();
    st.recovery.catch((e) => log(`restart failed: ${e.message}`));
  }
  async function start() {
    st.stopping = false;
    st.recovery = null;
    try {
      return await connect();
    } catch (e) {
      // The server died before answering `initialize`: its one automatic
      // restart (already under way) answers for this start.
      if (st.recovery) return st.recovery;
      throw e;
    }
  }
  async function stop() {
    st.stopping = true;
    const proc = st.proc;
    if (!proc) return null;
    try {
      await request("shutdown", null, SHUTDOWN_TIMEOUT_MS);
      notify("exit", null);
    } catch (e) {
      log(`shutdown: ${e.message}`);
    }
    const timeout = new Promise((r) => setTimeout(() => r("timeout"), SHUTDOWN_TIMEOUT_MS));
    const code = await Promise.race([st.exited, timeout]);
    if (code === "timeout") proc.kill();
    st.proc = null;
    diagnostics.clear();
    return code;
  }
  async function restart() {
    await stop();
    st.restarts = 0;
    return start();
  }

  // ---- document sync (incremental) ----
  function didOpen(doc) {
    const uri = doc.uri.toString();
    if (!isKerDocument(doc) || st.docs.has(uri) || !st.proc) return;
    st.docs.set(uri, { version: doc.version });
    notify("textDocument/didOpen", { textDocument: { uri, languageId: doc.languageId === "ker" ? "ker" : "toml", version: doc.version, text: doc.getText() } });
  }
  function didChange(e) {
    const uri = e.document.uri.toString();
    const open = st.docs.get(uri);
    if (!open || !st.proc || !e.contentChanges.length) return;
    open.version = e.document.version;
    const contentChanges = e.contentChanges.map((c) => (c.range ? { range: range(c.range), rangeLength: c.rangeLength, text: c.text } : { text: c.text }));
    notify("textDocument/didChange", { textDocument: { uri, version: e.document.version }, contentChanges });
  }
  function didClose(doc) {
    const uri = doc.uri.toString();
    if (!st.docs.delete(uri)) return;
    diagnostics.delete(doc.uri);
    if (st.proc) notify("textDocument/didClose", docParams(doc));
  }
  function didSave(doc) {
    if (st.docs.has(doc.uri.toString()) && st.proc) notify("textDocument/didSave", docParams(doc));
  }

  // ---- features ----
  const ker = [{ language: "ker" }];
  const textEdits = (edits) => (edits || []).map((e) => new vscode.TextEdit(vRange(e.range), e.newText));
  const formatting = async (doc) => textEdits(await request("textDocument/formatting", { ...docParams(doc), options: { tabSize: 2, insertSpaces: true } }));
  // A workspace edit is applied only while every document it names is still
  // at the version the server computed it for.
  function workspaceEdit(e) {
    const out = new vscode.WorkspaceEdit();
    for (const dc of e.documentChanges || []) {
      const open = st.docs.get(dc.textDocument.uri);
      if (dc.textDocument.version != null && (!open || open.version !== dc.textDocument.version)) return null;
      for (const t of dc.edits) out.replace(vUri(dc.textDocument.uri), vRange(t.range), t.newText);
    }
    if (!e.documentChanges) for (const [uri, edits] of Object.entries(e.changes || {})) for (const t of edits) out.replace(vUri(uri), vRange(t.range), t.newText);
    return out;
  }
  function register() {
    // Idempotent: the previous registrations (if any) go first.
    for (const s of subs.splice(0)) s.dispose();
    const L = vscode.languages;
    const W = vscode.workspace;
    const cfg = () => W.getConfiguration("ker");
    const legend = (st.caps.semanticTokensProvider || {}).legend || { tokenTypes: [], tokenModifiers: [] };
    subs.push(
      W.onDidOpenTextDocument(didOpen),
      W.onDidChangeTextDocument(didChange),
      W.onDidCloseTextDocument(didClose),
      W.onDidSaveTextDocument(didSave),
      W.onWillSaveTextDocument((e) => {
        if (e.document.languageId === "ker" && cfg().get("formatOnSave", false) && st.proc) e.waitUntil(formatting(e.document));
      }),
      L.registerHoverProvider(ker, {
        provideHover: async (doc, p) => {
          const h = await request("textDocument/hover", at(doc, p));
          return h && new vscode.Hover(md(h.contents), h.range && vRange(h.range));
        },
      }),
      L.registerDefinitionProvider(ker, {
        provideDefinition: async (doc, p) => {
          const r = await request("textDocument/definition", at(doc, p));
          return r == null ? null : Array.isArray(r) ? r.map(vLocation) : vLocation(r);
        },
      }),
      L.registerReferenceProvider(ker, {
        provideReferences: async (doc, p, ctx) => (await request("textDocument/references", { ...at(doc, p), context: { includeDeclaration: !!(ctx && ctx.includeDeclaration) } }) || []).map(vLocation),
      }),
      L.registerCompletionItemProvider(
        ker,
        {
          provideCompletionItems: async (doc, p) =>
            (await request("textDocument/completion", at(doc, p)) || []).map((c) => {
              const item = new vscode.CompletionItem(c.label, c.kind ? c.kind - 1 : undefined);
              item.detail = c.detail;
              item.documentation = md(c.documentation);
              if (c.textEdit) {
                item.range = vRange(c.textEdit.range);
                item.insertText = c.textEdit.newText;
              }
              return item;
            }),
        },
        ".",
        ":",
        "?"
      ),
      L.registerDocumentFormattingEditProvider(ker, { provideDocumentFormattingEdits: formatting }),
      L.registerDocumentSymbolProvider(ker, {
        provideDocumentSymbols: async (doc) => (await request("textDocument/documentSymbol", docParams(doc)) || []).map((s) => new vscode.DocumentSymbol(s.name, s.detail || "", s.kind - 1, vRange(s.range), vRange(s.selectionRange))),
      }),
      L.registerCodeActionsProvider(
        ker,
        {
          provideCodeActions: async (doc, r, ctx) => {
            const sent = (ctx && ctx.diagnostics || []).map((d) => ({ range: range(d.range), message: d.message, code: d.code, source: d.source }));
            const actions = await request("textDocument/codeAction", { ...docParams(doc), range: range(r), context: { diagnostics: sent } }) || [];
            const out = [];
            for (const a of actions) {
              const edit = a.edit && workspaceEdit(a.edit);
              if (a.edit && !edit) continue;
              const ca = new vscode.CodeAction(a.title, vscode.CodeActionKind.QuickFix);
              ca.edit = edit || undefined;
              ca.isPreferred = a.isPreferred === true;
              ca.diagnostics = (a.diagnostics || []).map(vDiagnostic);
              out.push(ca);
            }
            return out;
          },
        },
        { providedCodeActionKinds: [vscode.CodeActionKind.QuickFix] }
      ),
      L.registerDocumentSemanticTokensProvider(
        ker,
        {
          provideDocumentSemanticTokens: async (doc) => {
            const r = await request("textDocument/semanticTokens/full", docParams(doc));
            return new vscode.SemanticTokens(Uint32Array.from(r ? r.data : []));
          },
        },
        new vscode.SemanticTokensLegend(legend.tokenTypes, legend.tokenModifiers)
      ),
      L.registerInlayHintsProvider(ker, {
        provideInlayHints: async (doc, r) => {
          if (!cfg().get("inlayHints.enable", true)) return [];
          return (await request("textDocument/inlayHint", { ...docParams(doc), range: range(r) }) || []).map((h) => {
            const hint = new vscode.InlayHint(vPos(h.position), h.label, h.kind === 2 ? vscode.InlayHintKind.Parameter : vscode.InlayHintKind.Type);
            hint.paddingLeft = !!h.paddingLeft;
            hint.paddingRight = !!h.paddingRight;
            return hint;
          });
        },
      }),
      L.registerSignatureHelpProvider(
        ker,
        {
          provideSignatureHelp: async (doc, p) => {
            const r = await request("textDocument/signatureHelp", at(doc, p));
            if (!r || !r.signatures || !r.signatures.length) return null;
            const help = new vscode.SignatureHelp();
            help.signatures = r.signatures.map((s) => {
              const info = new vscode.SignatureInformation(s.label, md(s.documentation));
              info.parameters = (s.parameters || []).map((x) => new vscode.ParameterInformation(x.label, md(x.documentation)));
              info.activeParameter = s.activeParameter;
              return info;
            });
            help.activeSignature = r.activeSignature || 0;
            help.activeParameter = r.activeParameter || 0;
            return help;
          },
        },
        "(",
        ","
      )
    );
    if (W.onDidChangeWorkspaceFolders) {
      subs.push(
        W.onDidChangeWorkspaceFolders((e) => {
          const folder = (f) => ({ uri: f.uri.toString(), name: f.name });
          if (st.proc) notify("workspace/didChangeWorkspaceFolders", { event: { added: e.added.map(folder), removed: e.removed.map(folder) } });
        })
      );
    }
    // The server fixes its trust at `initialize`: granting trust restarts it.
    if (W.onDidGrantWorkspaceTrust) subs.push(W.onDidGrantWorkspaceTrust(() => restart().catch((e) => log(e.message))));
  }

  return {
    start,
    stop,
    restart,
    request,
    notify,
    diagnostics,
    toWorkspaceEdit: workspaceEdit,
    get process() {
      return st.proc;
    },
    get ready() {
      return st.ready === true && st.proc !== null;
    },
    get capabilities() {
      return st.caps;
    },
    get serverInfo() {
      return st.serverInfo;
    },
    get restarts() {
      return st.restarts;
    },
    dispose() {
      for (const s of subs.splice(0)) s.dispose();
      diagnostics.dispose();
    },
  };
}

let client = null;

function activate(context) {
  const vscode = require("vscode");
  client = createClient(vscode);
  context.subscriptions.push(
    vscode.commands.registerCommand("ker.restartServer", () => client.restart()),
    { dispose: () => client && client.dispose() }
  );
  return client.start().catch((e) => {
    vscode.window.showErrorMessage(`Ker: could not start \`ker lsp\` (${e.message}). Set "ker.server.path" in your user settings.`);
  });
}

function deactivate() {
  return client ? client.stop() : undefined;
}

module.exports = { activate, deactivate, createClient, frameReader, resolveExecutable };
