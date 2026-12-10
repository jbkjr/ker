# Ker for VS Code and Cursor

Syntax highlighting for `.ker` files and a client for the `ker lsp` language
server (v1.2). The extension has no npm dependencies: `extension.js` uses only
Node built-ins (`child_process`, `url`) and the editor's `vscode` API, and it
starts the server as `ker lsp` with an argument vector (`shell: false`).

## Features

| Feature | Where it comes from |
|---|---|
| Highlighting | `syntaxes/ker.tmLanguage.json` (every keyword in `src/lexer.rs`, raw strings `r#"…"#`, `"{…}"` interpolation, `?hole` vs postfix `?`, `@attr`, `///` docs), refined by the server's semantic tokens |
| Diagnostics | published per document version; stale ones are dropped and a closed document's are cleared |
| Quick fixes | every `RepairEdit` and every ranked `?hole` fill. `machine-applicable` repairs are preferred, and so is a hole fill only when it is the unique candidate of a complete search; `[authority change]` and `[widens API]` ones are labelled and never preferred; an edit computed for an older version is not applied |
| Hover | signature, effect row, totality, and for `extern "C"` items the C symbol and trust status |
| Go to definition, find references, document symbols | across open buffers and the authorized workspace |
| Completion | on `.`, `:` and `?`, with kinds and Markdown documentation |
| Signature help | on `(` and `,`, with the active parameter, also inside `"{…}"` interpolation |
| Inlay hints | inferred `let`/`var` types and inferred effect rows (`ker.inlayHints.enable`) |
| Formatting | `ker fmt` rules, on demand or on save (`ker.formatOnSave`) |
| Manifests | diagnostics on `ker.toml`, `ker.caps` and `trust.ker` |

## Install

1. Put `ker` on your `PATH` (`cargo install --path .` from the Ker checkout),
   or set `ker.server.path` in your **user** settings.
2. Install the extension from this folder: copy or symlink `editors/vscode`
   into `~/.vscode/extensions/ker-lang.ker-1.2.0` (Cursor:
   `~/.cursor/extensions/ker-lang.ker-1.2.0`) and reload the window, or
   package it with `npx @vscode/vsce package` and install the `.vsix`.

## Settings

| Setting | Default | |
|---|---|---|
| `ker.server.path` | `ker` | The `ker` executable: an absolute path, or a bare name the extension looks up on the absolute `PATH` entries (relative ones are skipped, so a `ker` in the workspace never runs). **Machine-scoped:** the extension reads only your user value, so a workspace's `.vscode/settings.json` can never choose the binary that runs. |
| `ker.inlayHints.enable` | `true` | Inferred types and effect rows. |
| `ker.formatOnSave` | `false` | Format through the server when saving. |

The command **Ker: Restart Language Server** restarts `ker lsp`. If the
server crashes, the extension restarts it once by itself.

## Security model

- **Workspace trust.** In an untrusted workspace the client tells the server
  (`initializationOptions.trusted: false`), and `ker lsp` analyses the open
  buffers only: no disk reads, no manifest discovery. Granting trust restarts
  the server with the workspace folders authorized.
- **Confinement.** Even when trusted, the server reads only inside the
  workspace folders, and documents outside them are overlay-only.
- **No execution.** `ker lsp` never runs a C compiler, `pkg-config`, tests or
  native builds; it only parses, resolves and type-checks.
- **Bounded input.** Both ends refuse oversized frames instead of buffering
  them.

## Tests

`test/lsp_e2e.mjs` drives this exact `extension.js` through a minimal
in-memory `vscode` API against the real server:

```sh
cargo build
KER_MEM_LIMIT_MB=1024 node --test editors/vscode/test/lsp_e2e.mjs
```

`cargo test --test v12_lsp_editors` runs it too when `node` is on `PATH`, and
checks that this grammar names every keyword in `src/lexer.rs`.
