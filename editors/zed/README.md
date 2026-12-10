# Ker for Zed

Highlighting, bracket matching, indentation and the outline from the
tree-sitter grammar in `../tree-sitter-ker`, plus the `ker lsp` language
server (v1.2): diagnostics, quick fixes (`RepairEdit`s and `?hole` fills),
hover, go to definition, references, completion, signature help, inlay hints,
semantic tokens, formatting and manifest diagnostics.

## How it starts the server

`src/lib.rs` looks `ker` up on the worktree's `PATH` (`worktree.which("ker")`)
and runs `ker lsp`. It downloads and installs nothing: if `ker` is not on
`PATH`, Zed shows an error that says so. `ker lsp` reads only inside the
worktree roots Zed sends at `initialize`, keeps documents outside them as
unsaved buffers, and never runs a compiler, `pkg-config`, tests or native
builds.

## Install (dev extension)

Ker has no public mirror yet, so the extension installs from your clone:

1. Put `ker` on `PATH`: `cargo install --path .` in the Ker checkout.
2. Generate the parser and commit it on a branch Zed can fetch:

   ```sh
   cd editors/tree-sitter-ker
   npx tree-sitter-cli generate      # writes src/parser.c and friends
   git switch -c zed-grammar && git add src && git commit -m "tree-sitter-ker: generated parser"
   ```

3. In `extension.toml`, set `[grammars.ker]` `repository` to
   `file:///absolute/path/to/ker` and `rev` to that commit
   (`git rev-parse HEAD`).
4. In Zed: **Extensions → Install Dev Extension**, and pick `editors/zed`.
   Zed compiles `src/lib.rs` to WebAssembly and the grammar from the commit.

## Files

| File | |
|---|---|
| `extension.toml` | id `ker`, version 1.2.0, the `ker-lsp` server, the grammar |
| `Cargo.toml` | a standalone crate (`zed_extension_api`); its empty `[workspace]` keeps it out of the root Ker package, which has no dependencies |
| `src/lib.rs` | starts `ker lsp` from `PATH` |
| `languages/ker/config.toml` | name, `.ker` suffix, comments, brackets |
| `languages/ker/highlights.scm` | every keyword in `src/lexer.rs`; contextual keywords (`total fn`, `ctl op`, `state x =`, `finally =>`, `itest "…"`) by position |
| `languages/ker/brackets.scm`, `indents.scm`, `outline.scm` | brackets, indentation, and `fn` / type / `test` declarations |

## Checks

`cargo test --test v12_lsp_editors` checks the manifests and that the grammar
and queries name every lexer keyword, and runs
`node --test editors/tree-sitter-ker/test/grammar_check.mjs`, which evaluates
`grammar.js` and checks that every node type, token and field the queries use
exists in it. Neither needs Zed or the tree-sitter CLI; generating the parser
(step 2) is what proves the grammar has no conflicts.
