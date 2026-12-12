# tree-sitter-ker

A tree-sitter grammar for Ker v1.2, used by the Zed extension in
`../zed` for highlighting, brackets, indentation and the outline. Type
checking, diagnostics and semantic highlighting come from `ker lsp`.

## Design

`grammar.js` is a token-tree grammar: a file is a sequence of Ker tokens and
balanced `{…}` / `(…)` / `[…]` groups, with the heads of declarations as nodes
(`function_head` for `fn name`, `type_head` for `struct` / `type` / `alias` /
`effect` / `trait Name`, `test_head` for `test "name"`). Every well-bracketed
file parses without errors, so a half-typed line never spoils the rest of
the buffer.

Tokens follow `src/lexer.rs`:

- every hard keyword of `Kw::from_str`, and `true` / `false`;
- contextual keywords (`CONTEXTUAL_KEYWORDS`, plus `itest`) stay
  identifiers, as in Ker, and the highlight query marks them only in the
  positions Ker's parser reads them as keywords;
- strings with `{expr}` interpolation and `{{` / `}}` escapes; raw strings
  `r"…"`, `r#"…"#` and `r##"…"##`;
- `?name` holes, distinct from the postfix `?` operator;
- matrix multiplication (`a @ b` and `a@b`) and annotations (`@kernel`, `@tag(1)`)
- `///` doc comments (not `////`), integers and floats with `_`.

## Known approximations

- Raw strings with three or more `#` need an external scanner and are not
  recognized.
- Ker reads `x?name` (no space) as the try operator followed by a name;
  this grammar reads it as a hole. Neither form is idiomatic.

## Generate and check

```sh
npx tree-sitter-cli generate                # src/parser.c, for Zed
npx tree-sitter-cli test                    # parser corpus
node --test test/grammar_check.mjs          # static checks, no CLI needed
```
