/**
 * @file Tree-sitter grammar for Ker (v1.2), used by the Zed extension.
 *
 * Ker's checker is `ker lsp`; this grammar only has to drive highlighting,
 * bracket matching, indentation and the outline. It is a token-tree grammar:
 * balanced `{}`/`()`/`[]` groups of Ker tokens, with the heads of
 * declarations (`fn name`, `type Name`, `test "name"`) as nodes. It accepts
 * every well-bracketed Ker file, so an edit in progress never turns the rest
 * of the buffer into an error.
 *
 * Tokens follow `src/lexer.rs`; `tests/v12_lsp_editors.rs` checks that every
 * keyword the lexer defines appears here and in `highlights.scm`.
 */

/// `Kw::from_str` in src/lexer.rs, less the words that open a declaration head.
const KEYWORDS = [
  "let", "var", "match", "if", "else", "handle", "return", "resume", "impl", "where",
  "requires", "ensures", "decreases", "assert", "use", "pub", "opaque", "with",
  "not", "and", "or", "for", "while", "break", "continue", "in", "as", "extern",
];

/// Declaration heads: `fn name`, `struct Name`, `type Name`, `alias Name`,
/// `effect Name`, `trait Name`, `test "name"`.
const TYPE_DECLARATIONS = ["struct", "type", "alias", "effect", "trait"];

/// `CONTEXTUAL_KEYWORDS` in src/lexer.rs, plus `itest`: they stay
/// identifiers here (a local may be called `state` or `result`), and the
/// editor's highlights.scm marks them as keywords only where Ker's parser
/// reads them so (`total fn`, `ctl op`, `finally =>`, `itest "name"`...).
/// Listed for that query and for the keyword-parity test.
// eslint-disable-next-line no-unused-vars
const CONTEXTUAL_KEYWORDS = [
  "state", "finally", "ctl", "tail", "abort", "multi", "spec", "invariant", "derive",
  "total", "cap", "row", "prop", "law", "pkg", "result", "itest",
];

const OPERATORS = [
  "->", "=>", "<-", "|>", "==", "!=", "<=", ">=", "+=", "-=", "*=", "/=", "++", "..", "::",
  "+", "-", "*", "/", "%", "<", ">", "=", "!", "|", ".", ",", ";", ":", "@",
];

module.exports = grammar({
  name: "ker",

  word: ($) => $.identifier,

  extras: ($) => [/\s/, $.doc_comment, $.line_comment],

  rules: {
    source_file: ($) => seq(optional($.shebang), repeat($._tt)),

    shebang: (_) => token(seq("#!", /[^\n]*/)),

    _tt: ($) =>
      choice(
        // Keep annotation arguments with the attribute so a following
        // `@tco` in `@fbip(1) @tco` can start another annotation.
        prec.right(seq($.attribute, optional($.parenthesized))),
        $._plain,
      ),

    // Parentheses, brackets and interpolations allow a product to
    // continue on the next line. Only a nested block can start an item.
    _plain: ($) =>
      choice(
        $.function_head,
        $.type_head,
        $.test_head,
        // After an operand, prefer even a tightly written infix `@` over
        // `@name`. A newline ends this preference before the next item.
        seq(
          choice($.identifier, $.type_identifier, $.parenthesized, $.bracketed, $.block, $.string, $.raw_string,
            $.float, $.integer, $.boolean, $.hole, "?"),
          optional(choice($.matrix_operator, token(prec(1, /\n/)))),
        ),
        ...KEYWORDS,
        ...OPERATORS,
      ),

    // `fn name` (a lambda's `fn` has no name).
    function_head: ($) => prec.right(1, seq("fn", optional(field("name", $.identifier)))),

    type_head: ($) => prec.right(1, seq(choice(...TYPE_DECLARATIONS), optional(field("name", $.type_identifier)))),

    test_head: ($) => prec.right(1, seq("test", optional(field("name", $.string)))),

    // `@name`: the `@` touches the name.
    attribute: (_) => token(/@[A-Za-z_][A-Za-z0-9_]*/),
    matrix_operator: (_) => token(prec(1, "@")),

    block: ($) => seq("{", repeat($._tt), "}"),
    parenthesized: ($) => seq("(", repeat($._plain), ")"),
    bracketed: ($) => seq("[", repeat($._plain), "]"),

    // `"..."` ends at the end of its line; `{expr}` interpolates and `{{` /
    // `}}` are literal braces.
    string: ($) => seq('"', repeat(choice($.string_content, $.escape_sequence, $.interpolation)), token.immediate('"')),
    string_content: (_) => token.immediate(prec(1, /[^"\\{}\n]+/)),
    escape_sequence: (_) => token.immediate(choice(/\\./, "{{", "}}")),
    interpolation: ($) => seq("{", repeat($._plain), "}"),

    // `r"..."`, `r#"..."#`, `r##"..."##`: no escapes, no interpolation,
    // may span lines, and end at the first `"`, `"#` or `"##`. (More `#`s
    // would need an external scanner.) Each pattern is the delimiter's
    // automaton spelled out: a run of quotes is either followed by an
    // ordinary character (and the body goes on) or closes the string, so
    // `r#"a""#` and `r##"a"#b"##` parse.
    raw_string: (_) => token(choice(/r"[^"]*"/, /r#"([^"]|"+[^"#])*"+#/, /r##"([^"]|"("|#")*[^"#]|"("|#")*#[^"#])*"("|#")*##/)),

    float: (_) => token(choice(/[0-9][0-9_]*\.[0-9][0-9_]*([eE][+-]?[0-9][0-9_]*)?/, /[0-9][0-9_]*[eE][+-]?[0-9][0-9_]*/)),
    integer: (_) => /[0-9][0-9_]*/,
    boolean: (_) => choice("true", "false"),

    // `?name` is a typed hole; a bare `?` (postfix try) is an operator.
    hole: (_) => token(seq("?", /[a-z_][A-Za-z0-9_]*/)),

    type_identifier: (_) => /[A-Z][A-Za-z0-9_]*/,
    identifier: (_) => /[a-z_][A-Za-z0-9_]*/,

    // `///` (but not `////`, which the longer line comment takes) is
    // documentation; defined first so it wins the tie with `line_comment`.
    doc_comment: (_) => token(seq("///", optional(seq(/[^\/\n]/, /[^\n]*/)))),
    line_comment: (_) => token(seq("//", /[^\n]*/)),
  },
});
