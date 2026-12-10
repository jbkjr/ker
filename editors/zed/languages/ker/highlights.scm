; Ker highlighting for Zed, over editors/tree-sitter-ker. `ker lsp` adds
; semantic tokens on top where the checker resolves a name.

; Keywords: `Kw::from_str` in src/lexer.rs.
[
  "fn" "let" "var" "match" "if" "else" "type" "alias" "effect" "handle"
  "return" "resume" "trait" "impl" "where" "requires" "ensures" "decreases"
  "test" "assert" "use" "pub" "opaque" "with" "not" "and" "or" "for" "while"
  "break" "continue" "in" "as" "struct" "extern"
] @keyword

; Contextual keywords (`CONTEXTUAL_KEYWORDS` in src/lexer.rs, and `itest`):
; identifiers, except in the positions Ker's parser reads them as keywords.
((identifier) @keyword
  .
  (function_head)
  (#eq? @keyword "total"))

((identifier) @keyword
  .
  (identifier)
  (#any-of? @keyword "ctl" "multi" "tail" "state" "law" "prop" "spec" "invariant"))

((identifier) @keyword
  .
  ["requires" "ensures"]
  (#any-of? @keyword "spec" "law" "prop"))

((identifier) @keyword
  .
  "=>"
  (#any-of? @keyword "finally" "abort"))

((identifier) @keyword
  .
  (parenthesized)
  (#eq? @keyword "derive"))

((identifier) @keyword
  .
  [(type_head) (block)]
  (#eq? @keyword "cap"))

((identifier) @keyword
  .
  (type_identifier)
  (#eq? @keyword "row"))

((identifier) @keyword
  .
  "::"
  (#eq? @keyword "pkg"))

((identifier) @keyword
  .
  (string)
  (#eq? @keyword "itest"))

("ensures"
  .
  (identifier) @variable.special
  (#eq? @variable.special "result"))

; Declarations.
(function_head name: (identifier) @function)
(type_head name: (type_identifier) @type)
(test_head name: (string) @string.special)

((identifier) @_ctl
  .
  (identifier) @function
  (#eq? @_ctl "ctl"))

; Calls, paths and fields.
((identifier) @function
  .
  (parenthesized)
  (#not-eq? @function "derive"))

((identifier) @namespace
  .
  "::"
  (#not-eq? @namespace "pkg"))

("."
  .
  (identifier) @property)

(type_identifier) @type

; Attributes, holes.
(attribute "@" @attribute name: (identifier) @attribute)
(hole) @variable.special

; Literals.
(string) @string
(raw_string) @string
(escape_sequence) @string.escape
(interpolation
  "{" @punctuation.special
  "}" @punctuation.special) @embedded
(integer) @number
(float) @number
(boolean ["true" "false"] @boolean)

; Comments.
(line_comment) @comment
(doc_comment) @comment.doc
(shebang) @comment

; Punctuation and operators.
["(" ")" "[" "]" "{" "}"] @punctuation.bracket
["," ";" ":" "." "::"] @punctuation.delimiter
[
  "->" "=>" "<-" "|>" "==" "!=" "<=" ">=" "+=" "-=" "*=" "/=" "++" ".."
  "+" "-" "*" "/" "%" "<" ">" "=" "!" "|" "?"
] @operator
