; Declarations in the outline panel and breadcrumbs.
(function_head
  "fn" @context
  name: (identifier) @name) @item

(type_head
  ["struct" "type" "alias" "effect" "trait"] @context
  name: (type_identifier) @name) @item

(test_head
  "test" @context
  name: (string) @name) @item
