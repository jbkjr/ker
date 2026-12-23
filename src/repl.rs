//! Interactive `ker repl`: a beginner-friendly read-eval-print loop.
//!
//! Type an expression and the REPL prints `value : Type`. Declarations
//! (`fn`, `let`, `type`, `alias`, `effect`, `trait`, `impl`, `test`, `prop`,
//! `use`) accumulate across inputs; defining a name again replaces the earlier
//! definition. Every input is checked as one whole program: the session's
//! declarations plus, for an expression, a synthesized `fn main() { <expr> }`.
//! The program runs on the reference evaluator ([`crate::eval`]).
//!
//! Diagnostics and runtime traps are re-anchored to the text the user typed,
//! so locations read `<input>:1:5` rather than pointing into the synthesized
//! program.

use std::collections::HashSet;
use std::io::{self, BufRead, IsTerminal, Write};

use crate::ast::{walk_expr_mut, Block, Expr, ExprKind, ItemKind, Stmt, VisitMut};
use crate::diag::{Diagnostic, HoleGoal, RepairEdit};
use crate::driver::{self, Checked};
use crate::eval::{self, CaptureHost, EvalError, StdHost, TestOptions};
use crate::infer::match_head;
use crate::lexer::{lex, InterpTok, Kw, Tok};
use crate::lower;
use crate::parser;
use crate::resolve::{DefId, TraitId, ValueRef};
use crate::span::{SourceId, SourceMap, Span};
use crate::tools;
use crate::types::{Scheme, Ty, TyPrinter};

/// File name the synthesized session program is checked under.
const SESSION_FILE: &str = "<repl>";
/// Display name for the text the user just typed.
const INPUT_NAME: &str = "<input>";
/// Wrapper used by `:type`, so the expression may perform any effect.
const TYPE_FN: &str = "repl_type_query_";
/// How the session program's text names a snapshot of a session variable's
/// earlier value; the compiler sees it under a name no program can write
/// ([`HideSnapshots`]).
const SNAP_PREFIX: &str = "__ker_repl_snap_";

const HELP: &str = "\
Type an expression to evaluate it, or a declaration to define it.

  1 + 2                     evaluate an expression: prints `value : Type`
  let x = 40 + 2            define a top-level constant
  var n = 0                 a session variable: `n += 1` / `n = 5` at the prompt
                            redefines it (inside one input, `var` is a local)
  var s = 0; for x in [1, 2] { s += x }; s
                            statements run like a function body
  fn double(n) { n * 2 }    define a function (also type, alias, effect, trait,
                            impl, test, prop and use declarations)

Commands:
  :type <expr>    (:t)      show an expression's type and effects without running it
  :effects [expr] (:e)      an expression's effect row; alone, the effects in scope
  :list           (:ls)     show everything defined in this session
  :load <file>              add the declarations from a .ker file (its `main` is skipped)
  :test [--seed N] [--in SOURCE] [--exact] [name]
                            run this session's tests and props (failures print a replay)
  :audit                    capability audit of this session's definitions
  :iface                    signature-only interface of this session's definitions
  :doc <name>     (:d)      a definition's signature and `///` documentation
  :reset                    forget every definition
  :help           (:h, :?)  show this help
  :quit           (:q)      leave the REPL (Ctrl-D works too)

Defining a name again replaces the old definition. Expressions may use the
runtime's effects (Console, FS, Clock, Rand, Sync); handle any other effect inside
the expression. Multi-line input: keep typing while a bracket is open or the
input is unfinished, and a blank line submits it as it is.";

/// Whether the session should keep reading input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Continue,
    Quit,
}

/// One accumulated top-level declaration.
#[derive(Clone, Debug)]
struct Decl {
    /// Namespace used for replacement: `value`, `type`, `effect`, `trait`,
    /// `impl`, `test` or `use`.
    ns: &'static str,
    /// Keyword shown to the user: `fn`, `let`, `var`, `type`, ...
    kind: &'static str,
    name: String,
    /// Source text fed to the compiler.
    text: String,
    /// User-facing source text for `:list` and `:doc`.
    display: String,
    /// Leading `///` doc comments (for session `var`s).
    docs: String,
    /// Declared type annotation without leading `:` (for session `var`s).
    ty_ann: Option<String>,
    /// Internal hidden snapshot backing prior values of mutated session `var`s.
    hidden: bool,
    /// Session `var` names already frozen into this `let`/`var`'s RHS.
    frozen: HashSet<String>,
    /// The user's input, when `text` rewrites it.
    origin: Option<Origin>,
}

impl Decl {
    fn simple(ns: &'static str, kind: &'static str, name: String, text: String) -> Self {
        Self { ns, kind, name, display: text.clone(), text, docs: String::new(), ty_ann: None, hidden: false, frozen: HashSet::new(), origin: None }
    }

    /// A session `var`'s declaration: `head`, then `region` copied from
    /// offset `user_at` of the user's `input`, then `tail`.
    fn var(name: &str, head: &str, region: &str, tail: &str, input: &str, user_at: usize) -> Self {
        let origin = (input.get(user_at..user_at + region.len()) == Some(region)).then(|| Origin { input: input.to_string(), code_at: head.len(), user_at, len: region.len() });
        // What it reads of its own name is the value before, bound in `head`.
        let frozen = HashSet::from([name.to_string()]);
        Self { origin, frozen, ..Decl::simple("value", "var", name.to_string(), format!("{head}{region}{tail}")) }
    }
}

/// The user's input behind a rewritten declaration, and the one region of
/// the declaration's text copied from it verbatim
/// (`text[code_at..][..len] == input[user_at..][..len]`).
#[derive(Clone, Debug)]
struct Origin {
    input: String,
    code_at: usize,
    user_at: usize,
    len: usize,
}

/// A region of the synthesized program that came from one piece of user text.
struct Chunk {
    /// Byte range of `text` inside the synthesized program.
    start: usize,
    end: usize,
    /// Spans starting inside this range belong to the chunk; spans outside
    /// `start..end` (e.g. in the `fn main() {` wrapper) cover the whole text.
    outer: (usize, usize),
    name: String,
    /// The text shown in its diagnostics: the user's input.
    text: String,
    /// For a rewritten declaration, the region of the synthesized text
    /// copied from the input: `(offset in the chunk, offset in text, len)`.
    region: Option<(usize, usize, usize)>,
    /// The chunk is an expression wrapped in the synthesized `main`.
    expr: bool,
}

impl Chunk {
    /// The synthesized range `start..end` of this chunk as a span of its
    /// shown text, if the text has it.
    fn to_text(&self, start: usize, end: usize) -> Option<Span> {
        let (a, b) = (start.checked_sub(self.start)?, end.checked_sub(self.start)?);
        match self.region {
            None => Some(Span::new(a, b)),
            Some((code_at, user_at, len)) if code_at <= a && b <= code_at + len => Some(Span::new(user_at + a - code_at, user_at + b - code_at)),
            Some(_) => None,
        }
    }
}

/// The session's declarations (plus an optional wrapped expression) as one
/// checkable program, with a map back to the user's text.
struct Synth {
    text: String,
    chunks: Vec<Chunk>,
    /// The names of the session's hidden declarations in `text`.
    snapshots: HashSet<String>,
}

/// Renames the snapshots in the parsed session program as compiler-made
/// names (`$...`), which text can't spell. Every tool then leaves them out
/// by its one rule for such names.
struct HideSnapshots<'a>(&'a HashSet<String>);

impl HideSnapshots<'_> {
    fn rename(&self, name: &mut String) {
        if self.0.contains(name) {
            name.insert(0, '$');
        }
    }
}

impl VisitMut for HideSnapshots<'_> {
    fn visit_expr(&mut self, e: &mut Expr) {
        if let ExprKind::Var(p) = &mut e.kind {
            if p.qual.is_empty() {
                self.rename(&mut p.name);
            }
        }
        walk_expr_mut(self, e)
    }
}

impl Synth {
    /// `fresh` marks declarations that came from the current input: their
    /// diagnostics are labelled with `fresh_name` instead of their own name.
    fn build(decls: &[Decl], fresh: &[usize], fresh_name: &str, tail: Option<(&str, &str)>) -> Synth {
        let mut text = String::new();
        let mut chunks = Vec::new();
        for (i, d) in decls.iter().enumerate() {
            let start = text.len();
            text.push_str(&d.text);
            let end = text.len();
            text.push_str("\n\n");
            let name = if fresh.contains(&i) { fresh_name.to_string() } else { format!("<repl: {} {}>", d.kind, d.name) };
            let (text, region) = match &d.origin {
                Some(o) => (o.input.clone(), Some((o.code_at, o.user_at, o.len))),
                None => (d.text.clone(), None),
            };
            chunks.push(Chunk { start, end, outer: (start, end + 1), name, text, region, expr: false });
        }
        if let Some((func, input)) = tail {
            let outer_start = text.len();
            text.push_str(&format!("fn {}() {{\n", func));
            let start = text.len();
            text.push_str(input);
            let end = text.len();
            text.push_str("\n}\n");
            chunks.push(Chunk { start, end, outer: (outer_start, text.len()), name: INPUT_NAME.to_string(), text: input.to_string(), region: None, expr: true });
        }
        let snapshots = decls.iter().filter(|d| d.hidden).map(|d| d.name.clone()).collect();
        Synth { text, chunks, snapshots }
    }

    fn check(&self) -> Checked {
        let mut front = driver::load(SESSION_FILE, &self.text, &driver::no_loader);
        let mut hide = HideSnapshots(&self.snapshots);
        for m in front.modules.iter_mut().filter(|m| m.source == front.entry) {
            for item in &mut m.ast.items {
                // Only constants are frozen, so only they read snapshots.
                if let ItemKind::Let(l) = &mut item.kind {
                    hide.rename(&mut l.name);
                    hide.visit_expr(&mut l.value);
                }
            }
        }
        driver::check(front)
    }

    /// The chunk a span of the synthesized program belongs to, and the span
    /// re-based onto the chunk's own text.
    fn locate(&self, span: Span) -> Option<(&Chunk, Span)> {
        let ch = self.chunks.iter().find(|ch| span.start >= ch.outer.0 && span.start < ch.outer.1.max(ch.outer.0 + 1))?;
        let local = Some(span.start).filter(|s| (ch.start..=ch.end).contains(s)).and_then(|s| ch.to_text(s, span.end.clamp(s, ch.end)));
        Some((ch, local.unwrap_or(Span::new(0, ch.text.len()))))
    }

    fn input_chunk(&self) -> Option<&Chunk> {
        self.chunks.iter().find(|ch| ch.expr)
    }
}

/// Re-anchor a diagnostic onto the user's text and render it.
fn render_diag(synth: &Synth, c: &Checked, d: &Diagnostic) -> String {
    if d.source != c.entry {
        return d.render(&c.sources);
    }
    let Some((ch, span)) = synth.locate(d.span) else { return d.render(&c.sources) };
    let mut sm = SourceMap::new();
    let id = sm.add(ch.name.clone(), vec![], ch.text.clone());
    let mut local = d.clone();
    local.source = id;
    local.span = span;
    local.repairs = d
        .repairs
        .iter()
        .filter(|r| r.end <= ch.end)
        .filter_map(|r| {
            let at = ch.to_text(r.start, r.end)?;
            Some(RepairEdit { start: at.start, end: at.end, ..r.clone() })
        })
        .collect();
    if ch.expr {
        local.message = local.message.replace("`main`", "this expression");
        if d.code == "E_UNHANDLED_EFFECT" {
            local.hint = Some("Handle these effects inside the expression (`handle body() { ... }`), or call a function that handles them.".into());
        }
    }
    local.render(&sm)
}

fn render_hole(synth: &Synth, c: &Checked, h: &HoleGoal) -> String {
    match synth.locate(h.span).filter(|_| h.source == c.entry) {
        Some((ch, span)) => {
            let mut sm = SourceMap::new();
            let id = sm.add(ch.name.clone(), vec![], ch.text.clone());
            let mut local = h.clone();
            local.source = id;
            local.span = span;
            // The synthesized wrappers are not user values.
            local.candidates.retain(|cand| !cand.expr.starts_with("main(") && !cand.expr.starts_with(TYPE_FN));
            local.render(&sm)
        }
        None => h.render(&c.sources),
    }
}

/// Re-anchor a runtime trap onto the user's text and render it.
fn render_trap(synth: &Synth, c: &Checked, prog_sources: &[String], e: &EvalError) -> String {
    if let (Some(src), Some(span)) = (e.source, e.span) {
        if src == c.entry.0 {
            if let Some((ch, local_span)) = synth.locate(span) {
                let mut sm = SourceMap::new();
                sm.add(ch.name.clone(), vec![], ch.text.clone());
                let mut local = e.clone();
                local.source = Some(0);
                local.span = Some(local_span);
                if ch.expr {
                    local.message = local.message.replace("`main`", "this expression");
                }
                return local.render(std::slice::from_ref(&ch.name), Some(&sm));
            }
        }
    }
    e.render(prog_sources, Some(&c.sources))
}

/// Parse errors in standalone input text, rendered against that text.
fn render_parse_errors(name: &str, text: &str, diags: &[Diagnostic]) -> String {
    let mut sm = SourceMap::new();
    let id = sm.add(name.to_string(), vec![], text.to_string());
    let mut out = String::new();
    for d in diags.iter().filter(|d| d.is_error()) {
        let mut d = d.clone();
        d.source = id;
        out.push_str(&d.render(&sm));
        out.push('\n');
    }
    out
}

/// A value defined at the top of the session program (`main`, a fn, a let).
fn entry_value(c: &Checked, name: &str) -> Option<DefId> {
    let r = &c.resolved;
    match r.scopes[r.entry_module()].values.get(name) {
        Some(ValueRef::Def(d)) => Some(*d),
        _ => None,
    }
}

/// `(return type, effect row)` of a zero-parameter function definition.
fn fn_result(c: &Checked, d: DefId) -> Option<(String, String)> {
    let sc = c.typed.schemes.get(&d)?;
    let mut pr = TyPrinter::new(&c.resolved, &c.typed.subst).with_gen_names(sc.names.clone());
    match &sc.ty {
        Ty::Fn(_, ret, row) => Some((pr.ty(ret), pr.row(row))),
        t => Some((pr.ty(t), "{}".into())),
    }
}

fn is_identifier(s: &str) -> bool {
    let mut cs = s.chars();
    matches!(cs.next(), Some(c) if c.is_ascii_lowercase() || c == '_') && cs.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InputKind {
    Decl,
    /// Statements: they start with `var`, or assign outside any bracket.
    Stmts,
    Expr,
}

struct ParsedVar {
    docs: String,
    name: String,
    ty_ann: Option<String>,
    rhs: String,
    /// Offset of `rhs` in the input.
    rhs_at: usize,
}

struct ParsedAssign {
    name: String,
    /// Non-empty for compound ops (`+= v`) or place updates (`[0] = v`, `.x = v`).
    op_or_place: Option<String>,
    rhs: String,
    /// Offsets of `rhs` and of `op_or_place` in the input.
    rhs_at: usize,
    suffix_at: usize,
}

/// What precedes the input when it is parsed as the statements of a block.
const BLOCK_OPEN: &str = "{\n";

/// `text` as the statements of a block, whose spans count from the start of
/// [`BLOCK_OPEN`], or what is wrong with it, placed in `text`.
fn parse_statements(text: &str) -> Result<Block, Vec<Diagnostic>> {
    let parse = |wrapped: String| {
        let mut next_id = 0u32;
        parser::parse_expr_str(&wrapped, SourceId(0), &mut next_id)
    };
    let closed = parse(format!("{BLOCK_OPEN}{text}\n}}"));
    if let Ok(Expr { kind: ExprKind::Block(b), .. }) = closed {
        return Ok(b);
    }
    // Where the input stops short, the parser says that it met the end of
    // the text, not a `}` nobody typed.
    let mut diags = parse(format!("{BLOCK_OPEN}{text}")).err().or(closed.err()).unwrap_or_default();
    let at = |p: usize| p.saturating_sub(BLOCK_OPEN.len()).min(text.len());
    for d in &mut diags {
        d.span = Span::new(at(d.span.start), at(d.span.end));
        d.repairs.clear();
    }
    Err(diags)
}

/// The part of `text` at `span` of its [`parse_statements`] tree, and its offset.
fn source_at(text: &str, span: Span) -> (String, usize) {
    let at = span.start - BLOCK_OPEN.len();
    (text[at..span.end - BLOCK_OPEN.len()].to_string(), at)
}

/// `var name [: T] = value` alone, with optional leading `///` doc comments:
/// a session variable.
fn session_var(text: &str, block: &Block) -> Option<ParsedVar> {
    let ([Stmt::Var { name, ty, value, span, .. }], None) = (block.stmts.as_slice(), &block.tail) else { return None };
    let docs = text[..source_at(text, *span).1].trim().to_string();
    let ty_ann = ty.as_ref().map(|t| source_at(text, t.span()).0);
    let (rhs, rhs_at) = source_at(text, value.span);
    Some(ParsedVar { docs, name: name.clone(), ty_ann, rhs, rhs_at })
}

/// `name = rhs`, `name op= rhs`, or `name[i] = rhs` alone.
fn split_assignment(text: &str, block: &Block) -> Option<ParsedAssign> {
    let ([Stmt::Assign { target, op, value, span }], None) = (block.stmts.as_slice(), &block.tail) else { return None };
    let (rhs, rhs_at) = source_at(text, value.span);
    let (suffix, suffix_at) = source_at(text, Span::new(target.name_span.end, span.end));
    let op_or_place = (op.is_some() || !target.segs.is_empty()).then_some(suffix);
    Some(ParsedAssign { name: target.name.clone(), op_or_place, rhs, rhs_at, suffix_at })
}

/// Whether `code` names `name`, inside an interpolated string too (`.name`
/// is a field).
fn mentions_ident(code: &str, name: &str) -> bool {
    let mut after_dot = false;
    lex(code, SourceId(0)).tokens.iter().any(|t| {
        let field = std::mem::replace(&mut after_dot, matches!(t.tok, Tok::Dot));
        match &t.tok {
            Tok::Lower(w) => !field && w == name,
            Tok::Interp(parts) => parts.iter().any(|p| matches!(p, InterpTok::Expr(sp) if code.get(sp.start..sp.end).is_some_and(|x| mentions_ident(x, name)))),
            _ => false,
        }
    })
}

/// Rename the sole top-level `let` binding in `code` to `new_name` (dropping
/// any leading doc comments) using its parsed AST span.
fn rename_let_binding(code: &str, new_name: &str) -> Option<String> {
    let mut next_id = 0u32;
    let parsed = parser::parse_module(code, SourceId(0), &mut next_id);
    let item = parsed.module.items.first()?;
    let ItemKind::Let(l) = &item.kind else { return None };
    Some(format!("{}{}{}", &code[item.span.start..l.name_span.start], new_name, &code[l.name_span.end..]))
}

/// Freeze `var_name` to `snap_name` inside `d`'s RHS expression when `d` is a
/// `let`/`var` whose RHS references `var_name`. A value that reads the
/// variable only through a function follows the function, and so changes.
fn freeze_var_in_decl(d: &mut Decl, var_name: &str, snap_name: &str) {
    if !matches!(d.kind, "let" | "var") || d.frozen.contains(var_name) {
        return;
    }
    let mut next_id = 0u32;
    let parsed = parser::parse_module(&d.text, SourceId(0), &mut next_id);
    let Some(item) = parsed.module.items.first() else { return };
    let ItemKind::Let(l) = &item.kind else { return };
    let val = l.value.span;
    let Some(rhs) = d.text.get(val.start..val.end) else { return };
    if !mentions_ident(rhs, var_name) {
        return;
    }
    let wrapped = format!("{{\n  let {} = {}\n  {}\n}}", var_name, snap_name, rhs);
    d.text = format!("{}{}{}", &d.text[..val.start], wrapped, &d.text[val.end..]);
    d.origin = None;
    d.frozen.insert(var_name.to_string());
}

/// Does `text` parse as an expression, or as the statements of a block
/// (`var x = 1; x += 1; x`)? Prints the expression's parse errors if not.
fn parses_as_body(text: &str, out: &mut dyn Write) -> bool {
    let mut next_id = 0u32;
    match parser::parse_expr_str(text, SourceId(0), &mut next_id) {
        Ok(_) => true,
        Err(diags) => {
            if parse_statements(text).is_ok() {
                return true;
            }
            let _ = write!(out, "{}", render_parse_errors(INPUT_NAME, text, &diags));
            false
        }
    }
}

fn classify(text: &str) -> InputKind {
    let lexed = lex(text, SourceId(0));
    let toks: Vec<&Tok> = lexed.tokens.iter().map(|t| &t.tok).collect();
    match toks.as_slice() {
        // `fn(x) { ... }` is a lambda expression, `fn name(...)` a declaration.
        [Tok::Kw(Kw::Fn), Tok::LParen, ..] => InputKind::Expr,
        [Tok::Kw(Kw::Struct), ..] => InputKind::Decl,
        [Tok::Kw(Kw::Fn | Kw::Type | Kw::Alias | Kw::Effect | Kw::Trait | Kw::Impl | Kw::Let | Kw::Test | Kw::Use | Kw::Pub | Kw::Opaque | Kw::Extern), ..] => InputKind::Decl,
        [Tok::At, ..] => InputKind::Decl,
        [Tok::Lower(w), Tok::Upper(_), ..] if w == "row" || w == "struct" || w == "enum" => InputKind::Decl,
        [Tok::Lower(w), Tok::Kw(Kw::Effect), ..] if w == "cap" => InputKind::Decl,
        [Tok::Lower(w), Tok::Str(_), ..] if w == "itest" => InputKind::Decl,
        [Tok::Lower(w), Tok::Kw(Kw::Fn), Tok::Lower(_), ..] if w == "total" => InputKind::Decl,
        [Tok::Kw(Kw::Var), ..] => InputKind::Stmts,
        toks if assigns(toks) => InputKind::Stmts,
        _ => InputKind::Expr,
    }
}

/// Is there an assignment sign outside every bracket? In an expression only
/// a handler's `state n = 0` has one, and it reads the same as a statement.
fn assigns(toks: &[&Tok]) -> bool {
    let mut depth = 0i64;
    toks.iter().any(|t| {
        depth += nesting(t);
        depth == 0 && matches!(t, Tok::Eq | Tok::PlusEq | Tok::MinusEq | Tok::StarEq | Tok::SlashEq)
    })
}

/// How much deeper in brackets the text after `t` is.
fn nesting(t: &Tok) -> i64 {
    match t {
        Tok::LParen | Tok::LBracket | Tok::LBrace => 1,
        Tok::RParen | Tok::RBracket | Tok::RBrace => -1,
        _ => 0,
    }
}

/// For each of `fresh` that is an `impl`, the earlier session `impl` (an
/// index into `decls`) that it replaces: the one for the same trait whose
/// head is the same type up to renaming its variables, after aliases are
/// expanded. The compiler's typed heads decide, matched both ways as impl
/// selection matches them, so `impl Show[Box[b]]` replaces
/// `impl Show[Box[a]]` and `impl Show[W]` replaces `impl Show[Wrap]` when
/// `W` is an alias of `Wrap`.
fn superseded_impls(decls: &[Decl], fresh: &[Decl]) -> Vec<Option<usize>> {
    let mut out = vec![None; fresh.len()];
    if !fresh.iter().any(|d| d.ns == "impl") || !decls.iter().any(|d| d.ns == "impl") {
        return out;
    }
    let all: Vec<Decl> = decls.iter().chain(fresh).cloned().collect();
    let synth = Synth::build(&all, &[], INPUT_NAME, None);
    let c = synth.check();
    let r = &c.resolved;
    // Every session impl's declaration index, trait and head.
    let heads: Vec<(usize, TraitId, &Scheme)> = r
        .impls
        .iter()
        .filter_map(|imp| {
            let def = r.def(imp.def);
            let decl = synth.chunks.iter().position(|ch| def.source == c.entry && def.span.start >= ch.start && def.span.start < ch.end)?;
            Some((decl, imp.trait_id?, c.typed.impl_heads.get(&imp.id)?))
        })
        .collect();
    let same = |a: &Scheme, b: &Scheme| match_head(a, &b.ty).is_some() && match_head(b, &a.ty).is_some();
    for (k, slot) in out.iter_mut().enumerate() {
        let Some(&(_, tr, head)) = heads.iter().find(|(i, ..)| *i == decls.len() + k) else { continue };
        *slot = heads.iter().find(|&&(i, t, h)| i < decls.len() && t == tr && same(h, head)).map(|&(i, ..)| i);
    }
    out
}

fn item_kind(k: &ItemKind) -> (&'static str, &'static str) {
    match k {
        ItemKind::Fn(_) => ("value", "fn"),
        ItemKind::Let(_) => ("value", "let"),
        ItemKind::Type(_) => ("type", "type"),
        ItemKind::Alias(_) => ("type", "alias"),
        ItemKind::Effect(_) => ("effect", "effect"),
        ItemKind::Trait(_) => ("trait", "trait"),
        ItemKind::Impl(_) => ("impl", "impl"),
        ItemKind::Test(_) => ("test", "test"),
        ItemKind::Prop(_) => ("test", "test"),
        ItemKind::Use(_) => ("use", "use"),
        ItemKind::Struct(_) => ("type", "struct"),
        ItemKind::Row(_) => ("effect", "alias"),
    }
}

/// True when every error lies at the very end of the text: the input is
/// unfinished rather than wrong, so the REPL should read another line.
fn errors_at_end(text: &str, diags: &[Diagnostic]) -> bool {
    let end = text.trim_end().len();
    let mut errors = diags.iter().filter(|d| d.is_error()).peekable();
    errors.peek().is_some() && errors.all(|d| d.span.start >= end)
}

/// One REPL session: the accumulated declarations and where I/O goes.
pub struct Repl {
    decls: Vec<Decl>,
    real_io: bool,
    next_snap: usize,
}

impl Default for Repl {
    fn default() -> Self {
        Repl::new()
    }
}

impl Repl {
    /// A hermetic session: programs see an in-memory console, filesystem,
    /// clock and seeded random source, and their output is copied to `out`.
    pub fn new() -> Repl {
        Repl { decls: Vec::new(), real_io: false, next_snap: 0 }
    }

    /// A session whose programs use the real console, filesystem and clock.
    pub fn with_real_io() -> Repl {
        Repl { decls: Vec::new(), real_io: true, next_snap: 0 }
    }

    /// Names of the accumulated declarations, as `kind name`.
    pub fn definitions(&self) -> Vec<String> {
        self.decls.iter().filter(|d| !d.hidden).map(|d| format!("{} {}", d.kind, d.name)).collect()
    }

    fn fresh_internal(&mut self, cand: &[Decl], prefix: &str, avoid: &str) -> String {
        loop {
            let id = self.next_snap;
            self.next_snap += 1;
            let name = format!("{prefix}{id}");
            let used = avoid.contains(&name) || cand.iter().any(|d| d.name == name || d.text.contains(&name));
            if !used {
                return name;
            }
        }
    }

    /// Whether `text` is unfinished: an open bracket or string, or an
    /// expression/declaration that stops short (`1 +`, `fn f(x) -> Int`).
    pub fn needs_more(text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            return false;
        }
        let lexed = lex(trimmed, SourceId(0));
        if lexed
            .diagnostics
            .iter()
            .any(|d| d.span.end >= trimmed.len() && d.message.contains("missing its closing"))
        {
            return true;
        }
        let depth: i64 = lexed.tokens.iter().map(|t| nesting(&t.tok)).sum();
        if depth > 0 {
            return true;
        }
        if depth < 0 {
            return false;
        }
        let mut next_id = 0u32;
        match classify(trimmed) {
            InputKind::Decl => errors_at_end(trimmed, &parser::parse_module(trimmed, SourceId(0), &mut next_id).diagnostics),
            InputKind::Stmts => parse_statements(trimmed).is_err_and(|diags| errors_at_end(trimmed, &diags)),
            InputKind::Expr => match parser::parse_expr_str(trimmed, SourceId(0), &mut next_id) {
                Ok(_) => false,
                Err(diags) => errors_at_end(trimmed, &diags),
            },
        }
    }

    /// Handle one complete input (an expression, declarations or a command).
    pub fn submit(&mut self, input: &str, out: &mut dyn Write) -> Flow {
        let text = input.trim();
        if text.is_empty() {
            return Flow::Continue;
        }
        if let Some(cmd) = text.strip_prefix(':') {
            return self.command(cmd.trim(), out);
        }
        match classify(text) {
            InputKind::Decl => self.define(text, INPUT_NAME, false, out),
            InputKind::Stmts => match parse_statements(text) {
                Ok(b) => {
                    if let Some(pv) = session_var(text, &b) {
                        self.define_var(pv, text, out);
                    } else if let Some(pa) = split_assignment(text, &b).filter(|pa| self.decls.iter().any(|d| !d.hidden && d.kind == "var" && d.name == pa.name)) {
                        self.assign_var(pa, text, out);
                    } else {
                        self.evaluate(text, None, out);
                    }
                }
                Err(diags) => {
                    let _ = write!(out, "{}", render_parse_errors(INPUT_NAME, text, &diags));
                }
            },
            InputKind::Expr => {
                self.evaluate(text, None, out);
            }
        }
        Flow::Continue
    }

    fn snapshot_and_freeze(&mut self, cand: &mut [Decl], old_idx: usize, var_name: &str, avoid: &str) -> Option<String> {
        let snap = self.fresh_internal(cand, SNAP_PREFIX, avoid);
        let renamed = rename_let_binding(&cand[old_idx].text, &snap)?;
        cand[old_idx].text = renamed;
        cand[old_idx].origin = None;
        cand[old_idx].display = cand[old_idx].text.clone();
        cand[old_idx].name = snap.clone();
        cand[old_idx].kind = "let";
        cand[old_idx].hidden = true;
        cand[old_idx].docs.clear();
        cand[old_idx].ty_ann = None;
        for (i, d) in cand.iter_mut().enumerate() {
            if i != old_idx {
                freeze_var_in_decl(d, var_name, &snap);
            }
        }
        Some(snap)
    }

    fn commit_var_candidate(&mut self, cand: Vec<Decl>, slot: usize, var_name: &str, out: &mut dyn Write) {
        let synth = Synth::build(&cand, &[slot], INPUT_NAME, None);
        let c = synth.check();
        if !c.ok() {
            for d in c.user_diagnostics().filter(|d| d.is_error()) {
                let _ = writeln!(out, "{}", render_diag(&synth, &c, d));
            }
            let n = c.user_diagnostics().filter(|d| d.is_error()).count();
            let _ = writeln!(out, "{} error(s); nothing was defined.", n);
            return;
        }
        // Evaluating the variable initializes every constant of the
        // candidate session once; a failure rolls the session back.
        let previous = std::mem::replace(&mut self.decls, cand);
        if !self.evaluate(var_name, Some(var_name), out) {
            self.decls = previous;
            let _ = writeln!(out, "a constant failed to evaluate; nothing was defined.");
        }
    }

    fn define_var(&mut self, pv: ParsedVar, raw_text: &str, out: &mut dyn Write) {
        let mut cand = self.decls.clone();
        let old_idx = cand.iter().position(|d| !d.hidden && d.ns == "value" && d.name == pv.name);
        let mut snap = None;
        if let Some(i) = old_idx {
            // The new value may read the old one (`var x = x + 1`), and
            // constants computed from it keep the value they saw.
            if matches!(cand[i].kind, "var" | "let") {
                snap = self.snapshot_and_freeze(&mut cand, i, &pv.name, &pv.rhs);
            } else {
                cand.remove(i);
            }
        }
        let ty_part = pv.ty_ann.as_ref().map(|t| format!(": {t}")).unwrap_or_default();
        let doc_prefix = if pv.docs.is_empty() { String::new() } else { format!("{}\n", pv.docs) };
        let (pre, post) = match &snap {
            Some(s) if mentions_ident(&pv.rhs, &pv.name) => (format!("{{\n  let {} = {}\n  ", pv.name, s), "\n}"),
            _ => (String::new(), ""),
        };
        let head = format!("{doc_prefix}let {}{ty_part} = {pre}", pv.name);
        cand.push(Decl { display: raw_text.to_string(), docs: pv.docs, ty_ann: pv.ty_ann, ..Decl::var(&pv.name, &head, &pv.rhs, post, raw_text, pv.rhs_at) });
        let slot = cand.len() - 1;
        self.commit_var_candidate(cand, slot, &pv.name, out);
    }

    fn assign_var(&mut self, pa: ParsedAssign, raw_text: &str, out: &mut dyn Write) {
        let mut cand = self.decls.clone();
        let Some(old_idx) = cand.iter().position(|d| !d.hidden && d.kind == "var" && d.name == pa.name) else {
            self.evaluate(raw_text, None, out);
            return;
        };
        let docs = cand[old_idx].docs.clone();
        let ty_ann = cand[old_idx].ty_ann.clone();
        let Some(snap) = self.snapshot_and_freeze(&mut cand, old_idx, &pa.name, raw_text) else {
            self.evaluate(raw_text, None, out);
            return;
        };
        let ty_part = ty_ann.as_ref().map(|t| format!(": {t}")).unwrap_or_default();
        let doc_prefix = if docs.is_empty() { String::new() } else { format!("{docs}\n") };
        let (pre, region, post, user_at) = match &pa.op_or_place {
            Some(suffix) => {
                let tmp = self.fresh_internal(&cand, "__ker_repl_tmp_", raw_text);
                (format!("{{\n  let {} = {}\n  var {} = {}\n  {}", pa.name, snap, tmp, pa.name, tmp), suffix, format!("\n  {}\n}}", tmp), pa.suffix_at)
            }
            None if mentions_ident(&pa.rhs, &pa.name) => (format!("{{\n  let {} = {}\n  ", pa.name, snap), &pa.rhs, "\n}".to_string(), pa.rhs_at),
            None => (String::new(), &pa.rhs, String::new(), pa.rhs_at),
        };
        let head = format!("{doc_prefix}let {}{ty_part} = {pre}", pa.name);
        let display = format!("{doc_prefix}var {}{ty_part} = ... // updated by `{raw_text}`", pa.name);
        cand.push(Decl { display, docs, ty_ann, ..Decl::var(&pa.name, &head, region, &post, raw_text, user_at) });
        let slot = cand.len() - 1;
        self.commit_var_candidate(cand, slot, &pa.name, out);
    }

    fn command(&mut self, cmd: &str, out: &mut dyn Write) -> Flow {
        let (name, arg) = match cmd.split_once(char::is_whitespace) {
            Some((n, a)) => (n, a.trim()),
            None => (cmd, ""),
        };
        match name {
            "q" | "quit" | "exit" => return Flow::Quit,
            "h" | "help" | "?" => {
                let _ = writeln!(out, "{}", HELP);
            }
            "t" | "type" => {
                if arg.is_empty() {
                    let _ = writeln!(out, "usage: :type <expression>   (for example  :type map)");
                } else {
                    self.type_of(arg, out);
                }
            }
            "e" | "effects" => {
                if arg.is_empty() {
                    self.list_effects(out);
                } else {
                    self.type_or_effects(arg, true, out);
                }
            }
            "ls" | "list" => {
                let visible: Vec<&Decl> = self.decls.iter().filter(|d| !d.hidden).collect();
                if visible.is_empty() {
                    let _ = writeln!(out, "(nothing defined yet)");
                }
                for d in visible {
                    let _ = writeln!(out, "{}\n", d.display);
                }
            }
            "load" => {
                if arg.is_empty() {
                    let _ = writeln!(out, "usage: :load <file.ker>");
                } else {
                    match std::fs::read_to_string(arg) {
                        Ok(text) => self.define(&text, arg, true, out),
                        Err(e) => {
                            let _ = writeln!(out, "error: could not read {}: {}", arg, e);
                        }
                    }
                }
            }
            "test" => self.test(arg, out),
            "audit" => {
                if let Some(c) = self.checked_session(out) {
                    let _ = write!(out, "{}", tools::audit(&c).render());
                }
            }
            "iface" => {
                if let Some(c) = self.checked_session(out) {
                    let _ = write!(out, "{}", tools::iface(&c));
                }
            }
            "d" | "doc" => self.doc(arg, out),
            "reset" => {
                let n = self.decls.iter().filter(|d| !d.hidden).count();
                self.decls.clear();
                self.next_snap = 0;
                let _ = writeln!(out, "forgot {} definition(s); starting fresh.", n);
            }
            "" => {
                let _ = writeln!(out, "type :help to see the commands.");
            }
            other => {
                let _ = writeln!(out, "unknown command `:{}`. Type :help to see the commands.", other);
            }
        }
        Flow::Continue
    }

    /// The session's declarations alone, checked; prints errors when there are any.
    fn checked_session(&self, out: &mut dyn Write) -> Option<Checked> {
        let synth = Synth::build(&self.decls, &[], INPUT_NAME, None);
        let c = synth.check();
        if c.ok() {
            Some(c)
        } else {
            for d in c.user_diagnostics().filter(|d| d.is_error()) {
                let _ = writeln!(out, "{}", render_diag(&synth, &c, d));
            }
            None
        }
    }

    /// Add declarations parsed from `text`. Nothing changes if the result
    /// does not type-check. `from_file` skips `fn main` instead of rejecting.
    fn define(&mut self, text: &str, label: &str, from_file: bool, out: &mut dyn Write) {
        let mut next_id = 0u32;
        let parsed = parser::parse_module(text, SourceId(0), &mut next_id);
        if parsed.diagnostics.iter().any(|d| d.is_error()) {
            // `let x = 1; x + 1` reads like a declaration but is a block expression.
            if !from_file {
                let block = format!("{{\n{}\n}}", text);
                if parser::parse_expr_str(&block, SourceId(0), &mut next_id).is_ok() {
                    self.evaluate(&block, None, out);
                    return;
                }
            }
            let _ = write!(out, "{}", render_parse_errors(label, text, &parsed.diagnostics));
            return;
        }
        // v1.2 Wave 3: the REPL runs everything on the reference evaluator,
        // which cannot call C; refuse `extern "C"` before anything is defined.
        let is_extern = |k: &ItemKind| match k {
            ItemKind::Fn(f) => f.ext.is_some(),
            ItemKind::Type(t) => t.ext.is_some(),
            _ => false,
        };
        if parsed.module.items.iter().any(|i| is_extern(&i.kind)) {
            let _ = writeln!(
                out,
                "error[E_EVAL_FOREIGN]: the REPL runs on the reference evaluator, which cannot call foreign (`extern \"C\"`) code; declare externs in a package with a [native] table and run it natively (`ker run PACKAGE_DIR`). Nothing was defined."
            );
            return;
        }
        let mut fresh: Vec<Decl> = Vec::new();
        let mut prev = 0usize;
        for item in &parsed.module.items {
            let end = item.span.end.min(text.len()).max(prev);
            let item_text = text[prev..end].trim().to_string();
            prev = end;
            let (ns, kind) = item_kind(&item.kind);
            // An impl is named by its head: `impl Show[P]`.
            let name = item.kind.name();
            let name = if ns == "impl" { name.trim_start_matches("impl ").to_string() } else { name };
            if kind == "fn" && name == "main" {
                if from_file {
                    let _ = writeln!(out, "(skipped `fn main`: the REPL runs each expression you type as its own `main`)");
                    continue;
                }
                let _ = writeln!(out, "In the REPL there is no need for `fn main`: type the expression you would put inside it, and it runs right away.");
                return;
            }
            fresh.push(Decl::simple(ns, kind, name, item_text));
        }
        if fresh.is_empty() {
            let _ = writeln!(out, "(nothing to define)");
            return;
        }
        // Replace pre-existing same-named declarations in place (an `impl`
        // replaces the one with the same head); append the rest. Never
        // overwrite earlier items from the same input/file (so intra-file
        // duplicates remain errors or distinct tests), and never clobber
        // distinct `use` statements from the same module.
        let same_head = superseded_impls(&self.decls, &fresh);
        let mut cand = self.decls.clone();
        let base_len = cand.len();
        let mut used_slots = HashSet::new();
        let mut slots = Vec::new();
        let mut replaced = Vec::new();
        for (d, same_head) in fresh.iter().zip(same_head) {
            let found = match d.ns {
                "impl" => same_head.filter(|i| !used_slots.contains(i)),
                _ => cand[..base_len].iter().enumerate().position(|(idx, o)| {
                    !o.hidden && !used_slots.contains(&idx) && o.ns == d.ns && if d.ns == "use" { o.text == d.text } else { o.name == d.name }
                }),
            };
            match found {
                Some(i) => {
                    cand[i] = d.clone();
                    used_slots.insert(i);
                    slots.push(i);
                    replaced.push(true);
                }
                None => {
                    cand.push(d.clone());
                    slots.push(cand.len() - 1);
                    replaced.push(false);
                }
            }
        }
        let synth = Synth::build(&cand, &slots, label, None);
        let c = synth.check();
        if !c.ok() {
            for d in c.user_diagnostics().filter(|d| d.is_error()) {
                let _ = writeln!(out, "{}", render_diag(&synth, &c, d));
            }
            let n = c.user_diagnostics().filter(|d| d.is_error()).count();
            let _ = writeln!(out, "{} error(s); nothing was defined.", n);
            return;
        }
        // A replacement or a new definition that
        // shadows a prelude/imported symbol can break constants that already
        // exist (`let k = abs(-5)` after `fn abs` is defined to trap). Build
        // every global of the candidate session whenever any constant exists.
        if cand.iter().any(|d| matches!(d.kind, "let" | "var")) {
            match lower::lower_program(&c) {
                Ok(prog) => {
                    if let Err(e) = eval::init_globals_only(&prog) {
                        let _ = write!(out, "{}", render_trap(&synth, &c, &prog.sources, &e));
                        let _ = writeln!(out, "with this definition a top-level constant fails to initialize; nothing was defined.");
                        return;
                    }
                }
                Err(diags) => {
                    for d in &diags {
                        let _ = writeln!(out, "{}", render_diag(&synth, &c, d));
                    }
                    let _ = writeln!(out, "{} error(s); nothing was defined.", diags.len());
                    return;
                }
            }
        }
        let previous = std::mem::replace(&mut self.decls, cand);
        let mut lets_ok = true;
        for (d, was_replaced) in fresh.iter().zip(&replaced) {
            let verb = if *was_replaced { "redefined" } else { "defined" };
            match d.kind {
                "let" => {
                    if !self.evaluate(&d.name, Some(&d.name), out) {
                        lets_ok = false;
                    }
                }
                "fn" => {
                    let sig = entry_value(&c, &d.name).map(|id| tools::signature(&c, id)).unwrap_or_else(|| format!("fn {}", d.name));
                    let _ = writeln!(out, "{} {}", verb, sig);
                }
                "test" | "prop" => {
                    let _ = writeln!(out, "{} {} \"{}\" (run it with :test)", verb, d.kind, d.name);
                }
                "use" => {
                    let _ = writeln!(out, "using {}", d.name);
                }
                _ => {
                    let _ = writeln!(out, "{} {} {}", verb, d.kind, d.name);
                }
            }
        }
        if !lets_ok {
            self.decls = previous;
            let _ = writeln!(out, "a constant failed to evaluate; nothing was defined.");
            return;
        }
        let holes: Vec<&HoleGoal> = c.holes().iter().filter(|h| h.source == c.entry).filter(|h| synth.locate(h.span).is_some_and(|(ch, _)| ch.name == label)).collect();
        for h in &holes {
            let _ = writeln!(out, "{}", render_hole(&synth, &c, h));
        }
        if !holes.is_empty() {
            let _ = writeln!(out, "{} typed hole(s) left to fill; running code that reaches one stops with a hole trap.", holes.len());
        }
    }

    /// Evaluate an expression and print `value : Type` (or `name : Type =
    /// value` for a constant). Returns whether it ran to completion.
    fn evaluate(&mut self, expr: &str, let_name: Option<&str>, out: &mut dyn Write) -> bool {
        if !parses_as_body(expr, out) {
            return false;
        }
        let synth = Synth::build(&self.decls, &[], INPUT_NAME, Some(("main", expr)));
        let c = synth.check();
        if !c.ok() {
            for d in c.user_diagnostics().filter(|d| d.is_error()) {
                let _ = writeln!(out, "{}", render_diag(&synth, &c, d));
            }
            return false;
        }
        let input = synth.input_chunk().map(|ch| (ch.outer.0, ch.outer.1)).unwrap_or((0, 0));
        let holes: Vec<&HoleGoal> = c.holes().iter().filter(|h| h.source == c.entry && h.span.start >= input.0 && h.span.start < input.1).collect();
        if !holes.is_empty() {
            for h in &holes {
                let _ = writeln!(out, "{}", render_hole(&synth, &c, h));
            }
            let _ = writeln!(out, "fill in the hole(s) above to run this expression.");
            return false;
        }
        let ty = entry_value(&c, "main").and_then(|d| fn_result(&c, d)).map(|(t, _)| t).unwrap_or_else(|| "?".into());
        let prog = match lower::lower_program(&c) {
            Ok(p) => p,
            Err(diags) => {
                for d in &diags {
                    let _ = writeln!(out, "{}", render_diag(&synth, &c, d));
                }
                return false;
            }
        };
        let _ = out.flush();
        let result = if self.real_io {
            let mut host = StdHost::new();
            let r = eval::run_main_with(&prog, &mut host);
            let _ = io::stdout().flush();
            r
        } else {
            let mut host = CaptureHost::new();
            let r = eval::run_main_with(&prog, &mut host);
            let _ = out.write_all(host.stdout.as_bytes());
            r
        };
        match result {
            Ok(outcome) => {
                match let_name {
                    Some(n) => {
                        let _ = writeln!(out, "{} : {} = {}", n, ty, outcome.value);
                    }
                    None if ty == "Unit" => {}
                    None => {
                        let _ = writeln!(out, "{} : {}", outcome.value, ty);
                    }
                }
                true
            }
            Err(e) => {
                let _ = write!(out, "{}", render_trap(&synth, &c, &prog.sources, &e));
                false
            }
        }
    }

    /// `:doc name`: the signature and `///` documentation of a session
    /// definition (or the signature of a standard-library function).
    fn doc(&self, name: &str, out: &mut dyn Write) {
        use crate::resolve::DefKind;
        if name.is_empty() {
            let _ = writeln!(out, "usage: :doc <name>   (for example  :doc map)");
            return;
        }
        let c = Synth::build(&self.decls, &[], INPUT_NAME, None).check();
        let def = |user: bool| c.resolved.defs.iter().rev().find(|d| d.is_std != user && d.name == name && matches!(d.kind, DefKind::Fn | DefKind::Let));
        if let Some(d) = self.decls.iter().rev().find(|d| !d.hidden && d.name == name) {
            let docs: Vec<&str> = d.display.lines().map(str::trim).take_while(|l| l.starts_with("///")).map(|l| l.trim_start_matches("///").trim()).collect();
            let sig = match def(true) {
                Some(x) if c.ok() && x.kind == DefKind::Fn => tools::signature(&c, x.id),
                _ => {
                    let decl = d.display.lines().map(str::trim).find(|l| !l.starts_with("///")).unwrap_or("");
                    decl.split_once('{').map(|(h, _)| h.trim_end()).unwrap_or(decl).to_string()
                }
            };
            let _ = writeln!(out, "{}", sig);
            if docs.is_empty() {
                let _ = writeln!(out, "  (no documentation: add `///` lines before the declaration)");
            } else {
                for l in docs {
                    let _ = writeln!(out, "  {}", l);
                }
            }
            return;
        }
        match def(false) {
            Some(x) if x.kind == DefKind::Fn => {
                let module = x.qualified.rsplit_once("::").map(|(m, _)| m).unwrap_or("std");
                let _ = writeln!(out, "fn {}  (from {})", tools::signature(&c, x.id).trim_start_matches("fn "), module);
            }
            _ => {
                let _ = writeln!(out, "nothing named `{}` is defined in this session or the standard library.", name);
            }
        }
    }

    /// `:type`: an expression's type and effect row, without running it.
    fn type_of(&self, expr: &str, out: &mut dyn Write) {
        self.type_or_effects(expr, false, out)
    }

    /// `:type` (the type and effects) or `:effects` (the effect row only).
    fn type_or_effects(&self, expr: &str, effects_only: bool, out: &mut dyn Write) {
        if !parses_as_body(expr, out) {
            return;
        }
        let synth = Synth::build(&self.decls, &[], INPUT_NAME, Some((TYPE_FN, expr)));
        let c = synth.check();
        if !c.ok() {
            for d in c.user_diagnostics().filter(|d| d.is_error()) {
                let _ = writeln!(out, "{}", render_diag(&synth, &c, d));
            }
            return;
        }
        if effects_only {
            match entry_value(&c, TYPE_FN).and_then(|d| fn_result(&c, d)) {
                Some((_, row)) if row != "{}" => {
                    let _ = writeln!(out, "{} ! {}", expr, row);
                }
                Some(_) => {
                    let _ = writeln!(out, "{} is pure (no effects)", expr);
                }
                None => {
                    let _ = writeln!(out, "could not work out the effects of `{}`.", expr);
                }
            }
            return;
        }
        // A named function shows its declared signature, parameter names included.
        if is_identifier(expr) {
            if let Some(d) = entry_value(&c, expr) {
                if c.resolved.fn_decl(d).is_some() {
                    let _ = writeln!(out, "{}", tools::signature(&c, d));
                    return;
                }
            }
        }
        match entry_value(&c, TYPE_FN).and_then(|d| fn_result(&c, d)) {
            Some((ty, row)) if row != "{}" => {
                let _ = writeln!(out, "{} : {} ! {}", expr, ty, row);
            }
            Some((ty, _)) => {
                let _ = writeln!(out, "{} : {}", expr, ty);
            }
            None => {
                let _ = writeln!(out, "could not work out the type of `{}`.", expr);
            }
        }
    }

    /// `:effects` alone: the effects this session declares and the ones the
    /// runtime provides.
    fn list_effects(&self, out: &mut dyn Write) {
        let _ = writeln!(out, "provided by the runtime: Console (Stdout, Stderr, Stdin), FS (ReadFS, WriteFS), Clock, Rand, RuntimeStats");
        let Some(c) = self.checked_session(out) else { return };
        let r = &c.resolved;
        let mut any = false;
        for e in r.effects.iter().filter(|e| e.module == r.entry_module()) {
            let ops: Vec<String> = e.ops.iter().map(|o| r.op(*o).name.clone()).collect();
            let _ = writeln!(out, "{}effect {} {{ {} }}", if e.is_cap { "cap " } else { "" }, e.name, ops.join(", "));
            any = true;
        }
        if !any {
            let _ = writeln!(out, "(this session declares no effects)");
        }
    }

    /// `:test [filter]`: run the session's tests and props.
    fn test(&self, filter: &str, out: &mut dyn Write) {
        let Some(c) = self.checked_session(out) else { return };
        let prog = match lower::lower_program(&c) {
            Ok(p) => p,
            Err(diags) => {
                let synth = Synth::build(&self.decls, &[], INPUT_NAME, None);
                for d in &diags {
                    let _ = writeln!(out, "{}", render_diag(&synth, &c, d));
                }
                return;
            }
        };
        let mut opts = TestOptions {
            replay: eval::Replay::Repl,
            live_itests: true,
            ..TestOptions::default()
        };
        // `[--seed N] [--samples N] [--in SOURCE] [--exact] [name]`: the replay hint's shape.
        let mut rest = filter.trim();
        loop {
            let (word, after) = rest.split_once(char::is_whitespace).map(|(w, a)| (w, a.trim_start())).unwrap_or((rest, ""));
            let (num, after_num) = after.split_once(char::is_whitespace).map(|(w, a)| (w, a.trim_start())).unwrap_or((after, ""));
            match word {
                "--exact" => opts.exact = true,
                "--in" if !num.is_empty() => {
                    opts.in_source = Some(num.to_string());
                    rest = after_num;
                    continue;
                }
                "--seed" | "--samples" => {
                    let parsed = if word == "--seed" { num.parse::<u64>().ok().map(|n| opts.seed = n) } else { num.parse::<u32>().ok().filter(|n| *n > 0).map(|n| opts.samples = n) };
                    if parsed.is_none() {
                        let _ = writeln!(out, "usage: :test [--seed N] [--samples N] [--in SOURCE] [--exact] [name]   ({} needs a positive number)", word);
                        return;
                    }
                    rest = after_num;
                    continue;
                }
                _ => break,
            }
            rest = after;
        }
        opts.filter = (!rest.is_empty()).then(|| rest.to_string());
        if let Some(msg) = opts.unknown_in_source(&prog.sources) {
            let _ = writeln!(out, "{msg}");
            return;
        }
        let report = eval::run_tests(&prog, &opts);
        if report.outcomes.is_empty() && report.setup_error.is_none() {
            match &opts.filter {
                Some(f) => {
                    let _ = writeln!(out, "no test or prop {} `{}`", if opts.exact { "is named" } else { "matches" }, f);
                }
                None => {
                    let _ = writeln!(out, "no tests defined yet; add one with  test \"name\" {{ assert 1 + 1 == 2 }}");
                }
            }
            return;
        }
        let _ = write!(out, "{}", report.render(&prog.sources, None));
    }
}

/// A source of input lines for [`run_session`].
pub trait LineSource {
    /// Read one line (including its newline) into `buf`; `Ok(0)` at end of input.
    fn next_line(&mut self, buf: &mut String) -> io::Result<usize>;
}

impl<R: BufRead> LineSource for R {
    fn next_line(&mut self, buf: &mut String) -> io::Result<usize> {
        self.read_line(buf)
    }
}

/// Reads the process's stdin one line at a time without holding its lock
/// between lines, so programs run by the REPL can read stdin too.
struct StdinLines;

impl LineSource for StdinLines {
    fn next_line(&mut self, buf: &mut String) -> io::Result<usize> {
        io::stdin().read_line(buf)
    }
}

/// How [`run_session`] talks to the user.
#[derive(Clone, Copy, Debug)]
pub struct SessionOptions {
    /// Programs use the real console, filesystem and clock.
    pub real_io: bool,
    /// Print the `ker>` / `...>` prompts.
    pub prompts: bool,
    /// Print the welcome banner and the goodbye line.
    pub banner: bool,
}

/// Drive a REPL over `input`, writing everything to `out`. Returns the exit code.
pub fn run_session(input: &mut dyn LineSource, out: &mut dyn Write, opts: SessionOptions) -> i32 {
    let mut repl = if opts.real_io { Repl::with_real_io() } else { Repl::new() };
    if opts.banner {
        let _ = writeln!(out, "Ker {} REPL. Type an expression to evaluate it, :help for help, :quit to leave.", env!("CARGO_PKG_VERSION"));
    }
    let mut buf = String::new();
    loop {
        if opts.prompts {
            let _ = write!(out, "{}", if buf.is_empty() { "ker> " } else { "...> " });
        }
        let _ = out.flush();
        let mut line = String::new();
        match input.next_line(&mut line) {
            Ok(0) => {
                if !buf.trim().is_empty() {
                    repl.submit(&buf, out);
                }
                if opts.banner {
                    let _ = writeln!(out, "\nbye!");
                }
                let _ = out.flush();
                return 0;
            }
            Ok(_) => {}
            Err(e) => {
                let _ = writeln!(out, "error: could not read input: {}", e);
                return 2;
            }
        }
        let blank = line.trim().is_empty();
        if buf.is_empty() && blank {
            continue;
        }
        buf.push_str(&line);
        // Leading `///` doc comments wait for the declaration they document.
        if !blank && (Repl::needs_more(&buf) || only_doc_comments(&buf)) {
            continue;
        }
        let flow = repl.submit(&buf, out);
        buf.clear();
        if flow == Flow::Quit {
            if opts.banner {
                let _ = writeln!(out, "bye!");
            }
            let _ = out.flush();
            return 0;
        }
    }
}

/// True when every non-blank line of `buf` is a `///` doc comment: the
/// declaration it documents is still to come.
fn only_doc_comments(buf: &str) -> bool {
    let mut lines = buf.lines().map(str::trim).filter(|l| !l.is_empty()).peekable();
    lines.peek().is_some() && lines.all(|l| l.starts_with("///"))
}

/// Start the interactive REPL on the real terminal; returns the exit code.
pub fn run_repl() -> i32 {
    let interactive = io::stdin().is_terminal();
    let mut out = io::stdout();
    run_session(&mut StdinLines, &mut out, SessionOptions { real_io: true, prompts: interactive, banner: interactive })
}

/// Alias for [`run_repl`].
pub fn run() -> i32 {
    run_repl()
}
