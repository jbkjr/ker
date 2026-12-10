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

use std::io::{self, BufRead, IsTerminal, Write};

use crate::ast::ItemKind;
use crate::diag::{Diagnostic, HoleGoal};
use crate::driver::{self, Checked};
use crate::eval::{self, CaptureHost, EvalError, StdHost, TestOptions};
use crate::lexer::{lex, Kw, Tok};
use crate::lower;
use crate::parser;
use crate::resolve::{DefId, ValueRef};
use crate::span::{SourceId, SourceMap, Span};
use crate::tools;
use crate::types::{Ty, TyPrinter};

/// File name the synthesized session program is checked under.
const SESSION_FILE: &str = "<repl>";
/// Display name for the text the user just typed.
const INPUT_NAME: &str = "<input>";
/// Wrapper used by `:type`, so the expression may perform any effect.
const TYPE_FN: &str = "repl_type_query_";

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
  :test [--seed N] [--exact] [name]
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
    /// Keyword shown to the user: `fn`, `let`, `type`, ...
    kind: &'static str,
    name: String,
    text: String,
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
    text: String,
    /// The chunk is an expression wrapped in the synthesized `main`.
    expr: bool,
}

/// The session's declarations (plus an optional wrapped expression) as one
/// checkable program, with a map back to the user's text.
struct Synth {
    text: String,
    chunks: Vec<Chunk>,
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
            chunks.push(Chunk { start, end, outer: (start, end + 1), name, text: d.text.clone(), expr: false });
        }
        if let Some((func, input)) = tail {
            let outer_start = text.len();
            text.push_str(&format!("fn {}() {{\n", func));
            let start = text.len();
            text.push_str(input);
            let end = text.len();
            text.push_str("\n}\n");
            chunks.push(Chunk { start, end, outer: (outer_start, text.len()), name: INPUT_NAME.to_string(), text: input.to_string(), expr: true });
        }
        Synth { text, chunks }
    }

    fn check(&self) -> Checked {
        driver::check_str(SESSION_FILE, &self.text)
    }

    /// The chunk a span of the synthesized program belongs to, and the span
    /// re-based onto the chunk's own text.
    fn locate(&self, span: Span) -> Option<(&Chunk, Span)> {
        let ch = self.chunks.iter().find(|ch| span.start >= ch.outer.0 && span.start < ch.outer.1.max(ch.outer.0 + 1))?;
        let local = if span.start >= ch.start && span.start <= ch.end {
            Span::new(span.start - ch.start, span.end.clamp(span.start, ch.end) - ch.start)
        } else {
            Span::new(0, ch.text.len())
        };
        Some((ch, local))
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
        .filter(|r| r.start >= ch.start && r.end <= ch.end)
        .map(|r| {
            let mut r = r.clone();
            r.start -= ch.start;
            r.end -= ch.start;
            r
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
            // The synthesized wrappers are not something the user can call.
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
    Expr,
}

/// `var name = value` alone (one statement): a session variable.
fn session_var(text: &str) -> Option<(&str, &str)> {
    let rest = text.strip_prefix("var ")?.trim_start();
    let (name, value) = rest.split_once('=')?;
    let name = name.split(':').next()?.trim();
    if !is_identifier(name) || value.contains(';') || value.trim().is_empty() {
        return None;
    }
    Some((name, value.trim()))
}

/// `name = rhs` or `name op= rhs` (one statement, a plain name).
fn split_assignment(text: &str) -> Option<(&str, Option<char>, &str)> {
    let i = text.find('=')?;
    let (lhs, rhs) = (&text[..i], &text[i + 1..]);
    if rhs.starts_with('=') || text.contains(';') {
        return None;
    }
    let lhs = lhs.trim_end();
    let (name, op) = match lhs.chars().last()? {
        c @ ('+' | '-' | '*' | '/') => (lhs[..lhs.len() - 1].trim(), Some(c)),
        _ => (lhs, None),
    };
    if !is_identifier(name) || rhs.trim().is_empty() {
        return None;
    }
    Some((name, op, rhs.trim()))
}

/// Does `text` parse as an expression, or as the statements of a block
/// (`var x = 1; x += 1; x`)? Prints the expression's parse errors if not.
fn parses_as_body(text: &str, out: &mut dyn Write) -> bool {
    let mut next_id = 0u32;
    match parser::parse_expr_str(text, SourceId(0), &mut next_id) {
        Ok(_) => true,
        Err(diags) => {
            let mut next_id = 0u32;
            if parser::parse_expr_str(&format!("{{\n{}\n}}", text), SourceId(0), &mut next_id).is_ok() {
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
        _ => InputKind::Expr,
    }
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
        Repl { decls: Vec::new(), real_io: false }
    }

    /// A session whose programs use the real console, filesystem and clock.
    pub fn with_real_io() -> Repl {
        Repl { decls: Vec::new(), real_io: true }
    }

    /// Names of the accumulated declarations, as `kind name`.
    pub fn definitions(&self) -> Vec<String> {
        self.decls.iter().map(|d| format!("{} {}", d.kind, d.name)).collect()
    }

    /// Whether `text` is unfinished: an open bracket or string, or an
    /// expression/declaration that stops short (`1 +`, `fn f(x) -> Int`).
    pub fn needs_more(text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            return false;
        }
        let mut depth = 0i64;
        let mut in_str = false;
        let mut chars = trimmed.chars().peekable();
        while let Some(c) = chars.next() {
            if in_str {
                match c {
                    '\\' => {
                        chars.next();
                    }
                    '"' => in_str = false,
                    _ => {}
                }
                continue;
            }
            match c {
                '"' => in_str = true,
                '/' if chars.peek() == Some(&'/') => {
                    while chars.peek().is_some_and(|&n| n != '\n') {
                        chars.next();
                    }
                }
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                _ => {}
            }
        }
        if in_str || depth > 0 {
            return true;
        }
        if depth < 0 {
            return false;
        }
        let mut next_id = 0u32;
        match classify(trimmed) {
            InputKind::Decl => errors_at_end(trimmed, &parser::parse_module(trimmed, SourceId(0), &mut next_id).diagnostics),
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
        if let Some((name, value)) = session_var(text) {
            // A session `var` is a constant redefined by each assignment.
            self.define(&format!("let {} = {}", name, value), INPUT_NAME, false, out);
            return Flow::Continue;
        }
        if let Some(def) = self.var_assignment(text) {
            self.define(&def, INPUT_NAME, false, out);
            return Flow::Continue;
        }
        match classify(text) {
            InputKind::Decl => self.define(text, INPUT_NAME, false, out),
            InputKind::Expr => {
                self.evaluate(text, None, out);
            }
        }
        Flow::Continue
    }

    /// `x = e` / `x += e` on a session constant: its new definition, the
    /// old one's expression updated in place.
    fn var_assignment(&self, text: &str) -> Option<String> {
        let (lhs, op, rhs) = split_assignment(text)?;
        let d = self.decls.iter().find(|d| d.kind == "let" && d.name == lhs)?;
        let old = d.text.split_once('=').map(|(_, v)| v.trim())?;
        Some(match op {
            None => format!("let {} = {}", lhs, rhs),
            Some(op) => format!("let {} = {{\n  var v = ({})\n  v {}= ({})\n  v\n}}", lhs, old, op, rhs),
        })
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
                if self.decls.is_empty() {
                    let _ = writeln!(out, "(nothing defined yet)");
                }
                for d in &self.decls {
                    let _ = writeln!(out, "{}\n", d.text);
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
                let n = self.decls.len();
                self.decls.clear();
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
            let name = item.kind.name();
            if kind == "fn" && name == "main" {
                if from_file {
                    let _ = writeln!(out, "(skipped `fn main`: the REPL runs each expression you type as its own `main`)");
                    continue;
                }
                let _ = writeln!(out, "In the REPL there is no need for `fn main`: type the expression you would put inside it, and it runs right away.");
                return;
            }
            fresh.push(Decl { ns, kind, name, text: item_text });
        }
        if fresh.is_empty() {
            let _ = writeln!(out, "(nothing to define)");
            return;
        }
        // Replace same-named declarations in place; append the rest.
        let mut cand = self.decls.clone();
        let mut slots = Vec::new();
        let mut replaced = Vec::new();
        for d in &fresh {
            match cand.iter().position(|o| o.ns == d.ns && o.name == d.name) {
                Some(i) => {
                    cand[i] = d.clone();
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
        // Review C6: a replacement can break constants that already exist
        // (`let k = f(1)` after `f` is redefined to trap). Build every global
        // of the candidate session before committing anything.
        if replaced.iter().any(|r| *r) || fresh.iter().any(|d| d.kind == "let") {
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
        if let Some(d) = self.decls.iter().rev().find(|d| d.name == name) {
            let docs: Vec<&str> = d.text.lines().map(str::trim).take_while(|l| l.starts_with("///")).map(|l| l.trim_start_matches("///").trim()).collect();
            let sig = match def(true) {
                Some(x) if c.ok() && x.kind == DefKind::Fn => tools::signature(&c, x.id),
                _ => {
                    let decl = d.text.lines().map(str::trim).find(|l| !l.starts_with("///")).unwrap_or("");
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
        let mut opts = TestOptions { repl_replay: true, prop_param_names: eval::prop_param_names(&c), ..TestOptions::default() };
        // `[--seed N] [--samples N] [--exact] [name]`: the replay hint's shape.
        let mut rest = filter.trim();
        loop {
            let (word, after) = rest.split_once(char::is_whitespace).map(|(w, a)| (w, a.trim_start())).unwrap_or((rest, ""));
            let (num, after_num) = after.split_once(char::is_whitespace).map(|(w, a)| (w, a.trim_start())).unwrap_or((after, ""));
            match word {
                "--exact" => opts.exact = true,
                "--seed" | "--samples" => {
                    let parsed = if word == "--seed" { num.parse::<u64>().ok().map(|n| opts.seed = n) } else { num.parse::<u32>().ok().filter(|n| *n > 0).map(|n| opts.samples = n) };
                    if parsed.is_none() {
                        let _ = writeln!(out, "usage: :test [--seed N] [--samples N] [--exact] [name]   ({} needs a positive number)", word);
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
