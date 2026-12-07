//! Emit C from verified ownership trees.
//!
//! Every IR local is a C variable of type `V` (two words, passed and
//! returned in registers). Ordinary functions take their captures and
//! parameters as C parameters (`kf_N(Ev *, V, V, ...)`); functions used as
//! closures also get an array-ABI thunk (`ku_N`), and handler clauses use
//! the clause ABI (`kc_N(Ev *, V *args, V *state)`).
//!
//! Ownership is precise and explicit: each fallible operation is followed
//! by an exceptional exit that drops exactly the locals owned at that point
//! and frees pending reuse tokens. The owned set is replayed from the
//! ownership tree exactly as `verify_ir` checks it, so moves need no
//! zeroing and there is no shared cleanup epilogue. Scalar-typed locals
//! (`Int`, `Float`, `Bool`, `Unit`) are never dup'd or dropped.
//!
//! Stack use is bounded and accounted for. Operand arrays live in their own
//! block and hold at most [`STACK_OPERANDS`] values when they build a heap
//! cell (larger tuples, arrays, records and closures are initialized in
//! place in the cell), and every function carries a conservative bound on
//! its C frame ([`frame_bytes`]) that its stack check and the runtime's
//! stack margin both use. A `let` chain is emitted in a loop, and a long
//! straight-line run of statements is cut into basic blocks of bounded
//! size ([`BLOCK_STATEMENTS`]) so that unoptimized C compiles in linear
//! time.
use super::{effect_pass::Analysis, perceus::*, runtime_c::RUNTIME, NativeError, NativeOptions};
use crate::core_ir::*;
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

fn quote(s: &str) -> String {
    // Exactly three octal digits per byte: no token-pasting, trigraphs,
    // identifier injection or dependence on the execution character set.
    format!(
        "\"{}\"",
        s.bytes()
            .map(|b| format!("\\{:03o}", b))
            .collect::<String>()
    )
}
fn int_lit(i: i64) -> String {
    if i == i64::MIN {
        "INT64_MIN".into()
    } else {
        format!("INT64_C({i})")
    }
}
fn float_lit(f: f64) -> String {
    if f.is_nan() {
        "NAN".into()
    } else if f == f64::INFINITY {
        "INFINITY".into()
    } else if f == f64::NEG_INFINITY {
        "(-INFINITY)".into()
    } else {
        format!("{f:.17e}")
    }
}
fn unsupported(f: &Function, why: impl std::fmt::Display) -> NativeError {
    NativeError {
        code: "E_NATIVE_UNSUPPORTED".into(),
        message: format!("native back end cannot compile {}: {why}", f.name),
        source: Some(f.source),
        span: Some(f.span),
    }
}

/// String literals live in static `KtLit` records (a `V` holds a pointer).
#[derive(Default)]
struct Lits {
    index: HashMap<String, usize>,
    decls: String,
}
impl Lits {
    fn get(&mut self, s: &str) -> String {
        if let Some(i) = self.index.get(s) {
            return format!("kt_s{i}");
        }
        let i = self.index.len();
        self.index.insert(s.to_string(), i);
        writeln!(self.decls, "static const KtLit kt_s{i} = {{{}, {}}};", s.len(), quote(s)).unwrap();
        format!("kt_s{i}")
    }
}

#[derive(Clone, Copy)]
enum Dest {
    Return,
    Assign(LocalId),
}
/// What is owned at the current program point (as in `verify_ir`).
#[derive(Clone, Default)]
struct St {
    /// Owned locals that need a `kt_drop` (scalar-typed ones are left out:
    /// they own nothing, and an exit lists every local kept here).
    live: Live,
    tokens: BTreeSet<LocalId>,
    /// Tokens pending in enclosing contexts of a nested expression.
    outer: BTreeSet<LocalId>,
}

struct Emit<'a> {
    p: &'a Program,
    a: &'a Analysis,
    f: &'a Function,
    lits: &'a mut Lits,
    types: Vec<Option<IrType>>,
    used: BTreeSet<LocalId>,
    out: String,
    serial: usize,
    /// Bytes of emitted C that can take stack space, and the number of
    /// `perform` sites: see [`frame_bytes`].
    text: usize,
    performs: usize,
    /// Statements emitted since the last forced basic-block boundary.
    run: usize,
    has_state: bool,
    has_loop: bool,
    /// Tokens produced by splitting a constructor: (type, tag, bindings).
    split_tokens: HashMap<LocalId, (TypeIdx, u32, Vec<Option<LocalId>>)>,
}

/// Operand arrays of at most this many values are built on the C stack;
/// a larger tuple, array, record or closure is initialized in its cell.
const STACK_OPERANDS: usize = 16;
/// Leaf functions with a frame bound up to this size need no stack check:
/// the runtime's stack margin covers one such frame below any checked one.
const UNCHECKED_LEAF_FRAME: usize = 16 << 10;
/// The most stack kept in reserve for frames (beyond this, a function too
/// large to fit simply fails its own stack check).
const MAX_STACK_EXTRA: usize = 1 << 30;
/// Straight-line statements emitted before a basic-block boundary is
/// forced. Unoptimized compilation is quadratic in the length of a basic
/// block (clang's instruction selector moves every constant and stack
/// address next to its first use by scanning the block), so 15,000
/// non-trapping `let`s in one block took over five seconds to compile.
const BLOCK_STATEMENTS: usize = 32;
/// Stack bytes allowed for each byte of C emitted into a function body.
/// Everything that takes stack space there is written out: a variable, an
/// operand array, a temporary for a call, a value the unoptimized register
/// allocator spills around a sanitizer check. Measured over the test
/// corpus and construct stress programs, the worst case is 1.9 bytes of
/// frame per byte of text (unoptimized with both sanitizers); optimized
/// code needs a small fraction of that.
const FRAME_BYTES_PER_TEXT_BYTE: usize = 4;
/// Stack bytes allowed for a `perform`, beyond its text: `kt_perform` is
/// always inlined, with its argument buffer and its own variables
/// (measured: at most 1.3 KiB a site, unoptimized with both sanitizers).
const FRAME_BYTES_PER_PERFORM: usize = 2560;

/// A conservative bound on a function's C stack frame at any optimization
/// level and under the sanitizers, from the text of its body (static
/// tables excluded) and its `perform` sites, plus a page for saved
/// registers, alignment and inlined runtime helpers. Rounded to a page so
/// the stack check compares against a simple constant.
fn frame_bytes(text: usize, performs: usize) -> usize {
    text.saturating_mul(FRAME_BYTES_PER_TEXT_BYTE)
        .saturating_add(performs.saturating_mul(FRAME_BYTES_PER_PERFORM))
        .saturating_add(4096)
        .saturating_add(4095)
        & !4095
}

fn mark_used(u: &Use, out: &mut BTreeSet<LocalId>) {
    if let Use::Move(l) | Use::Dup(l) = u {
        out.insert(*l);
    }
}
/// Locals the emitted code reads as operands or scrutinees.
fn collect_used(mut e: &Expr, out: &mut BTreeSet<LocalId>) {
    loop {
        match &e.node {
            Node::Return(u) => mark_used(u, out),
            Node::Loop(us, _) | Node::Resume(us, _) => us.iter().for_each(|u| mark_used(u, out)),
            Node::Let {
                operands,
                nested,
                body,
                ..
            } => {
                operands.iter().for_each(|u| mark_used(u, out));
                if let Some((n, _)) = nested {
                    collect_used(n, out);
                }
                e = body;
                continue;
            }
            Node::Switch {
                scrut,
                arms,
                default,
            } => {
                if let Atom::Local(l) = scrut {
                    out.insert(*l);
                }
                for a in arms {
                    collect_used(&a.body, out);
                }
                if let Some(d) = default {
                    collect_used(d, out);
                }
            }
            Node::Trap(_) => {}
        }
        // Drops are not uses: a dropped scalar emits nothing, and a dropped
        // heap value's `kt_drop` already references it.
        return;
    }
}

fn is_leaf(mut e: &IrExpr) -> bool {
    loop {
        match e {
            IrExpr::Let { rhs, body, .. } => {
                match rhs {
                    IrRhs::CallDirect { .. }
                    | IrRhs::CallIndirect { .. }
                    | IrRhs::Perform { .. }
                    | IrRhs::Handle(_) => return false,
                    IrRhs::Expr(inner) if !is_leaf(inner) => return false,
                    _ => {}
                }
                e = body;
            }
            IrExpr::Switch { arms, default, .. } => {
                return arms.iter().all(|a| is_leaf(&a.body))
                    && default.as_ref().is_none_or(|d| is_leaf(d));
            }
            _ => return true,
        }
    }
}

impl Emit<'_> {
    fn line(&mut self, s: impl AsRef<str>) {
        let s = s.as_ref();
        // A static table is not on the stack.
        if !s.starts_with("static ") {
            self.text += s.len() + 1;
        }
        writeln!(self.out, "{s}").unwrap();
    }
    /// Count a straight-line statement, ending the C basic block when it
    /// has grown to [`BLOCK_STATEMENTS`]. The jump to the next statement
    /// costs nothing once optimized.
    fn statement(&mut self) {
        self.run += 1;
        if self.run >= BLOCK_STATEMENTS {
            self.run = 0;
            let n = self.fresh();
            self.line(format!("goto ktb{n}; ktb{n}:;"));
        }
    }
    fn fresh(&mut self) -> usize {
        self.serial += 1;
        self.serial
    }
    fn scalar(&self, l: LocalId) -> bool {
        matches!(self.types.get(l.index()), Some(Some(t)) if t.is_scalar())
    }
    fn atom(&mut self, a: &Atom) -> String {
        match a {
            Atom::Local(l) => format!("l{}", l.0),
            Atom::Global(g) => format!("kg[{}]", g.0),
            Atom::Int(i) => format!("kt_int({})", int_lit(*i)),
            Atom::Float(f) => format!("kt_float({})", float_lit(*f)),
            Atom::Bool(b) => format!("kt_bool({})", *b as u8),
            Atom::Str(s) => format!("kt_lit(&{})", self.lits.get(s)),
            Atom::Unit => "kt_unit()".into(),
        }
    }
    /// The owned (non-scalar) members of a set of locals.
    fn heap(&self, ls: impl IntoIterator<Item = LocalId>) -> Live {
        ls.into_iter().filter(|l| !self.scalar(*l)).collect()
    }
    /// An owned value for the operand (moves transfer, dups retain).
    fn own(&mut self, u: &Use) -> String {
        match u {
            Use::Move(l) => format!("l{}", l.0),
            Use::Dup(l) if self.scalar(*l) => format!("l{}", l.0),
            Use::Dup(l) => format!("kt_dup(l{})", l.0),
            Use::Constant(a @ Atom::Global(_)) => format!("kt_dup({})", self.atom(a)),
            Use::Constant(a) => self.atom(a),
        }
    }
    /// A borrowed view; `release` afterwards drops the moved operands.
    fn borrow(&mut self, u: &Use) -> String {
        match u {
            Use::Move(l) | Use::Dup(l) => format!("l{}", l.0),
            Use::Constant(a) => self.atom(a),
        }
    }
    fn int(&mut self, u: &Use) -> String {
        match u {
            Use::Constant(Atom::Int(i)) => int_lit(*i),
            u => format!("{}.u.i", self.borrow(u)),
        }
    }
    fn float(&mut self, u: &Use) -> String {
        match u {
            Use::Constant(Atom::Float(f)) => float_lit(*f),
            u => format!("{}.u.f", self.borrow(u)),
        }
    }
    fn release(&mut self, us: &[Use]) {
        for u in us {
            if let Use::Move(l) = u {
                if !self.scalar(*l) {
                    self.line(format!("kt_drop(l{});", l.0));
                }
            }
        }
    }
    /// Bind `v` to `call(array)`, where `array` names the owned operands
    /// in a stack array (`NULL` when there are none). The array lives in a
    /// block of its own, so the C compiler can share its slot with those
    /// of the function's other call sites.
    fn with_operands(&mut self, v: &str, us: &[Use], call: impl FnOnce(&str) -> String) {
        if us.is_empty() {
            let c = call("NULL");
            self.line(format!("V {v} = {c};"));
            return;
        }
        let vals: Vec<String> = us.iter().map(|u| self.own(u)).collect();
        let c = call("kt_t");
        self.line(format!("V {v};"));
        self.line(format!(
            "{{ V kt_t[{}] = {{{}}}; {v} = {c}; }}",
            vals.len(),
            vals.join(", ")
        ));
    }
    /// A static initializer for a constant operand of a large cell.
    fn constant(&mut self, a: &Atom) -> Option<String> {
        Some(match a {
            Atom::Int(i) => format!("{{K_INT, {{.i = {}}}}}", int_lit(*i)),
            Atom::Float(f) => format!("{{K_FLOAT, {{.f = {}}}}}", float_lit(*f)),
            Atom::Bool(b) => format!("{{K_BOOL, {{.i = {}}}}}", *b as u8),
            Atom::Str(s) => format!("{{K_LITERAL, {{.lit = &{}}}}}", self.lits.get(s)),
            Atom::Unit => "{K_UNIT, {0}}".into(),
            Atom::Local(_) | Atom::Global(_) => return None,
        })
    }
    /// Bind `v` to a new tuple, array, record or closure cell holding the
    /// owned operands (`labels` or `func` complete a record or a closure).
    ///
    /// A cell too large for a stack operand array is filled in place, so
    /// its size reaches neither the C stack nor the C compiler as one huge
    /// automatic initializer: constants are copied from a static table and
    /// each remaining field is stored from its variable (no call result is
    /// stored, so even unoptimized code needs no temporary per field).
    fn cell(&mut self, v: &str, kind: &str, us: &[Use], labels: &str, func: &str) {
        let n = us.len();
        if n <= STACK_OPERANDS {
            self.with_operands(v, us, |arr| {
                format!("kt_construct({kind}, 0, 0, {n}, {arr}, {labels}, {func})")
            });
            return;
        }
        let init = match kind {
            "H_RECORD" => format!(" kt_h->x.labels = {labels};"),
            "H_CLOSURE" => format!(" kt_h->x.fn = {func};"),
            _ => String::new(),
        };
        let mut table = Vec::with_capacity(n);
        let mut stores = Vec::new();
        for (i, u) in us.iter().enumerate() {
            let (src, retain) = match u {
                Use::Constant(a) => match self.constant(a) {
                    Some(c) => {
                        table.push(c);
                        continue;
                    }
                    None => (self.atom(a), true),
                },
                Use::Move(l) => (format!("l{}", l.0), false),
                Use::Dup(l) => (format!("l{}", l.0), !self.scalar(*l)),
            };
            table.push("{0}".into());
            stores.push(if retain {
                format!("kt_h->data[{i}] = {src}; kt_retain({src});")
            } else {
                format!("kt_h->data[{i}] = {src};")
            });
        }
        self.line(format!("V {v};"));
        self.line(format!("{{ H *kt_h = kt_alloc({kind}, {n}); kt_h->n = {n};{init}"));
        if stores.len() < n {
            self.line(format!(
                "static const V kt_k[{n}] = {{{}}};",
                table.join(", ")
            ));
            self.line("memcpy(kt_h->data, kt_k, sizeof kt_k);");
        }
        for s in stores {
            self.line(s);
            self.statement();
        }
        self.line(format!("{v} = kt_heap(kt_h); }}"));
    }
    fn labels(&mut self, names: &[&String]) -> String {
        if names.is_empty() {
            return "NULL".into();
        }
        let id = self.fresh();
        self.line(format!(
            "static const char *const kt_l{id}[{}] = {{{}}};",
            names.len(),
            names.iter().map(|n| quote(n)).collect::<Vec<_>>().join(", ")
        ));
        format!("kt_l{id}")
    }
    /// Leave the function with `value`, releasing everything owned here.
    fn exit(&self, value: &str, st: &St) -> String {
        let mut s = String::from("{ ");
        for l in &st.live {
            write!(s, "kt_drop(l{}); ", l.0).unwrap();
        }
        for t in st.tokens.union(&st.outer) {
            write!(s, "kt_free_token(ktok{}); ", t.0).unwrap();
        }
        write!(s, "return {value}; }}").unwrap();
        s
    }
    /// Emit an expression. A `let` chain is emitted in a loop; only nested
    /// expressions and switch arms recurse.
    fn expr(&mut self, mut e: &Expr, dest: Dest, mut st: St) -> Result<(), NativeError> {
        loop {
            for l in &e.drops {
                st.live.remove(l);
                if !self.scalar(*l) {
                    self.line(format!("kt_drop(l{});", l.0));
                }
            }
            if let Some(DropReuse(l, t, n)) = e.drop_reuse {
                st.live.remove(&l);
                st.tokens.insert(t);
                self.line(format!("H *ktok{} = kt_drop_reuse(l{}, {n});", t.0, l.0));
            }
            match &e.node {
                Node::Return(u) => {
                    let v = self.own(u);
                    match dest {
                        Dest::Return => self.line(format!("return {v};")),
                        Dest::Assign(x) => self.line(format!("l{} = {v};", x.0)),
                    }
                }
                Node::Resume(us, _) => {
                    if !matches!(dest, Dest::Return) || !self.has_state || !(2..=3).contains(&us.len()) {
                        return Err(unsupported(self.f, "resume outside a verified tail clause"));
                    }
                    let v = self.own(&us[1]);
                    self.line(format!("{{ V kt_rv = {v};"));
                    if us.len() == 3 {
                        let s = self.own(&us[2]);
                        self.line(format!("*kstate = {s};"));
                    }
                    self.line("return kt_rv; }");
                }
                Node::Loop(us, _) => {
                    if !matches!(dest, Dest::Return) {
                        return Err(unsupported(self.f, "self tail call in a nested position"));
                    }
                    self.has_loop = true;
                    let params: Vec<LocalId> = self
                        .f
                        .captures
                        .iter()
                        .chain(&self.f.params)
                        .map(|(l, _)| *l)
                        .collect();
                    let vals: Vec<String> = us.iter().map(|u| self.own(u)).collect();
                    self.line("{");
                    for (i, v) in vals.iter().enumerate() {
                        self.line(format!("V kt_a{i} = {v};"));
                    }
                    for (i, l) in params.iter().enumerate() {
                        self.line(format!("l{} = kt_a{i};", l.0));
                    }
                    self.line("goto kloop; }");
                }
                Node::Let {
                    var,
                    rhs,
                    operands,
                    nested,
                    reuse,
                    body,
                } => {
                    self.statement();
                    if let Some((n, across)) = nested {
                        self.line(format!("V l{};", var.0));
                        self.line("{");
                        let inner = St {
                            live: st.live.clone(),
                            tokens: BTreeSet::new(),
                            outer: st.tokens.union(&st.outer).copied().collect(),
                        };
                        self.expr(n, Dest::Assign(*var), inner)?;
                        self.line("}");
                        st.live = self.heap(across.iter().copied());
                    } else {
                        for u in operands {
                            if let Use::Move(l) = u {
                                st.live.remove(l);
                            }
                        }
                        self.rhs(*var, rhs, operands, *reuse, &st)?;
                        if let Some(AllocReuse(t)) = reuse {
                            st.tokens.remove(t);
                        }
                    }
                    if !self.scalar(*var) {
                        st.live.insert(*var);
                    }
                    if !self.used.contains(var) {
                        self.line(format!("(void)l{};", var.0));
                    }
                    e = body;
                    continue;
                }
                Node::Switch {
                    scrut,
                    arms,
                    default,
                } => self.switch(scrut, arms, default.as_deref(), dest, st)?,
                Node::Trap(e) => {
                    let msg = match e {
                        IrExpr::Trap {
                            message,
                            source,
                            span,
                        } => format!(
                            "internal: {message} [{}:{}..{}]",
                            self.p.sources[*source as usize], span.start, span.end
                        ),
                        IrExpr::Hole {
                            name, source, span, ..
                        } => format!(
                            "hole: {name} [{}:{}..{}]",
                            self.p.sources[*source as usize], span.start, span.end
                        ),
                        _ => return Err(unsupported(self.f, "unexpected trap node")),
                    };
                    let x = self.exit(&format!("kt_trap({})", quote(&msg)), &st);
                    self.line(x);
                }
            }
            return Ok(());
        }
    }
    /// Is every value of the scrutinee's type matched by some arm?
    fn covers(&self, arms: &[Arm]) -> bool {
        let mut tags = BTreeSet::new();
        let mut ty = None;
        let mut bools = BTreeSet::new();
        for a in arms {
            match a.pat {
                SwitchPat::Ctor { ty: t, tag } => {
                    if ty.is_some_and(|x| x != t) {
                        return false;
                    }
                    ty = Some(t);
                    tags.insert(tag);
                }
                SwitchPat::Bool(b) => {
                    bools.insert(b);
                }
                _ => return false,
            }
        }
        match ty {
            Some(t) if bools.is_empty() => {
                let n = self.p.types.get(t.index()).map_or(usize::MAX, |d| d.ctors.len());
                tags.len() == n && tags.iter().all(|t| (*t as usize) < n)
            }
            None => bools.len() == 2,
            _ => false,
        }
    }
    fn test(&mut self, s: &str, pat: &SwitchPat) -> String {
        match pat {
            SwitchPat::Ctor { ty, tag } => {
                let d = &self.p.types[ty.index()];
                let fields = !d.ctors[*tag as usize].fields.is_empty();
                // Constructors with fields are always heap cells and
                // nullary ones always immediates, so the kind alone
                // decides when only one constructor has that shape.
                let same = d.ctors.iter().filter(|c| c.fields.is_empty() != fields).count();
                match (fields, same) {
                    (false, 1) => format!("{s}.kind == K_NULLARY"),
                    (false, _) => format!("({s}.kind == K_NULLARY && {s}.u.ctor.tag == {tag})"),
                    (true, 1) => format!("{s}.kind == K_HEAP"),
                    (true, _) => format!("({s}.kind == K_HEAP && {s}.u.h->tag == {tag})"),
                }
            }
            SwitchPat::Int(i) => format!("{s}.u.i == {}", int_lit(*i)),
            SwitchPat::Float(f) => format!("{s}.u.f == {}", float_lit(*f)),
            SwitchPat::Str(x) => format!("kt_str_eq({s}, &{})", self.lits.get(x)),
            SwitchPat::Bool(b) => format!("{s}.u.i == {}", *b as u8),
        }
    }
    fn switch(
        &mut self,
        scrut: &Atom,
        arms: &[Arm],
        default: Option<&Expr>,
        dest: Dest,
        st: St,
    ) -> Result<(), NativeError> {
        let s = self.atom(scrut);
        let exhaustive = default.is_none() && !arms.is_empty() && self.covers(arms);
        for (i, a) in arms.iter().enumerate() {
            let unconditional = exhaustive && i + 1 == arms.len();
            let cond = self.test(&s, &a.pat);
            let open = match (i == 0, unconditional) {
                (true, true) => "{".to_string(),
                (true, false) => format!("if ({cond}) {{"),
                (false, true) => "else {".to_string(),
                (false, false) => format!("else if ({cond}) {{"),
            };
            self.line(open);
            let mut arm = st.clone();
            if a.split.consume() {
                match scrut {
                    Atom::Local(l) => {
                        arm.live.remove(l);
                    }
                    _ => return Err(unsupported(self.f, "consuming switch on a constant")),
                }
            }
            if let Some(t) = a.split.token() {
                arm.tokens.insert(t);
            }
            let bound = self.heap(a.bindings.iter().flatten().copied());
            arm.live.extend(bound);
            self.split(scrut, &s, a)?;
            self.expr(&a.body, dest, arm)?;
            self.line("}");
        }
        if !exhaustive {
            self.line(if arms.is_empty() { "{" } else { "else {" });
            match default {
                Some(d) => self.expr(d, dest, st)?,
                None => {
                    let x = self.exit("kt_trap(\"internal: nonexhaustive switch\")", &st);
                    self.line(x);
                }
            }
            self.line("}");
        }
        Ok(())
    }
    /// Inline, arity-specialized destructuring of a constructor cell.
    fn split(&mut self, scrut: &Atom, s: &str, a: &Arm) -> Result<(), NativeError> {
        if a.bindings.is_empty() {
            if let (true, Atom::Local(l)) = (a.split.consume(), scrut) {
                if !self.scalar(*l) {
                    self.line(format!("kt_drop(l{});", l.0));
                }
            }
            return Ok(());
        }
        let SwitchPat::Ctor { ty, tag } = a.pat else {
            return Err(unsupported(self.f, "field bindings on a literal arm"));
        };
        let names: Vec<String> = a.bindings.iter().flatten().map(|l| format!("l{}", l.0)).collect();
        // The bound fields, the cell pointer and a reuse token.
        if !names.is_empty() {
            self.line(format!("V {};", names.join(", ")));
        }
        let load = |e: &Emit, l: LocalId, i: usize, dup: bool| {
            if dup && !e.scalar(l) {
                format!("l{} = kt_dup(kt_s->data[{i}]);", l.0)
            } else {
                format!("l{} = kt_s->data[{i}];", l.0)
            }
        };
        let mut shared = String::new();
        for (i, b) in a.bindings.iter().enumerate() {
            if let Some(l) = b {
                shared.push_str(&load(self, *l, i, true));
                shared.push(' ');
            }
        }
        if !a.split.consume() {
            self.line(format!("{{ H *kt_s = {s}.u.h; {shared}}}"));
            return Ok(());
        }
        let mut unique = String::new();
        for (i, b) in a.bindings.iter().enumerate() {
            match b {
                Some(l) => unique.push_str(&load(self, *l, i, false)),
                None => unique.push_str(&format!("kt_drop(kt_s->data[{i}]);")),
            }
            unique.push(' ');
        }
        match a.split.token() {
            Some(t) => {
                self.split_tokens.insert(t, (ty, tag, a.bindings.clone()));
                self.line(format!("H *ktok{};", t.0));
                self.line(format!(
                    "{{ H *kt_s = {s}.u.h; if (__builtin_expect(kt_s->rc == 1, 1)) {{ {unique}ktok{} = kt_s; }} else {{ {shared}--kt_s->rc; ktok{} = NULL; }} }}",
                    t.0, t.0
                ));
            }
            None => self.line(format!(
                "{{ H *kt_s = {s}.u.h; if (kt_s->rc == 1) {{ {unique}kt_free_token(kt_s); }} else {{ {shared}--kt_s->rc; }} }}"
            )),
        }
        Ok(())
    }
    /// Inline constructor allocation, reusing a token cell when present.
    /// A token split from the same constructor keeps its header and every
    /// field passed through unchanged, so only changed fields are stored.
    fn construct(
        &mut self,
        var: LocalId,
        ty: TypeIdx,
        tag: u32,
        us: &[Use],
        reuse: Option<AllocReuse>,
    ) {
        let n = us.len();
        if n == 0 {
            if let Some(AllocReuse(t)) = reuse {
                // Defensive: a nullary constructor never needs a cell.
                self.line(format!("kt_free_token(ktok{});", t.0));
            }
            self.line(format!("V l{} = kt_nullary({}, {tag});", var.0, ty.0));
            return;
        }
        let vals: Vec<String> = us.iter().map(|u| self.own(u)).collect();
        // The field temporaries and the cell pointer.
        self.line(format!("V l{};", var.0));
        self.line("{");
        for (i, v) in vals.iter().enumerate() {
            self.line(format!("V kt_c{i} = {v};"));
        }
        let header = format!("kt_h->ty = {}; kt_h->tag = {tag}; kt_h->n = {n};", ty.0);
        let store = |i: usize| format!(" kt_h->data[{i}] = kt_c{i};");
        let all: String = (0..n).map(store).collect();
        match reuse {
            None => self.line(format!("H *kt_h = kt_alloc(H_ADT, {n}); {header}{all}")),
            Some(AllocReuse(t)) => {
                let (hdr, changed) = match self.split_tokens.get(&t) {
                    Some((sty, stag, binds)) if *sty == ty && *stag == tag && binds.len() == n => {
                        let changed: String = (0..n)
                            .filter(|i| {
                                !matches!(&us[*i], Use::Move(l) | Use::Dup(l) if binds[*i] == Some(*l))
                            })
                            .map(store)
                            .collect();
                        (String::new(), changed)
                    }
                    _ => (format!(" {header}"), all.clone()),
                };
                self.line(format!("H *kt_h = ktok{};", t.0));
                self.line(format!(
                    "if (kt_h) {{ KT_COUNT(kt_reuses++; kt_adt_reuses++);{hdr}{changed} }}"
                ));
                self.line(format!(
                    "else {{ kt_h = kt_alloc(H_ADT, {n}); {header}{all} }}"
                ));
            }
        }
        self.line(format!("l{} = kt_heap(kt_h); }}", var.0));
    }
    fn rhs(
        &mut self,
        var: LocalId,
        rhs: &IrRhs,
        us: &[Use],
        reuse: Option<AllocReuse>,
        st: &St,
    ) -> Result<(), NativeError> {
        let v = format!("l{}", var.0);
        let fallible = match rhs {
            IrRhs::Atom(_) => {
                let x = self.own(&us[0]);
                self.line(format!("V {v} = {x};"));
                false
            }
            IrRhs::Construct { ty, tag, .. } => {
                self.construct(var, *ty, *tag, us, reuse);
                false
            }
            IrRhs::Tuple(_) | IrRhs::ArrayLit(_) => {
                let kind = if matches!(rhs, IrRhs::Tuple(_)) {
                    "H_TUPLE"
                } else {
                    "H_ARRAY"
                };
                self.cell(&v, kind, us, "NULL", "NULL");
                false
            }
            IrRhs::Record(fs) => {
                let names: Vec<&String> = fs.iter().map(|(n, _)| n).collect();
                let labels = self.labels(&names);
                self.cell(&v, "H_RECORD", us, &labels, "NULL");
                false
            }
            IrRhs::RecordUpdate { fields, .. } => {
                let names: Vec<&String> = fields.iter().map(|(n, _)| n).collect();
                let labels = self.labels(&names);
                let base = self.borrow(&us[0]);
                let n = fields.len();
                self.with_operands(&v, &us[1..], |arr| {
                    format!("kt_record_update({base}, {n}, {labels}, {arr})")
                });
                self.release(&us[..1]);
                true
            }
            IrRhs::FieldGet { field, .. } => {
                let base = self.borrow(&us[0]);
                let (call, fallible) = match field {
                    Field::Index(i) => (format!("kt_field({base}, {i})"), false),
                    Field::Label(s) => (format!("kt_field_label({base}, {})", quote(s)), true),
                    Field::Ctor(_) => return Err(unsupported(self.f, "a struct field read (IR v2)")),
                };
                self.line(format!("V {v} = {call};"));
                self.release(&us[..1]);
                fallible
            }
            IrRhs::MakeClosure { func, .. } => {
                self.cell(&v, "H_CLOSURE", us, "NULL", &format!("ku_{}", func.0));
                false
            }
            IrRhs::CallDirect { func, .. } => {
                if self.a.clauses.contains_key(func) {
                    return Err(unsupported(self.f, "direct call of a handler clause"));
                }
                if self.a.state_joins.contains(func) {
                    if !self.has_state {
                        return Err(unsupported(self.f, "continuation join called outside its clause"));
                    }
                    self.line("kt_cur_state = kstate;");
                }
                let args: String = us.iter().map(|u| format!(", {}", self.own(u))).collect();
                self.line(format!("V {v} = kf_{}(kev{args});", func.0));
                true
            }
            IrRhs::CallIndirect { .. } => {
                let callee = self.own(&us[0]);
                let n = us.len() - 1;
                self.with_operands(&v, &us[1..], |arr| {
                    format!("kt_indirect(kev, {callee}, {arr}, {n})")
                });
                true
            }
            IrRhs::Builtin { op, arg_types, .. } => self.builtin(&v, *op, us, arg_types),
            IrRhs::Perform { effect, op, .. } => {
                let (effect, n) = (effect.0, us.len());
                self.performs += 1;
                self.with_operands(&v, us, |arr| {
                    format!("kt_perform(kev, {effect}, {op}, {arr}, {n})")
                });
                true
            }
            IrRhs::Handle(h) => {
                self.handle(var, h, us);
                true
            }
            IrRhs::Resume { .. } => {
                return Err(unsupported(self.f, "resume outside tail position"));
            }
            IrRhs::ContractCheck {
                kind,
                message,
                source,
                blame,
                ..
            } => {
                let msg = format!(
                    "contract {}: {} [{}:{}..{}]",
                    kind.as_str(),
                    message,
                    self.p.sources[*source as usize],
                    blame.start,
                    blame.end
                );
                let cond = self.int(&us[0]);
                let x = self.exit(&format!("kt_trap({})", quote(&msg)), st);
                self.line(format!("if (__builtin_expect(!({cond}), 0)) {x}"));
                self.line(format!("V {v} = kt_unit();"));
                false
            }
            IrRhs::Expr(_) => return Err(unsupported(self.f, "unlowered nested expression")),
            // IR v2 forms: `super::v2_gate` refuses them before emission.
            IrRhs::Loop { .. } | IrRhs::Assign { .. } | IrRhs::Break { .. } | IrRhs::Continue { .. } | IrRhs::Mask { .. } | IrRhs::Dup { .. } => {
                return Err(unsupported(self.f, "an IR v2 form (loops, `var`, evidence masks) the v0.1 native prototype does not support"))
            }
        };
        if fallible {
            let x = self.exit(&v, st);
            self.line(format!("if (KT_EXC({v})) {x}"));
        }
        Ok(())
    }
    fn builtin(&mut self, v: &str, op: BuiltinOp, us: &[Use], tys: &[IrType]) -> bool {
        use BuiltinOp::*;
        // Consuming operations take ownership of the container and value.
        match op {
            ArraySet => {
                let (a, i, x) = (self.own(&us[0]), self.int(&us[1]), self.own(&us[2]));
                self.line(format!("V {v} = kt_array_set({a}, {i}, {x});"));
                return true;
            }
            ArrayPush => {
                let (a, x) = (self.own(&us[0]), self.own(&us[1]));
                self.line(format!("V {v} = kt_array_push({a}, {x});"));
                return false;
            }
            _ => {}
        }
        let i = |e: &mut Self, k: usize| e.int(&us[k]);
        let f = |e: &mut Self, k: usize| e.float(&us[k]);
        let b = |e: &mut Self, k: usize| e.borrow(&us[k]);
        let wrap = |e: &mut Self, o: &str| {
            let (x, y) = (i(e, 0), i(e, 1));
            format!("kt_int(kt_signed((uint64_t)({x}) {o} (uint64_t)({y})))")
        };
        let farith = |e: &mut Self, o: &str| {
            let (x, y) = (f(e, 0), f(e, 1));
            format!("kt_float({x} {o} {y})")
        };
        let (call, fallible) = match op {
            IntAdd => (format!("kt_add({}, {})", i(self, 0), i(self, 1)), true),
            IntSub => (format!("kt_sub({}, {})", i(self, 0), i(self, 1)), true),
            IntMul => (format!("kt_mul({}, {})", i(self, 0), i(self, 1)), true),
            IntNeg => (format!("kt_sub(0, {})", i(self, 0)), true),
            IntAbs => (format!("kt_abs({})", i(self, 0)), true),
            IntQuot => (format!("kt_quot({}, {})", i(self, 0), i(self, 1)), true),
            IntRem => (format!("kt_rem({}, {})", i(self, 0), i(self, 1)), true),
            IntMin | IntMax => {
                let (x, y) = (i(self, 0), i(self, 1));
                let o = if op == IntMin { "<" } else { ">" };
                (format!("kt_int({x} {o} {y} ? {x} : {y})"), false)
            }
            WrappingAdd => (wrap(self, "+"), false),
            WrappingSub => (wrap(self, "-"), false),
            WrappingMul => (wrap(self, "*"), false),
            BitXor => (wrap(self, "^"), false),
            BitAnd => (wrap(self, "&"), false),
            BitShr | BitShl => (
                format!("kt_shift({}, {}, {})", i(self, 0), i(self, 1), (op == BitShl) as u8),
                true,
            ),
            FloatAdd => (farith(self, "+"), false),
            FloatSub => (farith(self, "-"), false),
            FloatMul => (farith(self, "*"), false),
            FloatDiv => (farith(self, "/"), false),
            FloatNeg => (format!("kt_float(-({}))", f(self, 0)), false),
            FloatAbs => (format!("kt_float(fabs({}))", f(self, 0)), false),
            Sqrt => (format!("kt_float(sqrt({}))", f(self, 0)), false),
            Exp => (format!("kt_float(exp({}))", f(self, 0)), false),
            Log => (format!("kt_float(log({}))", f(self, 0)), false),
            ToFloat => (format!("kt_float((double)({}))", i(self, 0)), false),
            ToInt => (format!("kt_to_int({})", f(self, 0)), true),
            Approx => (
                format!("kt_bool(fabs({} - {}) <= {})", f(self, 0), f(self, 1), f(self, 2)),
                false,
            ),
            Compare(c) => {
                let (code, o) = match c {
                    CmpOp::Eq => (0, "=="),
                    CmpOp::Ne => (1, "!="),
                    CmpOp::Lt => (2, "<"),
                    CmpOp::Le => (3, "<="),
                    CmpOp::Gt => (4, ">"),
                    CmpOp::Ge => (5, ">="),
                };
                // Scalars compare directly (IEEE semantics for floats: NaN
                // is unequal to everything and unordered).
                let call = match tys.first() {
                    Some(IrType::Int | IrType::Bool) => format!("kt_bool({} {o} {})", i(self, 0), i(self, 1)),
                    Some(IrType::Float) => format!("kt_bool({} {o} {})", f(self, 0), f(self, 1)),
                    Some(IrType::Unit) => {
                        format!("kt_bool({})", matches!(c, CmpOp::Eq | CmpOp::Le | CmpOp::Ge) as u8)
                    }
                    _ => format!("kt_compare({}, {}, {code})", b(self, 0), b(self, 1)),
                };
                (call, false)
            }
            Show => (format!("kt_show_value({})", b(self, 0)), true),
            StrConcat => (format!("kt_str_concat({}, {})", b(self, 0), b(self, 1)), false),
            StrLen => (format!("kt_str_len({})", b(self, 0)), true),
            StrSlice => (
                format!("kt_str_slice({}, {}, {})", b(self, 0), i(self, 1), i(self, 2)),
                true,
            ),
            ArrayConcat => (format!("kt_array_concat({}, {})", b(self, 0), b(self, 1)), false),
            ArrayLen => (format!("kt_int((int64_t){}.u.h->n)", b(self, 0)), false),
            ArrayGet => (format!("kt_array_get({}, {})", b(self, 0), i(self, 1)), true),
            Range => (format!("kt_range({}, {})", i(self, 0), i(self, 1)), false),
            Sum => (format!("kt_sum({})", b(self, 0)), false),
            Dot => (format!("kt_dot({}, {})", b(self, 0), b(self, 1)), true),
            Scale => (format!("kt_scale({}, {})", f(self, 0), b(self, 1)), false),
            MapEmpty => ("kt_map_empty()".into(), false),
            MapFromArray => (format!("kt_map_from_array({})", b(self, 0)), false),
            MapInsert => (
                format!("kt_map_change({}, {}, {}, 0)", b(self, 0), b(self, 1), b(self, 2)),
                false,
            ),
            MapRemove => (
                format!("kt_map_change({}, {}, kt_unit(), 1)", b(self, 0), b(self, 1)),
                false,
            ),
            MapGet => (
                format!(
                    "kt_map_get({}, {}, {})",
                    b(self, 0),
                    b(self, 1),
                    self.p.std_type("Option").map_or(0, |x| x.0)
                ),
                false,
            ),
            MapFindOr => (
                format!("kt_map_find({}, {}, {})", b(self, 0), b(self, 1), b(self, 2)),
                false,
            ),
            MapLen => (format!("kt_int((int64_t)({}.u.h->n / 2))", b(self, 0)), false),
            // Refused by `super::v2_gate` before emission.
            Num(..) | StrByteLen | StrCharLen | StrChars | FormatSpec | DebugTrace | MapEntries | OpenReadDir | OpenWriteDir | FloorMod => ("kt_trap(\"IR v2 builtin\")".to_string(), true),
            ArraySet | ArrayPush => unreachable!(),
        };
        self.line(format!("V {v} = {call};"));
        self.release(us);
        fallible
    }
    /// Install a handler frame: clause table and evidence on the C stack,
    /// body called directly, abort caught by prompt identity, return
    /// clause called with the final state.
    fn handle(&mut self, var: LocalId, h: &Handler, us: &[Use]) {
        let ns = h.state.is_some() as usize;
        let nb = h.body.captures.len();
        let nr = h.ret.as_ref().map_or(0, |r| r.captures.len());
        let (state_us, rest) = us.split_at(ns);
        let (body_us, rest) = rest.split_at(nb);
        let (ret_us, clause_us) = rest.split_at(nr);
        let id = self.fresh();
        // Clause captures, the clause table (24 bytes an entry), the
        // evidence frame, the return captures and the result.
        self.line(format!("V l{};", var.0));
        self.line("{");
        let caps = if clause_us.is_empty() {
            None
        } else {
            let vals: Vec<String> = clause_us.iter().map(|u| self.own(u)).collect();
            self.line(format!("V kt_hc{id}[{}] = {{{}}};", vals.len(), vals.join(", ")));
            Some(format!("kt_hc{id}"))
        };
        let mut off = 0;
        let mut entries = Vec::new();
        for c in &h.clauses {
            let n = c.handler.captures.len();
            let ptr = match (&caps, n) {
                (Some(c), n) if n > 0 => format!("{c} + {off}"),
                _ => "NULL".into(),
            };
            entries.push(format!(
                "{{kc_{}, {ptr}, {n}, {}}}",
                c.handler.func.0,
                (c.resume == ResumeKind::Tail) as u8
            ));
            off += n;
        }
        if entries.is_empty() {
            entries.push("{NULL, NULL, 0, 0}".into());
        }
        self.line(format!(
            "const Clause kt_k{id}[{}] = {{{}}};",
            entries.len(),
            entries.join(", ")
        ));
        let state = match state_us.first() {
            Some(u) => self.own(u),
            None => "kt_unit()".into(),
        };
        self.line(format!(
            "Ev kt_e{id} = {{kev, kt_k{id}, {state}, {}, {}}};",
            h.effect.0,
            h.clauses.len()
        ));
        let mut ret_caps = Vec::new();
        for (i, u) in ret_us.iter().enumerate() {
            let x = self.own(u);
            self.line(format!("V kt_rc{id}_{i} = {x};"));
            ret_caps.push(format!("kt_rc{id}_{i}"));
        }
        let drop_ret: String = ret_caps.iter().map(|c| format!(" kt_drop({c});")).collect();
        let body_args: String = body_us.iter().map(|u| format!(", {}", self.own(u))).collect();
        self.line(format!(
            "V kt_r{id} = kf_{}(&kt_e{id}{body_args});",
            h.body.func.0
        ));
        self.line(format!(
            "if (kt_r{id}.kind == K_ABORT && kt_abort.prompt == &kt_e{id}) {{{drop_ret} kt_r{id} = kt_catch(&kt_e{id}); }}"
        ));
        if let Some(r) = &h.ret {
            self.line(format!("else if (KT_EXC(kt_r{id})) {{{drop_ret} }}"));
            let mut args: Vec<String> = ret_caps.clone();
            args.push(format!("kt_r{id}"));
            if ns == 1 {
                args.push(format!("kt_take(&kt_e{id}.state)"));
            }
            self.line(format!(
                "else kt_r{id} = kf_{}(kev, {});",
                r.func.0,
                args.join(", ")
            ));
        }
        self.line(format!("kt_drop(kt_e{id}.state);"));
        if let Some(c) = caps {
            self.line(format!(
                "for (size_t kt_i = 0; kt_i < {}; kt_i++) kt_drop({c}[kt_i]);",
                clause_us.len()
            ));
        }
        self.line(format!("l{} = kt_r{id}; }}", var.0));
    }
}

fn hosts(p: &Program, out: &mut String) -> Result<(), NativeError> {
    writeln!(
        out,
        "static V kt_host(uint32_t effect, uint32_t op, V *a) {{ (void)a; switch (effect) {{"
    )
    .unwrap();
    for e in &p.effects {
        if !e.host {
            continue;
        }
        writeln!(out, "case {}: switch (op) {{", e.id.0).unwrap();
        for (i, o) in e.ops.iter().enumerate() {
            let body = match (e.name.rsplit("::").next().unwrap(), o.name.as_str()) {
                ("Stdout", "println") => "fwrite(kt_chars(a[0]), 1, kt_len(a[0]), stdout); fputc('\\n', stdout); return kt_unit();",
                ("Stdout", "print") => "fwrite(kt_chars(a[0]), 1, kt_len(a[0]), stdout); fflush(stdout); return kt_unit();",
                ("Stderr", "eprintln") => "fflush(stdout); fwrite(kt_chars(a[0]), 1, kt_len(a[0]), stderr); fputc('\\n', stderr); return kt_unit();",
                ("Stderr", "eprint") => "fflush(stdout); fwrite(kt_chars(a[0]), 1, kt_len(a[0]), stderr); return kt_unit();",
                ("Stdin", "read_line") => "return kt_read(stdin, 1);",
                ("RuntimeStats", "bench_reset_stats") => "kt_reset(); return kt_unit();",
                ("RuntimeStats", "bench_report_stats") => "kt_report(a[0]); return kt_unit();",
                ("Clock", "now_ms") => "return kt_now();",
                ("Rand", "uniform") => "return kt_float((double)(kt_rand() >> 11) * 0x1p-53);",
                ("Rand", "rand_int") => "return kt_rand_int(a[0].u.i, a[1].u.i);",
                ("ReadFS", "read_file") => "return kt_read_file(a[0]);",
                ("WriteFS", "write_file") => "return kt_write_file(a[0], a[1]);",
                _ => {
                    return Err(NativeError::new(
                        "E_NATIVE_UNSUPPORTED",
                        format!("unknown host operation {}.{}", e.name, o.name),
                    ))
                }
            };
            writeln!(out, "case {i}: {body}").unwrap();
        }
        writeln!(out, "default: break; }} break;").unwrap();
    }
    writeln!(
        out,
        "default: break; }} return kt_trap(\"unhandled user effect\"); }}"
    )
    .unwrap();
    Ok(())
}

fn function(
    p: &Program,
    a: &Analysis,
    f: &Function,
    tree: &Ownership,
    lits: &mut Lits,
) -> Result<(String, usize), NativeError> {
    let clause = a.clauses.get(&f.id).copied();
    let state_join = a.state_joins.contains(&f.id);
    let mut used = BTreeSet::new();
    collect_used(&tree.body, &mut used);
    let mut em = Emit {
        p,
        a,
        f,
        lits,
        types: local_types(f),
        used,
        out: String::new(),
        serial: 0,
        text: 0,
        performs: 0,
        run: 0,
        has_state: clause.is_some() || state_join,
        has_loop: false,
        split_tokens: HashMap::new(),
    };
    let params: Vec<LocalId> = f.captures.iter().chain(&f.params).map(|(l, _)| *l).collect();
    let live = em.heap(params.iter().copied());
    em.expr(&tree.body, Dest::Return, St {
        live,
        ..St::default()
    })?;
    let body = std::mem::take(&mut em.out);
    // The prologue binds each parameter in about this much text.
    let frame = frame_bytes(em.text.saturating_add(params.len().saturating_mul(32)), em.performs);
    let mut out = String::new();
    match clause {
        Some(info) => {
            writeln!(
                out,
                "static V kc_{}(Ev *kev, V *ka, V *kstate) {{ /* frame <= {frame} */",
                f.id.0
            )
            .unwrap();
            out.push_str("(void)kev; (void)ka; (void)kstate;\n");
            let (from_args, state) = if info.stateful {
                (&params[..params.len() - 1], params.last())
            } else {
                (&params[..], None)
            };
            for (i, l) in from_args.iter().enumerate() {
                writeln!(out, "V l{} = ka[{i}]; (void)l{};", l.0, l.0).unwrap();
            }
            if let Some(s) = state {
                // Move the handler state out of its slot: unique state stays
                // unique inside the clause and is written back on resume.
                writeln!(out, "V l{} = *kstate; *kstate = kt_unit(); (void)l{};", s.0, s.0).unwrap();
            }
        }
        None => {
            let ps: String = params.iter().map(|l| format!(", V l{}", l.0)).collect();
            writeln!(out, "static V kf_{}(Ev *kev{ps}) {{ /* frame <= {frame} */", f.id.0).unwrap();
            out.push_str("(void)kev;");
            for l in &params {
                if !em.used.contains(l) {
                    write!(out, " (void)l{};", l.0).unwrap();
                }
            }
            out.push('\n');
            if state_join {
                out.push_str("V *kstate = kt_cur_state;\n");
            }
        }
    }
    // Every function that calls checks that its whole frame fits above the
    // stack limit; so does a leaf whose frame the stack margin alone could
    // not be trusted to hold.
    if !is_leaf(&f.body) || frame > UNCHECKED_LEAF_FRAME {
        let drops: String = params
            .iter()
            .filter(|l| !em.scalar(**l))
            .map(|l| format!("kt_drop(l{}); ", l.0))
            .collect();
        writeln!(
            out,
            "if (KT_STACK_LOW_N({frame})) {{ {drops}return kt_stack_overflow(); }}"
        )
        .unwrap();
    }
    if em.has_loop {
        out.push_str("kloop: ;\n");
    }
    out.push_str(&body);
    out.push_str("}\n");
    Ok((out, frame))
}

pub(super) fn emit(
    p: &Program,
    opts: &NativeOptions,
    a: &Analysis,
    trees: &[Option<Ownership>],
) -> Result<String, NativeError> {
    for t in &p.types {
        if t.ctors.len() > 1 << 16 {
            return Err(NativeError::new(
                "E_NATIVE_UNSUPPORTED",
                format!("type {} has more than 65536 constructors", t.name),
            ));
        }
    }
    let entry = p
        .entry
        .ok_or_else(|| NativeError::new("E_NATIVE_UNSUPPORTED", "native binary requires main"))?;
    let mut lits = Lits::default();
    let mut decls = String::new();
    let mut bodies = String::new();
    // No frame, however the C compiler merges functions by inlining, is
    // larger than all of them together: the runtime keeps that much stack
    // in reserve below its limit, on top of its fixed margin.
    let mut frames = 0usize;
    for (f, tree) in p.functions.iter().zip(trees) {
        let Some(tree) = tree else { continue };
        if a.clauses.contains_key(&f.id) {
            writeln!(decls, "static V kc_{}(Ev *, V *, V *);", f.id.0).unwrap();
        } else {
            let ps: String = (0..f.captures.len() + f.params.len()).map(|_| ", V").collect();
            writeln!(decls, "static V kf_{}(Ev *{ps});", f.id.0).unwrap();
        }
        let (body, frame) = function(p, a, f, tree, &mut lits)?;
        bodies.push_str(&body);
        frames = frames.saturating_add(frame);
    }
    let mut thunks = String::new();
    for g in &a.closures {
        let f = p.function(*g);
        let args: String = (0..f.captures.len() + f.params.len())
            .map(|i| format!(", a[{i}]"))
            .collect();
        writeln!(
            thunks,
            "static V ku_{}(Ev *kev, V *a) {{ (void)a; return kf_{}(kev{args}); }}",
            g.0, g.0
        )
        .unwrap();
    }
    let exit_label = lits.get("exit");
    let mut out = format!(
        "#define KT_STATS {}\n#define KT_REUSE {}\n#define KT_STACK_EXTRA {}u\n{}",
        opts.stats as u8,
        opts.reuse as u8,
        frames.min(MAX_STACK_EXTRA),
        RUNTIME
    );
    out.push_str("\nstatic const char *kt_ctor_name(unsigned ty, unsigned tag) { switch (ty) {\n");
    for t in &p.types {
        writeln!(out, "case {}: switch (tag) {{", t.id.0).unwrap();
        for c in &t.ctors {
            writeln!(
                out,
                "case {}: return {};",
                c.tag,
                quote(c.name.rsplit("::").next().unwrap())
            )
            .unwrap();
        }
        out.push_str("default: break; } break;\n");
    }
    out.push_str("default: break; } return \"<constructor>\"; }\n");
    hosts(p, &mut out)?;
    out.push_str(&lits.decls);
    if !p.globals.is_empty() {
        writeln!(out, "static V kg[{}];", p.globals.len()).unwrap();
    }
    out.push_str(&decls);
    out.push_str(&thunks);
    out.push_str(&bodies);
    out.push_str("static void kt_run(void) {\nV r = kt_unit();\n");
    for g in &p.globals {
        writeln!(
            out,
            "r = kf_{}(NULL); if (KT_EXC(r)) goto done; kg[{}] = r;",
            g.init.0, g.id.0
        )
        .unwrap();
    }
    writeln!(out, "r = kf_{}(NULL); goto done;\ndone:", entry.0).unwrap();
    if !p.globals.is_empty() {
        writeln!(
            out,
            "for (size_t i = 0; i < {}; i++) kt_drop(kg[i]);",
            p.globals.len()
        )
        .unwrap();
    }
    out.push_str("if (r.kind == K_ABORT && kt_abort.packet) { kt_drop(kt_heap(kt_abort.packet)); kt_abort.packet = NULL; }\nelse kt_drop(r);\n");
    writeln!(out, "kt_report(kt_lit(&{exit_label}));").unwrap();
    out.push_str("if (KT_EXC(r) || kt_error) { fprintf(stderr, \"%s\\n\", kt_error ? kt_error : \"internal: unexpected effect result\"); kt_exit_status = 1; }\n}\n");
    Ok(out)
}
