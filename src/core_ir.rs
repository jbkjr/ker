//! Core IR, version 1 — **FROZEN**.
//!
//! The typed, monomorphic, A-normal-form program that both back ends
//! consume: the reference evaluator (`eval`) and the native compiler
//! (`native`). Changing anything here requires bumping [`IR_VERSION`] and
//! updating both back ends.
//!
//! Invariants (checked by [`verify`]):
//!
//! * **Monomorphic.** No type variables remain. [`IrType::Param`] appears
//!   only inside [`TypeDef`]/[`EffectDef`] declarations; [`IrType::Erased`]
//!   marks a value whose type is statically unknown (for example the result
//!   of a polymorphic operation inside its handler clause). Erased values are
//!   never inspected, only passed along.
//! * **A-normal form.** Every intermediate value is named by a `Let`.
//!   Operands are [`Atom`]s. Control flow is [`IrExpr::Switch`]; a switch in a
//!   non-tail position is bound with [`IrRhs::Expr`].
//! * **Closure-converted.** Lambdas, local functions, handler bodies and
//!   handler clauses are lifted to top-level [`Function`]s. A function's
//!   `captures` come first, then its `params`; [`IrRhs::CallDirect`] passes
//!   `captures ++ params` positionally, [`IrRhs::MakeClosure`] supplies the
//!   captures and [`IrRhs::CallIndirect`] supplies only the params.
//! * **Locals.** [`LocalId`]s are per function, dense in `0..num_locals`,
//!   bound exactly once (parameter, capture, `Let`, switch binding), and
//!   used only in scope.
//! * **Effects are dynamic.** Effect rows are erased. [`IrRhs::Perform`]
//!   finds the innermost enclosing handler for its effect at run time; host
//!   effects ([`EffectDef::host`]: Console, FS, Clock, Rand) fall through to
//!   the runtime when unhandled. Handlers are *deep*: resuming a
//!   continuation reinstalls the handler (with the new state, if any).
//! * **Records** list fields sorted by label, in types and values.
//! * **Contracts** that could not be proved statically appear as
//!   [`IrRhs::ContractCheck`]; proved ones are erased.

use std::fmt;

use crate::span::Span;

pub const IR_VERSION: u32 = 1;

macro_rules! ir_id {
    ($($(#[$m:meta])* $name:ident),*) => {$(
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);
        impl $name {
            pub fn index(self) -> usize { self.0 as usize }
        }
    )*};
}

ir_id!(
    /// Index into [`Program::functions`].
    FnId,
    /// Index into [`Program::globals`].
    GlobalId,
    /// Index into [`Program::types`].
    TypeIdx,
    /// Index into [`Program::effects`].
    EffectIdx,
    /// A function-local variable.
    LocalId
);

// ---------------------------------------------------------------------------
// Types

#[derive(Clone, Debug, PartialEq)]
pub enum IrType {
    /// 64-bit signed integer. `+ - *` trap on overflow; `wrapping_*` wrap.
    Int,
    /// IEEE-754 double.
    Float,
    Bool,
    /// Immutable UTF-8 string.
    String,
    Unit,
    /// Persistent array (copy-on-write; updated in place when unique).
    Array(Box<IrType>),
    /// Persistent ordered map, keys compared structurally.
    Map(Box<IrType>, Box<IrType>),
    Tuple(Vec<IrType>),
    /// Fields sorted by label.
    Record(Vec<(String, IrType)>),
    /// A data type applied to arguments.
    Adt(TypeIdx, Vec<IrType>),
    /// A closure: parameters and result (effects erased).
    Fn(Vec<IrType>, Box<IrType>),
    /// A captured continuation: resume arguments (the operation's result,
    /// plus the new state for stateful handlers) and the handler's result.
    Cont(Vec<IrType>, Box<IrType>),
    /// Type parameter `i` of the enclosing [`TypeDef`] or [`EffectDef`].
    Param(u32),
    /// Statically unknown type (uniform representation; never inspected).
    Erased,
}

impl IrType {
    pub fn is_scalar(&self) -> bool {
        matches!(self, IrType::Int | IrType::Float | IrType::Bool | IrType::Unit)
    }

    /// Replace `Param(i)` with `args[i]`.
    pub fn subst(&self, args: &[IrType]) -> IrType {
        match self {
            IrType::Param(i) => args.get(*i as usize).cloned().unwrap_or(IrType::Erased),
            IrType::Array(t) => IrType::Array(Box::new(t.subst(args))),
            IrType::Map(k, v) => IrType::Map(Box::new(k.subst(args)), Box::new(v.subst(args))),
            IrType::Tuple(ts) => IrType::Tuple(ts.iter().map(|t| t.subst(args)).collect()),
            IrType::Record(fs) => IrType::Record(fs.iter().map(|(n, t)| (n.clone(), t.subst(args))).collect()),
            IrType::Adt(id, ts) => IrType::Adt(*id, ts.iter().map(|t| t.subst(args)).collect()),
            IrType::Fn(ps, r) => IrType::Fn(ps.iter().map(|t| t.subst(args)).collect(), Box::new(r.subst(args))),
            IrType::Cont(ps, r) => IrType::Cont(ps.iter().map(|t| t.subst(args)).collect(), Box::new(r.subst(args))),
            other => other.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Program

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub types: Vec<TypeDef>,
    pub effects: Vec<EffectDef>,
    pub functions: Vec<Function>,
    /// Top-level constants, in initialization (dependency) order.
    pub globals: Vec<Global>,
    pub tests: Vec<TestDef>,
    pub props: Vec<PropDef>,
    /// `main`, if the entry module defines one (no parameters).
    pub entry: Option<FnId>,
    /// SHA-256 of the entry source file.
    pub source_digest: String,
    /// Source file names, indexed by the `source` fields below.
    pub sources: Vec<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TypeDef {
    pub id: TypeIdx,
    /// Qualified name (`Tree`, `std::Option` prints as `Option`).
    pub name: String,
    pub params: Vec<String>,
    /// Constructors; a constructor's tag is its index here.
    pub ctors: Vec<CtorDef>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CtorDef {
    pub name: String,
    pub tag: u32,
    /// Field types, possibly mentioning `Param`.
    pub fields: Vec<IrType>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EffectDef {
    pub id: EffectIdx,
    pub name: String,
    pub params: Vec<String>,
    /// Operations; an operation's index is its position here.
    pub ops: Vec<OpDef>,
    /// Provided by the runtime when no handler is installed
    /// (Console, FS, Clock, Rand).
    pub host: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpDef {
    pub name: String,
    /// Parameter types; may mention `Param` (effect parameters) and
    /// `Erased` (operation-polymorphic types such as `fail(msg) -> a`).
    pub params: Vec<IrType>,
    pub ret: IrType,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FnKind {
    /// A top-level function instance (`cubic<Int>`).
    Def,
    /// A trait-impl method instance.
    Method,
    /// A lifted lambda.
    Lambda,
    /// A lifted local `fn`.
    Local,
    /// A lifted `handle` body thunk.
    HandlerBody,
    /// A lifted `return(...)` clause.
    HandlerReturn,
    /// A lifted operation clause.
    HandlerClause,
    /// A match arm shared by several decision-tree leaves.
    Join,
    /// A test body.
    Test,
    /// A property body.
    Prop,
    /// A `decreases` measure.
    Measure,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub id: FnId,
    /// Unique, mangled with type arguments: `cubic<Dual>`, `main`,
    /// `reverse<>#lambda1`.
    pub name: String,
    /// The surface definition this came from (qualified), if any.
    pub origin: Option<String>,
    pub kind: FnKind,
    pub captures: Vec<(LocalId, IrType)>,
    pub params: Vec<(LocalId, IrType)>,
    pub ret: IrType,
    pub body: IrExpr,
    /// Number of locals (`LocalId`s are `0..num_locals`).
    pub num_locals: u32,
    pub source: u32,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Global {
    pub id: GlobalId,
    pub name: String,
    pub ty: IrType,
    /// A zero-parameter function computing the value.
    pub init: FnId,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TestDef {
    pub name: String,
    /// Zero-parameter function returning `Unit`; a trap fails the test.
    pub func: FnId,
    pub source: u32,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PropDef {
    pub name: String,
    /// Function from the generated inputs to `Bool`.
    pub func: FnId,
    pub params: Vec<IrType>,
    pub source: u32,
    pub span: Span,
}

// ---------------------------------------------------------------------------
// Expressions

#[derive(Clone, Debug, PartialEq)]
pub enum Atom {
    Local(LocalId),
    Global(GlobalId),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Unit,
}

#[derive(Clone, Debug, PartialEq)]
pub enum IrExpr {
    /// Return this value.
    Atom(Atom),
    Let { var: LocalId, ty: IrType, rhs: IrRhs, body: Box<IrExpr> },
    /// Branch on the scrutinee's constructor tag / literal value. Arms are
    /// tried in order; `default` covers everything else. A switch with no
    /// matching arm and no default traps (cannot happen for checked code).
    Switch { scrut: Atom, ty: IrType, arms: Vec<SwitchArm>, default: Option<Box<IrExpr>> },
    /// Abort with a runtime error.
    Trap { message: String, source: u32, span: Span },
    /// A typed hole: aborts with the hole's name when reached.
    Hole { name: String, ty: IrType, source: u32, span: Span },
}

#[derive(Clone, Debug, PartialEq)]
pub struct SwitchArm {
    pub pat: SwitchPat,
    /// One local per constructor field, in field order (empty for literals).
    pub bindings: Vec<(LocalId, IrType)>,
    pub body: IrExpr,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SwitchPat {
    Ctor { ty: TypeIdx, tag: u32 },
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Field {
    /// Tuple component.
    Index(u32),
    /// Record field.
    Label(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum IrRhs {
    Atom(Atom),
    /// Constructor application (all fields supplied).
    Construct { ty: TypeIdx, tag: u32, args: Vec<Atom> },
    Tuple(Vec<Atom>),
    /// Fields sorted by label.
    Record(Vec<(String, Atom)>),
    /// Copy of `base` with some fields replaced (labels sorted).
    RecordUpdate { base: Atom, fields: Vec<(String, Atom)> },
    ArrayLit(Vec<Atom>),
    FieldGet { base: Atom, field: Field },
    MakeClosure { func: FnId, captures: Vec<Atom> },
    /// `args` = callee captures ++ callee params.
    CallDirect { func: FnId, args: Vec<Atom> },
    /// Call a closure value with its parameters.
    CallIndirect { callee: Atom, args: Vec<Atom> },
    /// A primitive. `arg_types` gives each argument's type (needed by the
    /// structural operations: comparisons, `Show`, maps).
    Builtin { op: BuiltinOp, args: Vec<Atom>, arg_types: Vec<IrType> },
    /// Perform an operation; evaluates to the value the handler resumes with.
    Perform { effect: EffectIdx, op: u32, args: Vec<Atom> },
    Handle(Box<Handler>),
    /// Resume a continuation: `args` = [value] or [value, new_state].
    Resume { k: Atom, args: Vec<Atom> },
    /// Trap with `message` (blaming `blame`) unless `cond` is true.
    /// Evaluates to `Unit`.
    ContractCheck { kind: ContractKind, cond: Atom, message: String, source: u32, blame: Span },
    /// A nested non-tail expression (typically a `Switch`).
    Expr(Box<IrExpr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractKind {
    /// Precondition, checked on entry to the function.
    Requires,
    /// Postcondition, checked before the function returns.
    Ensures,
    /// `assert` expression.
    Assert,
    /// `decreases` measure: at each recursive call the new measure must be
    /// non-negative and smaller than the current one.
    Decreases,
}

impl ContractKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ContractKind::Requires => "requires",
            ContractKind::Ensures => "ensures",
            ContractKind::Assert => "assert",
            ContractKind::Decreases => "decreases",
        }
    }
}

/// A function plus the values of its captures.
#[derive(Clone, Debug, PartialEq)]
pub struct Closure {
    pub func: FnId,
    pub captures: Vec<Atom>,
}

/// How an operation clause uses its continuation (syntactic, conservative).
/// Lets back ends pick cheaper strategies for common handler shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeKind {
    /// Never resumes (an exception-like abort).
    Never,
    /// Resumes exactly once, as the clause's final action.
    Tail,
    /// Resumes at most once on every path, not necessarily in tail position.
    Once,
    /// May resume more than once (multi-shot) or store the continuation.
    Many,
}

impl ResumeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ResumeKind::Never => "never",
            ResumeKind::Tail => "tail",
            ResumeKind::Once => "once",
            ResumeKind::Many => "many",
        }
    }
}

/// `handle body { let s = init, return(x) => ..., op(args) => ... }`.
///
/// * `body`: `fn(captures) -> body_ty`, run with this handler installed.
/// * `ret`: `fn(captures, value: body_ty [, state]) -> result_ty`; when
///   absent the body's value is the result (`body_ty == result_ty`).
/// * each clause: `fn(captures, op args..., k: Cont [, state]) -> result_ty`,
///   run in the context *outside* the handler. `k` resumes the body with
///   this handler reinstalled.
#[derive(Clone, Debug, PartialEq)]
pub struct Handler {
    pub effect: EffectIdx,
    pub state: Option<(IrType, Atom)>,
    pub body: Closure,
    pub body_ty: IrType,
    pub ret: Option<Closure>,
    pub clauses: Vec<OpClause>,
    pub result_ty: IrType,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpClause {
    /// Index into the effect's `ops`. Clauses are sorted by `op` and cover
    /// every operation of the effect.
    pub op: u32,
    pub handler: Closure,
    pub resume: ResumeKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub fn as_str(self) -> &'static str {
        match self {
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        }
    }
}

/// Primitive operations. Unless noted, arguments and results are as in the
/// surface builtin of the same name. "traps" means a runtime error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinOp {
    // Int arithmetic (traps on overflow).
    IntAdd,
    IntSub,
    IntMul,
    IntNeg,
    /// `quot`: truncating division; traps on zero or overflow.
    IntQuot,
    /// `rem`: remainder with the dividend's sign; traps on zero.
    IntRem,
    IntAbs,
    IntMin,
    IntMax,
    WrappingAdd,
    WrappingSub,
    WrappingMul,
    BitXor,
    BitAnd,
    /// Logical shift right; traps unless 0 <= n < 64.
    BitShr,
    /// Shift left; traps unless 0 <= n < 64.
    BitShl,
    // Float arithmetic (IEEE).
    FloatAdd,
    FloatSub,
    FloatMul,
    FloatDiv,
    FloatNeg,
    FloatAbs,
    Sqrt,
    Exp,
    Log,
    /// Int → Float.
    ToFloat,
    /// Float → Int, truncating; traps on NaN/overflow.
    ToInt,
    /// `approx(a, b, tol)`: |a − b| <= tol.
    Approx,
    /// Structural comparison of two values of `arg_types[0]` (no functions).
    /// Ordering: numbers numerically, `false < true`, strings by Unicode
    /// scalar values, arrays/tuples/lists lexicographically, constructors by
    /// tag then fields, records by sorted fields, maps by sorted entries.
    Compare(CmpOp),
    /// Structural rendering of `arg_types[0]` (see DESIGN.md §Show).
    Show,
    StrConcat,
    StrLen,
    StrSlice,
    ArrayConcat,
    ArrayLen,
    /// `a[i]`; traps when out of range.
    ArrayGet,
    /// `set(a, i, x)`; traps when out of range.
    ArraySet,
    ArrayPush,
    Range,
    Sum,
    Dot,
    Scale,
    MapEmpty,
    MapFromArray,
    MapInsert,
    /// Returns `Option[v]` (std `Option`: tag 0 = None, 1 = Some).
    MapGet,
    MapFindOr,
    MapRemove,
    MapLen,
}

impl BuiltinOp {
    pub fn name(self) -> String {
        match self {
            BuiltinOp::Compare(c) => format!("compare{}", c.as_str()),
            other => {
                let s = format!("{:?}", other);
                let mut out = String::new();
                for (i, ch) in s.chars().enumerate() {
                    if ch.is_uppercase() && i > 0 {
                        out.push('_');
                    }
                    out.push(ch.to_ascii_lowercase());
                }
                out
            }
        }
    }

    /// Number of arguments.
    pub fn arity(self) -> usize {
        use BuiltinOp::*;
        match self {
            MapEmpty => 0,
            IntNeg | IntAbs | FloatNeg | FloatAbs | Sqrt | Exp | Log | ToFloat | ToInt | Show | StrLen | ArrayLen | Sum | MapFromArray | MapLen => 1,
            Approx | StrSlice | ArraySet | MapInsert | MapFindOr => 3,
            _ => 2,
        }
    }
}

// ---------------------------------------------------------------------------
// Queries

impl Program {
    pub fn function(&self, f: FnId) -> &Function {
        &self.functions[f.index()]
    }

    pub fn find_function(&self, name: &str) -> Option<&Function> {
        self.functions.iter().find(|f| f.name == name)
    }

    /// Instances of a surface definition (`cubic` → `cubic<Int>`, ...).
    pub fn instances_of(&self, origin: &str) -> Vec<&Function> {
        self.functions.iter().filter(|f| matches!(f.kind, FnKind::Def | FnKind::Method) && f.origin.as_deref() == Some(origin)).collect()
    }

    pub fn find_type(&self, name: &str) -> Option<&TypeDef> {
        self.types.iter().find(|t| t.name == name)
    }

    pub fn find_effect(&self, name: &str) -> Option<&EffectDef> {
        self.effects.iter().find(|e| e.name == name)
    }

    /// The standard `Option`, `Result`, `List` types (always present).
    pub fn std_type(&self, name: &str) -> Option<TypeIdx> {
        self.types.iter().find(|t| t.name == name).map(|t| t.id)
    }
}

/// Review F6: a function body can be a `Let` spine thousands of bindings
/// long; tear it down iteratively instead of by recursive drop glue.
impl Drop for Function {
    fn drop(&mut self) {
        drop_expr(std::mem::replace(&mut self.body, IrExpr::Atom(Atom::Unit)));
    }
}

/// Drop an expression without recursion proportional to its depth: every
/// child expression is detached onto an explicit stack first.
pub fn drop_expr(e: IrExpr) {
    let mut stack = vec![e];
    while let Some(mut e) = stack.pop() {
        match &mut e {
            IrExpr::Let { rhs, body, .. } => {
                stack.push(std::mem::replace(&mut **body, IrExpr::Atom(Atom::Unit)));
                if let IrRhs::Expr(inner) = rhs {
                    stack.push(std::mem::replace(&mut **inner, IrExpr::Atom(Atom::Unit)));
                }
            }
            IrExpr::Switch { arms, default, .. } => {
                for a in arms.iter_mut() {
                    stack.push(std::mem::replace(&mut a.body, IrExpr::Atom(Atom::Unit)));
                }
                if let Some(d) = default {
                    stack.push(std::mem::replace(&mut **d, IrExpr::Atom(Atom::Unit)));
                }
            }
            IrExpr::Atom(_) | IrExpr::Trap { .. } | IrExpr::Hole { .. } => {}
        }
        // `e` now has only trivial children and drops shallowly.
    }
}

impl Function {
    /// Types of all locals bound in this function, indexed by `LocalId`.
    pub fn local_types(&self) -> Vec<Option<IrType>> {
        let mut out = vec![None; self.num_locals as usize];
        for (l, t) in self.captures.iter().chain(&self.params) {
            if let Some(slot) = out.get_mut(l.index()) {
                *slot = Some(t.clone());
            }
        }
        // Review F6: an explicit work list (no recursion per `Let`).
        let mut work: Vec<&IrExpr> = vec![&self.body];
        while let Some(mut e) = work.pop() {
            loop {
                match e {
                    IrExpr::Let { var, ty, rhs, body } => {
                        if let Some(slot) = out.get_mut(var.index()) {
                            *slot = Some(ty.clone());
                        }
                        if let IrRhs::Expr(inner) = rhs {
                            work.push(inner);
                        }
                        e = body;
                    }
                    IrExpr::Switch { arms, default, .. } => {
                        for a in arms {
                            for (l, t) in &a.bindings {
                                if let Some(slot) = out.get_mut(l.index()) {
                                    *slot = Some(t.clone());
                                }
                            }
                            work.push(&a.body);
                        }
                        if let Some(d) = default {
                            work.push(d);
                        }
                        break;
                    }
                    _ => break,
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Verification

/// Check the structural invariants listed in the module docs.
pub fn verify(p: &Program) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();
    for (i, f) in p.functions.iter().enumerate() {
        if f.id.index() != i {
            errs.push(format!("function {} has id {}", i, f.id.0));
        }
        let n = f.num_locals as usize;
        let mut v = Verifier { p, f, bound: vec![false; n], ever: vec![false; n], errs: &mut errs };
        for (l, _) in f.captures.iter().chain(&f.params) {
            v.bind(*l);
        }
        v.expr(&f.body);
    }
    for (i, t) in p.types.iter().enumerate() {
        if t.id.index() != i {
            errs.push(format!("type {} has id {}", t.name, t.id.0));
        }
        for (j, c) in t.ctors.iter().enumerate() {
            if c.tag as usize != j {
                errs.push(format!("constructor {}.{} has tag {}", t.name, c.name, c.tag));
            }
        }
    }
    for g in &p.globals {
        if g.init.index() >= p.functions.len() {
            errs.push(format!("global {} has bad init", g.name));
        }
    }
    for t in &p.tests {
        if t.func.index() >= p.functions.len() || !p.function(t.func).params.is_empty() {
            errs.push(format!("test {:?} has a bad function", t.name));
        }
    }
    for t in &p.props {
        if t.func.index() >= p.functions.len() || p.function(t.func).params.len() != t.params.len() {
            errs.push(format!("prop {:?} has a bad function", t.name));
        }
    }
    if let Some(e) = p.entry {
        if e.index() >= p.functions.len() || !p.function(e).params.is_empty() {
            errs.push("entry must be a zero-parameter function".into());
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}

struct Verifier<'a> {
    p: &'a Program,
    f: &'a Function,
    /// In scope at the current point.
    bound: Vec<bool>,
    /// Bound anywhere so far (each local is bound once per function).
    ever: Vec<bool>,
    errs: &'a mut Vec<String>,
}

impl Verifier<'_> {
    fn err(&mut self, m: String) {
        self.errs.push(format!("{}: {}", self.f.name, m));
    }

    fn bind(&mut self, l: LocalId) {
        match self.ever.get(l.index()).copied() {
            Some(false) => {
                self.ever[l.index()] = true;
                self.bound[l.index()] = true;
            }
            Some(true) => self.err(format!("local %{} bound twice", l.0)),
            None => self.err(format!("local %{} out of range", l.0)),
        }
    }

    fn atom(&mut self, a: &Atom) {
        match a {
            Atom::Local(l) => {
                if !self.bound.get(l.index()).copied().unwrap_or(false) {
                    self.err(format!("local %{} used before it is bound", l.0));
                }
            }
            Atom::Global(g) => {
                if g.index() >= self.p.globals.len() {
                    self.err(format!("bad global {}", g.0));
                }
            }
            _ => {}
        }
    }

    fn func(&mut self, f: FnId) -> Option<&Function> {
        let p = self.p;
        if f.index() >= p.functions.len() {
            self.err(format!("bad function id {}", f.0));
            return None;
        }
        Some(&p.functions[f.index()])
    }

    fn closure(&mut self, c: &Closure, extra: usize) {
        for a in &c.captures {
            self.atom(a);
        }
        if let Some(g) = self.func(c.func) {
            let (nc, np, name) = (g.captures.len(), g.params.len(), g.name.clone());
            if nc != c.captures.len() || np != extra {
                self.err(format!("closure of {} expects {} captures and {} params, got {} and {}", name, nc, np, c.captures.len(), extra));
            }
        }
    }

    fn expr(&mut self, e: &IrExpr) {
        // Review F6: walk a `Let` spine iteratively.
        let mut e = e;
        while let IrExpr::Let { var, rhs, body, .. } = e {
            self.rhs(rhs);
            self.bind(*var);
            e = body;
        }
        match e {
            IrExpr::Atom(a) => self.atom(a),
            IrExpr::Let { .. } => unreachable!("let spines are walked above"),
            IrExpr::Switch { scrut, arms, default, .. } => {
                self.atom(scrut);
                for a in arms {
                    if let SwitchPat::Ctor { ty, tag } = &a.pat {
                        match self.p.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)) {
                            Some(c) if c.fields.len() == a.bindings.len() => {}
                            Some(c) => {
                                let m = format!("switch arm for {} binds {} fields, constructor has {}", c.name, a.bindings.len(), c.fields.len());
                                self.err(m)
                            }
                            None => self.err(format!("bad constructor {}/{}", ty.0, tag)),
                        }
                    } else if !a.bindings.is_empty() {
                        self.err("literal switch arm with bindings".into());
                    }
                    let saved = self.bound.clone();
                    for (l, _) in &a.bindings {
                        self.bind(*l);
                    }
                    self.expr(&a.body);
                    self.bound = saved;
                }
                if let Some(d) = default {
                    let saved = self.bound.clone();
                    self.expr(d);
                    self.bound = saved;
                }
            }
            IrExpr::Trap { .. } | IrExpr::Hole { .. } => {}
        }
    }

    fn rhs(&mut self, r: &IrRhs) {
        match r {
            IrRhs::Atom(a) => self.atom(a),
            IrRhs::Construct { ty, tag, args } => {
                args.iter().for_each(|a| self.atom(a));
                match self.p.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)) {
                    Some(c) if c.fields.len() == args.len() => {}
                    _ => self.err(format!("bad construct {}/{} with {} args", ty.0, tag, args.len())),
                }
            }
            IrRhs::Tuple(xs) | IrRhs::ArrayLit(xs) => xs.iter().for_each(|a| self.atom(a)),
            IrRhs::Record(fs) => {
                fs.iter().for_each(|(_, a)| self.atom(a));
                if fs.windows(2).any(|w| w[0].0 >= w[1].0) {
                    self.err("record fields not sorted".into());
                }
            }
            IrRhs::RecordUpdate { base, fields } => {
                self.atom(base);
                fields.iter().for_each(|(_, a)| self.atom(a));
            }
            IrRhs::FieldGet { base, .. } => self.atom(base),
            IrRhs::MakeClosure { func, captures } => {
                captures.iter().for_each(|a| self.atom(a));
                if let Some(g) = self.func(*func) {
                    if g.captures.len() != captures.len() {
                        let m = format!("closure of {} has {} captures, expected {}", g.name, captures.len(), g.captures.len());
                        self.err(m);
                    }
                }
            }
            IrRhs::CallDirect { func, args } => {
                args.iter().for_each(|a| self.atom(a));
                if let Some(g) = self.func(*func) {
                    if g.captures.len() + g.params.len() != args.len() {
                        let m = format!("call to {} passes {} args, expected {}", g.name, args.len(), g.captures.len() + g.params.len());
                        self.err(m);
                    }
                }
            }
            IrRhs::CallIndirect { callee, args } => {
                self.atom(callee);
                args.iter().for_each(|a| self.atom(a));
            }
            IrRhs::Builtin { op, args, arg_types } => {
                args.iter().for_each(|a| self.atom(a));
                if args.len() != op.arity() || arg_types.len() != args.len() {
                    self.err(format!("builtin {} with {} args", op.name(), args.len()));
                }
            }
            IrRhs::Perform { effect, op, args } => {
                args.iter().for_each(|a| self.atom(a));
                match self.p.effects.get(effect.index()).and_then(|e| e.ops.get(*op as usize)) {
                    Some(o) if o.params.len() == args.len() => {}
                    _ => self.err(format!("bad perform {}/{}", effect.0, op)),
                }
            }
            IrRhs::Handle(h) => {
                if let Some((_, init)) = &h.state {
                    self.atom(init);
                }
                self.closure(&h.body, 0);
                let ns = h.state.is_some() as usize;
                if let Some(r) = &h.ret {
                    self.closure(r, 1 + ns);
                }
                match self.p.effects.get(h.effect.index()) {
                    Some(eff) => {
                        let want: Vec<u32> = (0..eff.ops.len() as u32).collect();
                        let have: Vec<u32> = h.clauses.iter().map(|c| c.op).collect();
                        if want != have {
                            self.err(format!("handler for {} covers ops {:?}", eff.name, have));
                        }
                        let arities: Vec<usize> = eff.ops.iter().map(|o| o.params.len()).collect();
                        for c in &h.clauses {
                            let n = arities.get(c.op as usize).copied().unwrap_or(0);
                            self.closure(&c.handler, n + 1 + ns);
                        }
                    }
                    None => self.err(format!("bad effect {}", h.effect.0)),
                }
            }
            IrRhs::Resume { k, args } => {
                self.atom(k);
                args.iter().for_each(|a| self.atom(a));
                if args.is_empty() || args.len() > 2 {
                    self.err("resume takes 1 or 2 arguments".into());
                }
            }
            IrRhs::ContractCheck { cond, .. } => self.atom(cond),
            IrRhs::Expr(e) => {
                let saved = self.bound.clone();
                self.expr(e);
                self.bound = saved;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Printing (`ker ir`)

impl fmt::Display for IrType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list = |f: &mut fmt::Formatter<'_>, ts: &[IrType]| -> fmt::Result {
            for (i, t) in ts.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", t)?;
            }
            Ok(())
        };
        match self {
            IrType::Int => write!(f, "Int"),
            IrType::Float => write!(f, "Float"),
            IrType::Bool => write!(f, "Bool"),
            IrType::String => write!(f, "String"),
            IrType::Unit => write!(f, "Unit"),
            IrType::Array(t) => write!(f, "Array[{}]", t),
            IrType::Map(k, v) => write!(f, "Map[{}, {}]", k, v),
            IrType::Tuple(ts) => {
                write!(f, "(")?;
                list(f, ts)?;
                write!(f, ")")
            }
            IrType::Record(fs) => {
                write!(f, "{{")?;
                for (i, (n, t)) in fs.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}: {}", n, t)?;
                }
                write!(f, "}}")
            }
            IrType::Adt(id, ts) => {
                write!(f, "T{}", id.0)?;
                if !ts.is_empty() {
                    write!(f, "[")?;
                    list(f, ts)?;
                    write!(f, "]")?;
                }
                Ok(())
            }
            IrType::Fn(ps, r) => {
                write!(f, "fn(")?;
                list(f, ps)?;
                write!(f, ") -> {}", r)
            }
            IrType::Cont(ps, r) => {
                write!(f, "cont(")?;
                list(f, ps)?;
                write!(f, ") -> {}", r)
            }
            IrType::Param(i) => write!(f, "'{}", i),
            IrType::Erased => write!(f, "?"),
        }
    }
}

impl fmt::Display for Atom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Atom::Local(l) => write!(f, "%{}", l.0),
            Atom::Global(g) => write!(f, "@g{}", g.0),
            Atom::Int(n) => write!(f, "{}", n),
            Atom::Float(x) => write!(f, "{}", crate::fmt::float_literal(*x)),
            Atom::Bool(b) => write!(f, "{}", b),
            Atom::Str(s) => write!(f, "{}", crate::fmt::escape_string(s)),
            Atom::Unit => write!(f, "()"),
        }
    }
}

fn atoms(xs: &[Atom]) -> String {
    xs.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ")
}

impl Program {
    fn fname(&self, f: FnId) -> String {
        self.functions.get(f.index()).map(|x| x.name.clone()).unwrap_or_else(|| format!("fn{}", f.0))
    }

    fn closure_str(&self, c: &Closure) -> String {
        format!("{}[{}]", self.fname(c.func), atoms(&c.captures))
    }

    fn rhs_str(&self, r: &IrRhs, ind: usize, out: &mut String) {
        use std::fmt::Write;
        match r {
            IrRhs::Atom(a) => write!(out, "{}", a).unwrap(),
            IrRhs::Construct { ty, tag, args } => {
                let name = self.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)).map(|c| c.name.clone()).unwrap_or_else(|| format!("{}/{}", ty.0, tag));
                write!(out, "{}({})", name, atoms(args)).unwrap()
            }
            IrRhs::Tuple(xs) => write!(out, "({})", atoms(xs)).unwrap(),
            IrRhs::Record(fs) => write!(out, "{{{}}}", fs.iter().map(|(n, a)| format!("{} = {}", n, a)).collect::<Vec<_>>().join(", ")).unwrap(),
            IrRhs::RecordUpdate { base, fields } => write!(out, "{{{} | {}}}", base, fields.iter().map(|(n, a)| format!("{} = {}", n, a)).collect::<Vec<_>>().join(", ")).unwrap(),
            IrRhs::ArrayLit(xs) => write!(out, "[{}]", atoms(xs)).unwrap(),
            IrRhs::FieldGet { base, field } => match field {
                Field::Index(i) => write!(out, "{}.{}", base, i).unwrap(),
                Field::Label(l) => write!(out, "{}.{}", base, l).unwrap(),
            },
            IrRhs::MakeClosure { func, captures } => write!(out, "closure {}[{}]", self.fname(*func), atoms(captures)).unwrap(),
            IrRhs::CallDirect { func, args } => write!(out, "call {}({})", self.fname(*func), atoms(args)).unwrap(),
            IrRhs::CallIndirect { callee, args } => write!(out, "call_indirect {}({})", callee, atoms(args)).unwrap(),
            IrRhs::Builtin { op, args, .. } => write!(out, "builtin {}({})", op.name(), atoms(args)).unwrap(),
            IrRhs::Perform { effect, op, args } => {
                let name = self.effects.get(effect.index()).map(|e| format!("{}.{}", e.name, e.ops.get(*op as usize).map(|o| o.name.as_str()).unwrap_or("?"))).unwrap_or_default();
                write!(out, "perform {}({})", name, atoms(args)).unwrap()
            }
            IrRhs::Handle(h) => {
                let ename = self.effects.get(h.effect.index()).map(|e| e.name.clone()).unwrap_or_default();
                write!(out, "handle {} body={}", ename, self.closure_str(&h.body)).unwrap();
                if let Some((t, init)) = &h.state {
                    write!(out, " state: {} = {}", t, init).unwrap();
                }
                if let Some(r) = &h.ret {
                    write!(out, " return={}", self.closure_str(r)).unwrap();
                }
                for c in &h.clauses {
                    let oname = self.effects.get(h.effect.index()).and_then(|e| e.ops.get(c.op as usize)).map(|o| o.name.clone()).unwrap_or_default();
                    write!(out, "\n{}  {} [{}] => {}", "  ".repeat(ind), oname, c.resume.as_str(), self.closure_str(&c.handler)).unwrap();
                }
            }
            IrRhs::Resume { k, args } => write!(out, "resume {}({})", k, atoms(args)).unwrap(),
            IrRhs::ContractCheck { kind, cond, message, .. } => write!(out, "check {} {} {:?}", kind.as_str(), cond, message).unwrap(),
            IrRhs::Expr(e) => {
                out.push('\n');
                self.expr_str(e, ind + 1, out);
            }
        }
    }

    fn expr_str(&self, e: &IrExpr, ind: usize, out: &mut String) {
        use std::fmt::Write;
        let pad = "  ".repeat(ind);
        // Review F6: print a `Let` spine iteratively.
        let mut e = e;
        while let IrExpr::Let { var, ty, rhs, body } = e {
            write!(out, "{}let %{}: {} = ", pad, var.0, ty).unwrap();
            self.rhs_str(rhs, ind, out);
            if !out.ends_with('\n') {
                out.push('\n');
            }
            e = body;
        }
        match e {
            IrExpr::Atom(a) => writeln!(out, "{}ret {}", pad, a).unwrap(),
            IrExpr::Let { .. } => unreachable!("let spines are printed above"),
            IrExpr::Switch { scrut, arms, default, .. } => {
                writeln!(out, "{}switch {} {{", pad, scrut).unwrap();
                for a in arms {
                    let pat = match &a.pat {
                        SwitchPat::Ctor { ty, tag } => self.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)).map(|c| c.name.clone()).unwrap_or_default(),
                        SwitchPat::Int(n) => n.to_string(),
                        SwitchPat::Float(x) => crate::fmt::float_literal(*x),
                        SwitchPat::Str(s) => crate::fmt::escape_string(s),
                        SwitchPat::Bool(b) => b.to_string(),
                    };
                    let binds = a.bindings.iter().map(|(l, t)| format!("%{}: {}", l.0, t)).collect::<Vec<_>>().join(", ");
                    if binds.is_empty() {
                        writeln!(out, "{}  {} =>", pad, pat).unwrap();
                    } else {
                        writeln!(out, "{}  {}({}) =>", pad, pat, binds).unwrap();
                    }
                    self.expr_str(&a.body, ind + 2, out);
                }
                if let Some(d) = default {
                    writeln!(out, "{}  _ =>", pad).unwrap();
                    self.expr_str(d, ind + 2, out);
                }
                writeln!(out, "{}}}", pad).unwrap();
            }
            IrExpr::Trap { message, .. } => writeln!(out, "{}trap {:?}", pad, message).unwrap(),
            IrExpr::Hole { name, ty, .. } => writeln!(out, "{}hole ?{}: {}", pad, name, ty).unwrap(),
        }
    }
}

impl fmt::Display for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "// Ker Core IR v{} (source {})", IR_VERSION, &self.source_digest[..16.min(self.source_digest.len())])?;
        for t in &self.types {
            let ctors: Vec<String> = t
                .ctors
                .iter()
                .map(|c| if c.fields.is_empty() { c.name.clone() } else { format!("{}({})", c.name, c.fields.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")) })
                .collect();
            writeln!(f, "type T{} {}[{}] = {}", t.id.0, t.name, t.params.join(", "), ctors.join(" | "))?;
        }
        for e in &self.effects {
            let ops: Vec<String> = e.ops.iter().map(|o| format!("{}({}) -> {}", o.name, o.params.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "), o.ret)).collect();
            writeln!(f, "effect E{} {}{}{{ {} }}", e.id.0, e.name, if e.host { " (host) " } else { " " }, ops.join(", "))?;
        }
        for g in &self.globals {
            writeln!(f, "global @g{} {}: {} = {}()", g.id.0, g.name, g.ty, self.fname(g.init))?;
        }
        for func in &self.functions {
            let caps = func.captures.iter().map(|(l, t)| format!("%{}: {}", l.0, t)).collect::<Vec<_>>().join(", ");
            let ps = func.params.iter().map(|(l, t)| format!("%{}: {}", l.0, t)).collect::<Vec<_>>().join(", ");
            writeln!(f, "\nfn {} [{}]({}) -> {}  // {:?}", func.name, caps, ps, func.ret, func.kind)?;
            let mut s = String::new();
            self.expr_str(&func.body, 1, &mut s);
            write!(f, "{}", s)?;
        }
        for t in &self.tests {
            writeln!(f, "test {:?} = {}", t.name, self.fname(t.func))?;
        }
        for p in &self.props {
            writeln!(f, "prop {:?} = {}", p.name, self.fname(p.func))?;
        }
        if let Some(e) = self.entry {
            writeln!(f, "entry {}", self.fname(e))?;
        }
        Ok(())
    }
}
