//! Surface syntax tree. Sugar (`|>`, `with`, loops, `var`, interpolation) is kept so the formatter can
//! reproduce it; later passes desugar locally. Every expression, pattern and
//! binder carries a [`NodeId`] unique across the whole compilation.

use crate::span::Span;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct NodeId(pub u32);

#[derive(Clone, Debug, PartialEq)]
pub struct Module {
    pub items: Vec<Item>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub kind: ItemKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ItemKind {
    Use(UseDecl),
    Type(TypeDecl),
    Alias(AliasDecl),
    Effect(EffectDecl),
    Trait(TraitDecl),
    Impl(ImplDecl),
    Fn(FnDecl),
    Let(LetDecl),
    Test(TestDecl),
    Prop(PropDecl),
    /// `struct Config { host: String, port: Int }` (v0.2a).
    Struct(StructDecl),
    /// `alias Console = {Stdout, Stderr, Stdin}` (v0.2a).
    Row(RowAliasDecl),
}

impl ItemKind {
    pub fn name(&self) -> String {
        match self {
            ItemKind::Use(u) => u.path.join("::"),
            ItemKind::Type(t) => t.name.clone(),
            ItemKind::Alias(a) => a.name.clone(),
            ItemKind::Effect(e) => e.name.clone(),
            ItemKind::Trait(t) => t.name.clone(),
            ItemKind::Impl(i) => format!("impl {}[{}]", i.trait_name.name, crate::fmt::type_to_string(&i.ty)),
            ItemKind::Fn(f) => f.name.clone(),
            ItemKind::Let(l) => l.name.clone(),
            ItemKind::Test(t) => t.name.clone(),
            ItemKind::Prop(p) => p.name.clone(),
            ItemKind::Struct(s) => s.name.clone(),
            ItemKind::Row(r) => r.name.clone(),
        }
    }
}

/// Item visibility: private (default), `pub(pkg)` or `pub`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Visibility {
    #[default]
    Private,
    /// `pub(pkg)`: visible inside the defining package only.
    PubPkg,
    Pub,
}

impl Visibility {
    /// Visible outside its module (`pub` or `pub(pkg)`).
    pub fn is_pub(self) -> bool {
        !matches!(self, Visibility::Private)
    }

    /// Source text including the trailing space (`""` for private).
    pub fn prefix(self) -> &'static str {
        match self {
            Visibility::Private => "",
            Visibility::PubPkg => "pub(pkg) ",
            Visibility::Pub => "pub ",
        }
    }
}

/// `@fbip`, `@fbip(0)`, `@tco`, `@kernel`. Totality is the `total fn`
/// modifier (Wave 2D), not an attribute.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrKind {
    /// `@fbip` (`None`) or `@fbip(n)`: at most `n` fresh allocations.
    Fbip(Option<u32>),
    Tco,
    Kernel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attr {
    pub kind: AttrKind,
    pub span: Span,
}

impl Attr {
    pub fn to_text(&self) -> String {
        match self.kind {
            AttrKind::Fbip(None) => "@fbip".into(),
            AttrKind::Fbip(Some(n)) => format!("@fbip({})", n),
            AttrKind::Tco => "@tco".into(),
            AttrKind::Kernel => "@kernel".into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct UseDecl {
    /// `pub use` re-exports.
    pub vis: Visibility,
    /// `use a::b` → path `[a, b]`, items empty. `use a::b::{x, T}` → path `[a, b]`, items `[x, T]`.
    pub path: Vec<String>,
    pub items: Vec<(String, Span)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    /// Qualifier segments (`dict` in `dict::insert`); empty when unqualified.
    pub qual: Vec<String>,
    pub name: String,
    pub span: Span,
}

impl Path {
    pub fn simple(name: impl Into<String>, span: Span) -> Path {
        Path { qual: Vec::new(), name: name.into(), span }
    }

    pub fn to_text(&self) -> String {
        if self.qual.is_empty() {
            self.name.clone()
        } else {
            format!("{}::{}", self.qual.join("::"), self.name)
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Invariant {
    /// `spec invariant` (checked in test/debug only, erased in release, never assumed).
    pub is_spec: bool,
    pub expr: Expr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TypeDecl {
    pub vis: Visibility,
    pub opaque: bool,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<String>,
    pub variants: Vec<Variant>,
    /// `derive(Eq, Show)`: any trait path; derivability is semantic.
    pub derives: Vec<Path>,
    /// `invariant expr` / `spec invariant expr` clauses.
    pub invariants: Vec<Invariant>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Variant {
    /// `@attr(...)` attributes written before the constructor name.
    pub attrs: Vec<MetaAttr>,
    pub name: String,
    pub fields: VariantFields,
    pub span: Span,
}

/// A named field of a `struct` or of a named-field variant.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldDef {
    /// `@attr(...)` attributes written before the field name.
    pub attrs: Vec<MetaAttr>,
    pub name: String,
    pub name_span: Span,
    pub ty: TypeExpr,
    pub span: Span,
}

/// A data attribute on a struct field or a variant, such as
/// `@codec(rename = "user_id")` (v0.2a grammar seam). It is parsed,
/// formatted and hashed, and carries no meaning yet, so schema and codec
/// annotations can arrive later without changing the frozen grammar.
#[derive(Clone, Debug, PartialEq)]
pub struct MetaAttr {
    pub name: String,
    /// `None` for a bare `@name`; `Some` (possibly empty) for `@name(...)`.
    pub args: Option<Vec<MetaArg>>,
    pub span: Span,
}

/// One argument of a [`MetaAttr`]: `value` or `key = value`, where the
/// value is a single literal or name, kept as its exact source text.
#[derive(Clone, Debug, PartialEq)]
pub struct MetaArg {
    pub key: Option<String>,
    pub value: String,
    pub span: Span,
}

impl MetaAttr {
    pub fn to_text(&self) -> String {
        let mut s = format!("@{}", self.name);
        if let Some(args) = &self.args {
            let a: Vec<String> = args
                .iter()
                .map(|a| match &a.key {
                    Some(k) => format!("{} = {}", k, a.value),
                    None => a.value.clone(),
                })
                .collect();
            s.push_str(&format!("({})", a.join(", ")));
        }
        s
    }
}

/// `Point(Float, Float)` (or a nullary `Empty`) vs `Rect { w: Float, h: Float }`.
#[derive(Clone, Debug, PartialEq)]
pub enum VariantFields {
    Tuple(Vec<TypeExpr>),
    Named(Vec<FieldDef>),
}

impl VariantFields {
    /// Field types in declaration order, whichever form.
    pub fn types(&self) -> Vec<&TypeExpr> {
        match self {
            VariantFields::Tuple(ts) => ts.iter().collect(),
            VariantFields::Named(fs) => fs.iter().map(|f| &f.ty).collect(),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            VariantFields::Tuple(ts) => ts.len(),
            VariantFields::Named(fs) => fs.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn is_named(&self) -> bool {
        matches!(self, VariantFields::Named(_))
    }
}

/// `pub opaque struct Pair[a, b] { fst: a, snd: b } derive(Eq) invariant ...`.
#[derive(Clone, Debug, PartialEq)]
pub struct StructDecl {
    pub vis: Visibility,
    pub opaque: bool,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<String>,
    pub fields: Vec<FieldDef>,
    pub derives: Vec<Path>,
    pub invariants: Vec<Invariant>,
}

/// `pub alias Console = {Stdout, Stderr, Stdin}`, `alias MyRow[e] = {ReadFS | e}`.
#[derive(Clone, Debug, PartialEq)]
pub struct RowAliasDecl {
    pub vis: Visibility,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<String>,
    pub row: RowExpr,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AliasDecl {
    pub vis: Visibility,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<String>,
    pub ty: TypeExpr,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EffectDecl {
    pub vis: Visibility,
    /// `cap effect`: a scoped capability, instanced as `ReadDir@s`.
    pub is_cap: bool,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<String>,
    pub ops: Vec<OpSig>,
}

/// Effect operation kind (Tool-of-Thought v0.2a). A bare `op(...) -> T` is
/// call-like (`Plain`: tail-resumptive); an operation returning `Never` is
/// abortive; `ctl` and `multi` opt into one-shot and multi-shot control.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpMod {
    /// Call-like (the default, written bare): every clause ends in a tail
    /// `resume(...)` or diverges.
    Plain,
    /// At-most-once control operation (`ctl`): the clause may skip
    /// `resume`, store the continuation, or run code after it.
    Ctl,
    /// Unwinds to the handler; no `resume` (an operation `-> Never`).
    Abort,
    /// May resume more than once (`multi`).
    Multi,
}

impl OpMod {
    /// The modifier keyword as written (empty for the bare and `-> Never`
    /// kinds, which have none).
    pub fn as_str(self) -> &'static str {
        match self {
            OpMod::Plain | OpMod::Abort => "",
            OpMod::Ctl => "ctl",
            OpMod::Multi => "multi",
        }
    }

    /// A stable name for the kind (diagnostics and semantic hashes).
    pub fn kind_name(self) -> &'static str {
        match self {
            OpMod::Plain => "plain",
            OpMod::Ctl => "ctl",
            OpMod::Abort => "never",
            OpMod::Multi => "multi",
        }
    }
}

/// An operation signature in an `effect` or a method in a `trait`.
#[derive(Clone, Debug, PartialEq)]
pub struct OpSig {
    pub name: String,
    pub params: Vec<(String, TypeExpr)>,
    pub ret: TypeExpr,
    pub row: Option<RowExpr>,
    pub span: Span,
    /// Explicit modifier as written (`ctl` / `multi`; `None` = bare).
    pub modifier: Option<OpMod>,
    pub attrs: Vec<Attr>,
    /// `total fn` (trait methods only).
    pub is_total: bool,
    /// Default method body (traits only).
    pub default_body: Option<Block>,
}

impl OpSig {
    /// The operation's kind: the explicit `ctl`/`multi`, else abortive when
    /// it returns `Never`, else call-like.
    pub fn op_mod(&self) -> OpMod {
        match self.modifier {
            Some(m) => m,
            None if self.ret.is_never_name() => OpMod::Abort,
            None => OpMod::Plain,
        }
    }
}

impl TypeExpr {
    /// Is this the plain type name `Never`?
    pub fn is_never_name(&self) -> bool {
        matches!(self, TypeExpr::Named { path, args, .. } if args.is_empty() && path.qual.is_empty() && path.name == "Never")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraitDecl {
    pub vis: Visibility,
    pub name: String,
    pub name_span: Span,
    pub param: String,
    /// `trait IndexSet[c] : Index[c]`.
    pub supertraits: Vec<Bound>,
    /// `type Item;`
    pub assoc_types: Vec<(String, Span)>,
    pub methods: Vec<OpSig>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bound {
    pub trait_name: Path,
    pub ty: TypeExpr,
    /// Associated-type equalities: `Iterable[c, Item = Int]`.
    pub assoc_eqs: Vec<(String, TypeExpr, Span)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImplDecl {
    pub trait_name: Path,
    pub ty: TypeExpr,
    pub bounds: Vec<Bound>,
    /// `type Item = a;`
    pub assoc_types: Vec<(String, TypeExpr, Span)>,
    pub methods: Vec<FnDecl>,
}

/// A function or lambda parameter. A simple `x` / `x: T` parameter has
/// `pat == None` and binds `name` with binder `id`. An irrefutable
/// destructuring parameter (`Dual(a, da): Dual`) has `pat == Some(..)`;
/// `name` is then a synthesized hidden binder (`$0`, `$1`, ...) that later
/// passes destructure with `let pat = name`.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub id: NodeId,
    pub name: String,
    pub ty: Option<TypeExpr>,
    pub span: Span,
    pub pat: Option<Pat>,
}

impl Param {
    /// True for a plain identifier parameter.
    pub fn is_simple(&self) -> bool {
        self.pat.is_none()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractKind {
    Requires,
    Ensures,
    Decreases,
    /// `spec requires`: arbitrary pure predicate, checked in test/debug only.
    SpecRequires,
    /// `spec ensures`.
    SpecEnsures,
}

impl ContractKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ContractKind::Requires => "requires",
            ContractKind::Ensures => "ensures",
            ContractKind::Decreases => "decreases",
            ContractKind::SpecRequires => "spec requires",
            ContractKind::SpecEnsures => "spec ensures",
        }
    }

    pub fn is_spec(self) -> bool {
        matches!(self, ContractKind::SpecRequires | ContractKind::SpecEnsures)
    }

    /// `requires` or `spec requires`.
    pub fn is_requires(self) -> bool {
        matches!(self, ContractKind::Requires | ContractKind::SpecRequires)
    }

    /// `ensures` or `spec ensures`.
    pub fn is_ensures(self) -> bool {
        matches!(self, ContractKind::Ensures | ContractKind::SpecEnsures)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Contract {
    pub kind: ContractKind,
    pub expr: Expr,
    pub span: Span,
    /// Binder for `result` inside an `ensures`.
    pub result_id: NodeId,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FnDecl {
    pub vis: Visibility,
    /// `@fbip(0)`, `@tco`, ...
    pub attrs: Vec<Attr>,
    /// `total fn`: the function must terminate (no `Div` in its row).
    pub is_total: bool,
    /// The `total` keyword (for the repair that drops it).
    pub total_kw: Option<Span>,
    /// Written `fn f(x) = expr` (kept so `ker fmt` round-trips the short form).
    pub expr_body: bool,
    /// Binder id of the function name (used for local `fn`s).
    pub id: NodeId,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<Param>,
    pub ret: Option<TypeExpr>,
    pub row: Option<RowExpr>,
    pub bounds: Vec<Bound>,
    pub contracts: Vec<Contract>,
    pub body: Block,
    pub span: Span,
}

impl FnDecl {
    /// Byte offset right after the return type (or `)` of the parameter list).
    pub fn signature_end(&self) -> usize {
        if let Some(r) = &self.row {
            r.span.end
        } else if let Some(t) = &self.ret {
            t.span().end
        } else {
            self.params.last().map(|p| p.span.end).unwrap_or(self.name_span.end)
        }
    }

    pub fn fully_annotated(&self) -> bool {
        self.ret.is_some() && self.params.iter().all(|p| p.ty.is_some())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LetDecl {
    pub vis: Visibility,
    pub name: String,
    pub name_span: Span,
    pub ty: Option<TypeExpr>,
    pub value: Expr,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TestDecl {
    pub name: String,
    pub body: Block,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PropDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub body: Block,
}

// ---------------------------------------------------------------------------
// Types

#[derive(Clone, Debug, PartialEq)]
pub enum TypeExpr {
    /// `Int`, `Tree[k]`, `dict::Dict[k, v]`.
    Named { path: Path, args: Vec<TypeExpr>, span: Span },
    /// Type variable `a`.
    Var(String, Span),
    /// `()` is `Unit`; `(a, b)` a tuple.
    Tuple(Vec<TypeExpr>, Span),
    /// `(a) -> b ! e`; `is_total` for `total (a) -> b`.
    Fn { params: Vec<TypeExpr>, ret: Box<TypeExpr>, row: Option<RowExpr>, span: Span, is_total: bool },
    Record { fields: Vec<(String, TypeExpr)>, rest: Option<String>, span: Span },
    /// `_`: a type left for inference.
    Infer(Span),
}

impl TypeExpr {
    pub fn span(&self) -> Span {
        match self {
            TypeExpr::Named { span, .. }
            | TypeExpr::Var(_, span)
            | TypeExpr::Tuple(_, span)
            | TypeExpr::Fn { span, .. }
            | TypeExpr::Record { span, .. }
            | TypeExpr::Infer(span) => *span,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RowLabel {
    pub name: Path,
    pub args: Vec<TypeExpr>,
    /// Scoped capability instance: `ReadDir@s`.
    pub instance: Option<TypeExpr>,
    pub span: Span,
}

/// Effect row: `e`, `{}`, `{Console, State[Int] | e}`.
#[derive(Clone, Debug, PartialEq)]
pub struct RowExpr {
    pub labels: Vec<RowLabel>,
    pub rest: Option<String>,
    pub span: Span,
}

// ---------------------------------------------------------------------------
// Expressions

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub id: NodeId,
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Pipe,
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Concat,
    Add,
    Sub,
    Mul,
    Div,
    /// `%`: Python floored modulo.
    Mod,
}

impl BinOp {
    pub fn as_str(self) -> &'static str {
        match self {
            BinOp::Pipe => "|>",
            BinOp::Or => "or",
            BinOp::And => "and",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::Concat => "++",
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Mod => "%",
        }
    }

    /// Binding power; higher binds tighter.
    pub fn precedence(self) -> u8 {
        match self {
            BinOp::Pipe => 1,
            BinOp::Or => 2,
            BinOp::And => 3,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => 4,
            BinOp::Concat => 5,
            BinOp::Add | BinOp::Sub => 6,
            BinOp::Mul | BinOp::Div | BinOp::Mod => 7,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    Int(i64),
    /// An integer literal too large for `Int`: its exact digits (`_`
    /// removed). Kept so a future arbitrary-precision `from_int` (`BigInt`,
    /// `Decimal`) never loses precision; the checker rejects it today.
    BigInt(String),
    Float(f64),
    Str(String),
    Bool(bool),
    Unit,
    /// Lowercase name, possibly qualified (`dict::insert`).
    Var(Path),
    /// Constructor name (`Some`, `Leaf`), possibly qualified.
    Ctor(Path),
    Hole(String),
    Call(Box<Expr>, Vec<Expr>),
    Field(Box<Expr>, String, Span),
    Index(Box<Expr>, Box<Expr>),
    Unary(UnOp, Box<Expr>),
    /// Includes `|>` (kept as sugar).
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Lambda(Vec<Param>, Block),
    If(Box<Expr>, Block, Option<Box<Expr>>),
    Match(Box<Expr>, Vec<Arm>),
    Handle(Box<Expr>, Box<Handler>),
    Block(Block),
    Record(Vec<FieldInit>),
    RecordUpdate(Box<Expr>, Vec<FieldInit>),
    Array(Vec<Expr>),
    Tuple(Vec<Expr>),
    Ascribe(Box<Expr>, TypeExpr),
    Assert(Box<Expr>),
    /// `resume(v)`, or `resume()` for `resume(())`.
    Resume(Vec<Expr>),
    /// `"hello {name}"`: an interpolated string (plain strings stay `Str`).
    Interp(Vec<InterpPart>),
    /// `for pat in iter { body }`.
    For { pat: Pat, iter: Box<Expr>, body: Block },
    /// `while cond { body }`.
    While { cond: Box<Expr>, body: Block },
    Break,
    Continue,
    /// `return` / `return expr`.
    Return(Option<Box<Expr>>),
    /// Postfix `expr?`.
    Try(Box<Expr>),
    /// `_` as an argument of the call on the right of `|>`.
    Placeholder,
    /// `Config { host, port: 80 }`, `Config { ..cfg, port: 8080 }`,
    /// `Rect { w: 1.0, h: 2.0 }`.
    StructLit { path: Path, base: Option<Box<Expr>>, fields: Vec<FieldInit> },
    /// `["a": 1, "b": 2]` or `[:]` (empty dict literal).
    Dict(Vec<(Expr, Expr)>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum InterpPart {
    Lit(String),
    Expr { expr: Expr, spec: Option<String> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldInit {
    pub name: String,
    pub name_span: Span,
    pub value: Expr,
    /// `Config { host }`: `value` is the synthesized variable `host`.
    pub punned: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Arm {
    pub pat: Pat,
    pub guard: Option<Expr>,
    pub body: Expr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Handler {
    /// Handler state — binder id, name, initial value, written
    /// `handle body() state s = init { ... }`. Each operation clause sees it
    /// as a clause-scoped `var` (`s = next` before `resume(v)`).
    pub state: Option<(NodeId, String, Expr)>,
    /// `handle body() as h { ... }`: binder id, name, span.
    pub as_name: Option<(NodeId, String, Span)>,
    pub ret: Option<(Pat, Expr)>,
    pub clauses: Vec<OpClause>,
    /// `finally => e` (reads the handler `state` by name).
    pub finally: Option<FinallyClause>,
    /// From `{` to `}`.
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FinallyClause {
    pub body: Expr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpClause {
    pub op: Path,
    pub params: Vec<Pat>,
    pub body: Expr,
    pub span: Span,
    /// Binder for `resume` in this clause.
    pub resume_id: NodeId,
    /// Binder for the state variable as seen by this clause.
    pub state_id: NodeId,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Let { pat: Pat, ty: Option<TypeExpr>, value: Expr, span: Span },
    /// `with f(args);` or `with pat <- f(args);` — the rest of the block
    /// becomes a trailing lambda argument (taking `pat` when present).
    With { pat: Option<Pat>, expr: Expr, span: Span },
    Fn(Box<FnDecl>),
    Expr(Expr),
    /// `var x = init;` / `var x: T = init;` — binder id, name.
    Var { id: NodeId, name: String, name_span: Span, ty: Option<TypeExpr>, value: Expr, span: Span },
    /// `x = v;`, `x += v;`, `xs[i] = v;`, `grid[i][j] += v;`.
    Assign { target: Place, op: Option<AssignOp>, value: Expr, span: Span },
}

/// One segment of an assignable place path: `.field` or `[idx]`.
#[derive(Clone, Debug, PartialEq)]
pub enum PlaceSeg {
    Field(String, Span),
    Index(Expr),
}

/// An assignable place: a `var` name followed by zero or more field/index segments
/// (`x`, `xs[i]`, `cfg.port`, `q[i].pos.x`, `grid[i][j]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Place {
    /// Node id of the root variable reference (resolved like an `ExprKind::Var`).
    pub id: NodeId,
    pub name: String,
    pub name_span: Span,
    /// Outermost-to-innermost field/index segments (`q[i].pos.x` -> `[Index(i), Field("pos"), Field("x")]`).
    pub segs: Vec<PlaceSeg>,
    pub span: Span,
}

/// Compound assignment operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AssignOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl AssignOp {
    pub fn as_str(self) -> &'static str {
        match self {
            AssignOp::Add => "+=",
            AssignOp::Sub => "-=",
            AssignOp::Mul => "*=",
            AssignOp::Div => "/=",
        }
    }

    pub fn bin_op(self) -> BinOp {
        match self {
            AssignOp::Add => BinOp::Add,
            AssignOp::Sub => BinOp::Sub,
            AssignOp::Mul => BinOp::Mul,
            AssignOp::Div => BinOp::Div,
        }
    }
}

impl Stmt {
    pub fn span(&self) -> Span {
        match self {
            Stmt::Let { span, .. } | Stmt::With { span, .. } | Stmt::Var { span, .. } | Stmt::Assign { span, .. } => *span,
            Stmt::Fn(f) => f.span,
            Stmt::Expr(e) => e.span,
        }
    }
}

// ---------------------------------------------------------------------------
// Patterns

#[derive(Clone, Debug, PartialEq)]
pub struct Pat {
    pub id: NodeId,
    pub kind: PatKind,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PatKind {
    Wild,
    Var(String),
    As(String, Box<Pat>),
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Unit,
    Ctor(Path, Vec<Pat>),
    Tuple(Vec<Pat>),
    /// `{ x, y: p, .. }`; `None` sub-pattern means field punning.
    Record(Vec<(String, Option<Pat>, NodeId)>, bool),
    /// `Config { host, port: p, .. }`: a named-field struct or variant
    /// pattern (`None` sub-pattern means punning; `true` means `..`).
    Struct(Path, Vec<(String, Option<Pat>, NodeId)>, bool),
}

impl Pat {
    /// Binder ids introduced by this pattern, with names, in source order.
    pub fn binders(&self) -> Vec<(NodeId, String)> {
        let mut out = Vec::new();
        self.collect_binders(&mut out);
        out
    }

    fn collect_binders(&self, out: &mut Vec<(NodeId, String)>) {
        match &self.kind {
            PatKind::Var(n) => out.push((self.id, n.clone())),
            PatKind::As(n, p) => {
                out.push((self.id, n.clone()));
                p.collect_binders(out);
            }
            PatKind::Ctor(_, ps) | PatKind::Tuple(ps) => ps.iter().for_each(|p| p.collect_binders(out)),
            PatKind::Record(fs, _) | PatKind::Struct(_, fs, _) => {
                for (name, p, id) in fs {
                    match p {
                        Some(p) => p.collect_binders(out),
                        None => out.push((*id, name.clone())),
                    }
                }
            }
            _ => {}
        }
    }

    pub fn is_irrefutable_syntax(&self) -> bool {
        match &self.kind {
            PatKind::Wild | PatKind::Var(_) | PatKind::Unit => true,
            PatKind::As(_, p) => p.is_irrefutable_syntax(),
            PatKind::Tuple(ps) => ps.iter().all(|p| p.is_irrefutable_syntax()),
            PatKind::Record(fs, _) => fs.iter().all(|(_, p, _)| p.as_ref().map(|p| p.is_irrefutable_syntax()).unwrap_or(true)),
            _ => false,
        }
    }
}

impl Expr {
    /// `if`, `match`, `handle`, loops and blocks end a statement without `;`
    /// even on the same line.
    pub fn is_block_like(&self) -> bool {
        matches!(
            self.kind,
            ExprKind::If(..)
                | ExprKind::Match(..)
                | ExprKind::Handle(..)
                | ExprKind::Block(_)
                | ExprKind::For { .. }
                | ExprKind::While { .. }
        )
    }

    /// For `a |> f(b)` returns `(f, [a, b])`; for a plain call `(f, args)`.
    pub fn call_parts(&self) -> Option<(&Expr, Vec<&Expr>)> {
        match &self.kind {
            ExprKind::Call(f, args) => Some((f, args.iter().collect())),
            ExprKind::Binary(BinOp::Pipe, lhs, rhs) => match &rhs.kind {
                ExprKind::Call(f, args) => {
                    let mut all = vec![&**lhs];
                    all.extend(args.iter());
                    Some((f, all))
                }
                _ => Some((rhs, vec![&**lhs])),
            },
            _ => None,
        }
    }
}
