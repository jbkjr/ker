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
    /// Visible outside its package (`pub` only).
    pub fn is_pub(self) -> bool {
        matches!(self, Visibility::Pub)
    }

    /// Visible outside its module within the same package (`pub` or `pub(pkg)`).
    pub fn is_pkg_visible(self) -> bool {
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
    /// `@kernel` (v0.8): a pure `total fn` over tensors that exports to
    /// StableHLO; strict `sum` is rejected inside (`E_KERNEL_STRICT_SUM`).
    Kernel,
    /// `@exact` (v0.8): no fast reassociating contraction (`@`,
    /// `reduce_sum`, ...) may run inside (`E_EXACT_FAST_OP`).
    Exact,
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
            AttrKind::Exact => "@exact".into(),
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
    /// v1.2: `type Tls drop kh_tls_free` inside `extern "C" { ... }`: an
    /// opaque foreign handle type (no constructors).
    pub ext: Option<ExternType>,
}

/// v1.2: the `extern "C" { ... }` block a declaration was written in. The
/// parser flattens a block into its items (each keeps this record, so later
/// passes see ordinary `fn` and `type` declarations) and the formatter
/// regroups consecutive items of one block.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternBlock {
    /// The ABI string as written (only `"C"` is accepted: `E_EXTERN_ABI`).
    pub abi: String,
    pub abi_span: Span,
    /// `pub extern "C" { ... }` (or `pub(pkg)`): the visibility every item
    /// inside gets; `Private` lets each item carry its own.
    pub vis: Visibility,
    /// The whole block, `extern` to `}` (identifies the block).
    pub span: Span,
}

/// v1.2: a foreign function declared in an `extern "C"` block. Its
/// `FnDecl` has an empty body; the signature (with `out` parameters) is
/// the C contract.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternFn {
    pub block: ExternBlock,
    /// `= "real_symbol"`: the C symbol when it differs from the Ker name.
    pub alias: Option<(String, Span)>,
}

/// v1.2: a foreign handle type declared in an `extern "C"` block.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternType {
    pub block: ExternBlock,
    /// The C function `void drop(void *)` that releases a handle, exactly once.
    pub drop: String,
    pub drop_span: Span,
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
    /// `port: Int = 8080`: the value a struct literal that omits the field
    /// gets (v0.4; struct fields only). Evaluated fresh at each literal.
    pub default: Option<Expr>,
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
    /// From `{` to `}` around the field list.
    pub body_span: Span,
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
    /// `law name(params) { ... }` items (v0.4 L1).
    pub laws: Vec<LawDecl>,
}

/// An executable algebraic law inside a `trait` or `effect` (v0.4 L1):
/// `law assoc(x: a, y: a, z: a) { combine(combine(x, y), z) == combine(x, combine(y, z)) }`,
/// optionally guarded (`requires (x != zero())`) or written as an
/// equivalence of two computations (`law put_put(a: s, b: s) { put(a); put(b) } == { put(b) }`).
#[derive(Clone, Debug, PartialEq)]
pub struct LawDecl {
    pub name: String,
    pub name_span: Span,
    pub params: Vec<Param>,
    /// `requires (guard)`: inputs failing the guard are vacuously lawful.
    pub requires: Option<Expr>,
    /// A `Bool` law body, or the left-hand computation of an equivalence.
    pub body: Block,
    /// `== { rhs }`: the law states `body` and `rhs` are observably equal.
    pub rhs: Option<Block>,
    pub span: Span,
}

/// `@unlawful("reason")` / `@unlawful(law, "reason")` on an `impl`: the
/// impl knowingly breaks the trait's laws (all, or the named one). The
/// reason is mandatory and is reported by `ker audit`.
#[derive(Clone, Debug, PartialEq)]
pub struct Unlawful {
    pub law: Option<(String, Span)>,
    pub reason: String,
    pub span: Span,
}

/// `test laws State[Int] for run_state`: check an effect's laws against a
/// handler function whose last parameter is the handled computation.
#[derive(Clone, Debug, PartialEq)]
pub struct LawBinding {
    pub effect: Path,
    pub args: Vec<TypeExpr>,
    pub handler: Path,
    pub span: Span,
    /// How each side's handler is observed (v0.4-rc4b, Fable High):
    /// `test laws E for h` compares results and final handler state,
    /// `... without state` only results, `... by obs` results plus what
    /// `obs()` returns when run under the handler after the side.
    pub observe: LawObserve,
}

/// What a `test laws` binding compares besides each side's result.
#[derive(Clone, Debug, PartialEq)]
pub enum LawObserve {
    /// The handlers' final state (with the state type's `Eq` impl when it
    /// has one).
    State,
    /// `without state`: the results (and output) only.
    WithoutState,
    /// `by obs`: the result of `obs()` (a function of no arguments that
    /// may perform the effect's operations), run after the side under the
    /// same handler.
    By(Path),
}

impl LawObserve {
    /// The modifier as written after the handler (empty for the default).
    pub fn suffix(&self) -> String {
        match self {
            LawObserve::State => String::new(),
            LawObserve::WithoutState => " without state".into(),
            LawObserve::By(p) => format!(" by {}", p.to_text()),
        }
    }
}

/// Verification status of one law for one instance (v0.4 L1). Only
/// `Proved` may ever license a compiler rewrite; sampling gives `Tested`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LawStatus {
    Unchecked,
    Tested,
    Proved,
    Unlawful(String),
}

impl LawStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            LawStatus::Unchecked => "unchecked",
            LawStatus::Tested => "tested",
            LawStatus::Proved => "proved",
            LawStatus::Unlawful(_) => "unlawful",
        }
    }

    /// Only proofs license rewrites.
    pub fn licenses_rewrites(&self) -> bool {
        matches!(self, LawStatus::Proved)
    }
}

/// What a generated law property checks (carried to `ker test`).
#[derive(Clone, Debug, PartialEq)]
pub struct LawMeta {
    /// Trait or effect name.
    pub owner: String,
    /// `Int` for `impl Monoid[Int]`; `State[Int] for run_state` for a handler.
    pub instance: String,
    pub law: String,
    /// An effect law: the property returns `(lhs, rhs, lhs_trace, rhs_trace)`.
    pub is_effect: bool,
    /// Written `{ lhs } == { rhs }` (else a `Bool` law).
    pub equivalence: bool,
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
    pub name_span: Span,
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
    /// Default argument per parameter (`level: Int = 0`), parallel to
    /// `params` (empty when none has one).
    pub defaults: Vec<Option<Expr>>,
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
    /// `law name(params) { ... }` items (v0.4 L1).
    pub laws: Vec<LawDecl>,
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
    /// `@unlawful(...)` attributes written above the impl.
    pub unlawful: Vec<Unlawful>,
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
    /// `delta: Int = 1`: the argument a call that omits it gets (v0.4;
    /// `fn` declarations only). Evaluated fresh at each call site.
    pub default: Option<Expr>,
    /// v1.2: `out buf: Bytes` in an `extern "C"` function: the callee fills
    /// a fresh buffer whose capacity the Ker caller passes as an `Int`.
    pub out: bool,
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
    /// Byte offset right after `)` of the parameter list (`0` for synthetic fns).
    pub params_end: usize,
    pub ret: Option<TypeExpr>,
    pub row: Option<RowExpr>,
    pub bounds: Vec<Bound>,
    pub contracts: Vec<Contract>,
    pub body: Block,
    pub span: Span,
    /// v1.2: declared inside `extern "C" { ... }` (the body is empty).
    pub ext: Option<Box<ExternFn>>,
}

impl FnDecl {
    /// v1.2: the C symbol of an `extern "C"` function (its alias, or its name).
    pub fn c_symbol(&self) -> Option<&str> {
        self.ext.as_ref().map(|x| x.alias.as_ref().map(|(s, _)| s.as_str()).unwrap_or(self.name.as_str()))
    }

    /// Byte offset right after the return type (or `)` of the parameter list).
    pub fn signature_end(&self) -> usize {
        if let Some(r) = &self.row {
            r.span.end
        } else if let Some(t) = &self.ret {
            t.span().end
        } else if self.params_end > 0 {
            self.params_end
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
    /// `test laws E[T] for handler` (expanded into one property per law
    /// before name resolution).
    pub laws: Option<LawBinding>,
    /// `itest "name" { ... }`: a live host integration test. It runs like
    /// a unit test but is never cached (PLAN_V1.md §2.4, §4.4).
    pub itest: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PropDecl {
    pub name: String,
    pub params: Vec<Param>,
    pub body: Block,
    /// Set on the properties generated from `law`s.
    pub law: Option<LawMeta>,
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
    /// A non-negative integer literal in a type argument (v0.8 index sets:
    /// the `4` in `Fin[4]`).
    Nat(u64, Span),
}

impl TypeExpr {
    pub fn span(&self) -> Span {
        match self {
            TypeExpr::Named { span, .. }
            | TypeExpr::Var(_, span)
            | TypeExpr::Tuple(_, span)
            | TypeExpr::Fn { span, .. }
            | TypeExpr::Record { span, .. }
            | TypeExpr::Infer(span)
            | TypeExpr::Nat(_, span) => *span,
        }
    }

    pub fn with_span(mut self, new_span: Span) -> Self {
        match &mut self {
            TypeExpr::Named { span, .. }
            | TypeExpr::Var(_, span)
            | TypeExpr::Tuple(_, span)
            | TypeExpr::Fn { span, .. }
            | TypeExpr::Record { span, .. }
            | TypeExpr::Infer(span)
            | TypeExpr::Nat(_, span) => *span = new_span,
        }
        self
    }

    /// True when attaching a trailing `! {row}` to this return type would bind
    /// to an inner function arrow unless wrapped in parentheses.
    pub fn needs_row_parens(&self) -> bool {
        match self {
            TypeExpr::Fn { ret, row, span, .. } => {
                let inner_end = row.as_ref().map(|r| r.span.end).unwrap_or_else(|| ret.span().end);
                span.end == inner_end
            }
            _ => false,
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
    /// `@`: matrix multiplication of tensors (v0.8, `tensor::matmul`).
    MatMul,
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
            BinOp::MatMul => "@",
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
            BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::MatMul => 7,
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
    /// `scale: 5` as a call argument (v0.4). Name resolution rewrites a call
    /// of a known callee into positional form; a dot-call keeps its named
    /// arguments until inference picks the callee (`Typed::dot_args`).
    NamedArg { name: String, name_span: Span, value: Box<Expr> },
    /// v0.8 typed index comprehension `[i, j => body]` (`generator: false`,
    /// a `Tensor`) or reduction generator `for l => body` (`generator:
    /// true`, only as the argument of `sum` / `reduce_sum`). Each binder is
    /// a variable pattern. Name resolution rewrites both into calls, so later
    /// passes never see one.
    Comprehension { binders: Vec<Pat>, body: Box<Expr>, generator: bool },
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

    /// The expressions the statement evaluates, in order: an assignment's
    /// index expressions, outermost first, then its value. A local `fn` has
    /// none: its body is code of its own.
    pub fn exprs(&self) -> impl Iterator<Item = &Expr> {
        let (place, value): (&[PlaceSeg], Option<&Expr>) = match self {
            Stmt::Let { pat: _, ty: _, value, span: _ } | Stmt::Var { id: _, name: _, name_span: _, ty: _, value, span: _ } | Stmt::With { pat: _, expr: value, span: _ } | Stmt::Expr(value) => (&[], Some(value)),
            Stmt::Assign { target: Place { id: _, name: _, name_span: _, segs, span: _ }, op: _, value, span: _ } => (segs, Some(value)),
            Stmt::Fn(_) => (&[], None),
        };
        let index = place.iter().filter_map(|seg| match seg {
            PlaceSeg::Index(e) => Some(e),
            PlaceSeg::Field(_, _) => None,
        });
        index.chain(value)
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
    /// Each binder of this pattern with the part of `value` it takes its value
    /// from: the matching element of a tuple literal, otherwise all of `value`.
    pub fn binder_sources<'e>(&self, value: &'e Expr) -> Vec<(NodeId, &'e Expr)> {
        match (&self.kind, &value.kind) {
            (PatKind::Tuple(ps), ExprKind::Tuple(xs)) if ps.len() == xs.len() => ps.iter().zip(xs).flat_map(|(p, x)| p.binder_sources(x)).collect(),
            _ => self.binders().into_iter().map(|(id, _)| (id, value)).collect(),
        }
    }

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

    /// The callee of a dot-call `x.f(...)`, as `(x, f, span of f)`; `None`
    /// for anything else, including a parenthesized field `(x.f)(...)`,
    /// whose span ends at the closing parenthesis.
    pub fn as_method(&self) -> Option<(&Expr, &str, Span)> {
        match &self.kind {
            ExprKind::Field(base, name, nspan) if self.span.end == nspan.end => Some((base, name, *nspan)),
            _ => None,
        }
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

    /// Arguments in parameter order for analyses on a resolved tree.
    /// In `x |> f(y, _)`, `x` is evaluated first but binds the second
    /// parameter. Keep the syntactic view in `call_parts` for hashing.
    pub(crate) fn resolved_call_parts(&self, r: &crate::resolve::Resolved) -> Option<(&Expr, Vec<&Expr>)> {
        if let ExprKind::Binary(BinOp::Pipe, lhs, rhs) = &self.kind {
            if r.pipe_placeholders.contains(&self.id) {
                let ExprKind::Call(f, args) = &rhs.kind else { return None };
                let args = args.iter().map(|a| if matches!(a.kind, ExprKind::Placeholder) { lhs.as_ref() } else { a });
                return Some((f, args.collect()));
            }
        }
        self.call_parts()
    }
}

// ---------------------------------------------------------------------------
// Mutable traversal (v0.4 desugaring: named/default arguments, law expansion)

/// A mutable visitor over every expression, pattern and node id of a
/// tree. `visit_expr` / `visit_pat` default to walking the children;
/// `visit_id` sees every [`NodeId`] (expression, pattern, binder, clause
/// and contract ids) exactly once.
pub trait VisitMut {
    fn visit_id(&mut self, _id: &mut NodeId) {}
    fn visit_expr(&mut self, e: &mut Expr) {
        walk_expr_mut(self, e)
    }
    fn visit_pat(&mut self, p: &mut Pat) {
        walk_pat_mut(self, p)
    }
    /// A local `fn` statement.
    fn visit_fn(&mut self, f: &mut FnDecl) {
        walk_fn_mut(self, f)
    }
    fn visit_stmt(&mut self, s: &mut Stmt) {
        walk_stmt_mut(self, s)
    }
}

pub fn walk_pat_mut<V: VisitMut + ?Sized>(v: &mut V, p: &mut Pat) {
    v.visit_id(&mut p.id);
    match &mut p.kind {
        PatKind::As(_, q) => v.visit_pat(q),
        PatKind::Ctor(_, ps) | PatKind::Tuple(ps) => ps.iter_mut().for_each(|q| v.visit_pat(q)),
        PatKind::Record(fs, _) | PatKind::Struct(_, fs, _) => {
            for (_, q, id) in fs {
                if let Some(q) = q {
                    v.visit_pat(q);
                }
                v.visit_id(id);
            }
        }
        PatKind::Wild | PatKind::Var(_) | PatKind::Int(_) | PatKind::Float(_) | PatKind::Str(_) | PatKind::Bool(_) | PatKind::Unit => {}
    }
}

/// A parameter (its default value is not part of the tree: name resolution
/// turns it into a hidden function of its own).
pub fn walk_param_mut<V: VisitMut + ?Sized>(v: &mut V, p: &mut Param) {
    v.visit_id(&mut p.id);
    if let Some(q) = &mut p.pat {
        v.visit_pat(q);
    }
}

pub fn walk_block_mut<V: VisitMut + ?Sized>(v: &mut V, b: &mut Block) {
    for s in &mut b.stmts {
        v.visit_stmt(s);
    }
    if let Some(t) = &mut b.tail {
        v.visit_expr(t);
    }
}

pub fn walk_fn_mut<V: VisitMut + ?Sized>(v: &mut V, f: &mut FnDecl) {
    v.visit_id(&mut f.id);
    for p in &mut f.params {
        walk_param_mut(v, p);
    }
    for c in &mut f.contracts {
        v.visit_expr(&mut c.expr);
        v.visit_id(&mut c.result_id);
    }
    walk_block_mut(v, &mut f.body);
}

pub fn walk_stmt_mut<V: VisitMut + ?Sized>(v: &mut V, s: &mut Stmt) {
    match s {
        Stmt::Let { pat, value, .. } => {
            v.visit_expr(value);
            v.visit_pat(pat);
        }
        Stmt::With { pat, expr, .. } => {
            v.visit_expr(expr);
            if let Some(p) = pat {
                v.visit_pat(p);
            }
        }
        Stmt::Fn(f) => v.visit_fn(f),
        Stmt::Expr(e) => v.visit_expr(e),
        Stmt::Var { id, value, .. } => {
            v.visit_expr(value);
            v.visit_id(id);
        }
        Stmt::Assign { target, value, .. } => {
            v.visit_id(&mut target.id);
            for seg in &mut target.segs {
                if let PlaceSeg::Index(e) = seg {
                    v.visit_expr(e);
                }
            }
            v.visit_expr(value);
        }
    }
}

pub fn walk_handler_mut<V: VisitMut + ?Sized>(v: &mut V, h: &mut Handler) {
    if let Some((id, _, init)) = &mut h.state {
        v.visit_expr(init);
        v.visit_id(id);
    }
    if let Some((id, _, _)) = &mut h.as_name {
        v.visit_id(id);
    }
    if let Some((p, e)) = &mut h.ret {
        v.visit_pat(p);
        v.visit_expr(e);
    }
    for c in &mut h.clauses {
        for p in &mut c.params {
            v.visit_pat(p);
        }
        v.visit_expr(&mut c.body);
        v.visit_id(&mut c.resume_id);
        v.visit_id(&mut c.state_id);
    }
    if let Some(f) = &mut h.finally {
        v.visit_expr(&mut f.body);
    }
}

pub fn walk_expr_mut<V: VisitMut + ?Sized>(v: &mut V, e: &mut Expr) {
    v.visit_id(&mut e.id);
    match &mut e.kind {
        ExprKind::Int(_)
        | ExprKind::BigInt(_)
        | ExprKind::Float(_)
        | ExprKind::Str(_)
        | ExprKind::Bool(_)
        | ExprKind::Unit
        | ExprKind::Var(_)
        | ExprKind::Ctor(_)
        | ExprKind::Hole(_)
        | ExprKind::Break
        | ExprKind::Continue
        | ExprKind::Placeholder => {}
        ExprKind::Call(f, args) => {
            v.visit_expr(f);
            args.iter_mut().for_each(|a| v.visit_expr(a));
        }
        ExprKind::Field(x, ..) | ExprKind::Unary(_, x) | ExprKind::Ascribe(x, _) | ExprKind::Assert(x) | ExprKind::Try(x) => v.visit_expr(x),
        ExprKind::NamedArg { value, .. } => v.visit_expr(value),
        ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) => {
            v.visit_expr(a);
            v.visit_expr(b);
        }
        ExprKind::Lambda(ps, b) => {
            for p in ps {
                walk_param_mut(v, p);
            }
            walk_block_mut(v, b);
        }
        ExprKind::If(c, t, els) => {
            v.visit_expr(c);
            walk_block_mut(v, t);
            if let Some(x) = els {
                v.visit_expr(x);
            }
        }
        ExprKind::Match(s, arms) => {
            v.visit_expr(s);
            for a in arms {
                v.visit_pat(&mut a.pat);
                if let Some(g) = &mut a.guard {
                    v.visit_expr(g);
                }
                v.visit_expr(&mut a.body);
            }
        }
        ExprKind::Handle(b, h) => {
            v.visit_expr(b);
            walk_handler_mut(v, h);
        }
        ExprKind::Block(b) => walk_block_mut(v, b),
        ExprKind::Record(fs) => fs.iter_mut().for_each(|f| v.visit_expr(&mut f.value)),
        ExprKind::RecordUpdate(b, fs) => {
            v.visit_expr(b);
            fs.iter_mut().for_each(|f| v.visit_expr(&mut f.value));
        }
        ExprKind::Array(xs) | ExprKind::Tuple(xs) | ExprKind::Resume(xs) => xs.iter_mut().for_each(|x| v.visit_expr(x)),
        ExprKind::Interp(parts) => {
            for p in parts {
                if let InterpPart::Expr { expr, .. } = p {
                    v.visit_expr(expr);
                }
            }
        }
        ExprKind::For { pat, iter, body } => {
            v.visit_expr(iter);
            v.visit_pat(pat);
            walk_block_mut(v, body);
        }
        ExprKind::While { cond, body } => {
            v.visit_expr(cond);
            walk_block_mut(v, body);
        }
        ExprKind::Comprehension { binders, body, .. } => {
            for p in binders {
                v.visit_pat(p);
            }
            v.visit_expr(body);
        }
        ExprKind::Return(x) => {
            if let Some(x) = x {
                v.visit_expr(x);
            }
        }
        ExprKind::StructLit { base, fields, .. } => {
            if let Some(b) = base {
                v.visit_expr(b);
            }
            fields.iter_mut().for_each(|f| v.visit_expr(&mut f.value));
        }
        ExprKind::Dict(pairs) => {
            for (k, x) in pairs {
                v.visit_expr(k);
                v.visit_expr(x);
            }
        }
    }
}

/// Gives every node id in a tree a fresh id from `next` (used when a
/// tree is cloned into a second place, such as a law body per impl).
pub struct FreshIds<'a> {
    pub next: &'a mut u32,
}

impl VisitMut for FreshIds<'_> {
    fn visit_id(&mut self, id: &mut NodeId) {
        *id = NodeId(*self.next);
        *self.next += 1;
    }
}

/// `[Int, String]` (or `""` with no arguments), as written in source.
pub fn type_args_text(args: &[TypeExpr]) -> String {
    if args.is_empty() {
        String::new()
    } else {
        format!("[{}]", args.iter().map(crate::fmt::type_to_string).collect::<Vec<_>>().join(", "))
    }
}
