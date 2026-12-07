//! Surface syntax tree. Sugar (`|>`, `with`) is kept so the formatter can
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
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct UseDecl {
    /// `use a::b` → path `[a, b]`, items empty. `use a::b::{x, T}` → path `[a, b]`, items `[x, T]`.
    pub path: Vec<String>,
    pub items: Vec<(String, Span)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    /// Qualifier segments (`map` in `map::insert`); empty when unqualified.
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
pub struct TypeDecl {
    pub is_pub: bool,
    pub opaque: bool,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<String>,
    pub variants: Vec<Variant>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Variant {
    pub name: String,
    pub fields: Vec<TypeExpr>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AliasDecl {
    pub is_pub: bool,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<String>,
    pub ty: TypeExpr,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EffectDecl {
    pub is_pub: bool,
    pub name: String,
    pub name_span: Span,
    pub params: Vec<String>,
    pub ops: Vec<OpSig>,
}

/// An operation signature in an `effect` or a method in a `trait`.
#[derive(Clone, Debug, PartialEq)]
pub struct OpSig {
    pub name: String,
    pub params: Vec<(String, TypeExpr)>,
    pub ret: TypeExpr,
    pub row: Option<RowExpr>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TraitDecl {
    pub is_pub: bool,
    pub name: String,
    pub name_span: Span,
    pub param: String,
    pub methods: Vec<OpSig>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bound {
    pub trait_name: Path,
    pub ty: TypeExpr,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImplDecl {
    pub trait_name: Path,
    pub ty: TypeExpr,
    pub bounds: Vec<Bound>,
    pub methods: Vec<FnDecl>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub id: NodeId,
    pub name: String,
    pub ty: Option<TypeExpr>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractKind {
    Requires,
    Ensures,
    Decreases,
}

impl ContractKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ContractKind::Requires => "requires",
            ContractKind::Ensures => "ensures",
            ContractKind::Decreases => "decreases",
        }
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
    pub is_pub: bool,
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
    pub is_pub: bool,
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
    /// `Int`, `Tree[k]`, `map::Map[k, v]`.
    Named { path: Path, args: Vec<TypeExpr>, span: Span },
    /// Type variable `a`.
    Var(String, Span),
    /// `()` is `Unit`; `(a, b)` a tuple.
    Tuple(Vec<TypeExpr>, Span),
    Fn { params: Vec<TypeExpr>, ret: Box<TypeExpr>, row: Option<RowExpr>, span: Span },
    Record { fields: Vec<(String, TypeExpr)>, rest: Option<String>, span: Span },
}

impl TypeExpr {
    pub fn span(&self) -> Span {
        match self {
            TypeExpr::Named { span, .. }
            | TypeExpr::Var(_, span)
            | TypeExpr::Tuple(_, span)
            | TypeExpr::Fn { span, .. }
            | TypeExpr::Record { span, .. } => *span,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RowLabel {
    pub name: Path,
    pub args: Vec<TypeExpr>,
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
}

impl BinOp {
    pub fn as_str(self) -> &'static str {
        match self {
            BinOp::Pipe => "|>",
            BinOp::Or => "||",
            BinOp::And => "&&",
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
            BinOp::Mul | BinOp::Div => 7,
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
    Float(f64),
    Str(String),
    Bool(bool),
    Unit,
    /// Lowercase name, possibly qualified (`map::insert`).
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
    Resume(Vec<Expr>),
    /// `result` inside `ensures`.
    ResultRef,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FieldInit {
    pub name: String,
    pub name_span: Span,
    pub value: Expr,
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
    /// `let s = init` — binder id, name, initial value.
    pub state: Option<(NodeId, String, Expr)>,
    pub ret: Option<(Pat, Expr)>,
    pub clauses: Vec<OpClause>,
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
    /// `with f(args);` — the rest of the block becomes a trailing lambda argument.
    With { expr: Expr, span: Span },
    Fn(Box<FnDecl>),
    Expr(Expr),
}

impl Stmt {
    pub fn span(&self) -> Span {
        match self {
            Stmt::Let { span, .. } | Stmt::With { span, .. } => *span,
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
    /// `{x, y = p, ..}`; `None` sub-pattern means field punning.
    Record(Vec<(String, Option<Pat>, NodeId)>, bool),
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
            PatKind::Record(fs, _) => {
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
    /// `if`, `match`, `handle` and blocks end a statement without `;`.
    pub fn is_block_like(&self) -> bool {
        matches!(self.kind, ExprKind::If(..) | ExprKind::Match(..) | ExprKind::Handle(..) | ExprKind::Block(_))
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
