//! The single judge function for the termination pass: an objection is a path
//! from `QId::MAY_LOOP` to a must-finish target.

use crate::ast::ContractKind;
use crate::resolve::split_default_helper_name;
use crate::span::{SourceId, SourceMap, Span};

use super::graph::{LoopReach, QId, SeedInfo};

/// Kind of check expression owned by an [`Objection`]: an `assert`, a
/// contract clause (`requires`, `ensures`, `decreases`, `spec requires`, or
/// `spec ensures`), or a type `invariant` (`invariant` or `spec invariant`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckKind {
    Assert,
    Contract(ContractKind),
    Invariant,
}

impl CheckKind {
    /// Single-word owner label for this check kind.
    pub fn as_str(self) -> &'static str {
        match self {
            CheckKind::Assert => "<assert>",
            CheckKind::Contract(ContractKind::Requires | ContractKind::SpecRequires) => {
                "<requires>"
            }
            CheckKind::Contract(ContractKind::Ensures | ContractKind::SpecEnsures) => "<ensures>",
            CheckKind::Contract(ContractKind::Decreases) => "<decreases>",
            CheckKind::Invariant => "<invariant>",
        }
    }
}

/// What callable or check owns an [`Objection`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OwnerKind {
    /// A named function (top-level or local).
    Fn(String),
    /// A top-level `let` constant, carrying its written name.
    Const(String),
    /// A trait impl block, carrying the trait name.
    Impl(String),
    /// A trait impl method or default method body, formatted as `Trait.method`.
    Method(String),
    /// A default-value helper, naming its owner (`f`, `Trait.method`,
    /// `Effect.op`, or `Struct`).
    Default(String),
    /// A trait or effect law, formatted as `Trait.law` or `Effect.law`.
    Law(String),
    /// A `test` block or property, carrying its written name.
    Test(String),
    /// A named type or struct, used as the enclosing owner of its invariants.
    Type(String),
    /// An anonymous or `let`-bound lambda.
    Lambda,
    /// The remainder of a `with` statement.
    With,
    /// A check expression (`assert`, contract clause, or type invariant),
    /// carrying its kind and the enclosing owner if any.
    Check { kind: CheckKind, enclosing: Option<Box<OwnerKind>> },
    /// A handler `return` or operation clause (shares the enclosing sink and is
    /// not judged on its own).
    HandlerClause(String),
}

impl OwnerKind {
    /// Construct the owner of a trait method (`Trait.method`) in one place.
    pub fn method(trait_name: &str, method: &str) -> Self {
        Self::Method(format!("{trait_name}.{method}"))
    }

    /// Construct the owner of a default-value helper (`$default:owner.param`)
    /// in one place: `f`, `Trait.method`, `Effect.op`, or `Struct`.
    pub fn default_of_helper(name: &str) -> Option<Self> {
        let (owner, _) = split_default_helper_name(name)?;
        Some(Self::Default(owner.to_string()))
    }

    /// Construct the owner of a trait or effect law (`Trait.law` or
    /// `Effect.law`) in one place, keeping only the bare trait or effect name
    /// (the last `::` segment) so cross-module laws keep one name across their
    /// hidden function and generated property.
    pub fn law(owner: &str, law: &str) -> Self {
        let bare = owner.rsplit("::").next().unwrap_or(owner);
        Self::Law(format!("{bare}.{law}"))
    }

    /// Single-word owner name used in tool output and objection sorting.
    pub fn name(&self) -> &str {
        match self {
            OwnerKind::Fn(name)
            | OwnerKind::Const(name)
            | OwnerKind::Impl(name)
            | OwnerKind::Method(name)
            | OwnerKind::Default(name)
            | OwnerKind::Law(name)
            | OwnerKind::Type(name)
            | OwnerKind::HandlerClause(name) => name.as_str(),
            OwnerKind::Test(_) => "<test>",
            OwnerKind::Lambda => "<lambda>",
            OwnerKind::With => "<with>",
            OwnerKind::Check { kind, .. } => kind.as_str(),
        }
    }
}

/// One step along the shortest way from a loop seed to a must-finish target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub word: &'static str,
    pub source: SourceId,
    pub span: Span,
    pub from: (usize, QId),
    pub to: (usize, QId),
}

/// An objection found by the termination pass: a must-finish owner reached by
/// a `MayLoop` seed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Objection {
    pub owner: OwnerKind,
    pub owner_source: SourceId,
    pub owner_span: Span,
    pub owner_line: usize,
    pub seed: SeedInfo,
    pub seed_line: usize,
}

impl Objection {
    /// Single-word name of the objected owner.
    pub fn owner_name(&self) -> &str {
        self.owner.name()
    }
}

/// Judge one owner against the reachability from `QId::MAY_LOOP`.
///
/// `targets` holds the node(s) that must finish for this owner (for a `total fn`,
/// constant, or check, its own qualifier first and its `must_finish` sink second;
/// for a plain `fn`, `test`, property, or law, only its `must_finish` sink for
/// written closed obligations). Returns at most one objection for the owner.
pub fn judge_owner(
    loops: &LoopReach,
    targets: &[QId],
    owner: &OwnerKind,
    owner_source: SourceId,
    owner_span: Span,
    sources: &SourceMap,
) -> Option<Objection> {
    judge_owner_with_target(loops, targets, owner, owner_source, owner_span, sources)
        .map(|(obj, _)| obj)
}

/// Judge one owner and return both its [`Objection`] and the target node hit.
pub(crate) fn judge_owner_with_target(
    loops: &LoopReach,
    targets: &[QId],
    owner: &OwnerKind,
    owner_source: SourceId,
    owner_span: Span,
    sources: &SourceMap,
) -> Option<(Objection, QId)> {
    for &target in targets {
        if let Some(seed) = loops.first_seed_to(target) {
            let owner_line = sources.get(owner_source).line(owner_span.start);
            let seed_line = sources.get(seed.source).line(seed.span.start);
            return Some((
                Objection {
                    owner: owner.clone(),
                    owner_source,
                    owner_span,
                    owner_line,
                    seed,
                    seed_line,
                },
                target,
            ));
        }
    }
    None
}
