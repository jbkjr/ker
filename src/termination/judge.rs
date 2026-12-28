//! The single judge function for the termination pass: an objection is a path
//! from `QId::MAY_LOOP` to a must-finish target.

use crate::span::{SourceId, SourceMap, Span};

use super::graph::{LoopReach, QId, SeedInfo};

/// An objection found by the termination pass: a must-finish owner reached by
/// a `MayLoop` seed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Objection {
    pub owner_name: String,
    pub owner_source: SourceId,
    pub owner_span: Span,
    pub owner_line: usize,
    pub seed: SeedInfo,
    pub seed_line: usize,
}

/// Judge one owner against the reachability from `QId::MAY_LOOP`.
///
/// `targets` holds the node(s) that must finish for this owner (for a `total fn`,
/// its own qualifier first and its `must_finish` sink second; for a plain `fn`,
/// only its `must_finish` sink for written closed obligations). Returns at most
/// one objection for the owner.
pub fn judge_owner(
    loops: &LoopReach,
    targets: &[QId],
    owner_name: &str,
    owner_source: SourceId,
    owner_span: Span,
    sources: &SourceMap,
) -> Option<Objection> {
    for &target in targets {
        if let Some(seed) = loops.first_seed_to(target) {
            let owner_line = sources.get(owner_source).line_col(owner_span.start).line;
            let seed_line = sources.get(seed.source).line_col(seed.span.start).line;
            return Some(Objection {
                owner_name: owner_name.to_string(),
                owner_source,
                owner_span,
                owner_line,
                seed,
                seed_line,
            });
        }
    }
    None
}
