//! The single directed subtyping ("fits") relation for qualified types:
//! `sub(actual, expected)` records that values of `actual` flow into places
//! expecting `expected`.

use super::graph::{EdgeWhy, Graph};
use super::qty::QTy;

/// Record directed flow `actual <= expected`:
/// - `Fn`: own qualifier and result covariant, parameters contravariant.
/// - `Tuple` and `Array`: covariant element by element.
/// - `Plain` flowing into any type (e.g. `Never` or unit): no edges needed.
/// - Any non-plain value flowing into `Plain`, or any mismatched shape/arity,
///   returns an explicit unsupported kind instead of silently dropping flow.
pub fn sub(actual: &QTy, expected: &QTy, why: EdgeWhy, g: &mut Graph) -> Result<(), &'static str> {
    match (actual, expected) {
        (QTy::Plain, _) => Ok(()),
        (QTy::Param(a), QTy::Param(b)) if a == b => Ok(()),
        (
            QTy::Fn { params: p1, ret: r1, own: q1 },
            QTy::Fn { params: p2, ret: r2, own: q2 },
        ) if p1.len() == p2.len() => {
            for (a, b) in p1.iter().zip(p2.iter()) {
                // Contravariant in parameters: caller's expected parameter
                // flows into callee's actual parameter.
                sub(b, a, why, g)?;
            }
            sub(r1, r2, why, g)?;
            g.edge(*q1, *q2, why);
            Ok(())
        }
        (QTy::Tuple(a), QTy::Tuple(b)) if a.len() == b.len() => {
            for (x, y) in a.iter().zip(b.iter()) {
                sub(x, y, why, g)?;
            }
            Ok(())
        }
        (QTy::Array(a), QTy::Array(b)) => sub(a, b, why, g),
        (_, QTy::Plain) => Err("sub_into_plain"),
        _ => Err("sub_shape_mismatch"),
    }
}
