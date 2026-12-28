//! The single directed subtyping ("fits") relation for qualified types:
//! `sub(actual, expected, dir, ...)` records flow between `actual` and
//! `expected` in one walk carrying `dir` (`Forward`, `Back`, or `Both`).

use crate::infer::ParamFlow;

use super::graph::{EdgeWhy, Graph, QId};
use super::qty::{con_param_dir, Dir, QArg, QRow, QTy};

/// Add qualifier flow edge(s) between `a` and `b` according to `dir`.
pub fn sub_q(a: QId, b: QId, dir: Dir, why: EdgeWhy, g: &mut Graph) {
    match dir {
        Dir::Forward => {
            g.edge(a, b, why);
        }
        Dir::Back => {
            g.edge(b, a, why);
        }
        Dir::Both => {
            g.edge(a, b, why);
            g.edge(b, a, why);
        }
    }
}

/// Record directed flow between `actual` and `expected` in direction `dir`:
/// - `Fn`: own qualifier and result keep `dir`, parameters flip `dir`.
/// - `Tuple` and `Array`: keep `dir` element by element.
/// - `Con`: each argument in the direction its parameter is used.
/// - `Record` and a record-row argument: label by label; the field sets and
///   the tails must be equal.
/// - `Plain` fits anything only under `Forward` on the actual side and `Back`
///   on the expected side; under `Both`, `Plain` against a non-plain type is
///   `sub_shape_mismatch`.
/// - Any mismatched shape/arity returns an explicit unsupported kind instead
///   of silently dropping flow.
pub fn sub(
    actual: &QTy,
    expected: &QTy,
    dir: Dir,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<(), &'static str> {
    match (actual, expected) {
        (QTy::Plain, QTy::Plain) => Ok(()),
        (QTy::Plain, _) => match dir {
            Dir::Forward => Ok(()),
            Dir::Back => Err("sub_into_plain"),
            Dir::Both => Err("sub_shape_mismatch"),
        },
        (_, QTy::Plain) => match dir {
            Dir::Forward => Err("sub_into_plain"),
            Dir::Back => Ok(()),
            Dir::Both => Err("sub_shape_mismatch"),
        },
        (QTy::Param(a), QTy::Param(b)) if a == b => Ok(()),
        (
            QTy::Fn { params: p1, ret: r1, own: q1, row: _ },
            QTy::Fn { params: p2, ret: r2, own: q2, row: _ },
        ) if p1.len() == p2.len() => {
            let pdir = dir.flip();
            for (a, b) in p1.iter().zip(p2.iter()) {
                sub(a, b, pdir, param_flow, why, g)?;
            }
            sub(r1, r2, dir, param_flow, why, g)?;
            sub_q(*q1, *q2, dir, why, g);
            Ok(())
        }
        (QTy::Tuple(a), QTy::Tuple(b)) if a.len() == b.len() => {
            for (x, y) in a.iter().zip(b.iter()) {
                sub(x, y, dir, param_flow, why, g)?;
            }
            Ok(())
        }
        (QTy::Array(a), QTy::Array(b)) => sub(a, b, dir, param_flow, why, g),
        (
            QTy::Con { con: c1, args: a1 },
            QTy::Con { con: c2, args: a2 },
        ) if c1 == c2 && a1.nodes.len() == a2.nodes.len() => {
            for (i, (x, y)) in a1.nodes.iter().zip(a2.nodes.iter()).enumerate() {
                let arg_dir = dir.combine(con_param_dir(*c1, i, param_flow));
                match (x, y) {
                    (QArg::Ty(tx), QArg::Ty(ty)) => sub(tx, ty, arg_dir, param_flow, why, g)?,
                    (QArg::EffectRow(qx, _), QArg::EffectRow(qy, _)) => {
                        sub_q(*qx, *qy, arg_dir, why, g);
                    }
                    (QArg::RecordRow(rx), QArg::RecordRow(ry)) => {
                        sub_row(rx, ry, arg_dir, param_flow, why, g)?;
                    }
                    _ => return Err("sub_shape_mismatch"),
                }
            }
            Ok(())
        }
        (QTy::Record(rx), QTy::Record(ry)) => sub_row(rx, ry, dir, param_flow, why, g),
        _ => Err("sub_shape_mismatch"),
    }
}

/// Record directed flow between two qualified record rows label by label;
/// field sets and tails must match.
fn sub_row(
    actual: &QRow,
    expected: &QRow,
    dir: Dir,
    param_flow: &[Vec<ParamFlow>],
    why: EdgeWhy,
    g: &mut Graph,
) -> Result<(), &'static str> {
    if actual.tail != expected.tail || actual.fields.len() != expected.fields.len() {
        return Err("sub_shape_mismatch");
    }
    for ((ka, va), (kb, vb)) in actual.fields.iter().zip(expected.fields.iter()) {
        if ka != kb {
            return Err("sub_shape_mismatch");
        }
        sub(va, vb, dir, param_flow, why, g)?;
    }
    Ok(())
}
