//! Runtime text is embedded verbatim. All user data is emitted separately
//! through length-aware, byte-escaped literals.
pub(super) const RUNTIME: &str = include_str!("runtime.c");
