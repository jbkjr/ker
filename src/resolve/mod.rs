//! Name resolution: typed ids, the built-in prelude, module imports, local
//! scoping (one place decides what every name means) and the dependency
//! graph with SCCs.

mod build;
mod builtins;
mod callgraph;
mod checks;
mod laws;
mod model;
mod sugar;
mod walk;

pub use crate::ids::*;
pub use build::{resolve, resolve_with};
pub use callgraph::{named_calls, CallGraph, CallableId, Code, Promise};
pub(crate) use callgraph::{has_invariant, type_invariants};
pub use builtins::{is_device_op, BUILTINS, STD_PRIVATE_SUB, STD_SUBS, TRUSTED, Trusted};
pub use checks::*;
pub use laws::{is_law_fn, law_of};
pub use model::*;
pub(crate) use sugar::{match_args, needs_match, ArgMatch, Slot};
pub use sugar::{default_value_name, is_synthetic_name, split_default_helper_name, DEFAULT_PREFIX};
pub use walk::check_type_names;

pub const STD_MODULE: &str = "std";
