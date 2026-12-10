//! Name resolution: typed ids, the built-in prelude, module imports, local
//! scoping (one place decides what every name means) and the dependency
//! graph with SCCs.

mod build;
mod builtins;
mod checks;
mod model;
mod sugar;
mod walk;

pub use crate::ids::*;
pub use build::{resolve, resolve_with};
pub use builtins::{is_device_op, BUILTINS, STD_PRIVATE_SUB, STD_SUBS};
pub use checks::*;
pub use model::*;
pub use sugar::{is_synthetic_name, DEFAULT_PREFIX};

pub const STD_MODULE: &str = "std";
