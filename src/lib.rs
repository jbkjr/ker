//! Ker v0.2 — a small, capability-secure, effect-typed functional language.
//!
//! Pipeline: [`lexer`] → [`parser`] → [`resolve`] → [`infer`] (types,
//! effects, totality, contracts, holes) → [`lower`] → frozen [`core_ir`],
//! consumed by the reference evaluator ([`eval`]) and the native backend
//! ([`native`]). [`driver`] ties the stages together for tools.

pub mod alloc_meter;
pub mod ast;
pub mod bindgen;
pub mod c_emit_v2;
pub mod caps_scope;
pub mod cli;
pub mod contracts;
pub mod core_ir;
pub mod device;
pub mod device_checks;
pub mod diag;
pub mod driver;
pub mod eval;
pub mod exhaust;
pub mod ffi;
pub mod fmt;
pub mod fmt_spec;
pub mod fs_atomic;
pub mod hash;
pub mod host;
pub mod ids;
pub mod ide;
pub mod infer;
pub mod json;
pub mod lexer;
pub mod lir;
#[cfg(test)]
mod lir_tests;
pub mod lower;
pub mod lower_lir;
pub mod lower_mir;
pub mod mir;
pub mod mutate;
pub mod native;
pub mod native_rt;
mod native_tail;
pub mod os_fs;
pub mod parser;
pub mod perf;
pub mod pkg;
pub mod proptest;
pub mod repl;
pub mod resolve;
mod resume;
mod run_child;
pub mod sha256;
pub mod span;
pub mod stdlib;
pub mod tco;
pub mod tensor;
pub mod tensor_attrs;
pub mod termination;
pub mod tools;
pub mod totality;
pub mod trace;
pub mod types;
pub mod verify_lir;
