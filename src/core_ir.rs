//! Core IR, version 2 (v0.2a Wave 3).
//!
//! The typed, monomorphic, A-normal-form program that both back ends
//! consume: the reference evaluator (`eval`) and the native compiler
//! (`native`). Changing anything here requires bumping [`IR_VERSION`] and
//! updating both back ends.
//!
//! Invariants (checked by [`verify`]):
//!
//! * **Monomorphic.** No type variables remain. [`IrType::Param`],
//!   [`IrType::ParamValue`] and [`IrType::TensorOf`] appear only inside
//!   [`TypeDef`]/[`EffectDef`] declarations, and [`IrType::IndexSet`] and
//!   [`IrType::Dtype`] only as a data type's or effect's argument; [`IrType::Erased`]
//!   marks a value whose type is statically unknown (for example the result
//!   of a polymorphic operation inside its handler clause). Erased values are
//!   never inspected, only passed along.
//! * **A-normal form.** Every intermediate value is named by a `Let`.
//!   Operands are [`Atom`]s. Control flow is [`IrExpr::Switch`]; a switch in a
//!   non-tail position is bound with [`IrRhs::Expr`].
//! * **Closure-converted.** Lambdas, local functions, handler bodies and
//!   handler clauses are lifted to top-level [`Function`]s. A function's
//!   `captures` come first, then its `params`; [`IrRhs::CallDirect`] passes
//!   `captures ++ params` positionally, [`IrRhs::MakeClosure`] supplies the
//!   captures and [`IrRhs::CallIndirect`] supplies only the params.
//! * **Locals.** [`LocalId`]s are per function, dense in `0..num_locals`,
//!   bound exactly once (parameter, capture, `Let`, switch binding), and
//!   used only in scope.
//! * **Effects are dynamic.** Effect rows are erased. [`IrRhs::Perform`]
//!   finds the innermost enclosing handler for its effect at run time; host
//!   effects ([`EffectDef::host`]: Console, FS, Clock, Rand) fall through to
//!   the runtime when unhandled. Handlers are *deep*: resuming a
//!   continuation reinstalls the handler (with the new state, if any).
//! * **Records** list fields sorted by label, in types and values.
//! * **Contracts** that could not be proved statically appear as
//!   [`IrRhs::ContractCheck`]; proved ones are erased (or kept with
//!   `proved: true` in `verify-proved` mode).
//!
//! Version 2 adds (all handled by the reference evaluator; the outgoing
//! v0.1 native prototype refuses them with `E_NATIVE_UNSUPPORTED`):
//!
//! * **Mutable locals** for `var`: a local bound by `Let` may later be
//!   overwritten by [`IrRhs::Assign`] (value semantics: every read copies,
//!   continuations snapshot the activation).
//! * **Structured loops**: [`IrRhs::Loop`] runs its body repeatedly in the
//!   same activation (constant evaluator stack); a body that finishes
//!   normally starts the next iteration, [`IrExpr::Continue`] does so early
//!   and [`IrExpr::Break`] leaves the loop with a value. `return` is a break
//!   out of a loop wrapping the whole function body.
//! * **Exact effect identity**: [`IrRhs::Perform`] and [`Handler`] carry the
//!   effect's type arguments, so `Throw[Int]` and `Throw[String]` handlers
//!   never catch each other's operations; [`IrRhs::Mask`] and
//!   [`IrRhs::Reindex`] carry row-coercion evidence (see `with_evidence`); scoped handlers (`cap effect`,
//!   `handle ... as h`) mint a fresh prompt that `Perform { target }` names.
//! * **`finally`** clauses on handlers, `multi` metadata on operations,
//!   sized scalars, struct field names and positional constructor fields.

use std::fmt;

use crate::span::Span;

pub const IR_VERSION: u32 = 2;

macro_rules! ir_id {
    ($($(#[$m:meta])* $name:ident),*) => {$(
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);
        impl $name {
            pub fn index(self) -> usize { self.0 as usize }
        }
    )*};
}

ir_id!(
    /// Index into [`Program::functions`].
    FnId,
    /// Index into [`Program::globals`].
    GlobalId,
    /// Index into [`Program::types`].
    TypeIdx,
    /// Index into [`Program::effects`].
    EffectIdx,
    /// A function-local variable.
    LocalId
);

// ---------------------------------------------------------------------------
// Types

#[derive(Clone, Debug, PartialEq)]
pub enum IrType {
    /// 64-bit signed integer. `+ - *` trap on overflow; `wrapping_*` wrap.
    Int,
    /// IEEE-754 double.
    Float,
    Bool,
    /// Immutable UTF-8 string.
    String,
    Unit,
    /// The uninhabited bottom type (diverging calls, phantom type arguments
    /// like `Option[Never]`).
    Never,
    /// Fixed-width scalars (v0.2a): checked arithmetic at their own width.
    I8,
    I16,
    I32,
    U8,
    U16,
    U32,
    U64,
    /// IEEE-754 single precision.
    F32,
    /// A Unicode scalar value.
    Char,
    /// Immutable byte string.
    Bytes,
    /// A scoped capability handle (`ReadDir@s`, `handle ... as h`).
    Cap(EffectIdx),
    /// Persistent array (copy-on-write; updated in place when unique).
    Array(Box<IrType>),
    Tuple(Vec<IrType>),
    /// Fields sorted by label.
    Record(Vec<(String, IrType)>),
    /// Declaration-only open record (`{x: Int | 'i}`) inside a `TypeDef` or
    /// `EffectDef` with a `Kind::RecordRow` parameter; substituted into a
    /// closed `Record` at every concrete instantiation.
    OpenRecord(Vec<(String, IrType)>, u32),
    /// A data type applied to arguments.
    Adt(TypeIdx, Vec<IrType>),
    /// A closure: parameters and result (effects erased).
    Fn(Vec<IrType>, Box<IrType>),
    /// A captured continuation: resume arguments (the operation's result,
    /// plus the new state for stateful handlers) and the handler's result.
    Cont(Vec<IrType>, Box<IrType>),
    /// Type parameter `i` of the enclosing [`TypeDef`] or [`EffectDef`],
    /// replaced by its argument as given.
    Param(u32),
    /// Declaration-only: a value of tensor parameter `i`'s type (see
    /// [`IrType::IndexSet`]), replaced by its argument's
    /// [`arg_value`](IrType::arg_value).
    ParamValue(u32),
    /// Statically unknown type (uniform representation; never inspected).
    Erased,
    /// v0.8 pure value tensor: its dtype and static dims (row-major; `-1`
    /// for an axis whose index set is only known at run time). The index
    /// sets themselves are erased: an index value is an `Int` ordinal.
    Tensor(crate::tensor::DType, Vec<i64>),
    /// Declaration-only `Tensor[t, s]` whose dtype or shape mentions a
    /// parameter, both in argument form; [`IrType::tensor_of`] makes it a
    /// `Tensor` once they are concrete.
    TensorOf(Box<IrType>, Box<IrType>),
    /// An index set as the argument of a tensor parameter, the parameter
    /// of a data type or effect that some field or operation uses as a
    /// tensor's shape (`Boxed[s] { v: Tensor[Float, s] }`): its size, as
    /// in `Tensor` dims, and the type of its index values. A shape is one
    /// of these, `Unit` or a `Tuple` of them.
    IndexSet(i64, Box<IrType>),
    /// A scalar type as the argument of a tensor parameter used as a dtype
    /// (`F16` and `BF16` values are carried as `F32`).
    Dtype(crate::tensor::DType),
}

impl IrType {
    pub fn is_scalar(&self) -> bool {
        matches!(self, IrType::Int | IrType::Float | IrType::Bool | IrType::Unit | IrType::Never | IrType::I8 | IrType::I16 | IrType::I32 | IrType::U8 | IrType::U16 | IrType::U32 | IrType::U64 | IrType::F32 | IrType::Char)
    }

    /// The fixed-width scalar kind of this type, if it has one (`Int` is
    /// `I64`).
    pub fn scalar_kind(&self) -> Option<ScalarKind> {
        Some(match self {
            IrType::Int => ScalarKind::I64,
            IrType::I8 => ScalarKind::I8,
            IrType::I16 => ScalarKind::I16,
            IrType::I32 => ScalarKind::I32,
            IrType::U8 => ScalarKind::U8,
            IrType::U16 => ScalarKind::U16,
            IrType::U32 => ScalarKind::U32,
            IrType::U64 => ScalarKind::U64,
            IrType::F32 => ScalarKind::F32,
            IrType::Float => ScalarKind::F64,
            _ => return None,
        })
    }

    /// Does this type mention a `Param` (a declaration type, not a
    /// concrete instantiation)?
    pub fn has_param(&self) -> bool {
        match self {
            IrType::Param(_) | IrType::ParamValue(_) | IrType::OpenRecord(_, _) => true,
            IrType::Array(t) => t.has_param(),
            IrType::TensorOf(d, s) => d.has_param() || s.has_param(),
            IrType::Tuple(ts) | IrType::Adt(_, ts) => ts.iter().any(IrType::has_param),
            IrType::Record(fs) => fs.iter().any(|(_, t)| t.has_param()),
            IrType::Fn(ps, r) | IrType::Cont(ps, r) => ps.iter().any(IrType::has_param) || r.has_param(),
            _ => false,
        }
    }

    /// Is this a concrete type, all of it known when the program runs? Not
    /// if it holds anywhere an `Erased` (a type lowering could not give) or
    /// one of the forms only a declaration's types have: `Param`,
    /// `ParamValue`, `OpenRecord` (a record over a row parameter) and
    /// `TensorOf` (a tensor over a parameter).
    pub fn is_known(&self) -> bool {
        match self {
            IrType::Erased | IrType::Param(_) | IrType::ParamValue(_) | IrType::OpenRecord(_, _) | IrType::TensorOf(_, _) => false,
            IrType::Array(t) | IrType::IndexSet(_, t) => t.is_known(),
            IrType::Tuple(ts) | IrType::Adt(_, ts) => ts.iter().all(IrType::is_known),
            IrType::Record(fs) => fs.iter().all(|(_, t)| t.is_known()),
            IrType::Fn(ps, r) | IrType::Cont(ps, r) => ps.iter().all(IrType::is_known) && r.is_known(),
            _ => true,
        }
    }

    /// Replace `Param(i)` with `args[i]`. A declared field or operation
    /// type substituted with an instantiation's arguments is the type it
    /// has at that instantiation.
    pub fn subst(&self, args: &[IrType]) -> IrType {
        match self {
            IrType::Param(i) => args.get(*i as usize).cloned().unwrap_or(IrType::Erased),
            IrType::ParamValue(i) => args.get(*i as usize).map(IrType::arg_value).unwrap_or(IrType::Erased),
            IrType::TensorOf(d, s) => IrType::tensor_of(d.subst(args), s.subst(args)),
            IrType::Array(t) => IrType::Array(Box::new(t.subst(args))),
            IrType::Tuple(ts) => IrType::Tuple(ts.iter().map(|t| t.subst(args)).collect()),
            IrType::Record(fs) => IrType::Record(fs.iter().map(|(n, t)| (n.clone(), t.subst(args))).collect()),
            IrType::OpenRecord(fs, i) => {
                let mut merged: Vec<(String, IrType)> = fs.iter().map(|(n, t)| (n.clone(), t.subst(args))).collect();
                match args.get(*i as usize) {
                    Some(IrType::Record(extra)) => {
                        merged.extend(extra.iter().cloned());
                        merged.sort_by(|a, b| a.0.cmp(&b.0));
                        IrType::Record(merged)
                    }
                    Some(IrType::OpenRecord(extra, j)) => {
                        merged.extend(extra.iter().cloned());
                        merged.sort_by(|a, b| a.0.cmp(&b.0));
                        IrType::OpenRecord(merged, *j)
                    }
                    Some(IrType::Param(j)) => IrType::OpenRecord(merged, *j),
                    _ => IrType::Erased,
                }
            }
            IrType::Adt(id, ts) => IrType::Adt(*id, ts.iter().map(|t| t.subst(args)).collect()),
            IrType::Fn(ps, r) => IrType::Fn(ps.iter().map(|t| t.subst(args)).collect(), Box::new(r.subst(args))),
            IrType::Cont(ps, r) => IrType::Cont(ps.iter().map(|t| t.subst(args)).collect(), Box::new(r.subst(args))),
            other => other.clone(),
        }
    }

    /// `Tensor[dt, shape]` from arguments in tensor-parameter form: a
    /// `TensorOf` while either mentions a parameter. An unknown dtype is
    /// `F64` and an axis that is not an index set is `-1`.
    pub fn tensor_of(dt: IrType, shape: IrType) -> IrType {
        if dt.has_param() || shape.has_param() {
            return IrType::TensorOf(Box::new(dt), Box::new(shape));
        }
        let dtype = match dt {
            IrType::Dtype(d) => d,
            _ => crate::tensor::DType::F64,
        };
        let axis = |a: &IrType| match a {
            IrType::IndexSet(n, _) => *n,
            _ => -1,
        };
        let dims = match &shape {
            IrType::Unit => vec![],
            IrType::Tuple(axes) => axes.iter().map(axis).collect(),
            one => vec![axis(one)],
        };
        IrType::Tensor(dtype, dims)
    }

    /// The type of a value whose type is this argument of a tensor
    /// parameter: an index set's index values, a dtype's scalars.
    pub fn arg_value(&self) -> IrType {
        match self {
            IrType::IndexSet(_, v) => (**v).clone(),
            IrType::Dtype(d) => IrType::elem(*d),
            IrType::Tuple(ts) => IrType::Tuple(ts.iter().map(IrType::arg_value).collect()),
            IrType::Param(i) => IrType::ParamValue(*i),
            other => other.clone(),
        }
    }

    /// The type of a tensor element of dtype `d` (`BF16` and `F16`
    /// elements are `F32` values).
    pub fn elem(d: crate::tensor::DType) -> IrType {
        use crate::tensor::DType as D;
        match d {
            D::F64 => IrType::Float,
            D::F32 | D::BF16 | D::F16 => IrType::F32,
            D::I64 => IrType::Int,
            D::I32 => IrType::I32,
            D::Bool => IrType::Bool,
        }
    }
}

/// A numeric scalar kind (arithmetic width and signedness).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarKind {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
}

impl ScalarKind {
    pub fn name(self) -> &'static str {
        match self {
            ScalarKind::I8 => "I8",
            ScalarKind::I16 => "I16",
            ScalarKind::I32 => "I32",
            ScalarKind::I64 => "Int",
            ScalarKind::U8 => "U8",
            ScalarKind::U16 => "U16",
            ScalarKind::U32 => "U32",
            ScalarKind::U64 => "U64",
            ScalarKind::F32 => "F32",
            ScalarKind::F64 => "Float",
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, ScalarKind::F32 | ScalarKind::F64)
    }

    /// Inclusive range of an integer kind (`U64` as `i128`).
    pub fn int_range(self) -> (i128, i128) {
        match self {
            ScalarKind::I8 => (i8::MIN as i128, i8::MAX as i128),
            ScalarKind::I16 => (i16::MIN as i128, i16::MAX as i128),
            ScalarKind::I32 => (i32::MIN as i128, i32::MAX as i128),
            ScalarKind::I64 => (i64::MIN as i128, i64::MAX as i128),
            ScalarKind::U8 => (0, u8::MAX as i128),
            ScalarKind::U16 => (0, u16::MAX as i128),
            ScalarKind::U32 => (0, u32::MAX as i128),
            ScalarKind::U64 => (0, u64::MAX as i128),
            ScalarKind::F32 | ScalarKind::F64 => (0, 0),
        }
    }
}

/// An arithmetic operation on a fixed-width scalar ([`BuiltinOp::Num`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumOp {
    Add,
    Sub,
    Mul,
    /// Real division (floats only).
    Div,
    Neg,
    /// From an `Int` literal (traps when out of range).
    FromInt,
    /// From a `Float` literal (`F32` rounds).
    FromFloat,
    WrappingAdd,
    WrappingSub,
    WrappingMul,
    /// `Option` results.
    CheckedAdd,
    CheckedSub,
    CheckedMul,
    SaturatingAdd,
    SaturatingSub,
    SaturatingMul,
    Sqrt,
    Exp,
    Log,
}

impl NumOp {
    pub fn arity(self) -> usize {
        match self {
            NumOp::Neg | NumOp::FromInt | NumOp::FromFloat | NumOp::Sqrt | NumOp::Exp | NumOp::Log => 1,
            _ => 2,
        }
    }
}

/// The surface facts about a shared-library export that Core IR types
/// erase.
#[derive(Clone, Debug, PartialEq)]
pub struct ExportSurface {
    pub params: Vec<ExportSurfaceParam>,
    /// The result's canonical handle spec `(kind_name, type_tag)`.
    pub result_handle: (String, u64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ExportSurfaceParam {
    /// The canonical handle spec `(kind_name, type_tag)` of its type.
    pub handle: (String, u64),
    /// Scalar `F16` or `BF16` (erased to `IrType::F32`): the wrapper
    /// quantizes the incoming `float` to that precision.
    pub half: Option<crate::tensor::DType>,
    /// `Fin[n]` (erased to `IrType::Int`): the wrapper range-checks it.
    pub fin: Option<u64>,
}

/// An effect's runtime identity: the effect plus its type arguments
/// (`Throw[Int]` and `Throw[String]` are different labels).
#[derive(Clone, Debug, PartialEq)]
pub struct EffectKey {
    pub effect: EffectIdx,
    pub args: Vec<IrType>,
}

impl EffectKey {
    /// Do two label instances name the same runtime effect? Only when the
    /// effect and its arguments are equal ([`same_label`]), so an `Erased`
    /// argument is a label of its own, never a wildcard.
    pub fn matches(&self, effect: EffectIdx, args: &[IrType]) -> bool {
        same_label(self.effect, &self.args, effect, args)
    }
}

/// The one rule for when two effect labels are the same at run time: the
/// evaluator routes performs by it, and native lowering declares one MIR
/// effect per label by it.
pub fn same_label(e1: EffectIdx, a1: &[IrType], e2: EffectIdx, a2: &[IrType]) -> bool {
    e1 == e2 && a1 == a2
}

/// Type-argument lists equal up to `Erased`.
pub fn type_args_match(a: &[IrType], b: &[IrType]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| types_match(x, y))
}

fn types_match(a: &IrType, b: &IrType) -> bool {
    match (a, b) {
        (IrType::Erased, _) | (_, IrType::Erased) => true,
        (IrType::Array(x), IrType::Array(y)) => types_match(x, y),
        (IrType::Tuple(x), IrType::Tuple(y)) | (IrType::Adt(_, x), IrType::Adt(_, y)) if x.len() == y.len() => {
            (!matches!((a, b), (IrType::Adt(i, _), IrType::Adt(j, _)) if i != j)) && x.iter().zip(y).all(|(p, q)| types_match(p, q))
        }
        (IrType::Record(x), IrType::Record(y)) => x.len() == y.len() && x.iter().zip(y).all(|((n1, t1), (n2, t2))| n1 == n2 && types_match(t1, t2)),
        (IrType::OpenRecord(x, i), IrType::OpenRecord(y, j)) => i == j && x.len() == y.len() && x.iter().zip(y).all(|((n1, t1), (n2, t2))| n1 == n2 && types_match(t1, t2)),
        (IrType::Fn(p1, r1), IrType::Fn(p2, r2)) | (IrType::Cont(p1, r1), IrType::Cont(p2, r2)) => type_args_match(p1, p2) && types_match(r1, r2),
        _ => a == b,
    }
}

// ---------------------------------------------------------------------------
// Program

#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub types: Vec<TypeDef>,
    pub effects: Vec<EffectDef>,
    pub functions: Vec<Function>,
    /// Top-level constants, in initialization (dependency) order.
    pub globals: Vec<Global>,
    pub tests: Vec<TestDef>,
    pub props: Vec<PropDef>,
    /// `main`, if the entry module defines one (no parameters).
    pub entry: Option<FnId>,
    /// SHA-256 of the entry source file.
    pub source_digest: String,
    /// Source file names, indexed by the `source` fields below.
    pub sources: Vec<String>,
    /// Hand-written `Eq` / `Ord` / `Show` impls, at each instantiation of a
    /// data type that a structural comparison or `show` reaches inside a
    /// container: the evaluator calls them there instead of the derived
    /// behavior. At most one per data type, trait and arguments.
    pub core_impls: Vec<CoreImpl>,
    /// Functions a shared library exports (`ker build --shared`): the
    /// entry module's non-generic functions. Empty otherwise.
    pub exports: Vec<FnId>,
    /// What each export's C wrapper needs from its surface signature.
    pub export_surfaces: std::collections::BTreeMap<FnId, ExportSurface>,
    /// v1.1: the program's `std::device` use (pins and baked kernels).
    pub device: crate::device::DeviceUnit,
    /// v1.2: `main` performs `Args`, so the program's arguments must be
    /// UTF-8 before it starts (`E_ARGS_NOT_UTF8`, exit 2).
    pub entry_reads_args: bool,
    /// v1.2 Wave 3: the `extern "C"` functions the program calls (indexed by
    /// [`BuiltinOp::FfiCall`]) and its foreign handle types (by `TypeIdx`).
    pub ffi: crate::ffi::FfiUnit,
    /// The standard `Throw[e]` effect; its operation 0 is `throw`.
    pub throw_effect: Option<EffectIdx>,
    /// The locals that hold what computing a contract clause or an invariant
    /// binds, by the name of the function they are in, each with what
    /// messages call the check (see [`crate::eval::trace`]). For the program
    /// as lowered: no later pass keeps it up.
    pub checks: std::collections::HashMap<String, Vec<(std::ops::Range<u32>, String)>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoreTrait {
    Eq,
    Ord,
    Show,
}

/// A hand-written core-trait impl: `func` is `eq(x, y) -> Bool`,
/// `cmp(x, y) -> Ordering` or `show(x) -> String` at the data type `ty`
/// instantiated at `args`.
#[derive(Clone, Debug, PartialEq)]
pub struct CoreImpl {
    pub ty: TypeIdx,
    pub args: Vec<IrType>,
    pub trait_: CoreTrait,
    pub func: FnId,
    /// The impl has type parameters (`impl Eq[Box[t]] where Eq[t]`): an
    /// effect law's comparison never uses it.
    pub generic: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TypeDef {
    pub id: TypeIdx,
    /// Qualified name (`Tree`, `std::Option` prints as `Option`).
    pub name: String,
    pub params: Vec<String>,
    /// Constructors; a constructor's tag is its index here.
    pub ctors: Vec<CtorDef>,
    /// Declared in the standard library prelude / `std` modules.
    pub is_std: bool,
    /// Why its instantiations can't all be specialized, if so: "`Nest[a]`
    /// contains `Nest[Array[a]]` (a nested data type)", or that it can hold
    /// too many of them.
    pub nested: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CtorDef {
    pub name: String,
    pub tag: u32,
    /// Field types, possibly mentioning `Param`.
    pub fields: Vec<IrType>,
    /// Field names of a named-field constructor (`struct P { x, y }`,
    /// `Circle { r: Float }`), in field order; `Show` prints them.
    pub field_names: Option<Vec<String>>,
    /// The constructor of a nominal `struct` (shown as `P { x: 1 }`).
    pub is_struct: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EffectDef {
    pub id: EffectIdx,
    pub name: String,
    pub params: Vec<String>,
    /// Operations; an operation's index is its position here.
    pub ops: Vec<OpDef>,
    /// Provided by the runtime when no handler is installed
    /// (Console, FS, Clock, Rand).
    pub host: bool,
    /// A `cap effect`: only performed through a scoped handle.
    pub cap: bool,
    /// Declared in the standard library prelude / `std` modules.
    pub is_std: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpDef {
    pub name: String,
    /// Parameter types; may mention `Param` (effect parameters) and
    /// `Erased` (operation-polymorphic types such as `fail(msg) -> a`).
    pub params: Vec<IrType>,
    pub ret: IrType,
    /// Declared `multi`: its continuation may be resumed more than once.
    /// Any other operation's continuation is one-shot at run time
    /// (`E_ONESHOT_VIOLATED`).
    pub multi: bool,
    /// Declared `-> Never` (abortive): the handled computation is unwound,
    /// running its inner `finally` clauses innermost first, *before* the
    /// clause runs; the clause never resumes.
    pub abort: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FnKind {
    /// A top-level function instance (`cubic<Int>`).
    Def,
    /// A trait-impl method instance.
    Method,
    /// A lifted lambda.
    Lambda,
    /// A lifted local `fn`.
    Local,
    /// A lifted `handle` body thunk.
    HandlerBody,
    /// A lifted `return(...)` clause.
    HandlerReturn,
    /// A lifted operation clause.
    HandlerClause,
    /// A match arm shared by several decision-tree leaves.
    Join,
    /// A test body.
    Test,
    /// A property body.
    Prop,
    /// A `decreases` measure.
    Measure,
    /// A clause of a type's `invariant`, over the fields it names.
    Invariant,
    /// A lifted `finally` clause.
    HandlerFinally,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub id: FnId,
    /// Unique, mangled with type arguments: `cubic<Dual>`, `main`,
    /// `reverse<>#lambda1`.
    pub name: String,
    /// The surface definition this came from (qualified), if any.
    pub origin: Option<String>,
    pub kind: FnKind,
    pub captures: Vec<(LocalId, IrType)>,
    pub params: Vec<(LocalId, IrType)>,
    pub ret: IrType,
    pub body: IrExpr,
    /// Number of locals (`LocalId`s are `0..num_locals`).
    pub num_locals: u32,
    pub source: u32,
    pub span: Span,
    /// The surface `@fbip` annotation of the `fn` this was lowered from
    /// (top-level functions, impl methods and local `fn`s): `None` when not
    /// annotated, `Some(None)` for `@fbip` / `@fbip(0)` (fully in place: no
    /// fresh allocations), `Some(Some(n))` for `@fbip(n)` with `n > 0`.
    /// Always `None` for lambdas, handler pieces, join points, tests and
    /// props. Printed by `ker ir`; enforced in a later stage (MIR/LIR).
    pub fbip: Option<Option<u32>>,
    /// The surface `@tco` annotation (v0.3): every recursive call of the
    /// function must compile to a loop (self or mutual tail call, or tail
    /// recursion modulo cons); checked by `crate::tco::check_program`.
    pub tco: bool,
}

/// The attributes that change how a function is compiled: its
/// [`Function::fbip`] and [`Function::tco`] values. (`@exact` and `@kernel`
/// are promises about what it runs: `Resolved::promise`.)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FnAttrs {
    /// `@fbip` (`Some(None)`) or `@fbip(n)` (`Some(Some(n))`, `n > 0`).
    pub fbip: Option<Option<u32>>,
    pub tco: bool,
}

impl FnAttrs {
    pub fn of(attrs: &[crate::ast::Attr]) -> Self {
        use crate::ast::AttrKind;
        let mut out = FnAttrs::default();
        for a in attrs {
            match a.kind {
                AttrKind::Fbip(None | Some(0)) => out.fbip = out.fbip.or(Some(None)),
                AttrKind::Fbip(Some(n)) => out.fbip = out.fbip.or(Some(Some(n))),
                AttrKind::Tco => out.tco = true,
                AttrKind::Exact | AttrKind::Kernel => {}
            }
        }
        out
    }

    /// The attributes of definition `d`, declared as `f`: an impl method
    /// also carries those of the trait method it implements, so an
    /// attribute on a trait method binds every impl of it.
    pub fn of_def(r: &crate::resolve::Resolved, d: crate::resolve::DefId, f: &crate::ast::FnDecl) -> Self {
        let own = FnAttrs::of(&f.attrs);
        let def = r.def(d);
        if def.kind != crate::resolve::DefKind::ImplMethod {
            return own;
        }
        let decl = def
            .impl_id
            .and_then(|iid| r.impls[iid.index()].trait_id)
            .and_then(|tr| r.trait_(tr).methods.iter().find(|m| m.name == f.name));
        match decl {
            Some(m) => own.join(FnAttrs::of(&m.attrs)),
            None => own,
        }
    }

    /// Both sets of promises: the stricter `@fbip` bound wins.
    fn join(self, o: FnAttrs) -> Self {
        let fbip = match (self.fbip, o.fbip) {
            (Some(None), _) | (_, Some(None)) => Some(None),
            (Some(Some(a)), Some(Some(b))) => Some(Some(a.min(b))),
            (a, b) => a.or(b),
        };
        FnAttrs { fbip, tco: self.tco || o.tco }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Global {
    pub id: GlobalId,
    pub name: String,
    pub ty: IrType,
    /// A zero-parameter function computing the value.
    pub init: FnId,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TestDef {
    pub name: String,
    /// Zero-parameter function returning `Unit`; a trap fails the test.
    pub func: FnId,
    pub source: u32,
    pub span: Span,
    /// An `itest`: it runs on the real host and is never cached.
    pub itest: bool,
}

/// The invariants of data type `ty` that a value made with its constructor
/// `tag` keeps: each clause's function, and the fields it takes.
#[derive(Clone, Debug, PartialEq)]
pub struct CtorInvariants {
    pub ty: IrType,
    pub tag: u32,
    pub clauses: Vec<(FnId, Vec<usize>)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PropDef {
    pub name: String,
    /// Function from the generated inputs to `Bool` (an effect law returns
    /// its observations `(lhs, rhs, lhs_trace, rhs_trace)` instead).
    pub func: FnId,
    pub params: Vec<IrType>,
    /// The parameters' names as written, for counterexamples.
    pub param_names: Vec<String>,
    /// The `from_array` instance that builds each `std` collection type
    /// (`Set`, `Dict`, `SortedDict`) among the inputs, so a generated one is
    /// exactly what the library returns for a generated array.
    pub collections: Vec<(IrType, FnId)>,
    /// The invariants of the data types among the inputs: `ker test` drops a
    /// value it made up that breaks one.
    pub invariants: Vec<CtorInvariants>,
    pub source: u32,
    pub span: Span,
    /// Set when the property checks a trait or effect `law` (v0.4 L1).
    pub law: Option<crate::ast::LawMeta>,
}

// ---------------------------------------------------------------------------
// Expressions

#[derive(Clone, Debug, PartialEq)]
pub enum Atom {
    Local(LocalId),
    Global(GlobalId),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Unit,
}

#[derive(Clone, Debug, PartialEq)]
pub enum IrExpr {
    /// Return this value.
    Atom(Atom),
    Let { var: LocalId, ty: IrType, rhs: IrRhs, body: Box<IrExpr> },
    /// Branch on the scrutinee's constructor tag / literal value. Arms are
    /// tried in order; `default` covers everything else. A switch with no
    /// matching arm and no default traps (cannot happen for checked code).
    Switch { scrut: Atom, ty: IrType, arms: Vec<SwitchArm>, default: Option<Box<IrExpr>> },
    /// Abort with a runtime error.
    Trap { message: String, source: u32, span: Span },
    /// A typed hole: aborts with the hole's name when reached.
    Hole { name: String, ty: IrType, source: u32, span: Span },
}

#[derive(Clone, Debug, PartialEq)]
pub struct SwitchArm {
    pub pat: SwitchPat,
    /// One local per constructor field, in field order (empty for literals).
    pub bindings: Vec<(LocalId, IrType)>,
    pub body: IrExpr,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SwitchPat {
    Ctor { ty: TypeIdx, tag: u32 },
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Field {
    /// Tuple component.
    Index(u32),
    /// Record field.
    Label(String),
    /// Field `i` of the single constructor of a nominal type (`p.x` on a
    /// `struct`).
    Ctor(u32),
}

#[derive(Clone, Debug, PartialEq)]
pub enum IrRhs {
    Atom(Atom),
    /// Constructor application (all fields supplied).
    Construct { ty: TypeIdx, tag: u32, args: Vec<Atom> },
    Tuple(Vec<Atom>),
    /// Fields sorted by label.
    Record(Vec<(String, Atom)>),
    /// Copy of `base` with some fields replaced (labels sorted).
    RecordUpdate { base: Atom, fields: Vec<(String, Atom)> },
    ArrayLit(Vec<Atom>),
    FieldGet { base: Atom, field: Field },
    MakeClosure { func: FnId, captures: Vec<Atom> },
    /// `args` = callee captures ++ callee params.
    CallDirect { func: FnId, args: Vec<Atom> },
    /// Call a closure value with its parameters.
    CallIndirect { callee: Atom, args: Vec<Atom> },
    /// A primitive. `arg_types` gives each argument's type (needed by the
    /// structural operations: comparisons, `Show`, maps).
    Builtin { op: BuiltinOp, args: Vec<Atom>, arg_types: Vec<IrType> },
    /// Perform an operation; evaluates to the value the handler resumes with.
    /// `effect_args` are the effect's type arguments (part of its runtime
    /// identity); `target`, when present, is a scoped handle (a capability
    /// value) naming the exact handler instance.
    Perform { effect: EffectIdx, op: u32, args: Vec<Atom>, effect_args: Vec<IrType>, target: Option<Atom> },
    Handle(Box<Handler>),
    /// Resume a continuation: `args` = [value] or [value, new_state].
    Resume { k: Atom, args: Vec<Atom> },
    /// Trap with `message` (blaming `blame`, the callee's contract, and
    /// `caller`, the call site when known) unless `cond` is true. `spec`
    /// marks a `spec requires`/`spec ensures` (erased in release builds);
    /// `proved` marks a check the static prover discharged, kept only in
    /// `verify-proved` mode (firing it is `E_PROVER_SOUNDNESS_BUG`).
    /// Evaluates to `Unit`.
    ContractCheck { kind: ContractKind, cond: Atom, message: String, source: u32, blame: Span, caller: Option<Span>, spec: bool, proved: bool },
    /// A nested non-tail expression (typically a `Switch`).
    Expr(Box<IrExpr>),
    /// A structured loop: run `body` again each time it finishes normally
    /// (or reaches [`IrExpr::Continue`]); [`IrExpr::Break`] leaves it.
    Loop { id: u32, body: Box<IrExpr> },
    /// Overwrite mutable local `var` (a `var` or handler-state binder).
    /// Evaluates to `Unit`.
    Assign { var: LocalId, value: Atom },
    /// Leave the enclosing [`IrRhs::Loop`] `id` with `value` (which binds
    /// that loop's `Let`). Never produces a value: the body of its own `Let`
    /// is dead. May sit inside nested non-tail expressions of the same
    /// function.
    Break { id: u32, value: Atom },
    /// Start the next iteration of the enclosing [`IrRhs::Loop`] `id`
    /// (never produces a value).
    Continue { id: u32 },
    /// Run `body` (a call) with one more pending skip for `label`: its
    /// performs of `label` pass over the innermost enclosing handler of
    /// `label` outside this point (evidence lifting, `Mask[L]`). With
    /// `behind = k > 0` (`MaskBehind[L, k]`, Fable rc3 B1) only performs
    /// that already carry at least `k` pending skips here (an `L` from the
    /// callee's tail, behind its own `k` occurrences) get the extra skip.
    Mask { label: EffectKey, behind: u32, body: Box<IrRhs> },
    /// General per-label row coercion: maps a perform of `label` at callee
    /// skip-depth `d` to `map[d]` if `d < map.len()`, or
    /// `tail_base + (d - map.len())` otherwise. Covers masking, contraction,
    /// and parametric row reordering with one rule.
    Reindex { label: EffectKey, map: Vec<u32>, tail_base: u32, body: Box<IrRhs> },
}

impl IrRhs {
    /// Visit the atoms this right-hand side reads directly (not those of a
    /// nested expression or loop body), through any evidence around it.
    pub fn atoms_mut(&mut self, f: &mut dyn FnMut(&mut Atom)) {
        match self {
            IrRhs::Atom(a) | IrRhs::FieldGet { base: a, .. } | IrRhs::ContractCheck { cond: a, .. } | IrRhs::Assign { value: a, .. } | IrRhs::Break { value: a, .. } => f(a),
            IrRhs::Construct { args, .. } | IrRhs::Tuple(args) | IrRhs::ArrayLit(args) | IrRhs::CallDirect { args, .. } | IrRhs::Builtin { args, .. } | IrRhs::MakeClosure { captures: args, .. } => args.iter_mut().for_each(f),
            IrRhs::Record(fs) => fs.iter_mut().for_each(|(_, a)| f(a)),
            IrRhs::RecordUpdate { base, fields } => {
                f(base);
                fields.iter_mut().for_each(|(_, a)| f(a));
            }
            IrRhs::CallIndirect { callee, args } => {
                f(callee);
                args.iter_mut().for_each(f);
            }
            IrRhs::Perform { args, target, .. } => {
                args.iter_mut().for_each(&mut *f);
                if let Some(t) = target {
                    f(t);
                }
            }
            IrRhs::Handle(h) => {
                if let Some((_, a)) = &mut h.state {
                    f(a);
                }
                let h = &mut **h;
                for c in std::iter::once(&mut h.body).chain(h.ret.iter_mut()).chain(h.clauses.iter_mut().map(|c| &mut c.handler)).chain(h.finally.iter_mut()) {
                    c.captures.iter_mut().for_each(&mut *f);
                }
            }
            IrRhs::Resume { k, args } => {
                f(k);
                args.iter_mut().for_each(f);
            }
            IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => body.atoms_mut(f),
            IrRhs::Expr(_) | IrRhs::Loop { .. } | IrRhs::Continue { .. } => {}
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractKind {
    /// Precondition, checked on entry to the function.
    Requires,
    /// Postcondition, checked before the function returns.
    Ensures,
    /// `assert` expression.
    Assert,
    /// `decreases` measure: at each recursive call the new measure must be
    /// non-negative and smaller than the current one.
    Decreases,
    /// A type's `invariant`, checked at construction.
    Invariant,
}

impl ContractKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ContractKind::Requires => "requires",
            ContractKind::Ensures => "ensures",
            ContractKind::Assert => "assert",
            ContractKind::Decreases => "decreases",
            ContractKind::Invariant => "invariant",
        }
    }
}

/// A function plus the values of its captures.
#[derive(Clone, Debug, PartialEq)]
pub struct Closure {
    pub func: FnId,
    pub captures: Vec<Atom>,
}

/// How an operation clause uses its continuation (see
/// [`Program::resume_kind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ResumeKind {
    /// Never resumes (an exception-like abort).
    Never,
    /// Resumes exactly once, as the clause's final action.
    Tail,
    /// Resumes at most once, at any point (a second resume traps).
    Once,
    /// A `multi` operation's clause that may resume more than once or keeps
    /// the continuation.
    Many,
}

impl ResumeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ResumeKind::Never => "never",
            ResumeKind::Tail => "tail",
            ResumeKind::Once => "once",
            ResumeKind::Many => "many",
        }
    }
}

/// `handle body { let s = init, return(x) => ..., op(args) => ... }`.
///
/// * `body`: `fn(captures [, handle]) -> body_ty`, run with this handler
///   installed (`handle` only for a `scoped` handler).
/// * `ret`: `fn(captures, value: body_ty [, state]) -> result_ty`; when
///   absent the body's value is the result (`body_ty == result_ty`).
/// * each clause: `fn(captures, op args..., k: Cont [, state]) -> result_ty`,
///   run in the context *outside* the handler. `k` resumes the body with
///   this handler reinstalled.
#[derive(Clone, Debug, PartialEq)]
pub struct Handler {
    pub effect: EffectIdx,
    /// The handled effect's type arguments (runtime identity).
    pub effect_args: Vec<IrType>,
    pub state: Option<(IrType, Atom)>,
    /// A scoped handler (`handle ... as h`, a `cap effect`, an internal
    /// prompt): installing it mints a fresh prompt, and `body` takes that
    /// handle as its one parameter. Only `Perform`s that target the handle
    /// reach it.
    pub scoped: bool,
    pub body: Closure,
    pub body_ty: IrType,
    pub ret: Option<Closure>,
    pub clauses: Vec<OpClause>,
    /// `finally`: `fn(captures [, state]) -> Unit`, run once per dynamic
    /// installation when the handler is left (normal return, an abort by
    /// one of its clauses, or a trap unwinding through it), innermost first.
    pub finally: Option<Closure>,
    pub result_ty: IrType,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpClause {
    /// Index into the effect's `ops`. Clauses are sorted by `op` and cover
    /// every operation of the effect.
    pub op: u32,
    pub handler: Closure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub fn as_str(self) -> &'static str {
        match self {
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        }
    }
}

/// Primitive operations. Unless noted, arguments and results are as in the
/// surface builtin of the same name. "traps" means a runtime error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuiltinOp {
    // Int arithmetic (traps on overflow).
    IntAdd,
    IntSub,
    IntMul,
    IntNeg,
    /// `quot`: truncating division; traps on zero or overflow.
    IntQuot,
    /// `rem`: remainder with the dividend's sign; traps on zero.
    IntRem,
    WrappingAdd,
    WrappingSub,
    WrappingMul,
    BitXor,
    BitAnd,
    /// Logical shift right; traps unless 0 <= n < 64.
    BitShr,
    /// Shift left; traps unless 0 <= n < 64.
    BitShl,
    // Float arithmetic (IEEE).
    FloatAdd,
    FloatSub,
    FloatMul,
    FloatDiv,
    FloatNeg,
    Sqrt,
    Exp,
    Log,
    /// Int → Float.
    ToFloat,
    /// Float → Int, truncating; traps on NaN/overflow.
    ToInt,
    /// `approx(a, b, tol)`: |a − b| <= tol.
    Approx,
    /// Structural comparison of two values of `arg_types[0]` (no functions).
    /// Ordering: numbers numerically, `false < true`, strings by Unicode
    /// scalar values, arrays/tuples/lists lexicographically, constructors by
    /// tag then fields, records by sorted fields.
    Compare(CmpOp),
    /// `cmp(x, y)`: the total order of two values of `arg_types[0]`, as a
    /// std `Ordering` (tag 0 = Less, 1 = Equal, 2 = Greater). Structural like
    /// `Compare`, but every Float leaf uses the NumPy total order (`-0.0`
    /// equals `0.0`; `NaN` equals `NaN` and sorts last), at any depth.
    TotalCmp,
    /// Structural rendering of `arg_types[0]` (see DESIGN.md §Show).
    Show,
    StrConcat,
    /// `str::slice(s, start, end)`: by Unicode scalar values; traps when out
    /// of range.
    StrSlice,
    ArrayConcat,
    ArrayLen,
    /// `a[i]`; traps when out of range.
    ArrayGet,
    /// `set(a, i, x)`; traps when out of range.
    ArraySet,
    ArrayPush,
    Range,
    Sum,
    Dot,
    Scale,
    // ---- v0.2a (IR v2) ------------------------------------------------
    /// Fixed-width scalar arithmetic (checked, wrapping, saturating).
    Num(NumOp, ScalarKind),
    /// `str::len`: UTF-8 byte length (O(1)).
    StrByteLen,
    /// `str::char_len`: number of Unicode scalar values.
    StrCharLen,
    /// `str::chars`: the scalar values, each as a one-character String.
    StrChars,
    /// `format(value, spec)`: a Python-subset format spec (`.4f`, `04d`,
    /// `>10`) applied to an `Int`, `Float`, `String` or `Bool`.
    FormatSpec,
    /// `debug_trace(label, value)`: print `label: show(value)` to stderr and
    /// return `value`.
    DebugTrace,
    /// `fs::open_read_dir(path)`: a confined read-only directory handle.
    OpenReadDir,
    /// `fs::open_write_dir(path)`: a confined writable directory handle.
    OpenWriteDir,
    /// `Int` floored modulo (`%`); traps on zero.
    FloorMod,
    /// `str::starts_with(s, prefix)`.
    StrStartsWith,
    /// `str::ends_with(s, suffix)`.
    StrEndsWith,
    /// `str::contains(s, sub)`.
    StrContains,
    /// `str::trim(s)`: without leading/trailing Unicode whitespace.
    StrTrim,
    /// `prim::codepoint_str(n)`: the one-character string of Unicode scalar
    /// value `n`, or `""` when `n` is not one (behind `str::from_codepoint`).
    StrFromCodepoint,
    /// v1.2 `prim::bytes_from_array(xs)`: the bytes of `xs` (each element
    /// already checked to be `0..255` by `bytes::from_array`; reduced mod
    /// 256 defensively).
    BytesFromArray,
    /// v1.2 `prim::bytes_to_array(b)`: the byte values of `b`.
    BytesToArray,
    BytesGet,
    BytesSlice,
    /// v1.2 `prim::bytes_from_str(s)`: the UTF-8 bytes of `s`.
    BytesFromStr,
    /// v1.2 `prim::bytes_is_utf8(b)`: whether `b` is valid UTF-8.
    BytesIsUtf8,
    /// v1.2 `prim::bytes_to_str(b)`: `b` as text (behind `bytes::to_string`,
    /// which checks `bytes_is_utf8` first; invalid sequences would become
    /// U+FFFD, never reached).
    BytesToStr,
    /// `prim::panic(msg)`: a trap of category `panic` (v0.6).
    Panic,
    /// `prim::bounds_trap(msg)`: a trap of category `bounds`.
    BoundsTrap,
    /// `prim::isolate_run(f)`: `f()` under a trap boundary, a trap becoming
    /// `Err((category, message))` (v0.6, behind `isolate::run`).
    IsolateRun,
    /// Private identity, compared only by the task handler.
    TaskScope,
    /// `prim::shared_new(v)` / `shared_read(h)` / `shared_swap(h, v)`: the
    /// RCU cell behind `std::shared` (v0.6).
    SharedNew,
    SharedRead,
    SharedSwap,
    /// `str::split(s, sep)`: Python `s.split(sep)`; traps on an empty `sep`.
    StrSplit,
    /// `str::join(xs, sep)`.
    StrJoin,
    /// `prim::parse_int(s)`: `Option[Int]` of the trimmed decimal text.
    ParseInt,
    /// `prim::parse_float(s)`: `Option[Float]` of the trimmed text.
    ParseFloat,
    // ---- v0.8 (IR v2, additive) ----------------------------------------
    /// A `std::tensor` primitive (see [`TensorOp`]).
    Tensor(TensorOp),
    /// `float::same_bits(a, b)`: bitwise equality of two `Float`s (tells
    /// `-0.0` from `0.0` and distinct NaN payloads apart).
    FloatSameBits,
    /// `ad::grad(f)` / `ad::value_and_grad(f)` / `ad::jvp(f, x, v)` /
    /// `ad::vjp(f, x, ct)`: replaced by the compile-time AD pass
    /// (`crate::tensor::lang::ad_pass`) before either back end runs, so a
    /// back end never sees one.
    AdGrad,
    AdValueAndGrad,
    AdJvp,
    AdVjp,
    /// `ad::stop_gradient(x)`: the identity at run time; a gradient barrier
    /// for the AD pass.
    AdStopGradient,
    // ---- v1.1 `std::device` (IR additive) --------------------------------
    // The host primitives behind `device::*` (status-returning: 0 is
    // success, 1..6 a `DeviceError` tag; `DeviceTake*` fetch the result
    // or the failure message of the last one). Every one is effectful.
    /// `prim::device_open(name)`: open the session `name` (status).
    DeviceOpen,
    /// `prim::device_close(h)`: close session `h`, releasing what is still on it.
    DeviceClose,
    /// `prim::device_take_handle()`: the handle the last primitive produced.
    DeviceTakeHandle,
    /// `prim::device_take_err()`: the message of the last failure.
    DeviceTakeErr,
    /// `prim::device_take_tensor()`: the host tensor the last download produced.
    DeviceTakeTensor,
    /// `prim::device_take_outputs()`: the output device tensors of the last run.
    DeviceTakeOutputs,
    /// `prim::device_upload(h, t)`: copy host tensor `t` to session `h` (status).
    DeviceUpload,
    /// `prim::device_take_dev()`: the device tensor the last upload produced.
    DeviceTakeDev,
    /// `prim::device_download(h, x)`: copy device tensor `x` to the host (status).
    DeviceDownload,
    /// `prim::device_sync(h)`: wait for session `h` (status).
    DeviceSync,
    /// `prim::device_info(h)`: the session's capability string.
    DeviceInfo,
    /// `prim::device_kernel(k, key)`: the evaluator's handle on kernel
    /// function value `k`, whose spec is `key` in `Program::device` (`0`
    /// natively, where kernels are baked StableHLO).
    DeviceKernel,
    /// `prim::device_compile(h, key, k)`: compile the kernel spec `key`
    /// (`Program::device`) on session `h` (status; the program follows).
    DeviceCompile,
    /// `prim::device_run(h, p, ins)`: run program `p` on the device
    /// tensors `ins` (status; the outputs follow). A device tensor is
    /// reference counted: an input no other value refers to is handed to the
    /// run, which may reuse its buffer; any other input is only read.
    DeviceRun,
    // ---- v1.2 Wave 3 `extern "C"` (IR additive) --------------------------
    /// Call extern `Program::ffi.externs[i]` with its Ker-side arguments
    /// (an `out` parameter is the buffer `FfiOutAlloc` made, which the call
    /// fills in place). Natively a `static` thunk; the evaluator cannot run
    /// it (`E_EVAL_FOREIGN`).
    FfiCall(u32),
    /// `(cap: Int) -> Bytes`: a fresh zero-filled `out` buffer (traps when
    /// `cap < 0`).
    FfiOutAlloc,
    /// `(h) -> Bool`: the handle is null (C returned NULL: `None`).
    FfiIsNull,
    /// `ffi::close(h)`: run the handle's drop function now (idempotent).
    FfiClose,
}

impl BuiltinOp {
    /// v1.2: an `extern "C"` primitive (native only).
    pub fn is_ffi(self) -> bool {
        matches!(self, BuiltinOp::FfiCall(_) | BuiltinOp::FfiOutAlloc | BuiltinOp::FfiIsNull | BuiltinOp::FfiClose)
    }

    /// v1.1: a `std::device` host primitive.
    pub fn is_device(self) -> bool {
        use BuiltinOp::*;
        matches!(
            self,
            DeviceOpen | DeviceClose | DeviceTakeHandle | DeviceTakeErr | DeviceTakeTensor | DeviceTakeOutputs | DeviceUpload | DeviceDownload | DeviceSync | DeviceInfo | DeviceKernel | DeviceCompile | DeviceRun | DeviceTakeDev
        )
    }
}

/// v0.8 `std::tensor` primitives. Shapes and axes travel as `Array[Int]`
/// arguments (row-major dims); tensor arguments are pure values. Each
/// result type is the `Let`'s type (its dtype and static dims).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorOp {
    /// `(xs: Array[e], dims)`: a tensor of `xs` in row-major order; traps
    /// unless `len(xs)` is the product of `dims`.
    FromArray(crate::tensor::DType),
    /// `(t) -> Array[e]`: the elements in row-major order.
    ToArray,
    /// `(bytes, dims)` decodes the dtype's little-endian wire representation.
    FromBytes(crate::tensor::DType),
    /// `(tensor)` encodes contiguous row-major elements as little-endian bytes.
    ToBytes,
    /// `(v: e, dims)`: every element `v`.
    Full(crate::tensor::DType),
    /// `(t) -> Array[Int]`.
    Shape,
    /// `(t, axis) -> Int`.
    Dim,
    /// `(t) -> Int`: the number of elements.
    Numel,
    /// `(t, i0, ..., i(r-1)) -> e`: one element by ordinals (the index
    /// types make these in range; traps otherwise).
    Get(u8),
    /// `(t) -> t'`: every element converted (round to nearest even).
    Cast(crate::tensor::DType),
    /// `(t, dims)`: same elements, new dims; traps on a size mismatch.
    Reshape,
    /// `(t, perm)`: result axis `i` is operand axis `perm[i]`.
    Permute,
    /// `(t, dims)`: NumPy right-aligned broadcast.
    BroadcastTo,
    /// `(t, dims)`: sum over the broadcast axes (adjoint of `BroadcastTo`).
    UnbroadcastTo,
    /// `(a, b, axis)`.
    Concat,
    /// `(t, starts, lens)`: a window; traps when out of range.
    Slice,
    /// `(t, lo, hi)`: zero padding.
    Pad,
    /// `(src, idx: Tensor[I64], axis)`: traps on an out-of-range index.
    Gather,
    /// `(idx, updates, axis, dims)`: `updates` added into zeros of `dims`.
    ScatterAdd,
    /// `(base, idx, updates, axis)`: `updates` added into `base`.
    ScatterAddInto,
    /// `(cond: Tensor[Bool], a, b)`, all of one shape (traps otherwise);
    /// never computes `0 * inf`.
    Select,
    Unary(crate::tensor::ad::UnaryOp),
    /// `(a, b)` of one shape (traps otherwise): elementwise.
    Binary(crate::tensor::ad::BinaryOp),
    /// `(a, b) -> Tensor[Bool]`: elementwise, as `Binary`.
    Compare(crate::tensor::CmpDir),
    /// `(s: Float, t)`.
    Scale,
    /// Each matrix row filled with its maximum. No gradient flows through it.
    RowMaxDetached,
    /// `(t, axis)`: numerically stable softmax.
    Softmax,
    /// `(x, gamma, beta, eps: Float)`: over the last axis.
    LayerNorm,
    /// `(a, b)`: fast (reassociating) contractions.
    MatMul,
    Bmm,
    Dot,
    /// `(a, b, lhs_contract, rhs_contract, lhs_batch, rhs_batch)`.
    DotGeneral,
    /// `(x, w, cfg = [sh, sw, ph_lo, ph_hi, pw_lo, pw_hi])`: NCHW.
    Conv2d,
    /// `(gy, w, cfg, input_hw)`.
    Conv2dBackInput,
    /// `(x, gy, cfg, kernel_hw)`.
    Conv2dBackWeight,
    /// `(t) -> e`: strict left-to-right row-major sum from `-0.0`.
    SumStrict,
    /// `(t) -> e`: reassociating (pairwise) sum.
    ReduceSum,
    /// `(t, axes)`: sum over `axes` (strict when `true`).
    SumAxes(bool),
    /// `(t) -> Option[e]` / `Option[Int]` / `Option[e]`.
    MaxOpt,
    ArgmaxOpt,
    MeanOpt,
    /// `(t) -> e`: the only element (traps unless there is exactly one).
    ToScalar,
    /// `(x: e)`: a rank-0 tensor.
    FromScalar(crate::tensor::DType),
}

impl TensorOp {
    /// Number of arguments.
    pub fn arity(self) -> usize {
        use TensorOp::*;
        match self {
            ToArray | ToBytes | Shape | Numel | Cast(_) | Unary(_) | SumStrict | ReduceSum | MaxOpt | ArgmaxOpt | MeanOpt | RowMaxDetached | ToScalar | FromScalar(_) => 1,
            Get(r) => 1 + r as usize,
            FromArray(_) | FromBytes(_) | Full(_) | Dim | Reshape | Permute | BroadcastTo | UnbroadcastTo | Binary(_) | Compare(_) | Scale | Softmax | MatMul | Bmm | Dot | SumAxes(_) => 2,
            Concat | Slice | Pad | Gather | Select | Conv2d => 3,
            ScatterAdd | ScatterAddInto | LayerNorm | Conv2dBackInput | Conv2dBackWeight => 4,
            DotGeneral => 6,
        }
    }
}

impl BuiltinOp {
    pub fn name(self) -> String {
        match self {
            BuiltinOp::Compare(c) => format!("compare{}", c.as_str()),
            BuiltinOp::Num(op, k) => format!("num_{:?}_{}", op, k.name()).to_lowercase(),
            BuiltinOp::Tensor(op) => format!("tensor_{:?}", op).to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect::<String>().trim_end_matches('_').to_string(),
            other => {
                let s = format!("{:?}", other);
                let mut out = String::new();
                for (i, ch) in s.chars().enumerate() {
                    if ch.is_uppercase() && i > 0 {
                        out.push('_');
                    }
                    out.push(ch.to_ascii_lowercase());
                }
                out
            }
        }
    }

    /// Number of arguments.
    pub fn arity(self) -> usize {
        use BuiltinOp::*;
        match self {
            Num(op, _) => op.arity(),
            IntNeg | FloatNeg | Sqrt | Exp | Log | ToFloat | ToInt | Show | ArrayLen | Sum => 1,
            StrByteLen | StrCharLen | StrChars | OpenReadDir | OpenWriteDir | StrTrim | StrFromCodepoint | ParseInt | ParseFloat => 1,
            Panic | BoundsTrap | IsolateRun | SharedNew | SharedRead => 1,
            BytesFromArray | BytesToArray | BytesFromStr | BytesIsUtf8 | BytesToStr => 1,
            TaskScope | DeviceTakeHandle | DeviceTakeErr | DeviceTakeTensor | DeviceTakeOutputs | DeviceTakeDev => 0,
            DeviceOpen | DeviceClose | DeviceSync | DeviceInfo => 1,
            DeviceCompile | DeviceRun => 3,
            Tensor(op) => op.arity(),
            AdGrad | AdValueAndGrad | AdStopGradient => 1,
            AdJvp | AdVjp => 3,
            FloatSameBits => 2,
            Approx | StrSlice | ArraySet | BytesSlice => 3,
            // v1.2 Wave 3: an extern's arity is its own (the validator reads
            // it from `Program::ffi`); the primitives around it take one.
            FfiOutAlloc | FfiIsNull | FfiClose => 1,
            _ => 2,
        }
    }
}

// ---------------------------------------------------------------------------
// Queries

impl Program {
    pub fn function(&self, f: FnId) -> &Function {
        &self.functions[f.index()]
    }

    /// What both back ends say when operation `op` of `effect` is performed
    /// through a handle whose handler is not running where it is performed
    /// (`E_PROMPT_EXITED`): that handler has returned, or the code runs
    /// outside it, in an operation's clause (which runs outside the handlers
    /// it suspended) or a `par_map` worker. Leaving a `with` block
    /// (`return`, `break`, `continue`) is such an operation.
    /// Short enough for the native runtime to carry out of a worker whole
    /// (159 bytes for the usual names).
    pub fn prompt_exited_message(&self, effect: EffectIdx, op: u32) -> String {
        let e = &self.effects[effect.index()];
        let name = e.ops.get(op as usize).map_or("?", |o| o.name.as_str());
        match name.strip_prefix("escape_") {
            Some(leave) if e.name.contains('#') => format!(
                "This `{leave}` can't leave its `with` block from here: the block has finished, or this runs in an operation's clause or a `par_map` worker, outside the block."
            ),
            _ => format!(
                "`{}.{}` went through a handle whose handler isn't running here: it has returned, or this runs in an operation's clause or a `par_map` worker, outside it.",
                e.name, name
            ),
        }
    }

    pub fn find_function(&self, name: &str) -> Option<&Function> {
        self.functions.iter().find(|f| f.name == name)
    }

    /// Instances of a surface definition (`cubic` → `cubic<Int>`, ...).
    pub fn instances_of(&self, origin: &str) -> Vec<&Function> {
        self.functions.iter().filter(|f| matches!(f.kind, FnKind::Def | FnKind::Method) && f.origin.as_deref() == Some(origin)).collect()
    }

    pub fn find_type(&self, name: &str) -> Option<&TypeDef> {
        self.types.iter().find(|t| t.name == name)
    }

    pub fn find_effect(&self, name: &str) -> Option<&EffectDef> {
        self.effects.iter().find(|e| e.name == name)
    }

    /// The standard `Option`, `Result`, `List` types (always present).
    pub fn std_type(&self, name: &str) -> Option<TypeIdx> {
        self.types.iter().find(|t| t.is_std && t.name == name).map(|t| t.id)
    }
}

/// Review F6: a function body can be a `Let` spine thousands of bindings
/// long; tear it down iteratively instead of by recursive drop glue.
impl Drop for Function {
    fn drop(&mut self) {
        drop_expr(std::mem::replace(&mut self.body, IrExpr::Atom(Atom::Unit)));
    }
}

/// Drop an expression without recursion proportional to its depth: every
/// child expression is detached onto an explicit stack first.
pub fn drop_expr(e: IrExpr) {
    let mut stack = vec![e];
    while let Some(mut e) = stack.pop() {
        match &mut e {
            IrExpr::Let { rhs, body, .. } => {
                stack.push(std::mem::replace(&mut **body, IrExpr::Atom(Atom::Unit)));
                if let IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } = rhs {
                    stack.push(std::mem::replace(&mut **inner, IrExpr::Atom(Atom::Unit)));
                }
            }
            IrExpr::Switch { arms, default, .. } => {
                for a in arms.iter_mut() {
                    stack.push(std::mem::replace(&mut a.body, IrExpr::Atom(Atom::Unit)));
                }
                if let Some(d) = default {
                    stack.push(std::mem::replace(&mut **d, IrExpr::Atom(Atom::Unit)));
                }
            }
            IrExpr::Atom(_) | IrExpr::Trap { .. } | IrExpr::Hole { .. } => {}
        }
        // `e` now has only trivial children and drops shallowly.
    }
}

impl Function {
    /// Types of all locals bound in this function, indexed by `LocalId`.
    pub fn local_types(&self) -> Vec<Option<IrType>> {
        let mut out = vec![None; self.num_locals as usize];
        for (l, t) in self.captures.iter().chain(&self.params) {
            if let Some(slot) = out.get_mut(l.index()) {
                *slot = Some(t.clone());
            }
        }
        // Review F6: an explicit work list (no recursion per `Let`).
        let mut work: Vec<&IrExpr> = vec![&self.body];
        while let Some(mut e) = work.pop() {
            loop {
                match e {
                    IrExpr::Let { var, ty, rhs, body } => {
                        if let Some(slot) = out.get_mut(var.index()) {
                            *slot = Some(ty.clone());
                        }
                        if let IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } = rhs {
                            work.push(inner);
                        }
                        e = body;
                    }
                    IrExpr::Switch { arms, default, .. } => {
                        for a in arms {
                            for (l, t) in &a.bindings {
                                if let Some(slot) = out.get_mut(l.index()) {
                                    *slot = Some(t.clone());
                                }
                            }
                            work.push(&a.body);
                        }
                        if let Some(d) = default {
                            work.push(d);
                        }
                        break;
                    }
                    _ => break,
                }
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// What runs

impl Program {
    /// What running `roots` may execute, both back ends alike: the functions
    /// they call and the closures they make, then what the program runs
    /// without a call in their bodies: the initializer of each global they
    /// read, and each hand-written `Eq` / `Ord` / `Show` impl
    /// ([`Program::core_impls`]) that a structural operation reaches inside
    /// the types it is applied to. A closure value that comes in through a
    /// root's parameters is not included: whoever made it runs it.
    pub fn runs(&self, roots: &[FnId]) -> Runs<'_> {
        let mut r = Runs { prog: self, seen: vec![false; self.functions.len()], order: Vec::new(), data: Vec::new() };
        roots.iter().for_each(|f| r.call(*f));
        r.drain();
        r
    }

    /// What running the program runs: `main` after every global's
    /// initializer (all of them run before it starts).
    pub fn run_roots(&self) -> Vec<FnId> {
        self.globals.iter().map(|g| g.init).chain(self.entry).collect()
    }

    /// What checking property `p` runs: its body, the `from_array` of each
    /// generated collection and the invariants of the types generated (both
    /// also when shrinking). A counterexample is printed without user code.
    /// What an effect law's comparison runs is not included: it depends on
    /// the values the run compares.
    pub fn prop_runs(&self, p: &PropDef) -> Runs<'_> {
        let mut roots = vec![p.func];
        roots.extend(p.collections.iter().map(|(_, f)| *f));
        roots.extend(p.invariants.iter().flat_map(|i| &i.clauses).map(|(f, _)| *f));
        self.runs(&roots)
    }
}

/// The functions some code may run ([`Program::runs`]), in the order the
/// walk met them.
pub struct Runs<'p> {
    prog: &'p Program,
    seen: Vec<bool>,
    order: Vec<FnId>,
    /// The data type instantiations whose core impls were added: `None`
    /// arguments for a nested data type (any instantiation).
    data: Vec<(TypeIdx, Option<Vec<IrType>>, CoreTrait)>,
}

impl Runs<'_> {
    pub fn functions(&self) -> &[FnId] {
        &self.order
    }

    /// The first builtin of a kind `pick` accepts that the code runs, with
    /// the function it is in and the local it binds.
    pub fn find_builtin<T>(&self, mut pick: impl FnMut(BuiltinOp, &[IrType]) -> Option<T>) -> Option<(FnId, LocalId, T)> {
        self.order.iter().find_map(|f| {
            let mut hit = None;
            each_let(&self.prog.functions[f.index()].body, &mut |var, _, r| {
                if let (None, IrRhs::Builtin { op, arg_types, .. }) = (&hit, r) {
                    hit = pick(*op, arg_types).map(|h| (*f, var, h));
                }
            });
            hit
        })
    }

    fn call(&mut self, f: FnId) {
        if self.seen.get(f.index()) == Some(&false) {
            self.seen[f.index()] = true;
            self.order.push(f);
        }
    }

    fn drain(&mut self) {
        let mut k = 0;
        while let Some(&f) = self.order.get(k) {
            let prog = self.prog;
            let mut found: Vec<FnId> = Vec::new();
            let mut sites: Vec<(CoreTrait, &IrType)> = Vec::new();
            each_rhs(&prog.functions[f.index()].body, &mut |r| {
                each_fn_ref(r, &mut |g| found.push(g));
                match r {
                    IrRhs::Builtin { op, arg_types, .. } => {
                        let (hook, at) = match op {
                            BuiltinOp::Compare(CmpOp::Eq | CmpOp::Ne) => (CoreTrait::Eq, 0),
                            BuiltinOp::Compare(_) | BuiltinOp::TotalCmp => (CoreTrait::Ord, 0),
                            BuiltinOp::Show | BuiltinOp::FormatSpec => (CoreTrait::Show, 0),
                            BuiltinOp::DebugTrace => (CoreTrait::Show, 1),
                            _ => return,
                        };
                        sites.extend(arg_types.get(at).map(|t| (hook, t)));
                    }
                    _ => {}
                }
            });
            each_atom(&prog.functions[f.index()].body, &mut |a| {
                if let Atom::Global(g) = a {
                    found.extend(prog.globals.get(g.index()).map(|g| g.init));
                }
            });
            found.into_iter().for_each(|g| self.call(g));
            for (hook, t) in sites {
                self.structural(hook, t);
            }
            k += 1;
        }
    }

    /// A structural operation on values of type `t` that calls the core
    /// impls of `hook` (`==` its `Eq`, the order its `Ord`, `show` its
    /// `Show`): those it may call inside them, the way the evaluator finds
    /// them (by data type and Core IR arguments). Where one answers, the
    /// runtime calls it and never looks at the fields.
    fn structural(&mut self, hook: CoreTrait, t: &IrType) {
        let prog = self.prog;
        if prog.core_impls.is_empty() {
            return;
        }
        let mut work: Vec<IrType> = vec![t.clone()];
        while let Some(t) = work.pop() {
            match t {
                IrType::Adt(ty, args) => {
                    let Some(td) = prog.types.get(ty.index()) else { continue };
                    let key = td.nested.is_none().then(|| args.clone());
                    if self.data.iter().any(|(t, a, k)| *t == ty && *k == hook && (a.is_none() || *a == key)) {
                        continue;
                    }
                    self.data.push((ty, key.clone(), hook));
                    let mut answers = false;
                    for c in prog.core_impls.iter().filter(|c| c.ty == ty && c.trait_ == hook && key.as_ref().is_none_or(|a| type_args_match(&c.args, a))) {
                        self.call(c.func);
                        answers |= key.is_some();
                    }
                    if answers {
                        continue;
                    }
                    let fields = td.ctors.iter().flat_map(|c| &c.fields);
                    if key.is_some() {
                        // What the runtime visits: the fields at these arguments.
                        work.extend(fields.map(|f| f.subst(&args)));
                    } else {
                        // A nested data type's fields wrap its arguments at
                        // instantiations nobody knows: walk the arguments too.
                        work.extend(fields.cloned());
                        work.extend(args);
                    }
                }
                IrType::Array(e) => work.push(*e),
                IrType::Tuple(ts) => work.extend(ts),
                IrType::Record(fs) | IrType::OpenRecord(fs, _) => work.extend(fs.into_iter().map(|(_, t)| t)),
                _ => {}
            }
        }
    }
}

/// Every function a right-hand side refers to: the callee of a direct
/// call, a closure's code, a handler's body and clauses.
pub fn each_fn_ref(r: &IrRhs, f: &mut dyn FnMut(FnId)) {
    match r {
        IrRhs::MakeClosure { func, .. } | IrRhs::CallDirect { func, .. } => f(*func),
        IrRhs::Handle(h) => {
            f(h.body.func);
            h.ret.iter().chain(&h.finally).chain(h.clauses.iter().map(|c| &c.handler)).for_each(|c| f(c.func));
        }
        _ => {}
    }
}

/// Visit every atom an rhs reads directly (not nested expressions).
pub fn rhs_atoms(r: &IrRhs, f: &mut dyn FnMut(&Atom)) {
    match r {
        IrRhs::Atom(a) | IrRhs::FieldGet { base: a, .. } | IrRhs::ContractCheck { cond: a, .. } | IrRhs::Assign { value: a, .. } | IrRhs::Break { value: a, .. } => f(a),
        IrRhs::Construct { args, .. } | IrRhs::Tuple(args) | IrRhs::ArrayLit(args) | IrRhs::CallDirect { args, .. } | IrRhs::Builtin { args, .. } | IrRhs::MakeClosure { captures: args, .. } => args.iter().for_each(f),
        IrRhs::Record(fs) => fs.iter().for_each(|(_, a)| f(a)),
        IrRhs::RecordUpdate { base, fields } => {
            f(base);
            fields.iter().for_each(|(_, a)| f(a));
        }
        IrRhs::CallIndirect { callee, args } => {
            f(callee);
            args.iter().for_each(f);
        }
        IrRhs::Perform { args, target, .. } => {
            args.iter().for_each(&mut *f);
            if let Some(t) = target {
                f(t);
            }
        }
        IrRhs::Handle(h) => {
            if let Some((_, a)) = &h.state {
                f(a);
            }
            for c in std::iter::once(&h.body).chain(h.ret.iter()).chain(h.clauses.iter().map(|c| &c.handler)).chain(h.finally.iter()) {
                c.captures.iter().for_each(&mut *f);
            }
        }
        IrRhs::Resume { k, args } => {
            f(k);
            args.iter().for_each(f);
        }
        IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => rhs_atoms(body, f),
        IrRhs::Expr(_) | IrRhs::Loop { .. } | IrRhs::Continue { .. } => {}
    }
}

/// Visit every atom of an expression.
pub fn each_atom(e: &IrExpr, f: &mut dyn FnMut(&Atom)) {
    each_rhs(e, &mut |r| rhs_atoms(r, f));
    let mut work = vec![e];
    while let Some(cur) = work.pop() {
        match cur {
            IrExpr::Let { rhs, body, .. } => {
                if let IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } = rhs {
                    work.push(inner);
                }
                work.push(body);
            }
            IrExpr::Switch { scrut, arms, default, .. } => {
                f(scrut);
                work.extend(arms.iter().map(|a| &a.body));
                work.extend(default.as_deref());
            }
            IrExpr::Atom(x) => f(x),
            IrExpr::Trap { .. } | IrExpr::Hole { .. } => {}
        }
    }
}

/// Every right-hand side in an expression, those nested in another and
/// under evidence included.
pub fn each_rhs<'a>(e: &'a IrExpr, f: &mut dyn FnMut(&'a IrRhs)) {
    each_let(e, &mut |_, _, r| f(r));
}

/// [`each_rhs`], with the local each right-hand side binds and its type.
pub fn each_let<'a>(e: &'a IrExpr, f: &mut dyn FnMut(LocalId, &'a IrType, &'a IrRhs)) {
    let mut work: Vec<&IrExpr> = vec![e];
    while let Some(mut cur) = work.pop() {
        loop {
            match cur {
                IrExpr::Let { var, ty, rhs, body } => {
                    let mut r = rhs;
                    loop {
                        f(*var, ty, r);
                        match r {
                            IrRhs::Expr(inner) | IrRhs::Loop { body: inner, .. } => {
                                work.push(inner);
                                break;
                            }
                            IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => r = body,
                            _ => break,
                        }
                    }
                    cur = body;
                }
                IrExpr::Switch { arms, default, .. } => {
                    work.extend(arms.iter().map(|a| &a.body));
                    work.extend(default.as_deref());
                    break;
                }
                IrExpr::Atom(_) | IrExpr::Trap { .. } | IrExpr::Hole { .. } => break,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Function values from outside

/// Where a function value can come into code from outside it: a parameter
/// or capture (by index) of one of the functions it starts from, or a
/// `Shared` cell, which any thread may have filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inlet {
    Param(FnId, usize),
    Capture(FnId, usize),
    Shared,
}

impl Program {
    /// The type of `field` of a value of type `base`, if `base` has it.
    pub fn field_type(&self, base: &IrType, field: &Field) -> Option<IrType> {
        match (field, base) {
            (Field::Index(i), IrType::Tuple(ts)) => ts.get(*i as usize).cloned(),
            (Field::Label(n), IrType::Record(fs)) => fs.iter().find(|f| f.0 == *n).map(|f| f.1.clone()),
            (Field::Ctor(i), IrType::Adt(t, args)) => self.types.get(t.index())?.ctors.first()?.fields.get(*i as usize).map(|f| f.subst(args)),
            _ => None,
        }
    }

    /// The function and continuation types a value of type `t` may hold,
    /// inside data too; `[None]` when it may hold any (an erased type, or a
    /// nested data type, which has no fixed set of field types).
    ///
    /// A scoped handler's handle holds what its operations answer with: a
    /// captured `var` that holds a function is reached through one.
    pub fn fn_types(&self, t: &IrType) -> Vec<Option<IrType>> {
        let (mut out, mut seen, mut caps, mut work) = (Vec::new(), Vec::new(), Vec::new(), vec![t.clone()]);
        while let Some(t) = work.pop() {
            match t {
                IrType::Fn(..) | IrType::Cont(..) if !out.contains(&Some(t.clone())) => out.push(Some(t)),
                IrType::Erased | IrType::Param(_) | IrType::ParamValue(_) => return vec![None],
                IrType::Cap(e) if !caps.contains(&e) => {
                    work.extend(self.effects.get(e.index()).into_iter().flat_map(|e| &e.ops).map(|o| o.ret.clone()));
                    caps.push(e);
                }
                IrType::Array(e) => work.push(*e),
                IrType::Tuple(ts) => work.extend(ts),
                IrType::Record(fs) | IrType::OpenRecord(fs, _) => work.extend(fs.into_iter().map(|(_, t)| t)),
                IrType::Adt(ty, args) => match self.types.get(ty.index()) {
                    Some(td) if td.nested.is_some() => return vec![None],
                    Some(td) if !seen.contains(&(ty, args.clone())) => {
                        work.extend(td.ctors.iter().flat_map(|c| &c.fields).map(|f| f.subst(&args)));
                        seen.push((ty, args));
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        out
    }
}

impl Runs<'_> {
    /// The calls through a function value (`CallIndirect`, `Resume`, and
    /// `isolate::run` of its closure) in what runs from `entries` that may
    /// run a function from outside them: the function and local of each
    /// call, and the inlet whose function types ([`Program::fn_types`])
    /// include the callee's (the callee's own inlet first).
    ///
    /// Every call in Core is to a known function, a builtin, or a function
    /// value, and a function value met while the code runs was made by code
    /// it runs (a global's initializer included) or came in, which it can do
    /// only through an [`Inlet`]. Nothing else hands it one: a caller's
    /// handler resumes it only with the answer to an operation it performs,
    /// a handler inside it and the tasks it spawns are code it runs, and C
    /// cannot make a Ker function.
    pub fn outside_calls(&self, entries: &[FnId]) -> Vec<(FnId, LocalId, Inlet)> {
        let p = self.prog;
        let mut inlets: Vec<(Inlet, Option<(FnId, LocalId)>, Vec<Option<IrType>>)> = Vec::new();
        for &g in entries {
            let f = &p.functions[g.index()];
            inlets.extend(f.captures.iter().enumerate().map(|(i, (l, t))| (Inlet::Capture(g, i), Some((g, *l)), p.fn_types(t))));
            inlets.extend(f.params.iter().enumerate().map(|(i, (l, t))| (Inlet::Param(g, i), Some((g, *l)), p.fn_types(t))));
        }
        // Each call with its callee local, if any, and the callee's type.
        let mut calls = Vec::new();
        for &g in &self.order {
            let f = &p.functions[g.index()];
            let mut here = Vec::new();
            each_let(&f.body, &mut |var, ty, rhs| match rhs {
                IrRhs::CallIndirect { callee, .. } | IrRhs::Resume { k: callee, .. } => here.push((var, callee)),
                IrRhs::Builtin { op: BuiltinOp::IsolateRun, args, .. } => here.extend(args.first().map(|a| (var, a))),
                IrRhs::Builtin { op: BuiltinOp::SharedRead | BuiltinOp::SharedSwap, .. } => inlets.push((Inlet::Shared, None, p.fn_types(ty))),
                _ => {}
            });
            let types = if here.is_empty() { Vec::new() } else { f.local_types() };
            calls.extend(here.into_iter().map(|(var, callee)| match callee {
                Atom::Local(l) => (g, var, Some(*l), types.get(l.index()).cloned().flatten()),
                Atom::Global(x) => (g, var, None, p.globals.get(x.index()).map(|x| x.ty.clone())),
                _ => (g, var, None, None),
            }));
        }
        inlets.retain(|w| !w.2.is_empty());
        let made = self.made_here(entries);
        let mut out = Vec::new();
        for (g, var, local, ty) in calls {
            if local.is_some_and(|l| made(g, l)) {
                continue;
            }
            let ty = ty.unwrap_or(IrType::Erased);
            let own = inlets.iter().find(|w| local.is_some_and(|l| w.1 == Some((g, l))));
            let any = || inlets.iter().find(|w| ty == IrType::Erased || w.2.iter().any(|t| t.as_ref().is_none_or(|t| *t == ty)));
            out.extend(own.or_else(any).map(|w| (g, var, w.0)));
        }
        out
    }

    /// Whether local `l` of function `g` in what runs from `entries` can
    /// hold only a closure that code it runs made (`MakeClosure`: a lambda,
    /// a named function, a local `fn`), whose function is then code it runs
    /// too ([`Program::runs`] follows every closure a function makes).
    ///
    /// A local's sources are followed through copies, the branches of a
    /// join (a nested expression's results, a loop's `break`s, a `var`'s
    /// assignments), the captures of the closures made of a function, the
    /// parameters of a function no closure is made of and called only
    /// directly from what runs, and the results of a direct call. Anything
    /// else is unknown: data read out, an indirect call's or a handler's
    /// result, a global, an entry's parameters and captures, a function the
    /// runtime calls (a core impl). It answers yes when every source a
    /// local can be traced to is a closure made there: a least fixed point
    /// from those closures, so a cycle with none in it is unknown.
    fn made_here(&self, entries: &[FnId]) -> impl Fn(FnId, LocalId) -> bool + '_ {
        enum From {
            Made,
            Unknown,
            Node(usize),
        }
        let p = self.prog;
        // One node per local of each function, then one for what it returns.
        let mut base: Vec<Option<usize>> = vec![None; p.functions.len()];
        let mut n = 0;
        for &g in &self.order {
            base[g.index()] = Some(n);
            n += p.functions[g.index()].num_locals as usize + 1;
        }
        let local = |g: FnId, l: LocalId| base[g.index()].filter(|_| l.0 < p.functions[g.index()].num_locals).map(|b| b + l.index());
        let ret = |g: FnId| base[g.index()].map(|b| b + p.functions[g.index()].num_locals as usize);
        let mut defs: Vec<Vec<From>> = (0..n).map(|_| Vec::new()).collect();
        let mut def = |to: Option<usize>, from: From| {
            if let Some(i) = to {
                defs[i].push(from);
            }
        };
        let slots = |h: FnId| {
            let f = &p.functions[h.index()];
            f.captures.iter().chain(&f.params).map(|(l, _)| *l).collect::<Vec<_>>()
        };
        for &g in &self.order {
            let f = &p.functions[g.index()];
            let atom = |a: &Atom| match a {
                Atom::Local(l) => local(g, *l).map_or(From::Unknown, From::Node),
                _ => From::Unknown,
            };
            if entries.contains(&g) || p.core_impls.iter().any(|c| c.func == g) {
                slots(g).into_iter().for_each(|l| def(local(g, l), From::Unknown));
            }
            // A closure's captures are its own; its parameters, whoever
            // calls it.
            let closure = |h: FnId, caps: &[Atom], def: &mut dyn FnMut(Option<usize>, From)| {
                for (i, l) in slots(h).into_iter().enumerate() {
                    def(local(h, l), caps.get(i).filter(|_| i < p.functions[h.index()].captures.len()).map_or(From::Unknown, atom));
                }
            };
            let mut breaks: Vec<(u32, &Atom)> = Vec::new();
            each_rhs(&f.body, &mut |r| {
                if let IrRhs::Break { id, value } = r {
                    breaks.push((*id, value));
                }
            });
            each_let(&f.body, &mut |var, _, rhs| match rhs {
                IrRhs::Atom(a) => def(local(g, var), atom(a)),
                IrRhs::MakeClosure { func, captures } => {
                    def(local(g, var), From::Made);
                    closure(*func, captures, &mut def);
                }
                IrRhs::CallDirect { func, args } => {
                    def(local(g, var), ret(*func).map_or(From::Unknown, From::Node));
                    slots(*func).into_iter().zip(args).for_each(|(l, a)| def(local(*func, l), atom(a)));
                }
                IrRhs::Handle(h) => {
                    def(local(g, var), From::Unknown);
                    for c in std::iter::once(&h.body).chain(&h.ret).chain(h.clauses.iter().map(|c| &c.handler)).chain(&h.finally) {
                        closure(c.func, &c.captures, &mut def);
                    }
                }
                IrRhs::Expr(e) => results(e).into_iter().for_each(|a| def(local(g, var), atom(a))),
                IrRhs::Loop { id, .. } => breaks.iter().filter(|b| b.0 == *id).for_each(|b| def(local(g, var), atom(b.1))),
                IrRhs::Assign { var: v, value } => {
                    def(local(g, *v), atom(value));
                    def(local(g, var), From::Unknown);
                }
                // Its body binds the same local.
                IrRhs::Mask { .. } | IrRhs::Reindex { .. } => {}
                _ => def(local(g, var), From::Unknown),
            });
            results(&f.body).into_iter().for_each(|a| def(ret(g), atom(a)));
        }
        // What each node can be traced to: bit 1 a closure made there, bit
        // 2 anything else (a node with no source too).
        let mut reach = vec![0u8; n];
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, ds) in defs.iter().enumerate() {
            reach[i] = if ds.is_empty() { 2 } else { 0 };
            for d in ds {
                match d {
                    From::Made => reach[i] |= 1,
                    From::Unknown => reach[i] |= 2,
                    From::Node(m) => users[*m].push(i),
                }
            }
        }
        let mut work: Vec<usize> = (0..n).filter(|&i| reach[i] != 0).collect();
        while let Some(i) = work.pop() {
            for &u in &users[i] {
                if reach[u] | reach[i] != reach[u] {
                    reach[u] |= reach[i];
                    work.push(u);
                }
            }
        }
        move |g: FnId, l: LocalId| base[g.index()].is_some_and(|b| l.0 < p.functions[g.index()].num_locals && reach[b + l.index()] == 1)
    }
}

/// The atoms an expression can evaluate to: those in tail position.
fn results(e: &IrExpr) -> Vec<&Atom> {
    let (mut out, mut work) = (Vec::new(), vec![e]);
    while let Some(e) = work.pop() {
        match e {
            IrExpr::Let { body, .. } => work.push(body),
            IrExpr::Switch { arms, default, .. } => {
                work.extend(arms.iter().map(|a| &a.body));
                work.extend(default.as_deref());
            }
            IrExpr::Atom(a) => out.push(a),
            IrExpr::Trap { .. } | IrExpr::Hole { .. } => {}
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Verification

/// Check the structural invariants listed in the module docs.
pub fn verify(p: &Program) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();
    for (i, f) in p.functions.iter().enumerate() {
        if f.id.index() != i {
            errs.push(format!("function {} has id {}", i, f.id.0));
        }
        let n = f.num_locals as usize;
        let mut v = Verifier { p, f, bound: vec![false; n], ever: vec![false; n], loops: Vec::new(), errs: &mut errs };
        for (l, _) in f.captures.iter().chain(&f.params) {
            v.bind(*l);
        }
        v.expr(&f.body);
    }
    for (i, t) in p.types.iter().enumerate() {
        if t.id.index() != i {
            errs.push(format!("type {} has id {}", t.name, t.id.0));
        }
        for (j, c) in t.ctors.iter().enumerate() {
            if c.tag as usize != j {
                errs.push(format!("constructor {}.{} has tag {}", t.name, c.name, c.tag));
            }
        }
    }
    for g in &p.globals {
        if g.init.index() >= p.functions.len() {
            errs.push(format!("global {} has bad init", g.name));
        }
    }
    for t in &p.tests {
        if t.func.index() >= p.functions.len() || !p.function(t.func).params.is_empty() {
            errs.push(format!("test {:?} has a bad function", t.name));
        }
    }
    for t in &p.props {
        if t.func.index() >= p.functions.len() || p.function(t.func).params.len() != t.params.len() {
            errs.push(format!("prop {:?} has a bad function", t.name));
        }
    }
    if let Some(e) = p.entry {
        if e.index() >= p.functions.len() || !p.function(e).params.is_empty() {
            errs.push("entry must be a zero-parameter function".into());
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}

struct Verifier<'a> {
    p: &'a Program,
    f: &'a Function,
    /// In scope at the current point.
    bound: Vec<bool>,
    /// Bound anywhere so far (each local is bound once per function).
    ever: Vec<bool>,
    /// Enclosing loop ids (`Break`/`Continue` must name one).
    loops: Vec<u32>,
    errs: &'a mut Vec<String>,
}

impl Verifier<'_> {
    fn err(&mut self, m: String) {
        self.errs.push(format!("{}: {}", self.f.name, m));
    }

    fn bind(&mut self, l: LocalId) {
        match self.ever.get(l.index()).copied() {
            Some(false) => {
                self.ever[l.index()] = true;
                self.bound[l.index()] = true;
            }
            Some(true) => self.err(format!("local %{} bound twice", l.0)),
            None => self.err(format!("local %{} out of range", l.0)),
        }
    }

    fn atom(&mut self, a: &Atom) {
        match a {
            Atom::Local(l) => {
                if !self.bound.get(l.index()).copied().unwrap_or(false) {
                    self.err(format!("local %{} used before it is bound", l.0));
                }
            }
            Atom::Global(g) => {
                if g.index() >= self.p.globals.len() {
                    self.err(format!("bad global {}", g.0));
                }
            }
            _ => {}
        }
    }

    fn func(&mut self, f: FnId) -> Option<&Function> {
        let p = self.p;
        if f.index() >= p.functions.len() {
            self.err(format!("bad function id {}", f.0));
            return None;
        }
        Some(&p.functions[f.index()])
    }

    fn closure(&mut self, c: &Closure, extra: usize) {
        for a in &c.captures {
            self.atom(a);
        }
        if let Some(g) = self.func(c.func) {
            let (nc, np, name) = (g.captures.len(), g.params.len(), g.name.clone());
            if nc != c.captures.len() || np != extra {
                self.err(format!("closure of {} expects {} captures and {} params, got {} and {}", name, nc, np, c.captures.len(), extra));
            }
        }
    }

    fn expr(&mut self, e: &IrExpr) {
        // Review F6: walk a `Let` spine iteratively.
        let mut e = e;
        while let IrExpr::Let { var, rhs, body, .. } = e {
            self.rhs(rhs);
            self.bind(*var);
            e = body;
        }
        match e {
            IrExpr::Atom(a) => self.atom(a),
            IrExpr::Let { .. } => unreachable!("let spines are walked above"),
            IrExpr::Switch { scrut, arms, default, .. } => {
                self.atom(scrut);
                for a in arms {
                    if let SwitchPat::Ctor { ty, tag } = &a.pat {
                        match self.p.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)) {
                            Some(c) if c.fields.len() == a.bindings.len() => {}
                            Some(c) => {
                                let m = format!("switch arm for {} binds {} fields, constructor has {}", c.name, a.bindings.len(), c.fields.len());
                                self.err(m)
                            }
                            None => self.err(format!("bad constructor {}/{}", ty.0, tag)),
                        }
                    } else if !a.bindings.is_empty() {
                        self.err("literal switch arm with bindings".into());
                    }
                    let saved = self.bound.clone();
                    for (l, _) in &a.bindings {
                        self.bind(*l);
                    }
                    self.expr(&a.body);
                    self.bound = saved;
                }
                if let Some(d) = default {
                    let saved = self.bound.clone();
                    self.expr(d);
                    self.bound = saved;
                }
            }
            IrExpr::Trap { .. } | IrExpr::Hole { .. } => {}
        }
    }

    fn rhs(&mut self, r: &IrRhs) {
        match r {
            IrRhs::Atom(a) => self.atom(a),
            IrRhs::Construct { ty, tag, args } => {
                args.iter().for_each(|a| self.atom(a));
                match self.p.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)) {
                    Some(c) if c.fields.len() == args.len() => {}
                    _ => self.err(format!("bad construct {}/{} with {} args", ty.0, tag, args.len())),
                }
            }
            IrRhs::Tuple(xs) | IrRhs::ArrayLit(xs) => xs.iter().for_each(|a| self.atom(a)),
            IrRhs::Record(fs) => {
                fs.iter().for_each(|(_, a)| self.atom(a));
                if fs.windows(2).any(|w| w[0].0 >= w[1].0) {
                    self.err("record fields not sorted".into());
                }
            }
            IrRhs::RecordUpdate { base, fields } => {
                self.atom(base);
                fields.iter().for_each(|(_, a)| self.atom(a));
            }
            IrRhs::FieldGet { base, .. } => self.atom(base),
            IrRhs::MakeClosure { func, captures } => {
                captures.iter().for_each(|a| self.atom(a));
                if let Some(g) = self.func(*func) {
                    if g.captures.len() != captures.len() {
                        let m = format!("closure of {} has {} captures, expected {}", g.name, captures.len(), g.captures.len());
                        self.err(m);
                    }
                }
            }
            IrRhs::CallDirect { func, args } => {
                args.iter().for_each(|a| self.atom(a));
                if let Some(g) = self.func(*func) {
                    if g.captures.len() + g.params.len() != args.len() {
                        let m = format!("call to {} passes {} args, expected {}", g.name, args.len(), g.captures.len() + g.params.len());
                        self.err(m);
                    }
                }
            }
            IrRhs::CallIndirect { callee, args } => {
                self.atom(callee);
                args.iter().for_each(|a| self.atom(a));
            }
            IrRhs::Builtin { op, args, arg_types } => {
                args.iter().for_each(|a| self.atom(a));
                let arity = match op {
                    BuiltinOp::FfiCall(i) => match self.p.ffi.externs.get(*i as usize) {
                        Some(x) => x.params.len(),
                        None => {
                            self.err(format!("builtin {} names no extern", op.name()));
                            args.len()
                        }
                    },
                    _ => op.arity(),
                };
                if args.len() != arity || (arg_types.len() != args.len() && !(matches!(op, BuiltinOp::Tensor(_)) && arg_types.is_empty())) {
                    self.err(format!("builtin {} with {} args", op.name(), args.len()));
                }
            }
            IrRhs::Perform { effect, op, args, target, .. } => {
                args.iter().for_each(|a| self.atom(a));
                if let Some(t) = target {
                    self.atom(t);
                }
                match self.p.effects.get(effect.index()).and_then(|e| e.ops.get(*op as usize)) {
                    Some(o) if o.params.len() == args.len() => {}
                    _ => self.err(format!("bad perform {}/{}", effect.0, op)),
                }
            }
            IrRhs::Handle(h) => {
                if let Some((_, init)) = &h.state {
                    self.atom(init);
                }
                self.closure(&h.body, h.scoped as usize);
                let ns = h.state.is_some() as usize;
                if let Some(r) = &h.ret {
                    self.closure(r, 1 + ns);
                }
                if let Some(fin) = &h.finally {
                    self.closure(fin, ns);
                }
                match self.p.effects.get(h.effect.index()) {
                    Some(eff) => {
                        let want: Vec<u32> = (0..eff.ops.len() as u32).collect();
                        let have: Vec<u32> = h.clauses.iter().map(|c| c.op).collect();
                        if want != have {
                            self.err(format!("handler for {} covers ops {:?}", eff.name, have));
                        }
                        let arities: Vec<usize> = eff.ops.iter().map(|o| o.params.len()).collect();
                        for c in &h.clauses {
                            let n = arities.get(c.op as usize).copied().unwrap_or(0);
                            self.closure(&c.handler, n + 1 + ns);
                        }
                    }
                    None => self.err(format!("bad effect {}", h.effect.0)),
                }
            }
            IrRhs::Resume { k, args } => {
                self.atom(k);
                args.iter().for_each(|a| self.atom(a));
                if args.is_empty() || args.len() > 2 {
                    self.err("resume takes 1 or 2 arguments".into());
                }
            }
            IrRhs::ContractCheck { cond, .. } => self.atom(cond),
            IrRhs::Expr(e) => {
                let saved = self.bound.clone();
                self.expr(e);
                self.bound = saved;
            }
            IrRhs::Loop { id, body } => {
                if self.loops.contains(id) {
                    self.err(format!("loop id {} reused while active", id));
                }
                self.loops.push(*id);
                let saved = self.bound.clone();
                self.expr(body);
                self.bound = saved;
                self.loops.pop();
            }
            IrRhs::Assign { var, value } => {
                self.atom(value);
                if !self.bound.get(var.index()).copied().unwrap_or(false) {
                    self.err(format!("assignment to %{} outside its scope", var.0));
                }
            }
            IrRhs::Break { id, value } => {
                self.atom(value);
                if !self.loops.contains(id) {
                    self.err(format!("break out of loop {} outside it", id));
                }
            }
            IrRhs::Continue { id } => {
                if !self.loops.contains(id) {
                    self.err(format!("continue of loop {} outside it", id));
                }
            }
            IrRhs::Mask { body, .. } | IrRhs::Reindex { body, .. } => {
                if matches!(**body, IrRhs::Expr(_) | IrRhs::Loop { .. } | IrRhs::Assign { .. } | IrRhs::Break { .. } | IrRhs::Continue { .. }) {
                    self.err("mask/reindex must wrap a call".into());
                }
                self.rhs(body);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Printing (`ker ir`)

impl fmt::Display for IrType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list = |f: &mut fmt::Formatter<'_>, ts: &[IrType]| -> fmt::Result {
            for (i, t) in ts.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", t)?;
            }
            Ok(())
        };
        match self {
            IrType::Int => write!(f, "Int"),
            IrType::Float => write!(f, "Float"),
            IrType::Bool => write!(f, "Bool"),
            IrType::String => write!(f, "String"),
            IrType::Unit => write!(f, "Unit"),
            IrType::Never => write!(f, "Never"),
            IrType::I8 => write!(f, "I8"),
            IrType::I16 => write!(f, "I16"),
            IrType::I32 => write!(f, "I32"),
            IrType::U8 => write!(f, "U8"),
            IrType::U16 => write!(f, "U16"),
            IrType::U32 => write!(f, "U32"),
            IrType::U64 => write!(f, "U64"),
            IrType::F32 => write!(f, "F32"),
            IrType::Char => write!(f, "Char"),
            IrType::Bytes => write!(f, "Bytes"),
            IrType::Cap(e) => write!(f, "Cap[E{}]", e.0),
            IrType::Tensor(dt, dims) => {
                let ds: Vec<String> = dims.iter().map(|d| if *d < 0 { "?".to_string() } else { d.to_string() }).collect();
                write!(f, "Tensor[{}, ({})]", dt.name(), ds.join(", "))
            }
            IrType::Array(t) => write!(f, "Array[{}]", t),
            IrType::Tuple(ts) => {
                write!(f, "(")?;
                list(f, ts)?;
                f.write_str(crate::fmt::tuple_end(ts.len()))
            }
            IrType::Record(fs) => {
                write!(f, "{{")?;
                for (i, (n, t)) in fs.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}: {}", n, t)?;
                }
                write!(f, "}}")
            }
            IrType::OpenRecord(fs, tail) => {
                write!(f, "{{")?;
                for (i, (n, t)) in fs.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}: {}", n, t)?;
                }
                if !fs.is_empty() {
                    write!(f, " ")?;
                }
                write!(f, "| '{}}}", tail)
            }
            IrType::Adt(id, ts) => {
                write!(f, "T{}", id.0)?;
                if !ts.is_empty() {
                    write!(f, "[")?;
                    list(f, ts)?;
                    write!(f, "]")?;
                }
                Ok(())
            }
            IrType::Fn(ps, r) => {
                write!(f, "fn(")?;
                list(f, ps)?;
                write!(f, ") -> {}", r)
            }
            IrType::Cont(ps, r) => {
                write!(f, "cont(")?;
                list(f, ps)?;
                write!(f, ") -> {}", r)
            }
            IrType::Param(i) => write!(f, "'{}", i),
            IrType::ParamValue(i) => write!(f, "value['{}]", i),
            IrType::Erased => write!(f, "?"),
            IrType::TensorOf(d, s) => write!(f, "Tensor[{}, {}]", d, s),
            IrType::IndexSet(n, v) if *n < 0 => write!(f, "Ix[?, {}]", v),
            IrType::IndexSet(n, v) => write!(f, "Ix[{}, {}]", n, v),
            IrType::Dtype(d) => write!(f, "{}", d.name()),
        }
    }
}

impl fmt::Display for Atom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Atom::Local(l) => write!(f, "%{}", l.0),
            Atom::Global(g) => write!(f, "@g{}", g.0),
            Atom::Int(n) => write!(f, "{}", n),
            Atom::Float(x) => write!(f, "{}", crate::fmt::float_literal(*x)),
            Atom::Bool(b) => write!(f, "{}", b),
            Atom::Str(s) => write!(f, "{}", crate::fmt::escape_string(s)),
            Atom::Unit => write!(f, "()"),
        }
    }
}

fn atoms(xs: &[Atom]) -> String {
    xs.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", ")
}

impl Program {
    fn fname(&self, f: FnId) -> String {
        self.functions.get(f.index()).map(|x| x.name.clone()).unwrap_or_else(|| format!("fn{}", f.0))
    }

    fn closure_str(&self, c: &Closure) -> String {
        format!("{}[{}]", self.fname(c.func), atoms(&c.captures))
    }

    fn rhs_str(&self, r: &IrRhs, ind: usize, out: &mut String) {
        use std::fmt::Write;
        match r {
            IrRhs::Atom(a) => write!(out, "{}", a).unwrap(),
            IrRhs::Construct { ty, tag, args } => {
                let name = self.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)).map(|c| c.name.clone()).unwrap_or_else(|| format!("{}/{}", ty.0, tag));
                write!(out, "{}({})", name, atoms(args)).unwrap()
            }
            IrRhs::Tuple(xs) => write!(out, "({}{}", atoms(xs), crate::fmt::tuple_end(xs.len())).unwrap(),
            IrRhs::Record(fs) => write!(out, "{{{}}}", fs.iter().map(|(n, a)| format!("{} = {}", n, a)).collect::<Vec<_>>().join(", ")).unwrap(),
            IrRhs::RecordUpdate { base, fields } => write!(out, "{{{} | {}}}", base, fields.iter().map(|(n, a)| format!("{} = {}", n, a)).collect::<Vec<_>>().join(", ")).unwrap(),
            IrRhs::ArrayLit(xs) => write!(out, "[{}]", atoms(xs)).unwrap(),
            IrRhs::FieldGet { base, field } => match field {
                Field::Index(i) => write!(out, "{}.{}", base, i).unwrap(),
                Field::Label(l) => write!(out, "{}.{}", base, l).unwrap(),
                Field::Ctor(i) => write!(out, "{}.#{}", base, i).unwrap(),
            },
            IrRhs::MakeClosure { func, captures } => write!(out, "closure {}[{}]", self.fname(*func), atoms(captures)).unwrap(),
            IrRhs::CallDirect { func, args } => write!(out, "call {}({})", self.fname(*func), atoms(args)).unwrap(),
            IrRhs::CallIndirect { callee, args } => write!(out, "call_indirect {}({})", callee, atoms(args)).unwrap(),
            IrRhs::Builtin { op, args, .. } => write!(out, "builtin {}({})", op.name(), atoms(args)).unwrap(),
            IrRhs::Perform { effect, op, args, effect_args, target } => {
                let name = self.effects.get(effect.index()).map(|e| format!("{}.{}", e.name, e.ops.get(*op as usize).map(|o| o.name.as_str()).unwrap_or("?"))).unwrap_or_default();
                let targs = if effect_args.is_empty() { String::new() } else { format!("[{}]", effect_args.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(", ")) };
                let at = target.as_ref().map(|t| format!("@{} ", t)).unwrap_or_default();
                write!(out, "perform {}{}{}({})", at, name, targs, atoms(args)).unwrap()
            }
            IrRhs::Handle(h) => {
                let ename = self.effects.get(h.effect.index()).map(|e| e.name.clone()).unwrap_or_default();
                let targs = if h.effect_args.is_empty() { String::new() } else { format!("[{}]", h.effect_args.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(", ")) };
                write!(out, "handle{} {}{} body={}", if h.scoped { " scoped" } else { "" }, ename, targs, self.closure_str(&h.body)).unwrap();
                if let Some((t, init)) = &h.state {
                    write!(out, " state: {} = {}", t, init).unwrap();
                }
                if let Some(r) = &h.ret {
                    write!(out, " return={}", self.closure_str(r)).unwrap();
                }
                if let Some(r) = &h.finally {
                    write!(out, " finally={}", self.closure_str(r)).unwrap();
                }
                for c in &h.clauses {
                    let oname = self.effects.get(h.effect.index()).and_then(|e| e.ops.get(c.op as usize)).map(|o| o.name.clone()).unwrap_or_default();
                    write!(out, "\n{}  {} [{}] => {}", "  ".repeat(ind), oname, self.resume_kind(h, c).as_str(), self.closure_str(&c.handler)).unwrap();
                }
            }
            IrRhs::Resume { k, args } => write!(out, "resume {}({})", k, atoms(args)).unwrap(),
            IrRhs::ContractCheck { kind, cond, message, spec, proved, .. } => {
                write!(out, "check {}{}{} {} {:?}", if *spec { "spec " } else { "" }, kind.as_str(), if *proved { " (proved)" } else { "" }, cond, message).unwrap()
            }
            IrRhs::Expr(e) => {
                out.push('\n');
                self.expr_str(e, ind + 1, out);
            }
            IrRhs::Loop { id, body } => {
                writeln!(out, "loop#{}", id).unwrap();
                self.expr_str(body, ind + 1, out);
            }
            IrRhs::Assign { var, value } => write!(out, "assign %{} := {}", var.0, value).unwrap(),
            IrRhs::Break { id, value } => write!(out, "break#{} {}", id, value).unwrap(),
            IrRhs::Continue { id } => write!(out, "continue#{}", id).unwrap(),
            IrRhs::Mask { label, body, .. } | IrRhs::Reindex { label, body, .. } => {
                let kw = match r {
                    IrRhs::Mask { behind: 0, .. } => "mask".to_string(),
                    IrRhs::Mask { behind, .. } => format!("mask_behind{}", behind),
                    IrRhs::Reindex { map, tail_base, .. } => format!("reindex({:?}+{})", map, tail_base),
                    _ => unreachable!("matched Mask or Reindex above"),
                };
                let ename = self.effects.get(label.effect.index()).map(|e| e.name.clone()).unwrap_or_default();
                write!(out, "{} {}[{}] ", kw, ename, label.args.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(", ")).unwrap();
                self.rhs_str(body, ind, out);
            }
        }
    }

    fn expr_str(&self, e: &IrExpr, ind: usize, out: &mut String) {
        use std::fmt::Write;
        let pad = "  ".repeat(ind);
        // Review F6: print a `Let` spine iteratively.
        let mut e = e;
        while let IrExpr::Let { var, ty, rhs, body } = e {
            write!(out, "{}let %{}: {} = ", pad, var.0, ty).unwrap();
            self.rhs_str(rhs, ind, out);
            if !out.ends_with('\n') {
                out.push('\n');
            }
            e = body;
        }
        match e {
            IrExpr::Atom(a) => writeln!(out, "{}ret {}", pad, a).unwrap(),
            IrExpr::Let { .. } => unreachable!("let spines are printed above"),
            IrExpr::Switch { scrut, arms, default, .. } => {
                writeln!(out, "{}switch {} {{", pad, scrut).unwrap();
                for a in arms {
                    let pat = match &a.pat {
                        SwitchPat::Ctor { ty, tag } => self.types.get(ty.index()).and_then(|t| t.ctors.get(*tag as usize)).map(|c| c.name.clone()).unwrap_or_default(),
                        SwitchPat::Int(n) => n.to_string(),
                        SwitchPat::Float(x) => crate::fmt::float_literal(*x),
                        SwitchPat::Str(s) => crate::fmt::escape_string(s),
                        SwitchPat::Bool(b) => b.to_string(),
                    };
                    let binds = a.bindings.iter().map(|(l, t)| format!("%{}: {}", l.0, t)).collect::<Vec<_>>().join(", ");
                    if binds.is_empty() {
                        writeln!(out, "{}  {} =>", pad, pat).unwrap();
                    } else {
                        writeln!(out, "{}  {}({}) =>", pad, pat, binds).unwrap();
                    }
                    self.expr_str(&a.body, ind + 2, out);
                }
                if let Some(d) = default {
                    writeln!(out, "{}  _ =>", pad).unwrap();
                    self.expr_str(d, ind + 2, out);
                }
                writeln!(out, "{}}}", pad).unwrap();
            }
            IrExpr::Trap { message, .. } => writeln!(out, "{}trap {:?}", pad, message).unwrap(),
            IrExpr::Hole { name, ty, .. } => writeln!(out, "{}hole ?{}: {}", pad, name, ty).unwrap(),
        }
    }
}

impl fmt::Display for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "// Ker Core IR v{} (source {})", IR_VERSION, &self.source_digest[..16.min(self.source_digest.len())])?;
        for t in &self.types {
            let ctors: Vec<String> = t
                .ctors
                .iter()
                .map(|c| if c.fields.is_empty() { c.name.clone() } else { format!("{}({})", c.name, c.fields.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")) })
                .collect();
            writeln!(f, "type T{} {}[{}] = {}", t.id.0, t.name, t.params.join(", "), ctors.join(" | "))?;
        }
        for e in &self.effects {
            let ops: Vec<String> = e.ops.iter().map(|o| format!("{}({}) -> {}", o.name, o.params.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", "), o.ret)).collect();
            writeln!(f, "effect E{} {}{}{{ {} }}", e.id.0, e.name, if e.host { " (host) " } else { " " }, ops.join(", "))?;
        }
        for g in &self.globals {
            writeln!(f, "global @g{} {}: {} = {}()", g.id.0, g.name, g.ty, self.fname(g.init))?;
        }
        for func in &self.functions {
            let caps = func.captures.iter().map(|(l, t)| format!("%{}: {}", l.0, t)).collect::<Vec<_>>().join(", ");
            let ps = func.params.iter().map(|(l, t)| format!("%{}: {}", l.0, t)).collect::<Vec<_>>().join(", ");
            let fbip = match func.fbip {
                None => String::new(),
                Some(None) => "@fbip ".to_string(),
                Some(Some(n)) => format!("@fbip({}) ", n),
            };
            writeln!(f, "\n{}fn {} [{}]({}) -> {}  // {:?}", format!("{}{}", if func.tco { "@tco " } else { "" }, fbip), func.name, caps, ps, func.ret, func.kind)?;
            let mut s = String::new();
            self.expr_str(&func.body, 1, &mut s);
            write!(f, "{}", s)?;
        }
        for t in &self.tests {
            writeln!(f, "test {:?} = {}", t.name, self.fname(t.func))?;
        }
        for p in &self.props {
            writeln!(f, "prop {:?} = {}", p.name, self.fname(p.func))?;
        }
        if let Some(e) = self.entry {
            writeln!(f, "entry {}", self.fname(e))?;
        }
        Ok(())
    }
}
