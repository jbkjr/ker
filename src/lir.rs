//! Tier 2 representation. The emitter must consume only verified LIR.
use crate::mir::{Label, Literal, SpanId, Sym};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
macro_rules! indices { ($($n:ident),*) => {$(
    #[derive(Debug,Clone,Copy,PartialEq,Eq,PartialOrd,Ord,Hash)] pub struct $n(pub u32);
    impl $n { pub fn index(self)->usize{self.0 as usize} }
    impl TryFrom<usize> for $n { type Error=std::num::TryFromIntError;fn try_from(n:usize)->Result<Self,Self::Error>{Ok(Self(u32::try_from(n)?))} }
)*}; }
indices!(V, B, Layout, Sig, PrimId, HandlerId);
/// Native runtime reserves descriptors 0..BUILTIN_DESCRIPTOR_COUNT (matching KT_D_BUILTIN_COUNT).
pub const BUILTIN_DESCRIPTOR_COUNT: u32 = 10;
pub const fn image_descriptor_id(layout: Layout) -> Option<u32> {
    layout.0.checked_add(BUILTIN_DESCRIPTOR_COUNT)
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rep {
    Unit,
    I64,
    F64,
    I32,
    F32,
    U8,
    Bool,
    Pod(Layout),
    Ref(Layout),
    Erased,
    Evidence,
    Prompt,
    Token(Layout),
    I8,
    I16,
    U16,
    U32,
    U64,
    /// Unicode scalar value (`uint32_t`, never a surrogate or > 0x10FFFF).
    Char,
}
impl Rep {
    /// Scalar (non-reference, non-layout) representations carried in `KtValue.u.i`.
    pub const fn is_int_scalar(self) -> bool {
        matches!(
            self,
            Rep::I64 | Rep::I32 | Rep::U8 | Rep::Bool | Rep::I8 | Rep::I16 | Rep::U16 | Rep::U32 | Rep::U64 | Rep::Char
        )
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mode {
    Copy,
    Owned,
    Borrowed,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Val {
    pub rep: Rep,
    pub mode: Mode,
}
impl Val {
    pub const fn copy(rep: Rep) -> Self {
        Self {
            rep,
            mode: Mode::Copy,
        }
    }
    pub const fn owned(rep: Rep) -> Self {
        Self {
            rep,
            mode: Mode::Owned,
        }
    }
    pub const fn borrowed(rep: Rep) -> Self {
        Self {
            rep,
            mode: Mode::Borrowed,
        }
    }
}
/// Runtime-managed `KtHeader*` objects (from `runtime_v2.h`) that participate in
/// Perceus ownership exactly like user heap ADTs, but whose cells are allocated
/// and scanned by the runtime (`KT_D_STORAGE` / `KT_D_DICT` / `KT_D_SORTED` /
/// `KT_D_ORD`). `Closure(sig)` is the uniform first-class closure type for the
/// call signature `sig`: every concrete closure is a user `Heap` env layout
/// (captured `Ref`s pointers-first) whose descriptor drops its captures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RtObj {
    String,
    Bytes,
    ArrayF64,
    ArrayI64,
    ArrayVal,
    Dict,
    SortedDict,
    Set,
    Ord,
    /// Linear confined directory capability (`KtDir*`, not refcounted: no Dup/Box).
    Dir,
    Closure(Sig),
    /// v0.8 `KtTensor*` (a pure value: refcounted, never mutated when shared).
    Tensor,
    /// v1.1 `DeviceTensor`: a `KtDevBox*` (`KT_D_DEV_HANDLE`) owning one
    /// reference to a device tensor, released when the box's count reaches
    /// zero (or by its session's close, whichever comes first).
    DevBox,
    /// v1.2 Wave 3 foreign handle: a `KtForeign*` (`KT_D_FOREIGN`) whose id
    /// names an entry of its context's handle table (`rt_ffi.h`).
    Foreign,
}
impl RtObj {
    /// Objects backed by a `KtStorage` cell (inline 64B-aligned storage).
    pub const fn is_storage(self) -> bool {
        matches!(
            self,
            RtObj::String | RtObj::Bytes | RtObj::ArrayF64 | RtObj::ArrayI64 | RtObj::ArrayVal
        )
    }
    /// Refcounted `KtHeader` objects (everything except the linear `Dir`).
    pub const fn is_refcounted(self) -> bool {
        !matches!(self, RtObj::Dir)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutKind {
    Pod,
    Dual,
    Heap,
    Runtime(RtObj),
}
impl LayoutKind {
    /// Layouts whose values are `Rep::Ref` pointers (user heap cells or runtime objects).
    pub const fn is_ref(self) -> bool {
        matches!(self, LayoutKind::Heap | LayoutKind::Runtime(_))
    }
    /// Untagged by-value layouts (`Rep::Pod`).
    pub const fn is_pod(self) -> bool {
        matches!(self, LayoutKind::Pod | LayoutKind::Dual)
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutDef {
    pub kind: LayoutKind,
    pub size: u32,
    pub align: u32,
    pub fields: Vec<Val>,
    pub offsets: Vec<u32>,
    /// Each tag and the field slots its cells use, ascending. A tag with no
    /// slots is an immortal singleton; a heap cell of a tag with slots sets
    /// exactly those (the other slots of a multi-variant layout stay zero).
    pub tag_slots: BTreeMap<u16, Vec<u32>>,
    pub allocation_class: u32,
}
impl LayoutDef {
    /// The given tags, each using all `n` field slots.
    pub fn every_slot(tags: impl IntoIterator<Item = u16>, n: usize) -> BTreeMap<u16, Vec<u32>> {
        tags.into_iter().map(|t| (t, (0..n as u32).collect())).collect()
    }
    /// Canonical opaque layout for a runtime object (no LIR-visible fields).
    pub fn runtime(obj: RtObj) -> Self {
        Self {
            kind: LayoutKind::Runtime(obj),
            size: 16,
            align: 8,
            fields: vec![],
            offsets: vec![],
            tag_slots: LayoutDef::every_slot([0], 0),
            allocation_class: 0,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Allocation {
    None,
    MayAllocate,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Status {
    pub abort: bool,
    pub suspend: bool,
}
impl Status {
    pub const NORMAL: Self = Self {
        abort: false,
        suspend: false,
    };
    pub const ABORT: Self = Self {
        abort: true,
        suspend: false,
    };
    pub const SUSPEND: Self = Self {
        abort: true,
        suspend: true,
    };
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub params: Vec<Val>,
    pub result: Val,
    pub status: Status,
    pub fbip: bool,
    /// ABI precondition: caller transfers a provably unique local cell. Public
    /// adapters must establish this before entry (not merely assert rc==1 later).
    pub unique_params: BTreeSet<usize>,
    /// Postcondition (verified for internal functions only): returned Ref is deeply unique.
    pub unique_result: bool,
    /// Conditional postcondition (verified for internal functions only): when
    /// every argument at these owned `Ref` positions is deeply unique at the
    /// call, the returned `Ref` is deeply unique (an accumulator such as
    /// `build_list(n, Nil)` threads its argument into the result).
    pub unique_result_from: BTreeSet<usize>,
}
impl Signature {
    pub fn normal(params: Vec<Val>, result: Val) -> Self {
        Self {
            params,
            result,
            status: Status::NORMAL,
            fbip: false,
            unique_params: BTreeSet::new(),
            unique_result: false,
            unique_result_from: BTreeSet::new(),
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Primitive {
    pub sig: Signature,
    pub allocation: Allocation,
    pub mutates: BTreeSet<usize>,
}
/// Fixed verifier-owned IDs, never supplied by lowering. Append, don't renumber.
pub const ADD_I64: PrimId = PrimId(0);
pub const EQ_I64: PrimId = PrimId(1);
pub const ADD_F64: PrimId = PrimId(2);
pub const ABORT_UNIT: PrimId = PrimId(3);
pub const YIELD_UNIT: PrimId = PrimId(4);
pub const NEW_PROMPT: PrimId = PrimId(5);
pub const ROOT_EVIDENCE: PrimId = PrimId(6);
pub const SUB_I64: PrimId = PrimId(7);
pub const MUL_I64: PrimId = PrimId(8);
pub const LT_I64: PrimId = PrimId(9);
pub const LE_I64: PrimId = PrimId(10);
pub const GT_I64: PrimId = PrimId(11);
pub const GE_I64: PrimId = PrimId(12);
pub const NE_I64: PrimId = PrimId(13);
pub const NEG_I64: PrimId = PrimId(14);
pub const SUB_F64: PrimId = PrimId(15);
pub const MUL_F64: PrimId = PrimId(16);
pub const DIV_F64: PrimId = PrimId(17);
pub const NEG_F64: PrimId = PrimId(18);
pub const EQ_F64: PrimId = PrimId(19);
pub const LT_F64: PrimId = PrimId(20);
pub const NOT_BOOL: PrimId = PrimId(21);
pub const EQ_I32: PrimId = PrimId(22);
pub const NE_F64: PrimId = PrimId(23);
pub const LE_F64: PrimId = PrimId(24);
pub const GT_F64: PrimId = PrimId(25);
pub const GE_F64: PrimId = PrimId(26);
pub const IEEE_EQ_F64: PrimId = PrimId(27);
pub const IEEE_NE_F64: PrimId = PrimId(28);
pub const IEEE_LT_F64: PrimId = PrimId(29);
pub const IEEE_LE_F64: PrimId = PrimId(30);
pub const IEEE_GT_F64: PrimId = PrimId(31);
pub const IEEE_GE_F64: PrimId = PrimId(32);
pub fn primitive(id: PrimId) -> Option<Primitive> {
    let i = Val::copy(Rep::I64);
    let i32v = Val::copy(Rep::I32);
    let f = Val::copy(Rep::F64);
    let b = Val::copy(Rep::Bool);
    let u = Val::copy(Rep::Unit);
    let mut sig = match id {
        ADD_I64 | SUB_I64 | MUL_I64 => Signature::normal(vec![i, i], i),
        NEG_I64 => Signature::normal(vec![i], i),
        EQ_I64 | NE_I64 | LT_I64 | LE_I64 | GT_I64 | GE_I64 => Signature::normal(vec![i, i], b),
        EQ_I32 => Signature::normal(vec![i32v, i32v], b),
        ADD_F64 | SUB_F64 | MUL_F64 | DIV_F64 => Signature::normal(vec![f, f], f),
        NEG_F64 => Signature::normal(vec![f], f),
        EQ_F64 | NE_F64 | LT_F64 | LE_F64 | GT_F64 | GE_F64 | IEEE_EQ_F64 | IEEE_NE_F64
        | IEEE_LT_F64 | IEEE_LE_F64 | IEEE_GT_F64 | IEEE_GE_F64 => Signature::normal(vec![f, f], b),
        NOT_BOOL => Signature::normal(vec![b], b),
        ABORT_UNIT => {
            let mut s = Signature::normal(vec![], u);
            s.status = Status::ABORT;
            s
        }
        YIELD_UNIT => {
            let mut s = Signature::normal(vec![], u);
            s.status = Status::SUSPEND;
            s
        }
        NEW_PROMPT => Signature::normal(vec![], Val::copy(Rep::Prompt)),
        ROOT_EVIDENCE => Signature::normal(vec![], Val::copy(Rep::Evidence)),
        _ => return None,
    };
    let (allocation, fbip) = match id {
        YIELD_UNIT => (Allocation::MayAllocate, false),
        _ => (Allocation::None, true),
    };
    sig.fbip = fbip;
    Some(Primitive {
        sig,
        allocation,
        mutates: BTreeSet::new(),
    })
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandlerDesc {
    pub label: Label,
    /// Each activation's prompt gets a key of its own (`Op::PromptKey`).
    pub scoped_instance: bool,
    pub clauses: Vec<Sym>,
    pub state: Option<Val>,
}
/// Per-`KtCtx` program global: initialized once per context by calling the
/// zero-parameter, normal-status `init` function (in declaration order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalDef {
    pub init: Sym,
    pub val: Val,
}
#[derive(Debug, Clone)]
pub struct Lir {
    pub version: u32,
    pub funcs: BTreeMap<Sym, Fun>,
    pub layouts: Vec<LayoutDef>,
    pub sigs: Vec<Signature>,
    pub handlers: Vec<HandlerDesc>,
    pub externs: BTreeMap<Sym, Sig>,
    /// Per-`KtCtx` globals backed by `kt_ctx_{init,get,set}_global` (never process globals).
    pub globals: Vec<GlobalDef>,
    /// Built-in host effects: when `Term::Perform` on `label` finds no handler
    /// prompt (`kt_prompt_find_ev` returns NULL), operation `op_idx` falls back to
    /// the runtime host call `host_effects[label][op_idx]` (if `Some`).
    pub host_effects: BTreeMap<Label, Vec<Option<RtOp>>>,
    /// Effect labels belonging to `std::Throw` (uncaught `throw` exits 1).
    pub throw_effects: BTreeSet<Label>,
    /// Functions whose body the C emitter writes itself: the prelude's
    /// `list::sort` instances ([`crate::mir::Mir::native_list_sorts`]).
    pub native_list_sorts: BTreeSet<Sym>,
    /// Optional static diagnostic text appended to a trap's category prefix.
    pub trap_messages: BTreeMap<(TrapCode, SpanId), String>,
    /// `@tco` functions (v0.3): every recursive call compiles to a loop.
    pub tco: BTreeSet<Sym>,
    /// rc4 (Fable H2): each function in a direct tail cycle that
    /// `crate::tco::form_tail_loops` merged or trampolined, with the members
    /// of its cycle. A merged member keeps a copy of the others' bodies, so
    /// their calls no longer show the cycle; `@tco` is checked against it.
    pub tail_cycles: BTreeMap<Sym, BTreeSet<Sym>>,
    /// What each shared-library export's C wrapper checks and converts
    /// beyond its signature.
    pub export_abis: BTreeMap<Sym, ExportAbi>,
    /// v1.1: the unit's `std::device` pins and kernel specs (emission bakes
    /// them into static tables; unused when `device.used` is false).
    pub device: crate::device::DeviceUnit,
    /// v1.2: `main`'s effect row includes `Args`, so the entry point refuses
    /// a non-UTF-8 program argument (`E_ARGS_NOT_UTF8`, exit 2) before
    /// `main` runs, as the evaluator does.
    pub entry_reads_args: bool,
    /// v1.2 Wave 3: the program's `extern "C"` functions (the `kt_x_<n>`
    /// thunks `c_emit_v2` emits) and foreign handle types.
    pub ffi: crate::ffi::FfiUnit,
}
/// Expected tensor parameter metadata at a shared-library export boundary
/// (`dtype` is a `KT_DTYPE_*` code; each dim is `>= 0` for a static axis or
/// `-1` for a dynamic axis).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportTensorSpec {
    pub dtype: u16,
    pub dims: Vec<i64>,
}
/// A shared-library export's boundary facts, by user parameter (after any
/// evidence parameter) and for its result.
#[derive(Debug, Clone)]
pub struct ExportAbi {
    pub params: Vec<ExportParamAbi>,
    /// The canonical handle identity of a handle result.
    pub result_handle: ExportHandleSpec,
}
#[derive(Debug, Clone)]
pub struct ExportParamAbi {
    /// The canonical handle identity of a handle parameter.
    pub handle: ExportHandleSpec,
    /// v0.8-rc2b: the expected dtype and dims of a tensor parameter.
    pub tensor: Option<ExportTensorSpec>,
    /// Scalar `F16` / `BF16`: quantize the incoming `float`.
    pub half: Option<crate::tensor::DType>,
    /// `Fin[n]`: range-check the incoming integer.
    pub fin: Option<u64>,
}
/// Canonical Ker handle type identity at a shared-library export boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportHandleSpec {
    pub kind_name: String,
    pub type_tag: u64,
}
impl Default for Lir {
    fn default() -> Self {
        Self {
            version: 1,
            funcs: BTreeMap::new(),
            layouts: vec![],
            sigs: vec![],
            handlers: vec![],
            externs: BTreeMap::new(),
            globals: vec![],
            host_effects: BTreeMap::new(),
            throw_effects: BTreeSet::new(),
            native_list_sorts: BTreeSet::new(),
            trap_messages: BTreeMap::new(),
            tco: BTreeSet::new(),
            tail_cycles: BTreeMap::new(),
            export_abis: BTreeMap::new(),
            device: Default::default(),
            entry_reads_args: false,
            ffi: Default::default(),
        }
    }
}
impl Lir {
    /// The boundary facts of user parameter `i` of export `f`.
    pub fn export_param(&self, f: &Sym, i: usize) -> Option<&ExportParamAbi> {
        self.export_abis.get(f).and_then(|a| a.params.get(i))
    }

    /// The call target of a function named by symbol: an extern if the
    /// program declares one by that name, else a defined function.
    pub fn named_target(&self, f: &Sym) -> Target {
        if self.externs.contains_key(f) {
            Target::Extern(f.clone())
        } else {
            Target::Direct(f.clone())
        }
    }

    /// The (unique) layout registered for a runtime object kind.
    pub fn runtime_layout(&self, obj: RtObj) -> Option<Layout> {
        self.layouts
            .iter()
            .position(|d| d.kind == LayoutKind::Runtime(obj))
            .map(|i| Layout(i as u32))
    }
    /// Find or append the canonical layout for a runtime object kind.
    pub fn ensure_runtime_layout(&mut self, obj: RtObj) -> Layout {
        if let Some(l) = self.runtime_layout(obj) {
            return l;
        }
        self.layouts.push(LayoutDef::runtime(obj));
        Layout((self.layouts.len() - 1) as u32)
    }
    /// The runtime object kind of a `Rep::Ref` value, if it is a runtime object.
    pub fn rt_obj_of(&self, rep: Rep) -> Option<RtObj> {
        match rep {
            Rep::Ref(k) => match self.layouts.get(k.index())?.kind {
                LayoutKind::Runtime(o) => Some(o),
                _ => None,
            },
            _ => None,
        }
    }
}
#[derive(Debug, Clone)]
pub struct Fun {
    pub sig: Sig,
    pub entry: B,
    pub vals: Vec<Val>,
    pub blocks: Vec<Block>,
}
#[derive(Debug, Clone)]
pub struct Block {
    pub params: Vec<V>,
    pub insts: Vec<(Vec<V>, Op, SpanId)>,
    pub end: (Term, SpanId),
    pub cold: bool,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    Direct(Sym),
    Extern(Sym),
    Prim(PrimId),
    /// Uniform indirect closure call: `V` is an (Owned or Borrowed, never consumed)
    /// `Rep::Ref(Runtime(Closure(sig)))`. The callee thunk bound by `MakeClosure`
    /// has signature `(Borrowed Ref(env), sig.params...) -> sig.result`; dispatch
    /// is by the env cell's descriptor id (unknown descriptors trap).
    Closure(V, Sig),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    Const(Literal),
    Pure(PrimId, Vec<V>),
    Pack(Layout, Vec<V>),
    /// Tagged Heap ADT allocation. Empty field list yields a zero-allocation
    /// immortal singleton (`rc = 0`, `tag`); non-empty allocates a fresh cell
    /// and initializes each `(field_index, value)` pair (others zero/NULL).
    AllocTag(Layout, u16, Vec<(u32, V)>),
    Field(V, u32),
    Box(Layout, V),
    Unbox(Layout, V),
    Borrow(V),
    Dup(V),
    Drop(V),
    DropReuse(Layout, V),
    AllocReuse(Layout, V, u16, Vec<(u32, V)>),
    FreeToken(V),
    PushPrompt {
        prompt: V,
        handler: HandlerId,
        outer_evidence: V,
        state: Option<V>,
    },
    PopPrompt(V),
    /// Move handler state out of an occupied prompt slot via `kt_prompt_take`.
    PromptTake(HandlerId, V),
    /// Move updated state back into an empty prompt slot and produce resume value via `kt_prompt_resume`.
    PromptResume {
        handler: HandlerId,
        prompt: V,
        value: V,
        state: Option<V>,
    },
    /// Push a verified pure postlude and owned/copy captures onto `prompt`'s tape via `kt_tape_push`.
    TapePush {
        prompt: V,
        post: Sym,
        caps: Vec<V>,
    },
    /// Iteratively fold `prompt`'s accumulated tape over `value` via `kt_tape_fold`.
    TapeFold {
        prompt: V,
        value: V,
    },
    /// Set pending abort targeting `prompt` with `op_id` and optional owned Ref packet via `kt_abort_set`.
    AbortPrompt {
        prompt: V,
        op_id: u32,
        packet: Option<V>,
    },
    /// Save owned captures for a normal-return, unit finalizer at this
    /// prompt: the function named, defined or extern ([`Lir::named_target`]).
    ArmFinally(V, Sym, Vec<V>),
    /// Run and disarm the top pending finalizer via kt_finalizer_run (containing
    /// inner finalizer traps until outer language finalizers complete).
    RunFinally(V),
    /// Move owned (or copy) values captured by handler `HandlerId`'s resuming
    /// clauses into its freshly pushed prompt; `PopPrompt` releases them. At
    /// most once per prompt, right after its `PushPrompt`.
    StorePromptCaps(HandlerId, V, Vec<V>),
    /// Inside a clause of handler `HandlerId`: read capture `idx` stored on
    /// its prompt (an owned retained reference, or a copy).
    PromptCap(HandlerId, V, u32),
    /// The key (`I64`) of an active prompt whose handler is a
    /// `scoped_instance`: what a `Term::Perform` with a `key` looks up.
    PromptKey(V),
    Mask(V, Label),
    /// `MaskBehind[L, k]` (`k > 0`, Fable rc3 B1): like `Mask`, but the
    /// extra skip applies only to a perform already at least `k` skips deep
    /// at this frame (an `L` from the callee's tail, behind its own `k`).
    MaskBehind(V, Label, u32),
    /// General per-label row coercion `d -> map[d]` (for `d < map.len()`) or
    /// `tail_base + (d - map.len())` (otherwise).
    Reindex(V, Label, Vec<u32>, u32),
    Call(Target, Vec<V>),
    /// Allocate a first-class closure of uniform type `clo` (a `Runtime(Closure(sig))`
    /// layout) whose cell is the user `Heap` layout `env`, initialized field-by-field
    /// from `caps` (like `Pack`). `code` must have signature
    /// `(Borrowed Ref(env), sig.params...) -> sig.result`. An empty `env` yields a
    /// zero-allocation immortal closure.
    MakeClosure {
        clo: Layout,
        env: Layout,
        code: Sym,
        caps: Vec<V>,
    },
    /// Owned (retained) or Copy read of per-`KtCtx` global `idx`.
    GetGlobal(u32),
    /// Replace per-`KtCtx` global `idx`, consuming an owned value.
    SetGlobal(u32, V),
    /// Typed runtime call with verifier-owned ownership spec (`rt_op_spec`).
    /// Produces exactly `spec.results.len()` outputs.
    RtCall(RtOp, Vec<V>),
    /// Allocate a runtime String (`Literal::String`) or Bytes (`Literal::Bytes`)
    /// object from a literal (owned, fresh, unique).
    AllocLit(Literal),
    /// v0.3 (`ctl`/`multi` clause stub): start a yield of operation `op_idx`
    /// to `prompt` (the clause's own prompt parameter), consuming `args`
    /// (`kt_yield_start`). The stub then leaves through `Propagate`: to its
    /// own frame a yield is an abnormal exit like an abort.
    YieldStart {
        prompt: V,
        op_idx: u32,
        args: Vec<V>,
    },
    /// v0.3: hand a handler state (consumed) to the head frame of the next
    /// resumed continuation (`kt_cont_set_resume_state`, `resume(v, s)`).
    ContResumeState(V),
}
pub type Edge = (B, Vec<V>);
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suspend {
    pub edge: Edge,
    pub resume_at: B,
    pub live_across: Vec<V>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TrapCode {
    Bounds,
    Contract,
    Arithmetic,
    Allocation,
    Explicit,
    Conversion,
    Key,
    Hole,
    Io,
    Internal,
    ContractRequires,
    ContractEnsures,
    ContractAssert,
    ContractDecreases,
    ContractInvariant,
    /// A contract check that the prover marked proved fired at runtime
    /// (`--contracts=verify-proved`).
    ProverSoundness,
    Stack,
    /// An operation performed through a handle whose handler is not
    /// running there ([`crate::core_ir::Program::prompt_exited_message`]).
    PromptExited,
}
impl TrapCode {
    /// `(KT_ERR_* constant, stderr category prefix, default detail)`.
    pub const fn c_info(self) -> (&'static str, &'static str, &'static str) {
        match self {
            TrapCode::Bounds => ("KT_ERR_BOUNDS", "bounds", "index out of range"),
            TrapCode::Contract => ("KT_ERR_CONTRACT", "contract assert", "contract violated"),
            TrapCode::Arithmetic => ("KT_ERR_OVERFLOW", "arithmetic", "overflow"),
            TrapCode::Allocation => ("KT_ERR_OOM", "internal", "allocation failed"),
            TrapCode::Explicit => ("KT_ERR_EXPLICIT", "internal", "explicit trap"),
            TrapCode::Conversion => ("KT_ERR_CONVERSION", "conversion", "invalid conversion"),
            TrapCode::Key => ("KT_ERR_KEY", "key", "missing key"),
            TrapCode::Hole => ("KT_ERR_EXPLICIT", "hole", "reached a typed hole"),
            TrapCode::Io => ("KT_ERR_IO", "io", "I/O failure"),
            TrapCode::Internal => ("KT_ERR_INVALID", "internal", "unreachable"),
            TrapCode::ContractRequires => ("KT_ERR_CONTRACT", "contract requires", "precondition failed"),
            TrapCode::ContractEnsures => ("KT_ERR_CONTRACT", "contract ensures", "postcondition failed"),
            TrapCode::ContractAssert => ("KT_ERR_CONTRACT", "contract assert", "assertion failed"),
            TrapCode::ContractDecreases => ("KT_ERR_CONTRACT", "contract decreases", "measure did not decrease"),
            TrapCode::ContractInvariant => ("KT_ERR_CONTRACT", "contract invariant", "invariant failed"),
            TrapCode::ProverSoundness => (
                "KT_ERR_CONTRACT",
                "E_PROVER_SOUNDNESS_BUG",
                "a contract proved by the prover failed at runtime",
            ),
            TrapCode::Stack => ("KT_ERR_STACK", "stack overflow", "recursion too deep (native stack limit)"),
            TrapCode::PromptExited => ("KT_ERR_CONT_EXPIRED", "continuation", "an operation was performed through a handle whose handler is no longer running"),
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Term {
    Jump(Edge),
    Branch(V, Edge, Edge),
    Switch(V, Vec<(u64, Edge)>, Edge),
    Invoke {
        callee: Target,
        args: Vec<V>,
        ok: Edge,
        abort: Edge,
        suspend: Option<Suspend>,
    },
    /// Direct evidence-passing effect perform (`kt_prompt_find_ev` + clause call).
    /// A `scoped_instance` label needs the `key` of the activation it means,
    /// and traps when that activation is gone.
    Perform {
        evidence: V,
        label: Label,
        key: Option<V>,
        op_idx: u32,
        args: Vec<V>,
        result: Val,
        ok: Edge,
        abort: Edge,
    },
    /// Runtime comparison of BOTH target and generation. The match edge clears
    /// K_ABORT and receives (op_id: I32, packet: Owned Erased) implicitly.
    ClaimAbort {
        prompt: V,
        matched: Edge,
        unmatched: Edge,
    },
    /// Runtime descriptor equality test; only the match edge earns evidence.
    GuardDescriptor {
        value: V,
        layout: Layout,
        matched: Edge,
        unmatched: Edge,
    },
    TailCall(Target, Vec<V>),
    Return(V),
    Propagate,
    Trap(TrapCode, SpanId),
    /// v0.3 general continuations: the abort block of a handler whose
    /// clauses capture their continuation. On a yield aimed at `prompt`
    /// (which the emitter has already suspended into the continuation's head
    /// frame, jumping here from the yield site), claims it as a detached
    /// continuation and enters arm `(op_idx, multi, edge)`, whose block
    /// receives implicitly `(op args..., k: Owned Ref(Closure)[, state])`;
    /// `prompt` (and its finalizer) are no longer active there. Otherwise
    /// (an abort) takes `unmatched` with `prompt` still active.
    ClaimYield {
        prompt: V,
        arms: Vec<(u32, bool, Edge)>,
        unmatched: Edge,
    },
    /// v0.3: end a `Yield` handler clause that claimed detached continuation
    /// `k`, unwinding `k` under evidence `ev` (`kt_cont_clause_end_v`).
    /// On normal clause exit (`answer = Some(av)`), `av` is consumed; on abort
    /// exit (`answer = None`), status is `K_ABORT`. If an inner handler in `k`
    /// catches a `finally` abort and runs to completion, its recovered value
    /// replaces `answer` (or supersedes the abort) and branches to `ok` (1
    /// implicit param of type `result`). If inner recovery yields to an outer
    /// live prompt, this terminator suspends like `Invoke` and resumes into
    /// `ok` or `abort`. Otherwise an abort in flight branches to `abort`.
    ContClauseEnd {
        k: V,
        ev: V,
        answer: Option<V>,
        result: Val,
        ok: Edge,
        abort: Edge,
    },
}
impl fmt::Display for Lir {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "LIR v{}", self.version)?;
        for (i, l) in self.layouts.iter().enumerate() {
            writeln!(f, "layout {i}: {l:?}")?;
        }
        for (i, s) in self.sigs.iter().enumerate() {
            writeln!(f, "sig {i}: {s:?}")?;
        }
        for (s, id) in &self.externs {
            writeln!(f, "extern {s:?}: {id:?}")?;
        }
        for (s, fun) in &self.funcs {
            writeln!(f, "fun {s:?} {:?} entry {:?}", fun.sig, fun.entry)?;
            for (i, v) in fun.vals.iter().enumerate() {
                writeln!(f, "  v{i}: {v:?}")?;
            }
            for (i, b) in fun.blocks.iter().enumerate() {
                writeln!(
                    f,
                    "  b{i}({:?}){}:",
                    b.params,
                    if b.cold { " cold" } else { "" }
                )?;
                for (out, op, span) in &b.insts {
                    writeln!(f, "    {out:?} = {op:?} @ {span:?}")?;
                }
                writeln!(f, "    {:?} @ {:?}", b.end.0, b.end.1)?;
            }
        }
        Ok(())
    }
}

// ============================================================================
// Typed runtime calls (`Op::RtCall`): one verifier-owned spec table covering the
// `runtime_v2.h` API surface. Every entry fixes parameter ownership (Copy /
// Owned = consumed / Borrowed), result ownership, whether the call may allocate
// (rejected under `@fbip(0)`), whether it may trap, which operands must be
// provably unique, and the C11 call template used by `c_emit_v2`.
// ============================================================================

/// Fixed-width scalar kinds for `RtOp::Num` / `RtOp::Cmp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScalarKind {
    I8,
    I16,
    I32,
    U8,
    U16,
    U32,
    U64,
    F32,
    Char,
}
impl ScalarKind {
    pub const fn rep(self) -> Rep {
        match self {
            ScalarKind::I8 => Rep::I8,
            ScalarKind::I16 => Rep::I16,
            ScalarKind::I32 => Rep::I32,
            ScalarKind::U8 => Rep::U8,
            ScalarKind::U16 => Rep::U16,
            ScalarKind::U32 => Rep::U32,
            ScalarKind::U64 => Rep::U64,
            ScalarKind::F32 => Rep::F32,
            ScalarKind::Char => Rep::Char,
        }
    }
    /// Runtime helper family name (`kt_<name>_add`, ...).
    pub const fn rt_name(self) -> &'static str {
        match self {
            ScalarKind::I8 => "i8",
            ScalarKind::I16 => "i16",
            ScalarKind::I32 => "i32",
            ScalarKind::U8 => "u8",
            ScalarKind::U16 => "u16",
            ScalarKind::U32 => "u32",
            ScalarKind::U64 => "u64",
            ScalarKind::F32 => "f32",
            ScalarKind::Char => "char",
        }
    }
    pub const fn is_fixed_int(self) -> bool {
        !matches!(self, ScalarKind::F32 | ScalarKind::Char)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NumOp {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    WrappingAdd,
    WrappingSub,
    WrappingMul,
    SaturatingAdd,
    SaturatingSub,
    SaturatingMul,
    /// Results `(ok: Bool, value)`; value is 0 when `ok` is false.
    CheckedAdd,
    CheckedSub,
    CheckedMul,
    FromI64,
    FromF64,
    ToI64,
    ToF64,
    /// `U64` only: reinterpret the 64 bits as `I64` (boxing into a `KtValue`
    /// keeps values `>= 2^63` intact; typed code reads them back unsigned).
    BitsToI64,
    /// `U64` only: the inverse of `BitsToI64`.
    BitsFromI64,
    Sqrt,
    Exp,
    Log,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}
impl CmpOp {
    pub const fn c_op(self) -> &'static str {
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
/// Built-in `KtOrd` evidence kinds (runtime-native compare + SipHash).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyKind {
    Int,
    Float,
    String,
    Bytes,
}
/// `KtValue` tag of dict keys/values (`KT_UNIT` / `KT_INT` / `KT_FLOAT` / `KT_REF`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ValTag {
    Unit,
    Int,
    Float,
    Ref,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RtOp {
    // ---- i64 / f64 numerics -------------------------------------------------
    I64Add,
    I64Sub,
    I64Mul,
    I64Neg,
    I64Quot,
    I64Rem,
    I64FloorMod,
    I64Shl,
    I64Shr,
    I64WrappingAdd,
    I64WrappingSub,
    I64WrappingMul,
    I64Xor,
    I64And,
    I64Or,
    I64Not,
    I64CheckedAdd,
    I64CheckedSub,
    I64CheckedMul,
    I64SaturatingAdd,
    I64SaturatingSub,
    I64SaturatingMul,
    I64ToF64,
    F64ToI64,
    F64Sqrt,
    F64Exp,
    F64Log,
    F64Pow,
    F64Floor,
    F64Ceil,
    F64Abs,
    F64Approx,
    /// Erased-value (`KtValue`) conversions: scalars box without allocating;
    /// `ValTo*` borrow the value and trap (`conversion`) on a tag mismatch.
    /// References box/unbox with `Op::Box` / `GuardDescriptor` + `Op::Unbox`.
    ValOfI64,
    ValOfF64,
    ValOfUnit,
    ValToI64,
    ValToF64,
    /// Identity on an owned erased value. Mir uses it to unbox: lowering
    /// adapts the result to the expression's type (descriptor-checked).
    ValCast,
    /// Fixed-width scalar arithmetic / conversion.
    Num(NumOp, ScalarKind),
    /// Fixed-width comparison (F32 uses the Law Zero total order).
    Cmp(CmpOp, ScalarKind),
    // ---- Arrays (KtStorage) -------------------------------------------------
    ArrayNewF64,
    ArrayNewI64,
    ArrayNewVal,
    ArrayLenF64,
    ArrayLenI64,
    ArrayLenVal,
    ArrayGetF64,
    ArrayGetI64,
    ArrayGetVal,
    ArraySetF64,
    ArraySetI64,
    ArraySetVal,
    ArrayPushF64,
    ArrayPushI64,
    ArrayPushVal,
    /// v0.6 `sort` / `array::sort` over `Array[Int]`: stable numeric sort
    /// (`kt_v6_array_sort`), in place when the array is unique.
    ArraySortI64,
    /// The same over `Array[Float]`, by the Law Zero total order.
    ArraySortF64,
    ArrayConcatF64,
    ArrayConcatI64,
    ArrayConcatVal,
    ArrayRange,
    ArraySumI64,
    ArraySumF64,
    ArrayDotF64,
    ArrayScaleF64,
    /// Consumes an array of values; result is provably (shallowly) unique.
    ArrayEnsureUniqueVal,
    /// `(unique arr, idx) -> (unique arr, owned elem)`: moves slot out, leaves unit.
    ArrayTakeSlotVal,
    // ---- Strings & Bytes ----------------------------------------------------
    StrConcat,
    StrByteLen,
    StrCharLen,
    StrSlice,
    StrChars,
    StrStartsWith,
    StrEndsWith,
    StrContains,
    StrTrim,
    /// `prim::codepoint_str`: the UTF-8 string of one scalar value (`""`
    /// when the Int is not a Unicode scalar value).
    StrFromCodepoint,
    /// v0.6 `prim::panic(msg)`: traps (`panic: msg`).
    Panic,
    /// `prim::bounds_trap(msg)`: traps (`bounds: msg`).
    BoundsTrap,
    /// v0.6 `std::shared`: an RCU cell (`rt_rcu`) by handle; values are
    /// copied in (borrowed) and out (owned).
    TaskScope,
    SharedNew,
    SharedRead,
    SharedSwap,
    /// v0.6 `prim::isolate_run(f)` (`f` a zero-argument closure as a
    /// value): results `(ok: Bool, value: Val, category: String,
    /// message: String)` from `kt_isolate_run`.
    IsolateRun,
    /// v0.6 `par_map(xs, f)` through `kt_par_map`: input array kind and
    /// result array kind (0 = `I64`, 1 = `F64`, 2 = `Val`); `f` (a
    /// one-argument closure as a value) is called on pool workers. The flag:
    /// a result may hold a closure or continuation, so it is checked for
    /// `Send` also when the map runs sequentially.
    ParMap(u8, u8, bool),
    /// v0.6 host `Net` (blocking TCP, matching `NetTable` in src/host.rs):
    /// the fallible ones result `(status: I32, value, error message, error
    /// path)` with the `KT_IO_*` status codes; handles are process-wide.
    NetListen,
    NetConnect,
    NetAccept,
    NetRead,
    NetWrite,
    NetPort,
    NetClose,
    /// v0.6 host `std::process` `Process.spawn` (`kt_host_process_spawn`):
    /// params `(program, args, env pairs, clear_env, has_cwd, cwd, stdin,
    /// timeout_ms)`, results `(ran: Bool, status: I64, stdout, stderr,
    /// code, message)`.
    ProcessSpawn,
    /// v1.2 host `Net.net_dial(host, port, public_only)` (`kt_net_dial_connect`
    /// in runtime/rt_net.c, the invariants of `net_dial_addrs` in
    /// src/host.rs): results as `NetConnect`.
    NetDial,
    /// v1.2 `Net.net_read_bytes(conn, max)`: results `(status, Bytes, error
    /// message, error path)`.
    NetReadBytes,
    /// v1.2 `Net.net_write_bytes(conn, data)`: results as `NetWrite`.
    NetWriteBytes,
    /// v1.2 host `Args.args()`: the program arguments the context holds.
    HostArgs,
    /// v1.2 host `Env.env_var(name)` (`kt_host_env_var`): results `(status,
    /// present: Bool, value, error message, error path)`.
    HostEnvVar,
    /// v1.2 `ker.caps` scope checks of the synthetic `CapsScope` effect
    /// (src/pkg/scope.rs): `scope_env(chain, name)` and `scope_dial(chain,
    /// host)` give the argument or a denial marker; `scope_spawn(chain)`
    /// leaves the environment allowlist for the next spawn.
    CapsScopeEnv,
    CapsScopeDial,
    CapsScopeSpawn,
    /// Wave 6A (DB-1) dynamic scope (src/pkg/scope.rs): `scope_enter(pkgs)`
    /// pushes packages on the context's stack of active scopes and gives a
    /// token that names that entry, `scope_leave(token)` pops the entry and
    /// what is above it, `scope_path(table, mode, path)` probes `path` for
    /// each active package the table restricts, `scope_view(table)` gives
    /// their chain-spec entries.
    CapsScopeEnter,
    CapsScopeLeave,
    CapsScopePath,
    CapsScopeView,
    CapsScopeProbe,
    StrSplit,
    StrJoin,
    StrCmp,
    StrEq,
    BytesLen,
    /// v1.2 `prim::bytes_from_array` (an `Array[Int]` of byte values, each
    /// reduced mod 256), `bytes_to_array`, `bytes_from_str` (UTF-8),
    /// `bytes_is_utf8` and `bytes_to_str`.
    /// `show` of a `Bytes` value: `b"..."` with `\xHH` escapes (as the evaluator).
    ShowBytes,
    /// Byte-wise three-way comparison and equality of two `Bytes` values.
    BytesCmp,
    BytesEq,
    BytesFromArray,
    BytesToArray,
    BytesGet,
    BytesSlice,
    BytesFromStr,
    BytesIsUtf8,
    BytesToStr,
    /// Results `(ok: Bool, value: I64)`.
    ParseInt,
    /// Results `(ok: Bool, value: F64)`.
    ParseFloat,
    ShowInt,
    ShowU64,
    ShowFloat,
    ShowF32,
    ShowChar,
    ShowStr,
    FormatSpecI64,
    FormatSpecU64,
    FormatSpecF64,
    FormatSpecStr,
    FormatSpecBool,
    // ---- Dict / SortedDict / Set --------------------------------------------
    OrdNew(KeyKind),
    DictNew(ValTag, ValTag),
    DictPut,
    DictRemove,
    /// Results `(found: Bool, owned value)`; value is unit when not found.
    DictGet,
    DictSize,
    DictEq,
    DictCmp,
    DictSameBindings,
    DictKeys,
    DictValues,
    SortedNew,
    SortedPut,
    SortedRemove,
    /// Results `(found: Bool, owned value)`.
    SortedGet,
    SortedSize,
    /// Results `(found: Bool, owned key, owned value)`.
    SortedMin,
    SortedMax,
    SortedEq,
    SortedCmp,
    SortedKeys,
    SortedValues,
    /// Keys in `[lo, hi)` as an array of values.
    SortedRangeKeys,
    SetNew,
    SetInsert,
    SetRemove,
    SetContains,
    SetSize,
    SetToArray,
    SetEq,
    SetCmp,
    /// Results `(found: Bool, owned element, unit)`.
    SetMin,
    SetMax,
    /// Elements in `[lo, hi)` as an array of values.
    SetRangeKeys,
    // ---- Host effects & confined directories --------------------------------
    HostPrint,
    HostPrintln,
    HostEprint,
    HostEprintln,
    HostReadLine,
    HostNowMs,
    HostRandUniform,
    HostRandInt,
    HostBenchResetStats,
    HostBenchReportStats,
    HostDebugTrace,
    /// Results `(status: I32, owned content, owned err)` (unused side is empty).
    HostReadFile,
    /// Results `(status: I32, owned err)`.
    HostWriteFile,
    /// Results `(status: I32, owned dir (NULL handle on failure), owned err)`.
    DirOpen {
        writable: bool,
    },
    DirClose,
    DirReadText,
    DirReadBytes,
    DirReadRange,
    DirWriteText,
    DirWriteBytes,
    DirList,
    /// Results `(status: I32, exists: Bool, owned err)`.
    DirExists,
    DirCreateDir,
    DirRemoveFile,
    DirRemoveDir,
    DirRename,
    /// v0.8 tensor primitives (`tensor_spec`).
    Tensor(TRt),
    /// v1.1 `std::device` primitives (`device_spec`), through the generated
    /// `kt_c11_dev_*` wrappers over `rt_device.h`.
    Device(DevRt),
    /// v1.2 Wave 3 foreign-function support (`ffi_spec`, `rt_ffi.h`).
    Ffi(FfiRt),
}
/// v1.2 Wave 3 foreign-function primitives. The extern calls themselves are
/// `Target::Extern` calls of the generated `kt_x_<n>` thunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FfiRt {
    /// `(capacity) -> Bytes`: a zeroed `out` buffer (traps on a negative
    /// capacity).
    OutAlloc,
    /// `(handle) -> Bool`: the handle wraps a NULL pointer (`Option` result).
    IsNull,
    /// `ffi::close(handle)`: drop the C object now (idempotent).
    Close,
}
/// v1.1 `std::device` primitives. Each status-returning one gives `0` or a
/// `DeviceError` tag (1..6) and leaves its result in a take slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DevRt {
    /// `(name) -> status`; the session handle via `TakeHandle`.
    Open,
    /// `(session) -> ()`.
    Close,
    TakeHandle,
    TakeErr,
    TakeTensor,
    TakeOutputs,
    /// `(session, host tensor) -> status`; the device tensor via `TakeDev`.
    Upload,
    /// `() -> device tensor`: the box the last upload produced.
    TakeDev,
    /// `(session, device tensor) -> status`; the tensor via `TakeTensor`.
    Download,
    Sync,
    Info,
    /// `(session, kernel spec index) -> status`; the program via `TakeHandle`.
    Compile,
    /// `(session, program, input device tensors) -> status`; outputs via
    /// `TakeOutputs`. An input whose box is uniquely referenced is handed
    /// to the run (which may donate its buffer); any other is borrowed.
    Run,
    /// `runtime_stats::report(label)` in a program that uses a device: the
    /// host statistics line, then the device's.
    ReportStats,
}
impl RtOp {
    /// Observable host / filesystem interaction (never pure, never reordered).
    pub fn is_effectful(self) -> bool {
        use RtOp::*;
        matches!(
            self,
            HostPrint
                | HostPrintln
                | HostEprint
                | HostEprintln
                | HostReadLine
                | HostNowMs
                | HostRandUniform
                | HostRandInt
                | HostBenchResetStats
                | HostBenchReportStats
                | HostDebugTrace
                | HostReadFile
                | HostWriteFile
                | DirOpen { .. }
                | DirClose
                | DirReadText
                | DirReadBytes
                | DirReadRange
                | DirWriteText
                | DirWriteBytes
                | DirList
                | DirExists
                | DirCreateDir
                | DirRemoveFile
                | DirRemoveDir
                | DirRename
                | Device(_)
                | Ffi(_)
                | NetDial
                | NetReadBytes
                | NetWriteBytes
                | HostArgs
                | HostEnvVar
                | CapsScopeEnv
                | CapsScopeDial
                | CapsScopeSpawn
                | CapsScopeEnter
                | CapsScopeLeave
                | CapsScopePath
                | CapsScopeView
                | CapsScopeProbe
        )
    }
}

/// Ownership/effect table and C template of each device primitive.
pub fn device_spec(op: DevRt) -> RtSpec {
    use Mode::{Borrowed as Bw, Copy as Cp, Owned as Ow};
    let i = (RtTy::I64, Cp);
    let u = (RtTy::Unit, Cp);
    let s_b = (RtTy::Obj(RtObj::String), Bw);
    let s_o = (RtTy::Obj(RtObj::String), Ow);
    let t_b = (RtTy::Obj(RtObj::Tensor), Bw);
    let t_o = (RtTy::Obj(RtObj::Tensor), Ow);
    let d_b = (RtTy::Obj(RtObj::DevBox), Bw);
    let d_o = (RtTy::Obj(RtObj::DevBox), Ow);
    let av_b = (RtTy::Obj(RtObj::ArrayVal), Bw);
    let av_o = (RtTy::Obj(RtObj::ArrayVal), Ow);
    let sp = |p: Vec<(RtTy, Mode)>, r: (RtTy, Mode), c: &str| rt_spec(p, vec![r], true, true, c);
    match op {
        DevRt::Open => sp(vec![s_b], i, "kt_c11_dev_open($c, $0)"),
        DevRt::Close => sp(vec![i], u, "kt_c11_dev_close($c, $0)"),
        DevRt::TakeHandle => sp(vec![], i, "kt_c11_dev_take_handle($c)"),
        DevRt::TakeErr => sp(vec![], s_o, "kt_c11_dev_take_err($c)"),
        DevRt::TakeTensor => sp(vec![], t_o, "kt_c11_dev_take_tensor($c)"),
        DevRt::TakeOutputs => sp(vec![], av_o, "kt_c11_dev_take_outputs($c)"),
        DevRt::Upload => sp(vec![i, t_b], i, "kt_c11_dev_upload($c, $0, $1)"),
        DevRt::TakeDev => sp(vec![], d_o, "kt_c11_dev_take_dev($c)"),
        DevRt::Download => sp(vec![i, d_b], i, "kt_c11_dev_download($c, $0, $1)"),
        DevRt::Sync => sp(vec![i], i, "kt_c11_dev_sync($c, $0)"),
        DevRt::Info => sp(vec![i], s_o, "kt_c11_dev_info($c, $0)"),
        DevRt::Compile => sp(vec![i, i], i, "kt_c11_dev_compile($c, $0, $1)"),
        DevRt::Run => sp(vec![i, i, av_b], i, "kt_c11_dev_run($c, $0, $1, $2)"),
        DevRt::ReportStats => rt_spec(vec![s_b], vec![u], false, false, "kt_c11_dev_report_stats($c, $0)"),
    }
}
/// Ownership/effect table and C template of each foreign-function primitive.
pub fn ffi_spec(op: FfiRt) -> RtSpec {
    use Mode::{Borrowed as Bw, Copy as Cp, Owned as Ow};
    let h_b = (RtTy::Obj(RtObj::Foreign), Bw);
    match op {
        FfiRt::OutAlloc => rt_spec(vec![(RtTy::I64, Cp)], vec![(RtTy::Obj(RtObj::Bytes), Ow)], true, true, "kt_ffi_out_alloc($c, $0)"),
        FfiRt::IsNull => rt_spec(vec![h_b], vec![(RtTy::Bool, Cp)], false, false, "kt_ffi_is_null($0)"),
        FfiRt::Close => rt_spec(vec![h_b], vec![(RtTy::Unit, Cp)], true, true, "(kt_ffi_close($c, $0), (uint8_t)0)"),
    }
}
/// Abstract runtime-call operand type, resolved against a `Lir` by `rt_op_sig`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RtTy {
    Unit,
    Bool,
    I64,
    I32,
    F64,
    Scalar(ScalarKind),
    /// Runtime object reference (never `RtObj::Closure`).
    Obj(RtObj),
    /// Erased `KtValue`.
    Val,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RtSpec {
    pub params: Vec<(RtTy, Mode)>,
    pub results: Vec<(RtTy, Mode)>,
    pub may_allocate: bool,
    pub may_trap: bool,
    /// Operands that must be provably (shallowly) unique owners.
    pub unique_params: Vec<usize>,
    /// Results that are provably (shallowly) unique owners.
    pub unique_results: Vec<usize>,
    /// C11 expression template for single-result calls (`$c` = context, `$N` =
    /// typed operand, `$rN` = raw `KtHeader*` operand). Empty for multi-result
    /// calls, which `c_emit_v2` emits as dedicated statement blocks.
    pub c: String,
}
fn rt_spec(
    params: Vec<(RtTy, Mode)>,
    results: Vec<(RtTy, Mode)>,
    may_allocate: bool,
    may_trap: bool,
    c: &str,
) -> RtSpec {
    RtSpec {
        params,
        results,
        may_allocate,
        may_trap,
        unique_params: vec![],
        unique_results: vec![],
        c: c.to_string(),
    }
}
/// Verifier-owned ownership/effect table for every `RtOp` (None = ill-formed op).
pub fn rt_op_spec(op: RtOp) -> Option<RtSpec> {
    use Mode::{Borrowed as Bw, Copy as Cp, Owned as Ow};
    use RtObj as O;
    use RtTy as T;
    let c = |t: RtTy| (t, Cp);
    let o = |t: RtTy| (t, Ow);
    let b = |t: RtTy| (t, Bw);
    let (i, f, bl, u, i32t) = (c(T::I64), c(T::F64), c(T::Bool), c(T::Unit), c(T::I32));
    let s_b = b(T::Obj(O::String));
    let s_o = o(T::Obj(O::String));
    let arr = |k: RtObj, m: Mode| (T::Obj(k), m);
    let val_o = o(T::Val);
    let val_b = b(T::Val);
    let dir_b = b(T::Obj(O::Dir));
    let io_err = s_o;
    Some(match op {
        RtOp::I64Add => rt_spec(vec![i, i], vec![i], false, true, "kt_i64_add($c, $0, $1)"),
        RtOp::I64Sub => rt_spec(vec![i, i], vec![i], false, true, "kt_i64_sub($c, $0, $1)"),
        RtOp::I64Mul => rt_spec(vec![i, i], vec![i], false, true, "kt_i64_mul($c, $0, $1)"),
        RtOp::I64Neg => rt_spec(vec![i], vec![i], false, true, "kt_i64_neg($c, $0)"),
        RtOp::I64Quot => rt_spec(vec![i, i], vec![i], false, true, "kt_i64_quot($c, $0, $1)"),
        RtOp::I64Rem => rt_spec(vec![i, i], vec![i], false, true, "kt_i64_rem($c, $0, $1)"),
        RtOp::I64FloorMod => rt_spec(vec![i, i], vec![i], false, true, "kt_i64_floor_mod($c, $0, $1)"),
        RtOp::I64Shl => rt_spec(vec![i, i], vec![i], false, true, "kt_i64_shl($c, $0, $1)"),
        RtOp::I64Shr => rt_spec(vec![i, i], vec![i], false, true, "kt_i64_shr($c, $0, $1)"),
        RtOp::I64WrappingAdd => rt_spec(vec![i, i], vec![i], false, false, "kt_i64_wrapping_add($0, $1)"),
        RtOp::I64WrappingSub => rt_spec(vec![i, i], vec![i], false, false, "kt_i64_wrapping_sub($0, $1)"),
        RtOp::I64WrappingMul => rt_spec(vec![i, i], vec![i], false, false, "kt_i64_wrapping_mul($0, $1)"),
        RtOp::I64Xor => rt_spec(vec![i, i], vec![i], false, false, "(($0) ^ ($1))"),
        RtOp::I64And => rt_spec(vec![i, i], vec![i], false, false, "(($0) & ($1))"),
        RtOp::I64Or => rt_spec(vec![i, i], vec![i], false, false, "(($0) | ($1))"),
        RtOp::I64Not => rt_spec(vec![i], vec![i], false, false, "(~($0))"),
        RtOp::I64CheckedAdd | RtOp::I64CheckedSub | RtOp::I64CheckedMul => {
            rt_spec(vec![i, i], vec![bl, i], false, false, "")
        }
        RtOp::I64SaturatingAdd => rt_spec(vec![i, i], vec![i], false, false, "kt_i64_saturating_add($0, $1)"),
        RtOp::I64SaturatingSub => rt_spec(vec![i, i], vec![i], false, false, "kt_i64_saturating_sub($0, $1)"),
        RtOp::I64SaturatingMul => rt_spec(vec![i, i], vec![i], false, false, "kt_i64_saturating_mul($0, $1)"),
        RtOp::I64ToF64 => rt_spec(vec![i], vec![f], false, false, "((double)($0))"),
        RtOp::F64ToI64 => rt_spec(vec![f], vec![i], false, true, "kt_f64_to_i64($c, $0)"),
        RtOp::F64Sqrt => rt_spec(vec![f], vec![f], false, false, "sqrt($0)"),
        RtOp::F64Exp => rt_spec(vec![f], vec![f], false, false, "exp($0)"),
        RtOp::F64Log => rt_spec(vec![f], vec![f], false, false, "log($0)"),
        RtOp::F64Pow => rt_spec(vec![f, f], vec![f], false, false, "pow($0, $1)"),
        RtOp::F64Floor => rt_spec(vec![f], vec![f], false, false, "floor($0)"),
        RtOp::F64Ceil => rt_spec(vec![f], vec![f], false, false, "ceil($0)"),
        RtOp::F64Abs => rt_spec(vec![f], vec![f], false, false, "fabs($0)"),
        RtOp::F64Approx => rt_spec(vec![f, f, f], vec![bl], false, false, "kt_f64_approx($0, $1, $2)"),
        RtOp::ValOfI64 => rt_spec(vec![i], vec![val_o], false, false, "kt_int($0)"),
        RtOp::ValOfF64 => rt_spec(vec![f], vec![val_o], false, false, "kt_float($0)"),
        RtOp::ValOfUnit => rt_spec(vec![], vec![val_o], false, false, "kt_unit()"),
        RtOp::ValToI64 => rt_spec(vec![val_b], vec![i], false, true, "kt_val_as_i64($c, $0)"),
        RtOp::ValToF64 => rt_spec(vec![val_b], vec![f], false, true, "kt_val_as_f64($c, $0)"),
        RtOp::ValCast => rt_spec(vec![val_o], vec![val_o], false, false, "$0"),
        RtOp::Num(nop, k) => return num_spec(nop, k),
        RtOp::Tensor(t) => tensor_spec(t),
        RtOp::Device(d) => device_spec(d),
        RtOp::Ffi(k) => ffi_spec(k),
        RtOp::Cmp(cop, k) => {
            let s = c(T::Scalar(k));
            let tmpl = if k == ScalarKind::F32 {
                format!(
                    "(kt_float_order((double)($0)) {} kt_float_order((double)($1)))",
                    cop.c_op()
                )
            } else {
                format!("(($0) {} ($1))", cop.c_op())
            };
            rt_spec(vec![s, s], vec![bl], false, false, &tmpl)
        }
        RtOp::ArrayNewF64 => rt_spec(vec![], vec![arr(O::ArrayF64, Ow)], true, true, "kt_array_new_f64($c, NULL, 0U)"),
        RtOp::ArrayNewI64 => rt_spec(vec![], vec![arr(O::ArrayI64, Ow)], true, true, "kt_array_new_i64($c, NULL, 0U)"),
        RtOp::ArrayNewVal => rt_spec(vec![], vec![arr(O::ArrayVal, Ow)], true, true, "kt_array_new_val($c, NULL, 0U)"),
        RtOp::ArrayLenF64 => rt_spec(vec![arr(O::ArrayF64, Bw)], vec![i], false, false, "(int64_t)kt_array_len($0)"),
        RtOp::ArrayLenI64 => rt_spec(vec![arr(O::ArrayI64, Bw)], vec![i], false, false, "(int64_t)kt_array_len($0)"),
        RtOp::ArrayLenVal => rt_spec(vec![arr(O::ArrayVal, Bw)], vec![i], false, false, "(int64_t)kt_array_len($0)"),
        RtOp::ArrayGetF64 => rt_spec(vec![arr(O::ArrayF64, Bw), i], vec![f], false, true, "kt_array_get_f64($c, $0, $1)"),
        RtOp::ArrayGetI64 => rt_spec(vec![arr(O::ArrayI64, Bw), i], vec![i], false, true, "kt_array_get_i64($c, $0, $1)"),
        RtOp::ArrayGetVal => rt_spec(vec![arr(O::ArrayVal, Bw), i], vec![val_o], false, true, "kt_array_get_val($c, $0, $1)"),
        RtOp::ArraySetF64 => rt_spec(vec![arr(O::ArrayF64, Ow), i, f], vec![arr(O::ArrayF64, Ow)], true, true, "kt_array_set_f64($c, $0, $1, $2)"),
        RtOp::ArraySetI64 => rt_spec(vec![arr(O::ArrayI64, Ow), i, i], vec![arr(O::ArrayI64, Ow)], true, true, "kt_array_set_i64($c, $0, $1, $2)"),
        RtOp::ArraySetVal => rt_spec(vec![arr(O::ArrayVal, Ow), i, val_o], vec![arr(O::ArrayVal, Ow)], true, true, "kt_array_set_val($c, $0, $1, $2)"),
        RtOp::ArrayPushF64 => rt_spec(vec![arr(O::ArrayF64, Ow), f], vec![arr(O::ArrayF64, Ow)], true, true, "kt_array_push_f64($c, $0, $1)"),
        RtOp::ArrayPushI64 => rt_spec(vec![arr(O::ArrayI64, Ow), i], vec![arr(O::ArrayI64, Ow)], true, true, "kt_array_push_i64($c, $0, $1)"),
        RtOp::ArraySortI64 => rt_spec(vec![arr(O::ArrayI64, Ow)], vec![arr(O::ArrayI64, Ow)], true, true, "kt_v6_array_sort($c, $0, NULL)"),
        RtOp::ArraySortF64 => rt_spec(vec![arr(O::ArrayF64, Ow)], vec![arr(O::ArrayF64, Ow)], true, true, "kt_v6_array_sort($c, $0, NULL)"),
        RtOp::ArrayPushVal => rt_spec(vec![arr(O::ArrayVal, Ow), val_o], vec![arr(O::ArrayVal, Ow)], true, true, "kt_array_push_val($c, $0, $1)"),
        RtOp::ArrayConcatF64 => rt_spec(vec![arr(O::ArrayF64, Ow), arr(O::ArrayF64, Bw)], vec![arr(O::ArrayF64, Ow)], true, true, "kt_array_concat_f64($c, $0, $1)"),
        RtOp::ArrayConcatI64 => rt_spec(vec![arr(O::ArrayI64, Ow), arr(O::ArrayI64, Bw)], vec![arr(O::ArrayI64, Ow)], true, true, "kt_array_concat_i64($c, $0, $1)"),
        RtOp::ArrayConcatVal => rt_spec(vec![arr(O::ArrayVal, Ow), arr(O::ArrayVal, Bw)], vec![arr(O::ArrayVal, Ow)], true, true, "kt_array_concat_val($c, $0, $1)"),
        RtOp::ArrayRange => rt_spec(vec![i, i], vec![arr(O::ArrayI64, Ow)], true, true, "kt_array_range($c, $0, $1)"),
        RtOp::ArraySumI64 => rt_spec(vec![arr(O::ArrayI64, Bw)], vec![i], false, true, "kt_array_sum_i64($c, $0)"),
        RtOp::ArraySumF64 => rt_spec(vec![arr(O::ArrayF64, Bw)], vec![f], false, false, "kt_array_sum_f64($0)"),
        RtOp::ArrayDotF64 => rt_spec(vec![arr(O::ArrayF64, Bw), arr(O::ArrayF64, Bw)], vec![f], false, true, "kt_array_dot_f64($c, $0, $1)"),
        RtOp::ArrayScaleF64 => rt_spec(vec![arr(O::ArrayF64, Ow), f], vec![arr(O::ArrayF64, Ow)], true, true, "kt_array_scale_f64($c, $0, $1)"),
        RtOp::ArrayEnsureUniqueVal => RtSpec {
            unique_results: vec![0],
            ..rt_spec(vec![arr(O::ArrayVal, Ow)], vec![arr(O::ArrayVal, Ow)], true, true, "kt_array_ensure_unique_val($c, $0)")
        },
        RtOp::ArrayTakeSlotVal => RtSpec {
            unique_params: vec![0],
            unique_results: vec![0],
            ..rt_spec(vec![arr(O::ArrayVal, Ow), i], vec![arr(O::ArrayVal, Ow), val_o], false, true, "")
        },
        RtOp::StrConcat => rt_spec(vec![s_b, s_b], vec![s_o], true, true, "kt_str_concat($c, $0, $1)"),
        RtOp::StrByteLen => rt_spec(vec![s_b], vec![i], false, false, "(int64_t)kt_str_byte_len($0)"),
        RtOp::StrCharLen => rt_spec(vec![s_b], vec![i], false, false, "(int64_t)kt_str_char_len($0)"),
        RtOp::StrSlice => rt_spec(vec![s_b, i, i], vec![s_o], true, true, "kt_str_slice($c, $0, $1, $2)"),
        RtOp::StrChars => rt_spec(vec![s_b], vec![arr(O::ArrayVal, Ow)], true, true, "kt_str_chars($c, $0)"),
        RtOp::StrStartsWith => rt_spec(vec![s_b, s_b], vec![bl], false, false, "kt_str_starts_with($0, $1)"),
        RtOp::StrEndsWith => rt_spec(vec![s_b, s_b], vec![bl], false, false, "kt_str_ends_with($0, $1)"),
        RtOp::StrContains => rt_spec(vec![s_b, s_b], vec![bl], false, false, "kt_v6_str_contains($0, $1)"),
        RtOp::StrTrim => rt_spec(vec![s_b], vec![s_o], true, true, "kt_str_trim($c, $0)"),
        RtOp::StrFromCodepoint => rt_spec(vec![i], vec![s_o], true, true, "kt_str_from_codepoint($c, $0)"),
        RtOp::Panic => rt_spec(vec![s_b], vec![u], true, true, "kt_c6_panic($c, $0)"),
        RtOp::BoundsTrap => rt_spec(vec![s_b], vec![u], true, true, "kt_c6_bounds_trap($c, $0)"),
        RtOp::TaskScope => rt_spec(vec![], vec![i], false, true, "kt_task_scope($c)"),
        RtOp::SharedNew => rt_spec(vec![val_b], vec![o(T::Obj(O::Bytes))], true, true, "kt_rcu_handle_new($c, $0)"),
        RtOp::SharedRead => rt_spec(vec![b(T::Obj(O::Bytes))], vec![val_o], true, true, "kt_rcu_handle_read($c, $0)"),
        RtOp::SharedSwap => rt_spec(vec![b(T::Obj(O::Bytes)), val_b], vec![val_o], true, true, "kt_c6_shared_swap($c, $0, $1)"),
        RtOp::IsolateRun => rt_spec(vec![val_b], vec![bl, val_o, s_o, s_o], true, true, ""),
        RtOp::NetListen | RtOp::NetConnect => rt_spec(vec![s_b, i], vec![i32t, i, s_o, s_o], true, false, ""),
        RtOp::NetAccept => rt_spec(vec![i], vec![i32t, i, s_o, s_o], true, false, ""),
        RtOp::NetRead => rt_spec(vec![i, i], vec![i32t, s_o, s_o, s_o], true, false, ""),
        RtOp::NetWrite => rt_spec(vec![i, s_b], vec![i32t, i, s_o, s_o], true, false, ""),
        RtOp::NetDial => rt_spec(vec![s_b, i, bl], vec![i32t, i, s_o, s_o], true, false, ""),
        RtOp::NetReadBytes => rt_spec(vec![i, i], vec![i32t, o(T::Obj(O::Bytes)), s_o, s_o], true, false, ""),
        RtOp::NetWriteBytes => rt_spec(vec![i, b(T::Obj(O::Bytes))], vec![i32t, i, s_o, s_o], true, false, ""),
        RtOp::HostArgs => rt_spec(vec![], vec![arr(O::ArrayVal, Ow)], true, true, "kt_host_args($c)"),
        RtOp::HostEnvVar => rt_spec(vec![s_b], vec![i32t, bl, s_o, s_o, s_o], true, false, ""),
        RtOp::CapsScopeEnv => rt_spec(vec![s_b, s_b], vec![s_o], true, true, "kt_caps_check_env($c, $0, $1)"),
        RtOp::CapsScopeDial => rt_spec(vec![s_b, s_b], vec![s_o], true, true, "kt_caps_check_dial($c, $0, $1)"),
        RtOp::CapsScopeSpawn => rt_spec(vec![s_b], vec![u], false, false, "(kt_caps_check_spawn($c, $0), (uint8_t)0)"),
        RtOp::CapsScopeEnter => rt_spec(vec![s_b], vec![s_o], true, true, "kt_caps_dyn_enter($c, $0)"),
        RtOp::CapsScopeLeave => rt_spec(vec![s_b], vec![u], false, false, "(kt_caps_dyn_leave($c, $0), (uint8_t)0)"),
        RtOp::CapsScopePath => rt_spec(vec![s_b, s_b, s_b], vec![s_o], true, true, "kt_caps_dyn_path($c, $0, $1, $2)"),
        RtOp::CapsScopeView => rt_spec(vec![s_b], vec![s_o], true, true, "kt_caps_dyn_view($c, $0)"),
        RtOp::CapsScopeProbe => rt_spec(vec![s_b, s_b], vec![s_o], true, true, "kt_caps_probe($c, $0, $1)"),
        RtOp::NetPort => rt_spec(vec![i], vec![i], false, false, "kt_c6_net_port($0)"),
        RtOp::NetClose => rt_spec(vec![i], vec![u], false, false, "(kt_c6_net_close($0), (uint8_t)0)"),
        RtOp::ProcessSpawn => rt_spec(
            vec![s_b, arr(O::ArrayVal, Bw), arr(O::ArrayVal, Bw), bl, bl, s_b, s_b, i],
            vec![bl, i, s_o, s_o, s_o, s_o],
            true,
            false,
            "",
        ),
        RtOp::ParMap(ik, ok, _) => {
            let kind = |k: u8| match k {
                0 => O::ArrayI64,
                1 => O::ArrayF64,
                _ => O::ArrayVal,
            };
            rt_spec(vec![arr(kind(ik), Bw), val_b], vec![arr(kind(ok), Ow)], true, true, "")
        }
        RtOp::StrSplit => rt_spec(vec![s_b, s_b], vec![arr(O::ArrayVal, Ow)], true, true, "kt_str_split($c, $0, $1)"),
        RtOp::StrJoin => rt_spec(vec![arr(O::ArrayVal, Bw), s_b], vec![s_o], true, true, "kt_str_join($c, $0, $1)"),
        RtOp::StrCmp => rt_spec(vec![s_b, s_b], vec![i], false, false, "(int64_t)kt_str_cmp($0, $1)"),
        RtOp::StrEq => rt_spec(vec![s_b, s_b], vec![bl], false, false, "kt_str_eq($0, $1)"),
        RtOp::BytesLen => rt_spec(vec![b(T::Obj(O::Bytes))], vec![i], false, false, "(int64_t)kt_str_byte_len($0)"),
        RtOp::BytesCmp => rt_spec(vec![b(T::Obj(O::Bytes)), b(T::Obj(O::Bytes))], vec![i], false, false, "(int64_t)kt_str_cmp($0, $1)"),
        RtOp::BytesEq => rt_spec(vec![b(T::Obj(O::Bytes)), b(T::Obj(O::Bytes))], vec![bl], false, false, "kt_str_eq($0, $1)"),
        RtOp::ShowBytes => rt_spec(vec![b(T::Obj(O::Bytes))], vec![s_o], true, true, "kt_show_bytes($c, $0)"),
        RtOp::BytesFromArray => rt_spec(vec![arr(O::ArrayI64, Bw)], vec![o(T::Obj(O::Bytes))], true, true, "kt_bytes_from_i64_array($c, $0)"),
        RtOp::BytesGet => rt_spec(vec![b(T::Obj(O::Bytes)), i], vec![i], false, false, "kt_bytes_get($0, $1)"),
        RtOp::BytesSlice => rt_spec(vec![b(T::Obj(O::Bytes)), i, i], vec![o(T::Obj(O::Bytes))], true, true, "kt_bytes_slice($c, $0, $1, $2)"),
        RtOp::BytesToArray => rt_spec(vec![b(T::Obj(O::Bytes))], vec![arr(O::ArrayI64, Ow)], true, true, "kt_bytes_to_i64_array($c, $0)"),
        RtOp::BytesFromStr => rt_spec(vec![s_b], vec![o(T::Obj(O::Bytes))], true, true, "kt_bytes_from_str($c, $0)"),
        RtOp::BytesIsUtf8 => rt_spec(vec![b(T::Obj(O::Bytes))], vec![bl], false, false, "kt_bytes_is_utf8($0)"),
        RtOp::BytesToStr => rt_spec(vec![b(T::Obj(O::Bytes))], vec![s_o], true, true, "kt_bytes_to_str($c, $0)"),
        RtOp::ParseInt => rt_spec(vec![s_b], vec![bl, i], false, false, ""),
        RtOp::ParseFloat => rt_spec(vec![s_b], vec![bl, f], true, false, ""),
        RtOp::ShowInt => rt_spec(vec![i], vec![s_o], true, true, "kt_show_int($c, $0)"),
        RtOp::ShowU64 => rt_spec(vec![c(T::Scalar(ScalarKind::U64))], vec![s_o], true, true, "kt_show_u64($c, $0)"),
        RtOp::ShowF32 => rt_spec(vec![c(T::Scalar(ScalarKind::F32))], vec![s_o], true, true, "kt_show_f32($c, $0)"),
        RtOp::ShowChar => rt_spec(vec![c(T::Scalar(ScalarKind::Char))], vec![s_o], true, true, "kt_show_char($c, $0)"),
        RtOp::ShowFloat => rt_spec(vec![f], vec![s_o], true, true, "kt_show_float($c, $0)"),
        RtOp::ShowStr => rt_spec(vec![s_b], vec![s_o], true, true, "kt_show_str($c, $0)"),
        RtOp::FormatSpecI64 => rt_spec(vec![i, s_b], vec![s_o], true, true, "kt_format_spec_i64($c, $0, kt_sdata($r1), kt_slen($r1))"),
        RtOp::FormatSpecU64 => rt_spec(vec![c(T::Scalar(ScalarKind::U64)), s_b], vec![s_o], true, true, "kt_format_spec_u64($c, $0, kt_sdata($r1), kt_slen($r1))"),
        RtOp::FormatSpecF64 => rt_spec(vec![f, s_b], vec![s_o], true, true, "kt_format_spec_f64($c, $0, kt_sdata($r1), kt_slen($r1))"),
        RtOp::FormatSpecStr => rt_spec(vec![s_b, s_b], vec![s_o], true, true, "kt_format_spec_str($c, $0, kt_sdata($r1), kt_slen($r1))"),
        RtOp::FormatSpecBool => rt_spec(vec![bl, s_b], vec![s_o], true, true, "kt_format_spec_bool($c, (int)($0), kt_sdata($r1), kt_slen($r1))"),
        RtOp::OrdNew(k) => {
            let kind = match k {
                KeyKind::Int => "KT_KEY_INT",
                KeyKind::Float => "KT_KEY_FLOAT",
                KeyKind::String => "KT_KEY_STRING",
                KeyKind::Bytes => "KT_KEY_BYTES",
            };
            rt_spec(vec![], vec![o(T::Obj(O::Ord))], true, true, &format!("kt_ord_new($c, {kind}, NULL, NULL, NULL, NULL)"))
        }
        RtOp::DictNew(k, v) => {
            let tag = |t: ValTag| match t {
                ValTag::Unit => "KT_UNIT",
                ValTag::Int => "KT_INT",
                ValTag::Float => "KT_FLOAT",
                ValTag::Ref => "KT_REF",
            };
            rt_spec(
                vec![b(T::Obj(O::Ord))],
                vec![o(T::Obj(O::Dict))],
                true,
                true,
                &format!("kt_c6_dict_new($c, $0, (uint32_t){}, (uint32_t){})", tag(k), tag(v)),
            )
        }
        RtOp::DictPut => rt_spec(vec![o(T::Obj(O::Dict)), val_o, val_o], vec![o(T::Obj(O::Dict))], true, true, "kt_c6_dict_put($c, $0, $1, $2)"),
        RtOp::DictRemove => rt_spec(vec![o(T::Obj(O::Dict)), val_o], vec![o(T::Obj(O::Dict))], true, true, "kt_dict_remove_owned($c, $0, $1)"),
        RtOp::DictGet => rt_spec(vec![b(T::Obj(O::Dict)), val_b], vec![bl, val_o], false, false, ""),
        RtOp::DictSize => rt_spec(vec![b(T::Obj(O::Dict))], vec![i], false, false, "(int64_t)kt_c6_dict_size($0)"),
        RtOp::DictEq => rt_spec(vec![b(T::Obj(O::Dict)), b(T::Obj(O::Dict))], vec![bl], true, true, "kt_c6_dict_eq($c, $0, $1, kt_cmp_value_builtin, NULL)"),
        RtOp::DictCmp => rt_spec(vec![b(T::Obj(O::Dict)), b(T::Obj(O::Dict))], vec![i], true, true, "(int64_t)kt_c6_dict_cmp($c, $0, $1, kt_cmp_value_builtin, NULL)"),
        RtOp::DictSameBindings => rt_spec(vec![b(T::Obj(O::Dict)), b(T::Obj(O::Dict))], vec![bl], true, true, "kt_c6_dict_same_bindings($c, $0, $1, kt_cmp_value_builtin, NULL)"),
        RtOp::DictKeys => rt_spec(vec![b(T::Obj(O::Dict))], vec![arr(O::ArrayVal, Ow)], true, true, "kt_dict_to_array($c, $0, 0)"),
        RtOp::DictValues => rt_spec(vec![b(T::Obj(O::Dict))], vec![arr(O::ArrayVal, Ow)], true, true, "kt_dict_to_array($c, $0, 1)"),
        RtOp::SortedNew => rt_spec(vec![b(T::Obj(O::Ord))], vec![o(T::Obj(O::SortedDict))], true, true, "kt_c6_sorted_new($c, $0)"),
        RtOp::SortedPut => rt_spec(vec![o(T::Obj(O::SortedDict)), val_o, val_o], vec![o(T::Obj(O::SortedDict))], true, true, "kt_c6_sorted_put($c, $0, $1, $2)"),
        RtOp::SortedRemove => rt_spec(vec![o(T::Obj(O::SortedDict)), val_o], vec![o(T::Obj(O::SortedDict))], true, true, "kt_sorted_remove_owned($c, $0, $1)"),
        RtOp::SortedGet => rt_spec(vec![b(T::Obj(O::SortedDict)), val_b], vec![bl, val_o], false, false, ""),
        RtOp::SortedSize => rt_spec(vec![b(T::Obj(O::SortedDict))], vec![i], false, false, "(int64_t)kt_c6_sorted_size($0)"),
        RtOp::SortedMin | RtOp::SortedMax => rt_spec(vec![b(T::Obj(O::SortedDict))], vec![bl, val_o, val_o], false, false, ""),
        RtOp::SortedEq => rt_spec(vec![b(T::Obj(O::SortedDict)), b(T::Obj(O::SortedDict))], vec![bl], true, true, "kt_c6_sorted_eq($c, $0, $1, kt_cmp_value_builtin, NULL)"),
        RtOp::SortedCmp => rt_spec(vec![b(T::Obj(O::SortedDict)), b(T::Obj(O::SortedDict))], vec![i], true, true, "(int64_t)kt_c6_sorted_cmp($c, $0, $1, kt_cmp_value_builtin, NULL)"),
        RtOp::SortedKeys => rt_spec(vec![b(T::Obj(O::SortedDict))], vec![arr(O::ArrayVal, Ow)], true, true, "kt_sorted_to_array($c, $0, 0)"),
        RtOp::SortedValues => rt_spec(vec![b(T::Obj(O::SortedDict))], vec![arr(O::ArrayVal, Ow)], true, true, "kt_sorted_to_array($c, $0, 1)"),
        RtOp::SortedRangeKeys => rt_spec(vec![b(T::Obj(O::SortedDict)), val_b, val_b], vec![arr(O::ArrayVal, Ow)], true, true, "kt_sorted_range_keys($c, $0, $1, $2)"),
        RtOp::SetNew => rt_spec(vec![b(T::Obj(O::Ord))], vec![o(T::Obj(O::Set))], true, true, "kt_c6_set_new($c, $0)"),
        RtOp::SetInsert => rt_spec(vec![o(T::Obj(O::Set)), val_o], vec![o(T::Obj(O::Set))], true, true, "kt_c6_set_insert($c, $0, $1)"),
        RtOp::SetRemove => rt_spec(vec![o(T::Obj(O::Set)), val_o], vec![o(T::Obj(O::Set))], true, true, "kt_sorted_remove_owned($c, $0, $1)"),
        RtOp::SetContains => rt_spec(vec![b(T::Obj(O::Set)), val_b], vec![bl], false, false, "kt_c6_set_contains($0, $1)"),
        RtOp::SetSize => rt_spec(vec![b(T::Obj(O::Set))], vec![i], false, false, "(int64_t)kt_c6_sorted_size($0)"),
        RtOp::SetToArray => rt_spec(vec![b(T::Obj(O::Set))], vec![arr(O::ArrayVal, Ow)], true, true, "kt_sorted_to_array($c, $0, 0)"),
        RtOp::SetEq => rt_spec(vec![b(T::Obj(O::Set)), b(T::Obj(O::Set))], vec![bl], true, true, "kt_c6_sorted_eq($c, $0, $1, kt_cmp_value_builtin, NULL)"),
        RtOp::SetCmp => rt_spec(vec![b(T::Obj(O::Set)), b(T::Obj(O::Set))], vec![i], true, true, "(int64_t)kt_c6_sorted_cmp($c, $0, $1, kt_cmp_value_builtin, NULL)"),
        RtOp::SetMin | RtOp::SetMax => rt_spec(vec![b(T::Obj(O::Set))], vec![bl, val_o, val_o], false, false, ""),
        RtOp::SetRangeKeys => rt_spec(vec![b(T::Obj(O::Set)), val_b, val_b], vec![arr(O::ArrayVal, Ow)], true, true, "kt_sorted_range_keys($c, $0, $1, $2)"),
        RtOp::HostPrint => rt_spec(vec![s_b], vec![u], false, false, "(kt_host_print($0), (uint8_t)0)"),
        RtOp::HostPrintln => rt_spec(vec![s_b], vec![u], false, false, "(kt_host_println($0), (uint8_t)0)"),
        RtOp::HostEprint => rt_spec(vec![s_b], vec![u], false, false, "(kt_host_eprint($0), (uint8_t)0)"),
        RtOp::HostEprintln => rt_spec(vec![s_b], vec![u], false, false, "(kt_host_eprintln($0), (uint8_t)0)"),
        RtOp::HostReadLine => rt_spec(vec![], vec![s_o], true, true, "kt_host_read_line($c)"),
        RtOp::HostNowMs => rt_spec(vec![], vec![i], false, false, "kt_host_now_ms()"),
        RtOp::HostRandUniform => rt_spec(vec![], vec![f], false, false, "kt_host_rand_uniform($c)"),
        RtOp::HostRandInt => rt_spec(vec![i, i], vec![i], false, true, "kt_host_rand_int($c, $0, $1)"),
        RtOp::HostBenchResetStats => rt_spec(vec![], vec![u], false, false, "(kt_host_bench_reset_stats($c), (uint8_t)0)"),
        RtOp::HostBenchReportStats => rt_spec(vec![s_b], vec![u], false, false, "(kt_host_bench_report_stats($c, $0), (uint8_t)0)"),
        RtOp::HostDebugTrace => rt_spec(vec![s_b, s_b], vec![u], false, false, "(kt_host_debug_trace($0, $1), (uint8_t)0)"),
        RtOp::HostReadFile => rt_spec(vec![s_b], vec![i32t, s_o, io_err], true, false, ""),
        RtOp::HostWriteFile => rt_spec(vec![s_b, s_b], vec![i32t, io_err], true, false, ""),
        RtOp::DirOpen { .. } => rt_spec(vec![s_b], vec![i32t, o(T::Obj(O::Dir)), io_err], true, false, ""),
        RtOp::DirClose => rt_spec(vec![o(T::Obj(O::Dir))], vec![u], false, false, "(kt_dir_close($c, $0), (uint8_t)0)"),
        RtOp::DirReadText => rt_spec(vec![dir_b, s_b], vec![i32t, s_o, io_err], true, false, ""),
        RtOp::DirReadBytes => rt_spec(vec![dir_b, s_b], vec![i32t, o(T::Obj(O::Bytes)), io_err], true, false, ""),
        RtOp::DirReadRange => rt_spec(vec![dir_b, s_b, i, i], vec![i32t, o(T::Obj(O::Bytes)), io_err], true, false, ""),
        RtOp::DirWriteText => rt_spec(vec![dir_b, s_b, s_b], vec![i32t, io_err], true, false, ""),
        RtOp::DirWriteBytes => rt_spec(vec![dir_b, s_b, b(T::Obj(O::Bytes))], vec![i32t, io_err], true, false, ""),
        RtOp::DirList => rt_spec(vec![dir_b, s_b], vec![i32t, arr(O::ArrayVal, Ow), io_err], true, false, ""),
        RtOp::DirExists => rt_spec(vec![dir_b, s_b], vec![i32t, bl, io_err], true, false, ""),
        RtOp::DirCreateDir | RtOp::DirRemoveFile | RtOp::DirRemoveDir => {
            rt_spec(vec![dir_b, s_b], vec![i32t, io_err], true, false, "")
        }
        RtOp::DirRename => rt_spec(vec![dir_b, s_b, s_b], vec![i32t, io_err], true, false, ""),
    })
}
/// v0.8 `std::tensor` primitives (`runtime/rt_tensor_glue.c`). Dtype
/// operands are `KT_DTYPE_*` codes; ops borrow their operands unless noted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TRt {
    FromArrayF(u16),
    FromArrayI(u16),
    FromArrayV(u16),
    FromBytes(u16),
    ToBytes,
    ToArrayF,
    ToArrayI,
    ToArrayV,
    FullF(u16),
    FullI(u16),
    FullB,
    Shape,
    Dim,
    Numel,
    GetF(u8),
    GetI(u8),
    GetB(u8),
    ItemF,
    ItemI,
    ItemB,
    Cast(u16),
    Reshape,
    Permute,
    Broadcast,
    Unbroadcast,
    Concat,
    Slice,
    Pad,
    Gather,
    ScatterNew,
    ScatterInto,
    Select,
    /// Consumes its operand (Perceus FBIP: in place when unique).
    Unary(u8),
    /// Consumes both operands (in place when one is unique).
    Binary(u8),
    /// A rank-0 tensor times a tensor. Consumes both, as `Binary` does.
    Scale,
    Compare(u8),
    RowMaxDetached,
    Softmax,
    LayerNorm,
    MatMul,
    Bmm,
    DotF,
    DotI,
    DotGeneral,
    Conv2d,
    Conv2dBackInput,
    Conv2dBackWeight,
    SumF(bool),
    SumI,
    SumAxes(bool),
    MaxF,
    MaxI,
    Argmax,
    MeanF,
    Show,
    Eq,
    Cmp,
    SameBits,
}

/// Ownership/effect table and C template of each tensor primitive.
pub fn tensor_spec(op: TRt) -> RtSpec {
    use Mode::{Borrowed as Bw, Copy as Cp, Owned as Ow};
    let t = (RtTy::Obj(RtObj::Tensor), Bw);
    let to = (RtTy::Obj(RtObj::Tensor), Ow);
    let ai = (RtTy::Obj(RtObj::ArrayI64), Bw);
    let af = (RtTy::Obj(RtObj::ArrayF64), Bw);
    let (i, f, b) = ((RtTy::I64, Cp), (RtTy::F64, Cp), (RtTy::Bool, Cp));
    let s_o = (RtTy::Obj(RtObj::String), Ow);
    let ai_o = (RtTy::Obj(RtObj::ArrayI64), Ow);
    let af_o = (RtTy::Obj(RtObj::ArrayF64), Ow);
    let sp = |p: Vec<(RtTy, Mode)>, r: (RtTy, Mode), c: &str| rt_spec(p, vec![r], true, true, c);
    match op {
        TRt::FromArrayF(d) => sp(vec![af, ai], to, &format!("kt_tg_from_array($c, $0, {d}, $1)")),
        TRt::FromArrayI(d) => sp(vec![ai, ai], to, &format!("kt_tg_from_array($c, $0, {d}, $1)")),
        TRt::FromArrayV(d) => sp(vec![(RtTy::Obj(RtObj::ArrayVal), Bw), ai], to, &format!("kt_tg_from_array($c, $0, {d}, $1)")),
        TRt::FromBytes(d) => sp(vec![(RtTy::Obj(RtObj::Bytes), Bw), ai], to, &format!("kt_tensor_from_bytes($c, {d}, $0, $1)")),
        TRt::ToBytes => sp(vec![t], (RtTy::Obj(RtObj::Bytes), Ow), "kt_tensor_to_bytes($c, $0)"),
        TRt::ToArrayV => sp(vec![t], (RtTy::Obj(RtObj::ArrayVal), Ow), "kt_tg_to_array_val($c, $0)"),
        TRt::ToArrayF => sp(vec![t], af_o, "kt_tg_to_array_f64($c, $0)"),
        TRt::ToArrayI => sp(vec![t], ai_o, "kt_tg_to_array_i64($c, $0)"),
        TRt::FullF(d) => sp(vec![f, ai], to, &format!("kt_tg_full_f($c, {d}, $0, $1)")),
        TRt::FullI(d) => sp(vec![i, ai], to, &format!("kt_tg_full_i($c, {d}, $0, $1)")),
        TRt::FullB => sp(vec![b, ai], to, "kt_tg_full_b($c, $0, $1)"),
        TRt::Shape => sp(vec![t], ai_o, "kt_tg_shape($c, $0)"),
        TRt::Dim => rt_spec(vec![t, i], vec![i], false, true, "kt_tg_dim($c, $0, $1)"),
        TRt::Numel => rt_spec(vec![t], vec![i], false, false, "kt_tg_numel($0)"),
        TRt::GetF(r) | TRt::GetI(r) | TRt::GetB(r) => {
            let (res, name) = match op {
                TRt::GetF(_) => (f, "f"),
                TRt::GetI(_) => (i, "i"),
                _ => (b, "b"),
            };
            let mut ps = vec![t];
            let mut ix = Vec::new();
            for k in 0..4usize {
                if k < r as usize {
                    ps.push(i);
                    ix.push(format!("${}", k + 1));
                } else {
                    ix.push("0".to_string());
                }
            }
            rt_spec(ps, vec![res], false, true, &format!("kt_tg_get_{name}($c, $0, {r}, {})", ix.join(", ")))
        }
        TRt::ItemF => rt_spec(vec![t], vec![f], false, true, "kt_tg_item_f($c, $0)"),
        TRt::ItemI => rt_spec(vec![t], vec![i], false, true, "kt_tg_item_i($c, $0)"),
        TRt::ItemB => rt_spec(vec![t], vec![b], false, true, "kt_tg_item_b($c, $0)"),
        TRt::Cast(d) => sp(vec![t], to, &format!("kt_tg_cast($c, $0, {d})")),
        TRt::Reshape => sp(vec![t, ai], to, "kt_tg_reshape($c, $0, $1)"),
        TRt::Permute => sp(vec![t, ai], to, "kt_tg_permute($c, $0, $1)"),
        TRt::Broadcast => sp(vec![t, ai], to, "kt_tg_broadcast($c, $0, $1)"),
        TRt::Unbroadcast => sp(vec![t, ai], to, "kt_tg_unbroadcast($c, $0, $1)"),
        TRt::Concat => sp(vec![t, t, i], to, "kt_tg_concat($c, $0, $1, $2)"),
        TRt::Slice => sp(vec![t, ai, ai], to, "kt_tg_slice($c, $0, $1, $2)"),
        TRt::Pad => sp(vec![t, ai, ai], to, "kt_tg_pad($c, $0, $1, $2)"),
        TRt::Gather => sp(vec![t, t, i], to, "kt_tg_gather($c, $0, $1, $2)"),
        TRt::ScatterNew => sp(vec![t, t, i, ai], to, "kt_tg_scatter_new($c, $0, $1, $2, $3)"),
        TRt::ScatterInto => sp(vec![t, t, t, i], to, "kt_tg_scatter_into($c, $0, $1, $2, $3)"),
        TRt::Select => sp(vec![t, t, t], to, "kt_tg_select($c, $0, $1, $2)"),
        TRt::Unary(k) => sp(vec![to], to, &format!("kt_tg_unary($c, $0, {k})")),
        TRt::Binary(k) => sp(vec![to, to], to, &format!("kt_tg_binary($c, $0, $1, {k})")),
        TRt::Scale => sp(vec![to, to], to, "kt_tg_scale($c, $0, $1)"),
        TRt::Compare(k) => sp(vec![t, t], to, &format!("kt_tg_compare($c, $0, $1, {k})")),
        TRt::RowMaxDetached => sp(vec![t], to, "kt_tg_row_max_detached($c, $0)"),
        TRt::Softmax => sp(vec![t, i], to, "kt_tg_softmax($c, $0, $1)"),
        TRt::LayerNorm => sp(vec![t, t, t, f], to, "kt_tg_layernorm($c, $0, $1, $2, $3)"),
        TRt::MatMul => sp(vec![t, t], to, "kt_tg_matmul($c, $0, $1)"),
        TRt::Bmm => sp(vec![t, t], to, "kt_tg_bmm($c, $0, $1)"),
        TRt::DotF => sp(vec![t, t], f, "kt_tg_dot_f($c, $0, $1)"),
        TRt::DotI => sp(vec![t, t], i, "kt_tg_dot_i($c, $0, $1)"),
        TRt::DotGeneral => sp(vec![t, t, ai, ai, ai, ai], to, "kt_tg_dot_general($c, $0, $1, $2, $3, $4, $5)"),
        TRt::Conv2d => sp(vec![t, t, ai], to, "kt_tg_conv2d($c, $0, $1, $2)"),
        TRt::Conv2dBackInput => sp(vec![t, t, ai, ai], to, "kt_tg_conv2d_bi($c, $0, $1, $2, $3)"),
        TRt::Conv2dBackWeight => sp(vec![t, t, ai, ai], to, "kt_tg_conv2d_bw($c, $0, $1, $2, $3)"),
        TRt::SumF(s) => sp(vec![t], f, &format!("kt_tg_sum_f($c, $0, {})", s as u8)),
        TRt::SumI => sp(vec![t], i, "kt_tg_sum_i($c, $0)"),
        TRt::SumAxes(s) => sp(vec![t, ai], to, &format!("kt_tg_sum_axes($c, $0, $1, {})", s as u8)),
        TRt::MaxF => sp(vec![t], f, "kt_tg_max_f($c, $0)"),
        TRt::MaxI => sp(vec![t], i, "kt_tg_max_i($c, $0)"),
        TRt::Argmax => sp(vec![t], i, "kt_tg_argmax($c, $0)"),
        TRt::MeanF => sp(vec![t], f, "kt_tg_mean_f($c, $0)"),
        TRt::Show => sp(vec![t], s_o, "kt_tg_show($c, $0)"),
        TRt::Eq => rt_spec(vec![t, t], vec![b], false, false, "kt_tg_eq($0, $1)"),
        TRt::Cmp => rt_spec(vec![t, t], vec![i], false, false, "kt_tg_cmp($0, $1)"),
        TRt::SameBits => rt_spec(vec![f, f], vec![b], false, false, "kt_tg_same_bits($0, $1)"),
    }
}

fn num_spec(op: NumOp, k: ScalarKind) -> Option<RtSpec> {
    use Mode::Copy as Cp;
    let s = (RtTy::Scalar(k), Cp);
    let i = (RtTy::I64, Cp);
    let f = (RtTy::F64, Cp);
    let bl = (RtTy::Bool, Cp);
    let n = k.rt_name();
    Some(match (k, op) {
        (ScalarKind::U64, NumOp::BitsToI64) => rt_spec(vec![s], vec![i], false, false, "((int64_t)($0))"),
        (ScalarKind::U64, NumOp::BitsFromI64) => rt_spec(vec![i], vec![s], false, false, "((uint64_t)($0))"),
        (_, NumOp::BitsToI64 | NumOp::BitsFromI64) => return None,
        (ScalarKind::Char, NumOp::FromI64) => rt_spec(vec![i], vec![s], false, true, "kt_char_from_i64($c, $0)"),
        (ScalarKind::Char, NumOp::ToI64) => rt_spec(vec![s], vec![i], false, false, "((int64_t)($0))"),
        (ScalarKind::Char, _) => return None,
        (ScalarKind::F32, NumOp::Add | NumOp::Sub | NumOp::Mul | NumOp::Div) => {
            let name = format!("{op:?}").to_ascii_lowercase();
            rt_spec(vec![s, s], vec![s], false, false, &format!("kt_f32_{name}($0, $1)"))
        }
        (ScalarKind::F32, NumOp::Neg | NumOp::Sqrt | NumOp::Exp | NumOp::Log) => {
            let name = format!("{op:?}").to_ascii_lowercase();
            rt_spec(vec![s], vec![s], false, false, &format!("kt_f32_{name}($0)"))
        }
        (ScalarKind::F32, NumOp::FromI64) => rt_spec(vec![i], vec![s], false, false, "kt_f32_from_i64($0)"),
        (ScalarKind::F32, NumOp::FromF64) => rt_spec(vec![f], vec![s], false, false, "kt_f32_from_f64($0)"),
        (ScalarKind::F32, NumOp::ToF64) => rt_spec(vec![s], vec![f], false, false, "((double)($0))"),
        (ScalarKind::F32, NumOp::ToI64) => rt_spec(vec![s], vec![i], false, true, "kt_f64_to_i64($c, (double)($0))"),
        (ScalarKind::F32, _) => return None,
        (_, NumOp::Add | NumOp::Sub | NumOp::Mul | NumOp::Div) => {
            let name = format!("{op:?}").to_ascii_lowercase();
            rt_spec(vec![s, s], vec![s], false, true, &format!("kt_{n}_{name}($c, $0, $1)"))
        }
        (_, NumOp::Neg) => rt_spec(vec![s], vec![s], false, true, &format!("kt_{n}_neg($c, $0)")),
        (_, NumOp::WrappingAdd | NumOp::WrappingSub | NumOp::WrappingMul) => {
            let name = &format!("{op:?}")[8..].to_ascii_lowercase();
            rt_spec(vec![s, s], vec![s], false, false, &format!("kt_{n}_wrapping_{name}($0, $1)"))
        }
        (_, NumOp::SaturatingAdd | NumOp::SaturatingSub | NumOp::SaturatingMul) => {
            let name = &format!("{op:?}")[10..].to_ascii_lowercase();
            rt_spec(vec![s, s], vec![s], false, false, &format!("kt_{n}_saturating_{name}($0, $1)"))
        }
        (_, NumOp::CheckedAdd | NumOp::CheckedSub | NumOp::CheckedMul) => {
            rt_spec(vec![s, s], vec![bl, s], false, false, "")
        }
        (_, NumOp::FromI64) => rt_spec(vec![i], vec![s], false, true, &format!("kt_{n}_from_i64($c, $0)")),
        (_, NumOp::FromF64) => rt_spec(vec![f], vec![s], false, true, &format!("kt_{n}_from_f64($c, $0)")),
        (ScalarKind::U64, NumOp::ToI64) => rt_spec(vec![s], vec![i], false, true, "kt_u64_to_i64_checked($c, $0)"),
        (_, NumOp::ToI64) => rt_spec(vec![s], vec![i], false, false, "((int64_t)($0))"),
        (_, NumOp::ToF64) => rt_spec(vec![s], vec![f], false, false, "((double)($0))"),
        (_, NumOp::Sqrt | NumOp::Exp | NumOp::Log) => return None,
    })
}
/// Resolve an abstract runtime operand type to a concrete LIR value type.
pub fn rt_ty_val(lir: &Lir, ty: RtTy, mode: Mode) -> Option<Val> {
    let rep = match ty {
        RtTy::Unit => Rep::Unit,
        RtTy::Bool => Rep::Bool,
        RtTy::I64 => Rep::I64,
        RtTy::I32 => Rep::I32,
        RtTy::F64 => Rep::F64,
        RtTy::Scalar(k) => k.rep(),
        RtTy::Obj(RtObj::Closure(_)) => return None,
        RtTy::Obj(o) => Rep::Ref(lir.runtime_layout(o)?),
        RtTy::Val => Rep::Erased,
    };
    Some(Val { rep, mode })
}
/// Concrete `(params, results)` of a runtime call in `lir` (None if a required
/// runtime layout is missing or the op is ill-formed).
pub fn rt_op_sig(lir: &Lir, op: RtOp) -> Option<(RtSpec, Vec<Val>, Vec<Val>)> {
    let spec = rt_op_spec(op)?;
    let params = spec
        .params
        .iter()
        .map(|&(t, m)| rt_ty_val(lir, t, m))
        .collect::<Option<Vec<_>>>()?;
    let results = spec
        .results
        .iter()
        .map(|&(t, m)| rt_ty_val(lir, t, m))
        .collect::<Option<Vec<_>>>()?;
    Some((spec, params, results))
}
