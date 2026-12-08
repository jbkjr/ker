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
    /// Typed internal function address; never an unchecked cast from Erased.
    FnPtr(Sig),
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutKind {
    Pod,
    Dual,
    Heap,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutDef {
    pub kind: LayoutKind,
    pub size: u32,
    pub align: u32,
    pub fields: Vec<Val>,
    pub offsets: Vec<u32>,
    pub tags: BTreeSet<u16>,
    pub allocation_class: u32,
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
    pub scoped_instance: bool,
    pub clauses: Vec<Sym>,
    pub state: Option<Val>,
}
#[derive(Debug, Clone)]
pub struct Lir {
    pub version: u32,
    pub funcs: BTreeMap<Sym, Fun>,
    pub layouts: Vec<LayoutDef>,
    pub sigs: Vec<Signature>,
    pub handlers: Vec<HandlerDesc>,
    pub externs: BTreeMap<Sym, Sig>,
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
    Indirect(V, Sig),
    Extern(Sym),
    Prim(PrimId),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    Const(Literal),
    /// Materialize an internal callable with its checked ABI signature.
    FnRef(Sym),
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
    AllocReuse(Layout, V, u16, Vec<V>),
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
    /// Save owned captures for a normal-return, unit finalizer at this prompt.
    ArmFinally(V, Target, Vec<V>),
    /// Run and disarm the top pending finalizer via kt_finalizer_run (containing
    /// inner finalizer traps until outer language finalizers complete).
    RunFinally(V),
    Mask(V, Label),
    DupEvidence(V, Label),
    Call(Target, Vec<V>),
}
pub type Edge = (B, Vec<V>);
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suspend {
    pub edge: Edge,
    pub resume_at: B,
    pub live_across: Vec<V>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapCode {
    Bounds,
    Contract,
    Arithmetic,
    Allocation,
    Explicit,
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
    Perform {
        evidence: V,
        label: Label,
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
