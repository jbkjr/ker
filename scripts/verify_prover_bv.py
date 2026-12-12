#!/usr/bin/env python3
"""Exhaustive bitvector verification of the Ker contract prover.

Run:  uv run --python 3.12 --with z3-solver==5.5.0.0 python3 scripts/verify_prover_bv.py
      (optionally followed by group names, e.g. `checks_iv checks_linear`;
      `--bv` puts every group in the bitvector encoding, which takes hours)

Every transfer function and query of `src/contracts/env.rs` and
`src/contracts/prover.rs` (plus the call-site fact transfer of
`src/contracts/obligations.rs`) is transcribed here arm by arm, over the
same machine types: `i64` values and `i128` constants and difference-logic
weights, where every Rust `checked_*` call is `Some` exactly when the exact
result fits the type. Claims about the program (`x + y`,
`rho(u) - rho(v) + c`, ...) are stated over exact integers.

Two exact encodings of those machine integers are used (`MODE`):

* "bv", for the runtime semantics, the interval domain, overflow tests,
  comparisons, builtins and `Linear` (groups 0-5): an `i64` is a
  `BitVec(64)`, an `i128` a `BitVec(128)`, and exact sums are taken after
  sign extension to 136 bits, where nothing can wrap. Wrapping, `srem`,
  `sdiv` and shifts are modelled bit for bit.
* "int", for the difference-logic environment and everything built on it
  (groups 6-10): an `i64` or `i128` is a Z3 `Int` constrained to the type's
  range. These functions use only `+`, `-`, negation, comparisons and
  `checked_*`, on which the two encodings denote the same values and the
  same `Some`/`None`; Z3's arithmetic solver decides them in seconds, while
  bit-blasting the 128-bit sums of four terms they need runs for hours. The
  two places there that depend on bit-level behaviour (`-1 - c` never
  wrapping, and the pre-fix `c - 1` wrap) are checked in "bv".

Each check asks Z3 for a counterexample to a soundness claim over *all*
64-bit and 128-bit inputs, empty intervals included:

* value inclusion: a value the program can compute lies in the abstract
  result (`x in a, y in b, x + y does not trap  ==>  x + y in a.add(b)`);
* trap soundness: when a query says an operation cannot trap
  (`!int_may_overflow`, `!builtin_may_trap`, `prove_pos` before `%`), no
  input traps;
* relational soundness: every difference edge `u - v <= w` the prover adds
  holds of the concrete values, given that the facts it read hold;
* no panic: the Rust arithmetic inside these functions never overflows
  (debug builds would panic, release builds would wrap).

Atoms (`Zero`, locals, lengths, ...) are compared by identity in the Rust
code (`a == b`). A check over atoms is run once for every equality pattern
of its atom slots (which slots name the same atom, and which are `Zero`):
the 1, 2, 5, 15 or 52 canonical patterns for 1 to 4 slots cover every
aliasing, while each atom's value stays an arbitrary `i64`.

Multiplication and division by a variable are hard for bit-blasting, so for
those few claims the pure arithmetic fact is taken from the Lean proof
`verification/ProverSoundness.lean` (named at each use, marked `[lemma: ...]`
in the check name) and Z3 checks the Rust code built on top of it:

* `mul_in_corners`: `x in [a, b]`, `y in [c, d]` puts `x * y` between the
  least and greatest corner product (and `Int.mul_nonneg` for `x, y >= 0`);
* `trem_spec` / `trem_one`: `|rem(x, y)| < |y|`, `rem` has the sign of `x`
  (or is 0), and `rem(x, +-1) = 0`;
* `quot_lt_self` / `floorDiv_lt_self`: `n > 0, k >= 2 ==> 0 <= q < n`;
* `floorDiv_sub_fits`: the prelude `floor_div`'s `q - 1` stays in `i64`;
* `quot_mid` / `floorDiv_mid` / `quot_midpoint` / `floorDiv_midpoint`:
  `lo < hi` (and `0 <= lo` for `quot(lo + hi, 2)`) puts the midpoint in
  `[lo, hi)`.

`checks_runtime` ties those Lean models to the runtime: `int::quot(s, 2)` and
the prelude `floor_div(s, 2)` meet `tquot_two` / `floorDiv_two` for every `i64`.
The products' own range (`i64 * i64` never leaves `i128`) is checked here
exactly. The script prints one line per check and exits 0 only when every
check is PASS: Z3 answered `unsat` (no counterexample exists) and the
check's hypotheses are satisfiable (it does not hold vacuously). A few
`WITNESS` entries show, with a concrete Z3 model, why the pre-fix forms were
wrong; those must be satisfiable (the defect was real). The `MUTANT` entries
are deliberately wrong variants of the checked code (one step off where it
would matter); each must get a counterexample, so the checks can fail.

The runtime semantics encoded here are those of `src/eval/builtins.rs` and
`runtime/runtime_v2.c` (`kt_i64_*`), checked equal below:
  quot(a, b): traps if b == 0 or (a, b) == (MIN, -1); truncates.
  rem(a, b):  traps if b == 0; rem(MIN, -1) == 0 (wrapping_rem; C returns 0 for b == -1).
  a % b:      floored (`FloorMod`): traps if b == 0; r = a rem b; r + b when r != 0
              and sign(r) != sign(b).
  floor_div:  the prelude `total fn` (requires b != 0) built on quot/rem.
  bit_shl/bit_shr: trap unless 0 <= n < 64.
"""

import sys
import time
from contextlib import contextmanager

from z3 import (
    Z3_OP_UNINTERPRETED,
    And,
    Bool,
    BitVec,
    BitVecVal,
    BoolVal,
    Int,
    IntVal,
    is_const,
    BVAddNoOverflow,
    BVAddNoUnderflow,
    BVMulNoOverflow,
    BVMulNoUnderflow,
    BVSNegNoOverflow,
    BVSubNoOverflow,
    BVSubNoUnderflow,
    Extract,
    If,
    Implies,
    Not,
    Or,
    SignExt,
    Solver,
    SRem,
    sat,
    unsat,
)

# ---------------------------------------------------------------------------
# Machine integers, in one of two exact encodings (see the module docstring):
#   "bv":  an `iN` is a `BitVec(N)`; exact sums are taken after sign
#          extension to W bits, where they cannot wrap.
#   "int": an `iN` is an `Int` constrained to [-2^(N-1), 2^(N-1) - 1]; sums
#          are exact. Used only where every operation is `+`, `-`, negation,
#          a comparison or a `checked_*` (no wrapping, no division), so both
#          encodings denote the same values and the same `Some`/`None`.

# Exact-integer width for sums: |rho| < 2^64 and |c|, |w| <= 2^127, and no
# claim adds more than a handful of them, so 136 bits cannot wrap.
W = 136
MIN64, MAX64 = -(2**63), 2**63 - 1
MIN128, MAX128 = -(2**127), 2**127 - 1

MODE = ["bv"]
_RANGES = {}  # "int" encoding: variable name -> bits of its machine type

_n = [0]


def int_mode():
    return MODE[0] == "int"


@contextmanager
def encoding(mode):
    old = MODE[0]
    MODE[0] = mode
    try:
        yield
    finally:
        MODE[0] = old


def tag(x, bits):
    """Record the machine width of a fresh "int"-encoded expression."""
    if int_mode():
        x._bits = bits
    return x


def width(x):
    return x._bits if int_mode() else x.size()


def fresh(prefix, bits):
    _n[0] += 1
    name = f"{prefix}_{_n[0]}"
    if int_mode():
        _RANGES[name] = bits
        return tag(Int(name), bits)
    return BitVec(name, bits)


def fresh_bool(prefix):
    _n[0] += 1
    return Bool(f"{prefix}_{_n[0]}")


def lit(v, bits):
    return tag(IntVal(v), bits) if int_mode() else BitVecVal(v, bits)


def ex(x):
    """Exact integer view of a machine integer."""
    return x if int_mode() else SignExt(W - x.size(), x)


def exl(v):
    return IntVal(v) if int_mode() else BitVecVal(v, W)


def in_range(xw, bits):
    return And(xw >= exl(-(2 ** (bits - 1))), xw <= exl(2 ** (bits - 1) - 1))


def trunc(xw, bits):
    """The `iN` an exact value denotes when it is `in_range` (callers only
    read it then: a `None` payload is junk)."""
    return tag(xw + 0, bits) if int_mode() else Extract(bits - 1, 0, xw)


def as_i128(x):
    """`x as i128` for an `i64` `x`."""
    return tag(x + 0, 128) if int_mode() else SignExt(64, x)


class Opt:
    """Rust `Option<iN>`: `some` flag and payload (payload is junk when None)."""

    def __init__(self, some, val):
        self.some = some
        self.val = val


def none(bits):
    return Opt(BoolVal(False), lit(0, bits))


def some(v):
    return Opt(BoolVal(True), v)


def opt_ite(c, a, b):
    return Opt(If(c, a.some, b.some), tag(If(c, a.val, b.val), width(a.val)))


def and_then(o, f):
    r = f(o.val)
    return Opt(And(o.some, r.some), r.val)


def opt_eq(a, b):
    """`Option<i64> == Option<i64>`."""
    return Or(And(Not(a.some), Not(b.some)), And(a.some, b.some, a.val == b.val))


def is_some_and(o, pred):
    return And(o.some, pred(o.val))


def checked_add(a, b):
    n = width(a)
    r = ex(a) + ex(b)
    return Opt(in_range(r, n), trunc(r, n))


def checked_sub(a, b):
    n = width(a)
    r = ex(a) - ex(b)
    return Opt(in_range(r, n), trunc(r, n))


def checked_neg(a):
    n = width(a)
    r = -ex(a)
    return Opt(in_range(r, n), trunc(r, n))


def checked_of_exact(p128):
    """`i64::checked_mul` given the exact 128-bit product."""
    return Opt(And(p128 >= lit(MIN64, 128), p128 <= lit(MAX64, 128)), Extract(63, 0, p128))


def smin(a, b):
    return tag(If(a <= b, a, b), width(a))


def smax(a, b):
    return tag(If(a >= b, a, b), width(a))


def i64_try_from(x128):
    """`i64::try_from(i128).ok()`."""
    xw = ex(x128)
    return Opt(in_range(xw, 64), trunc(xw, 64))


KMIN = lit(MIN64, 64)


# ---------------------------------------------------------------------------
# Ker runtime semantics.


def rt_quot_traps(a, b):
    return Or(b == 0, And(a == KMIN, b == -1))


def rt_rem_eval(a, b):
    """Evaluator `IntRem`: trap on 0, else `wrapping_rem` (MIN rem -1 == 0)."""
    return b == 0, If(b == -1, lit(0, 64), SRem(a, b))


def rt_rem_c(a, b):
    """C `kt_i64_rem`: trap on 0, 0 for b == -1, else C `%` (truncating)."""
    return b == 0, If(b == -1, lit(0, 64), SRem(a, b))


def adjusts(r, b):
    """`r != 0 && ((r < 0) != (b < 0))`."""
    return And(r != 0, (r < 0) != (b < 0))


def rt_floor_mod_eval(a, b):
    t, r = rt_rem_eval(a, b)
    return t, If(adjusts(r, b), r + b, r)


def rt_floor_mod_c(a, b):
    r = SRem(a, b)
    return b == 0, If(b == -1, lit(0, 64), If(adjusts(r, b), r + b, r))


def rt_shift_traps(n):
    return Or(n < 0, n >= 64)


def rt_floor_div(a, b):
    """The prelude `floor_div` for b != 0, (a, b) != (MIN, -1): quot, rem, adjust."""
    q = a / b  # z3 `/` on bitvectors is bvsdiv: truncating, like `int::quot`
    r = rt_rem_eval(a, b)[1]
    return If(adjusts(r, b), q - 1, q)



def rem_lemma(x, y, r):
    """`trem_spec`, `trem_one` (Lean): what `r = rem(x, y)` satisfies for y != 0."""
    return And(
        If(y > 0, And(-ex(y) < ex(r), ex(r) < ex(y)), And(ex(y) < ex(r), ex(r) < -ex(y))),
        Implies(x >= 0, r >= 0),
        Implies(x <= 0, r <= 0),
        Implies(Or(y == 1, y == -1), r == 0),
    )


# ---------------------------------------------------------------------------
# The interval domain (env.rs: `Iv`, `opt2`, `bounds`, `fits`,
# `int_may_overflow`, `negate`, `flip`, `refine_with_cur`, `compare`).


class Iv:
    def __init__(self, lo, hi):
        self.lo = lo
        self.hi = hi


def iv_fresh(name="iv"):
    return Iv(Opt(fresh_bool(name + "_lo_some"), fresh(name + "_lo", 64)), Opt(fresh_bool(name + "_hi_some"), fresh(name + "_hi", 64)))


def iv_top():
    return Iv(none(64), none(64))


def iv_konst(n):
    return Iv(some(n), some(n))


def iv_ite(c, a, b):
    return Iv(opt_ite(c, a.lo, b.lo), opt_ite(c, a.hi, b.hi))


def mem(x, i):
    """Concretization: `x` is in `i` (an empty interval contains nothing)."""
    return And(Implies(i.lo.some, i.lo.val <= x), Implies(i.hi.some, x <= i.hi.val))


def is_empty(i):
    return And(i.lo.some, i.hi.some, i.lo.val > i.hi.val)


def iv_eq(a, b):
    return And(opt_eq(a.lo, b.lo), opt_eq(a.hi, b.hi))


def opt2(a, b, f):
    r = f(a.val, b.val)
    return Opt(And(a.some, b.some, r.some), r.val)


def iv_join(a, b):
    return Iv(
        opt2(a.lo, b.lo, lambda x, y: some(smin(x, y))),
        opt2(a.hi, b.hi, lambda x, y: some(smax(x, y))),
    )


def iv_meet(a, b):
    def side(x, y, pick):
        # (Some(a), Some(b)) => Some(pick(a, b)); (a, None) => a; (None, b) => b
        both = And(x.some, y.some)
        return opt_ite(both, some(pick(x.val, y.val)), opt_ite(Not(y.some), x, y))

    return Iv(side(a.lo, b.lo, smax), side(a.hi, b.hi, smin))


def iv_add(a, b):
    return Iv(opt2(a.lo, b.lo, checked_add), opt2(a.hi, b.hi, checked_add))


def iv_neg(a):
    return Iv(and_then(a.hi, checked_neg), and_then(a.lo, checked_neg))


def iv_sub(a, b):
    return iv_add(a, iv_neg(b))


def iv_mul(a, b, prods):
    """`Iv::mul`; `prods` are the exact 128-bit products a.lo*b.lo, a.lo*b.hi,
    a.hi*b.lo, a.hi*b.hi, so `checked_mul` is `Some` iff a product fits."""
    all4 = And(a.lo.some, a.hi.some, b.lo.some, b.hi.some)
    ps = [checked_of_exact(p) for p in prods]
    any_none = Or(*[Not(p.some) for p in ps])
    mn = smin(smin(smin(ps[0].val, ps[1].val), ps[2].val), ps[3].val)
    mx = smax(smax(smax(ps[0].val, ps[1].val), ps[2].val), ps[3].val)
    bounded = iv_ite(any_none, iv_top(), Iv(some(mn), some(mx)))

    def nonneg(i):
        return And(i.lo.some, i.lo.val >= 0)

    half = iv_ite(And(nonneg(a), nonneg(b)), Iv(some(lit(0, 64)), none(64)), iv_top())
    return iv_ite(all4, bounded, half)


def bounds(i):
    """`bounds`: (lo or MIN, hi or MAX) as i128."""
    lo = If(i.lo.some, SignExt(64, i.lo.val), lit(MIN64, 128))
    hi = If(i.hi.some, SignExt(64, i.hi.val), lit(MAX64, 128))
    return lo, hi


def fits128(x):
    return And(x >= lit(MIN64, 128), x <= lit(MAX64, 128))


OPS = ["Lt", "Le", "Gt", "Ge", "Eq", "Ne"]


def cmp_op(op, x, y):
    return {"Lt": x < y, "Le": x <= y, "Gt": x > y, "Ge": x >= y, "Eq": x == y, "Ne": x != y}[op]


def negate(op):
    return {"Lt": "Ge", "Le": "Gt", "Gt": "Le", "Ge": "Lt", "Eq": "Ne", "Ne": "Eq"}[op]


def flip(op):
    return {"Lt": "Gt", "Le": "Ge", "Gt": "Lt", "Ge": "Le", "Eq": "Eq", "Ne": "Ne"}[op]


class OptBool:
    def __init__(self, some, val):
        self.some = some
        self.val = val


def ob_ite(c, a, b):
    return OptBool(If(c, a.some, b.some), If(c, a.val, b.val))


def ob_none():
    return OptBool(BoolVal(False), BoolVal(False))


def ob(v):
    return OptBool(BoolVal(True), BoolVal(v))


def compare(op, a, b):
    """`compare(op, a, b) -> Option<bool>`."""

    def lt(a, b):
        t = And(a.hi.some, b.lo.some, a.hi.val < b.lo.val)
        f = And(a.lo.some, b.hi.some, a.lo.val >= b.hi.val)
        return ob_ite(t, ob(True), ob_ite(f, ob(False), ob_none()))

    def le(a, b):
        t = And(a.hi.some, b.lo.some, a.hi.val <= b.lo.val)
        f = And(a.lo.some, b.hi.some, a.lo.val > b.hi.val)
        return ob_ite(t, ob(True), ob_ite(f, ob(False), ob_none()))

    if op == "Lt":
        r = lt(a, b)
    elif op == "Le":
        r = le(a, b)
    elif op == "Gt":
        r = lt(b, a)
    elif op == "Ge":
        r = le(b, a)
    elif op == "Eq":
        single = And(a.lo.some, opt_eq(a.lo, a.hi), iv_eq(a, b))
        lab, lba = lt(a, b), lt(b, a)
        r = ob_ite(single, ob(True), ob_ite(Or(And(lab.some, lab.val), And(lba.some, lba.val)), ob(False), ob_none()))
    else:  # Ne
        e = compare("Eq", a, b)
        r = OptBool(e.some, Not(e.val))
    return ob_ite(Or(is_empty(a), is_empty(b)), ob_none(), r)


def refine_with_cur(op, cur, b):
    """`refine_with_cur -> Option<Iv>` as (some, Iv)."""

    def dec(v):
        return and_then(v, lambda x: checked_sub(x, lit(1, 64)))

    def inc(v):
        return and_then(v, lambda x: checked_add(x, lit(1, 64)))

    if op == "Lt":
        return BoolVal(True), Iv(none(64), dec(b.hi))
    if op == "Le":
        return BoolVal(True), Iv(none(64), b.hi)
    if op == "Gt":
        return BoolVal(True), Iv(inc(b.lo), none(64))
    if op == "Ge":
        return BoolVal(True), Iv(b.lo, none(64))
    if op == "Eq":
        return BoolVal(True), b
    k = b.lo.val  # Ne
    singleton = And(b.lo.some, opt_eq(b.lo, b.hi))
    at_lo = And(cur.lo.some, cur.lo.val == k)
    at_hi = And(cur.hi.some, cur.hi.val == k)
    r_lo = Iv(checked_add(k, lit(1, 64)), none(64))
    r_hi = Iv(none(64), checked_sub(k, lit(1, 64)))
    return And(singleton, Or(at_lo, at_hi)), iv_ite(at_lo, r_lo, r_hi)


# ---------------------------------------------------------------------------
# `builtin` and `builtin_may_trap` (prover.rs).


def i64_abs(x):
    """Rust `i64::abs` (release wrap; the `no panic` check proves x != MIN)."""
    return If(x < 0, -x, x)


def builtin_abs_int(a):
    """(guard, Iv) of the `abs_int` arm."""
    l = a.lo.val
    guard = And(a.lo.some, l > KMIN, Not(is_empty(a)))
    hi = opt_ite(And(a.lo.some, a.hi.some), some(smax(i64_abs(l), i64_abs(a.hi.val))), none(64))
    lo = opt_ite(l >= 0, some(l), opt_ite(And(a.hi.some, a.hi.val <= 0), some(-a.hi.val), some(lit(0, 64))))
    return guard, Iv(lo, hi)


def builtin_abs_int_old_guard(a):
    """Pre-fix guard: `Some(l) if l > i64::MIN` (no emptiness test)."""
    return And(a.lo.some, a.lo.val > KMIN)


def builtin_min_int(a, b):
    lo = opt2(a.lo, b.lo, lambda x, y: some(smin(x, y)))
    hi = opt_ite(And(a.hi.some, b.hi.some), some(smin(a.hi.val, b.hi.val)), opt_ite(a.hi.some, a.hi, opt_ite(b.hi.some, b.hi, none(64))))
    return Iv(lo, hi)


def builtin_max_int(a, b):
    lo = opt_ite(And(a.lo.some, b.lo.some), some(smax(a.lo.val, b.lo.val)), opt_ite(a.lo.some, a.lo, opt_ite(b.lo.some, b.lo, none(64))))
    hi = opt2(a.hi, b.hi, lambda x, y: some(smax(x, y)))
    return Iv(lo, hi)


def builtin_quot(a, b):
    """(is_int, Iv): constant fold only when both are singletons; `checked_div`."""
    both = And(a.lo.some, opt_eq(a.lo, a.hi), b.lo.some, opt_eq(b.lo, b.hi))
    p, q = a.lo.val, b.lo.val
    ok = Not(rt_quot_traps(p, q))
    return And(both, ok), iv_konst(p / q)  # z3 `/` on bitvectors is bvsdiv: truncating


def builtin_rem(a, b):
    """(applies, Iv, m) with `m = (b.unsigned_abs() - 1) as i64`."""
    bk = b.lo.val
    applies = And(b.lo.some, opt_eq(b.lo, b.hi), bk != 0)
    ua = If(bk < 0, -bk, bk)  # unsigned_abs as a u64 bit pattern (MIN -> 2^63)
    m = ua - 1  # u64 subtraction (ua >= 1), reinterpreted as i64
    lo = If(And(a.lo.some, a.lo.val >= 0), lit(0, 64), -m)
    hi = If(And(a.hi.some, a.hi.val <= 0), lit(0, 64), m)
    return applies, Iv(some(lo), some(hi)), m


def may_be(i, x):
    lo, hi = bounds(i)
    xv = lit(x, 128)
    return And(lo <= xv, xv <= hi)


def builtin_may_trap(name, a, b):
    if name in ("quot", "rem", "floor_div"):
        return Or(may_be(b, 0), And(may_be(a, MIN64), may_be(b, -1)))
    if name in ("bit_shl", "bit_shr"):
        lo, hi = bounds(b)
        return Or(lo < 0, hi > 63)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Atoms and `Linear` (env.rs). An atom is a 3-bit id, 0 is `Zero`; `rho`
# gives every other id an arbitrary i64 value. Checks over atoms enumerate
# the equality patterns of their atom slots (see `check_atoms`).

ATOM_BITS = 3
ZERO = BitVecVal(0, ATOM_BITS)
C, S, D = 0, 1, 2
TAGS = {C: "Const", S: "Single", D: "Diff"}

_atom_queue = []
_atom_count = [0]
_counting = [False]


def atom_fresh(name):
    """The next atom slot of the pattern being checked."""
    if _counting[0]:
        _atom_count[0] += 1
        return BitVecVal(_atom_count[0] % 5, ATOM_BITS)
    return BitVecVal(_atom_queue.pop(0), ATOM_BITS)


def atom_patterns(n):
    """Canonical equality patterns of `n` slots: 0 is Zero, other labels in
    order of first use (Bell(n + 1) patterns)."""

    def rec(i, top, acc):
        if i == n:
            yield tuple(acc)
            return
        for lab in range(0, top + 2):
            yield from rec(i + 1, max(top, lab), acc + [lab])

    yield from rec(0, 0, [])


class Rho:
    def __init__(self):
        self.vals = [None] + [fresh("rho", 64) for _ in range(4)]

    def __call__(self, a):
        r = exl(0)
        for i in range(4, 0, -1):
            r = If(a == i, ex(self.vals[i]), r)
        return r


def tagv(t):
    return BitVecVal(t, 2)


class Lin:
    """A `Linear`, possibly `None` (`valid` false), with a symbolic tag."""

    def __init__(self, valid, tag, a, b, c):
        self.valid, self.tag, self.a, self.b, self.c = valid, tag, a, b, c


def lin_input(tag, name):
    a = ZERO if tag == C else atom_fresh(name + "_a")
    b = ZERO if tag != D else atom_fresh(name + "_b")
    lin = Lin(BoolVal(True), tagv(tag), a, b, fresh(name + "_c", 128))
    lin.ptag = tag
    return lin


def lin_none():
    return Lin(BoolVal(False), tagv(C), ZERO, ZERO, lit(0, 128))


def lin_ite(cnd, x, y):
    return Lin(If(cnd, x.valid, y.valid), If(cnd, x.tag, y.tag), If(cnd, x.a, y.a), If(cnd, x.b, y.b), tag(If(cnd, x.c, y.c), 128))


def den(rho, l):
    return If(l.tag == C, ex(l.c), If(l.tag == S, rho(l.a) + ex(l.c), rho(l.a) - rho(l.b) + ex(l.c)))


def from_opt(o, tag, a, b):
    """`Some(Linear::Tag(a, b, o?))`: invalid when the checked constant is None."""
    return Lin(o.some, tagv(tag), a, b, o.val)


def lin_neg(l):
    """`Linear::neg`."""
    n = checked_neg(l.c)
    r = lin_ite(l.tag == C, from_opt(n, C, ZERO, ZERO), lin_ite(l.tag == S, from_opt(n, D, ZERO, l.a), from_opt(n, D, l.b, l.a)))
    r.valid = And(l.valid, r.valid)
    return r


def lin_const_op(l, k, f):
    o = f(l.c, k)
    return Lin(And(l.valid, o.some), l.tag, l.a, l.b, o.val)


def lin_add_const(l, k):
    return lin_const_op(l, k, checked_add)


def lin_sub_const(l, k):
    return lin_const_op(l, k, checked_sub)


def first_match(arms, default):
    """Rust `match`: the first arm whose pattern and guard hold."""
    r = default
    for guard, res in reversed(arms):
        r = lin_ite(guard, res, r)
    return r


def lin_add(l, o):
    """`Linear::add` for concrete input tags (`l.ptag`, `o.ptag`)."""
    if o.ptag == C:  # (x, Const(k))
        return lin_add_const(l, o.c)
    if l.ptag == C:  # (Const(k), x)
        return lin_add_const(o, l.c)
    arms = []
    if l.ptag == S and o.ptag == D:  # (Single(a, c1), Diff(x, b, c2)) if a == b
        arms.append((l.a == o.b, from_opt(checked_add(l.c, o.c), S, o.a, ZERO)))
    if l.ptag == D and o.ptag == S:  # (Diff(x, b, c2), Single(a, c1)) if a == b
        arms.append((o.a == l.b, from_opt(checked_add(o.c, l.c), S, l.a, ZERO)))
    if l.ptag == S and o.ptag == D:  # (Single(a, c1), Diff(Zero, b, c2))
        cc = checked_add(l.c, o.c)
        arms.append((o.a == ZERO, lin_ite(l.a == o.b, from_opt(cc, C, ZERO, ZERO), from_opt(cc, D, l.a, o.b))))
    if l.ptag == D and o.ptag == S:  # (Diff(Zero, b, c2), Single(a, c1))
        cc = checked_add(o.c, l.c)
        arms.append((l.a == ZERO, lin_ite(o.a == l.b, from_opt(cc, C, ZERO, ZERO), from_opt(cc, D, o.a, l.b))))
    if l.ptag == D and o.ptag == D:  # (Diff(a1, b1, c1), Diff(a2, b2, c2))
        cc = checked_add(l.c, o.c)
        a1, b1, a2, b2 = l.a, l.b, o.a, o.b
        res = lin_ite(
            And(a1 == b2, a2 == b1),
            from_opt(cc, C, ZERO, ZERO),
            lin_ite(a1 == b2, from_opt(cc, D, a2, b1), lin_ite(a2 == b1, from_opt(cc, D, a1, b2), lin_none())),
        )
        arms.append((BoolVal(True), res))
    return first_match(arms, lin_none())


def lin_sub(l, o):
    """`Linear::sub` for concrete input tags."""
    if o.ptag == C:  # (x, Const(k)) => x.sub_const(k)
        return lin_sub_const(l, o.c)
    if l.ptag == C:  # (Const(k), x) => x.neg()?.add_const(k)
        return lin_add_const(lin_neg(o), l.c)
    arms = []
    if l.ptag == S and o.ptag == S:
        cc = checked_sub(l.c, o.c)
        arms.append((BoolVal(True), lin_ite(l.a == o.a, from_opt(cc, C, ZERO, ZERO), from_opt(cc, D, l.a, o.a))))
    if l.ptag == D and o.ptag == S:  # (Diff(a, b, c1), Single(x, c2)) if a == x
        arms.append((l.a == o.a, from_opt(checked_sub(l.c, o.c), D, ZERO, l.b)))
    if l.ptag == S and o.ptag == D:  # (Single(x, c1), Diff(a, b, c2)) if x == a
        arms.append((l.a == o.a, from_opt(checked_sub(l.c, o.c), S, o.b, ZERO)))
    if l.ptag == D and o.ptag == D:
        cc = checked_sub(l.c, o.c)
        a1, b1, a2, b2 = l.a, l.b, o.a, o.b
        res = lin_ite(
            And(a1 == a2, b1 == b2),
            from_opt(cc, C, ZERO, ZERO),
            lin_ite(a1 == a2, from_opt(cc, D, b2, b1), lin_ite(b1 == b2, from_opt(cc, D, a1, a2), lin_none())),
        )
        arms.append((BoolVal(True), res))
    return first_match(arms, lin_none())


class DiffUb:
    """`env.diff_ub(x, y)` as an oracle whose answers are sound facts:
    `Some(w)` only if `rho(x) - rho(y) <= w` (the `diff_ub *` checks prove
    the real implementation gives only such answers)."""

    def __init__(self, rho):
        self.rho = rho
        self.hyps = []

    def __call__(self, x, y):
        o = Opt(fresh_bool("ub_some"), fresh("ub", 128))
        self.hyps.append(Implies(o.some, self.rho(x) - self.rho(y) <= ex(o.val)))
        return o


class NeqZero:
    """`env.is_neq_zero(a)` as an oracle: true only if `rho(a) != 0`
    (the `is_neq_zero` check proves the real implementation)."""

    def __init__(self, rho):
        self.rho = rho
        self.hyps = []

    def __call__(self, a):
        b = fresh_bool("nz")
        self.hyps.append(Implies(b, self.rho(a) != 0))
        return b


def minus1_minus(c):
    """Rust `-1 - c` on i128 (`checks_queries` proves it never overflows)."""
    return tag(lit(-1, 128) - c, 128)


# ---------------------------------------------------------------------------
# Check harness.

RESULTS = []


def _solve(hyps, goal, timeout_ms):
    s = Solver()
    s.set("timeout", timeout_ms)
    s.add(*hyps)
    s.add(Not(goal))
    return s, s.check()


def _report(name, ok, r, dt, extra=""):
    status = "PASS" if ok else ("FAIL (counterexample)" if r == sat else f"FAIL ({r})")
    print(f"{status:24} {dt:8.2f}s  {name}{extra}", flush=True)
    RESULTS.append((name, "proof", ok))


def _satisfiable(hyps, timeout_ms):
    s = Solver()
    s.set("timeout", timeout_ms)
    s.add(*hyps)
    return s.check() == sat


def _domain(exprs):
    """"int" encoding: the machine-type range of every variable in `exprs`."""
    if not _RANGES:
        return []
    out, seen, stack = [], set(), list(exprs)
    while stack:
        e = stack.pop()
        if e.get_id() in seen:
            continue
        seen.add(e.get_id())
        if is_const(e) and e.decl().kind() == Z3_OP_UNINTERPRETED:
            bits = _RANGES.get(e.decl().name())
            if bits:
                out.append(in_range(e, bits))
        else:
            stack.extend(e.children())
    return out


def check(name, hyps, goal, timeout_ms=900_000):
    """PASS: no counterexample (`hyps and not goal` is unsat) and the
    hypotheses are satisfiable (the claim is not vacuous)."""
    t0 = time.time()
    hyps = hyps + _domain(hyps + [goal])
    s, r = _solve(hyps, goal, timeout_ms)
    if r == unsat and not _satisfiable(hyps, timeout_ms):
        _report(name, False, "vacuous: hypotheses unsatisfiable", time.time() - t0)
        return False
    ok = r == unsat
    _report(name, ok, r, time.time() - t0)
    if r == sat:
        print("    model:", s.model())
    return ok


def check_atoms(name, build, timeout_ms=900_000):
    """Run `build() -> (hyps, goal)` once per equality pattern of its atom
    slots; the hypotheses must be satisfiable under at least one pattern."""
    _counting[0], _atom_count[0] = True, 0
    build()
    _counting[0] = False
    n = _atom_count[0]
    t0 = time.time()
    count = 0
    live = False
    for pat in atom_patterns(n):
        _atom_queue[:] = list(pat)
        hyps, goal = build()
        assert not _atom_queue, name
        hyps = hyps + _domain(hyps + [goal])
        s, r = _solve(hyps, goal, timeout_ms)
        count += 1
        if r != unsat:
            _report(name, False, r, time.time() - t0, f"  [atom pattern {pat}]")
            if r == sat:
                print("    model:", s.model())
            return False
        live = live or _satisfiable(hyps, timeout_ms)
    if not live:
        _report(name, False, "vacuous: hypotheses unsatisfiable", time.time() - t0)
        return False
    _report(name, True, unsat, time.time() - t0, f"  [{count} atom patterns]" if n else "")
    return True


def witness(name, formula, timeout_ms=600_000):
    """Pre-fix defect: `formula` must be satisfiable (a concrete instance)."""
    s = Solver()
    s.set("timeout", timeout_ms)
    s.add(formula)
    t0 = time.time()
    r = s.check()
    ok = r == sat
    status = "WITNESS (sat)" if ok else f"FAIL (witness {r})"
    print(f"{status:24} {time.time() - t0:8.2f}s  {name}", flush=True)
    if ok:
        m = s.model()

        def show(v):
            return v.as_signed_long() if hasattr(v, "as_signed_long") else v

        print("    instance:", sorted(((d.name(), show(m[d])) for d in m.decls()), key=lambda kv: kv[0]))
    RESULTS.append((name, "witness", ok))
    return ok


# ---------------------------------------------------------------------------
# 0. Runtime semantics: evaluator and C runtime agree; product range.


def checks_runtime():
    a, b = fresh("a", 64), fresh("b", 64)
    te, re_ = rt_rem_eval(a, b)
    tc, rc = rt_rem_c(a, b)
    check("runtime: int::rem evaluator == C (trap and value)", [], And(te == tc, Implies(Not(te), re_ == rc)))
    te, fe = rt_floor_mod_eval(a, b)
    tc, fc = rt_floor_mod_c(a, b)
    check("runtime: % (FloorMod) evaluator == C (trap and value)", [], And(te == tc, Implies(Not(te), fe == fc)))
    _, r = rt_rem_eval(a, b)
    check("runtime: FloorMod `r + b` never overflows i64", [b != 0, adjusts(r, b)], checked_add(r, b).some)
    two = lit(2, 64)
    q2, f2, s = ex(a / two), ex(rt_floor_div(a, two)), ex(a)
    check(
        "runtime: int::quot(s, 2) never traps and is the Lean tquot s 2 (tquot_two: rounds toward zero)",
        [],
        And(Not(rt_quot_traps(a, two)), Implies(s >= 0, And(2 * q2 <= s, s <= 2 * q2 + 1)), Implies(s <= 0, And(s <= 2 * q2, 2 * q2 <= s + 1))),
    )
    check("runtime: prelude floor_div(s, 2) never traps and is the Lean floorDiv s 2 (floorDiv_two: rounds down)", [], And(Not(rt_quot_traps(a, two)), 2 * f2 <= s, s < 2 * f2 + 2))
    pa, pb = SignExt(64, a), SignExt(64, b)
    check(
        "runtime: i64 * i64 is exact in i128 (Rust i128 `*` in int_may_overflow, checked_mul)",
        [],
        And(BVMulNoOverflow(pa, pb, True), BVMulNoUnderflow(pa, pb)),
    )


# ---------------------------------------------------------------------------
# 1. Iv transfer functions: value inclusion (empty intervals included).


def corner_lemma(lo1, hi1, lo2, hi2, x, y, prods, pxy):
    """`mul_in_corners` (Lean): x in [lo1, hi1], y in [lo2, hi2] puts the
    exact product between the least and greatest exact corner product."""
    mn = smin(smin(smin(prods[0], prods[1]), prods[2]), prods[3])
    mx = smax(smax(smax(prods[0], prods[1]), prods[2]), prods[3])
    return Implies(And(lo1 <= x, x <= hi1, lo2 <= y, y <= hi2), And(mn <= pxy, pxy <= mx))


def checks_iv():
    a, b = iv_fresh("a"), iv_fresh("b")
    x, y = fresh("x", 64), fresh("y", 64)
    check("Iv::join  x in a or x in b ==> x in join(a, b)", [Or(mem(x, a), mem(x, b))], mem(x, iv_join(a, b)))
    m = iv_meet(a, b)
    check("Iv::meet  x in a and x in b ==> x in meet(a, b)", [mem(x, a), mem(x, b)], mem(x, m))
    check("Iv::meet  exact: x in meet(a, b) ==> x in a and x in b", [mem(x, m)], And(mem(x, a), mem(x, b)))
    s = checked_add(x, y)
    check("Iv::add   x in a, y in b, x + y fits ==> x + y in add(a, b)", [mem(x, a), mem(y, b), s.some], mem(s.val, iv_add(a, b)))
    n = checked_neg(x)
    check("Iv::neg   x in a, -x fits ==> -x in neg(a)", [mem(x, a), n.some], mem(n.val, iv_neg(a)))
    d = checked_sub(x, y)
    check("Iv::sub   x in a, y in b, x - y fits ==> x - y in sub(a, b)", [mem(x, a), mem(y, b), d.some], mem(d.val, iv_sub(a, b)))
    # Iv::mul: products are exact 128-bit values (`runtime: i64 * i64 is exact`).
    prods = [fresh("p", 128) for _ in range(4)]
    pxy = fresh("pxy", 128)
    al, ah, bl, bh = (SignExt(64, v) for v in (a.lo.val, a.hi.val, b.lo.val, b.hi.val))
    hyps = [
        mem(x, a),
        mem(y, b),
        checked_of_exact(pxy).some,  # x * y does not trap
        corner_lemma(al, ah, bl, bh, SignExt(64, x), SignExt(64, y), prods, pxy),
        Implies(And(x >= 0, y >= 0), pxy >= 0),  # Int.mul_nonneg
    ]
    check("Iv::mul   x in a, y in b, x * y fits ==> x * y in mul(a, b)  [lemma: mul_in_corners, Int.mul_nonneg]", hyps, mem(Extract(63, 0, pxy), iv_mul(a, b, prods)))


# ---------------------------------------------------------------------------
# 2. int_may_overflow and the `-x` trap test in `eval`: trap soundness.


def checks_overflow():
    a, b = iv_fresh("a"), iv_fresh("b")
    x, y = fresh("x", 64), fresh("y", 64)
    (al, ah), (bl, bh) = bounds(a), bounds(b)
    no_wrap = And(
        BVAddNoOverflow(al, bl, True), BVAddNoUnderflow(al, bl),
        BVAddNoOverflow(ah, bh, True), BVAddNoUnderflow(ah, bh),
        BVSubNoOverflow(al, bh), BVSubNoUnderflow(al, bh, True),
        BVSubNoOverflow(ah, bl), BVSubNoUnderflow(ah, bl, True),
    )
    check("int_may_overflow: its i128 `+`/`-` never overflow (products: see runtime check)", [], no_wrap)
    for op, f in [("Add", checked_add), ("Sub", checked_sub)]:
        may = Or(Not(fits128(al + bl)), Not(fits128(ah + bh))) if op == "Add" else Or(Not(fits128(al - bh)), Not(fits128(ah - bl)))
        check(f"int_may_overflow({op}) == false, x in a, y in b ==> checked x {op} y does not trap", [Not(may), mem(x, a), mem(y, b)], f(x, y).some)
    # Mul: the four i128 corner products of the bounds are exact.
    prods = [fresh("p", 128) for _ in range(4)]
    pxy = fresh("pxy", 128)
    may = Or(*[Not(fits128(p)) for p in prods])
    hyps = [Not(may), mem(x, a), mem(y, b), corner_lemma(al, ah, bl, bh, SignExt(64, x), SignExt(64, y), prods, pxy)]
    check("int_may_overflow(Mul) == false, x in a, y in b ==> x * y does not trap  [lemma: mul_in_corners]", hyps, fits128(pxy))
    flagged = Or(Not(a.lo.some), a.lo.val == KMIN)
    check("eval Neg: not flagged, x in a ==> -x does not trap", [Not(flagged), mem(x, a)], checked_neg(x).some)


# ---------------------------------------------------------------------------
# 3. compare / refine_with_cur / negate / flip.


def checks_compare():
    a, b = iv_fresh("a"), iv_fresh("b")
    x, y = fresh("x", 64), fresh("y", 64)
    for op in OPS:
        r = compare(op, a, b)
        check(f"compare({op}): Some(v), x in a, y in b ==> (x {op} y) == v", [r.some, mem(x, a), mem(y, b)], cmp_op(op, x, y) == r.val)
    for op in OPS:
        check(f"negate({op}): !(x {op} y) <=> x {negate(op)} y", [], Not(cmp_op(op, x, y)) == cmp_op(negate(op), x, y))
        check(f"flip({op}): x {op} y <=> y {flip(op)} x", [], cmp_op(op, x, y) == cmp_op(flip(op), y, x))
    cur = iv_fresh("cur")
    for op in OPS:
        some_, r = refine_with_cur(op, cur, b)
        check(
            f"refine_with_cur({op}): x in cur, y in b, x {op} y ==> x in cur.meet(r)",
            [some_, mem(x, cur), mem(y, b), cmp_op(op, x, y)],
            mem(x, iv_meet(cur, r)),
        )


# ---------------------------------------------------------------------------
# 4. builtin / builtin_may_trap / `%` in eval.


def checks_builtins():
    a, b = iv_fresh("a"), iv_fresh("b")
    x, y = fresh("x", 64), fresh("y", 64)

    guard, r = builtin_abs_int(a)
    check("builtin abs_int: no panic (l.abs(), h.abs() and -h stay in i64)", [guard], And(a.lo.val != KMIN, Implies(a.hi.some, a.hi.val != KMIN)))
    check("builtin abs_int: x in a, abs(x) does not trap ==> abs(x) in result", [guard, mem(x, a), x != KMIN], mem(i64_abs(x), r))
    witness(
        "pre-fix abs_int: an empty interval [l, MIN] (l > MIN) passes the old guard and h.abs() overflows",
        And(builtin_abs_int_old_guard(a), a.hi.some, a.hi.val == KMIN),
    )
    check("builtin min_int: x in a, y in b ==> min(x, y) in result", [mem(x, a), mem(y, b)], mem(smin(x, y), builtin_min_int(a, b)))
    check("builtin max_int: x in a, y in b ==> max(x, y) in result", [mem(x, a), mem(y, b)], mem(smax(x, y), builtin_max_int(a, b)))
    is_int, r = builtin_quot(a, b)
    check("builtin int::quot: folded ==> x in a, y in b are a.lo, b.lo", [is_int, mem(x, a), mem(y, b)], And(x == a.lo.val, y == b.lo.val))
    check("builtin int::quot: folded ==> quot(a.lo, b.lo) does not trap and is the result", [is_int], And(Not(rt_quot_traps(a.lo.val, b.lo.val)), mem(a.lo.val / b.lo.val, r)))
    applies, r, m = builtin_rem(a, b)
    check("builtin int::rem: `-m` never overflows (0 <= m <= MAX)", [applies], And(m >= 0, checked_neg(m).some))
    rv = fresh("rem", 64)
    check(
        "builtin int::rem: x in a, y in b ==> rem(x, y) in result  [lemma: trem_spec, trem_one]",
        [applies, mem(x, a), mem(y, b), y != 0, rem_lemma(x, y, rv)],
        mem(rv, r),
    )
    for name in ("quot", "rem"):
        t = rt_quot_traps(x, y) if name == "quot" else y == 0
        check(f"builtin_may_trap(int::{name}) == false, x in a, y in b ==> no trap", [Not(builtin_may_trap(name, a, b)), mem(x, a), mem(y, b)], Not(t))
    # Prelude floor_div: traps on `requires b != 0`, quot, rem, or `q - 1`
    # (which `floorDiv_sub_fits` shows stays in i64 whenever it runs).
    q, rv = fresh("q", 64), fresh("rem", 64)
    adj = adjusts(rv, y)
    t = Or(y == 0, rt_quot_traps(x, y), And(adj, Not(checked_sub(q, lit(1, 64)).some)))
    check(
        "builtin_may_trap(floor_div) == false ==> prelude floor_div does not trap  [lemma: floorDiv_sub_fits]",
        [Not(builtin_may_trap("floor_div", a, b)), mem(x, a), mem(y, b), Implies(And(y != 0, adj), q != KMIN)],
        Not(t),
    )
    for name in ("bit_shl", "bit_shr"):
        check(f"builtin_may_trap({name}) == false, n in b ==> 0 <= n < 64 (no trap)", [Not(builtin_may_trap(name, a, b)), mem(y, b)], Not(rt_shift_traps(y)))

    # eval `%`: `prove_pos(b)` (B > 0, see the prove_pos checks) gives no trap,
    # `0 <= x % B <= y.hi - 1` and the edges `0 - E <= 0`, `E - ba <= bc - 1`.
    def mod_build():
        rho = Rho()
        ba = atom_fresh("ba")
        bc = fresh("bc", 128)
        rv = fresh("rem", 64)
        fm = If(adjusts(rv, y), rv + y, rv)
        bc1 = checked_sub(bc, lit(1, 128))
        hyps = [y > 0, mem(y, b), rem_lemma(x, y, rv), rho(ba) + ex(bc) == ex(y), bc1.some]
        hi = and_then(b.hi, lambda v: checked_sub(v, lit(1, 64)))
        goal = And(
            Not(rt_rem_eval(x, y)[0]),
            mem(fm, Iv(some(lit(0, 64)), hi)),
            -ex(fm) <= exl(0),
            ex(fm) - rho(ba) <= ex(bc1.val),
        )
        return hyps, goal

    check_atoms("eval %: B = ba + bc > 0 ==> no trap, x % B in [0, b.hi - 1], edges 0 - E <= 0 and E - ba <= bc - 1  [lemma: trem_spec]", mod_build)


# ---------------------------------------------------------------------------
# 5. Linear algebra: neg / add / sub are exact.


def checks_linear():
    for t in (C, S, D):

        def b_neg(t=t):
            rho = Rho()
            l = lin_input(t, "l")
            r = lin_neg(l)
            return [r.valid], den(rho, r) == -den(rho, l)

        check_atoms(f"Linear::neg({TAGS[t]}) is exact", b_neg)

        def b_addc(t=t):
            rho = Rho()
            l = lin_input(t, "l")
            k = fresh("k", 128)
            r = lin_add_const(l, k)
            return [r.valid], den(rho, r) == den(rho, l) + ex(k)

        check_atoms(f"Linear::add_const({TAGS[t]}) is exact", b_addc)

        def b_subc(t=t):
            rho = Rho()
            l = lin_input(t, "l")
            k = fresh("k", 128)
            r = lin_sub_const(l, k)
            return [r.valid], den(rho, r) == den(rho, l) - ex(k)

        check_atoms(f"Linear::sub_const({TAGS[t]}) is exact", b_subc)
    for t1 in (C, S, D):
        for t2 in (C, S, D):

            def b_add(t1=t1, t2=t2):
                rho = Rho()
                l, o = lin_input(t1, "l"), lin_input(t2, "o")
                r = lin_add(l, o)
                if (t1, t2) == (S, S):
                    # `a + b` has no `Linear` form: the `_ => None` arm.
                    return [], Not(r.valid)
                return [r.valid], den(rho, r) == den(rho, l) + den(rho, o)

            what = "is always None (a + b is not linear here)" if (t1, t2) == (S, S) else "is exact"
            check_atoms(f"Linear::add({TAGS[t1]}, {TAGS[t2]}) {what}", b_add)

            def b_sub(t1=t1, t2=t2):
                rho = Rho()
                l, o = lin_input(t1, "l"), lin_input(t2, "o")
                r = lin_sub(l, o)
                return [r.valid], den(rho, r) == den(rho, l) - den(rho, o)

            check_atoms(f"Linear::sub({TAGS[t1]}, {TAGS[t2]}) is exact", b_sub)
    c1, k = fresh("c1", 128), fresh("k", 128)
    witness("pre-fix Linear::add_const: saturating_add changes the constant (c1 + k leaves i128)", Not(And(BVAddNoOverflow(c1, k, True), BVAddNoUnderflow(c1, k))))


# ---------------------------------------------------------------------------
# 6. Difference-logic environment: add_edge, add_eq, add_neq_zero,
#    is_neq_zero, diff_ub (relaxation, implicit edges, final adjustment).


def checks_diff():
    def relax():
        rho = Rho()
        src, u, v = atom_fresh("src"), atom_fresh("u"), atom_fresh("v")
        du, w = fresh("du", 128), fresh("w", 128)
        cand = checked_add(du, w)
        hyps = [rho(src) - rho(u) <= ex(du), rho(u) - rho(v) <= ex(w), cand.some]
        return hyps, rho(src) - rho(v) <= ex(cand.val)

    check_atoms("diff_ub relaxation: src - u <= du, u - v <= w, du + w checked ==> src - v <= du + w", relax)
    nz = fresh_bool("nz")
    lenv = fresh("len", 64)
    check("diff_ub implicit Len/CharLen edge: 0 - len <= (neq_zero ? -1 : 0)", [lenv >= 0, Implies(nz, lenv != 0)], -ex(lenv) <= If(nz, exl(-1), exl(0)))
    iv = iv_fresh("iv")
    x = fresh("x", 64)
    lo128 = as_i128(iv.lo.val)
    neg_lo = checked_neg(lo128)
    check("diff_ub: -(lo as i128) never overflows", [], neg_lo.some)
    wlo = tag(If(And(neg_lo.val == 0, nz), lit(-1, 128), neg_lo.val), 128)
    check("diff_ub implicit Local lo edge: 0 - x <= w", [iv.lo.some, mem(x, iv), Implies(nz, x != 0)], -ex(x) <= ex(wlo))
    hi128 = as_i128(iv.hi.val)
    whi = tag(If(And(hi128 == 0, nz), lit(-1, 128), hi128), 128)
    check("diff_ub implicit Local hi edge: x - 0 <= w", [iv.hi.some, mem(x, iv), Implies(nz, x != 0)], ex(x) <= ex(whi))

    def final_adj():
        rho = Rho()
        src, dst = atom_fresh("src"), atom_fresh("dst")
        hyps = [rho(src) - rho(dst) <= exl(0), Or(And(src == ZERO, rho(dst) != 0), And(dst == ZERO, rho(src) != 0))]
        return hyps, rho(src) - rho(dst) <= exl(-1)

    check_atoms("diff_ub final adjustment / add_edge: a 0 bound against Zero and a non-zero atom is -1", final_adj)

    def add_eq():
        rho = Rho()
        u, v = atom_fresh("u"), atom_fresh("v")
        k = fresh("k", 128)
        nk = checked_neg(k)
        return [rho(u) - rho(v) == ex(k)], And(rho(u) - rho(v) <= ex(k), Implies(nk.some, rho(v) - rho(u) <= ex(nk.val)))

    check_atoms("add_eq: u - v == k ==> u - v <= k and (if -k exists) v - u <= -k", add_eq)

    def add_nz():
        rho = Rho()
        a = atom_fresh("a")
        w1, w2 = fresh("w1", 128), fresh("w2", 128)
        hyps = [rho(a) != 0]
        goal = And(
            Implies(And(-rho(a) <= ex(w1), w1 <= 0), -rho(a) <= exl(-1)),
            Implies(And(rho(a) <= ex(w2), w2 <= 0), rho(a) <= exl(-1)),
        )
        return hyps, goal

    check_atoms("add_neq_zero: a != 0 and a bound <= 0 against Zero ==> the bound -1 holds", add_nz)

    def is_nz():
        rho = Rho()
        ub = DiffUb(rho)
        a = atom_fresh("a")
        w1, w2 = ub(ZERO, a), ub(a, ZERO)
        fact = fresh_bool("fact")
        verdict = And(a != ZERO, Or(fact, is_some_and(w1, lambda w: w <= -1), is_some_and(w2, lambda w: w <= -1)))
        return ub.hyps + [Implies(fact, rho(a) != 0), verdict], rho(a) != 0

    check_atoms("is_neq_zero: true ==> rho(a) != 0", is_nz)


# ---------------------------------------------------------------------------
# 7. Queries: prove_linear_nonneg / pos / lt, prove_neq_zero, prove_pos,
#    prove_nonneg, prove_lt_len, compare_symbolic.


def prove_linear_nonneg(l, ub):
    if l.ptag == C:
        return l.c >= 0
    if l.ptag == S:
        return is_some_and(ub(ZERO, l.a), lambda w: w <= l.c)
    return is_some_and(ub(l.b, l.a), lambda w: w <= l.c)


def prove_linear_pos(l, ub):
    if l.ptag == C:
        return l.c > 0
    if l.ptag == S:
        return is_some_and(ub(ZERO, l.a), lambda w: w < l.c)
    return is_some_and(ub(l.b, l.a), lambda w: w < l.c)


def prove_linear_lt(lhs, rhs, ub):
    diff = lin_sub(lhs, rhs)
    via_sub = If(
        diff.tag == C,
        diff.c <= -1,
        If(
            diff.tag == S,
            is_some_and(ub(diff.a, ZERO), lambda w: w <= minus1_minus(diff.c)),
            is_some_and(ub(diff.a, diff.b), lambda w: w <= minus1_minus(diff.c)),
        ),
    )
    four = BoolVal(False)
    if lhs.ptag == D and rhs.ptag == D:
        a1, b1, c1, a2, b2, c2 = lhs.a, lhs.b, lhs.c, rhs.a, rhs.b, rhs.c
        d1, d2 = ub(a1, a2), ub(b2, b1)
        cc = checked_sub(c1, c2)
        s12 = checked_add(d1.val, d2.val)
        tot = checked_add(s12.val, cc.val)
        four = And(d1.some, d2.some, cc.some, s12.some, tot.some, tot.val <= -1)
    return If(diff.valid, via_sub, four)


def prove_neq_zero_lin(l, ub, nzq):
    if l.ptag == C:
        return l.c != 0
    if l.ptag == S:
        single = Or(is_some_and(ub(ZERO, l.a), lambda w: w < l.c), is_some_and(ub(l.a, ZERO), lambda w: w <= minus1_minus(l.c)))
        return If(l.c == 0, nzq(l.a), single)
    return Or(is_some_and(ub(l.b, l.a), lambda w: w < l.c), is_some_and(ub(l.a, l.b), lambda w: w <= minus1_minus(l.c)))


def compare_symbolic(op, la, lb, ub, nzq):
    """`compare_symbolic -> Option<bool>`; `ub`/`nzq` are sound oracles."""
    diff = lin_sub(la, lb)
    k = diff.c

    def const_verdict(op):
        return {"Lt": k < 0, "Le": k <= 0, "Gt": k > 0, "Ge": k >= 0, "Eq": k == 0, "Ne": k != 0}[op]

    u = diff.a
    v = If(diff.tag == S, ZERO, diff.b)
    c = diff.c
    rhs = checked_neg(c)
    ub_uv, ub_vu = ub(u, v), ub(v, u)
    le_rhs = is_some_and(ub_uv, lambda w: w <= rhs.val)
    lt_rhs = is_some_and(ub_uv, lambda w: w < rhs.val)
    ge_rhs = is_some_and(ub_vu, lambda w: w <= c)
    gt_rhs = is_some_and(ub_vu, lambda w: w < c)
    nz_u, nz_v = nzq(u), nzq(v)

    def sym(op):
        if op == "Lt":
            return ob_ite(lt_rhs, ob(True), ob_ite(ge_rhs, ob(False), ob_none()))
        if op == "Le":
            return ob_ite(le_rhs, ob(True), ob_ite(gt_rhs, ob(False), ob_none()))
        if op == "Gt":
            return ob_ite(gt_rhs, ob(True), ob_ite(le_rhs, ob(False), ob_none()))
        if op == "Ge":
            return ob_ite(ge_rhs, ob(True), ob_ite(lt_rhs, ob(False), ob_none()))
        if op == "Eq":
            false_ = Or(lt_rhs, gt_rhs, And(v == ZERO, rhs.val == 0, nz_u), And(u == ZERO, rhs.val == 0, nz_v))
            return ob_ite(And(le_rhs, ge_rhs), ob(True), ob_ite(false_, ob(False), ob_none()))
        e = sym("Eq")  # Ne: compare_symbolic(Eq).map(!)
        return OptBool(e.some, Not(e.val))

    const_r = OptBool(BoolVal(True), const_verdict(op))
    sym_r = sym(op)
    sym_r = OptBool(And(rhs.some, sym_r.some), sym_r.val)  # `c.checked_neg()?`
    r = ob_ite(diff.tag == C, const_r, sym_r)
    return OptBool(And(diff.valid, r.some), r.val)


def checks_queries():
    with encoding("bv"):
        c = fresh("c", 128)
        check("`-1 - c` never overflows i128 (it is !c)  [bv]", [], And(BVSubNoOverflow(lit(-1, 128), c), BVSubNoUnderflow(lit(-1, 128), c, True)))
        wv = fresh("w", 128)
        witness(
            "pre-fix prove_linear_pos: `w <= c - 1` wraps for c == i128::MIN (release) and claims value > 0 for value <= 0  [bv]",
            And(c == lit(MIN128, 128), wv <= c - 1, ex(c) + exl(0) <= 0),
        )
    for t in (C, S, D):

        def b_nonneg(t=t):
            rho = Rho()
            ub = DiffUb(rho)
            l = lin_input(t, "l")
            v = prove_linear_nonneg(l, ub)
            return ub.hyps + [v], den(rho, l) >= 0

        check_atoms(f"prove_linear_nonneg({TAGS[t]}): true ==> value >= 0", b_nonneg)

        def b_pos(t=t):
            rho = Rho()
            ub = DiffUb(rho)
            l = lin_input(t, "l")
            v = prove_linear_pos(l, ub)
            return ub.hyps + [v], den(rho, l) > 0

        check_atoms(f"prove_linear_pos({TAGS[t]}): true ==> value > 0", b_pos)

        def b_nz(t=t):
            rho = Rho()
            ub = DiffUb(rho)
            nzq = NeqZero(rho)
            l = lin_input(t, "l")
            v = prove_neq_zero_lin(l, ub, nzq)
            return ub.hyps + nzq.hyps + [v], den(rho, l) != 0

        check_atoms(f"prove_neq_zero({TAGS[t]}): true ==> value != 0", b_nz)
    for t1 in (C, S, D):
        for t2 in (C, S, D):

            def b_lt(t1=t1, t2=t2):
                rho = Rho()
                ub = DiffUb(rho)
                l, o = lin_input(t1, "l"), lin_input(t2, "o")
                v = prove_linear_lt(l, o, ub)
                return ub.hyps + [v], den(rho, l) < den(rho, o)

            check_atoms(f"prove_linear_lt({TAGS[t1]}, {TAGS[t2]}): true ==> lhs < rhs", b_lt)
    for op in OPS:
        for t1 in (C, S, D):
            for t2 in (C, S, D):

                def b_cs(op=op, t1=t1, t2=t2):
                    rho = Rho()
                    ub = DiffUb(rho)
                    nzq = NeqZero(rho)
                    l, o = lin_input(t1, "l"), lin_input(t2, "o")
                    r = compare_symbolic(op, l, o, ub, nzq)
                    return ub.hyps + nzq.hyps + [r.some], cmp_op(op, den(rho, l), den(rho, o)) == r.val

                check_atoms(f"compare_symbolic({op}, {TAGS[t1]}, {TAGS[t2]}): Some(v) ==> (a {op} b) == v", b_cs)
    iv = iv_fresh("iv")
    x = fresh("x", 64)
    check("prove_pos (interval): lo > 0, x in iv ==> x > 0", [iv.lo.some, iv.lo.val > 0, mem(x, iv)], x > 0)
    check("prove_nonneg (interval): lo >= 0, x in iv ==> x >= 0", [iv.lo.some, iv.lo.val >= 0, mem(x, iv)], x >= 0)
    check(
        "prove_neq_zero (interval): lo > 0 or hi < 0, x in iv ==> x != 0",
        [Or(And(iv.lo.some, iv.lo.val > 0), And(iv.hi.some, iv.hi.val < 0)), mem(x, iv)],
        x != 0,
    )
    hi128 = as_i128(iv.hi.val)
    neg_hi = checked_neg(hi128)
    bound = checked_sub(neg_hi.val, lit(1, 128))
    check("prove_lt_len: -(hi as i128) - 1 never overflows", [], And(neg_hi.some, bound.some))

    def lt_len():
        rho = Rho()
        ub = DiffUb(rho)
        lena = atom_fresh("len")
        w = ub(ZERO, lena)
        return ub.hyps + [iv.hi.some, mem(x, iv), w.some, w.val <= bound.val], ex(x) < rho(lena)

    check_atoms("prove_lt_len (interval hi): idx <= hi, 0 - len <= -(hi) - 1 ==> idx < len", lt_len)


# ---------------------------------------------------------------------------
# 8. assume_relational (and the `xs.has(k)` membership in assume).


def checks_assume_relational():
    for t in (S, D):
        for op in OPS:

            def build(t=t, op=op):
                rho = Rho()
                ub = DiffUb(rho)
                diff = lin_input(t, "d")
                u = diff.a
                v = ZERO if t == S else diff.b
                c = diff.c
                # `a op b` with diff = a - b exactly (`Linear::sub` is exact).
                hyps = [cmp_op(op, den(rho, diff), exl(0))]
                rhs = checked_neg(c)
                hyps.append(rhs.some)  # else `return`
                uv = rho(u) - rho(v)
                vu = rho(v) - rho(u)
                if op in ("Lt", "Le", "Gt", "Ge"):
                    w, lhs = {
                        "Lt": (checked_sub(rhs.val, lit(1, 128)), uv),
                        "Le": (some(rhs.val), uv),
                        "Gt": (checked_sub(c, lit(1, 128)), vu),
                        "Ge": (some(c), vu),
                    }[op]
                    return hyps, Implies(w.some, lhs <= ex(w.val))
                if op == "Eq":
                    back = checked_neg(rhs.val)
                    return hyps, And(uv <= ex(rhs.val), Implies(back.some, vu <= ex(back.val)))
                # Ne
                d_uv, d_vu = ub(u, v), ub(v, u)
                e1 = checked_sub(rhs.val, lit(1, 128))
                e2 = checked_sub(c, lit(1, 128))
                r0 = rhs.val == 0
                goal = If(
                    And(v == ZERO, r0),
                    rho(u) != 0,
                    If(
                        And(u == ZERO, r0),
                        rho(v) != 0,
                        And(
                            Implies(And(d_uv.some, d_uv.val == rhs.val, e1.some), uv <= ex(e1.val)),
                            Implies(And(d_vu.some, d_vu.val == c, e2.some), vu <= ex(e2.val)),
                        ),
                    ),
                )
                return hyps + ub.hyps, goal

            check_atoms(f"assume_relational({op}, {TAGS[t]}): every fact added holds", build)

    def has_k():
        rho = Rho()
        u, lenv = atom_fresh("u"), atom_fresh("len")
        cc = fresh("c", 128)
        kval = rho(u) + ex(cc)
        hyps = [exl(0) <= kval, kval < rho(lenv)]
        return hyps, And(-rho(u) <= ex(cc), rho(u) - rho(lenv) <= ex(minus1_minus(cc)))

    check_atoms("assume xs.has(k): edges 0 - u <= c and u - len <= -1 - c hold", has_k)


# ---------------------------------------------------------------------------
# 9. record_div_expr_bounds / record_midpoint_add_bounds.


def checks_division_bounds():
    """The halving arithmetic (`lo <= mid < hi`, `0 <= q < n`) is the Lean
    lemma named in each check; `checks_runtime` ties the Lean `tquot` and
    `floorDiv` by 2 to the runtime's `int::quot` and prelude `floor_div`."""

    def atom_value(rho, name):
        """`(atom, c, value)`: an `as_atom_offset` operand whose i64 value is `atom + c`."""
        a = atom_fresh(name)
        c = fresh("c" + name, 128)
        v = fresh(name, 64)
        return a, c, v, ex(v) == rho(a) + ex(c)

    def lo_lt_hi_from(ub, u, cu, v, cv):
        """`cv.checked_sub(cu).is_some_and(|d| env.diff_ub(u, v).is_some_and(|w| w < d))`."""
        d = checked_sub(cv, cu)
        return And(d.some, is_some_and(ub(u, v), lambda w: w < d.val))

    for is_floor in (False, True):
        tag = "floor_div" if is_floor else "int::quot"
        mid_lemma = "floorDiv_mid" if is_floor else "quot_mid"
        point_lemma = "floorDiv_midpoint" if is_floor else "quot_midpoint"
        self_lemma = "floorDiv_lt_self" if is_floor else "quot_lt_self"

        def halving(is_floor=is_floor):
            rho = Rho()
            ub = DiffUb(rho)
            u, cu, lo, lo_def = atom_value(rho, "lo")
            v, cv, hi, hi_def = atom_value(rho, "hi")
            lo_nonneg = BoolVal(True) if is_floor else is_some_and(ub(ZERO, u), lambda w: w <= cu)
            neg_cu, cv1 = checked_neg(cu), checked_sub(cv, lit(1, 128))
            mid = fresh("mid", 64)  # `quot(lo + hi, 2)` / `floor_div(lo + hi, 2)`
            pre = And(ex(lo) < ex(hi), BoolVal(True) if is_floor else ex(lo) >= 0)
            lemma = Implies(pre, And(ex(lo) <= ex(mid), ex(mid) < ex(hi)))
            lo_lt_hi = lo_lt_hi_from(ub, u, cu, v, cv)  # every `diff_ub` call before reading `ub.hyps`
            hyps = [lo_def, hi_def] + ub.hyps + [lo_lt_hi, lo_nonneg, neg_cu.some, cv1.some, lemma]
            return hyps, And(rho(u) - ex(mid) <= ex(neg_cu.val), ex(mid) - rho(v) <= ex(cv1.val))

        check_atoms(f"record_div_expr_bounds({tag}(lo + hi, 2)): edges u - E <= -cu (lo <= mid), E - v <= cv - 1 (mid < hi)  [lemma: {mid_lemma}]", halving)

        def general():
            rho = Rho()
            ub = DiffUb(rho)
            u, cu, n, n_def = atom_value(rho, "n")
            k, q = fresh("k", 64), fresh("q", 64)
            cu1 = checked_sub(cu, lit(1, 128))
            lemma = Implies(And(n > 0, k >= 2), And(q >= 0, q < n))
            n_pos = is_some_and(ub(ZERO, u), lambda w: w < cu)
            hyps = [n_def] + ub.hyps + [k >= 2, n_pos, cu1.some, lemma]
            return hyps, And(-ex(q) <= exl(0), ex(q) - rho(u) <= ex(cu1.val))

        check_atoms(f"record_div_expr_bounds({tag}(n, k)), n > 0, k >= 2: edges 0 - E <= 0, E - u <= cu - 1  [lemma: {self_lemma}]", general)

        def midpoint():
            rho = Rho()
            ub = DiffUb(rho)
            u, cu, lo, lo_def = atom_value(rho, "lo")
            v, cv, hi, hi_def = atom_value(rho, "hi")
            neg_cu, cv1 = checked_neg(cu), checked_sub(cv, lit(1, 128))
            diff = checked_sub(hi, lo)  # `hi - lo` traps on overflow: then no value
            half = fresh("half", 64)  # `quot(hi - lo, 2)` / `floor_div(hi - lo, 2)`
            lemma = Implies(ex(lo) < ex(hi), And(ex(lo) <= ex(lo) + ex(half), ex(lo) + ex(half) < ex(hi)))
            e = checked_add(lo, half)
            lo_lt_hi = lo_lt_hi_from(ub, u, cu, v, cv)
            hyps = [lo_def, hi_def] + ub.hyps + [lo_lt_hi, diff.some, lemma]
            edges = And(rho(u) - ex(e.val) <= ex(neg_cu.val), ex(e.val) - rho(v) <= ex(cv1.val))
            return hyps, And(e.some, Implies(And(neg_cu.some, cv1.some), edges))

        check_atoms(f"record_midpoint_add_bounds(lo + {tag}(hi - lo, 2)): `+` cannot trap; edges u - E <= -cu, E - v <= cv - 1  [lemma: {point_lemma}]", midpoint)


# ---------------------------------------------------------------------------
# 10. inject_for_bounds (range / indices) and call-site fact transfer.


def checks_loops_and_calls():
    def rng():
        rho = Rho()
        ub = DiffUb(rho)
        u, v = atom_fresh("u"), atom_fresh("v")
        cu, cv = fresh("cu", 128), fresh("cv", 128)
        i = fresh("i", 64)
        lo_w, hi_w = rho(u) + ex(cu), rho(v) + ex(cv)
        hyps = [in_range(lo_w, 64), in_range(hi_w, 64), lo_w <= ex(i), ex(i) < hi_w]  # range(lo, hi): lo <= i < hi
        neg_cu = checked_neg(cu)
        cv1 = checked_sub(cv, lit(1, 128))
        w0u = ub(ZERO, u)
        lo_cs = checked_sub(cu, w0u.val)
        lo_tf = i64_try_from(lo_cs.val)
        iv_lo = opt_ite(u == ZERO, i64_try_from(cu), Opt(And(w0u.some, lo_cs.some, lo_tf.some), lo_tf.val))
        wv0 = ub(v, ZERO)
        hi_ca = checked_add(wv0.val, cv1.val)
        hi_tf = i64_try_from(hi_ca.val)
        iv_hi = opt_ite(v == ZERO, i64_try_from(cv1.val), Opt(And(wv0.some, hi_ca.some, hi_tf.some), hi_tf.val))
        iv_lo = Opt(And(neg_cu.some, iv_lo.some), iv_lo.val)  # only set inside `if let (true, Some(neg_cu))`
        iv_hi = Opt(And(cv1.some, iv_hi.some), iv_hi.val)
        goal = And(
            Implies(neg_cu.some, rho(u) - ex(i) <= ex(neg_cu.val)),
            Implies(cv1.some, ex(i) - rho(v) <= ex(cv1.val)),
            mem(i, Iv(iv_lo, iv_hi)),
        )
        return hyps + ub.hyps, goal

    check_atoms("inject_for_bounds range(lo, hi): edges u - i <= -cu, i - v <= cv - 1, and i in Iv(iv_lo, iv_hi)", rng)
    i, n = fresh("i", 64), fresh("n", 64)
    check("inject_for_bounds indices: 0 <= i < n ==> 0 - i <= 0 and i - n <= -1", [i >= 0, i < n], And(-ex(i) <= exl(0), ex(i) - ex(n) <= exl(-1)))

    def call_single():
        rho = Rho()
        ub = DiffUb(rho)
        u = atom_fresh("u")
        c = fresh("c", 128)
        p = rho(u) + ex(c)  # parameter = argument = u + c
        w1, w2 = ub(ZERO, u), ub(u, ZERO)
        t1, t2 = checked_sub(w1.val, c), checked_add(w2.val, c)
        goal = And(Implies(And(w1.some, t1.some), -p <= ex(t1.val)), Implies(And(w2.some, t2.some), p <= ex(t2.val)))
        return ub.hyps, goal

    check_atoms("call site: 0 - u <= w ==> 0 - p <= w - c; u - 0 <= w ==> p - 0 <= w + c", call_single)

    def call_pair():
        rho = Rho()
        ub = DiffUb(rho)
        uj, uk, ak = atom_fresh("uj"), atom_fresh("uk"), atom_fresh("ak")
        cj, ck = fresh("cj", 128), fresh("ck", 128)
        pj, pk = rho(uj) + ex(cj), rho(uk) + ex(ck)
        w1, w2, w3 = ub(uj, uk), ub(uj, ak), ub(ak, uj)
        dc = checked_sub(cj, ck)
        t3 = checked_add(w1.val, dc.val)
        t4 = checked_add(w2.val, cj)
        t5 = checked_sub(w3.val, cj)
        goal = And(
            Implies(And(w1.some, dc.some, t3.some), pj - pk <= ex(t3.val)),
            Implies(And(w2.some, t4.some), pj - rho(ak) <= ex(t4.val)),
            Implies(And(w3.some, t5.some), rho(ak) - pj <= ex(t5.val)),
        )
        return ub.hyps, goal

    check_atoms("call site pairs: uj - uk, uj - Len(ak), Len(ak) - uj bounds move to the parameters", call_pair)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 11. Mutants: deliberately wrong variants of the code above (one step off
#     in each direction that would matter) must each get a counterexample,
#     so the encoding is not vacuous and the checks above can fail.


def mutant(name, build, timeout_ms=600_000):
    """Some atom pattern of `build() -> (hyps, goal)` must be refuted."""
    _counting[0], _atom_count[0] = True, 0
    build()
    _counting[0] = False
    t0 = time.time()
    for pat in atom_patterns(_atom_count[0]):
        _atom_queue[:] = list(pat)
        hyps, goal = build()
        hyps = hyps + _domain(hyps + [goal])
        s, r = _solve(hyps, goal, timeout_ms)
        if r == sat:
            print(f"{'MUTANT killed (sat)':24} {time.time() - t0:8.2f}s  {name}  [atom pattern {pat}]", flush=True)
            RESULTS.append((name, "mutant", True))
            return True
    print(f"{'FAIL (mutant survived)':24} {time.time() - t0:8.2f}s  {name}", flush=True)
    RESULTS.append((name, "mutant", False))
    return False


def checks_mutants():
    def pos_le():
        rho = Rho()
        ub = DiffUb(rho)
        l = lin_input(S, "l")
        v = is_some_and(ub(ZERO, l.a), lambda w: w <= l.c)  # real code: `w < c`
        return ub.hyps + [v], den(rho, l) > 0

    mutant("prove_linear_pos(Single) with `w <= c` (claims a value > 0 that can be 0)", pos_le)

    def lt_four_le0():
        rho = Rho()
        ub = DiffUb(rho)
        l, o = lin_input(D, "l"), lin_input(D, "o")
        d1, d2 = ub(l.a, o.a), ub(o.b, l.b)
        cc = checked_sub(l.c, o.c)
        s12 = checked_add(d1.val, d2.val)
        tot = checked_add(s12.val, cc.val)
        four = And(d1.some, d2.some, cc.some, s12.some, tot.some, tot.val <= 0)  # real code: `<= -1`
        return ub.hyps + [four], den(rho, l) < den(rho, o)

    mutant("prove_linear_lt four-atom form with `<= 0` (claims lhs < rhs at lhs == rhs)", lt_four_le0)

    def assume_lt_tight():
        rho = Rho()
        diff = lin_input(D, "d")
        rhs = checked_neg(diff.c)
        w = checked_sub(rhs.val, lit(2, 128))  # real code: `rhs - 1`
        return [den(rho, diff) < 0, rhs.some], Implies(w.some, rho(diff.a) - rho(diff.b) <= ex(w.val))

    mutant("assume_relational(Lt) adding `u - v <= -c - 2` (one tighter than a < b gives)", assume_lt_tight)

    def midpoint_tight():
        rho = Rho()
        ub = DiffUb(rho)
        v = atom_fresh("hi")
        cv = fresh("chi", 128)
        e = fresh("mid", 64)
        hi = rho(v) + ex(cv)
        cv2 = checked_sub(cv, lit(2, 128))  # real code: `cv - 1`
        return [in_range(hi, 64), ex(e) < hi, cv2.some], ex(e) - rho(v) <= ex(cv2.val)

    mutant("record_midpoint_add_bounds with `E - v <= cv - 2` (mid can be hi - 1)", midpoint_tight)

    def call_pair_sign():
        rho = Rho()
        ub = DiffUb(rho)
        uj, uk = atom_fresh("uj"), atom_fresh("uk")
        cj, ck = fresh("cj", 128), fresh("ck", 128)
        w1 = ub(uj, uk)
        t3 = checked_add(w1.val, checked_add(cj, ck).val)  # real code: `cj - ck`
        pj, pk = rho(uj) + ex(cj), rho(uk) + ex(ck)
        return ub.hyps + [w1.some, checked_add(cj, ck).some, t3.some], pj - pk <= ex(t3.val)

    mutant("call-site pair transfer with `w + cj + ck` (wrong sign of ck)", call_pair_sign)


# Each group and its encoding. The difference-logic groups use only `+`,
# `-`, negation, comparisons and `checked_*` on i64/i128: "int" decides them
# in seconds, where bit-blasting sums of four 128-bit terms takes hours.
GROUPS = (
    (checks_runtime, "bv"),
    (checks_iv, "bv"),
    (checks_overflow, "bv"),
    (checks_compare, "bv"),
    (checks_builtins, "bv"),
    (checks_linear, "bv"),
    (checks_diff, "int"),
    (checks_queries, "int"),
    (checks_assume_relational, "int"),
    (checks_division_bounds, "int"),
    (checks_loops_and_calls, "int"),
    (checks_mutants, "int"),
)


def main():
    """Usage: verify_prover_bv.py [--bv] [group ...]
    `--bv` runs every group in the bitvector encoding (slow: hours)."""
    t0 = time.time()
    args = sys.argv[1:]
    force_bv = "--bv" in args
    only = {a for a in args if a != "--bv"}
    unknown = only - {g.__name__ for g, _ in GROUPS}
    if unknown:
        print("unknown groups:", ", ".join(sorted(unknown)))
        return 2
    for group, mode in GROUPS:
        if only and group.__name__ not in only:
            continue
        mode = "bv" if force_bv else mode
        print(f"== {group.__name__} ({mode} encoding)", flush=True)
        with encoding(mode):
            group()
    if not RESULTS:
        sys.exit("no Z3 checks ran")
    failed = [n for n, _, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS)} checks, {len(RESULTS) - len(failed)} as expected, {len(failed)} failed ({time.time() - t0:.1f}s)")
    for n in failed:
        print("FAILED:", n)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
