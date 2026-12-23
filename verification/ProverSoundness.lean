/-!
# Soundness of the Ker contract prover's arithmetic reasoning

Standalone Lean 4 (core `Init` only: no Mathlib, no Lake). Check with

    (cd verification && lean -DwarningAsError=true ProverSoundness.lean)

For the complete declaration audit and Z3 gate, see verification/README.md.

It must exit 0 with no warnings. The `#print axioms` audit at the end shows
every main theorem rests only on Lean's built-in axioms (`propext`,
`Classical.choice`, `Quot.sound`): no placeholder proofs, no custom axioms.

This file models `src/contracts/env.rs` and the `builtin`/`builtin_may_trap`
transfer functions of `src/contracts/prover.rs` over mathematical integers,
with `i64` values as integers in `[MIN, MAX]` and every Rust `checked_*`
operation as `some` exactly when the exact result is in range. Ker's runtime
operations (`int::quot`, `int::rem`, `%`, the prelude `floor_div`, shifts)
are modelled as the evaluator (`src/eval/builtins.rs`) and the C runtime
(`kt_i64_*` in `runtime/runtime_v2.c`) define them; the companion Z3 script
`scripts/verify_prover_bv.py` checks those two agree bit for bit and checks
the same transfer functions over 64-bit bitvectors.

Every transfer theorem covers both halves of soundness:

* value inclusion: a value the program computes lies in the abstract result;
* trap soundness: when the prover says an operation cannot trap, it cannot.

Empty intervals (`lo > hi`, produced in dead branches) contain no value
(`mem_of_isEmpty`), so every inclusion theorem holds of them vacuously; the
`abs_int` guard theorem shows the guard rejects them before `h.abs()` could
overflow.
-/

namespace KerProver

/-! ## Machine integers -/

def MIN : Int := -9223372036854775808
def MAX : Int := 9223372036854775807

/-- `x` is an `i64`. -/
def Fits (x : Int) : Prop := MIN ≤ x ∧ x ≤ MAX

/-- A Rust `checked_*` result: `some` exactly when the exact result fits. -/
def ckd (x : Int) : Option Int := if MIN ≤ x ∧ x ≤ MAX then some x else none

def checkedAdd (a b : Int) : Option Int := ckd (a + b)
def checkedSub (a b : Int) : Option Int := ckd (a - b)
def checkedNeg (a : Int) : Option Int := ckd (-a)
def checkedMul (a b : Int) : Option Int := ckd (a * b)

theorem ckd_some {x r : Int} (h : ckd x = some r) : r = x ∧ Fits x := by
  unfold ckd at h
  split at h
  · cases h; exact ⟨rfl, by unfold Fits; omega⟩
  · cases h

theorem ckd_of_fits {x : Int} (h : Fits x) : ckd x = some x := by
  unfold ckd Fits at *
  simp [h]

/-! ## Intervals (`Iv`) -/

/-- `Iv { lo, hi }`; `none` is unbounded. -/
structure Iv where
  lo : Option Int
  hi : Option Int
deriving DecidableEq

def Iv.top : Iv := ⟨none, none⟩

/-- Concretization: the values the interval stands for. -/
def Iv.mem (i : Iv) (x : Int) : Prop :=
  (∀ l, i.lo = some l → l ≤ x) ∧ (∀ h, i.hi = some h → x ≤ h)

/-- Both bounds are `i64`s (as they are in Rust). -/
def Iv.WF (i : Iv) : Prop :=
  (∀ l, i.lo = some l → Fits l) ∧ (∀ h, i.hi = some h → Fits h)

def Iv.isEmpty (i : Iv) : Bool :=
  match i.lo, i.hi with
  | some l, some h => decide (l > h)
  | _, _ => false

theorem mem_of_isEmpty {i : Iv} {x : Int} (he : i.isEmpty = true) : ¬ i.mem x := by
  intro ⟨hl, hh⟩
  unfold Iv.isEmpty at he
  split at he
  · rename_i l h hlo hhi
    have := hl l hlo
    have := hh h hhi
    simp at he
    omega
  · cases he

theorem mem_top (x : Int) : Iv.top.mem x := by
  unfold Iv.mem Iv.top; simp

def opt2 (a b : Option Int) (f : Int → Int → Option Int) : Option Int :=
  match a, b with
  | some x, some y => f x y
  | _, _ => none

def Iv.join (a b : Iv) : Iv :=
  ⟨(match a.lo, b.lo with
    | some x, some y => some (min x y)
    | _, _ => none),
   (match a.hi, b.hi with
    | some x, some y => some (max x y)
    | _, _ => none)⟩

def Iv.meet (a b : Iv) : Iv :=
  ⟨(match a.lo, b.lo with
    | some x, some y => some (max x y)
    | x, none => x
    | none, y => y),
   (match a.hi, b.hi with
    | some x, some y => some (min x y)
    | x, none => x
    | none, y => y)⟩

def Iv.add (a b : Iv) : Iv := ⟨opt2 a.lo b.lo checkedAdd, opt2 a.hi b.hi checkedAdd⟩

def Iv.neg (a : Iv) : Iv := ⟨a.hi.bind checkedNeg, a.lo.bind checkedNeg⟩

def Iv.sub (a b : Iv) : Iv := a.add b.neg

/-- The four-corner rule of `Iv::mul` (all four bounds known). -/
def cornerMul (a' b' c' d' : Int) : Iv :=
  match checkedMul a' c', checkedMul a' d', checkedMul b' c', checkedMul b' d' with
  | some p1, some p2, some p3, some p4 =>
    ⟨some (min (min (min p1 p2) p3) p4), some (max (max (max p1 p2) p3) p4)⟩
  | _, _, _, _ => Iv.top

/-- `i.lo.map(|l| l >= 0).unwrap_or(false)`. -/
def Iv.nonneg (i : Iv) : Bool :=
  match i.lo with
  | some l => decide (l ≥ 0)
  | none => false

/-- `Iv::mul`: corner products when all four bounds are known (`TOP` if one
overflows), else sign reasoning for half-bounded intervals. -/
def Iv.mul (a b : Iv) : Iv :=
  match a.lo, a.hi, b.lo, b.hi with
  | some a', some b', some c', some d' => cornerMul a' b' c' d'
  | _, _, _, _ => if a.nonneg && b.nonneg then ⟨some 0, none⟩ else Iv.top

/-! ### join / meet -/

theorem join_sound {a b : Iv} {x : Int} (h : a.mem x ∨ b.mem x) : (a.join b).mem x := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  unfold Iv.join Iv.mem at *
  simp only at h ⊢
  constructor
  · intro l hlo
    cases alo <;> cases blo <;> simp only [reduceCtorEq, Option.some.injEq] at hlo
    rename_i p q
    subst hlo
    rcases h with ⟨hl, _⟩ | ⟨hl, _⟩
    · have := hl p rfl; omega
    · have := hl q rfl; omega
  · intro u hhi
    cases ahi <;> cases bhi <;> simp only [reduceCtorEq, Option.some.injEq] at hhi
    rename_i p q
    subst hhi
    rcases h with ⟨_, hh⟩ | ⟨_, hh⟩
    · have := hh p rfl; omega
    · have := hh q rfl; omega

theorem meet_sound {a b : Iv} {x : Int} (ha : a.mem x) (hb : b.mem x) : (a.meet b).mem x := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  obtain ⟨hal, hah⟩ := ha
  obtain ⟨hbl, hbh⟩ := hb
  simp only at hal hah hbl hbh
  unfold Iv.meet Iv.mem
  simp only
  constructor
  · intro l hlo
    cases alo <;> cases blo <;> simp only [reduceCtorEq, Option.some.injEq] at hlo <;> subst hlo
    · exact hbl _ rfl
    · exact hal _ rfl
    · rename_i p q
      have := hal p rfl
      have := hbl q rfl
      omega
  · intro u hhi
    cases ahi <;> cases bhi <;> simp only [reduceCtorEq, Option.some.injEq] at hhi <;> subst hhi
    · exact hbh _ rfl
    · exact hah _ rfl
    · rename_i p q
      have := hah p rfl
      have := hbh q rfl
      omega

/-- `meet` is exact: it keeps only values of both intervals. -/
theorem meet_exact {a b : Iv} {x : Int} (h : (a.meet b).mem x) : a.mem x ∧ b.mem x := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  obtain ⟨hl, hh⟩ := h
  unfold Iv.meet at hl hh
  simp only at hl hh
  refine ⟨⟨fun l hlo => ?_, fun u hhi => ?_⟩, ⟨fun l hlo => ?_, fun u hhi => ?_⟩⟩
  · simp only at hlo
    subst hlo
    cases blo with
    | none => exact hl l rfl
    | some q => have := hl (max l q) rfl; omega
  · simp only at hhi
    subst hhi
    cases bhi with
    | none => exact hh u rfl
    | some q => have := hh (min u q) rfl; omega
  · simp only at hlo
    subst hlo
    cases alo with
    | none => exact hl l rfl
    | some q => have := hl (max q l) rfl; omega
  · simp only at hhi
    subst hhi
    cases ahi with
    | none => exact hh u rfl
    | some q => have := hh (min q u) rfl; omega

/-! ### add / neg / sub -/

theorem opt2_add_lo {p q : Option Int} {x y : Int}
    (hp : ∀ l, p = some l → l ≤ x) (hq : ∀ l, q = some l → l ≤ y) :
    ∀ l, opt2 p q checkedAdd = some l → l ≤ x + y := by
  intro l h
  cases p <;> cases q <;> simp [opt2] at h
  rename_i a b
  have ⟨e, _⟩ := ckd_some h
  have := hp a rfl
  have := hq b rfl
  omega

theorem opt2_add_hi {p q : Option Int} {x y : Int}
    (hp : ∀ u, p = some u → x ≤ u) (hq : ∀ u, q = some u → y ≤ u) :
    ∀ u, opt2 p q checkedAdd = some u → x + y ≤ u := by
  intro u h
  cases p <;> cases q <;> simp [opt2] at h
  rename_i a b
  have ⟨e, _⟩ := ckd_some h
  have := hp a rfl
  have := hq b rfl
  omega

/-- `x + y` (when it does not trap) lies in `a.add b`. -/
theorem add_sound {a b : Iv} {x y : Int} (ha : a.mem x) (hb : b.mem y) : (a.add b).mem (x + y) :=
  ⟨opt2_add_lo ha.1 hb.1, opt2_add_hi ha.2 hb.2⟩

/-- `-x` (when it does not trap) lies in `a.neg`. -/
theorem neg_sound {a : Iv} {x : Int} (ha : a.mem x) : a.neg.mem (-x) := by
  rcases a with ⟨lo, hi⟩
  obtain ⟨hl, hh⟩ := ha
  unfold Iv.neg Iv.mem
  simp only at hl hh ⊢
  constructor
  · intro l h
    cases hi <;> simp [Option.bind] at h
    rename_i u
    have ⟨e, _⟩ := ckd_some h
    have := hh u rfl
    omega
  · intro u h
    cases lo <;> simp [Option.bind] at h
    rename_i l
    have ⟨e, _⟩ := ckd_some h
    have := hl l rfl
    omega

theorem sub_sound {a b : Iv} {x y : Int} (ha : a.mem x) (hb : b.mem y) : (a.sub b).mem (x - y) := by
  have := add_sound ha (neg_sound hb)
  unfold Iv.sub
  rwa [Int.sub_eq_add_neg]

/-! ### mul -/

/-- `x * y` lies between the least and greatest corner products. -/
theorem mul_in_corners {a b c d x y : Int} (hax : a ≤ x) (hxb : x ≤ b) (hcy : c ≤ y) (hyd : y ≤ d) :
    min (min (min (a * c) (a * d)) (b * c)) (b * d) ≤ x * y ∧
    x * y ≤ max (max (max (a * c) (a * d)) (b * c)) (b * d) := by
  have h1 : (a * y ≤ x * y ∧ x * y ≤ b * y) ∨ (b * y ≤ x * y ∧ x * y ≤ a * y) := by
    rcases Int.le_total 0 y with hy | hy
    · exact Or.inl ⟨Int.mul_le_mul_of_nonneg_right hax hy, Int.mul_le_mul_of_nonneg_right hxb hy⟩
    · exact Or.inr ⟨Int.mul_le_mul_of_nonpos_right hxb hy, Int.mul_le_mul_of_nonpos_right hax hy⟩
  have h2 : (a * c ≤ a * y ∧ a * y ≤ a * d) ∨ (a * d ≤ a * y ∧ a * y ≤ a * c) := by
    rcases Int.le_total 0 a with ha | ha
    · exact Or.inl ⟨Int.mul_le_mul_of_nonneg_left hcy ha, Int.mul_le_mul_of_nonneg_left hyd ha⟩
    · exact Or.inr ⟨Int.mul_le_mul_of_nonpos_left ha hyd, Int.mul_le_mul_of_nonpos_left ha hcy⟩
  have h3 : (b * c ≤ b * y ∧ b * y ≤ b * d) ∨ (b * d ≤ b * y ∧ b * y ≤ b * c) := by
    rcases Int.le_total 0 b with hb | hb
    · exact Or.inl ⟨Int.mul_le_mul_of_nonneg_left hcy hb, Int.mul_le_mul_of_nonneg_left hyd hb⟩
    · exact Or.inr ⟨Int.mul_le_mul_of_nonpos_left hb hyd, Int.mul_le_mul_of_nonpos_left hb hcy⟩
  omega

theorem cornerMul_sound {a' b' c' d' x y : Int} (hax : a' ≤ x) (hxb : x ≤ b') (hcy : c' ≤ y) (hyd : y ≤ d') :
    (cornerMul a' b' c' d').mem (x * y) := by
  have hc := mul_in_corners hax hxb hcy hyd
  unfold cornerMul
  cases h1 : checkedMul a' c' <;> cases h2 : checkedMul a' d' <;> cases h3 : checkedMul b' c' <;>
    cases h4 : checkedMul b' d' <;> simp only <;> first | exact mem_top _ | skip
  obtain ⟨rfl, -⟩ := ckd_some h1
  obtain ⟨rfl, -⟩ := ckd_some h2
  obtain ⟨rfl, -⟩ := ckd_some h3
  obtain ⟨rfl, -⟩ := ckd_some h4
  refine ⟨fun l h => ?_, fun u h => ?_⟩ <;> simp only [Option.some.injEq] at h <;> subst h <;> omega

/-- `x * y` (when it does not trap) lies in `a.mul b`. -/
theorem mul_sound {a b : Iv} {x y : Int} (ha : a.mem x) (hb : b.mem y) : (a.mul b).mem (x * y) := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  obtain ⟨hal, hah⟩ := ha
  obtain ⟨hbl, hbh⟩ := hb
  simp only at hal hah hbl hbh
  have half : (Iv.nonneg ⟨alo, ahi⟩ && Iv.nonneg ⟨blo, bhi⟩) = true → (⟨some 0, none⟩ : Iv).mem (x * y) := by
    intro hn
    refine ⟨fun l h => ?_, fun u h => by cases h⟩
    simp only [Option.some.injEq] at h
    subst h
    cases alo <;> cases blo <;> simp [Iv.nonneg] at hn
    rename_i p q
    exact Int.mul_nonneg (by have := hal p rfl; omega) (by have := hbl q rfl; omega)
  rcases alo with _ | a' <;> rcases ahi with _ | b' <;> rcases blo with _ | c' <;> rcases bhi with _ | d' <;>
    simp only [Iv.mul] <;>
    first
    | exact cornerMul_sound (hal _ rfl) (hah _ rfl) (hbl _ rfl) (hbh _ rfl)
    | (split
       · rename_i hn; exact half hn
       · exact mem_top _)

/-! ## `int_may_overflow` and the `-x` trap test: trap soundness -/

inductive Arith | add | sub | mul

/-- `bounds(i)`: unbounded ends are the extremes of `Int`. -/
def bounds (i : Iv) : Int × Int := (i.lo.getD MIN, i.hi.getD MAX)

def fits (x : Int) : Bool := decide (MIN ≤ x ∧ x ≤ MAX)

def intMayOverflow : Arith → Iv → Iv → Bool
  | .add, a, b => !fits ((bounds a).1 + (bounds b).1) || !fits ((bounds a).2 + (bounds b).2)
  | .sub, a, b => !fits ((bounds a).1 - (bounds b).2) || !fits ((bounds a).2 - (bounds b).1)
  | .mul, a, b =>
    let (al, ah) := bounds a
    let (bl, bh) := bounds b
    !fits (al * bl) || !fits (al * bh) || !fits (ah * bl) || !fits (ah * bh)

def Arith.eval : Arith → Int → Int → Int
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y

theorem bounds_mem {i : Iv} {x : Int} (h : i.mem x) (hx : Fits x) : (bounds i).1 ≤ x ∧ x ≤ (bounds i).2 := by
  rcases i with ⟨lo, hi⟩
  unfold bounds Fits MIN MAX at *
  obtain ⟨hl, hh⟩ := h
  constructor
  · cases lo <;> simp
    · omega
    · exact hl _ rfl
  · cases hi <;> simp
    · omega
    · exact hh _ rfl

/-- `int_may_overflow(op, a, b) == false` ⇒ checked `x op y` cannot trap. -/
theorem intMayOverflow_sound (op : Arith) {a b : Iv} {x y : Int} (ha : a.mem x) (hb : b.mem y)
    (hx : Fits x) (hy : Fits y) (hno : intMayOverflow op a b = false) : Fits (op.eval x y) := by
  have ⟨hxl, hxh⟩ := bounds_mem ha hx
  have ⟨hyl, hyh⟩ := bounds_mem hb hy
  cases op <;> simp [intMayOverflow, fits, Arith.eval] at hno ⊢
  · unfold Fits; omega
  · unfold Fits; omega
  · have hc := mul_in_corners hxl hxh hyl hyh
    unfold Fits; omega

/-- `eval` flags `-x` unless `a.lo = some l` with `l ≠ MIN`; unflagged ⇒ `-x` fits. -/
theorem neg_trap_sound {a : Iv} {x : Int} (hw : a.WF) (ha : a.mem x) (hx : Fits x) {l : Int}
    (hl : a.lo = some l) (hne : l ≠ MIN) : Fits (-x) := by
  have := ha.1 l hl
  have := hw.1 l hl
  unfold Fits MIN MAX at *
  omega

/-! ## `compare`, `negate`, `flip`, `refine_with_cur` -/

inductive Op | lt | le | gt | ge | eq | ne

def Op.eval : Op → Int → Int → Bool
  | .lt, x, y => decide (x < y)
  | .le, x, y => decide (x ≤ y)
  | .gt, x, y => decide (x > y)
  | .ge, x, y => decide (x ≥ y)
  | .eq, x, y => decide (x = y)
  | .ne, x, y => decide (x ≠ y)

def Op.negate : Op → Op
  | .lt => .ge | .le => .gt | .gt => .le | .ge => .lt | .eq => .ne | .ne => .eq

def Op.flip : Op → Op
  | .lt => .gt | .le => .ge | .gt => .lt | .ge => .le | .eq => .eq | .ne => .ne

theorem negate_sound (op : Op) (x y : Int) : op.negate.eval x y = !op.eval x y := by
  cases op <;> simp only [Op.negate, Op.eval, ← decide_not, decide_eq_decide] <;> omega

theorem flip_sound (op : Op) (x y : Int) : op.flip.eval y x = op.eval x y := by
  cases op <;> simp only [Op.flip, Op.eval, decide_eq_decide] <;> omega

/-- `lt` in `compare`: `a < b` definitely when `a.hi < b.lo`, definitely
not when `a.lo >= b.hi`. -/
def ltF (a b : Iv) : Option Bool :=
  match a.lo, b.hi with
  | some al, some bh => if al ≥ bh then some false else none
  | _, _ => none

def ltI (a b : Iv) : Option Bool :=
  match a.hi, b.lo with
  | some ah, some bl => if ah < bl then some true else ltF a b
  | _, _ => ltF a b

/-- `le` in `compare`. -/
def leF (a b : Iv) : Option Bool :=
  match a.lo, b.hi with
  | some al, some bh => if al > bh then some false else none
  | _, _ => none

def leI (a b : Iv) : Option Bool :=
  match a.hi, b.lo with
  | some ah, some bl => if ah ≤ bl then some true else leF a b
  | _, _ => leF a b

def compareEq (a b : Iv) : Option Bool :=
  if a.lo.isSome && a.lo == a.hi && a == b then some true
  else if ltI a b == some true || ltI b a == some true then some false
  else none

def compare (op : Op) (a b : Iv) : Option Bool :=
  if a.isEmpty || b.isEmpty then none else
  match op with
  | .lt => ltI a b
  | .le => leI a b
  | .gt => ltI b a
  | .ge => leI b a
  | .eq => compareEq a b
  | .ne => (compareEq a b).map (!·)

theorem ltF_sound {a b : Iv} {x y : Int} {r : Bool} (ha : a.mem x) (hb : b.mem y)
    (h : ltF a b = some r) : decide (x < y) = r := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  unfold ltF at h
  cases alo <;> cases bhi <;> simp only [reduceCtorEq] at h
  rename_i p q
  split at h
  · simp only [Option.some.injEq] at h
    subst h
    have := ha.1 p rfl
    have := hb.2 q rfl
    simp only [decide_eq_false_iff_not]
    omega
  · cases h

theorem ltI_sound {a b : Iv} {x y : Int} {r : Bool} (ha : a.mem x) (hb : b.mem y)
    (h : ltI a b = some r) : decide (x < y) = r := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  unfold ltI at h
  cases ahi <;> cases blo <;> simp only at h <;> first | exact ltF_sound ha hb h | skip
  rename_i p q
  split at h
  · simp only [Option.some.injEq] at h
    subst h
    have := ha.2 p rfl
    have := hb.1 q rfl
    simp only [decide_eq_true_eq]
    omega
  · exact ltF_sound ha hb h

theorem leF_sound {a b : Iv} {x y : Int} {r : Bool} (ha : a.mem x) (hb : b.mem y)
    (h : leF a b = some r) : decide (x ≤ y) = r := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  unfold leF at h
  cases alo <;> cases bhi <;> simp only [reduceCtorEq] at h
  rename_i p q
  split at h
  · simp only [Option.some.injEq] at h
    subst h
    have := ha.1 p rfl
    have := hb.2 q rfl
    simp only [decide_eq_false_iff_not]
    omega
  · cases h

theorem leI_sound {a b : Iv} {x y : Int} {r : Bool} (ha : a.mem x) (hb : b.mem y)
    (h : leI a b = some r) : decide (x ≤ y) = r := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  unfold leI at h
  cases ahi <;> cases blo <;> simp only at h <;> first | exact leF_sound ha hb h | skip
  rename_i p q
  split at h
  · simp only [Option.some.injEq] at h
    subst h
    have := ha.2 p rfl
    have := hb.1 q rfl
    simp only [decide_eq_true_eq]
    omega
  · exact leF_sound ha hb h

theorem compareEq_sound {a b : Iv} {x y : Int} {r : Bool} (ha : a.mem x) (hb : b.mem y)
    (h : compareEq a b = some r) : decide (x = y) = r := by
  unfold compareEq at h
  split at h
  · rename_i hs
    simp only [Option.some.injEq] at h
    subst h
    simp only [Bool.and_eq_true, beq_iff_eq] at hs
    obtain ⟨⟨hsome, hlh⟩, hab⟩ := hs
    subst hab
    rcases a with ⟨lo, hi⟩
    simp only at hsome hlh
    cases lo with
    | none => simp at hsome
    | some k =>
      subst hlh
      have := ha.1 k rfl
      have := ha.2 k rfl
      have := hb.1 k rfl
      have := hb.2 k rfl
      simp; omega
  · split at h
    · rename_i hn
      simp only [Option.some.injEq] at h
      subst h
      simp only [Bool.or_eq_true, beq_iff_eq] at hn
      rcases hn with h1 | h1
      · have := ltI_sound ha hb h1; simp at this ⊢; omega
      · have := ltI_sound hb ha h1; simp at this ⊢; omega
    · cases h

/-- `compare(op, a, b) = some r` ⇒ every `x ∈ a`, `y ∈ b` has `(x op y) = r`. -/
theorem compare_sound (op : Op) {a b : Iv} {x y : Int} {r : Bool} (ha : a.mem x) (hb : b.mem y)
    (h : compare op a b = some r) : op.eval x y = r := by
  unfold compare at h
  split at h
  · cases h
  · cases op <;> simp only at h <;> simp only [Op.eval]
    · exact ltI_sound ha hb h
    · exact leI_sound ha hb h
    · have := ltI_sound hb ha h; simp at this ⊢; omega
    · have := leI_sound hb ha h; simp at this ⊢; omega
    · exact compareEq_sound ha hb h
    · cases he : compareEq a b with
      | none => rw [he] at h; cases h
      | some v =>
        rw [he] at h
        simp only [Option.map_some, Option.some.injEq] at h
        subst h
        have := compareEq_sound ha hb he
        cases v <;> simp at this ⊢ <;> omega

/-- `refine_with_cur(op, cur, b)`: values `x` with `x op y` for some `y ∈ b`
(also cutting `cur`'s endpoint off for `x != k`). -/
def refineWithCur (op : Op) (cur b : Iv) : Option Iv :=
  let dec := fun (v : Option Int) => v.bind (fun x => checkedSub x 1)
  let inc := fun (v : Option Int) => v.bind (fun x => checkedAdd x 1)
  match op with
  | .lt => some ⟨none, dec b.hi⟩
  | .le => some ⟨none, b.hi⟩
  | .gt => some ⟨inc b.lo, none⟩
  | .ge => some ⟨b.lo, none⟩
  | .eq => some b
  | .ne =>
    match b.lo, b.hi with
    | some k, some k' =>
      if k = k' then
        if cur.lo = some k then some ⟨checkedAdd k 1, none⟩
        else if cur.hi = some k then some ⟨none, checkedSub k 1⟩
        else none
      else none
    | _, _ => none

/-- `assume(x op b)` narrows `x` to `cur.meet(r)` and keeps every possible value. -/
theorem refineWithCur_sound (op : Op) {cur b r : Iv} {x y : Int} (hc : cur.mem x) (hb : b.mem y)
    (hop : op.eval x y = true) (h : refineWithCur op cur b = some r) : (cur.meet r).mem x := by
  apply meet_sound hc
  rcases b with ⟨blo, bhi⟩
  obtain ⟨hbl, hbh⟩ := hb
  simp only at hbl hbh
  cases op <;> simp only [refineWithCur, Option.some.injEq] at h <;> simp only [Op.eval, decide_eq_true_eq] at hop
  · subst h
    refine ⟨fun l hl => (by cases hl), fun u hu => ?_⟩
    simp only at hu
    cases bhi <;> simp [Option.bind] at hu
    rename_i v
    have ⟨e, _⟩ := ckd_some hu
    have := hbh v rfl
    omega
  · subst h
    refine ⟨fun l hl => (by cases hl), fun u hu => ?_⟩
    have := hbh u hu
    omega
  · subst h
    refine ⟨fun l hl => ?_, fun u hu => (by cases hu)⟩
    simp only at hl
    cases blo <;> simp [Option.bind] at hl
    rename_i v
    have ⟨e, _⟩ := ckd_some hl
    have := hbl v rfl
    omega
  · subst h
    refine ⟨fun l hl => ?_, fun u hu => (by cases hu)⟩
    have := hbl l hl
    omega
  · subst h
    subst hop
    exact ⟨hbl, hbh⟩
  · cases blo <;> cases bhi <;> simp only [reduceCtorEq] at h
    rename_i k k'
    split at h
    · rename_i hkk
      subst hkk
      have := hbl k rfl
      have := hbh k rfl
      have hyk : y = k := by omega
      subst hyk
      split at h
      · rename_i hlo
        simp only [Option.some.injEq] at h
        subst h
        refine ⟨fun l hl => ?_, fun u hu => (by cases hu)⟩
        have ⟨e, _⟩ := ckd_some hl
        have := hc.1 y hlo
        omega
      · split at h
        · rename_i hhi
          simp only [Option.some.injEq] at h
          subst h
          refine ⟨fun l hl => (by cases hl), fun u hu => ?_⟩
          have ⟨e, _⟩ := ckd_some hu
          have := hc.2 y hhi
          omega
        · cases h
    · cases h

/-! ## Ker runtime integer operations -/

/-- `|a| / |b|` and `|a| % |b|` as naturals. -/
def natQuot (a b : Int) : Nat := a.natAbs / b.natAbs
def natRem (a b : Int) : Nat := a.natAbs % b.natAbs

/-- `int::quot` (truncating; C `a / b`). Traps when `b = 0` or `(MIN, -1)`. -/
def tquot (a b : Int) : Int :=
  if (a < 0 ↔ b < 0) then (natQuot a b : Int) else -(natQuot a b : Int)

/-- `int::rem` (sign of the dividend; `rem(MIN, -1) = 0`). Traps when `b = 0`. -/
def trem (a b : Int) : Int :=
  if a < 0 then -(natRem a b : Int) else (natRem a b : Int)

def quotTraps (a b : Int) : Prop := b = 0 ∨ (a = MIN ∧ b = -1)
def remTraps (_a b : Int) : Prop := b = 0

/-- `r != 0 && (r < 0) != (b < 0)`: the floored adjustment applies. -/
def adjusts (r b : Int) : Prop := r ≠ 0 ∧ ¬ (r < 0 ↔ b < 0)

instance (r b : Int) : Decidable (adjusts r b) := by unfold adjusts; exact inferInstance

/-- Ker `%` (`FloorMod`): `r = a rem b`, plus `b` when `r ≠ 0` and the signs differ. -/
def floorMod (a b : Int) : Int :=
  if adjusts (trem a b) b then trem a b + b else trem a b

/-- The prelude `floor_div` (`requires b != 0`; `quot`, `rem`, then `q - 1`). -/
def floorDiv (a b : Int) : Int :=
  if adjusts (trem a b) b then tquot a b - 1 else tquot a b

/-- `floor_div` traps on its `requires`, on `quot`, on `rem` or on `q - 1`. -/
def floorDivTraps (a b : Int) : Prop :=
  b = 0 ∨ quotTraps a b ∨ remTraps a b ∨ (adjusts (trem a b) b ∧ ¬ Fits (tquot a b - 1))

def shiftTraps (n : Int) : Prop := n < 0 ∨ 64 ≤ n

theorem tquot_pos {a b : Int} (h : a < 0 ↔ b < 0) : tquot a b = (natQuot a b : Int) := by
  unfold tquot; rw [ite_eq_left h]

theorem tquot_neg {a b : Int} (h : ¬ (a < 0 ↔ b < 0)) : tquot a b = -(natQuot a b : Int) := by
  unfold tquot; rw [ite_eq_right h]

theorem trem_neg {a b : Int} (h : a < 0) : trem a b = -(natRem a b : Int) := by
  unfold trem; rw [ite_eq_left h]

theorem trem_nonneg {a b : Int} (h : ¬ a < 0) : trem a b = (natRem a b : Int) := by
  unfold trem; rw [ite_eq_right h]

/-- `|rem(a, b)| < |b|`, and `rem` has the sign of the dividend. -/
theorem trem_spec (a b : Int) (hb : b ≠ 0) :
    (trem a b).natAbs < b.natAbs ∧ (0 ≤ a → 0 ≤ trem a b) ∧ (a ≤ 0 → trem a b ≤ 0) := by
  have hm : natRem a b < b.natAbs := Nat.mod_lt a.natAbs (y := b.natAbs) (by omega)
  have hle : natRem a b ≤ a.natAbs := Nat.mod_le _ _
  by_cases ha : a < 0
  · rw [trem_neg ha]; omega
  · rw [trem_nonneg ha]; omega

/-- `rem(a, ±1) = 0` (so `rem(MIN, -1) = 0`, as in the evaluator and C). -/
theorem trem_one (a b : Int) (hb : b.natAbs = 1) : trem a b = 0 := by
  have h0 : natRem a b = 0 := by unfold natRem; rw [hb]; exact Nat.mod_one _
  by_cases ha : a < 0
  · rw [trem_neg ha, h0]; rfl
  · rw [trem_nonneg ha, h0]; rfl

theorem natQuot_two (s : Int) : natQuot s 2 = s.natAbs / 2 := rfl
theorem natRem_two (s : Int) : natRem s 2 = s.natAbs % 2 := rfl

/-! ## `builtin` transfer functions (value inclusion) -/

def Iv.konst (k : Int) : Iv := ⟨some k, some k⟩

def iabs (x : Int) : Int := if x < 0 then -x else x

/-- The `abs_int` arm of `builtin`; `none` is `AV::Top`. The guard
`l > MIN && !a.is_empty()` is the fix: an empty interval such as
`[0, MIN]` (a dead branch) used to reach `h.abs()` with `h = MIN`. -/
def absInt (a : Iv) : Option Iv :=
  match a.lo with
  | some l =>
    if l > MIN ∧ a.isEmpty = false then
      let hi := match a.lo, a.hi with
        | some l, some h => some (max (iabs l) (iabs h))
        | _, _ => none
      let lo := if l ≥ 0 then some l else
        match a.hi with
        | some h => if h ≤ 0 then some (-h) else some 0
        | none => some 0
      some ⟨lo, hi⟩
    else none
  | none => none

/-- No panic: under the guard neither `l.abs()`, `h.abs()` nor `-h` meets `MIN`. -/
theorem absInt_no_overflow {a r : Iv} (h : absInt a = some r) :
    (∀ l, a.lo = some l → l ≠ MIN) ∧ (∀ u, a.hi = some u → u ≠ MIN) := by
  rcases a with ⟨lo, hi⟩
  unfold absInt at h
  simp only at h
  cases lo with
  | none => cases h
  | some l =>
    simp only at h
    split at h
    · rename_i hg
      obtain ⟨hl, he⟩ := hg
      refine ⟨fun l' e => ?_, fun u e => ?_⟩
      · simp only [Option.some.injEq] at e; subst e; unfold MIN at *; omega
      · subst e
        simp only [Iv.isEmpty, decide_eq_false_iff_not] at he
        unfold MIN at *; omega
    · cases h

theorem absInt_sound {a r : Iv} {x : Int} (h : absInt a = some r) (ha : a.mem x) : r.mem (iabs x) := by
  rcases a with ⟨lo, hi⟩
  obtain ⟨hal, hah⟩ := ha
  simp only at hal hah
  unfold absInt at h
  cases lo with
  | none => cases h
  | some l =>
    have hxl := hal l rfl
    simp only at h
    split at h
    · simp only [Option.some.injEq] at h
      subst h
      refine ⟨fun v hv => ?_, fun v hv => ?_⟩
      · simp only at hv
        unfold iabs
        split at hv
        · simp only [Option.some.injEq] at hv; subst hv; split <;> omega
        · cases hi with
          | none => simp only [Option.some.injEq] at hv; subst hv; split <;> omega
          | some u =>
            have := hah u rfl
            simp only at hv
            split at hv <;> simp only [Option.some.injEq] at hv <;> subst hv <;> split <;> omega
      · simp only at hv
        cases hi with
        | none => cases hv
        | some u =>
          have := hah u rfl
          simp only [Option.some.injEq] at hv
          subst hv
          unfold iabs
          split <;> split <;> split <;> omega
    · cases h

def minInt (a b : Iv) : Iv :=
  ⟨opt2 a.lo b.lo (fun x y => some (min x y)),
   match a.hi, b.hi with
   | some x, some y => some (min x y)
   | some x, none => some x
   | none, some x => some x
   | none, none => none⟩

def maxInt (a b : Iv) : Iv :=
  ⟨match a.lo, b.lo with
   | some x, some y => some (max x y)
   | some x, none => some x
   | none, some x => some x
   | none, none => none,
   opt2 a.hi b.hi (fun x y => some (max x y))⟩

theorem minInt_sound {a b : Iv} {x y : Int} (ha : a.mem x) (hb : b.mem y) : (minInt a b).mem (min x y) := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  obtain ⟨hal, hah⟩ := ha
  obtain ⟨hbl, hbh⟩ := hb
  simp only at hal hah hbl hbh
  unfold minInt
  refine ⟨fun l hl => ?_, fun u hu => ?_⟩
  · cases alo <;> cases blo <;> simp [opt2] at hl
    subst hl
    rename_i p q
    have := hal p rfl
    have := hbl q rfl
    omega
  · cases ahi <;> cases bhi <;> simp only [reduceCtorEq, Option.some.injEq] at hu <;> subst hu
    · have := hbh _ rfl; omega
    · have := hah _ rfl; omega
    · rename_i p q; have := hah p rfl; have := hbh q rfl; omega

theorem maxInt_sound {a b : Iv} {x y : Int} (ha : a.mem x) (hb : b.mem y) : (maxInt a b).mem (max x y) := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  obtain ⟨hal, hah⟩ := ha
  obtain ⟨hbl, hbh⟩ := hb
  simp only at hal hah hbl hbh
  unfold maxInt
  refine ⟨fun l hl => ?_, fun u hu => ?_⟩
  · cases alo <;> cases blo <;> simp only [reduceCtorEq, Option.some.injEq] at hl <;> subst hl
    · have := hbl _ rfl; omega
    · have := hal _ rfl; omega
    · rename_i p q; have := hal p rfl; have := hbl q rfl; omega
  · cases ahi <;> cases bhi <;> simp [opt2] at hu
    subst hu
    rename_i p q
    have := hah p rfl
    have := hbh q rfl
    omega

/-- Rust `i64::checked_div`: `none` for `b = 0` and `MIN / -1`; truncates. -/
def checkedDiv (a b : Int) : Option Int :=
  if b = 0 ∨ (a = MIN ∧ b = -1) then none else some (tquot a b)

/-- The `int::quot` arm: folds two singletons; a trapping division is `Top`
(Review S4: never fold a trap to a number). -/
def intQuot (a b : Iv) : Option Iv :=
  match a.lo, a.hi, b.lo, b.hi with
  | some p, some p', some q, some q' =>
    if p = p' ∧ q = q' then (checkedDiv p q).map Iv.konst else none
  | _, _, _, _ => none

theorem intQuot_sound {a b r : Iv} {x y : Int} (h : intQuot a b = some r) (ha : a.mem x) (hb : b.mem y) :
    ¬ quotTraps x y ∧ r.mem (tquot x y) := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  obtain ⟨hal, hah⟩ := ha
  obtain ⟨hbl, hbh⟩ := hb
  simp only at hal hah hbl hbh
  unfold intQuot at h
  cases alo <;> cases ahi <;> cases blo <;> cases bhi <;> simp only [reduceCtorEq] at h
  rename_i p p' q q'
  split at h
  · rename_i he
    obtain ⟨rfl, rfl⟩ := he
    have := hal p rfl; have := hah p rfl; have := hbl q rfl; have := hbh q rfl
    have hx : x = p := by omega
    have hy : y = q := by omega
    subst hx hy
    unfold checkedDiv at h
    split at h
    · cases h
    · rename_i hn
      simp only [Option.map_some, Option.some.injEq] at h
      subst h
      refine ⟨fun ht => hn ht, fun l hl => ?_, fun u hu => ?_⟩
      · simp only [Iv.konst, Option.some.injEq] at hl; omega
      · simp only [Iv.konst, Option.some.injEq] at hu; omega
  · cases h

/-- The `int::rem` arm: `|rem(a, b)| <= |b| - 1` for a constant `b != 0`,
with the sign of `a` when `a` is one-signed. -/
def intRem (a b : Iv) : Option Iv :=
  match b.lo, b.hi with
  | some k, some k' =>
    if k = k' ∧ k ≠ 0 then
      let m : Int := (k.natAbs : Int) - 1
      let lo := match a.lo with
        | some l => if l ≥ 0 then 0 else -m
        | none => -m
      let hi := match a.hi with
        | some h => if h ≤ 0 then 0 else m
        | none => m
      some ⟨some lo, some hi⟩
    else none
  | _, _ => none

/-- `m = (b.unsigned_abs() - 1) as i64` is an `i64` (so `-m` cannot overflow). -/
theorem intRem_m_fits {k : Int} (hk : Fits k) : Fits ((k.natAbs : Int) - 1) ∧ Fits (-((k.natAbs : Int) - 1)) := by
  unfold Fits MIN MAX at *; omega

theorem intRem_sound {a b r : Iv} {x y : Int} (h : intRem a b = some r) (ha : a.mem x) (hb : b.mem y) :
    ¬ remTraps x y ∧ r.mem (trem x y) := by
  rcases a with ⟨alo, ahi⟩
  rcases b with ⟨blo, bhi⟩
  obtain ⟨hal, hah⟩ := ha
  obtain ⟨hbl, hbh⟩ := hb
  simp only at hal hah hbl hbh
  unfold intRem at h
  cases blo <;> cases bhi <;> simp only [reduceCtorEq] at h
  rename_i k k'
  split at h
  · rename_i he
    obtain ⟨rfl, hk0⟩ := he
    have := hbl k rfl; have := hbh k rfl
    have hy : y = k := by omega
    subst hy
    have ⟨hlt, hpos, hneg⟩ := trem_spec x y hk0
    simp only [Option.some.injEq] at h
    subst h
    refine ⟨hk0, fun l hl => ?_, fun u hu => ?_⟩
    · simp only [Option.some.injEq] at hl
      subst hl
      cases alo with
      | none => simp only; omega
      | some l0 =>
        have := hal l0 rfl
        simp only
        split <;> omega
    · simp only [Option.some.injEq] at hu
      subst hu
      cases ahi with
      | none => simp only; omega
      | some h0 =>
        have := hah h0 rfl
        simp only
        split <;> omega
  · cases h

/-! ## `builtin_may_trap`: trap soundness of `quot`, `rem`, `floor_div`, shifts -/

def mayBe (i : Iv) (v : Int) : Bool := decide ((bounds i).1 ≤ v ∧ v ≤ (bounds i).2)

/-- `builtin_may_trap` for `int::quot`, `int::rem` and `floor_div`. -/
def divMayTrap (a b : Iv) : Bool := mayBe b 0 || (mayBe a MIN && mayBe b (-1))

/-- `builtin_may_trap` for `bit_shl` / `bit_shr`. -/
def shiftMayTrap (b : Iv) : Bool := decide ((bounds b).1 < 0 ∨ (bounds b).2 > 63)

theorem divMayTrap_false {a b : Iv} {x y : Int} (h : divMayTrap a b = false) (ha : a.mem x) (hb : b.mem y)
    (hx : Fits x) (hy : Fits y) : y ≠ 0 ∧ ¬ (x = MIN ∧ y = -1) := by
  have ⟨hxl, hxh⟩ := bounds_mem ha hx
  have ⟨hyl, hyh⟩ := bounds_mem hb hy
  simp only [divMayTrap, mayBe, Bool.or_eq_false_iff, Bool.and_eq_false_iff, decide_eq_false_iff_not] at h
  omega

theorem quot_noTrap {a b : Iv} {x y : Int} (h : divMayTrap a b = false) (ha : a.mem x) (hb : b.mem y)
    (hx : Fits x) (hy : Fits y) : ¬ quotTraps x y := by
  have := divMayTrap_false h ha hb hx hy
  unfold quotTraps; omega

theorem rem_noTrap {a b : Iv} {x y : Int} (h : divMayTrap a b = false) (ha : a.mem x) (hb : b.mem y)
    (hx : Fits x) (hy : Fits y) : ¬ remTraps x y := by
  have := divMayTrap_false h ha hb hx hy
  unfold remTraps; omega

/-- The prelude `floor_div`'s `q - 1` cannot overflow: it runs only when the
remainder is non-zero, so `|b| >= 2` and `|q| < |a|`. -/
theorem floorDiv_sub_fits {x y : Int} (hx : Fits x) (hy : y ≠ 0) (hr : trem x y ≠ 0) : Fits (tquot x y - 1) := by
  have h1 : y.natAbs ≠ 1 := fun h1 => hr (trem_one x y h1)
  have hx0 : x.natAbs ≠ 0 := by
    intro h0
    apply hr
    have : natRem x y = 0 := by unfold natRem; rw [h0]; exact Nat.zero_mod _
    by_cases ha : x < 0
    · rw [trem_neg ha, this]; rfl
    · rw [trem_nonneg ha, this]; rfl
  have hq : natQuot x y < x.natAbs := Nat.div_lt_self (by omega) (by omega)
  unfold Fits MIN MAX at *
  by_cases hc : (x < 0 ↔ y < 0)
  · rw [tquot_pos hc]; omega
  · rw [tquot_neg hc]; omega

theorem floorDiv_noTrap {a b : Iv} {x y : Int} (h : divMayTrap a b = false) (ha : a.mem x) (hb : b.mem y)
    (hx : Fits x) (hy : Fits y) : ¬ floorDivTraps x y := by
  have ⟨hy0, hmin⟩ := divMayTrap_false h ha hb hx hy
  unfold floorDivTraps quotTraps remTraps
  intro ht
  rcases ht with h0 | h0 | h0 | ⟨⟨hr, -⟩, hf⟩
  · exact hy0 h0
  · rcases h0 with h0 | h0
    · exact hy0 h0
    · exact hmin h0
  · exact hy0 h0
  · exact hf (floorDiv_sub_fits hx hy0 hr)

theorem shift_noTrap {b : Iv} {n : Int} (h : shiftMayTrap b = false) (hb : b.mem n) (hn : Fits n) :
    ¬ shiftTraps n := by
  have ⟨hl, hh⟩ := bounds_mem hb hn
  simp only [shiftMayTrap, decide_eq_false_iff_not] at h
  unfold shiftTraps; omega

/-! ## Ker `%` by a positive divisor (`eval`, `BinOp::Mod`)

`prove_pos(b)` gives `y > 0`; then `x % y` cannot trap and lies in
`[0, y - 1]` (for a positive divisor the floored remainder is the Euclidean
one), so the prover's result `Iv { lo: 0, hi: y.hi - 1 }` and its edges
`0 - E <= 0`, `E - y <= -1` hold. -/

theorem floorMod_pos {x y : Int} (hy : 0 < y) : ¬ remTraps x y ∧ 0 ≤ floorMod x y ∧ floorMod x y < y := by
  have ⟨hlt, hpos, hneg⟩ := trem_spec x y (by omega)
  refine ⟨by unfold remTraps; omega, ?_⟩
  unfold floorMod adjusts
  by_cases hc : trem x y ≠ 0 ∧ ¬ (trem x y < 0 ↔ y < 0)
  · rw [ite_eq_left hc]; omega
  · rw [ite_eq_right hc]; omega

theorem mod_transfer_sound {b : Iv} {x y : Int} (hb : b.mem y) (hy : 0 < y) :
    (⟨some 0, b.hi.bind (fun h => checkedSub h 1)⟩ : Iv).mem (floorMod x y) := by
  have ⟨_, h0, h1⟩ := floorMod_pos (x := x) hy
  refine ⟨fun l hl => ?_, fun u hu => ?_⟩
  · simp only [Option.some.injEq] at hl; omega
  · rcases b with ⟨lo, hi⟩
    cases hi with
    | none => cases hu
    | some h =>
      simp only [Option.bind] at hu
      have ⟨e, _⟩ := ckd_some hu
      have := hb.2 h rfl
      omega

/-! ## Halving and midpoints (`record_div_expr_bounds`,
`record_midpoint_add_bounds`) -/

/-- `quot(s, 2)` rounds toward zero. -/
theorem tquot_two (s : Int) :
    (0 ≤ s → 2 * tquot s 2 ≤ s ∧ s ≤ 2 * tquot s 2 + 1) ∧ (s ≤ 0 → s ≤ 2 * tquot s 2 ∧ 2 * tquot s 2 ≤ s + 1) := by
  by_cases hc : (s < 0 ↔ (2 : Int) < 0)
  · rw [tquot_pos hc, natQuot_two]; omega
  · rw [tquot_neg hc, natQuot_two]; omega

/-- `floor_div(s, 2)` rounds down. -/
theorem floorDiv_two (s : Int) : 2 * floorDiv s 2 ≤ s ∧ s < 2 * floorDiv s 2 + 2 := by
  unfold floorDiv adjusts
  by_cases ha : s < 0
  · rw [tquot_neg (by omega), trem_neg ha, natQuot_two, natRem_two]
    by_cases hc : -((s.natAbs % 2 : Nat) : Int) ≠ 0 ∧ ¬ (-((s.natAbs % 2 : Nat) : Int) < 0 ↔ (2 : Int) < 0)
    · rw [ite_eq_left hc]; omega
    · rw [ite_eq_right hc]; omega
  · rw [tquot_pos (by omega), trem_nonneg ha, natQuot_two, natRem_two]
    by_cases hc : ((s.natAbs % 2 : Nat) : Int) ≠ 0 ∧ ¬ (((s.natAbs % 2 : Nat) : Int) < 0 ↔ (2 : Int) < 0)
    · rw [ite_eq_left hc]; omega
    · rw [ite_eq_right hc]; omega

/-- `floor_div(lo + hi, 2)` with `lo < hi`: `lo <= mid < hi`. -/
theorem floorDiv_mid {lo hi : Int} (h : lo < hi) : lo ≤ floorDiv (lo + hi) 2 ∧ floorDiv (lo + hi) 2 < hi := by
  have := floorDiv_two (lo + hi); omega

/-- `int::quot(lo + hi, 2)` with `0 <= lo < hi`: `lo <= mid < hi`. -/
theorem quot_mid {lo hi : Int} (h0 : 0 ≤ lo) (h : lo < hi) : lo ≤ tquot (lo + hi) 2 ∧ tquot (lo + hi) 2 < hi := by
  have := tquot_two (lo + hi); omega

/-- `lo + int::quot(hi - lo, 2)` with `lo < hi`: `lo <= mid < hi`. -/
theorem quot_midpoint {lo hi : Int} (h : lo < hi) : lo ≤ lo + tquot (hi - lo) 2 ∧ lo + tquot (hi - lo) 2 < hi := by
  have := tquot_two (hi - lo); omega

/-- `lo + floor_div(hi - lo, 2)` with `lo < hi`: `lo <= mid < hi`. -/
theorem floorDiv_midpoint {lo hi : Int} (h : lo < hi) : lo ≤ lo + floorDiv (hi - lo) 2 ∧ lo + floorDiv (hi - lo) 2 < hi := by
  have := floorDiv_two (hi - lo); omega

/-- `n > 0`, `k >= 2`: `0 <= int::quot(n, k) < n`. -/
theorem quot_lt_self {n k : Int} (hn : 0 < n) (hk : 2 ≤ k) : 0 ≤ tquot n k ∧ tquot n k < n := by
  have h : natQuot n k < n.natAbs := Nat.div_lt_self (by omega) (by omega)
  rw [tquot_pos (by omega)]
  omega

/-- `n > 0`, `k >= 2`: `0 <= floor_div(n, k) < n` (no adjustment: the
remainder of positive operands is non-negative). -/
theorem floorDiv_lt_self {n k : Int} (hn : 0 < n) (hk : 2 ≤ k) : 0 ≤ floorDiv n k ∧ floorDiv n k < n := by
  have ⟨h1, h2⟩ := quot_lt_self hn hk
  have ⟨_, hpos, _⟩ := trem_spec n k (by omega)
  have hr := hpos (by omega)
  unfold floorDiv adjusts
  rw [ite_eq_right (by omega)]
  omega

/-! ## Difference logic (`DiffGraph::shortest_from`): transitivity with checked addition

Edges are `u - v <= w` over atom values, with `i128` weights; a relaxation
step adds weights with `checked_add` and skips a sum that leaves `i128`
(a saturated sum would be a different, tighter number). This proves that
every distance the solver stores bounds `src - v`. It does not model the
queue, termination, negative-cycle detection, which facts the environment
holds, or how they are invalidated and renamed. -/

def MIN128 : Int := -170141183460469231731687303715884105728
def MAX128 : Int := 170141183460469231731687303715884105727

def checkedAdd128 (a b : Int) : Option Int :=
  if MIN128 ≤ a + b ∧ a + b ≤ MAX128 then some (a + b) else none

/-- One relaxation step: `src - u <= du`, `u - v <= w` ⇒ `src - v <= du + w`. -/
theorem diff_trans {src u v du w d : Int} (h1 : src - u ≤ du) (h2 : u - v ≤ w)
    (h : checkedAdd128 du w = some d) : src - v ≤ d := by
  unfold checkedAdd128 at h
  split at h
  · simp only [Option.some.injEq] at h; omega
  · cases h

/-- A path relaxed edge by edge from `dist[src] = 0`: each entry is the next
atom's value and the edge weight into it. -/
def relaxPath : Int → List (Int × Int) → Option Int
  | d, [] => some d
  | d, (_, w) :: rest => (checkedAdd128 d w).bind (fun d' => relaxPath d' rest)

/-- Every edge of the path holds of the atom values. -/
def EdgesHold : Int → List (Int × Int) → Prop
  | _, [] => True
  | cur, (v, w) :: rest => cur - v ≤ w ∧ EdgesHold v rest

def lastAtom : Int → List (Int × Int) → Int
  | cur, [] => cur
  | _, (v, _) :: rest => lastAtom v rest

/-- A stored distance is the weight of a real path, so it bounds `src - dst`. -/
theorem relaxPath_sound (src : Int) : ∀ (path : List (Int × Int)) (cur d r : Int),
    src - cur ≤ d → EdgesHold cur path → relaxPath d path = some r → src - lastAtom cur path ≤ r := by
  intro path
  induction path with
  | nil =>
    intro cur d r hd _ h
    simp only [relaxPath, Option.some.injEq] at h
    subst h
    exact hd
  | cons e rest ih =>
    intro cur d r hd he h
    obtain ⟨v, w⟩ := e
    obtain ⟨hcv, hrest⟩ := he
    simp only [relaxPath] at h
    cases hc : checkedAdd128 d w with
    | none => rw [hc] at h; cases h
    | some d' =>
      rw [hc] at h
      simp only [Option.bind] at h
      exact ih v d' r (diff_trans hd hcv hc) hrest h

/-- `add_edge` / `diff_ub` / `diff_graph` store `-1` for a `0` bound against an atom known
to be non-zero (`Zero - v <= 0` and `v != 0`, or `u - Zero <= 0` and `u != 0`). -/
theorem neq_zero_tighten_lo {v : Int} (h : 0 - v ≤ 0) (hne : v ≠ 0) : 0 - v ≤ -1 := by
  omega

theorem neq_zero_tighten_hi {u : Int} (h : u - 0 ≤ 0) (hne : u ≠ 0) : u - 0 ≤ -1 := by
  omega

/-! ## Axiom audit: only Lean's built-in axioms. -/

#print axioms join_sound
#print axioms meet_sound
#print axioms add_sound
#print axioms neg_sound
#print axioms sub_sound
#print axioms mul_sound
#print axioms intMayOverflow_sound
#print axioms neg_trap_sound
#print axioms compare_sound
#print axioms refineWithCur_sound
#print axioms absInt_sound
#print axioms absInt_no_overflow
#print axioms minInt_sound
#print axioms maxInt_sound
#print axioms intQuot_sound
#print axioms intRem_sound
#print axioms floorMod_pos
#print axioms mod_transfer_sound
#print axioms floorDiv_noTrap
#print axioms shift_noTrap
#print axioms floorDiv_mid
#print axioms quot_mid
#print axioms quot_midpoint
#print axioms floorDiv_midpoint
#print axioms quot_lt_self
#print axioms floorDiv_lt_self
#print axioms relaxPath_sound

end KerProver
