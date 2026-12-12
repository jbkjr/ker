import Lean
import ProverSoundness

open Lean KerProver

-- Keep the intended statements present as the model evolves. Quoted names
-- are resolved by Lean, including the lemmas relied on by the Z3 checks.
run_cmd do
  let env ← getEnv
  let some idx := env.getModuleIdx? `ProverSoundness
    | throwError "missing proof module"
  let required := #[
    ``ckd_some, ``ckd_of_fits, ``mem_of_isEmpty, ``mem_top, ``join_sound, ``meet_sound,
    ``meet_exact, ``opt2_add_lo, ``opt2_add_hi, ``add_sound, ``neg_sound, ``sub_sound,
    ``mul_in_corners, ``cornerMul_sound, ``mul_sound, ``bounds_mem, ``intMayOverflow_sound,
    ``neg_trap_sound, ``negate_sound, ``flip_sound, ``ltF_sound, ``ltI_sound, ``leF_sound,
    ``leI_sound, ``compareEq_sound, ``compare_sound, ``refineWithCur_sound, ``tquot_pos,
    ``tquot_neg, ``trem_neg, ``trem_nonneg, ``trem_spec, ``trem_one, ``natQuot_two,
    ``natRem_two, ``absInt_no_overflow, ``absInt_sound, ``minInt_sound, ``maxInt_sound,
    ``intQuot_sound, ``intRem_m_fits, ``intRem_sound, ``divMayTrap_false, ``quot_noTrap,
    ``rem_noTrap, ``floorDiv_sub_fits, ``floorDiv_noTrap, ``shift_noTrap, ``floorMod_pos,
    ``mod_transfer_sound, ``tquot_two, ``floorDiv_two, ``floorDiv_mid, ``quot_mid,
    ``quot_midpoint, ``floorDiv_midpoint, ``quot_lt_self, ``floorDiv_lt_self, ``diff_trans,
    ``relaxPath_sound, ``neq_zero_tighten_lo, ``neq_zero_tighten_hi]
  for n in required do
    unless env.getModuleIdxFor? n == some idx && (env.find? n).any (·.isTheorem) do
      throwError "missing local theorem {n}"
  -- Check every declaration, including private helpers and unused axioms.
  let decls := env.header.moduleData[idx.toNat]!.constants
  for decl in decls do
    for ax in ← collectAxioms decl.name do
      unless #[``propext, ``Classical.choice, ``Quot.sound].contains ax do
        throwError "{decl.name} depends on forbidden axiom {ax}"
  IO.println s!"Lean: {required.size} required theorems, {decls.size} declarations audited"
