//! Higham-bounded contraction laws (Council Stage-2 fixes).
//!
//! A fast (reassociating) contraction is not bit-equal to the strict
//! reference, so the law it must satisfy is Higham's forward error bound for
//! inner products (Higham, *Accuracy and Stability of Numerical Algorithms*,
//! 2nd ed., §3.1, eq. (3.5)): for a length-`k` inner product evaluated in any
//! order in a format with unit roundoff `u`,
//!
//! `|fl(x . y) - x . y| <= gamma_k * (|x| . |y|)`, with `gamma_k = k u / (1 - k u)`.
//!
//! The C runtime's law used a hard-coded `1e-10` tolerance, which every `F32`
//! matmul fails; and it compared with `|got - ref| <= tol`, which is false for
//! identical `Inf` results (`Inf - Inf = NaN`). Here the tolerance scales with
//! the dtype and `k`, non-finite entries must agree exactly under Law Zero,
//! and [`is_bounded`] states the law's finite-input precondition.

use std::cmp::Ordering;

use super::engine::{DType, TensorVal};
use crate::eval::numpy_cmp;

/// Every element is finite and `|x| <= limit` (Bool and integer tensors are
/// read as numbers).
pub fn is_bounded(t: &TensorVal, limit: f64) -> bool {
    t.to_f64_vec().iter().all(|x| x.is_finite() && x.abs() <= limit)
}

/// `gamma_k = k u / (1 - k u)` for the dtype's unit roundoff `u`
/// (`2^-53` F64, `2^-24` F32, `2^-11` F16, `2^-8` BF16; `0` for exact
/// dtypes). Infinite once `k u >= 1`, where the bound says nothing.
pub fn gamma_bound(k: usize, dtype: DType) -> f64 {
    let ku = k as f64 * dtype.unit_roundoff();
    if ku >= 1.0 {
        f64::INFINITY
    } else {
        ku / (1.0 - ku)
    }
}

/// Whether `got` (a fast `a @ b`) is within Higham's bound of `strict_ref`:
/// `|got[i,j] - ref[i,j]| <= (gamma_k(got) + gamma_k(ref)) * (|a| @ |b|)[i,j]`.
///
/// The bound adds the reference's own rounding term, so a strict reference
/// computed in a different dtype (for example `F64` for an `F32` result) is
/// covered exactly. Where the reference is non-finite, `got` must equal it
/// under Law Zero (`NaN == NaN`, `Inf == Inf`); a non-finite `got` against a
/// finite reference fails. Shape mismatches fail.
pub fn matmul_higham_close(a: &TensorVal, b: &TensorVal, got: &TensorVal, strict_ref: &TensorVal) -> bool {
    let (sa, sb) = (a.shape(), b.shape());
    if sa.len() != 2 || sb.len() != 2 || sa[1] != sb[0] {
        return false;
    }
    let (m, k, n) = (sa[0], sa[1], sb[1]);
    if got.shape() != [m, n] || strict_ref.shape() != [m, n] {
        return false;
    }
    let (av, bv, gv, rv) = (a.to_f64_vec(), b.to_f64_vec(), got.to_f64_vec(), strict_ref.to_f64_vec());
    let gamma = gamma_bound(k, got.dtype()) + gamma_bound(k, strict_ref.dtype());
    for i in 0..m {
        for j in 0..n {
            let (g, r) = (gv[i * n + j], rv[i * n + j]);
            if !r.is_finite() || !g.is_finite() {
                if numpy_cmp(g, r) != Ordering::Equal {
                    return false;
                }
                continue;
            }
            let abs_prod: f64 = (0..k).map(|l| (av[i * k + l] * bv[l * n + j]).abs()).sum();
            let bound = if abs_prod == 0.0 { 0.0 } else { gamma * abs_prod };
            if !((g - r).abs() <= bound) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::ad::tests::Lcg;

    fn rand_in(dt: DType, shape: &[usize], seed: u64) -> TensorVal {
        let mut r = Lcg(seed);
        r.tensor(shape, -1.0, 1.0).cast(dt).unwrap()
    }

    #[test]
    fn gamma_bound_per_dtype() {
        assert_eq!(gamma_bound(0, DType::F64), 0.0);
        let g = gamma_bound(1, DType::F64);
        assert!((g - 2f64.powi(-53)).abs() < 1e-30);
        assert!((gamma_bound(10, DType::F32) - 10.0 * 2f64.powi(-24) / (1.0 - 10.0 * 2f64.powi(-24))).abs() < 1e-20);
        assert!(gamma_bound(10, DType::F16) > gamma_bound(10, DType::F32));
        assert!(gamma_bound(10, DType::BF16) > gamma_bound(10, DType::F16));
        assert_eq!(gamma_bound(256, DType::BF16), f64::INFINITY, "k u >= 1 says nothing");
        assert_eq!(gamma_bound(1 << 24, DType::F32), f64::INFINITY);
        assert_eq!(gamma_bound(1000, DType::I64), 0.0);
        // The C runtime's fixed 1e-10 is far below the F32 bound for any k.
        assert!(gamma_bound(2, DType::F32) > 1e-10);
    }

    #[test]
    fn higham_law_holds_for_every_float_dtype() {
        for (dt, k) in [(DType::F64, 64), (DType::F32, 64), (DType::F16, 32), (DType::BF16, 16)] {
            let a = rand_in(dt, &[5, k], 11);
            let b = rand_in(dt, &[k, 4], 12);
            assert!(is_bounded(&a, 1.0) && is_bounded(&b, 1.0));
            let got = a.matmul(&b).unwrap(); // computed in dt, rounded per op
            assert_eq!(got.dtype(), dt);
            let reference = a.cast(DType::F64).unwrap().matmul(&b.cast(DType::F64).unwrap()).unwrap();
            assert!(matmul_higham_close(&a, &b, &got, &reference), "{} law", dt);
            // The pairwise (reassociated) order satisfies the same law.
            let fast = a.reshape(&[5, k, 1]).unwrap().mul(&b.reshape(&[1, k, 4]).unwrap()).unwrap().reduce_sum(&[1]).unwrap();
            assert!(matmul_higham_close(&a, &b, &fast, &reference), "{} pairwise", dt);
            // The law has teeth: a perturbation of a few bounds is rejected.
            let ap = a.cast(DType::F64).unwrap().abs().unwrap().matmul(&b.cast(DType::F64).unwrap().abs().unwrap()).unwrap();
            let bump = 4.0 * (gamma_bound(k, dt) + gamma_bound(k, DType::F64)) * ap.to_f64_vec()[0];
            let mut bad = got.to_f64_vec();
            bad[0] += bump.max(1e-300);
            let bad = TensorVal::from_f64_as(dt, &[5, 4], bad).unwrap();
            assert!(!matmul_higham_close(&a, &b, &bad, &reference), "{} perturbed", dt);
        }
        // The C runtime's fixed tolerance rejects a perfectly good F32 result.
        let a = rand_in(DType::F32, &[4, 64], 5);
        let b = rand_in(DType::F32, &[64, 4], 6);
        let got = a.matmul(&b).unwrap().to_f64_vec();
        let reference = a.cast(DType::F64).unwrap().matmul(&b.cast(DType::F64).unwrap()).unwrap().to_f64_vec();
        let old_law = got.iter().zip(&reference).all(|(g, r)| (g - r).abs() <= 1e-10);
        assert!(!old_law, "the hard-coded 1e-10 law fails F32");
    }

    #[test]
    fn inf_nan_counterexamples_from_stage_two() {
        // An Inf input: the old law `|got - ref| <= tol` is false even for
        // identical results (Inf - Inf = NaN); Law Zero agreement is right.
        let a = TensorVal::from_f64(&[1, 2], vec![f64::INFINITY, 1.0]).unwrap();
        let b = TensorVal::from_f64(&[2, 1], vec![1.0, 1.0]).unwrap();
        assert!(!is_bounded(&a, 1e300), "the law's precondition excludes non-finite inputs");
        let r = a.matmul(&b).unwrap();
        assert_eq!(r.to_f64_vec(), vec![f64::INFINITY]);
        let naive = (r.to_f64_vec()[0] - r.to_f64_vec()[0]).abs() <= 1e-10;
        assert!(!naive, "Inf - Inf = NaN fails the naive law");
        assert!(matmul_higham_close(&a, &b, &r, &r));
        // Inf * 0 = NaN in both: still agree.
        let z = TensorVal::from_f64(&[2, 1], vec![0.0, 1.0]).unwrap();
        let rn = a.matmul(&z).unwrap();
        assert!(rn.to_f64_vec()[0].is_nan());
        assert!(matmul_higham_close(&a, &z, &rn, &rn));
        // A NaN where the reference has Inf, or a non-finite result against a
        // finite reference, is a law violation.
        let nan = TensorVal::from_f64(&[1, 1], vec![f64::NAN]).unwrap();
        assert!(!matmul_higham_close(&a, &b, &nan, &r));
        let fa = TensorVal::from_f64(&[1, 2], vec![2.0, 1.0]).unwrap();
        let fr = fa.matmul(&b).unwrap();
        assert!(!matmul_higham_close(&fa, &b, &TensorVal::from_f64(&[1, 1], vec![f64::INFINITY]).unwrap(), &fr));
        assert!(!matmul_higham_close(&fa, &b, &nan, &fr));
        // -Inf vs +Inf disagree.
        let ninf = TensorVal::from_f64(&[1, 1], vec![f64::NEG_INFINITY]).unwrap();
        assert!(!matmul_higham_close(&a, &b, &ninf, &r));
        // Overflowing magnitudes are outside the precondition.
        assert!(!is_bounded(&TensorVal::from_f64(&[1], vec![1e200]).unwrap(), 1e100));
        assert!(is_bounded(&TensorVal::from_f64(&[2], vec![-3.0, 3.0]).unwrap(), 3.0));
        // Shape mismatches are violations, not panics.
        assert!(!matmul_higham_close(&fa, &b, &r, &TensorVal::zeros(DType::F64, &[2, 2]).unwrap()));
        // Exact dtypes demand exact equality.
        let ai = TensorVal::from_i64(&[1, 2], vec![3, 4]).unwrap();
        let bi = TensorVal::from_i64(&[2, 1], vec![5, 6]).unwrap();
        let ri = ai.matmul(&bi).unwrap();
        assert!(matmul_higham_close(&ai, &bi, &ri, &ri));
        assert!(!matmul_higham_close(&ai, &bi, &TensorVal::from_i64(&[1, 1], vec![40]).unwrap(), &ri));
    }
}
