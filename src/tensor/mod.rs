//! `std::tensor` / `std::ad` reference implementation (v0.8, Wave 8-1B).
//!
//! - [`engine`]: the pure value CPU tensor oracle ([`TensorVal`], seven
//!   dtypes, Law Zero equality, strict `-0.0`-preserving sums).
//! - [`ad`]: the differentiable graph IR ([`DiffGraph`]) with forward-mode
//!   `jvp`, reverse-mode `vjp` / `grad` as graph-to-graph transforms (so
//!   higher-order AD is just a second transform), finite `multi` enumeration,
//!   and the `@exact` fast-contraction check.
//! - [`stablehlo`]: the StableHLO MLIR emitter for `@kernel` graphs plus a
//!   zero-dependency structural validator.
//! - [`laws`]: Higham-bounded contraction laws for every float dtype.

pub mod ad;
pub mod engine;
pub mod lang;
pub mod laws;
pub mod stablehlo;

pub use ad::{AdError, DiffGraph, DiffOp, NodeId};
pub use engine::{CmpDir, ConvCfg, DType, DotDims, Scalar, SumMode, TensorError, TensorVal};

/// End-to-end models: AD gradients against central finite differences
/// (`< 1e-5`, F64) and the forward and `value_and_grad` graphs exported as
/// StableHLO that passes [`stablehlo::validate_stablehlo_mlir`].
#[cfg(test)]
mod e2e {
    use std::rc::Rc;

    use super::ad::tests::{check_grad_fd, Lcg};
    use super::ad::{enumerate_multi, jvp, value_and_grad, value_and_grad_graph, vjp, FiniteMulti, Multi};
    use super::stablehlo::{emit_validated, ValidatedModule};
    use super::*;

    const FD_TOL: f64 = 1e-5;

    /// Export forward and gradient graphs; both must validate.
    fn export(g: &DiffGraph) -> (ValidatedModule, ValidatedModule) {
        let (_, fwd) = emit_validated(g, &format!("{}_fwd", g.name), "forward").unwrap_or_else(|e| panic!("{}", e));
        let gg = value_and_grad_graph(g).unwrap();
        let (_, bwd) = emit_validated(&gg, &format!("{}_vag", g.name), "value_and_grad").unwrap_or_else(|e| panic!("{}", e));
        assert_eq!(fwd.result_types[0], "tensor<f64>");
        assert_eq!(bwd.result_types[0], "tensor<f64>");
        assert_eq!(bwd.arg_types, fwd.arg_types);
        (fwd, bwd)
    }

    /// Forward-mode directional derivative must equal <grad, v>.
    fn jvp_matches_grad(g: &DiffGraph, args: &[TensorVal], r: &mut Lcg) {
        let (_, grads) = value_and_grad(g, args).unwrap();
        let tangents: Vec<TensorVal> = args
            .iter()
            .map(|a| if a.dtype() == DType::F64 { r.tensor(a.shape(), -1.0, 1.0) } else { TensorVal::zeros(a.dtype(), a.shape()).unwrap() })
            .collect();
        let (_, dout) = jvp(g, args, &tangents).unwrap();
        let want: f64 = args
            .iter()
            .zip(&grads)
            .zip(&tangents)
            .filter(|((a, _), _)| a.dtype() == DType::F64)
            .map(|((_, gr), t)| super::ad::tests::inner(gr, t))
            .sum();
        let got = dout[0].to_f64_vec()[0];
        assert!((got - want).abs() <= 1e-9 * want.abs().max(1.0), "{}: jvp {} vs <grad, v> {}", g.name, got, want);
        // And the VJP with a unit cotangent reproduces the gradient.
        let (_, ct) = vjp(g, args, &[TensorVal::scalar_f64(1.0)]).unwrap();
        for (a, b) in ct.iter().zip(&grads) {
            if a.dtype() == DType::F64 {
                assert_eq!(a.to_f64_vec(), b.to_f64_vec());
            }
        }
    }

    #[test]
    fn mlp_with_broadcast_bias_and_softmax_cross_entropy() {
        let mut r = Lcg(7);
        let (n, d, h, c) = (4, 3, 5, 3);
        let mut g = DiffGraph::new("mlp");
        let x = g.input("x", DType::F64, &[n, d]);
        let w1 = g.input("w1", DType::F64, &[d, h]);
        let b1 = g.input("b1", DType::F64, &[h]);
        let w2 = g.input("w2", DType::F64, &[h, c]);
        let b2 = g.input("b2", DType::F64, &[c]);
        let y = g.input("onehot", DType::F64, &[n, c]);
        let z1 = g.matmul(x, w1).unwrap();
        let a1 = g.add(z1, b1).unwrap(); // [n, h] + [h]
        let h1 = g.tanh(a1).unwrap();
        let z2 = g.matmul(h1, w2).unwrap();
        let logits = g.add(z2, b2).unwrap();
        let p = g.softmax(logits, 1).unwrap();
        let logp = g.log(p).unwrap();
        let yl = g.mul(y, logp).unwrap();
        let s = g.reduce_sum_all(yl).unwrap();
        let inv_n = g.scalar(DType::F64, -1.0 / n as f64).unwrap();
        let loss = g.mul(s, inv_n).unwrap();
        g.set_outputs(&[loss]).unwrap();
        let labels = [2usize, 0, 1, 2];
        let onehot = TensorVal::from_f64(&[n, c], (0..n * c).map(|i| f64::from(u8::from(labels[i / c] == i % c))).collect()).unwrap();
        let args = vec![
            r.tensor(&[n, d], -1.0, 1.0),
            r.tensor(&[d, h], -0.8, 0.8),
            r.tensor(&[h], -0.2, 0.2),
            r.tensor(&[h, c], -0.8, 0.8),
            r.tensor(&[c], -0.2, 0.2),
            onehot,
        ];
        let grads = check_grad_fd(&g, &args, FD_TOL);
        // The bias gradient is the batch-sum of the logit gradient (unbroadcast).
        assert_eq!(grads[4].shape(), &[c]);
        let gsum: f64 = grads[4].to_f64_vec().iter().sum();
        assert!(gsum.abs() < 1e-12, "softmax-CE bias gradients sum to zero, got {}", gsum);
        jvp_matches_grad(&g, &args, &mut r);
        let (fwd, bwd) = export(&g);
        assert_eq!(fwd.count("stablehlo.dot_general"), 2);
        assert!(fwd.count("stablehlo.broadcast_in_dim") >= 2);
        assert!(bwd.count("stablehlo.dot_general") >= 6);
        assert!(bwd.count("stablehlo.reduce") >= fwd.count("stablehlo.reduce") + 2, "unbroadcast_to lowers to reduce");
        assert_eq!(fwd.indexed_ops(), 0);
    }

    #[test]
    fn cnn_with_strided_padded_conv_bias_relu_and_linear_head() {
        let mut r = Lcg(11);
        let cfg = ConvCfg::new([2, 2], [(1, 1), (1, 0)]);
        let mut g = DiffGraph::new("cnn");
        let x = g.input("x", DType::F64, &[2, 2, 6, 5]);
        let w = g.input("w", DType::F64, &[3, 2, 3, 3]);
        let b = g.input("b", DType::F64, &[3]);
        let wh = g.input("wh", DType::F64, &[18, 2]);
        let bh = g.input("bh", DType::F64, &[2]);
        let t = g.input("target", DType::F64, &[2, 2]);
        let y = g.conv2d(x, w, Some(b), cfg).unwrap();
        // H: (6 + 2 - 3) / 2 + 1 = 3; W: (5 + 1 - 3) / 2 + 1 = 2.
        assert_eq!(g.shape(y), &[2, 3, 3, 2]);
        let a = g.relu(y).unwrap();
        let f = g.reshape(a, &[2, 18]).unwrap();
        let z = g.matmul(f, wh).unwrap();
        let logits = g.add(z, bh).unwrap();
        let d = g.sub(logits, t).unwrap();
        let sq = g.mul(d, d).unwrap();
        let loss = g.reduce_sum_all(sq).unwrap();
        g.set_outputs(&[loss]).unwrap();
        let args = vec![
            r.signed(&[2, 2, 6, 5], 0.1, 1.0),
            r.signed(&[3, 2, 3, 3], 0.05, 0.6),
            r.tensor(&[3], 0.05, 0.3),
            r.tensor(&[18, 2], -0.5, 0.5),
            r.tensor(&[2], -0.1, 0.1),
            r.tensor(&[2, 2], -1.0, 1.0),
        ];
        // Keep every pre-activation away from the relu kink so central FD is valid.
        let pre = g.eval(&args).unwrap();
        assert!(pre[0].to_f64_vec()[0].is_finite());
        let mut probe = DiffGraph::new("probe");
        let px = probe.input("x", DType::F64, &[2, 2, 6, 5]);
        let pw = probe.input("w", DType::F64, &[3, 2, 3, 3]);
        let pb = probe.input("b", DType::F64, &[3]);
        let py = probe.conv2d(px, pw, Some(pb), cfg).unwrap();
        probe.set_outputs(&[py]).unwrap();
        let acts = probe.eval(&args[..3]).unwrap()[0].to_f64_vec();
        assert!(acts.iter().all(|v| v.abs() > 1e-4), "pre-activation too close to the relu kink");
        assert!(acts.iter().any(|&v| v < 0.0) && acts.iter().any(|&v| v > 0.0), "relu must both pass and block");
        check_grad_fd(&g, &args, FD_TOL);
        jvp_matches_grad(&g, &args, &mut r);
        let (fwd, bwd) = export(&g);
        assert_eq!(fwd.count("stablehlo.convolution"), 1);
        // Forward conv + input-gradient (reverse + lhs-dilated conv) + weight-gradient conv.
        assert_eq!(bwd.count("stablehlo.convolution"), 3);
        assert_eq!(bwd.count("stablehlo.reverse"), 1);
    }

    /// One pre-LN-free transformer block over gathered token embeddings.
    fn transformer(mask_fill: f64) -> DiffGraph {
        let (t, d, heads, v) = (4usize, 4usize, 2usize, 6usize);
        let dh = d / heads;
        let mut g = DiffGraph::new(if mask_fill.is_finite() { "transformer_big_neg" } else { "transformer_neg_inf" });
        let tok = g.input("tokens", DType::I64, &[t]);
        let emb = g.input("emb", DType::F64, &[v, d]);
        let pos = g.input("pos", DType::F64, &[t, d]);
        let wq = g.input("wq", DType::F64, &[d, d]);
        let wk = g.input("wk", DType::F64, &[d, d]);
        let wv = g.input("wv", DType::F64, &[d, d]);
        let wo = g.input("wo", DType::F64, &[d, d]);
        let gamma = g.input("gamma", DType::F64, &[d]);
        let beta = g.input("beta", DType::F64, &[d]);
        let target = g.input("target", DType::F64, &[t, d]);
        let e = g.gather(emb, tok, 0).unwrap();
        let x = g.add(e, pos).unwrap();
        // [t, d] -> [heads, t, dh]
        let split = |g: &mut DiffGraph, w: NodeId| -> NodeId {
            let p = g.matmul(x, w).unwrap();
            let p = g.reshape(p, &[t, heads, dh]).unwrap();
            g.transpose(p, &[1, 0, 2]).unwrap()
        };
        let q = split(&mut g, wq);
        let k = split(&mut g, wk);
        let vv = split(&mut g, wv);
        let kt = g.transpose(k, &[0, 2, 1]).unwrap();
        let scores = g.bmm(q, kt).unwrap(); // [heads, t, t]
        let scale = g.scalar(DType::F64, 1.0 / (dh as f64).sqrt()).unwrap();
        let scores = g.mul(scores, scale).unwrap();
        // Causal mask from integer positions: row >= col, broadcast over heads.
        let rows = g.constant(TensorVal::from_i64(&[t, 1], (0..t as i64).collect()).unwrap());
        let cols = g.constant(TensorVal::from_i64(&[1, t], (0..t as i64).collect()).unwrap());
        let causal = g.ge(rows, cols).unwrap();
        let fill = g.scalar(DType::F64, mask_fill).unwrap();
        let masked = g.select(causal, scores, fill).unwrap();
        let att = g.softmax(masked, 2).unwrap();
        let ctx = g.bmm(att, vv).unwrap(); // [heads, t, dh]
        let parts: Vec<NodeId> = (0..heads)
            .map(|hd| {
                let s = g.window(ctx, &[hd, 0, 0], &[1, t, dh]).unwrap();
                g.reshape(s, &[t, dh]).unwrap()
            })
            .collect();
        let merged = g.concatenate(&parts, 1).unwrap(); // [t, d]
        let proj = g.matmul(merged, wo).unwrap();
        let res = g.add(x, proj).unwrap();
        let y = g.layernorm(res, gamma, beta, 1e-5).unwrap();
        let yt = g.mul(y, target).unwrap();
        let loss = g.reduce_sum_all(yt).unwrap();
        g.set_outputs(&[loss]).unwrap();
        g
    }

    fn transformer_args(r: &mut Lcg) -> Vec<TensorVal> {
        vec![
            TensorVal::from_i64(&[4], vec![5, 0, 3, 5]).unwrap(),
            r.tensor(&[6, 4], -1.0, 1.0),
            r.tensor(&[4, 4], -0.3, 0.3),
            r.tensor(&[4, 4], -0.9, 0.9),
            r.tensor(&[4, 4], -0.9, 0.9),
            r.tensor(&[4, 4], -0.9, 0.9),
            r.tensor(&[4, 4], -0.9, 0.9),
            r.tensor(&[4], 0.5, 1.5),
            r.tensor(&[4], -0.2, 0.2),
            r.tensor(&[4, 4], -1.0, 1.0),
        ]
    }

    #[test]
    fn transformer_block_with_gather_mha_causal_mask_layernorm_and_residual() {
        let mut r = Lcg(23);
        let args = transformer_args(&mut r);
        let big = transformer(-1e9);
        let inf = transformer(f64::NEG_INFINITY);
        let (vb, gb) = value_and_grad(&big, &args).unwrap();
        let (vi, gi) = value_and_grad(&inf, &args).unwrap();
        // exp(-1e9 - max) underflows to exactly 0, so both masks agree.
        assert!((vb.to_f64_vec()[0] - vi.to_f64_vec()[0]).abs() < 1e-12);
        for (a, b) in gb.iter().zip(&gi) {
            assert!(a.to_f64_vec().iter().zip(b.to_f64_vec()).all(|(x, y)| (x - y).abs() < 1e-12 && x.is_finite()));
        }
        for g in [&big, &inf] {
            let grads = check_grad_fd(g, &args, FD_TOL);
            // Token 5 appears twice: its embedding row accumulates both
            // positions' gradients (scatter_add); unused rows get exactly zero.
            let ge = grads[1].to_f64_vec();
            assert!(ge[4..8].iter().chain(&ge[8..12]).all(|&v| v == 0.0));
            assert!(ge[20..24].iter().any(|&v| v != 0.0));
            jvp_matches_grad(g, &args, &mut r);
            let (fwd, bwd) = export(g);
            assert_eq!(fwd.result_types.last().map(String::as_str), Some("tensor<i1>"), "gather guard result");
            assert_eq!((fwd.gathers, fwd.guarded_gathers), (1, 1));
            assert!(bwd.gathers >= 1 && bwd.scatters >= 1, "embedding gradient lowers to scatter");
            assert_eq!((bwd.gathers, bwd.scatters), (bwd.guarded_gathers, bwd.guarded_scatters));
            assert!(fwd.count("stablehlo.dot_general") >= 6, "QKV, two bmm, output projection");
            for op in ["select", "concatenate", "slice", "transpose", "compare", "reduce"] {
                assert!(fwd.count(&format!("stablehlo.{}", op)) > 0, "{} missing", op);
            }
        }
        // An out-of-range token is a bounds error on the oracle, never a clamp.
        let mut bad = args.clone();
        bad[0] = TensorVal::from_i64(&[4], vec![0, 6, 1, 2]).unwrap();
        match big.eval(&bad) {
            Err(AdError::Tensor(TensorError::Bounds { index, dim, .. })) => assert_eq!((index, dim), (6, 6)),
            other => panic!("expected a bounds error, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn finite_multi_over_fin3_categorical() {
        // E[f_i(theta)] with i ~ categorical(softmax(logits)), i in Fin[3];
        // branch 2 nests a flip, so the enumeration is a two-level tree.
        let mut g = DiffGraph::new("fin3");
        let logits = g.input("logits", DType::F64, &[3]);
        let theta = g.input("theta", DType::F64, &[2]);
        let q = g.input("q", DType::F64, &[]);
        let probs = g.softmax(logits, 0).unwrap();
        let prog = Multi::Categorical {
            probs,
            k: Rc::new(move |g: &mut DiffGraph, i: usize| -> Result<Multi, AdError> {
                Ok(match i {
                    0 => {
                        let sq = g.mul(theta, theta)?;
                        Multi::Pure(g.reduce_sum_all(sq)?)
                    }
                    1 => {
                        let e = g.exp(theta)?;
                        Multi::Pure(g.reduce_sum_all(e)?)
                    }
                    _ => Multi::Flip {
                        p: q,
                        k: Rc::new(move |g: &mut DiffGraph, b: bool| -> Result<Multi, AdError> {
                            let s = if b { g.sin(theta)? } else { g.cos(theta)? };
                            Ok(Multi::Pure(g.reduce_sum_all(s)?))
                        }),
                    },
                })
            }),
        };
        let m = enumerate_multi(&mut g, prog, &FiniteMulti::default()).unwrap();
        g.set_outputs(&[m]).unwrap();
        let (lv, tv, qv) = ([0.2, -0.4, 0.7], [0.3, -1.1], 0.35);
        let args = vec![
            TensorVal::from_f64(&[3], lv.to_vec()).unwrap(),
            TensorVal::from_f64(&[2], tv.to_vec()).unwrap(),
            TensorVal::scalar_f64(qv),
        ];
        let z: f64 = lv.iter().map(|l: &f64| l.exp()).sum();
        let p: Vec<f64> = lv.iter().map(|l| l.exp() / z).collect();
        let f0: f64 = tv.iter().map(|t| t * t).sum();
        let f1: f64 = tv.iter().map(|t: &f64| t.exp()).sum();
        let f2: f64 = qv * tv.iter().map(|t: &f64| t.sin()).sum::<f64>() + (1.0 - qv) * tv.iter().map(|t: &f64| t.cos()).sum::<f64>();
        let want = p[0] * f0 + p[1] * f1 + p[2] * f2;
        let (v, grads) = value_and_grad(&g, &args).unwrap();
        assert!((v.to_f64_vec()[0] - want).abs() < 1e-14);
        // d/dq E = p2 * (sum sin - sum cos), exactly.
        let dq = p[2] * (tv.iter().map(|t: &f64| t.sin()).sum::<f64>() - tv.iter().map(|t: &f64| t.cos()).sum::<f64>());
        assert!((grads[2].to_f64_vec()[0] - dq).abs() < 1e-14);
        check_grad_fd(&g, &args, FD_TOL);
        jvp_matches_grad(&g, &args, &mut Lcg(5));
        assert_eq!(g.nodes().iter().filter(|n| matches!(n.op, DiffOp::FiniteEnum { .. })).count(), 2);
        let (fwd, bwd) = export(&g);
        assert!(fwd.count("stablehlo.slice") >= 5, "one weight slice per branch");
        assert!(bwd.count("stablehlo.multiply") > fwd.count("stablehlo.multiply"));
        // A Fin[3] tree over the 4096-branch bound is rejected, not truncated.
        let mut h = DiffGraph::new("too_many");
        let lg = h.input("logits", DType::F64, &[3]);
        let pr = h.softmax(lg, 0).unwrap();
        fn deep(probs: NodeId, depth: usize, leaf: NodeId) -> Multi {
            if depth == 0 {
                return Multi::Pure(leaf);
            }
            Multi::Categorical { probs, k: Rc::new(move |_g: &mut DiffGraph, _i: usize| -> Result<Multi, AdError> { Ok(deep(probs, depth - 1, leaf)) }) }
        }
        let err = enumerate_multi(&mut h, deep(pr, 8, lg), &FiniteMulti::default()).unwrap_err();
        assert_eq!(err.code(), "E_AD_UNBOUNDED_MULTI");
    }
}
