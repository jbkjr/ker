//! Ker v1.0 Combinatorial 12-Axis Feature-Triple Differential Fuzzer (PLAN_V1.md §5).
//!
//! Deterministically synthesizes well-typed locked-v1.0 Ker programs covering all
//! C(12, 3) = 220 distinct 3-way combinations of 12 orthogonal language axes
//! spanning v0.2–v0.8, with rich seed-driven structural variation and genuine
//! cross-axis data and control-flow interactions:
//!
//!   1. `VarLoopFloorMod`        — `var`, `for`/`while`, `break`/`continue`, `floor_div`/`%`
//!   2. `StructNestedPlace`      — nominal `struct`, `{ ..s, f: v }`, unique + shared-row `grid[i][j] = v`
//!   3. `DictSortedSetLawZero`   — `Dict[Float, Int]`, `SortedDict[Float, Int]`, `Set[Float]` with `-0.0`, `+0.0`, `NaN`
//!   4. `TailStateHandler`       — default tail-resumptive `effect` + `handle ... state`
//!   5. `AbortWithFinally`       — `-> Never` aborting op + LIFO `finally` (normal, abort, nested, abort-in-finally)
//!   6. `MultiShotVarCow`        — `multi` effect + `ctl` one-shot continuation (resume & drop) + `var` COW across branches
//!   7. `MaskDupNested`          — nested same-effect handlers + polymorphic `Mask`/`Dup`/`MaskBehind`
//!   8. `ClosuresTraitsGenerics` — closures capturing heap values + generic `trait` dispatch + `impl`
//!   9. `OverflowIsolateTrap`    — checked `i64` overflow / div-by-zero / OOB traps (both `isolate::run` and raw exit-3)
//!  10. `ParMapAndShared`        — multi-core `par_map` + `shared::{new,read,swap}` over arrays/dicts/tensors
//!  11. `TensorCompFbip`         — `Tensor[Float, ...]`, `derive(Ix)`, `[i, j => ...]`, self-transpose & broadcast FBIP aliasing, `tensor::sized`/`window`, strict `-0.0` `sum`
//!  12. `CompileTimeAD`          — `ad::{grad,value_and_grad,jvp,vjp,stop_gradient}`, `tensor::select` w/ `inf`/`NaN`, `broadcast`/`softmax`/`layernorm`, finite `multi` enumeration
//!
//! Differential oracle gate (every synthesized program):
//!   - `ker check` exits 0 (zero generator bugs).
//!   - `ker run --eval` AND `ker run --native-only --asan --stats` run under
//!     `KER_MEM_LIMIT_MB=1024`, a 30s wall timeout, and a 4 GiB RSS watchdog.
//!   - Exact stdout match, exact exit code match (`0` or `3`), matching trap
//!     category on exit `3`, zero ASan/UBSan messages, and `live_bytes=0` on
//!     every exit-0 run.
//!
//! Mode selection (zero `#[ignore]`):
//!   - Default (`KER_FUZZ_SEEDS_PER_TRIPLE=1`): all 220 distinct triples.
//!   - Full campaign (`KER_FUZZ_SEEDS_PER_TRIPLE=5`): 1,100 distinct programs.
//!   - Optional `KER_FUZZ_SAVE_FAILURES=<dir>`: dump any failing `.ker` reproducers.

use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

const KER: &str = env!("CARGO_BIN_EXE_ker");

/// Hard safety limits enforced on every subprocess.
const SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_RSS_BYTES: u64 = 4u64 * 1024 * 1024 * 1024; // 4 GiB
const KER_MEM_LIMIT_MB: &str = "1024";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// 12 orthogonal feature axes

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Feature {
    VarLoopFloorMod,
    StructNestedPlace,
    DictSortedSetLawZero,
    TailStateHandler,
    AbortWithFinally,
    MultiShotVarCow,
    MaskDupNested,
    ClosuresTraitsGenerics,
    OverflowIsolateTrap,
    ParMapAndShared,
    TensorCompFbip,
    CompileTimeAD,
}

impl Feature {
    fn tag(self) -> &'static str {
        match self {
            Feature::VarLoopFloorMod => "varloop",
            Feature::StructNestedPlace => "structplace",
            Feature::DictSortedSetLawZero => "dictlaw0",
            Feature::TailStateHandler => "tailstate",
            Feature::AbortWithFinally => "abortfin",
            Feature::MultiShotVarCow => "multicow",
            Feature::MaskDupNested => "maskdup",
            Feature::ClosuresTraitsGenerics => "closuretrait",
            Feature::OverflowIsolateTrap => "trapisolate",
            Feature::ParMapAndShared => "parshared",
            Feature::TensorCompFbip => "tensorfbip",
            Feature::CompileTimeAD => "compilead",
        }
    }
}

const ALL_FEATURES: [Feature; 12] = [
    Feature::VarLoopFloorMod,
    Feature::StructNestedPlace,
    Feature::DictSortedSetLawZero,
    Feature::TailStateHandler,
    Feature::AbortWithFinally,
    Feature::MultiShotVarCow,
    Feature::MaskDupNested,
    Feature::ClosuresTraitsGenerics,
    Feature::OverflowIsolateTrap,
    Feature::ParMapAndShared,
    Feature::TensorCompFbip,
    Feature::CompileTimeAD,
];

/// Enumerate all C(12, 3) = 220 distinct 3-way feature triples.
fn all_feature_triples() -> Vec<[Feature; 3]> {
    let n = ALL_FEATURES.len();
    let mut out = Vec::with_capacity(220);
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                out.push([ALL_FEATURES[i], ALL_FEATURES[j], ALL_FEATURES[k]]);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 RNG

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound
    }

    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next() % span) as i64
    }

    /// Pick a clean dyadic float so exact representation is unambiguous.
    fn dyadic(&mut self, lo_quarters: i64, hi_quarters: i64) -> f64 {
        (self.range(lo_quarters, hi_quarters) as f64) * 0.25
    }
}

fn fmt_f64(v: f64) -> String {
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        s
    } else {
        format!("{s}.0")
    }
}

// ---------------------------------------------------------------------------
// Synthesized test case

#[derive(Clone, Debug)]
struct FuzzCase {
    index: usize,
    seed: u64,
    triple: [Feature; 3],
    name: String,
    source: String,
    expect_raw_trap: bool,
}

fn generate_case(index: usize, triple_idx: usize, seed: u64, triple: [Feature; 3]) -> FuzzCase {
    let mixed_seed = seed
        .wrapping_mul(0x517c_c1b7_2722_0a95)
        .wrapping_add((triple_idx as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut rng = Rng::new(mixed_seed);
    let has = |f: Feature| triple.contains(&f);

    let name = format!(
        "t{:03}_s{}_{}_{}_{}",
        triple_idx,
        seed,
        triple[0].tag(),
        triple[1].tag(),
        triple[2].tag()
    );

    // For triples containing OverflowIsolateTrap, alternate between:
    //   - contained-only `isolate::run` traps (exit 0 + live_bytes=0 check)
    //   - contained `isolate::run` traps + final raw exit-3 trap after all 3 axes run
    let expect_raw_trap = has(Feature::OverflowIsolateTrap) && ((triple_idx as u64 + seed) % 2 == 1);

    let mut s = String::with_capacity(4096);
    let _ = writeln!(s, "// Fuzz case={name} seed={seed} triple={triple:?} raw_trap={expect_raw_trap}\n");

    // -----------------------------------------------------------------------
    // Top-level types, traits, effects, and helper functions

    if has(Feature::StructNestedPlace) {
        let _ = writeln!(
            s,
            "struct Cell {{\n  sum: Int,\n  steps: Int,\n  tag: String,\n}}\n"
        );
    }

    if has(Feature::TailStateHandler) {
        let _ = writeln!(
            s,
            "effect Tally {{\n  bump(delta: Int) -> Int\n  peek() -> Int\n}}\n"
        );
    }

    if has(Feature::AbortWithFinally) {
        let _ = writeln!(
            s,
            "effect Bail {{\n  bail(code: Int) -> Never\n}}\n\n\
             effect InnerBail {{\n  inner_bail(code: Int) -> Never\n}}\n"
        );
    }

    if has(Feature::MultiShotVarCow) {
        let _ = writeln!(
            s,
            "effect Choice {{\n  multi choose() -> Bool\n}}\n\n\
             effect PostWrap {{\n  ctl wrap(x: Int) -> Int\n}}\n"
        );
        let cow_a = rng.range(2, 9);
        let cow_b = rng.range(3, 11);
        let double_branch = (seed + triple_idx as u64) % 2 == 0;
        if double_branch {
            // 2 nested `choose()` => 4 resumed branches with array COW
            let _ = writeln!(
                s,
                "fn multi_cow_pure(base: Int) -> (Int, Int) {{\n\
                 \x20 handle {{\n\
                 \x20   var n = base\n\
                 \x20   var arr = [base, base + 1, base + 2]\n\
                 \x20   let p1 = choose()\n\
                 \x20   if p1 {{ n += {cow_a}; arr[0] = n }} else {{ n -= {cow_b}; arr[1] = n }}\n\
                 \x20   let p2 = choose()\n\
                 \x20   if p2 {{ arr[2] += {cow_a} }} else {{ arr[2] -= {cow_b} }}\n\
                 \x20   n + arr[0] + arr[1] + arr[2]\n\
                 \x20 }} {{\n\
                 \x20   return(v) => (v, v),\n\
                 \x20   choose() => {{\n\
                 \x20     let (t1, t2) = resume(true)\n\
                 \x20     let (f1, f2) = resume(false)\n\
                 \x20     (t1 + f1, t2 - f2)\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}\n"
            );
        } else {
            let _ = writeln!(
                s,
                "fn multi_cow_pure(base: Int) -> (Int, Int) {{\n\
                 \x20 handle {{\n\
                 \x20   var n = base\n\
                 \x20   var arr = [base, base + 1, base + 2]\n\
                 \x20   let pick = choose()\n\
                 \x20   if pick {{\n\
                 \x20     n += {cow_a}\n\
                 \x20     arr[0] = n\n\
                 \x20     arr[2] += {cow_a}\n\
                 \x20   }} else {{\n\
                 \x20     n -= {cow_b}\n\
                 \x20     arr[1] = n\n\
                 \x20     arr[2] -= {cow_b}\n\
                 \x20   }}\n\
                 \x20   n + arr[0] + arr[1] + arr[2]\n\
                 \x20 }} {{\n\
                 \x20   return(v) => (v, 0),\n\
                 \x20   choose() => {{\n\
                 \x20     let (t, _) = resume(true)\n\
                 \x20     let (f, _) = resume(false)\n\
                 \x20     (t, f)\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}\n"
            );
        }
    }

    if has(Feature::MaskDupNested) {
        let mask_delta = rng.range(1, 5);
        let mask_variant = (seed + triple_idx as u64) % 3;
        let _ = writeln!(
            s,
            "effect Tag {{\n  tag(msg: String) -> Int\n}}\n\n\
             fn hide_tag(f: () -> a ! e) -> a ! {{Tag | e}} {{\n  f()\n}}\n\n\
             fn swallow_tag(body: () -> a ! {{Tag | e}}) -> a ! {{Console | e}} {{\n\
             \x20 handle body() {{\n\
             \x20   tag(m) => {{ println(\"swallow:{{m}}\"); resume(7) }}\n\
             \x20 }}\n\
             }}\n\n\
             fn fwd_tag(label: String, body: () -> a ! {{Tag | e}}) -> a ! {{Tag, Console | e}} {{\n\
             \x20 handle body() {{\n\
             \x20   tag(m) => {{\n\
             \x20     println(\"fwd:{{label}}:{{m}}\")\n\
             \x20     resume(tag(m) + {mask_delta})\n\
             \x20   }}\n\
             \x20 }}\n\
             }}\n"
        );
        if has(Feature::AbortWithFinally) {
            let _ = writeln!(
                s,
                "fn fwd_tag_fin(label: String, body: () -> a ! {{Tag | e}}) -> a ! {{Tag, Console | e}} where OneShot[e] {{\n\
                 \x20 handle body() state seen = 0 {{\n\
                 \x20   tag(m) => {{\n\
                 \x20     seen += 1\n\
                 \x20     println(\"fwdfin:{{label}}:{{m}}\")\n\
                 \x20     resume(tag(m) + 1)\n\
                 \x20   }}\n\
                 \x20   finally => {{\n\
                 \x20     let _ = tag(\"{{label}}.fin={{seen}}\")\n\
                 \x20     ()\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}\n\n\
                 fn lib_mask(f: () -> Int ! e) -> (Int, Int) ! {{Console | e}} where OneShot[e] {{\n\
                 \x20 handle {{\n\
                 \x20   let own = tag(\"lib-own\")\n\
                 \x20   let res = fwd_tag_fin(\"LF\", fn() {{ fwd_tag(\"LP\", fn() {{ hide_tag(f) }}) }})\n\
                 \x20   (own, res)\n\
                 \x20 }} {{\n\
                 \x20   tag(m) => {{\n\
                 \x20     println(\"lib-saw:{{m}}\")\n\
                 \x20     resume(str::len(m))\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}\n"
            );
        } else if mask_variant == 0 {
            let _ = writeln!(
                s,
                "fn lib_mask(f: () -> Int ! e) -> (Int, Int) ! {{Console | e}} {{\n\
                 \x20 handle {{\n\
                 \x20   let own = tag(\"lib-own\")\n\
                 \x20   let res = fwd_tag(\"LP\", fn() {{ hide_tag(fn() {{ hide_tag(f) }}) }})\n\
                 \x20   (own, res)\n\
                 \x20 }} {{\n\
                 \x20   tag(m) => {{\n\
                 \x20     println(\"lib-saw:{{m}}\")\n\
                 \x20     resume(str::len(m))\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}\n"
            );
        } else if mask_variant == 1 {
            // Two forwarders + swallow layer around hidden callback
            let _ = writeln!(
                s,
                "fn lib_mask(f: () -> Int ! e) -> (Int, Int) ! {{Console | e}} {{\n\
                 \x20 handle {{\n\
                 \x20   let own = tag(\"lib-own\")\n\
                 \x20   let res = fwd_tag(\"L1\", fn() {{ swallow_tag(fn() {{ let _ = tag(\"lib-mid\"); hide_tag(f) }}) }})\n\
                 \x20   (own, res)\n\
                 \x20 }} {{\n\
                 \x20   tag(m) => {{\n\
                 \x20     println(\"lib-saw:{{m}}\")\n\
                 \x20     resume(str::len(m))\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}\n"
            );
        } else {
            // `with` callback form + nested forwarders
            let _ = writeln!(
                s,
                "fn lib_mask(f: () -> Int ! e) -> (Int, Int) ! {{Console | e}} {{\n\
                 \x20 handle {{\n\
                 \x20   let own = tag(\"lib-own\")\n\
                 \x20   let res = {{\n\
                 \x20     with fwd_tag(\"LW\")\n\
                 \x20     let _ = hide_tag(fn() {{ tag(\"lib-dup\") }})\n\
                 \x20     hide_tag(f)\n\
                 \x20   }}\n\
                 \x20   (own, res)\n\
                 \x20 }} {{\n\
                 \x20   tag(m) => {{\n\
                 \x20     println(\"lib-saw:{{m}}\")\n\
                 \x20     resume(str::len(m))\n\
                 \x20   }}\n\
                 \x20 }}\n\
                 }}\n"
            );
        }
    }

    if has(Feature::ClosuresTraitsGenerics) {
        let mult = rng.range(2, 6);
        let _ = writeln!(
            s,
            "trait Score[a] {{\n  total fn score(self: a, bias: Int) -> Int\n}}\n\n\
             struct Pack {{\n  base: Int,\n  weights: Array[Int],\n}}\n\n\
             impl Score[Int] {{\n  fn score(self, bias) {{\n    self * {mult} + bias\n  }}\n}}\n\n\
             impl Score[Pack] {{\n  fn score(self, bias) {{\n    fold(self.weights, self.base + bias, fn(acc, w) {{ acc + w }})\n  }}\n}}\n"
        );
        if has(Feature::StructNestedPlace) {
            let _ = writeln!(
                s,
                "impl Score[Cell] {{\n  fn score(self, bias) {{\n    self.sum + self.steps * 2 + str::len(self.tag) + bias\n  }}\n}}\n"
            );
        }
        let _ = writeln!(
            s,
            "fn sum_scores(xs: Array[a], bias: Int) -> Int where Score[a] {{\n\
             \x20 fold(xs, 0, fn(acc, x) {{ acc + x.score(bias) }})\n\
             }}\n\n\
             fn make_heap_adder(xs: Array[Int], prefix: String) -> (Int) -> (Int, String) {{\n\
             \x20 fn(v: Int) {{\n\
             \x20   let s = fold(xs, v, fn(acc, x) {{ acc + x }})\n\
             \x20   (s, \"{{prefix}}:{{s}}\")\n\
             \x20 }}\n\
             }}\n"
        );
    }

    if has(Feature::TensorCompFbip) {
        let _ = writeln!(s, "type Axis3 = Ax0 | Ax1 | Ax2 derive(Ix)\n");
        let _ = writeln!(
            s,
            "total fn sym_trace(m: Tensor[Float, (Fin[3], Fin[3])]) -> Float {{\n\
             \x20 let mt = tensor::transpose(m)\n\
             \x20 let sym = m + mt\n\
             \x20 sum(for i => sym[i, i])\n\
             }}\n\n\
             total fn axis_dot(a: Tensor[Float, Axis3], b: Tensor[Float, Axis3]) -> Float {{\n\
             \x20 sum(for ax => a[ax] * b[ax])\n\
             }}\n\n\
             fn unique_bcast_view(a: Float, b: Float, c: Float) -> Tensor[Float, (Fin[2], Fin[3])] {{\n\
             \x20 let v: Tensor[Float, Fin[3]] = tensor::from_array([a, b, c])\n\
             \x20 tensor::broadcast(v)\n\
             }}\n"
        );
    }

    if has(Feature::CompileTimeAD) {
        let c3 = fmt_f64(rng.dyadic(1, 8));
        let c2 = fmt_f64(rng.dyadic(-6, 6));
        let c1 = fmt_f64(rng.dyadic(-4, 8));
        let p0 = fmt_f64(rng.dyadic(1, 3));
        let p1 = fmt_f64(rng.dyadic(1, 3));
        let p2 = fmt_f64(rng.dyadic(1, 3));
        if has(Feature::TensorCompFbip) {
            // Cross-axis: differentiate finite multi over derive(Ix) enum Axis3!
            let _ = writeln!(s, "effect AdPickAx {{\n  multi ad_pick_ax() -> Axis3\n}}\n");
            let _ = writeln!(
                s,
                "total fn ad_expected_ax(w: Tensor[Float, Axis3]) -> Float {{\n\
                 \x20 let probs: Tensor[Float, Axis3] = tensor::from_array([{p0}, {p1}, {p2}])\n\
                 \x20 handle {{\n\
                 \x20   let ax = ad_pick_ax()\n\
                 \x20   w[ax] * w[ax] * w[ax]\n\
                 \x20 }} {{\n\
                 \x20   return(v) => v,\n\
                 \x20   ad_pick_ax() => sum(for i => probs[i] * resume(i)),\n\
                 \x20 }}\n\
                 }}\n"
            );
        } else {
            let _ = writeln!(s, "effect AdPick {{\n  multi ad_pick() -> Fin[3]\n}}\n");
            let _ = writeln!(
                s,
                "total fn ad_expected_fin(w: Tensor[Float, Fin[3]]) -> Float {{\n\
                 \x20 let probs: Tensor[Float, Fin[3]] = tensor::from_array([{p0}, {p1}, {p2}])\n\
                 \x20 handle {{\n\
                 \x20   let k = ad_pick()\n\
                 \x20   w[k] * w[k] * w[k]\n\
                 \x20 }} {{\n\
                 \x20   return(v) => v,\n\
                 \x20   ad_pick() => sum(for i => probs[i] * resume(i)),\n\
                 \x20 }}\n\
                 }}\n"
            );
        }
        let _ = writeln!(
            s,
            "total fn ad_poly(x: Float) -> Float {{\n\
             \x20 {c3} * x * x * x + {c2} * x * x + {c1} * x\n\
             }}\n\n\
             total fn ad_stop_quad(x: Tensor[Float, Fin[3]]) -> Float {{\n\
             \x20 let sg = ad::stop_gradient(x)\n\
             \x20 tensor::sum_strict(x * sg + x * x)\n\
             }}\n\n\
             total fn ad_select_inf(x: Tensor[Float, Fin[3]]) -> Float {{\n\
             \x20 let zero: Tensor[Float, Fin[3]] = tensor::zeros()\n\
             \x20 let one: Tensor[Float, Fin[3]] = tensor::ones()\n\
             \x20 let ok = tensor::gt(x, zero)\n\
             \x20 let safe_x = tensor::select(ok, x, one)\n\
             \x20 let pos_inf = one / zero\n\
             \x20 let neg_inf = tensor::neg(pos_inf)\n\
             \x20 let nan_t = pos_inf - pos_inf\n\
             \x20 let b1 = tensor::select(ok, safe_x * safe_x + safe_x, pos_inf)\n\
             \x20 let b2 = tensor::select(ok, b1, neg_inf)\n\
             \x20 let b3 = tensor::select(ok, b2, nan_t)\n\
             \x20 tensor::sum_strict(tensor::select(ok, b3, zero))\n\
             }}\n\n\
             total fn ad_mlp_loss(p: (Tensor[Float, (Fin[3], Fin[2])], Tensor[Float, Fin[2]])) -> Float {{\n\
             \x20 let (w, b) = p\n\
             \x20 let x: Tensor[Float, (Fin[2], Fin[3])] = tensor::from_array([0.5, -1.0, 0.25, -0.5, 1.5, 0.75])\n\
             \x20 let bias: Tensor[Float, (Fin[2], Fin[2])] = tensor::broadcast(b)\n\
             \x20 let h = tensor::relu(x @ w + bias)\n\
             \x20 tensor::sum_strict(h * h)\n\
             }}\n"
        );
    }

    if has(Feature::OverflowIsolateTrap) {
        let _ = writeln!(
            s,
            "fn dyn_zero(x: Int) -> Int {{\n\
             \x20 int::rem(x * 2, 2)\n\
             }}\n\n\
             fn fmt_trap(r: Result[Int, TrapInfo]) -> String {{\n\
             \x20 match r {{\n\
             \x20   Ok(v) => \"ok:{{v}}\",\n\
             \x20   Err(t) => \"trap:{{t.category}}\",\n\
             \x20 }}\n\
             }}\n"
        );
    }

    if has(Feature::ParMapAndShared) {
        let pm_mult = rng.range(2, 7);
        let _ = writeln!(
            s,
            "fn par_work(x: Int) -> Int {{\n\
             \x20 var v = x * {pm_mult} + 1\n\
             \x20 var i = 0\n\
             \x20 while i < 4 {{\n\
             \x20   v = floor_div(v + i * 3, 2) + (v % 5)\n\
             \x20   i += 1\n\
             \x20 }}\n\
             \x20 v\n\
             }}\n"
        );
    }

    // -----------------------------------------------------------------------
    // main()

    let main_eff = if has(Feature::ParMapAndShared) {
        "! {Console, Sync}"
    } else {
        "! Console"
    };
    let _ = writeln!(s, "fn main() {main_eff} {{");

    let init_acc = rng.range(-19, 23);
    let _ = writeln!(s, "  var acc = {init_acc}");

    // Axis 2: StructNestedPlace
    if has(Feature::StructNestedPlace) {
        let s0 = rng.range(-10, 15);
        let g00 = rng.range(1, 9);
        let g01 = rng.range(1, 9);
        let g10 = rng.range(1, 9);
        let g11 = rng.range(1, 9);
        let nv = rng.range(50, 99);
        let _ = writeln!(s, "  var cell = Cell {{ sum: {s0}, steps: 0, tag: \"c{seed}\" }}");
        let _ = writeln!(s, "  cell = Cell {{ ..cell, sum: cell.sum + 3 }}");
        let _ = writeln!(s, "  var g_uniq = [[{g00}, {g01}], [{g10}, {g11}]]");
        let _ = writeln!(s, "  g_uniq[0][1] = {nv}");
        let _ = writeln!(s, "  g_uniq[1][0] += 5");
        let _ = writeln!(s, "  let shared_row = [{g00}, {g01}]");
        let _ = writeln!(s, "  var g_shared = [shared_row, shared_row]");
        let _ = writeln!(s, "  g_shared[0][1] = {nv} + 7");
        let _ = writeln!(
            s,
            "  println(\"struct:u={{g_uniq}}:s0={{g_shared[0]}}:s1={{g_shared[1]}}\")"
        );
        let _ = writeln!(s, "  acc += cell.sum + g_uniq[0][1] + g_shared[1][1]");
    }

    // Axis 3: DictSortedSetLawZero
    if has(Feature::DictSortedSetLawZero) {
        let v_z = rng.range(10, 40);
        let v_nz = rng.range(41, 80);
        let v_nan1 = rng.range(100, 140);
        let v_nan2 = rng.range(141, 180);
        let flip_order = (seed + triple_idx as u64) % 2 == 1;
        let _ = writeln!(s, "  let nan1 = 0.0 / 0.0");
        let _ = writeln!(s, "  let nan2 = (1.0 / 0.0) - (1.0 / 0.0)");
        if flip_order {
            let _ = writeln!(s, "  var fm: Dict[Float, Int] = [nan1: {v_nan1}, -0.0: {v_z}, 1.5: 2]");
            let _ = writeln!(s, "  fm[0.0] = {v_nz}");
            let _ = writeln!(s, "  fm[nan2] = {v_nan2}");
        } else {
            let _ = writeln!(s, "  var fm: Dict[Float, Int] = [0.0: {v_z}, 1.5: 2, nan1: {v_nan1}]");
            let _ = writeln!(s, "  fm[-0.0] = {v_nz}");
            let _ = writeln!(s, "  fm[nan2] = {v_nan2}");
        }
        let _ = writeln!(s, "  let fm_rev: Dict[Float, Int] = [1.5: 2, nan2: {v_nan2}, 0.0: {v_nz}]");
        let _ = writeln!(s, "  let fm_rm = dict::insert(dict::remove(fm, nan1), nan2, {v_nan2})");
        let _ = writeln!(s, "  var fsd: SortedDict[Float, Int] = sorted_dict::empty()");
        let _ = writeln!(s, "  fsd = sorted_dict::insert(fsd, 2.5, 25)");
        let _ = writeln!(s, "  fsd = sorted_dict::insert(fsd, nan1, {v_nan1})");
        let _ = writeln!(s, "  fsd = sorted_dict::insert(fsd, -1.5, -15)");
        let _ = writeln!(s, "  fsd = sorted_dict::insert(fsd, 0.0, {v_z})");
        let _ = writeln!(s, "  fsd = sorted_dict::insert(fsd, -0.0, {v_nz})");
        let _ = writeln!(s, "  fsd = sorted_dict::insert(fsd, nan2, {v_nan2})");
        let _ = writeln!(s, "  var fset: Set[Float] = set::empty()");
        let _ = writeln!(s, "  fset = set::insert(fset, nan1)");
        let _ = writeln!(s, "  fset = set::insert(fset, 0.0)");
        let _ = writeln!(s, "  fset = set::insert(fset, -0.0)");
        let _ = writeln!(s, "  fset = set::insert(fset, nan2)");
        let _ = writeln!(s, "  fset = set::insert(fset, -2.5)");
        let _ = writeln!(s, "  let fset2 = set::insert(set::remove(fset, -0.0), 0.0)");
        let _ = writeln!(
            s,
            "  println(\"law0:d={{fm.get_or(0.0, 0)}},{{fm.get_or(nan1, 0)}},{{fm.len()}}:sb={{dict::same_bindings(fm, fm_rev)}},{{dict::same_bindings(fm, fm_rm)}},{{fm == fm_rev}}:sd={{sorted_dict::entries(fsd)}}:rng={{sorted_dict::range(fsd, -2.0, 3.0)}}:set={{set::to_array(fset)}},{{fset == fset2}}:eq={{nan1 == nan2}},{{float::ieee_eq(nan1, nan2)}}\")"
        );
        let _ = writeln!(
            s,
            "  acc += fm.get_or(-0.0, 0) + sorted_dict::get_or(fsd, nan1, 0) + set::len(fset)"
        );
    }

    // Axis 1: VarLoopFloorMod
    if has(Feature::VarLoopFloorMod) {
        let n_for = rng.range(5, 11);
        let skip_k = rng.range(2, 4);
        let stop_k = n_for - 1;
        let div_pos = rng.range(3, 7);
        let div_neg = -rng.range(2, 6);
        let _ = writeln!(s, "  for i in range(0, {n_for}) {{");
        let _ = writeln!(s, "    if i % {skip_k} == 0 {{ continue }}");
        let _ = writeln!(s, "    if i == {stop_k} {{ break }}");
        let _ = writeln!(s, "    let q1 = floor_div(i - 5, {div_pos})");
        let _ = writeln!(s, "    let r1 = (i - 5) % {div_pos}");
        let _ = writeln!(s, "    let q2 = floor_div(i + 3, {div_neg})");
        let _ = writeln!(s, "    let r2 = (i + 3) % {div_neg}");
        let _ = writeln!(s, "    acc += q1 + r1 + q2 + r2");
        if has(Feature::StructNestedPlace) {
            let _ = writeln!(s, "    cell.sum += r1");
            let _ = writeln!(s, "    cell.steps += 1");
            let _ = writeln!(s, "    let row_i = i % 2");
            let _ = writeln!(s, "    let col_j = (i + 1) % 2");
            let _ = writeln!(s, "    g_uniq[row_i][col_j] += r1");
        }
        if has(Feature::DictSortedSetLawZero) {
            let _ = writeln!(s, "    let fk = if i % 2 == 0 {{ -0.0 }} else {{ 1.5 }}");
            let _ = writeln!(s, "    fm[fk] = fm.get_or(fk, 0) + i");
        }
        let _ = writeln!(s, "  }}");
        let w_lim = rng.range(3, 6);
        let _ = writeln!(s, "  var w = 0");
        let _ = writeln!(s, "  while w < {w_lim} {{");
        let _ = writeln!(s, "    w += 1");
        let _ = writeln!(s, "    if w == 2 {{ continue }}");
        let _ = writeln!(s, "    acc += floor_div(-w * 3, {div_pos}) + ((-w * 3) % {div_pos})");
        let _ = writeln!(s, "  }}");
        let _ = writeln!(s, "  println(\"varloop:acc={{acc}}:w={{w}}\")");
    }

    // Axis 8: ClosuresTraitsGenerics
    if has(Feature::ClosuresTraitsGenerics) {
        let bias = rng.range(-5, 9);
        let p0 = rng.range(1, 8);
        let p1 = rng.range(2, 9);
        let _ = writeln!(
            s,
            "  let packs = [Pack {{ base: {p0}, weights: [1, 2, 3] }}, Pack {{ base: {p1}, weights: [4, 5] }}]"
        );
        let _ = writeln!(s, "  let s_int = sum_scores([acc, {p0}, {p1}], {bias})");
        let _ = writeln!(s, "  let s_pack = sum_scores(packs, {bias})");
        let _ = writeln!(
            s,
            "  let adder = make_heap_adder([acc, s_int, s_pack], \"cap{seed}\")"
        );
        let _ = writeln!(s, "  let (cap_sum, cap_str) = adder({bias})");
        if has(Feature::StructNestedPlace) {
            let _ = writeln!(
                s,
                "  let s_cell = sum_scores([cell, Cell {{ ..cell, steps: cell.steps + 2 }}], {bias})"
            );
            let _ = writeln!(s, "  acc += s_cell");
            let _ = writeln!(s, "  println(\"trait:cell={{s_cell}}\")");
        }
        let _ = writeln!(
            s,
            "  println(\"trait:int={{s_int}}:pack={{s_pack}}:cap={{cap_sum}}:{{cap_str}}\")"
        );
        let _ = writeln!(s, "  acc += s_int + s_pack + cap_sum");
    }

    // Axis 4 & Axis 5: TailStateHandler and AbortWithFinally
    let replace_abort_in_finally = (seed + triple_idx as u64) % 3 == 2;
    if has(Feature::TailStateHandler) && has(Feature::AbortWithFinally) {
        let b1 = rng.range(2, 8);
        let b2 = rng.range(3, 9);
        let abort_code = rng.range(10, 50);
        let _ = writeln!(s, "  let (ab_res, st_final) = handle {{");
        let _ = writeln!(s, "    let _ = bump({b1})");
        let _ = writeln!(s, "    let ok_v = handle {{");
        let _ = writeln!(s, "      let t = bump({b2})");
        let _ = writeln!(s, "      t + 1");
        let _ = writeln!(s, "    }} state fin_s = 1 {{");
        let _ = writeln!(s, "      return(v) => v + fin_s,");
        let _ = writeln!(s, "      bail(c) => c,");
        let _ = writeln!(s, "      finally => {{");
        let _ = writeln!(s, "        let _ = bump(10)");
        let _ = writeln!(s, "        println(\"fin-ok:{{fin_s}}\")");
        let _ = writeln!(s, "      }}");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "    let err_v = handle {{");
        let _ = writeln!(s, "      handle {{");
        let _ = writeln!(s, "        let _ = bump(2)");
        let _ = writeln!(s, "        bail(peek() + {abort_code})");
        let _ = writeln!(s, "      }} state inner_s = 7 {{");
        let _ = writeln!(s, "        return(v) => v,");
        let _ = writeln!(s, "        inner_bail(c) => c,");
        let _ = writeln!(s, "        finally => {{");
        let _ = writeln!(s, "          let _ = bump(100)");
        let _ = writeln!(s, "          println(\"fin-inner:{{inner_s}}\")");
        let _ = writeln!(s, "        }}");
        let _ = writeln!(s, "      }}");
        let _ = writeln!(s, "    }} state outer_s = 9 {{");
        let _ = writeln!(s, "      return(v) => v,");
        let _ = writeln!(s, "      bail(c) => c + peek(),");
        let _ = writeln!(s, "      finally => {{");
        let _ = writeln!(s, "        let _ = bump(1000)");
        let _ = writeln!(s, "        println(\"fin-outer:{{outer_s}}\")");
        let _ = writeln!(s, "      }}");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "    ok_v + err_v");
        let _ = writeln!(s, "  }} state st = (acc, [1, 2]) {{");
        let _ = writeln!(s, "    return(v) => (v, st.0 + len(st.1)),");
        let _ = writeln!(s, "    bump(d) => {{");
        let _ = writeln!(s, "      let (n, xs) = st");
        let _ = writeln!(s, "      st = (n + d, push(xs, d))");
        let _ = writeln!(s, "      resume(n + d)");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "    peek() => resume(st.0),");
        let _ = writeln!(s, "  }}");
        let _ = writeln!(s, "  println(\"tail+abort:res={{ab_res}}:st={{st_final}}\")");
        let _ = writeln!(s, "  acc += ab_res + st_final");
    } else if has(Feature::TailStateHandler) {
        let b1 = rng.range(2, 9);
        let b2 = rng.range(3, 12);
        let _ = writeln!(s, "  let (tv, ts) = handle {{");
        let _ = writeln!(s, "    let a1 = bump({b1})");
        let _ = writeln!(s, "    let a2 = bump(a1 + {b2})");
        let _ = writeln!(s, "    a2 + peek()");
        let _ = writeln!(s, "  }} state st = (acc, [{b1}]) {{");
        let _ = writeln!(s, "    return(v) => (v, st.0 + len(st.1)),");
        let _ = writeln!(s, "    bump(d) => {{");
        let _ = writeln!(s, "      let (n, xs) = st");
        let _ = writeln!(s, "      st = (n + d, push(xs, d))");
        let _ = writeln!(s, "      resume(n + d)");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "    peek() => resume(st.0),");
        let _ = writeln!(s, "  }}");
        let _ = writeln!(s, "  println(\"tail:v={{tv}}:s={{ts}}\")");
        let _ = writeln!(s, "  acc += tv + ts");
    } else if has(Feature::AbortWithFinally) {
        let code = rng.range(11, 55);
        let _ = writeln!(s, "  let af_ok = handle {{");
        let _ = writeln!(s, "    acc + 5");
        let _ = writeln!(s, "  }} state tag_s = 1 {{");
        let _ = writeln!(s, "    return(v) => v + tag_s,");
        let _ = writeln!(s, "    bail(c) => c,");
        let _ = writeln!(s, "    finally => println(\"fin-normal:{{tag_s}}\"),");
        let _ = writeln!(s, "  }}");
        if replace_abort_in_finally {
            // Abort inside `finally` replacing an in-flight abort!
            let _ = writeln!(s, "  let af_ab = handle {{");
            let _ = writeln!(s, "    handle {{");
            let _ = writeln!(s, "      handle {{");
            let _ = writeln!(s, "        bail(acc + {code})");
            let _ = writeln!(s, "      }} state deep_s = 2 {{");
            let _ = writeln!(s, "        return(v) => v,");
            let _ = writeln!(s, "        finally => {{");
            let _ = writeln!(s, "          println(\"fin-replace:{{deep_s}}\")");
            let _ = writeln!(s, "          inner_bail({code} + 77)");
            let _ = writeln!(s, "        }}");
            let _ = writeln!(s, "      }}");
            let _ = writeln!(s, "    }} state mid_s = 3 {{");
            let _ = writeln!(s, "      return(v) => v,");
            let _ = writeln!(s, "      inner_bail(c) => c + mid_s,");
            let _ = writeln!(s, "      finally => println(\"fin-mid:{{mid_s}}\"),");
            let _ = writeln!(s, "    }}");
            let _ = writeln!(s, "  }} state out_s = 4 {{");
            let _ = writeln!(s, "    return(v) => v + out_s,");
            let _ = writeln!(s, "    bail(c) => c,");
            let _ = writeln!(s, "    finally => println(\"fin-out:{{out_s}}\"),");
            let _ = writeln!(s, "  }}");
        } else {
            let _ = writeln!(s, "  let af_ab = handle {{");
            let _ = writeln!(s, "    handle {{");
            let _ = writeln!(s, "      bail(acc + {code})");
            let _ = writeln!(s, "    }} state inner_s = 2 {{");
            let _ = writeln!(s, "      return(v) => v,");
            let _ = writeln!(s, "      inner_bail(c) => c,");
            let _ = writeln!(s, "      finally => println(\"fin-lifo-inner:{{inner_s}}\"),");
            let _ = writeln!(s, "    }}");
            let _ = writeln!(s, "  }} state outer_s = 3 {{");
            let _ = writeln!(s, "    return(v) => v,");
            let _ = writeln!(s, "    bail(c) => c + outer_s,");
            let _ = writeln!(s, "    finally => println(\"fin-lifo-outer:{{outer_s}}\"),");
            let _ = writeln!(s, "  }}");
        }
        let _ = writeln!(s, "  println(\"abortfin:ok={{af_ok}}:ab={{af_ab}}\")");
        let _ = writeln!(s, "  acc += af_ok + af_ab");
    }

    // Axis 6: MultiShotVarCow
    if has(Feature::MultiShotVarCow) {
        let ctl_add = rng.range(2, 7);
        let _ = writeln!(s, "  let (mb1, mb2) = multi_cow_pure(acc)");
        let _ = writeln!(s, "  let wrapped = handle {{");
        let _ = writeln!(s, "    let x = wrap(mb1)");
        let _ = writeln!(s, "    let y = wrap(mb2)");
        let _ = writeln!(s, "    x + y");
        let _ = writeln!(s, "  }} {{");
        let _ = writeln!(s, "    return(v) => v + 1,");
        let _ = writeln!(s, "    wrap(x) => resume(x + {ctl_add}) * 2,");
        let _ = writeln!(s, "  }}");
        // Cross-axis: ctl drops continuation -> triggers inner finally!
        if has(Feature::AbortWithFinally) {
            let _ = writeln!(s, "  let ctl_cancel = handle {{");
            let _ = writeln!(s, "    handle {{");
            let _ = writeln!(s, "      let v = wrap(acc)");
            let _ = writeln!(s, "      v + 100");
            let _ = writeln!(s, "    }} state cs = 5 {{");
            let _ = writeln!(s, "      return(v) => v,");
            let _ = writeln!(s, "      bail(c) => c,");
            let _ = writeln!(s, "      finally => println(\"ctl-drop-fin:{{cs}}\"),");
            let _ = writeln!(s, "    }}");
            let _ = writeln!(s, "  }} {{");
            let _ = writeln!(s, "    return(v) => v,");
            let _ = writeln!(s, "    wrap(x) => {{ println(\"ctl-drop-body:{{x}}\"); x + 1 }}");
            let _ = writeln!(s, "  }}");
            let _ = writeln!(s, "  let (pb1, pb2) = handle {{");
            let _ = writeln!(s, "    let b = choose()");
            let _ = writeln!(s, "    handle {{");
            let _ = writeln!(s, "      if b {{ bail(10) }} else {{ 20 }}");
            let _ = writeln!(s, "    }} state ps = if b {{ 1 }} else {{ 2 }} {{");
            let _ = writeln!(s, "      return(v) => v + ps,");
            let _ = writeln!(s, "      bail(c) => c + ps,");
            let _ = writeln!(s, "      finally => println(\"multi-per-branch-fin:{{ps}}\"),");
            let _ = writeln!(s, "    }}");
            let _ = writeln!(s, "  }} {{");
            let _ = writeln!(s, "    return(v) => (v, 0),");
            let _ = writeln!(s, "    choose() => {{");
            let _ = writeln!(s, "      let (t, _) = resume(true)");
            let _ = writeln!(s, "      let (f, _) = resume(false)");
            let _ = writeln!(s, "      (t, f)");
            let _ = writeln!(s, "    }}");
            let _ = writeln!(s, "  }}");
            let _ = writeln!(s, "  println(\"multi+fin:{{ctl_cancel}}:{{pb1}},{{pb2}}\")");
            let _ = writeln!(s, "  acc += ctl_cancel + pb1 + pb2");
        }
        if has(Feature::StructNestedPlace) {
            let _ = writeln!(s, "  let (sc1, sc2) = handle {{");
            let _ = writeln!(s, "    var local_cell = cell");
            let _ = writeln!(s, "    let b = choose()");
            let _ = writeln!(s, "    if b {{ local_cell.sum += 11 }} else {{ local_cell.sum -= 7 }}");
            let _ = writeln!(s, "    local_cell.sum");
            let _ = writeln!(s, "  }} {{");
            let _ = writeln!(s, "    return(v) => (v, 0),");
            let _ = writeln!(s, "    choose() => {{ let (t, _) = resume(true); let (f, _) = resume(false); (t, f) }}");
            let _ = writeln!(s, "  }}");
            let _ = writeln!(s, "  println(\"multi+struct:{{sc1}},{{sc2}}:orig={{cell.sum}}\")");
            let _ = writeln!(s, "  acc += sc1 + sc2");
        }
        if has(Feature::DictSortedSetLawZero) {
            let _ = writeln!(s, "  let (dc1, dc2) = handle {{");
            let _ = writeln!(s, "    var local_d = fm");
            let _ = writeln!(s, "    let b = choose()");
            let _ = writeln!(s, "    if b {{ local_d[-0.0] = 501 }} else {{ local_d[nan1] = 602 }}");
            let _ = writeln!(s, "    local_d.get_or(0.0, 0) + local_d.get_or(nan2, 0)");
            let _ = writeln!(s, "  }} {{");
            let _ = writeln!(s, "    return(v) => (v, 0),");
            let _ = writeln!(s, "    choose() => {{ let (t, _) = resume(true); let (f, _) = resume(false); (t, f) }}");
            let _ = writeln!(s, "  }}");
            let _ = writeln!(s, "  println(\"multi+dict:{{dc1}},{{dc2}}:orig={{fm.get_or(0.0, 0)}}\")");
            let _ = writeln!(s, "  acc += dc1 + dc2");
        }
        let _ = writeln!(
            s,
            "  println(\"multicow:b1={{mb1}}:b2={{mb2}}:wrap={{wrapped}}\")"
        );
        let _ = writeln!(s, "  acc += mb1 + mb2 + wrapped");
    }

    // Axis 7: MaskDupNested
    if has(Feature::MaskDupNested) {
        let c0_bias = rng.range(10, 30);
        let c1_val = rng.range(1, 9);
        let _ = writeln!(s, "  let (m_own, m_caller) = handle {{");
        let _ = writeln!(s, "    handle {{");
        let _ = writeln!(s, "      lib_mask(fn() {{ hide_tag(fn() {{ tag(\"secret-{seed}\") }}) }})");
        let _ = writeln!(s, "    }} {{");
        let _ = writeln!(s, "      tag(m) => {{");
        let _ = writeln!(s, "        println(\"c0:{{m}}\")");
        let _ = writeln!(s, "        resume(tag(m) + {c0_bias})");
        let _ = writeln!(s, "      }}");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "  }} {{");
        let _ = writeln!(s, "    tag(m) => {{");
        let _ = writeln!(s, "      println(\"c1:{{m}}\")");
        let _ = writeln!(s, "      resume(str::len(m) + {c1_val})");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "  }}");
        let _ = writeln!(s, "  println(\"maskdup:own={{m_own}}:caller={{m_caller}}\")");
        let _ = writeln!(s, "  acc += m_own + m_caller");
    }

    // Axis 11: TensorCompFbip
    if has(Feature::TensorCompFbip) {
        let vals: Vec<String> = (0..9).map(|_| fmt_f64(rng.dyadic(-8, 12))).collect();
        let a3: Vec<String> = (0..3).map(|_| fmt_f64(rng.dyadic(-6, 8))).collect();
        let b3: Vec<String> = (0..3).map(|_| fmt_f64(rng.dyadic(-6, 8))).collect();
        let raw4: Vec<String> = (0..4).map(|_| fmt_f64(rng.dyadic(1, 8))).collect();
        let _ = writeln!(
            s,
            "  let tm: Tensor[Float, (Fin[3], Fin[3])] = tensor::from_array([{}])",
            vals.join(", ")
        );
        let _ = writeln!(s, "  let tmt = tensor::transpose(tm)");
        let _ = writeln!(s, "  let tsym = tm + tmt");
        let _ = writeln!(s, "  let tcomp: Tensor[Float, (Fin[3], Fin[3])] = [i, j => tm[i, j] * 2.0 + tmt[i, j]]");
        let _ = writeln!(
            s,
            "  let tfresh: Tensor[Float, (Fin[3], Fin[3])] = tensor::from_array([{}])",
            vals.join(", ")
        );
        let _ = writeln!(s, "  let tneg_trans = tensor::neg(tensor::transpose(tfresh))");
        let _ = writeln!(
            s,
            "  let tbcast = tensor::neg(unique_bcast_view({}, {}, {}))",
            a3[0], a3[1], a3[2]
        );
        let _ = writeln!(
            s,
            "  let ax_a: Tensor[Float, Axis3] = tensor::from_array([{}])",
            a3.join(", ")
        );
        let _ = writeln!(
            s,
            "  let ax_b: Tensor[Float, Axis3] = [ax => ax_a[ax] + {}]",
            b3[0]
        );
        let _ = writeln!(s, "  let tf32 = tensor::cast_f32(ax_a)");
        let _ = writeln!(s, "  let tbf16 = tensor::cast_bf16(ax_a)");
        let _ = writeln!(s, "  let negz: Tensor[Float, Fin[3]] = tensor::from_array([-0.0, -0.0, -0.0])");
        let _ = writeln!(s, "  let s_negz = sum(for i => negz[i])");
        let _ = writeln!(s, "  let empty_t: Tensor[Float, Fin[0]] = tensor::zeros()");
        let _ = writeln!(s, "  let s_empty = tensor::sum_strict(empty_t)");
        let _ = writeln!(s, "  let sized_sum = {{");
        let _ = writeln!(s, "    with sx <- tensor::sized([{}])", raw4.join(", "));
        let _ = writeln!(s, "    with sw <- tensor::window(sx, 1, 2)");
        let _ = writeln!(s, "    let scaled = [i => sw[i] * 0.5]");
        let _ = writeln!(s, "    sum(for i => scaled[i]) + sum(for i => sx[i])");
        let _ = writeln!(s, "  }}");
        if has(Feature::MultiShotVarCow) {
            let _ = writeln!(s, "  let (tc1, tc2) = handle {{");
            let _ = writeln!(s, "    var lt = ax_a");
            let _ = writeln!(s, "    let b = choose()");
            let _ = writeln!(s, "    lt = if b {{ tensor::scale(2.0, lt) }} else {{ tensor::neg(lt) }}");
            let _ = writeln!(s, "    tensor::sum_strict(lt)");
            let _ = writeln!(s, "  }} {{");
            let _ = writeln!(s, "    return(v) => (v, 0.0),");
            let _ = writeln!(s, "    choose() => {{ let (t, _) = resume(true); let (f, _) = resume(false); (t, f) }}");
            let _ = writeln!(s, "  }}");
            let _ = writeln!(s, "  println(\"multi+tensor:{{tc1}},{{tc2}}:orig={{ax_a[Ax0]}}\")");
        }
        let _ = writeln!(
            s,
            "  println(\"tensor:tr={{sym_trace(tm)}}:sym={{tsym[0, 1]}}:orig={{tm[0, 1]}}:comp={{tcomp[1, 2]}}:nt={{tneg_trans[2, 0]}}:bc={{tbcast[1, 2]}}:ax={{axis_dot(ax_a, ax_b)}}:d={{tf32 + tf32}}:b16={{tbf16 + tbf16}}:sized={{sized_sum}}:nz={{float::same_bits(s_negz, -0.0)}}:ez={{float::same_bits(s_empty, 0.0)}}\")"
        );
    }

    // Axis 12: CompileTimeAD
    if has(Feature::CompileTimeAD) {
        let px = fmt_f64(rng.dyadic(-6, 8));
        // Ensure at least one positive and one non-positive entry so tensor::select tests BOTH branches!
        let w0 = fmt_f64(rng.dyadic(1, 6));
        let w1 = fmt_f64(rng.dyadic(-5, 0));
        let w2 = fmt_f64(rng.dyadic(2, 7));
        let v0 = fmt_f64(rng.dyadic(-4, 4));
        let v1 = fmt_f64(rng.dyadic(1, 4));
        let v2 = fmt_f64(rng.dyadic(-3, 5));
        let _ = writeln!(s, "  let ad_d1 = ad::grad(ad_poly)({px})");
        let _ = writeln!(s, "  let ad_d2 = ad::grad(ad::grad(ad_poly))({px})");
        let _ = writeln!(s, "  let ad_w: Tensor[Float, Fin[3]] = tensor::from_array([{w0}, {w1}, {w2}])");
        let _ = writeln!(s, "  let ad_v: Tensor[Float, Fin[3]] = tensor::from_array([{v0}, {v1}, {v2}])");
        let _ = writeln!(s, "  let (ad_val, ad_g) = ad::value_and_grad(ad_stop_quad)(ad_w)");
        let _ = writeln!(s, "  let (jvp_val, jvp_df) = ad::jvp(ad_stop_quad, ad_w, ad_v)");
        let _ = writeln!(s, "  let (vjp_val, vjp_g) = ad::vjp(ad_stop_quad, ad_w, 1.0)");
        let _ = writeln!(s, "  let sel_g = ad::grad(ad_select_inf)(ad_w)");
        let _ = writeln!(s, "  let mlp_w: Tensor[Float, (Fin[3], Fin[2])] = tensor::from_array([0.25, -0.5, 0.5, 0.75, -0.25, 0.5])");
        let _ = writeln!(s, "  let mlp_b: Tensor[Float, Fin[2]] = tensor::from_array([0.25, -0.25])");
        let _ = writeln!(s, "  let (mlp_l, (mlp_gw, mlp_gb)) = ad::value_and_grad(ad_mlp_loss)((mlp_w, mlp_b))");
        if has(Feature::TensorCompFbip) {
            let _ = writeln!(s, "  let ad_ax_w: Tensor[Float, Axis3] = tensor::from_array([{w0}, {w1}, {w2}])");
            let _ = writeln!(s, "  let multi_g = ad::grad(ad_expected_ax)(ad_ax_w)");
            let _ = writeln!(
                s,
                "  println(\"ad:d1={{ad_d1}}:d2={{ad_d2}}:vg={{ad_val}},{{ad_g}}:jvp={{jvp_val}},{{jvp_df}}:vjp={{vjp_val}},{{vjp_g}}:sel={{sel_g}}:mlp={{mlp_l}},{{mlp_gw}},{{mlp_gb}}:multi={{multi_g}}\")"
            );
        } else {
            let _ = writeln!(s, "  let multi_g = ad::grad(ad_expected_fin)(ad_w)");
            let _ = writeln!(
                s,
                "  println(\"ad:d1={{ad_d1}}:d2={{ad_d2}}:vg={{ad_val}},{{ad_g}}:jvp={{jvp_val}},{{jvp_df}}:vjp={{vjp_val}},{{vjp_g}}:sel={{sel_g}}:mlp={{mlp_l}},{{mlp_gw}},{{mlp_gb}}:multi={{multi_g}}\")"
            );
        }
    }

    // Axis 10: ParMapAndShared (arrays, dicts, tensors + cross-axis interactions)
    if has(Feature::ParMapAndShared) {
        let pm_bias = rng.range(1, 15);
        let t0 = fmt_f64(rng.dyadic(1, 6));
        let t1 = fmt_f64(rng.dyadic(-4, 6));
        let t2 = fmt_f64(rng.dyadic(2, 8));
        let _ = writeln!(s, "  let pm_in = [acc, acc + 1, acc + 2, acc + 3, acc + 4, acc + 5]");
        let _ = writeln!(s, "  let pm_out = par_map(pm_in, fn(x) {{ par_work(x) + {pm_bias} }})");
        let _ = writeln!(s, "  let sh_arr = shared::new(pm_out)");
        let _ = writeln!(s, "  let old_arr = shared::swap(sh_arr, [acc, {pm_bias}])");
        let _ = writeln!(s, "  let now_arr = shared::read(sh_arr)");
        let _ = writeln!(s, "  let sh_dict = shared::new([\"a\": acc, \"b\": {pm_bias}])");
        let _ = writeln!(s, "  let old_dict = shared::swap(sh_dict, [\"c\": acc + 7])");
        let _ = writeln!(s, "  let now_dict = shared::read(sh_dict)");
        let _ = writeln!(
            s,
            "  let sh_t0: Tensor[Float, Fin[3]] = tensor::from_array([{t0}, {t1}, {t2}])"
        );
        let _ = writeln!(s, "  let sh_ten = shared::new(sh_t0)");
        let _ = writeln!(s, "  let old_ten = shared::swap(sh_ten, tensor::scale(2.0, sh_t0))");
        let _ = writeln!(s, "  let now_ten = shared::read(sh_ten)");
        let _ = writeln!(
            s,
            "  let pm_tens = par_map([1.0, 2.0, 3.0], fn(k) {{ tensor::scale(k, sh_t0) }})"
        );
        if has(Feature::MultiShotVarCow) {
            let _ = writeln!(s, "  let pm_multi = par_map([1, 2, 3], fn(x) {{ multi_cow_pure(x).0 }})");
            let _ = writeln!(s, "  println(\"par+multi:{{pm_multi}}\")");
        }
        if has(Feature::CompileTimeAD) {
            let _ = writeln!(s, "  let pm_ad = par_map([1.0, 2.0, 3.0], fn(x) {{ ad::grad(ad_poly)(x) }})");
            let _ = writeln!(s, "  println(\"par+ad:{{pm_ad}}\")");
        }
        if has(Feature::StructNestedPlace) {
            let _ = writeln!(s, "  let cell_snap = cell");
            let _ = writeln!(s, "  let pm_cells = par_map([1, 2], fn(k) {{ Cell {{ ..cell_snap, sum: cell_snap.sum + k }} }})");
            let _ = writeln!(s, "  println(\"par+struct:{{pm_cells[0].sum}},{{pm_cells[1].sum}}\")");
        }
        if has(Feature::DictSortedSetLawZero) {
            let _ = writeln!(s, "  let fm_snap = fm");
            let _ = writeln!(s, "  let pm_dicts = par_map([10, 20], fn(k) {{ dict::insert(fm_snap, -0.0, k).get_or(0.0, 0) }})");
            let _ = writeln!(s, "  println(\"par+dict:{{pm_dicts}}\")");
        }
        let _ = writeln!(
            s,
            "  println(\"parshared:oa={{old_arr}}:na={{now_arr}}:od={{old_dict}}:nd={{now_dict}}:ot={{old_ten}}:nt={{now_ten}}:pt={{pm_tens[2]}}\")"
        );
        let _ = writeln!(s, "  acc += old_arr[0] + now_arr[1] + old_dict.get_or(\"a\", 0) + now_dict.get_or(\"c\", 0)");
    }

    // Axis 9: OverflowIsolateTrap
    if has(Feature::OverflowIsolateTrap) {
        let ov_k = rng.range(1, 9);
        let _ = writeln!(s, "  let acc_snap = acc");
        let _ = writeln!(s, "  let z0 = dyn_zero(acc_snap)");
        let _ = writeln!(s, "  let max_i = 9223372036854775807");
        let _ = writeln!(s, "  let min_i = -9223372036854775807 - 1");
        let _ = writeln!(s, "  let iso_ok = isolate::run(fn() {{ acc_snap * 2 + 1 }})");
        let _ = writeln!(s, "  let iso_ov = isolate::run(fn() {{ max_i + {ov_k} }})");
        let _ = writeln!(s, "  let iso_min = isolate::run(fn() {{ int::quot(min_i, -1) }})");
        let _ = writeln!(s, "  let iso_div = isolate::run(fn() {{ int::quot(acc_snap + 7, z0) }})");
        let _ = writeln!(s, "  let iso_fdiv = isolate::run(fn() {{ floor_div(acc_snap - 3, z0) }})");
        let _ = writeln!(s, "  let iso_oob = isolate::run(fn() {{ let xs = [1, 2]; xs[9] }})");
        let _ = writeln!(s, "  let iso_conv = isolate::run(fn() {{ to_int(0.0 / 0.0) }})");
        let _ = writeln!(
            s,
            "  println(\"isolate:ok={{fmt_trap(iso_ok)}}:ov={{fmt_trap(iso_ov)}}:min={{fmt_trap(iso_min)}}:div={{fmt_trap(iso_div)}}:fdiv={{fmt_trap(iso_fdiv)}}:oob={{fmt_trap(iso_oob)}}:conv={{fmt_trap(iso_conv)}}\")"
        );
        if has(Feature::ParMapAndShared) {
            let _ = writeln!(
                s,
                "  let pm_iso = par_map([0, 2, 0, 5], fn(d) {{ fmt_trap(isolate::run(fn() {{ floor_div(100, d) }})) }})"
            );
            let _ = writeln!(s, "  println(\"par+iso:{{pm_iso}}\")");
        }
        if has(Feature::TensorCompFbip) {
            let _ = writeln!(
                s,
                "  let iso_ten = isolate::run(fn() {{ with m <- tensor::refine_shape([1.0, 2.0, 3.0], (2, 2)); 1 }})"
            );
            let _ = writeln!(s, "  println(\"iso+tensor:{{fmt_trap(iso_ten)}}\")");
        }
    }

    let _ = writeln!(s, "  println(\"final:acc={{acc}}\")");

    if expect_raw_trap {
        match rng.below(6) {
            0 => {
                let k = rng.range(1, 5);
                let _ = writeln!(s, "  let boom = 9223372036854775807 + {k}");
                let _ = writeln!(s, "  println(\"unreachable:{{boom}}\")");
            }
            1 => {
                let _ = writeln!(s, "  let big = 3037000500");
                let _ = writeln!(s, "  let boom = big * big");
                let _ = writeln!(s, "  println(\"unreachable:{{boom}}\")");
            }
            2 => {
                let _ = writeln!(s, "  let z = dyn_zero(acc)");
                let _ = writeln!(s, "  let boom = floor_div(acc + 1, z)");
                let _ = writeln!(s, "  println(\"unreachable:{{boom}}\")");
            }
            3 => {
                let _ = writeln!(s, "  let z = dyn_zero(acc)");
                let _ = writeln!(s, "  let boom = (acc + 1) % z");
                let _ = writeln!(s, "  println(\"unreachable:{{boom}}\")");
            }
            4 => {
                let _ = writeln!(s, "  let z = dyn_zero(acc)");
                let _ = writeln!(s, "  let boom = int::quot(acc + 1, z)");
                let _ = writeln!(s, "  println(\"unreachable:{{boom}}\")");
            }
            _ => {
                let _ = writeln!(s, "  let min_raw = -9223372036854775807 - 1");
                let _ = writeln!(s, "  let boom = 0 - min_raw");
                let _ = writeln!(s, "  println(\"unreachable:{{boom}}\")");
            }
        }
    }

    let _ = writeln!(s, "}}");

    FuzzCase {
        index,
        seed,
        triple,
        name,
        source: s,
        expect_raw_trap,
    }
}

// ---------------------------------------------------------------------------
// Watchdogged subprocess execution (timeout <= 30s + 4 GiB RSS watchdog)

#[cfg(target_os = "macos")]
mod rss_watch {
    #[repr(C)]
    struct RusageInfoV2 {
        ri_uuid: [u8; 16],
        ri_user_time: u64,
        ri_system_time: u64,
        ri_pkg_idle_wkups: u64,
        ri_interrupt_wkups: u64,
        ri_pageins: u64,
        ri_wired_size: u64,
        ri_resident_size: u64,
        ri_phys_footprint: u64,
        ri_proc_start_abstime: u64,
        ri_proc_exit_abstime: u64,
        ri_child_user_time: u64,
        ri_child_system_time: u64,
        ri_child_pkg_idle_wkups: u64,
        ri_child_interrupt_wkups: u64,
        ri_child_pageins: u64,
        ri_child_elapsed_abstime: u64,
        ri_diskio_bytesread: u64,
        ri_diskio_byteswritten: u64,
    }

    const RUSAGE_INFO_V2: i32 = 2;

    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RusageInfoV2) -> i32;
        fn proc_listchildpids(ppid: i32, buffer: *mut i32, buffersize: i32) -> i32;
        fn kill(pid: i32, sig: i32) -> i32;
    }

    fn pid_rss_bytes(pid: i32) -> u64 {
        let mut info = std::mem::MaybeUninit::<RusageInfoV2>::zeroed();
        // SAFETY: info is properly sized and aligned for RUSAGE_INFO_V2.
        let rc = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V2, info.as_mut_ptr()) };
        if rc == 0 {
            // SAFETY: proc_pid_rusage initialized info on success.
            let v = unsafe { info.assume_init() };
            v.ri_resident_size.max(v.ri_phys_footprint)
        } else {
            0
        }
    }

    /// Sum RSS/footprint across `root_pid` and all direct/nested child PIDs.
    pub fn tree_rss_bytes(root_pid: u32) -> u64 {
        let mut stack = vec![root_pid as i32];
        let mut total = 0u64;
        let mut visited = 0usize;
        while let Some(pid) = stack.pop() {
            if visited >= 64 {
                break;
            }
            visited += 1;
            total = total.saturating_add(pid_rss_bytes(pid));
            let mut kids = [0i32; 32];
            // SAFETY: kids buffer size matches sizeof(kids).
            let n = unsafe {
                proc_listchildpids(
                    pid,
                    kids.as_mut_ptr(),
                    (kids.len() * std::mem::size_of::<i32>()) as i32,
                )
            };
            if n > 0 {
                let count = (n as usize).min(kids.len());
                for &k in &kids[..count] {
                    if k > 0 {
                        stack.push(k);
                    }
                }
            }
        }
        total
    }

    pub fn kill_group(pgid: u32) {
        // SAFETY: SIGKILL (9) sent to process group `-pgid` created with process_group(0).
        unsafe {
            let _ = kill(-(pgid as i32), 9);
        }
    }
}

#[cfg(target_os = "linux")]
mod rss_watch {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    fn pid_rss_bytes(pid: u32) -> u64 {
        let Ok(txt) = std::fs::read_to_string(format!("/proc/{pid}/status")) else {
            return 0;
        };
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    return kb.saturating_mul(1024);
                }
            }
        }
        0
    }

    pub fn tree_rss_bytes(root_pid: u32) -> u64 {
        let mut stack = vec![root_pid];
        let mut total = 0u64;
        let mut visited = 0usize;
        while let Some(pid) = stack.pop() {
            if visited >= 64 {
                break;
            }
            visited += 1;
            total = total.saturating_add(pid_rss_bytes(pid));
            if let Ok(kids) = std::fs::read_to_string(format!("/proc/{pid}/task/{pid}/children")) {
                for tok in kids.split_whitespace() {
                    if let Ok(k) = tok.parse::<u32>() {
                        stack.push(k);
                    }
                }
            }
        }
        total
    }

    pub fn kill_group(pgid: u32) {
        unsafe {
            let _ = kill(-(pgid as i32), 9);
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod rss_watch {
    pub fn tree_rss_bytes(_root_pid: u32) -> u64 {
        0
    }
    pub fn kill_group(_pgid: u32) {}
}

struct WatchedOutput {
    code: i32,
    stdout: String,
    stderr: String,
    watchdog_error: Option<String>,
}

fn run_ker_watched(args: &[&str], file: &Path) -> WatchedOutput {
    let mut cmd = Command::new(KER);
    cmd.args(args)
        .arg(file)
        .env("KER_MEM_LIMIT_MB", KER_MEM_LIMIT_MB)
        .env("ASAN_OPTIONS", "detect_leaks=0:halt_on_error=1:abort_on_error=0")
        .env("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd.spawn().expect("spawn ker subprocess");
    let pid = child.id();

    let mut out_pipe = child.stdout.take().expect("stdout pipe");
    let mut err_pipe = child.stderr.take().expect("stderr pipe");
    let out_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = out_pipe.read_to_end(&mut buf);
        buf
    });
    let err_reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = err_pipe.read_to_end(&mut buf);
        buf
    });

    let start = Instant::now();
    let mut ticks: u32 = 0;
    let mut watchdog_error: Option<String> = None;
    let status = loop {
        if let Some(st) = child.try_wait().expect("try_wait child") {
            break st;
        }
        if start.elapsed() > SUBPROCESS_TIMEOUT {
            rss_watch::kill_group(pid);
            let _ = child.kill();
            let st = child.wait().expect("wait killed child");
            watchdog_error = Some(format!(
                "wall timeout exceeded ({:?}) on `ker {}`",
                SUBPROCESS_TIMEOUT,
                args.join(" ")
            ));
            break st;
        }
        ticks += 1;
        if ticks % 8 == 0 {
            let rss = rss_watch::tree_rss_bytes(pid);
            if rss > MAX_RSS_BYTES {
                rss_watch::kill_group(pid);
                let _ = child.kill();
                let st = child.wait().expect("wait OOM-killed child");
                watchdog_error = Some(format!(
                    "RSS watchdog triggered: {} MiB > 4096 MiB on `ker {}`",
                    rss / (1024 * 1024),
                    args.join(" ")
                ));
                break st;
            }
        }
        std::thread::sleep(Duration::from_millis(25));
    };

    let stdout = String::from_utf8_lossy(&out_reader.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&err_reader.join().unwrap_or_default()).into_owned();
    WatchedOutput {
        code: status.code().unwrap_or(-1),
        stdout,
        stderr,
        watchdog_error,
    }
}

// ---------------------------------------------------------------------------
// Scratch directory & output parsing helpers

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "ker-v10-fuzz-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn write(&self, name: &str, text: &str) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, text).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn program_output(stdout: &str) -> String {
    stdout
        .lines()
        .filter(|l| !l.starts_with("STATS ") && !l.starts_with("[stats "))
        .map(|l| format!("{l}\n"))
        .collect()
}

fn parse_exit_live_bytes(stdout: &str) -> Option<i64> {
    let line = stdout.lines().find(|l| l.starts_with("STATS label=exit "))?;
    line.split_whitespace()
        .find_map(|kv| kv.strip_prefix("live_bytes="))?
        .parse()
        .ok()
}

fn has_sanitizer_error(stderr: &str) -> bool {
    [
        "AddressSanitizer",
        "UndefinedBehaviorSanitizer",
        "LeakSanitizer",
        "runtime error:",
        "SUMMARY: AddressSanitizer",
    ]
    .iter()
    .any(|needle| stderr.contains(needle))
}

const TRAP_CATEGORIES: [&str; 9] = [
    "arithmetic",
    "bounds",
    "conversion",
    "hole",
    "io",
    "internal",
    "key",
    "panic",
    "stack-overflow",
];

fn parse_trap_category(stderr: &str, native: bool) -> Option<String> {
    if !native {
        stderr
            .split("(trap category: ")
            .nth(1)
            .and_then(|s| s.split(',').next())
            .map(|s| s.trim().to_string())
    } else {
        let line = stderr
            .lines()
            .find(|l| !l.starts_with("warning:") && !l.trim().is_empty())?;
        if let Some(rest) = line.strip_prefix("contract ") {
            Some(format!("contract:{}", rest.split(':').next().unwrap_or("")))
        } else {
            let cat = line.split(':').next()?.trim();
            if TRAP_CATEGORIES.contains(&cat) {
                Some(cat.to_string())
            } else {
                None
            }
        }
    }
}

/// Pre-build `libkerrt.a` (ASan variant) once before spawning parallel worker threads.
fn prewarm_asan_runtime(dir: &TempDir) {
    let f = dir.write("prewarm.ker", "fn main() ! Console {\n  println(\"warm\")\n}\n");
    let res = run_ker_watched(&["run", "--native-only", "--asan", "--stats"], &f);
    assert!(
        res.watchdog_error.is_none() && res.code == 0,
        "prewarm failed (code={}): {:?}\nstdout:\n{}\nstderr:\n{}",
        res.code,
        res.watchdog_error,
        res.stdout,
        res.stderr
    );
}

#[derive(Debug)]
enum FailureKind {
    CheckFailed,
    Watchdog,
    Sanitizer,
    ExitCodeMismatch,
    UnexpectedExitCode,
    StdoutDivergence,
    TrapCategoryMismatch,
    MemoryLeak,
}

#[derive(Debug)]
struct CaseFailure {
    case: FuzzCase,
    kind: FailureKind,
    detail: String,
}

enum CaseOutcome {
    Pass { exit_code: i32 },
    Fail(CaseFailure),
}

fn run_single_case(dir: &TempDir, case: FuzzCase) -> CaseOutcome {
    let file = dir.write(&format!("{}.ker", case.name), &case.source);

    // 1. `ker check` MUST exit 0 (zero generator bugs allowed)
    let chk = run_ker_watched(&["check"], &file);
    if let Some(w) = chk.watchdog_error {
        return CaseOutcome::Fail(CaseFailure {
            case,
            kind: FailureKind::Watchdog,
            detail: format!("ker check watchdog: {w}"),
        });
    }
    if chk.code != 0 {
        return CaseOutcome::Fail(CaseFailure {
            case,
            kind: FailureKind::CheckFailed,
            detail: format!(
                "ker check exited {}:\nstdout:\n{}\nstderr:\n{}",
                chk.code, chk.stdout, chk.stderr
            ),
        });
    }

    // 2. `ker run --eval`
    let ev = run_ker_watched(&["run", "--eval"], &file);
    if let Some(w) = ev.watchdog_error {
        return CaseOutcome::Fail(CaseFailure {
            case,
            kind: FailureKind::Watchdog,
            detail: format!("ker run --eval watchdog: {w}"),
        });
    }

    // 3. `ker run --native-only --asan --stats`
    let nat = run_ker_watched(&["run", "--native-only", "--asan", "--stats"], &file);
    if let Some(w) = nat.watchdog_error {
        return CaseOutcome::Fail(CaseFailure {
            case,
            kind: FailureKind::Watchdog,
            detail: format!("ker run --native-only --asan --stats watchdog: {w}"),
        });
    }
    if has_sanitizer_error(&nat.stderr) {
        return CaseOutcome::Fail(CaseFailure {
            case,
            kind: FailureKind::Sanitizer,
            detail: format!(
                "ASan/UBSan report (exit={}):\nstdout:\n{}\nstderr:\n{}",
                nat.code, nat.stdout, nat.stderr
            ),
        });
    }

    // 4. Exact exit code match & expected code (`0` or `3`)
    if ev.code != nat.code {
        return CaseOutcome::Fail(CaseFailure {
            case,
            kind: FailureKind::ExitCodeMismatch,
            detail: format!(
                "eval exit={} vs native exit={}\neval stdout:\n{}\neval stderr:\n{}\nnative stdout:\n{}\nnative stderr:\n{}",
                ev.code, nat.code, ev.stdout, ev.stderr, nat.stdout, nat.stderr
            ),
        });
    }
    let expected_code = if case.expect_raw_trap { 3 } else { 0 };
    if ev.code != expected_code {
        return CaseOutcome::Fail(CaseFailure {
            case,
            kind: FailureKind::UnexpectedExitCode,
            detail: format!(
                "expected exit {}, both exited {}\neval stderr:\n{}\nnative stderr:\n{}",
                expected_code, ev.code, ev.stderr, nat.stderr
            ),
        });
    }

    // 5. Exact program stdout match
    let ev_out = program_output(&ev.stdout);
    let nat_out = program_output(&nat.stdout);
    if ev_out != nat_out {
        return CaseOutcome::Fail(CaseFailure {
            case,
            kind: FailureKind::StdoutDivergence,
            detail: format!(
                "stdout differs!\n--- eval ---\n{ev_out}\n--- native ---\n{nat_out}"
            ),
        });
    }

    // 6. On exit 3, verify trap category parity; on exit 0, verify live_bytes=0
    if ev.code == 3 {
        let ec = parse_trap_category(&ev.stderr, false);
        let nc = parse_trap_category(&nat.stderr, true);
        if ec.is_none() || ec != nc {
            return CaseOutcome::Fail(CaseFailure {
                case,
                kind: FailureKind::TrapCategoryMismatch,
                detail: format!(
                    "trap category mismatch: eval={ec:?} native={nc:?}\neval stderr:\n{}\nnative stderr:\n{}",
                    ev.stderr, nat.stderr
                ),
            });
        }
    } else {
        match parse_exit_live_bytes(&nat.stdout) {
            Some(0) => {}
            other => {
                return CaseOutcome::Fail(CaseFailure {
                    case,
                    kind: FailureKind::MemoryLeak,
                    detail: format!(
                        "expected live_bytes=0 at exit, got {other:?}\nnative stdout:\n{}",
                        nat.stdout
                    ),
                });
            }
        }
    }

    CaseOutcome::Pass { exit_code: ev.code }
}

// ---------------------------------------------------------------------------
// Tests (ZERO #[ignore])

#[test]
fn generator_covers_all_220_feature_triples_deterministically() {
    let triples = all_feature_triples();
    assert_eq!(triples.len(), 220, "C(12, 3) must equal 220");

    let mut raw_traps = 0usize;
    let mut clean_exits = 0usize;
    for (ti, &triple) in triples.iter().enumerate() {
        assert_ne!(triple[0], triple[1]);
        assert_ne!(triple[1], triple[2]);
        assert_ne!(triple[0], triple[2]);
        let a = generate_case(ti, ti, 1, triple);
        let b = generate_case(ti, ti, 1, triple);
        assert_eq!(a.source, b.source, "generator must be 100% deterministic");
        assert!(!a.source.contains("&&"), "must use `and`, never `&&`");
        assert!(!a.source.contains("||"), "must use `or`, never `||`");
        if a.expect_raw_trap {
            raw_traps += 1;
        } else {
            clean_exits += 1;
        }
    }
    assert!(raw_traps >= 20 && raw_traps <= 35, "raw_traps={raw_traps}");
    assert_eq!(raw_traps + clean_exits, 220);
}

#[test]
fn combinatorial_12_axis_differential_fuzzer() {
    let seeds_per_triple: u64 = std::env::var("KER_FUZZ_SEEDS_PER_TRIPLE")
        .ok()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(1);

    let triples = all_feature_triples();
    assert_eq!(triples.len(), 220);

    let mut cases = Vec::with_capacity(triples.len() * seeds_per_triple as usize);
    for seed in 1..=seeds_per_triple {
        for (ti, &triple) in triples.iter().enumerate() {
            let idx = cases.len();
            cases.push(generate_case(idx, ti, seed, triple));
        }
    }
    let total = cases.len();

    let dir = TempDir::new(&format!("s{seeds_per_triple}"));
    prewarm_asan_runtime(&dir);

    let t0 = Instant::now();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(12)
        .min(total);
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);

    let outcomes: Vec<CaseOutcome> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let cases = &cases;
                let dir = &dir;
                let next = &next;
                let done = &done;
                s.spawn(move || {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(c) = cases.get(i) else { break };
                        let outcome = run_single_case(dir, c.clone());
                        let k = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if k % 110 == 0 || k == total {
                            eprintln!(
                                "[v10_diff_fuzzer] progress: {k}/{total} ({:.1}s)",
                                t0.elapsed().as_secs_f64()
                            );
                        }
                        mine.push(outcome);
                    }
                    mine
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("fuzzer worker panicked"))
            .collect()
    });

    let elapsed = t0.elapsed();
    let mut passed_exit0 = 0usize;
    let mut passed_exit3 = 0usize;
    let mut check_fails = 0usize;
    let mut divergences = 0usize;
    let mut leaks = 0usize;
    let mut sanitizer_errs = 0usize;
    let mut crashes_or_watchdog = 0usize;
    let mut failures: Vec<CaseFailure> = Vec::new();

    for out in outcomes {
        match out {
            CaseOutcome::Pass { exit_code: 0 } => passed_exit0 += 1,
            CaseOutcome::Pass { exit_code: 3 } => passed_exit3 += 1,
            CaseOutcome::Pass { .. } => {}
            CaseOutcome::Fail(f) => {
                match f.kind {
                    FailureKind::CheckFailed => check_fails += 1,
                    FailureKind::StdoutDivergence
                    | FailureKind::ExitCodeMismatch
                    | FailureKind::TrapCategoryMismatch => divergences += 1,
                    FailureKind::MemoryLeak => leaks += 1,
                    FailureKind::Sanitizer => sanitizer_errs += 1,
                    FailureKind::Watchdog | FailureKind::UnexpectedExitCode => {
                        crashes_or_watchdog += 1
                    }
                }
                failures.push(f);
            }
        }
    }

    failures.sort_by_key(|f| f.case.index);

    if let Ok(dump_dir) = std::env::var("KER_FUZZ_SAVE_FAILURES") {
        if !failures.is_empty() {
            let _ = std::fs::create_dir_all(&dump_dir);
            for f in &failures {
                let _ = std::fs::write(
                    Path::new(&dump_dir).join(format!("{}.ker", f.case.name)),
                    &f.case.source,
                );
                let _ = std::fs::write(
                    Path::new(&dump_dir).join(format!("{}.err.txt", f.case.name)),
                    format!("kind={:?}\n{}", f.kind, f.detail),
                );
            }
        }
    }

    let passed = passed_exit0 + passed_exit3;
    eprintln!(
        "[v10_diff_fuzzer] SUMMARY: total={total} passed={passed} (exit0={passed_exit0}, exit3={passed_exit3}) \
         failed={} (check={check_fails}, divergences={divergences}, leaks={leaks}, sanitizer={sanitizer_errs}, crash/watchdog={crashes_or_watchdog}) \
         seeds_per_triple={seeds_per_triple} threads={threads} wall={:.2}s",
        failures.len(),
        elapsed.as_secs_f64()
    );

    if !failures.is_empty() {
        let mut msg = format!(
            "{} failure(s) out of {total} fuzzed programs (check={check_fails}, divergences={divergences}, leaks={leaks}, sanitizer={sanitizer_errs}, crash/watchdog={crashes_or_watchdog}):\n",
            failures.len()
        );
        for f in failures.iter().take(10) {
            let _ = writeln!(
                msg,
                "\n=== FAIL [{}] kind={:?} triple={:?} seed={} ===\n{}\n--- source ---\n{}",
                f.case.name, f.kind, f.case.triple, f.case.seed, f.detail, f.case.source
            );
        }
        panic!("{msg}");
    }
}
