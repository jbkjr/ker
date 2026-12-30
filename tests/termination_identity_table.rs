//! Oracle, property, layout, capacity, depth, and byte-accounting tests for
//! `ker::termination::id_ty`.

#[global_allocator]
static ALLOC: ker::alloc_meter::Counting = ker::alloc_meter::Counting;

use std::collections::HashMap;
use std::mem;
use std::rc::Rc;

use ker::alloc_meter::Count;
use ker::driver;
use ker::ids::{EffectId, TypeId};
use ker::span::{SourceId, Span};
use ker::termination::graph::QId;
use ker::termination::id_ty::{
    split_row_ref, FieldList, FieldSym, IdError, IdList, IdNode, IdTable, IdTy, TyView,
};
use ker::termination::qty::{identity, QArgs, QualCtx};
use ker::types::{Ty, TyCon};

fn intern_list_of(table: &IdTable, tys: &[Ty]) -> IdList {
    let ids: Vec<IdTy> = tys.iter().map(|t| table.intern_identity(t).unwrap()).collect();
    table.intern_list(&ids).unwrap()
}

fn decode_list_of(table: &IdTable, list: IdList) -> Vec<Ty> {
    (0..table.list_len(list))
        .map(|i| table.decode(table.list_get(list, i).unwrap()))
        .collect()
}

fn intern_gen_range_of(table: &IdTable, count: u32) -> IdList {
    let ids: Vec<IdTy> = (0..count).map(|i| table.intern_gen(i).unwrap()).collect();
    table.intern_list(&ids).unwrap()
}

/// Reference implementation matching `QualCtx::recorded` without needing a full
/// checked program.
fn oracle_recorded(ty: &Ty, gen_map: &HashMap<Ty, u32>, decl_tys: Option<&[Ty]>) -> Ty {
    let param_index = |var: &Ty| match var {
        Ty::Gen(i) => Some(*i),
        Ty::Var(_) | Ty::Rigid(_) => gen_map.get(var).copied(),
        _ => None,
    };
    let arg = |i: u32| match decl_tys {
        None => Some(Ty::Gen(i)),
        Some(ds) => ds.get(i as usize).cloned(),
    };
    identity(&ty.map_vars(&mut |x| param_index(x).and_then(arg)))
}

/// Reference implementation matching `qty::instantiate_tys`, returning both the
/// raw mapped types (whose `intern_identity` yields the expected handle when
/// `replaced` is true) and the decoded expected types.
fn oracle_instantiate_tys(tys: &[Ty], env: &HashMap<u32, Ty>) -> (Vec<Ty>, Vec<Ty>, bool) {
    let mut replaced = false;
    let mapped: Vec<Ty> = tys
        .iter()
        .map(|ty| {
            ty.map_vars(&mut |x| match x {
                Ty::Gen(i) => env.get(i).cloned().inspect(|_| replaced = true),
                _ => None,
            })
        })
        .collect();
    if replaced {
        let norm: Vec<Ty> = mapped.iter().map(identity).collect();
        (mapped, norm, true)
    } else {
        (mapped, tys.to_vec(), false)
    }
}

/// Tear down a deeply nested `Ty` iteratively so tests at high depth do not
/// trigger Rust's recursive `Drop` on the test thread stack.
fn drop_ty_iteratively(root: Ty) {
    let mut stack = vec![root];
    while let Some(ty) = stack.pop() {
        match ty {
            Ty::Con(_, args) | Ty::Tuple(args) => stack.extend(args),
            Ty::Fn(params, ret, eff) => {
                stack.extend(params);
                stack.push(*ret);
                stack.push(*eff);
            }
            Ty::Record(row) => stack.push(*row),
            Ty::RowExt(_, args, rest) => {
                stack.extend(args);
                stack.push(*rest);
            }
            Ty::Var(_) | Ty::Rigid(_) | Ty::Gen(_) | Ty::RowEmpty | Ty::Error => {}
        }
    }
}

/// Small fixed-seed xorshift64 PRNG with zero external dependencies.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn gen_ty(rng: &mut Rng, depth: usize) -> Ty {
    if depth == 0 {
        return match rng.gen_range(12) {
            0 => Ty::int(),
            1 => Ty::string(),
            2 => Ty::bool(),
            3 => Ty::unit(),
            4 => Ty::Tuple(vec![]),
            5 => Ty::Var(rng.gen_range(4) as u32),
            6 => Ty::Rigid(rng.gen_range(4) as u32),
            7 => {
                let idxs = [0u32, 1, 2, 62, 63, 64, 105];
                Ty::Gen(idxs[rng.gen_range(idxs.len())])
            }
            8 => Ty::RowEmpty,
            9 => Ty::Error,
            10 => Ty::Con(TyCon::Adt(TypeId(rng.gen_range(4) as u32)), vec![]),
            _ => Ty::Con(TyCon::Fin(rng.gen_range(3) as u64), vec![]),
        };
    }

    match rng.gen_range(11) {
        0..=2 => gen_ty(rng, 0),
        3 => {
            let arity = rng.gen_range(3);
            let args = (0..arity).map(|_| gen_ty(rng, depth - 1)).collect();
            let con = match rng.gen_range(4) {
                0 => TyCon::Array,
                1 => TyCon::Adt(TypeId(rng.gen_range(3) as u32)),
                2 => TyCon::Cap(EffectId(rng.gen_range(2) as u32)),
                _ => TyCon::Tensor,
            };
            Ty::Con(con, args)
        }
        4 => {
            let arity = rng.gen_range(4);
            let elems = (0..arity).map(|_| gen_ty(rng, depth - 1)).collect();
            Ty::Tuple(elems)
        }
        5 => {
            let arity = rng.gen_range(3);
            let params = (0..arity).map(|_| gen_ty(rng, depth - 1)).collect();
            let ret = gen_ty(rng, depth - 1);
            let eff = gen_ty(rng, depth - 1);
            Ty::Fn(params, Box::new(ret), Box::new(eff))
        }
        6 => Ty::Record(Box::new(gen_ty(rng, depth - 1))),
        7..=10 => {
            let count = 1 + rng.gen_range(4);
            let labels = [".a", ".b", ".c", "State", "Throw", "E"];
            let mut cur = match rng.gen_range(8) {
                0 => Ty::RowEmpty,
                1 => Ty::Var(rng.gen_range(3) as u32),
                2 => Ty::Rigid(rng.gen_range(3) as u32),
                3 => {
                    let idxs = [0u32, 1, 62, 63, 64, 105];
                    Ty::Gen(idxs[rng.gen_range(idxs.len())])
                }
                4 => Ty::Error,
                5 => Ty::int(),
                6 => Ty::Tuple(vec![]),
                _ => gen_ty(rng, depth - 1),
            };
            for _ in 0..count {
                let lbl = labels[rng.gen_range(labels.len())].to_owned();
                let arity = rng.gen_range(3);
                let args = (0..arity).map(|_| gen_ty(rng, depth - 1)).collect();
                cur = Ty::RowExt(lbl, args, Box::new(cur));
            }
            cur
        }
        _ => unreachable!(),
    }
}

fn fixed_corpus() -> Vec<Ty> {
    let eff_row_e = Ty::RowExt("E".into(), vec![Ty::int()], Box::new(Ty::RowEmpty));
    let eff_row_f = Ty::RowExt("F".into(), vec![Ty::string()], Box::new(Ty::Var(7)));
    let rec_ab = Ty::RowExt(
        ".a".into(),
        vec![Ty::int()],
        Box::new(Ty::RowExt(".b".into(), vec![Ty::string()], Box::new(Ty::RowEmpty))),
    );
    let rec_ba = Ty::RowExt(
        ".b".into(),
        vec![Ty::string()],
        Box::new(Ty::RowExt(".a".into(), vec![Ty::int()], Box::new(Ty::RowEmpty))),
    );
    let rec_dup_int_str = Ty::RowExt(
        ".x".into(),
        vec![Ty::int()],
        Box::new(Ty::RowExt(".x".into(), vec![Ty::string()], Box::new(Ty::RowEmpty))),
    );
    let rec_dup_str_int = Ty::RowExt(
        ".x".into(),
        vec![Ty::string()],
        Box::new(Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::RowEmpty))),
    );
    let rec_filtered = Ty::RowExt(
        "State".into(),
        vec![Ty::int()],
        Box::new(Ty::RowExt(
            ".b".into(),
            vec![Ty::Tuple(vec![])],
            Box::new(Ty::RowExt(
                "Throw".into(),
                vec![Ty::Var(9)],
                Box::new(Ty::RowExt(".a".into(), vec![Ty::bool()], Box::new(Ty::Gen(0)))),
            )),
        )),
    );
    let rec_multi_arg = Ty::RowExt(
        ".m".into(),
        vec![Ty::Tuple(vec![]), Ty::int()],
        Box::new(Ty::RowExt(".z".into(), vec![], Box::new(Ty::RowEmpty))),
    );
    let raw_empty_tuple = Ty::RowExt("E".into(), vec![], Box::new(Ty::Tuple(vec![])));
    let raw_int_tail = Ty::RowExt("E".into(), vec![], Box::new(Ty::int()));
    let raw_array_gen = Ty::RowExt(
        ".x".into(),
        vec![Ty::int()],
        Box::new(Ty::array(Ty::Gen(0))),
    );
    let raw_array_unit = Ty::RowExt("E".into(), vec![], Box::new(Ty::array(Ty::unit())));
    let raw_array_empty_tuple =
        Ty::RowExt("E".into(), vec![], Box::new(Ty::array(Ty::Tuple(vec![]))));
    let raw_fn_with_eff = Ty::RowExt(
        "E".into(),
        vec![],
        Box::new(Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(eff_row_e.clone()))),
    );
    let raw_fn_empty_eff = Ty::RowExt(
        "E".into(),
        vec![],
        Box::new(Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(Ty::RowEmpty))),
    );
    let raw_unsorted_rec_tail =
        Ty::RowExt("E".into(), vec![], Box::new(Ty::Record(Box::new(rec_ba.clone()))));
    let raw_sorted_rec_tail =
        Ty::RowExt("E".into(), vec![], Box::new(Ty::Record(Box::new(rec_ab.clone()))));

    vec![
        // Leaves & primitives
        Ty::Var(0),
        Ty::Var(1),
        Ty::Rigid(0),
        Ty::Rigid(2),
        Ty::Gen(0),
        Ty::Gen(1),
        Ty::Gen(62),
        Ty::Gen(63),
        Ty::Gen(64),
        Ty::Gen(105),
        Ty::RowEmpty,
        Ty::Error,
        Ty::int(),
        Ty::string(),
        Ty::bool(),
        // () vs Unit
        Ty::unit(),
        Ty::Tuple(vec![]),
        Ty::Tuple(vec![Ty::int()]),
        Ty::Tuple(vec![Ty::Tuple(vec![]), Ty::bool()]),
        Ty::Tuple(vec![Ty::unit(), Ty::bool()]),
        // Constructors & Cap trailing instance slot
        Ty::array(Ty::int()),
        Ty::array(Ty::Tuple(vec![])),
        Ty::array(Ty::unit()),
        Ty::Con(TyCon::Adt(TypeId(1)), vec![Ty::Gen(0), Ty::Var(0)]),
        Ty::Con(TyCon::Cap(EffectId(3)), vec![Ty::int(), Ty::Rigid(42)]),
        Ty::Con(TyCon::Cap(EffectId(3)), vec![Ty::int(), Ty::Rigid(43)]),
        Ty::Con(TyCon::Cap(EffectId(3)), vec![Ty::int(), Ty::Var(5)]),
        // Function effect erasure
        Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(Ty::RowEmpty)),
        Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(eff_row_e.clone())),
        Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(eff_row_f.clone())),
        Ty::Fn(vec![Ty::Tuple(vec![])], Box::new(Ty::Tuple(vec![])), Box::new(eff_row_f)),
        Ty::Fn(vec![Ty::unit()], Box::new(Ty::unit()), Box::new(Ty::RowEmpty)),
        // Records & rows
        Ty::Record(Box::new(Ty::RowEmpty)),
        Ty::Record(Box::new(eff_row_e.clone())),
        Ty::Record(Box::new(rec_ab.clone())),
        Ty::Record(Box::new(rec_ba.clone())),
        Ty::Record(Box::new(rec_dup_int_str.clone())),
        Ty::Record(Box::new(rec_dup_str_int.clone())),
        Ty::Record(Box::new(rec_filtered.clone())),
        Ty::Record(Box::new(rec_multi_arg.clone())),
        rec_ab,
        rec_ba,
        rec_dup_int_str,
        rec_dup_str_int,
        rec_filtered,
        rec_multi_arg,
        eff_row_e,
        Ty::RowExt("E".into(), vec![Ty::int()], Box::new(Ty::Gen(0))),
        Ty::RowExt("E".into(), vec![Ty::int()], Box::new(Ty::Var(0))),
        // Raw malformed tails
        raw_empty_tuple,
        raw_int_tail,
        raw_array_gen,
        raw_array_unit,
        raw_array_empty_tuple,
        raw_fn_with_eff,
        raw_fn_empty_eff,
        raw_unsorted_rec_tail,
        raw_sorted_rec_tail,
        Ty::RowExt(
            ".x".into(),
            vec![Ty::int()],
            Box::new(Ty::Tuple(vec![])),
        ),
        Ty::RowExt(
            "E".into(),
            vec![],
            Box::new(Ty::RowExt("F".into(), vec![], Box::new(Ty::Tuple(vec![])))),
        ),
        Ty::RowExt(
            "E".into(),
            vec![],
            Box::new(Ty::Record(Box::new(Ty::RowExt(
                "F".into(),
                vec![Ty::Var(1)],
                Box::new(Ty::Gen(0)),
            )))),
        ),
    ]
}

#[test]
fn identity_oracle_and_pairwise_equality() {
    let table = IdTable::new();
    let mut corpus = fixed_corpus();
    let mut rng = Rng::new(0x5eed_cafe_1234_5678);
    let generated_count = 2_500;
    for _ in 0..generated_count {
        let depth = rng.gen_range(4);
        corpus.push(gen_ty(&mut rng, depth));
    }

    let mut ty_to_id: HashMap<Ty, IdTy> = HashMap::new();
    let mut id_to_ty: HashMap<IdTy, Ty> = HashMap::new();

    for ty in &corpus {
        let id = table.intern_identity(ty).expect("intern_identity");
        let exp = identity(ty);
        let dec = table.decode(id);
        assert_eq!(dec, exp, "decode mismatch for input {ty:?}");

        if let Some(&prev_id) = ty_to_id.get(&exp) {
            assert_eq!(id, prev_id, "equal identities got different IDs for {ty:?}");
        } else {
            ty_to_id.insert(exp.clone(), id);
        }
        if let Some(prev_ty) = id_to_ty.get(&id) {
            assert_eq!(prev_ty, &exp, "distinct identities shared one ID for {ty:?}");
        } else {
            id_to_ty.insert(id, exp);
        }
    }

    // Explicit spot checks for key equivalences and distinctions.
    let raw_int = table
        .intern_identity(&Ty::RowExt("E".into(), vec![], Box::new(Ty::int())))
        .unwrap();
    let plain_int = table.intern_identity(&Ty::int()).unwrap();
    assert_eq!(raw_int, plain_int);

    let raw_empty_tuple = table
        .intern_identity(&Ty::RowExt("E".into(), vec![], Box::new(Ty::Tuple(vec![]))))
        .unwrap();
    let unit_id = table.intern_identity(&Ty::Tuple(vec![])).unwrap();
    assert_ne!(raw_empty_tuple, unit_id);
    assert_eq!(table.decode(raw_empty_tuple), Ty::Tuple(vec![]));
    assert_eq!(table.decode(unit_id), Ty::unit());
}

#[test]
fn recorded_oracle_pairwise_and_qual_ctx_parity() {
    let table = IdTable::new();
    let mut corpus = fixed_corpus();
    let mut rng = Rng::new(0x1234_9876_abcd_ef01);
    for _ in 0..2_000 {
        let depth = rng.gen_range(4);
        corpus.push(gen_ty(&mut rng, depth));
    }

    let mut gen_map: HashMap<Ty, u32> = HashMap::new();
    gen_map.insert(Ty::Var(0), 0);
    gen_map.insert(Ty::Rigid(0), 1);
    gen_map.insert(Ty::Var(1), 2); // intentionally out of range for short decl_args

    // Raw empty tuple obtained via identity of RowExt("E", [], Tuple([])).
    let raw_tuple_id = table
        .intern_identity(&Ty::RowExt("E".into(), vec![], Box::new(Ty::Tuple(vec![]))))
        .unwrap();
    let raw_tuple_ty = table.decode(raw_tuple_id);
    assert_eq!(raw_tuple_ty, Ty::Tuple(vec![]));

    let tail_row_raw = Ty::RowExt(
        ".x".into(),
        vec![Ty::string()],
        Box::new(Ty::RowExt(".a".into(), vec![Ty::bool()], Box::new(Ty::RowEmpty))),
    );
    let tail_row_id = table.intern_identity(&tail_row_raw).unwrap();
    let tail_row_ty = table.decode(tail_row_id);

    let row_non_normal_arg_raw = Ty::RowExt(
        ".y".into(),
        vec![Ty::RowExt("E".into(), vec![], Box::new(Ty::Tuple(vec![])))],
        Box::new(Ty::RowEmpty),
    );
    let row_non_normal_arg_id = table.intern_identity(&row_non_normal_arg_raw).unwrap();
    let row_non_normal_arg_ty = table.decode(row_non_normal_arg_id);

    let raw_fn_eff_id = table
        .intern_identity(&Ty::RowExt(
            "E".into(),
            vec![],
            Box::new(Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(Ty::Var(3)))),
        ))
        .unwrap();
    let raw_fn_eff_ty = table.decode(raw_fn_eff_id);
    let row_empty_id = table.intern_identity(&Ty::RowEmpty).unwrap();

    // Context 1: gen_map only (no decl_args).
    // Context 2: gen_map + normal decl_args with missing slot 2.
    // Context 3: gen_map + decl_args with raw Tuple([]) and a RecordRow.
    // Context 4: gen_map + decl_args with non-normal row arg, raw FnWithRow, and RowEmpty.
    let ctx2_tys = vec![Ty::string(), tail_row_ty.clone()];
    let ctx2_ids = table
        .intern_list(&[table.intern_identity(&Ty::string()).unwrap(), tail_row_id])
        .unwrap();

    let ctx3_tys = vec![raw_tuple_ty, tail_row_ty];
    let ctx3_ids = table.intern_list(&[raw_tuple_id, tail_row_id]).unwrap();

    let ctx4_tys = vec![row_non_normal_arg_ty, raw_fn_eff_ty, Ty::RowEmpty];
    let ctx4_ids = table.intern_list(&[row_non_normal_arg_id, raw_fn_eff_id, row_empty_id]).unwrap();

    let configs: Vec<(Option<&[Ty]>, Option<IdList>)> = vec![
        (None, None),
        (Some(&ctx2_tys), Some(ctx2_ids)),
        (Some(&ctx3_tys), Some(ctx3_ids)),
        (Some(&ctx4_tys), Some(ctx4_ids)),
    ];

    for (decl_tys, decl_ids) in configs {
        let mut ty_to_id: HashMap<Ty, IdTy> = HashMap::new();
        let mut id_to_ty: HashMap<IdTy, Ty> = HashMap::new();

        for ty in &corpus {
            let id = table.intern_recorded(ty, &gen_map, decl_ids).unwrap();
            let exp = oracle_recorded(ty, &gen_map, decl_tys);
            assert_eq!(table.decode(id), exp, "recorded decode mismatch for {ty:?}");

            if let Some(&prev) = ty_to_id.get(&exp) {
                assert_eq!(id, prev);
            } else {
                ty_to_id.insert(exp.clone(), id);
            }
            if let Some(prev) = id_to_ty.get(&id) {
                assert_eq!(prev, &exp);
            } else {
                id_to_ty.insert(id, exp);
            }
        }
    }

    // Verify directly against a live `QualCtx::recorded` on a constant-body program.
    let checked = driver::check_str("test.ker", "fn f() -> Int { 1 }");
    assert!(checked.ok());
    let qargs = QArgs { nodes: Rc::from([]), tys: Rc::from(ctx2_tys.clone()) };
    let qctx = QualCtx {
        r: &checked.resolved,
        t: &checked.typed,
        gen_map: &gen_map,
        must_finish: QId(0),
        source: SourceId(0),
        span: Span::new(0, 0),
        line: 1,
        decl_args: Some(&qargs),
        from_two_decls: false,
    };
    for ty in fixed_corpus() {
        let id = table.intern_recorded(&ty, &gen_map, Some(ctx2_ids)).unwrap();
        assert_eq!(table.decode(id), qctx.recorded(&ty), "QualCtx mismatch on {ty:?}");
    }

    // Raw Var(v) vs zonked: `intern_recorded` does not consult unification bindings.
    let unmapped_var = Ty::Var(99);
    let raw_var_id = table.intern_recorded(&unmapped_var, &gen_map, Some(ctx2_ids)).unwrap();
    let int_id = table.intern_recorded(&Ty::int(), &gen_map, Some(ctx2_ids)).unwrap();
    assert_ne!(raw_var_id, int_id);
    assert_eq!(table.decode(raw_var_id), unmapped_var);
    assert!(table.list_has_var(table.intern_list(&[raw_var_id]).unwrap()));

    // Bare Gen(0) replaced by raw Tuple([]) becomes Unit; final non-row tail stays raw Tuple([]).
    let bare_gen0 = table.intern_recorded(&Ty::Gen(0), &gen_map, Some(ctx3_ids)).unwrap();
    assert_eq!(table.decode(bare_gen0), Ty::unit());
    let tail_gen0 = table
        .intern_recorded(
            &Ty::RowExt("E".into(), vec![], Box::new(Ty::Gen(0))),
            &gen_map,
            Some(ctx3_ids),
        )
        .unwrap();
    assert_eq!(table.decode(tail_gen0), Ty::Tuple(vec![]));
    assert_ne!(bare_gen0, tail_gen0);

    // Variable inside a raw non-row tail is mapped before normalization.
    let raw_arr_tail = Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::array(Ty::Gen(0))));
    let mapped_tail = table.intern_recorded(&raw_arr_tail, &gen_map, Some(ctx2_ids)).unwrap();
    assert_eq!(
        table.decode(mapped_tail),
        Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::array(Ty::string())))
    );
}

#[test]
fn substitution_oracle_and_edge_cases() {
    let table = IdTable::new();
    let int_id = table.intern_identity(&Ty::int()).unwrap();
    let str_id = table.intern_identity(&Ty::string()).unwrap();
    let bool_id = table.intern_identity(&Ty::bool()).unwrap();
    let gen1_id = table.intern_gen(1).unwrap();
    let raw_tuple_id = table
        .intern_identity(&Ty::RowExt("E".into(), vec![], Box::new(Ty::Tuple(vec![]))))
        .unwrap();

    // Simultaneous swap: {0 -> Gen(1), 1 -> Int} on Pair[Gen(0), Gen(1)] -> Pair[Gen(1), Int].
    let pair_ty = Ty::Con(TyCon::Adt(TypeId(7)), vec![Ty::Gen(0), Ty::Gen(1)]);
    let pair_list = intern_list_of(&table, std::slice::from_ref(&pair_ty));
    let mut swap_env = HashMap::new();
    swap_env.insert(0u32, gen1_id);
    swap_env.insert(1u32, int_id);
    let mut swap_sess = table.subst_session(&swap_env);
    let swapped = swap_sess.instantiate_list(pair_list).unwrap();
    assert_eq!(
        decode_list_of(&table, swapped),
        vec![Ty::Con(TyCon::Adt(TypeId(7)), vec![Ty::Gen(1), Ty::int()])]
    );

    // Indices 0, 62, 63, 64, and > 100.
    let high_indices = [0u32, 62, 63, 64, 105, 250];
    let high_tys: Vec<Ty> = high_indices.iter().map(|&i| Ty::Gen(i)).collect();
    let high_list = intern_list_of(&table, &high_tys);

    // Overflow scan at bit 63: env maps only 63; Gen(64) must stay unchanged and
    // a list with only Gen(64) returns the exact same IdList without adding nodes.
    let only_64 = intern_list_of(&table, &[Ty::array(Ty::Gen(64))]);
    let mut env_63 = HashMap::new();
    env_63.insert(63u32, int_id);
    let before = table.stats();
    let mut sess_63 = table.subst_session(&env_63);
    let res_64 = sess_63.instantiate_list(only_64).unwrap();
    assert_eq!(res_64, only_64, "nothing replaced must return the same IdList");
    let after = table.stats();
    assert_eq!(after.nodes, before.nodes);
    assert_eq!(after.lists, before.lists);

    // Substituting each high index individually and together.
    let mut env_all = HashMap::new();
    env_all.insert(0, int_id);
    env_all.insert(62, str_id);
    env_all.insert(63, bool_id);
    env_all.insert(64, int_id);
    env_all.insert(105, str_id);
    let mut sess_all = table.subst_session(&env_all);
    let res_all = sess_all.instantiate_list(high_list).unwrap();
    assert_eq!(
        decode_list_of(&table, res_all),
        vec![Ty::int(), Ty::string(), Ty::bool(), Ty::int(), Ty::string(), Ty::Gen(250)]
    );

    // Absent parameter in a list returns exact same IdList.
    let absent_list = intern_list_of(&table, &[Ty::array(Ty::Gen(5))]);
    let res_absent = sess_all.instantiate_list(absent_list).unwrap();
    assert_eq!(res_absent, absent_list);

    // Same IdList under two different substitution environments.
    let one_gen = intern_list_of(&table, &[Ty::array(Ty::Gen(0))]);
    let mut env_a = HashMap::new();
    env_a.insert(0, int_id);
    let mut env_b = HashMap::new();
    env_b.insert(0, str_id);
    let out_a = table.subst_session(&env_a).instantiate_list(one_gen).unwrap();
    let out_b = table.subst_session(&env_b).instantiate_list(one_gen).unwrap();
    assert_ne!(out_a, out_b);
    assert_eq!(decode_list_of(&table, out_a), vec![Ty::array(Ty::int())]);
    assert_eq!(decode_list_of(&table, out_b), vec![Ty::array(Ty::string())]);

    // Raw tail substitution: RowExt(".x", [Int], Array[Gen(0)]) under {0 -> String}.
    let raw_tail_ty = Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::array(Ty::Gen(0))));
    let raw_tail_list = intern_list_of(&table, &[raw_tail_ty]);
    let out_raw = table.subst_session(&env_b).instantiate_list(raw_tail_list).unwrap();
    assert_eq!(
        decode_list_of(&table, out_raw),
        vec![Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::array(Ty::string())))]
    );

    // Bare Gen(0) -> raw Tuple([]) becomes Unit; final tail -> raw Tuple([]) stays raw.
    let mut env_raw_tuple = HashMap::new();
    env_raw_tuple.insert(0u32, raw_tuple_id);
    let mut sess_raw_tuple = table.subst_session(&env_raw_tuple);
    let bare = intern_list_of(&table, &[Ty::Gen(0)]);
    let bare_out = sess_raw_tuple.instantiate_list(bare).unwrap();
    assert_eq!(decode_list_of(&table, bare_out), vec![Ty::unit()]);

    let as_tail = intern_list_of(
        &table,
        &[Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::Gen(0)))],
    );
    let tail_out = sess_raw_tuple.instantiate_list(as_tail).unwrap();
    assert_eq!(
        decode_list_of(&table, tail_out),
        vec![Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::Tuple(vec![])))]
    );

    // Composite node cached in normal mode must not be reused for a raw tail.
    let arr_norm = intern_list_of(&table, &[Ty::array(Ty::Gen(0))]);
    let arr_norm_out = sess_raw_tuple.instantiate_list(arr_norm).unwrap();
    assert_eq!(decode_list_of(&table, arr_norm_out), vec![Ty::array(Ty::unit())]);
    let arr_as_tail = intern_list_of(
        &table,
        &[Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::array(Ty::Gen(0))))],
    );
    let arr_tail_out = sess_raw_tuple.instantiate_list(arr_as_tail).unwrap();
    assert_eq!(
        decode_list_of(&table, arr_tail_out),
        vec![Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::array(Ty::Tuple(vec![]))))]
    );

    // Record tail extension keeps duplicate labels in prefix-before-tail order.
    let prefix_rec = Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::Gen(0)));
    let tail_rec = Ty::RowExt(
        ".x".into(),
        vec![Ty::string()],
        Box::new(Ty::RowExt(".a".into(), vec![Ty::bool()], Box::new(Ty::RowEmpty))),
    );
    let tail_rec_id = table.intern_identity(&tail_rec).unwrap();
    let mut env_rec = HashMap::new();
    env_rec.insert(0u32, tail_rec_id);
    let rec_list = intern_list_of(&table, &[prefix_rec]);
    let rec_out = table.subst_session(&env_rec).instantiate_list(rec_list).unwrap();
    assert_eq!(
        decode_list_of(&table, rec_out),
        vec![Ty::RowExt(
            ".a".into(),
            vec![Ty::bool()],
            Box::new(Ty::RowExt(
                ".x".into(),
                vec![Ty::int()],
                Box::new(Ty::RowExt(".x".into(), vec![Ty::string()], Box::new(Ty::RowEmpty))),
            )),
        )]
    );

    // Randomized substitution oracle across 1,500 generated lists, checked by
    // decoded value and by exact handle number.
    let mut rng = Rng::new(0xdead_beef_4242_1337);
    let row_non_normal_arg = table
        .intern_identity(&Ty::RowExt(
            ".y".into(),
            vec![Ty::RowExt("E".into(), vec![], Box::new(Ty::Tuple(vec![])))],
            Box::new(Ty::RowEmpty),
        ))
        .unwrap();
    let raw_fn_eff = table
        .intern_identity(&Ty::RowExt(
            "E".into(),
            vec![],
            Box::new(Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(Ty::Var(3)))),
        ))
        .unwrap();
    let row_empty_id = table.intern_identity(&Ty::RowEmpty).unwrap();
    let tail_rec_norm = identity(&tail_rec);

    let env_tys: HashMap<u32, Ty> = HashMap::from([
        (0, Ty::Gen(1)),
        (1, table.decode(row_non_normal_arg)),
        (2, Ty::RowEmpty),
        (62, table.decode(raw_fn_eff)),
        (63, tail_rec_norm),
        (64, Ty::Tuple(vec![])),
        (105, Ty::array(Ty::bool())),
    ]);
    let env_ids: HashMap<u32, IdTy> = HashMap::from([
        (0, gen1_id),
        (1, row_non_normal_arg),
        (2, row_empty_id),
        (62, raw_fn_eff),
        (63, tail_rec_id),
        (64, raw_tuple_id),
        (105, table.intern_identity(&Ty::array(Ty::bool())).unwrap()),
    ]);
    let mut sess = table.subst_session(&env_ids);
    for _ in 0..1_500 {
        let len = rng.gen_range(4);
        let raw_tys: Vec<Ty> = (0..len)
            .map(|_| {
                let d = rng.gen_range(4);
                gen_ty(&mut rng, d)
            })
            .collect();
        let norm_tys: Vec<Ty> = raw_tys.iter().map(identity).collect();
        let list = intern_list_of(&table, &raw_tys);
        let out_list = sess.instantiate_list(list).unwrap();
        let (mapped_raw, exp_tys, exp_replaced) = oracle_instantiate_tys(&norm_tys, &env_tys);
        assert_eq!(decode_list_of(&table, out_list), exp_tys, "subst mismatch on {norm_tys:?}");
        if exp_replaced {
            let expected_list = intern_list_of(&table, &mapped_raw);
            assert_eq!(
                out_list, expected_list,
                "substituted IdList number diverged on {norm_tys:?}"
            );
        } else {
            assert_eq!(out_list, list, "unchanged list did not reuse IdList on {norm_tys:?}");
        }
    }
}

/// Assert that replacing `Gen(0)` with `repl` inside `template` yields the
/// exact same handle as `intern_identity(want)` through both substitution and
/// `intern_recorded`.
fn assert_replacement_matches_number(table: &IdTable, template: Ty, repl: IdTy, want: Ty) {
    let list = intern_list_of(table, std::slice::from_ref(&template));
    let env = HashMap::from([(0u32, repl)]);
    let got = table.subst_session(&env).instantiate_list(list).unwrap();
    let want_id = table.intern_identity(&want).unwrap();
    let want_list = table.intern_list(&[want_id]).unwrap();
    assert_eq!(decode_list_of(table, got), decode_list_of(table, want_list));
    assert_eq!(got, want_list);

    let decl = table.intern_list(&[repl]).unwrap();
    let rec = table.intern_recorded(&template, &HashMap::new(), Some(decl)).unwrap();
    assert_eq!(rec, want_id);
}

#[test]
fn row_tail_replacement_drops_non_field_labels() {
    let table = IdTable::new();
    let wrapped = Ty::RowExt(
        ".x".into(),
        vec![Ty::int()],
        Box::new(Ty::Record(Box::new(Ty::RowExt(
            "F".into(),
            vec![],
            Box::new(Ty::RowEmpty),
        )))),
    );
    let wrapped_id = table.intern_identity(&wrapped).unwrap();
    let IdNode::RecordRow { tail, .. } = table.node(wrapped_id) else {
        panic!("expected RecordRow");
    };
    let IdNode::Record(raw_row_id) = table.node(tail) else {
        panic!("expected Record");
    };

    assert_replacement_matches_number(
        &table,
        Ty::RowExt(".a".into(), vec![Ty::int()], Box::new(Ty::Gen(0))),
        raw_row_id,
        Ty::RowExt(".a".into(), vec![Ty::int()], Box::new(Ty::RowEmpty)),
    );
}

#[test]
fn row_tail_replacement_normalizes_field_arguments() {
    let table = IdTable::new();
    let raw_field_row = Ty::RowExt(
        ".x".into(),
        vec![Ty::RowExt("E".into(), vec![], Box::new(Ty::Tuple(vec![])))],
        Box::new(Ty::RowEmpty),
    );
    let repl_id = table.intern_identity(&raw_field_row).unwrap();
    assert_eq!(
        table.decode(repl_id),
        Ty::RowExt(".x".into(), vec![Ty::Tuple(vec![])], Box::new(Ty::RowEmpty))
    );

    assert_replacement_matches_number(
        &table,
        Ty::RowExt(".a".into(), vec![Ty::int()], Box::new(Ty::Gen(0))),
        repl_id,
        Ty::RowExt(
            ".a".into(),
            vec![Ty::int()],
            Box::new(Ty::RowExt(".x".into(), vec![Ty::unit()], Box::new(Ty::RowEmpty))),
        ),
    );
}

#[test]
fn raw_effect_replaced_by_empty_row_becomes_plain_fn() {
    let table = IdTable::new();
    let empty_row = table.intern_identity(&Ty::RowEmpty).unwrap();
    let fn_with = |eff| Ty::Fn(vec![], Box::new(Ty::bool()), Box::new(eff));

    assert_replacement_matches_number(
        &table,
        Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(fn_with(Ty::Gen(0)))),
        empty_row,
        Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(fn_with(Ty::RowEmpty))),
    );
}

#[test]
fn raw_row_tail_replaced_by_row_merges_into_single_row() {
    let table = IdTable::new();
    let repl_row = table
        .intern_identity(&Ty::RowExt(".a".into(), vec![Ty::bool()], Box::new(Ty::RowEmpty)))
        .unwrap();
    let wrap = |tail| {
        Ty::RowExt(
            ".x".into(),
            vec![Ty::int()],
            Box::new(Ty::Record(Box::new(Ty::RowExt("F".into(), vec![], Box::new(tail))))),
        )
    };

    assert_replacement_matches_number(
        &table,
        wrap(Ty::Gen(0)),
        repl_row,
        wrap(Ty::RowExt(".a".into(), vec![Ty::bool()], Box::new(Ty::RowEmpty))),
    );
}

#[test]
fn memo_entry_for_normal_ty_not_reused_as_raw_tail() {
    let table = IdTable::new();
    let empty_map = HashMap::new();
    let row_ty = Ty::RowExt(".x".into(), vec![Ty::int()], Box::new(Ty::array(Ty::Tuple(vec![]))));
    let Ty::RowExt(_, _, tail) = &row_ty else {
        unreachable!();
    };
    let mut memo = table.memo_for_ty(&row_ty, &empty_map, None);
    let tail_norm = memo.intern_recorded(tail).unwrap();
    assert_eq!(table.decode(tail_norm), Ty::array(Ty::unit()));

    let row_memo = memo.intern_recorded(&row_ty).unwrap();
    let row_plain = table.intern_recorded(&row_ty, &empty_map, None).unwrap();
    assert_eq!(row_memo, row_plain);
    assert_eq!(table.decode(row_memo), identity(&row_ty));
}

#[test]
fn raw_fn_with_all_normal_children_normalizes_when_substituted() {
    let table = IdTable::new();
    let raw_fn_ty = Ty::RowExt(
        "E".into(),
        vec![],
        Box::new(Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(Ty::Var(0)))),
    );
    let raw_fn_id = table.intern_identity(&raw_fn_ty).unwrap();
    let plain_fn_ty = Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(Ty::RowEmpty));

    assert_replacement_matches_number(&table, Ty::Gen(0), raw_fn_id, plain_fn_ty.clone());
    assert_replacement_matches_number(
        &table,
        Ty::array(Ty::Gen(0)),
        raw_fn_id,
        Ty::array(plain_fn_ty),
    );
}

#[test]
fn large_unsorted_row_preserves_duplicate_label_order() {
    let table = IdTable::new();
    let mut row_ty = Ty::RowEmpty;
    let dup_tys = [Ty::int(), Ty::string(), Ty::bool(), Ty::unit()];
    // Build > 20 unsorted fields with four repeated `.a` labels carrying distinct types.
    for i in 0..32usize {
        let (label, arg) = match i {
            3 => (".a".to_owned(), dup_tys[0].clone()),
            11 => (".a".to_owned(), dup_tys[1].clone()),
            22 => (".a".to_owned(), dup_tys[2].clone()),
            29 => (".a".to_owned(), dup_tys[3].clone()),
            k => (format!(".f{:02}", 31 - k), Ty::Con(TyCon::Adt(TypeId(k as u32)), vec![])),
        };
        row_ty = Ty::RowExt(label, vec![arg], Box::new(row_ty));
    }

    let id = table.intern_identity(&row_ty).unwrap();
    let expected = identity(&row_ty);
    assert_eq!(table.decode(id), expected);
    assert_eq!(id, table.intern_identity(&expected).unwrap());
}

#[test]
fn raw_fn_with_matching_gen_only_in_erased_effect_normalizes() {
    let table = IdTable::new();
    let raw_fn = table
        .intern_identity(&Ty::RowExt(
            "E".into(),
            vec![],
            Box::new(Ty::Fn(
                vec![Ty::int()],
                Box::new(Ty::bool()),
                Box::new(Ty::RowExt("F".into(), vec![], Box::new(Ty::Gen(0)))),
            )),
        ))
        .unwrap();
    let list = table.intern_list(&[raw_fn]).unwrap();
    let str_id = table.intern_identity(&Ty::string()).unwrap();

    // Matching parameter inside the erased effect marks replaced and normalizes to plain Fn.
    let env_hit = HashMap::from([(0u32, str_id)]);
    let got_hit = table.subst_session(&env_hit).instantiate_list(list).unwrap();
    let want = intern_list_of(
        &table,
        &[Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(Ty::RowEmpty))],
    );
    assert_eq!(got_hit, want);

    // Non-matching parameter leaves the raw function untouched and reuses `list`.
    let env_miss = HashMap::from([(1u32, str_id)]);
    let got_miss = table.subst_session(&env_miss).instantiate_list(list).unwrap();
    assert_eq!(got_miss, list);
}

#[test]
fn raw_row_with_matching_gen_only_under_dropped_label_normalizes() {
    let table = IdTable::new();
    let wrapped = table
        .intern_identity(&Ty::RowExt(
            ".x".into(),
            vec![Ty::int()],
            Box::new(Ty::Record(Box::new(Ty::RowExt(
                "F".into(),
                vec![Ty::Gen(0)],
                Box::new(Ty::RowEmpty),
            )))),
        ))
        .unwrap();
    let IdNode::RecordRow { tail, .. } = table.node(wrapped) else {
        panic!("expected RecordRow");
    };
    let IdNode::Record(raw_row_id) = table.node(tail) else {
        panic!("expected Record");
    };
    let list = table.intern_list(&[raw_row_id]).unwrap();
    let str_id = table.intern_identity(&Ty::string()).unwrap();

    let env_hit = HashMap::from([(0u32, str_id)]);
    let got_hit = table.subst_session(&env_hit).instantiate_list(list).unwrap();
    let want = intern_list_of(&table, &[Ty::RowEmpty]);
    assert_eq!(got_hit, want);

    let env_miss = HashMap::from([(1u32, str_id)]);
    let got_miss = table.subst_session(&env_miss).instantiate_list(list).unwrap();
    assert_eq!(got_miss, list);
}

#[test]
fn memo_matches_unmemoized_and_isolates_contexts() {
    let table_plain = IdTable::new();
    let table_memo = IdTable::new();

    let mut gen_map_a = HashMap::new();
    gen_map_a.insert(Ty::Var(0), 0);
    gen_map_a.insert(Ty::Rigid(1), 1);

    let mut gen_map_b = HashMap::new();
    gen_map_b.insert(Ty::Var(0), 1);
    gen_map_b.insert(Ty::Rigid(1), 0);

    let mut corpus = fixed_corpus();
    let mut rng = Rng::new(0x7777_8888_9999_aaaa);
    for _ in 0..600 {
        let d = rng.gen_range(4);
        corpus.push(gen_ty(&mut rng, d));
    }

    let decl_a_plain = intern_list_of(&table_plain, &[Ty::int(), Ty::string()]);
    let decl_a_memo = intern_list_of(&table_memo, &[Ty::int(), Ty::string()]);

    {
        let mut memo = table_memo.memo_for_slice(&corpus, &gen_map_a, Some(decl_a_memo));
        for ty in &corpus {
            let a = table_plain.intern_recorded(ty, &gen_map_a, Some(decl_a_plain)).unwrap();
            let b = memo.intern_recorded(ty).unwrap();
            assert_eq!(table_plain.decode(a), table_memo.decode(b));
            #[cfg(not(debug_assertions))]
            assert_eq!(a, b);
            // Second query on the exact same address hits the memo and returns the same handle.
            let b2 = memo.intern_recorded(ty).unwrap();
            assert_eq!(b, b2);
        }
    }

    // Two distinct contexts over the same `&Ty` must produce distinct results.
    let shared_ty = Ty::Con(TyCon::Adt(TypeId(5)), vec![Ty::Var(0), Ty::Rigid(1)]);
    let mut memo_a = table_memo.memo_for_ty(&shared_ty, &gen_map_a, None);
    let mut memo_b = table_memo.memo_for_ty(&shared_ty, &gen_map_b, None);
    let id_a = memo_a.intern_recorded(&shared_ty).unwrap();
    let id_b = memo_b.intern_recorded(&shared_ty).unwrap();
    assert_ne!(id_a, id_b);
    assert_eq!(
        table_memo.decode(id_a),
        Ty::Con(TyCon::Adt(TypeId(5)), vec![Ty::Gen(0), Ty::Gen(1)])
    );
    assert_eq!(
        table_memo.decode(id_b),
        Ty::Con(TyCon::Adt(TypeId(5)), vec![Ty::Gen(1), Ty::Gen(0)])
    );
}

#[test]
fn memos_on_separate_tables_stay_independent() {
    let table_a = IdTable::new();
    let table_b = IdTable::new();
    // Seed table_a with an extra entry so identical types receive different handles.
    let _ = table_a.intern_identity(&Ty::bool()).unwrap();

    let empty = HashMap::new();
    let ty = Ty::array(Ty::int());
    let mut memo_a = table_a.memo_for_ty(&ty, &empty, None);
    let mut memo_b = table_b.memo_for_ty(&ty, &empty, None);
    let id_a = memo_a.intern_recorded(&ty).unwrap();
    let id_b = memo_b.intern_recorded(&ty).unwrap();
    assert_eq!(table_a.decode(id_a), ty);
    assert_eq!(table_b.decode(id_b), ty);
    #[cfg(not(debug_assertions))]
    assert_ne!(id_a, id_b);
    assert_eq!(table_a.stats().nodes, table_b.stats().nodes + 1);
}

#[test]
fn list_subslice_out_of_bounds_returns_error() {
    let table = IdTable::new();
    let g0 = table.intern_gen(0).unwrap();
    let g1 = table.intern_gen(1).unwrap();
    let list = table.intern_list(&[g0, g1]).unwrap();

    let err_rev = table.list_subslice(list, 2, 1).unwrap_err();
    assert_eq!(err_rev, IdError::OutOfBounds);
    assert_ne!(err_rev, IdError::TooLarge);

    let err_end = table.list_subslice(list, 0, 3).unwrap_err();
    assert_eq!(err_end, IdError::OutOfBounds);

    let err_empty = table.list_subslice(IdList::EMPTY, 0, 1).unwrap_err();
    assert_eq!(err_empty, IdError::OutOfBounds);
    assert_eq!(table.list_subslice(IdList::EMPTY, 0, 0).unwrap(), IdList::EMPTY);
}

#[test]
fn list_concat_prefix_and_tail_out_of_bounds_returns_error() {
    let table = IdTable::new();
    let g0 = table.intern_gen(0).unwrap();
    let g1 = table.intern_gen(1).unwrap();
    let list = table.intern_list(&[g0, g1]).unwrap();

    let err_past = table.list_concat_prefix_and_tail(&[g0], list, 3).unwrap_err();
    assert_eq!(err_past, IdError::OutOfBounds);
    assert_ne!(err_past, IdError::TooLarge);

    let err_empty = table.list_concat_prefix_and_tail(&[], IdList::EMPTY, 1).unwrap_err();
    assert_eq!(err_empty, IdError::OutOfBounds);

    // Exact end offset `tail_start == len` is valid and returns just the prefix.
    let exact_end = table.list_concat_prefix_and_tail(&[g0], list, 2).unwrap();
    assert_eq!(decode_list_of(&table, exact_end), vec![Ty::Gen(0)]);
}

#[test]
fn two_seeded_tables_agree_on_numbers_and_bytes() {
    let t1 = IdTable::new();
    let t2 = IdTable::new();
    let mut rng = Rng::new(0x1111_2222_3333_4444);
    let tys: Vec<Ty> = (0..1_200)
        .map(|_| {
            let d = rng.gen_range(4);
            gen_ty(&mut rng, d)
        })
        .collect();

    let mut order1: HashMap<IdTy, usize> = HashMap::new();
    let mut order2: HashMap<IdTy, usize> = HashMap::new();
    for ty in &tys {
        let a = t1.intern_identity(ty).unwrap();
        let b = t2.intern_identity(ty).unwrap();
        let next1 = order1.len();
        let next2 = order2.len();
        let idx1 = *order1.entry(a).or_insert(next1);
        let idx2 = *order2.entry(b).or_insert(next2);
        assert_eq!(idx1, idx2);
        #[cfg(not(debug_assertions))]
        assert_eq!(a, b);
    }

    let s1 = t1.stats();
    let s2 = t2.stats();
    assert_eq!(s1, s2);
    assert_eq!(t1.kept_bytes(), t2.kept_bytes());
}

#[test]
fn arena_blocks_never_move_and_early_view_stays_valid() {
    let table = IdTable::new();
    let early_con_ty = Ty::Con(TyCon::Adt(TypeId(0)), vec![Ty::int(), Ty::string()]);
    let early_con_id = table.intern_identity(&early_con_ty).unwrap();
    let early_con_view = TyView::Interned(early_con_id);

    let early_list = table
        .intern_list(&[
            table.intern_identity(&Ty::int()).unwrap(),
            table.intern_identity(&Ty::bool()).unwrap(),
        ])
        .unwrap();

    let early_rec_ty = Ty::Record(Box::new(Ty::RowExt(
        ".alpha".into(),
        vec![Ty::int()],
        Box::new(Ty::RowExt(".beta".into(), vec![Ty::string()], Box::new(Ty::RowEmpty))),
    )));
    let early_rec_id = table.intern_identity(&early_rec_ty).unwrap();
    let early_rec_view = TyView::Interned(early_rec_id);

    // Grow nodes, lists, field names, and field lists across many blocks.
    for i in 1..=100_000u32 {
        let ty = Ty::Con(TyCon::Adt(TypeId(i)), vec![]);
        let id = table.intern_identity(&ty).unwrap();
        if i <= 1_000 {
            let _ = table.intern_list(&[id]).unwrap();
            let row = Ty::RowExt(format!(".f{i:04}"), vec![ty], Box::new(Ty::RowEmpty));
            let _ = table.intern_identity(&row).unwrap();
        }
    }

    assert_eq!(table.view_con(early_con_view), Some((TyCon::Adt(TypeId(0)), 2)));
    let arg0 = table.view_con_arg(early_con_view, 0).unwrap();
    let arg1 = table.view_con_arg(early_con_view, 1).unwrap();
    assert!(table.view_is_empty_con(arg0, TyCon::Int));
    assert!(table.view_is_empty_con(arg1, TyCon::String));
    assert_eq!(table.decode(early_con_id), early_con_ty);

    assert_eq!(table.list_len(early_list), 2);
    assert!(table.view_is_empty_con(TyView::Interned(table.list_get(early_list, 0).unwrap()), TyCon::Int));
    assert!(table.view_is_empty_con(TyView::Interned(table.list_get(early_list, 1).unwrap()), TyCon::Bool));

    let row_view = table.view_record_row(early_rec_view).unwrap();
    let (fields, tail) = table.view_row_fields(row_view);
    assert_eq!(fields.len(), 2);
    assert_eq!(fields[0].0, ".alpha");
    assert_eq!(fields[1].0, ".beta");
    assert!(table.view_is_empty_con(fields[0].1[0], TyCon::Int));
    assert!(table.view_is_empty_con(fields[1].1[0], TyCon::String));
    assert!(table.view_is_plain_record_tail(tail));
    assert_eq!(table.decode(early_rec_id), early_rec_ty);
}

#[test]
fn depth_100k_every_position() {
    const DEPTH: usize = 100_000;
    let table = IdTable::new();
    let empty_map = HashMap::new();
    let int_id = table.intern_identity(&Ty::int()).unwrap();
    let env = HashMap::from([(0u32, int_id)]);

    // 1. Constructor argument
    {
        let mut deep = Ty::Gen(0);
        for _ in 0..DEPTH {
            deep = Ty::array(deep);
        }
        let id = table.intern_identity(&deep).unwrap();
        let mut memo = table.memo_for_ty(&deep, &empty_map, None);
        assert_eq!(id, memo.intern_recorded(&deep).unwrap());
        let list = table.intern_list(&[id]).unwrap();
        let inst = table.subst_session(&env).instantiate_list(list).unwrap();
        let decoded = table.decode(table.list_get(inst, 0).unwrap());
        let mut cur = &decoded;
        let mut count = 0usize;
        while let Ty::Con(TyCon::Array, args) = cur {
            cur = &args[0];
            count += 1;
        }
        assert_eq!(count, DEPTH);
        assert_eq!(*cur, Ty::int());
        drop(memo);
        drop_ty_iteratively(decoded);
        drop_ty_iteratively(deep);
    }

    // 2. Tuple item
    {
        let mut deep = Ty::Gen(0);
        for _ in 0..DEPTH {
            deep = Ty::Tuple(vec![deep]);
        }
        let id = table.intern_identity(&deep).unwrap();
        let list = table.intern_list(&[id]).unwrap();
        let inst = table.subst_session(&env).instantiate_list(list).unwrap();
        let decoded = table.decode(table.list_get(inst, 0).unwrap());
        let mut cur = &decoded;
        let mut count = 0usize;
        while let Ty::Tuple(items) = cur {
            cur = &items[0];
            count += 1;
        }
        assert_eq!(count, DEPTH);
        assert_eq!(*cur, Ty::int());
        drop_ty_iteratively(decoded);
        drop_ty_iteratively(deep);
    }

    // 3. Function parameter
    {
        let mut deep = Ty::Gen(0);
        for _ in 0..DEPTH {
            deep = Ty::Fn(vec![deep], Box::new(Ty::bool()), Box::new(Ty::RowEmpty));
        }
        let id = table.intern_identity(&deep).unwrap();
        let list = table.intern_list(&[id]).unwrap();
        let inst = table.subst_session(&env).instantiate_list(list).unwrap();
        let decoded = table.decode(table.list_get(inst, 0).unwrap());
        let mut cur = &decoded;
        let mut count = 0usize;
        while let Ty::Fn(params, _, _) = cur {
            cur = &params[0];
            count += 1;
        }
        assert_eq!(count, DEPTH);
        assert_eq!(*cur, Ty::int());
        drop_ty_iteratively(decoded);
        drop_ty_iteratively(deep);
    }

    // 4. Function result
    {
        let mut deep = Ty::Gen(0);
        for _ in 0..DEPTH {
            deep = Ty::Fn(vec![], Box::new(deep), Box::new(Ty::RowEmpty));
        }
        let id = table.intern_identity(&deep).unwrap();
        let list = table.intern_list(&[id]).unwrap();
        let inst = table.subst_session(&env).instantiate_list(list).unwrap();
        let decoded = table.decode(table.list_get(inst, 0).unwrap());
        let mut cur = &decoded;
        let mut count = 0usize;
        while let Ty::Fn(_, ret, _) = cur {
            cur = ret;
            count += 1;
        }
        assert_eq!(count, DEPTH);
        assert_eq!(*cur, Ty::int());
        drop_ty_iteratively(decoded);
        drop_ty_iteratively(deep);
    }

    // 5. Record field
    {
        let mut deep = Ty::Gen(0);
        for _ in 0..DEPTH {
            deep = Ty::Record(Box::new(Ty::RowExt(
                ".a".into(),
                vec![deep],
                Box::new(Ty::RowEmpty),
            )));
        }
        let id = table.intern_identity(&deep).unwrap();
        let list = table.intern_list(&[id]).unwrap();
        let inst = table.subst_session(&env).instantiate_list(list).unwrap();
        let decoded = table.decode(table.list_get(inst, 0).unwrap());
        let mut cur = &decoded;
        let mut count = 0usize;
        while let Ty::Record(row) = cur {
            let Ty::RowExt(_, args, _) = row.as_ref() else {
                panic!("expected RowExt");
            };
            cur = &args[0];
            count += 1;
        }
        assert_eq!(count, DEPTH);
        assert_eq!(*cur, Ty::int());
        drop_ty_iteratively(decoded);
        drop_ty_iteratively(deep);
    }

    // 6. Row tail chain
    {
        let mut deep = Ty::Gen(0);
        for _ in 0..DEPTH {
            deep = Ty::RowExt(".a".into(), vec![Ty::bool()], Box::new(deep));
        }
        let id = table.intern_identity(&deep).unwrap();
        let list = table.intern_list(&[id]).unwrap();
        let inst = table.subst_session(&env).instantiate_list(list).unwrap();
        let decoded = table.decode(table.list_get(inst, 0).unwrap());
        let mut cur = &decoded;
        let mut count = 0usize;
        while let Ty::RowExt(_, _, rest) = cur {
            cur = rest;
            count += 1;
        }
        assert_eq!(count, DEPTH);
        assert_eq!(*cur, Ty::int());
        drop_ty_iteratively(decoded);
        drop_ty_iteratively(deep);
    }

    // 7. Deep raw tail normalized through declaration replacement
    {
        let mut inner_raw = Ty::Tuple(vec![]);
        for _ in 0..DEPTH {
            inner_raw = Ty::array(inner_raw);
        }
        let raw_holder = Ty::RowExt("E".into(), vec![], Box::new(inner_raw));
        let raw_id = table.intern_identity(&raw_holder).unwrap();
        let decl = table.intern_list(&[raw_id]).unwrap();
        let norm_id = table.intern_recorded(&Ty::Gen(0), &empty_map, Some(decl)).unwrap();
        let decoded = table.decode(norm_id);
        let mut cur = &decoded;
        let mut count = 0usize;
        while let Ty::Con(TyCon::Array, args) = cur {
            cur = &args[0];
            count += 1;
        }
        assert_eq!(count, DEPTH);
        assert_eq!(*cur, Ty::unit());
        drop_ty_iteratively(decoded);
        drop_ty_iteratively(raw_holder);
    }

    drop(table);
}

#[test]
fn cap_exhaustion_returns_too_large_cleanly() {
    // Node cap
    let t_nodes = IdTable::with_cap(4);
    for i in 0..4u32 {
        t_nodes.intern_gen(i).unwrap();
    }
    let err = t_nodes.intern_gen(4).unwrap_err();
    assert_eq!(err, IdError::TooLarge);
    // Prior entries remain intact and lookup hits still succeed.
    assert_eq!(t_nodes.decode(t_nodes.intern_gen(2).unwrap()), Ty::Gen(2));

    // List cap (IdList::EMPTY is handle 0, so cap 3 admits handles 1 and 2).
    let t_lists = IdTable::with_cap(3);
    let g0 = t_lists.intern_gen(0).unwrap();
    let g1 = t_lists.intern_gen(1).unwrap();
    let g2 = t_lists.intern_gen(2).unwrap();
    let l1 = t_lists.intern_list(&[g0]).unwrap();
    let _l2 = t_lists.intern_list(&[g1]).unwrap();
    let err = t_lists.intern_list(&[g2]).unwrap_err();
    assert_eq!(err, IdError::TooLarge);
    assert_eq!(t_lists.intern_list(&[g0]).unwrap(), l1);
    assert_eq!(t_lists.intern_list(&[]).unwrap(), IdList::EMPTY);

    // List pool cap
    let t_pool = IdTable::with_cap(4);
    let a = t_pool.intern_gen(0).unwrap();
    t_pool.intern_list(&[a, a, a]).unwrap();
    let err = t_pool.intern_list(&[a, a]).unwrap_err();
    assert_eq!(err, IdError::TooLarge);

    // Field name cap
    let t_fields = IdTable::with_cap(2);
    let r = Ty::RowExt(
        ".a".into(),
        vec![],
        Box::new(Ty::RowExt(
            ".b".into(),
            vec![],
            Box::new(Ty::RowExt(".c".into(), vec![], Box::new(Ty::RowEmpty))),
        )),
    );
    let err = t_fields.intern_identity(&r).unwrap_err();
    assert_eq!(err, IdError::TooLarge);

    // Field pool cap (single field name `.a`, 5 entries exceed cap 4)
    let t_fpool = IdTable::with_cap(4);
    let mut r_pool = Ty::RowEmpty;
    for _ in 0..5 {
        r_pool = Ty::RowExt(".a".into(), vec![], Box::new(r_pool));
    }
    let err = t_fpool.intern_identity(&r_pool).unwrap_err();
    assert_eq!(err, IdError::TooLarge);

    // Field list cap: fill all 4 field-list slots using 4 field names (empty args),
    // then build a 5th distinct field list reusing existing names to hit `field_spans` cap.
    let t_flists = IdTable::with_cap(4);
    for lbl in [".a", ".b", ".c"] {
        t_flists
            .intern_identity(&Ty::RowExt(lbl.into(), vec![], Box::new(Ty::RowEmpty)))
            .unwrap();
    }
    // 4th row fills field name `.d` and the 4th field list before failing on node cap.
    let err_node = t_flists
        .intern_identity(&Ty::RowExt(".d".into(), vec![], Box::new(Ty::RowEmpty)))
        .unwrap_err();
    assert_eq!(err_node, IdError::TooLarge);
    assert_eq!(t_flists.stats().field_lists, 4);
    // 5th distinct field list reuses `.a` and `.b` and hits the field-list cap directly.
    let err_fl = t_flists
        .intern_identity(&Ty::RowExt(
            ".a".into(),
            vec![],
            Box::new(Ty::RowExt(".b".into(), vec![], Box::new(Ty::RowEmpty))),
        ))
        .unwrap_err();
    assert_eq!(err_fl, IdError::TooLarge);
    assert_eq!(t_flists.stats().field_lists, 4);
}

#[test]
fn layout_sizes_and_readers() {
    #[cfg(not(debug_assertions))]
    {
        assert_eq!(mem::size_of::<IdTy>(), 4);
        assert_eq!(mem::size_of::<IdList>(), 4);
        assert_eq!(mem::size_of::<FieldSym>(), 4);
        assert_eq!(mem::size_of::<FieldList>(), 4);
        assert_eq!(mem::size_of::<IdNode>(), 24);
    }

    let table = IdTable::new();
    let int_id = table.intern_identity(&Ty::int()).unwrap();
    let var_id = table.intern_identity(&Ty::Var(5)).unwrap();
    let unit_id = table.intern_identity(&Ty::Tuple(vec![])).unwrap();
    let pair_id = table.intern_identity(&Ty::Tuple(vec![Ty::int(), Ty::bool()])).unwrap();

    assert_eq!(table.tuple_len(unit_id), None);
    assert_eq!(table.tuple_len(pair_id), Some(2));
    assert_eq!(table.tuple_len(int_id), None);

    // Effects erased from Fn do not set has_var.
    let fn_with_var_eff =
        Ty::Fn(vec![Ty::int()], Box::new(Ty::bool()), Box::new(Ty::Var(11)));
    let fn_id = table.intern_identity(&fn_with_var_eff).unwrap();
    assert!(!table.list_has_var(table.intern_list(&[fn_id]).unwrap()));

    // Record tail Var sets has_var.
    let open_rec = Ty::RowExt(".a".into(), vec![Ty::int()], Box::new(Ty::Var(12)));
    let open_rec_id = table.intern_identity(&open_rec).unwrap();
    assert!(table.list_has_var(table.intern_list(&[open_rec_id]).unwrap()));

    let list_clean = table.intern_list(&[int_id, pair_id]).unwrap();
    let list_var = table.intern_list(&[int_id, var_id]).unwrap();
    assert!(!table.list_has_var(list_clean));
    assert!(table.list_has_var(list_var));
    assert_eq!(table.list_len(list_clean), 2);
    assert_eq!(table.list_get(list_clean, 0), Some(int_id));
    assert_eq!(table.list_get(list_clean, 1), Some(pair_id));
    assert_eq!(table.list_get(list_clean, 2), None);
    assert_eq!(table.list_len(IdList::EMPTY), 0);
    assert!(!table.list_has_var(IdList::EMPTY));

    // Subslice, concat, gen range.
    let gens = intern_gen_range_of(&table, 4);
    assert_eq!(table.list_len(gens), 4);
    let sub = table.list_subslice(gens, 1, 3).unwrap();
    assert_eq!(decode_list_of(&table, sub), vec![Ty::Gen(1), Ty::Gen(2)]);
    let cat = table.list_concat(sub, &[int_id]).unwrap();
    assert_eq!(decode_list_of(&table, cat), vec![Ty::Gen(1), Ty::Gen(2), Ty::int()]);
    let pref_tail = table.list_concat_prefix_and_tail(&[int_id], gens, 2).unwrap();
    assert_eq!(decode_list_of(&table, pref_tail), vec![Ty::int(), Ty::Gen(2), Ty::Gen(3)]);

    // TyView parity between Raw and Interned.
    let rec_ty = Ty::Record(Box::new(Ty::RowExt(
        ".a".into(),
        vec![Ty::int()],
        Box::new(Ty::RowExt(".b".into(), vec![Ty::bool()], Box::new(Ty::RowEmpty))),
    )));
    let rec_id = table.intern_identity(&rec_ty).unwrap();
    for view in [TyView::Raw(&rec_ty), TyView::Interned(rec_id)] {
        let row = table.view_record_row(view).unwrap();
        let (fields, tail) = table.view_row_fields(row);
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0].0, ".a");
        assert_eq!(fields[1].0, ".b");
        assert!(table.view_is_empty_con(fields[0].1[0], TyCon::Int));
        assert!(table.view_is_empty_con(fields[1].1[0], TyCon::Bool));
        assert!(table.view_is_plain_record_tail(tail));
    }

    let fn_ty = Ty::Fn(vec![Ty::int(), Ty::string()], Box::new(Ty::bool()), Box::new(Ty::RowEmpty));
    let fn_view_id = table.intern_identity(&fn_ty).unwrap();
    for view in [TyView::Raw(&fn_ty), TyView::Interned(fn_view_id)] {
        let (arity, ret) = table.view_fn(view).unwrap();
        assert_eq!(arity, 2);
        assert!(table.view_is_empty_con(ret, TyCon::Bool));
        assert!(table.view_is_empty_con(table.view_fn_param(view, 0).unwrap(), TyCon::Int));
        assert!(table.view_is_empty_con(table.view_fn_param(view, 1).unwrap(), TyCon::String));
    }

    let (raw_entries, raw_tail) = split_row_ref(&open_rec);
    assert_eq!(raw_entries.len(), 1);
    assert_eq!(raw_entries[0].0, ".a");
    assert_eq!(*raw_tail, Ty::Var(12));
}

#[test]
fn normalizing_shared_non_normal_dag_visits_each_node_once() {
    let table = IdTable::new();
    let empty_map = HashMap::new();
    let pair = |a, b| Ty::Con(TyCon::Adt(TypeId(7)), vec![a, b]);
    let raw_layer = Ty::RowExt("E".into(), vec![], Box::new(pair(Ty::Gen(0), Ty::Gen(0))));
    let norm_layer = pair(Ty::Gen(0), Ty::Gen(0));

    let mut raw = table
        .intern_identity(&Ty::RowExt("E".into(), vec![], Box::new(Ty::Tuple(vec![]))))
        .unwrap();
    let mut normal = table.intern_unit().unwrap();
    for _ in 0..40 {
        let decl_raw = table.intern_list(&[raw]).unwrap();
        raw = table.intern_recorded(&raw_layer, &empty_map, Some(decl_raw)).unwrap();
        let decl_norm = table.intern_list(&[normal]).unwrap();
        normal = table.intern_recorded(&norm_layer, &empty_map, Some(decl_norm)).unwrap();
    }

    let decl = table.intern_list(&[raw]).unwrap();
    let normalized = table.intern_recorded(&Ty::Gen(0), &empty_map, Some(decl)).unwrap();
    assert_eq!(normalized, normal);
}

#[test]
fn searching_shared_erased_effect_dag_visits_each_node_once() {
    let table = IdTable::new();
    let empty_map = HashMap::new();
    let pair = Ty::Con(TyCon::Adt(TypeId(7)), vec![Ty::Gen(0), Ty::Gen(0)]);

    let mut eff = table.intern_gen(64).unwrap();
    for _ in 0..40 {
        let decl = table.intern_list(&[eff]).unwrap();
        eff = table.intern_recorded(&pair, &empty_map, Some(decl)).unwrap();
    }

    let decl = table.intern_list(&[eff]).unwrap();
    let raw_fn_ty = Ty::RowExt(
        "E".into(),
        vec![],
        Box::new(Ty::Fn(vec![], Box::new(Ty::int()), Box::new(Ty::Gen(0)))),
    );
    let raw_fn = table.intern_recorded(&raw_fn_ty, &empty_map, Some(decl)).unwrap();
    let list = table.intern_list(&[raw_fn]).unwrap();

    let int_id = table.intern_identity(&Ty::int()).unwrap();
    let env = HashMap::from([(63u32, int_id)]);
    let out = table.subst_session(&env).instantiate_list(list).unwrap();
    assert_eq!(out, list);
}

#[test]
fn kept_bytes_matches_alloc_meter_and_stays_under_budget() {
    let sizes = [
        200usize, 800, 3_200, 4_095, 4_096, 4_097, 8_191, 8_192, 8_193, 12_800, 16_383, 16_384,
        16_385,
    ];

    // Check Box[T_i] argument recording against `ker::alloc_meter::Count`.
    for &n in &sizes {
        let tys: Vec<Ty> = (0..n).map(|i| Ty::Con(TyCon::Adt(TypeId(i as u32)), vec![])).collect();
        let count = Count::begin();
        let table = IdTable::new();
        for ty in &tys {
            let id = table.intern_identity(ty).unwrap();
            let _ = table.intern_list(&[id]).unwrap();
        }
        let kept = table.kept_bytes();
        let metered_live = count.live() as usize;
        let metered_peak = count.peak() as usize;
        drop(table);
        drop(count);

        assert_eq!(
            kept, metered_live,
            "self-reported kept_bytes diverged from alloc_meter at n={n}"
        );
        assert!(metered_peak >= metered_live);
        let bpu = kept as f64 / n as f64;
        assert!(bpu < 122.0, "bytes per unit {bpu:.2} reached 122 at n={n}");
    }

    // Check a non-leaf row shape that opens explicit traversal stacks: kept bytes
    // match `Count::live()` and `Count::peak()` captures the working buffers.
    let mut row = Ty::RowEmpty;
    for i in (0..600u32).rev() {
        row = Ty::RowExt(
            format!(".f{i:04}"),
            vec![Ty::Con(TyCon::Adt(TypeId(i)), vec![])],
            Box::new(row),
        );
    }
    let count = Count::begin();
    let table = IdTable::new();
    table.intern_identity(&row).unwrap();
    let kept = table.kept_bytes();
    let metered_live = count.live() as usize;
    let metered_peak = count.peak() as usize;
    drop(table);
    drop(count);
    assert_eq!(kept, metered_live);
    assert!(metered_peak > kept);

    // Repeated non-leaf lookups after warmup ask the allocator for zero bytes.
    let box_con = TyCon::Adt(TypeId(u32::MAX - 5));
    let sample = Ty::Con(box_con, vec![Ty::int()]);
    let table = IdTable::new();
    let _ = table.intern_identity(&sample).unwrap();
    let count = Count::begin();
    for _ in 0..100 {
        let _ = table.intern_identity(&sample).unwrap();
    }
    let req_hits = count.requested();
    drop(count);
    assert_eq!(req_hits, 0, "warmed non-leaf lookup allocated {req_hits} bytes");
}

#[test]
fn kept_bytes_matches_alloc_meter_with_retained_work_buffers() {
    let sample = Ty::Con(TyCon::Adt(TypeId(7)), vec![Ty::int()]);
    let count = Count::begin();
    let table = IdTable::new();
    let _ = table.intern_identity(&sample).unwrap();
    let kept = table.kept_bytes();
    let metered_live = count.live() as usize;
    drop(table);
    drop(count);
    assert_eq!(kept, metered_live);
}

#[test]
fn wide_row_bounds_kept_bytes_after_interning() {
    let mut row = Ty::RowEmpty;
    for i in (0..600u32).rev() {
        row = Ty::RowExt(
            format!(".f{i:04}"),
            vec![Ty::Con(TyCon::Adt(TypeId(i)), vec![])],
            Box::new(row),
        );
    }
    let table = IdTable::new();
    let _ = table.intern_identity(&row).unwrap();
    let kept = table.kept_bytes();
    assert!(kept < 80_000, "wide row retained {kept} bytes");
}

#[test]
fn subst_zero_mask_non_normal_subterm_reuses_norm_memo() {
    let (table, empty) = (IdTable::new(), HashMap::new());
    let raw_in = (0..20).fold(Ty::Tuple(vec![]), |acc, _| Ty::array(acc));
    let norm_in = (0..20).fold(Ty::unit(), |acc, _| Ty::array(acc));
    let raw_sub = table.intern_identity(&Ty::RowExt("E".into(), vec![], Box::new(raw_in))).unwrap();
    let decl = table.intern_list(&[raw_sub]).unwrap();
    let mk = |tag| {
        let ty = Ty::RowExt(
            "E".into(),
            vec![],
            Box::new(Ty::Con(TyCon::Adt(TypeId(tag)), vec![Ty::Gen(0), Ty::Gen(1)])),
        );
        table.intern_list(&[table.intern_recorded(&ty, &empty, Some(decl)).unwrap()]).unwrap()
    };
    let (l1, l2) = (mk(1), mk(2));
    let _ = intern_list_of(&table, &[Ty::Con(TyCon::Adt(TypeId(2)), vec![norm_in, Ty::int()])]);
    let env = HashMap::from([(1u32, table.intern_identity(&Ty::int()).unwrap())]);
    let mut sess = table.subst_session(&env);
    let _ = sess.instantiate_list(l1).unwrap();
    let count = Count::begin();
    let _ = sess.instantiate_list(l2).unwrap();
    assert!(count.requested() < 1_000, "allocated {} bytes", count.requested());
}

/// Prints elapsed milliseconds (lowest of three runs) and doubling ratios for
/// small types (250k / 500k / 1M) and depth-1,000 types (250 / 500 / 1,000);
/// run alone with `--ignored --nocapture`.
#[test]
#[ignore]
fn measure_linear_time_report() {
    use std::time::Instant;

    println!("=== Small distinct types: Con(Adt(i), [Gen(0)]) + subst {{0 -> Int}} ===");
    println!("n\tintern_ms\tintern_ratio\tsubst_ms\tsubst_ratio");
    let mut prev_i = 0.0f64;
    let mut prev_s = 0.0f64;
    for &n in &[250_000usize, 500_000, 1_000_000] {
        let tys: Vec<Ty> = (0..n)
            .map(|i| Ty::Con(TyCon::Adt(TypeId(i as u32)), vec![Ty::Gen(0)]))
            .collect();
        let mut best_i = f64::INFINITY;
        let mut best_s = f64::INFINITY;
        for _ in 0..3 {
            let table = IdTable::new();
            let t0 = Instant::now();
            let mut ids = Vec::with_capacity(n);
            for ty in &tys {
                ids.push(table.intern_identity(ty).unwrap());
            }
            let elapsed_i = t0.elapsed().as_secs_f64() * 1_000.0;
            let list = table.intern_list(&ids).unwrap();
            let int_id = table.intern_identity(&Ty::int()).unwrap();
            let env = HashMap::from([(0u32, int_id)]);
            let t1 = Instant::now();
            let mut sess = table.subst_session(&env);
            let _ = sess.instantiate_list(list).unwrap();
            let elapsed_s = t1.elapsed().as_secs_f64() * 1_000.0;
            if elapsed_i < best_i {
                best_i = elapsed_i;
            }
            if elapsed_s < best_s {
                best_s = elapsed_s;
            }
        }
        let ri = if prev_i > 0.0 { best_i / prev_i } else { 0.0 };
        let rs = if prev_s > 0.0 { best_s / prev_s } else { 0.0 };
        println!("{n}\t{best_i:.2}\t{ri:.2}x\t{best_s:.2}\t{rs:.2}x");
        prev_i = best_i;
        prev_s = best_s;
    }

    println!("\n=== Depth-1,000 types: Array^999[Con(Adt(i), [Gen(0)])] + subst {{0 -> Int}} ===");
    println!("n\tintern_ms\tintern_ratio\tsubst_ms\tsubst_ratio");
    prev_i = 0.0;
    prev_s = 0.0;
    for &n in &[250usize, 500, 1_000] {
        let mut tys = Vec::with_capacity(n);
        for i in 0..n {
            let mut t = Ty::Con(TyCon::Adt(TypeId(i as u32)), vec![Ty::Gen(0)]);
            for _ in 0..999 {
                t = Ty::array(t);
            }
            tys.push(t);
        }
        let mut best_i = f64::INFINITY;
        let mut best_s = f64::INFINITY;
        for _ in 0..3 {
            let table = IdTable::new();
            let t0 = Instant::now();
            let mut ids = Vec::with_capacity(n);
            for ty in &tys {
                ids.push(table.intern_identity(ty).unwrap());
            }
            let elapsed_i = t0.elapsed().as_secs_f64() * 1_000.0;
            let list = table.intern_list(&ids).unwrap();
            let int_id = table.intern_identity(&Ty::int()).unwrap();
            let env = HashMap::from([(0u32, int_id)]);
            let t1 = Instant::now();
            let mut sess = table.subst_session(&env);
            let _ = sess.instantiate_list(list).unwrap();
            let elapsed_s = t1.elapsed().as_secs_f64() * 1_000.0;
            if elapsed_i < best_i {
                best_i = elapsed_i;
            }
            if elapsed_s < best_s {
                best_s = elapsed_s;
            }
        }
        let ri = if prev_i > 0.0 { best_i / prev_i } else { 0.0 };
        let rs = if prev_s > 0.0 { best_s / prev_s } else { 0.0 };
        println!("{n}\t{best_i:.2}\t{ri:.2}x\t{best_s:.2}\t{rs:.2}x");
        prev_i = best_i;
        prev_s = best_s;
        for t in tys {
            drop_ty_iteratively(t);
        }
    }
}

/// Prints kept bytes, bytes per unit, and metered peak bytes across all
/// shapes; run with `--ignored --nocapture`.
#[test]
#[ignore]
fn measure_kept_and_peak_bytes_report() {
    let box_sizes = [
        200usize, 800, 3_200, 4_095, 4_096, 4_097, 8_191, 8_192, 8_193, 12_800, 16_383, 16_384,
        16_385,
    ];

    println!("=== Box[T_i] full node (Con(Box, [T_i]) per unit) ===");
    println!("n\tkept_B\tB_per_unit\tmeter_live_B\tmeter_peak_B\tmeter_req_B\tnodes\tlists");
    for &n in &box_sizes {
        let box_con = TyCon::Adt(TypeId(u32::MAX - 1));
        let tys: Vec<Ty> = (0..n)
            .map(|i| Ty::Con(box_con, vec![Ty::Con(TyCon::Adt(TypeId(i as u32)), vec![])]))
            .collect();
        let count = Count::begin();
        let table = IdTable::new();
        for ty in &tys {
            let _ = table.intern_identity(ty).unwrap();
        }
        let st = table.stats();
        let ml = count.live();
        let mp = count.peak();
        let mr = count.requested();
        drop(table);
        drop(count);
        println!(
            "{n}\t{}\t{:.2}\t{ml}\t{mp}\t{mr}\t{}\t{}",
            st.kept_bytes,
            st.kept_bytes as f64 / n as f64,
            st.nodes,
            st.lists
        );
    }

    println!("\n=== Box[T_i] argument lists ([T_i] per unit) ===");
    println!("n\tkept_B\tB_per_unit\tmeter_live_B\tmeter_peak_B\tmeter_req_B\tnodes\tlists");
    for &n in &box_sizes {
        let tys: Vec<Ty> = (0..n).map(|i| Ty::Con(TyCon::Adt(TypeId(i as u32)), vec![])).collect();
        let count = Count::begin();
        let table = IdTable::new();
        for ty in &tys {
            let id = table.intern_identity(ty).unwrap();
            let _ = table.intern_list(&[id]).unwrap();
        }
        let st = table.stats();
        let ml = count.live();
        let mp = count.peak();
        let mr = count.requested();
        drop(table);
        drop(count);
        println!(
            "{n}\t{}\t{:.2}\t{ml}\t{mp}\t{mr}\t{}\t{}",
            st.kept_bytes,
            st.kept_bytes as f64 / n as f64,
            st.nodes,
            st.lists
        );
    }

    println!("\n=== Row of n distinct labels each with one type argument ===");
    println!("n\tkept_B\tB_per_label\tmeter_live_B\tmeter_peak_B\tmeter_req_B\tnodes\tlists\tfields");
    for &n in &[50usize, 300, 600] {
        let mut row = Ty::RowEmpty;
        for i in (0..n).rev() {
            let label = format!(".f{i:04}");
            let arg = Ty::Con(TyCon::Adt(TypeId(i as u32)), vec![]);
            row = Ty::RowExt(label, vec![arg], Box::new(row));
        }
        let count = Count::begin();
        let table = IdTable::new();
        let _ = table.intern_identity(&row).unwrap();
        let st = table.stats();
        let ml = count.live();
        let mp = count.peak();
        let mr = count.requested();
        drop(table);
        drop(count);
        println!(
            "{n}\t{}\t{:.2}\t{ml}\t{mp}\t{mr}\t{}\t{}\t{}",
            st.kept_bytes,
            st.kept_bytes as f64 / n as f64,
            st.nodes,
            st.lists,
            st.field_names
        );
    }

    println!("\n=== Generic depth-40 type at 40 instances (40 x 40) ===");
    {
        let box_con = TyCon::Adt(TypeId(u32::MAX - 2));
        let mut gen_ty_chain = Ty::Gen(0);
        for _ in 0..40 {
            gen_ty_chain = Ty::Con(box_con, vec![gen_ty_chain]);
        }
        let arg_tys: Vec<Ty> =
            (0..40u32).map(|i| Ty::Con(TyCon::Adt(TypeId(i)), vec![])).collect();
        let count = Count::begin();
        let table = IdTable::new();
        let base_id = table.intern_identity(&gen_ty_chain).unwrap();
        let base_list = table.intern_list(&[base_id]).unwrap();
        for arg in &arg_tys {
            let arg_id = table.intern_identity(arg).unwrap();
            let env = HashMap::from([(0u32, arg_id)]);
            let mut sess = table.subst_session(&env);
            let _ = sess.instantiate_list(base_list).unwrap();
        }
        let st = table.stats();
        let ml = count.live();
        let mp = count.peak();
        let mr = count.requested();
        drop(table);
        drop(count);
        println!(
            "depth40x40\tkept_B={}\tB_per_inst={:.2}\tmeter_live_B={ml}\tmeter_peak_B={mp}\tmeter_req_B={mr}\tnodes={}\tlists={}",
            st.kept_bytes,
            st.kept_bytes as f64 / 1600.0,
            st.nodes,
            st.lists
        );
    }

    println!("\n=== Generic 2-param type at 40 x 40 = 1600 instances ===");
    {
        let pair_con = TyCon::Adt(TypeId(u32::MAX - 3));
        let template = Ty::Con(pair_con, vec![Ty::Gen(0), Ty::Gen(1)]);
        let arg_tys: Vec<Ty> =
            (0..40u32).map(|i| Ty::Con(TyCon::Adt(TypeId(i)), vec![])).collect();
        let count = Count::begin();
        let table = IdTable::new();
        let base_id = table.intern_identity(&template).unwrap();
        let base_list = table.intern_list(&[base_id]).unwrap();
        let arg_ids: Vec<IdTy> =
            arg_tys.iter().map(|t| table.intern_identity(t).unwrap()).collect();
        for &a in &arg_ids {
            for &b in &arg_ids {
                let env = HashMap::from([(0u32, a), (1u32, b)]);
                let mut sess = table.subst_session(&env);
                let _ = sess.instantiate_list(base_list).unwrap();
            }
        }
        let st = table.stats();
        let ml = count.live();
        let mp = count.peak();
        let mr = count.requested();
        drop(table);
        drop(count);
        println!(
            "pair40x40\tkept_B={}\tB_per_inst={:.2}\tmeter_live_B={ml}\tmeter_peak_B={mp}\tmeter_req_B={mr}\tnodes={}\tlists={}",
            st.kept_bytes,
            st.kept_bytes as f64 / 1600.0,
            st.nodes,
            st.lists
        );
    }
}
