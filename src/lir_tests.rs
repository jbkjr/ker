//! LIR verifier conformance tests (imported from the v0.2b staging `lib_stage.rs`).

mod tests {
    use crate::{lir::*, mir::*, verify_lir::*};
    use std::collections::BTreeSet;
    fn sym(s: &str) -> Sym {
        Sym(
            "test@1".into(),
            vec!["Core".into()],
            DefPath {
                namespace: "value".into(),
                path: vec![s.into()],
                disambiguator: 0,
            },
        )
    }
    const S: SpanId = SpanId(0);
    const U: Val = Val::copy(Rep::Unit);
    const I: Val = Val::copy(Rep::I64);
    const F: Val = Val::copy(Rep::F64);
    const C: Val = Val::copy(Rep::Bool);
    const R: Val = Val::owned(Rep::Ref(Layout(0)));
    const K: Val = Val::owned(Rep::Token(Layout(0)));
    const BR: Val = Val::borrowed(Rep::Ref(Layout(0)));
    const EV: Val = Val::copy(Rep::Evidence);
    const P: Val = Val::copy(Rep::Prompt);
    fn heap() -> LayoutDef {
        LayoutDef {
            kind: LayoutKind::Heap,
            size: 32,
            align: 8,
            fields: vec![I, I],
            offsets: vec![16, 24],
            tag_slots: LayoutDef::every_slot([0], 2),
            allocation_class: 1,
        }
    }
    fn dual() -> LayoutDef {
        LayoutDef {
            kind: LayoutKind::Dual,
            size: 16,
            align: 8,
            fields: vec![F, F],
            offsets: vec![0, 8],
            tag_slots: LayoutDef::every_slot([0], 2),
            allocation_class: 0,
        }
    }
    fn inst(out: &[u32], o: Op) -> (Vec<V>, Op, SpanId) {
        (out.iter().copied().map(V).collect(), o, S)
    }
    fn block(p: &[u32], i: Vec<(Vec<V>, Op, SpanId)>, t: Term) -> Block {
        Block {
            params: p.iter().copied().map(V).collect(),
            insts: i,
            end: (t, S),
            cold: false,
        }
    }
    fn edge(b: u32, vs: &[u32]) -> Edge {
        (B(b), vs.iter().copied().map(V).collect())
    }
    fn unit(v: u32) -> (Vec<V>, Op, SpanId) {
        inst(&[v], Op::Const(Literal::Unit))
    }
    fn prog(s: Signature, vals: Vec<Val>, blocks: Vec<Block>) -> Lir {
        let mut l = Lir {
            layouts: vec![heap(), dual()],
            sigs: vec![s],
            handlers: vec![HandlerDesc {
                label: Label {
                    effect: sym("E"),
                    args: vec![],
                },
                scoped_instance: false,
                clauses: vec![],
                state: None,
            }],
            ..Lir::default()
        };
        l.funcs.insert(
            sym("main"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals,
                blocks,
            },
        );
        l
    }
    fn fun(l: &mut Lir) -> &mut Fun {
        l.funcs.get_mut(&sym("main")).unwrap()
    }
    fn ok(l: &Lir) {
        assert_eq!(verify_lir(l), Ok(()));
    }
    fn bad(l: &Lir, s: &str) {
        let e = verify_lir(l).expect_err("malformed LIR accepted");
        assert!(e.iter().any(|e| e.contains(s)), "missing {s}: {e:?}");
    }
    fn mir_base() -> Mir {
        let mut m = Mir {
            types: vec![Ty::Tuple(vec![])],
            exprs: vec![Expr {
                ty: T(0),
                row: Row::default(),
                span: S,
                op: M::Lit(Literal::Unit),
            }],
            files: vec!["test.ker".into()],
            spans: vec![SrcSpan {
                file: FileId(0),
                start_byte: 0,
                end_byte: 1,
            }],
            ..Mir::default()
        };
        m.defs.insert(
            sym("main"),
            Def {
                sig: Scheme {
                    binders: vec![],
                    bounds: vec![],
                    ty: T(0),
                },
                params: vec![],
                body: E(0),
                contracts: vec![],
                content: [0; 32],
                foreign: BTreeSet::new(),
            },
        );
        m
    }
    fn mir_bad(m: &Mir, s: &str) {
        let e = verify_mir(m).unwrap_err();
        assert!(e.iter().any(|e| e.contains(s)), "{s}: {e:?}");
    }
    #[test]
    fn mir_basic() {
        assert_eq!(verify_mir(&mir_base()), Ok(()));
    }
    #[test]
    fn mir_invalid_type() {
        let mut m = mir_base();
        m.exprs[0].ty = T(1);
        mir_bad(&m, "invalid type");
    }
    #[test]
    fn mir_invalid_span() {
        let mut m = mir_base();
        m.exprs[0].span = SpanId(10);
        mir_bad(&m, "invalid span");
    }
    #[test]
    fn mir_bad_binder() {
        let mut m = mir_base();
        m.types[0] = Ty::Var(Binder(0));
        mir_bad(&m, "unbound or wrong-kind");
    }
    #[test]
    fn mir_loop_target() {
        let mut m = mir_base();
        m.exprs[0].op = M::Continue(LoopId(0), vec![]);
        mir_bad(&m, "invalid continue");
    }
    #[test]
    fn mir_loop_valid() {
        let mut m = mir_base();
        m.exprs[0].op = M::Loop(LoopId(0), vec![], E(1));
        m.exprs.push(Expr {
            ty: T(0),
            row: Row::default(),
            span: S,
            op: M::Continue(LoopId(0), vec![]),
        });
        assert_eq!(verify_mir(&m), Ok(()));
    }
    #[test]
    fn mir_multiset() {
        let mut m = mir_base();
        let l = Label {
            effect: sym("IO"),
            args: vec![],
        };
        m.exprs[0].row.labels = vec![l.clone(), l];
        m.exprs[0].row.canonicalize();
        assert_eq!(m.exprs[0].row.labels.len(), 2);
        assert_eq!(verify_mir(&m), Ok(()));
    }
    #[test]
    fn mir_foreign_transitive() {
        let mut m = mir_base();
        let ext = sym("ext");
        let wrapper = sym("wrapper");
        let sc = m.defs[&sym("main")].sig.clone();
        m.externs.insert(
            ext.clone(),
            ExternDecl {
                id: ext.clone(),
                library_digest: [1; 32],
                c_symbol: "ext".into(),
                sig: sc.clone(),
                c_sig: CSig {
                    params: vec![],
                    result: CType::Void,
                },
                thread_safe_cert: None,
                pure_cert: Some([2; 32]),
            },
        );
        m.exprs[0].op = M::Ref(wrapper.clone(), vec![]);
        m.exprs.push(Expr {
            ty: T(0),
            row: Row::default(),
            span: S,
            op: M::CallExtern(ext.clone(), vec![]),
        });
        m.defs.insert(
            wrapper,
            Def {
                sig: sc,
                params: vec![],
                body: E(1),
                contracts: vec![],
                content: [0; 32],
                foreign: BTreeSet::from([ext.clone()]),
            },
        );
        mir_bad(&m, "foreign transitive closure");
        m.defs.get_mut(&sym("main")).unwrap().foreign.insert(ext);
        assert_eq!(verify_mir(&m), Ok(()));
    }
    #[test]
    fn symbol_identity_framed() {
        let a = sym("a/b");
        let mut b = sym("a");
        b.2.path.push("b".into());
        assert_ne!(a.canonical_bytes(), b.canonical_bytes());
        assert_eq!(a.canonical_hash(), a.clone().canonical_hash());
    }
    #[test]
    fn copy_return() {
        ok(&prog(
            Signature::normal(vec![I], I),
            vec![I],
            vec![block(&[0], vec![], Term::Return(V(0)))],
        ));
    }
    fn drop_prog() -> Lir {
        prog(
            Signature::normal(vec![R], U),
            vec![R, U],
            vec![block(
                &[0],
                vec![inst(&[], Op::Drop(V(0))), unit(1)],
                Term::Return(V(1)),
            )],
        )
    }
    #[test]
    fn owner_drop() {
        ok(&drop_prog());
    }
    #[test]
    fn double_drop() {
        let mut l = drop_prog();
        fun(&mut l).blocks[0]
            .insts
            .insert(1, inst(&[], Op::Drop(V(0))));
        bad(&l, "use after move");
    }
    #[test]
    fn use_after_move() {
        let mut l = drop_prog();
        fun(&mut l).vals.push(I);
        fun(&mut l).blocks[0]
            .insts
            .insert(1, inst(&[2], Op::Field(V(0), 0)));
        bad(&l, "use after move");
    }
    #[test]
    fn owner_leak() {
        let mut l = drop_prog();
        fun(&mut l).blocks[0].insts.remove(0);
        bad(&l, "leaked owner");
    }
    #[test]
    fn dup_owner() {
        ok(&prog(
            Signature::normal(vec![R], R),
            vec![R, R],
            vec![block(
                &[0],
                vec![inst(&[1], Op::Dup(V(0))), inst(&[], Op::Drop(V(0)))],
                Term::Return(V(1)),
            )],
        ));
    }
    #[test]
    fn branch_transfer() {
        let l = prog(
            Signature::normal(vec![R, C], R),
            vec![R, C, R, R],
            vec![
                block(
                    &[0, 1],
                    vec![],
                    Term::Branch(V(1), edge(1, &[0]), edge(2, &[0])),
                ),
                block(&[2], vec![], Term::Return(V(2))),
                block(&[3], vec![], Term::Return(V(3))),
            ],
        );
        ok(&l);
    }
    #[test]
    fn branch_leak() {
        let l = prog(
            Signature::normal(vec![R, C], U),
            vec![R, C, U, U],
            vec![
                block(
                    &[0, 1],
                    vec![],
                    Term::Branch(V(1), edge(1, &[]), edge(2, &[])),
                ),
                block(
                    &[],
                    vec![inst(&[], Op::Drop(V(0))), unit(2)],
                    Term::Return(V(2)),
                ),
                block(&[], vec![unit(3)], Term::Return(V(3))),
            ],
        );
        bad(&l, "leaked owner");
    }
    #[test]
    fn join_disagreement() {
        let l = prog(
            Signature::normal(vec![R, C], U),
            vec![R, C, U],
            vec![
                block(
                    &[0, 1],
                    vec![],
                    Term::Branch(V(1), edge(1, &[]), edge(2, &[])),
                ),
                block(
                    &[],
                    vec![inst(&[], Op::Drop(V(0)))],
                    Term::Jump(edge(3, &[])),
                ),
                block(&[], vec![], Term::Jump(edge(3, &[]))),
                block(&[], vec![unit(2)], Term::Return(V(2))),
            ],
        );
        bad(&l, "ownership disagreement");
    }
    fn reverse_cell() -> Lir {
        let mut s = Signature::normal(vec![R, C], R);
        s.fbip = true;
        s.unique_params.insert(0);
        prog(
            s,
            vec![R, C, R, I, I, K, R, R],
            vec![
                block(&[0, 1], vec![], Term::Jump(edge(1, &[0]))),
                block(
                    &[2],
                    vec![
                        inst(&[3], Op::Field(V(2), 0)),
                        inst(&[4], Op::Field(V(2), 1)),
                        inst(&[5], Op::DropReuse(Layout(0), V(2))),
                        inst(&[6], Op::AllocReuse(Layout(0), V(5), 0, vec![(0, V(4)), (1, V(3))])),
                    ],
                    Term::Branch(V(1), edge(1, &[6]), edge(2, &[6])),
                ),
                block(&[7], vec![], Term::Return(V(7))),
            ],
        )
    }
    #[test]
    fn unique_fbip_reverse_cell_loop() {
        ok(&reverse_cell());
    }
    #[test]
    fn fbip_nullable_token() {
        let mut l = reverse_cell();
        l.sigs[0].unique_params.clear();
        bad(&l, "nullable reuse token");
    }
    #[test]
    fn loop_owner_leak() {
        let mut l = reverse_cell();
        fun(&mut l).vals.push(R);
        fun(&mut l).blocks[1].insts.push(inst(&[8], Op::Dup(V(6))));
        bad(&l, "ownership disagreement");
    }
    #[test]
    fn mismatch_reuse_class() {
        let mut l = reverse_cell();
        let mut layout = heap();
        layout.allocation_class = 2;
        l.layouts.push(layout);
        fun(&mut l).vals[5] = Val::owned(Rep::Token(Layout(2)));
        fun(&mut l).blocks[1].insts[2].1 = Op::DropReuse(Layout(2), V(2));
        bad(&l, "allocation class/size/align mismatch");
    }
    #[test]
    fn dangling_borrow() {
        let l = prog(
            Signature::normal(vec![R], I),
            vec![R, BR, I],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Borrow(V(0))),
                    inst(&[], Op::Drop(V(0))),
                    inst(&[2], Op::Field(V(1), 0)),
                ],
                Term::Return(V(2)),
            )],
        );
        bad(&l, "live borrow");
    }
    #[test]
    fn borrow_lifetime_ends() {
        let l = prog(
            Signature::normal(vec![R], I),
            vec![R, BR, I],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Borrow(V(0))),
                    inst(&[2], Op::Field(V(1), 0)),
                    inst(&[], Op::Drop(V(0))),
                ],
                Term::Return(V(2)),
            )],
        );
        ok(&l);
    }
    #[test]
    fn conflicting_alias_call() {
        let mut l = prog(
            Signature::normal(vec![R], U),
            vec![R, BR, U],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Borrow(V(0))),
                    inst(
                        &[2],
                        Op::Call(Target::Extern(sym("extern")), vec![V(0), V(1)]),
                    ),
                ],
                Term::Return(V(2)),
            )],
        );
        l.sigs.push(Signature::normal(vec![R, BR], U));
        l.externs.insert(sym("extern"), Sig(1));
        bad(&l, "conflicting simultaneous call aliases");
    }
    #[test]
    fn owned_call_result_distinct_from_borrowed_param() {
        let heap_box = LayoutDef {
            kind: LayoutKind::Heap,
            size: 24,
            align: 8,
            fields: vec![R],
            offsets: vec![16],
            tag_slots: LayoutDef::every_slot([0], 1),
            allocation_class: 2,
        };
        let rbox = Val::owned(Rep::Ref(Layout(2)));

        // Positive 1: a non-unique owned call result consumed while a
        // borrowed entry parameter is live is accepted.
        let mut l = prog(
            Signature::normal(vec![BR], I),
            vec![BR, R, U, I],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Call(Target::Extern(sym("get_r")), vec![])),
                    inst(&[2], Op::Call(Target::Extern(sym("consume_r")), vec![V(1)])),
                    inst(&[3], Op::Field(V(0), 0)),
                ],
                Term::Return(V(3)),
            )],
        );
        l.sigs.push(Signature::normal(vec![], R));
        l.sigs.push(Signature::normal(vec![R], U));
        l.externs.insert(sym("get_r"), Sig(1));
        l.externs.insert(sym("consume_r"), Sig(2));
        ok(&l);

        // Positive 2: projecting and duping a field of an acquired call
        // result and consuming it while an unrelated borrowed parameter is live.
        let mut l2 = prog(
            Signature::normal(vec![BR], I),
            vec![BR, rbox, BR, R, U, I],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Call(Target::Extern(sym("get_box")), vec![])),
                    inst(&[2], Op::Field(V(1), 0)),
                    inst(&[3], Op::Dup(V(2))),
                    inst(&[], Op::Drop(V(1))),
                    inst(&[4], Op::Call(Target::Extern(sym("consume_r")), vec![V(3)])),
                    inst(&[5], Op::Field(V(0), 0)),
                ],
                Term::Return(V(5)),
            )],
        );
        l2.layouts.push(heap_box);
        l2.sigs.push(Signature::normal(vec![], rbox));
        l2.sigs.push(Signature::normal(vec![R], U));
        l2.externs.insert(sym("get_box"), Sig(1));
        l2.externs.insert(sym("consume_r"), Sig(2));
        ok(&l2);
    }
    #[test]
    fn real_alias_with_live_borrow_still_rejected() {
        // Negative 1: consuming a `Dup` of a borrowed parameter while it is live.
        let mut l1 = prog(
            Signature::normal(vec![BR], I),
            vec![BR, R, U, I],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Dup(V(0))),
                    inst(&[2], Op::Call(Target::Extern(sym("consume_r")), vec![V(1)])),
                    inst(&[3], Op::Field(V(0), 0)),
                ],
                Term::Return(V(3)),
            )],
        );
        l1.sigs.push(Signature::normal(vec![R], U));
        l1.externs.insert(sym("consume_r"), Sig(1));
        bad(&l1, "call consumes alias with live borrow");

        // Negative 2: consuming an owned entry parameter beside a live borrowed parameter.
        let mut l2 = prog(
            Signature::normal(vec![R, BR], I),
            vec![R, BR, U, I],
            vec![block(
                &[0, 1],
                vec![
                    inst(&[2], Op::Call(Target::Extern(sym("consume_r")), vec![V(0)])),
                    inst(&[3], Op::Field(V(1), 0)),
                ],
                Term::Return(V(3)),
            )],
        );
        l2.sigs.push(Signature::normal(vec![R], U));
        l2.externs.insert(sym("consume_r"), Sig(1));
        bad(&l2, "call consumes alias with live borrow");

        // Negative 3: consuming an owned call result while a local borrow of it is live.
        let mut l3 = prog(
            Signature::normal(vec![], I),
            vec![R, BR, U, I],
            vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Extern(sym("get_r")), vec![])),
                    inst(&[1], Op::Borrow(V(0))),
                    inst(&[2], Op::Call(Target::Extern(sym("consume_r")), vec![V(0)])),
                    inst(&[3], Op::Field(V(1), 0)),
                ],
                Term::Return(V(3)),
            )],
        );
        l3.sigs.push(Signature::normal(vec![], R));
        l3.sigs.push(Signature::normal(vec![R], U));
        l3.externs.insert(sym("get_r"), Sig(1));
        l3.externs.insert(sym("consume_r"), Sig(2));
        bad(&l3, "call consumes alias with live borrow");

        // Negative 4: consuming a `Dup` of an owned call result while a local borrow of it is live.
        let mut l4 = prog(
            Signature::normal(vec![], I),
            vec![R, BR, R, U, I],
            vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Extern(sym("get_r")), vec![])),
                    inst(&[1], Op::Borrow(V(0))),
                    inst(&[2], Op::Dup(V(0))),
                    inst(&[3], Op::Call(Target::Extern(sym("consume_r")), vec![V(2)])),
                    inst(&[4], Op::Field(V(1), 0)),
                    inst(&[], Op::Drop(V(0))),
                ],
                Term::Return(V(4)),
            )],
        );
        l4.sigs.push(Signature::normal(vec![], R));
        l4.sigs.push(Signature::normal(vec![R], U));
        l4.externs.insert(sym("get_r"), Sig(1));
        l4.externs.insert(sym("consume_r"), Sig(2));
        bad(&l4, "call consumes alias with live borrow");

        // Negative 5: consuming an owned call result while a local borrow of another
        // unknown-origin owner is live (call result might alias that local owner).
        let mut l5 = prog(
            Signature::normal(vec![R], I),
            vec![R, BR, R, U, I],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Borrow(V(0))),
                    inst(&[2], Op::Call(Target::Extern(sym("get_r")), vec![])),
                    inst(&[3], Op::Call(Target::Extern(sym("consume_r")), vec![V(2)])),
                    inst(&[4], Op::Field(V(1), 0)),
                    inst(&[], Op::Drop(V(0))),
                ],
                Term::Return(V(4)),
            )],
        );
        l5.sigs.push(Signature::normal(vec![], R));
        l5.sigs.push(Signature::normal(vec![R], U));
        l5.externs.insert(sym("get_r"), Sig(1));
        l5.externs.insert(sym("consume_r"), Sig(2));
        bad(&l5, "call consumes alias with live borrow");

        // Negative 6: passing an owned call result and a local borrow of it simultaneously.
        let mut l6 = prog(
            Signature::normal(vec![], U),
            vec![R, BR, U],
            vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Extern(sym("get_r")), vec![])),
                    inst(&[1], Op::Borrow(V(0))),
                    inst(&[2], Op::Call(Target::Extern(sym("use_both")), vec![V(0), V(1)])),
                ],
                Term::Return(V(2)),
            )],
        );
        l6.sigs.push(Signature::normal(vec![], R));
        l6.sigs.push(Signature::normal(vec![R, BR], U));
        l6.externs.insert(sym("get_r"), Sig(1));
        l6.externs.insert(sym("use_both"), Sig(2));
        bad(&l6, "conflicting simultaneous call aliases");

        // Negative 7: passing a non-unique owned call result to `unique_params`.
        let mut l7 = prog(
            Signature::normal(vec![BR], I),
            vec![BR, R, U, I],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Call(Target::Extern(sym("get_r")), vec![])),
                    inst(&[2], Op::Call(Target::Extern(sym("need_uniq")), vec![V(1)])),
                    inst(&[3], Op::Field(V(0), 0)),
                ],
                Term::Return(V(3)),
            )],
        );
        l7.sigs.push(Signature::normal(vec![], R));
        let mut uq = Signature::normal(vec![R], U);
        uq.unique_params.insert(0);
        l7.sigs.push(uq);
        l7.externs.insert(sym("get_r"), Sig(1));
        l7.externs.insert(sym("need_uniq"), Sig(2));
        bad(&l7, "call requires unique owner");

        let heap_box = LayoutDef {
            kind: LayoutKind::Heap,
            size: 24,
            align: 8,
            fields: vec![R],
            offsets: vec![16],
            tag_slots: LayoutDef::every_slot([0], 1),
            allocation_class: 2,
        };
        let rbox = Val::owned(Rep::Ref(Layout(2)));
        let brbox = Val::borrowed(Rep::Ref(Layout(2)));

        // Negative 8: consuming a `Dup` of a field projected from a borrowed parameter.
        let mut l8 = prog(
            Signature::normal(vec![brbox], I),
            vec![brbox, BR, R, U, I],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Field(V(0), 0)),
                    inst(&[2], Op::Dup(V(1))),
                    inst(&[3], Op::Call(Target::Extern(sym("consume_r")), vec![V(2)])),
                    inst(&[4], Op::Field(V(1), 0)),
                ],
                Term::Return(V(4)),
            )],
        );
        l8.layouts.push(heap_box.clone());
        l8.sigs.push(Signature::normal(vec![R], U));
        l8.externs.insert(sym("consume_r"), Sig(1));
        bad(&l8, "call consumes alias with live borrow");

        // Negative 9: smuggling a `Dup` of a borrowed parameter into a locally
        // allocated cell, projecting it back out, and consuming it while the
        // borrowed parameter is still live (`child_unknown` must taint the cell).
        let mut l9 = prog(
            Signature::normal(vec![BR], I),
            vec![BR, R, rbox, BR, R, U, I],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Dup(V(0))),
                    inst(&[2], Op::Pack(Layout(2), vec![V(1)])),
                    inst(&[3], Op::Field(V(2), 0)),
                    inst(&[4], Op::Dup(V(3))),
                    inst(&[], Op::Drop(V(2))),
                    inst(&[5], Op::Call(Target::Extern(sym("consume_r")), vec![V(4)])),
                    inst(&[6], Op::Field(V(0), 0)),
                ],
                Term::Return(V(6)),
            )],
        );
        l9.layouts.push(heap_box.clone());
        l9.sigs.push(Signature::normal(vec![R], U));
        l9.externs.insert(sym("consume_r"), Sig(1));
        bad(&l9, "call consumes alias with live borrow");

        // Negative 10: consuming a `Dup` of a projected field of an acquired
        // call result while that local projected field borrow is still live.
        let mut l10 = prog(
            Signature::normal(vec![], I),
            vec![rbox, BR, R, U, I],
            vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Extern(sym("get_box")), vec![])),
                    inst(&[1], Op::Field(V(0), 0)),
                    inst(&[2], Op::Dup(V(1))),
                    inst(&[3], Op::Call(Target::Extern(sym("consume_r")), vec![V(2)])),
                    inst(&[4], Op::Field(V(1), 0)),
                    inst(&[], Op::Drop(V(0))),
                ],
                Term::Return(V(4)),
            )],
        );
        l10.layouts.push(heap_box);
        l10.sigs.push(Signature::normal(vec![], rbox));
        l10.sigs.push(Signature::normal(vec![R], U));
        l10.externs.insert(sym("get_box"), Sig(1));
        l10.externs.insert(sym("consume_r"), Sig(2));
        bad(&l10, "call consumes alias with live borrow");
    }
    #[test]
    fn dual_inline() {
        let p = Val::copy(Rep::Pod(Layout(1)));
        let mut s = Signature::normal(vec![F, F], p);
        s.fbip = true;
        ok(&prog(
            s,
            vec![F, F, p],
            vec![block(
                &[0, 1],
                vec![inst(&[2], Op::Pack(Layout(1), vec![V(0), V(1)]))],
                Term::Return(V(2)),
            )],
        ));
    }
    #[test]
    fn dual_bad_size() {
        let mut l = drop_prog();
        l.layouts[1].size = 24;
        bad(&l, "invalid layout");
    }
    #[test]
    fn pod_ref_rejected() {
        let mut l = drop_prog();
        l.layouts[1].kind = LayoutKind::Pod;
        l.layouts[1].fields[0] = R;
        bad(&l, "invalid layout");
    }
    #[test]
    fn pointers_first() {
        let mut l = drop_prog();
        l.layouts[0].fields[1] = R;
        bad(&l, "invalid layout");
    }
    fn invoke_prog() -> Lir {
        let mut s = Signature::normal(vec![R], U);
        s.status = Status::ABORT;
        prog(
            s,
            vec![R, U],
            vec![
                block(
                    &[0],
                    vec![],
                    Term::Invoke {
                        callee: Target::Prim(ABORT_UNIT),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                block(&[1], vec![inst(&[], Op::Drop(V(0)))], Term::Return(V(1))),
                block(&[], vec![inst(&[], Op::Drop(V(0)))], Term::Propagate),
            ],
        )
    }
    #[test]
    fn invoke_ok_abort_cleanup() {
        ok(&invoke_prog());
    }
    #[test]
    fn abort_owner_leak() {
        let mut l = invoke_prog();
        fun(&mut l).blocks[2].insts.clear();
        bad(&l, "leaked owner");
    }
    #[test]
    fn abort_token_leak() {
        let mut l = invoke_prog();
        fun(&mut l).vals.push(K);
        fun(&mut l).blocks[0]
            .insts
            .push(inst(&[2], Op::DropReuse(Layout(0), V(0))));
        fun(&mut l).blocks[1].insts[0].1 = Op::FreeToken(V(2));
        fun(&mut l).blocks[2].insts.clear();
        bad(&l, "leaked owner or reuse token");
    }
    #[test]
    fn abort_token_cleanup() {
        let mut l = invoke_prog();
        fun(&mut l).vals.push(K);
        fun(&mut l).blocks[0]
            .insts
            .push(inst(&[2], Op::DropReuse(Layout(0), V(0))));
        for i in [1, 2] {
            fun(&mut l).blocks[i].insts[0].1 = Op::FreeToken(V(2));
        }
        ok(&l);
    }
    #[test]
    fn consumed_on_abort() {
        let mut l = invoke_prog();
        let mut s = Signature::normal(vec![R], U);
        s.status = Status::ABORT;
        l.sigs.push(s);
        l.externs.insert(sym("ext"), Sig(1));
        if let Term::Invoke { callee, args, .. } = &mut fun(&mut l).blocks[0].end.0 {
            *callee = Target::Extern(sym("ext"));
            args.push(V(0));
        }
        bad(&l, "use after move");
    }
    #[test]
    fn propagate_ok_rejected() {
        let mut l = drop_prog();
        fun(&mut l).blocks[0].end.0 = Term::Propagate;
        bad(&l, "Propagate requires non-OK");
    }
    #[test]
    fn normal_call_status() {
        let l = prog(
            Signature::normal(vec![], U),
            vec![U],
            vec![block(
                &[],
                vec![inst(&[0], Op::Call(Target::Prim(ABORT_UNIT), vec![]))],
                Term::Return(V(0)),
            )],
        );
        bad(&l, "normal-return status");
    }
    #[test]
    fn prompt_balance() {
        let mut l = prog(
            Signature::normal(vec![], U),
            vec![P, U, EV],
            vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(2),
                            state: None,
                        },
                    ),
                    unit(1),
                ],
                Term::Return(V(1)),
            )],
        );
        bad(&l, "unbalanced prompt");
        fun(&mut l).blocks[0]
            .insts
            .insert(3, inst(&[], Op::PopPrompt(V(0))));
        ok(&l);
    }
    fn suspend_prog() -> Lir {
        let mut s = Signature::normal(vec![R, EV], U);
        s.status = Status::SUSPEND;
        prog(
            s,
            vec![R, EV, U, EV],
            vec![
                block(
                    &[0, 1],
                    vec![],
                    Term::Invoke {
                        callee: Target::Prim(YIELD_UNIT),
                        args: vec![],
                        ok: edge(1, &[1]),
                        abort: edge(2, &[]),
                        suspend: Some(Suspend {
                            edge: edge(3, &[]),
                            resume_at: B(1),
                            live_across: vec![V(0), V(1)],
                        }),
                    },
                ),
                block(&[2, 3], vec![inst(&[], Op::Drop(V(0)))], Term::Return(V(2))),
                block(&[], vec![inst(&[], Op::Drop(V(0)))], Term::Propagate),
                block(&[], vec![], Term::Propagate),
            ],
        )
    }
    #[test]
    fn suspend_exact() {
        let l = suspend_prog();
        ok(&l);
        assert!(verify_lir_for_emission(&l).unwrap_err()[0].contains("E_NATIVE_UNSUPPORTED"));
    }
    #[test]
    fn suspend_wrong_live() {
        let mut l = suspend_prog();
        if let Term::Invoke {
            suspend: Some(s), ..
        } = &mut fun(&mut l).blocks[0].end.0
        {
            s.live_across.pop();
        }
        bad(&l, "incorrect suspend live_across");
    }
    #[test]
    fn nondominated_use() {
        let l = prog(
            Signature::normal(vec![C], U),
            vec![C, U],
            vec![
                block(&[0], vec![], Term::Branch(V(0), edge(1, &[]), edge(2, &[]))),
                block(&[], vec![unit(1)], Term::Return(V(1))),
                block(&[], vec![], Term::Return(V(1))),
            ],
        );
        bad(&l, "non-dominated");
    }
    #[test]
    fn duplicate_definition() {
        let mut l = drop_prog();
        fun(&mut l).blocks[0].insts.push(unit(1));
        bad(&l, "duplicate SSA definition");
    }
    #[test]
    fn fbip_fresh() {
        let mut s = Signature::normal(vec![I, I], R);
        s.fbip = true;
        let l = prog(
            s,
            vec![I, I, R],
            vec![block(
                &[0, 1],
                vec![inst(&[2], Op::Pack(Layout(0), vec![V(0), V(1)]))],
                Term::Return(V(2)),
            )],
        );
        bad(&l, "fresh allocation");
    }
    #[test]
    fn tail_transfer() {
        let mut l = prog(
            Signature::normal(vec![R], R),
            vec![R],
            vec![block(
                &[0],
                vec![],
                Term::TailCall(Target::Direct(sym("other")), vec![V(0)]),
            )],
        );
        l.funcs.insert(
            sym("other"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![R],
                blocks: vec![block(&[0], vec![], Term::Return(V(0)))],
            },
        );
        ok(&l);
    }
    #[test]
    fn tail_pending_cleanup() {
        let mut l = prog(
            Signature::normal(vec![R, R], R),
            vec![R, R],
            vec![block(
                &[0, 1],
                vec![],
                Term::TailCall(Target::Direct(sym("other")), vec![V(0)]),
            )],
        );
        l.sigs.push(Signature::normal(vec![R], R));
        l.funcs.insert(
            sym("other"),
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![R],
                blocks: vec![block(&[0], vec![], Term::Return(V(0)))],
            },
        );
        bad(&l, "leaked owner");
    }
    #[test]
    fn unbox_requires_descriptor() {
        let er = Val::owned(Rep::Erased);
        let l = prog(
            Signature::normal(vec![er], R),
            vec![er, R],
            vec![block(
                &[0],
                vec![inst(&[1], Op::Unbox(Layout(0), V(0)))],
                Term::Return(V(1)),
            )],
        );
        bad(&l, "descriptor evidence");
    }
    #[test]
    fn box_unbox_valid() {
        let er = Val::owned(Rep::Erased);
        let l = prog(
            Signature::normal(vec![R], R),
            vec![R, er, R],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Box(Layout(0), V(0))),
                    inst(&[2], Op::Unbox(Layout(0), V(1))),
                ],
                Term::Return(V(2)),
            )],
        );
        ok(&l);
    }
    #[test]
    fn trap_cold() {
        let mut l = prog(
            Signature::normal(vec![R], U),
            vec![R],
            vec![block(&[0], vec![], Term::Trap(TrapCode::Explicit, S))],
        );
        bad(&l, "cold block");
        fun(&mut l).blocks[0].cold = true;
        ok(&l);
    }

    #[test]
    fn fbip_callee_summary() {
        let mut l = prog(
            Signature::normal(vec![I], I),
            vec![I, I],
            vec![block(
                &[0],
                vec![inst(
                    &[1],
                    Op::Call(Target::Direct(sym("other")), vec![V(0)]),
                )],
                Term::Return(V(1)),
            )],
        );
        l.sigs[0].fbip = true;
        l.sigs.push(Signature::normal(vec![I], I));
        l.funcs.insert(
            sym("other"),
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![I],
                blocks: vec![block(&[0], vec![], Term::Return(V(0)))],
            },
        );
        bad(&l, "zero-allocation summary");
    }
    #[test]
    fn guard_descriptor_path_sensitive() {
        let er = Val::owned(Rep::Erased);
        let mut l = prog(
            Signature::normal(vec![er], U),
            vec![er, R, U, U],
            vec![
                block(
                    &[0],
                    vec![],
                    Term::GuardDescriptor {
                        value: V(0),
                        layout: Layout(0),
                        matched: edge(1, &[]),
                        unmatched: edge(2, &[]),
                    },
                ),
                block(
                    &[],
                    vec![
                        inst(&[1], Op::Unbox(Layout(0), V(0))),
                        inst(&[], Op::Drop(V(1))),
                        unit(2),
                    ],
                    Term::Return(V(2)),
                ),
                block(
                    &[],
                    vec![inst(&[], Op::Drop(V(0))), unit(3)],
                    Term::Return(V(3)),
                ),
            ],
        );
        ok(&l);
        if let Term::GuardDescriptor {
            matched, unmatched, ..
        } = &mut fun(&mut l).blocks[0].end.0
        {
            std::mem::swap(matched, unmatched);
        }
        bad(&l, "descriptor evidence");
    }
    #[test]
    fn finalizer_normal_and_abort() {
        let mut l = invoke_prog();
        let er = Val::owned(Rep::Erased);
        let op_ty = Val::copy(Rep::I32);
        // vals: 0:R, 1:U, 2:P, 3:EV, 4:I32(op), 5:Erased(pkt), 6:U(ret)
        fun(&mut l).vals.extend([P, EV, op_ty, er, U]);
        fun(&mut l).blocks[0].insts = vec![
            inst(&[2], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
            inst(&[3], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
            inst(
                &[],
                Op::PushPrompt {
                    prompt: V(2),
                    handler: HandlerId(0),
                    outer_evidence: V(3),
                    state: None,
                },
            ),
            inst(
                &[],
                Op::ArmFinally(V(2), sym("cleanup"), vec![V(0)]),
            ),
        ];
        // Normal path (block 1): run finalizer, pop prompt, return.
        fun(&mut l).blocks[1].insts = vec![
            inst(&[], Op::RunFinally(V(2))),
            inst(&[], Op::PopPrompt(V(2))),
        ];
        // Abort path (block 2): run finalizer, then ClaimAbort before PopPrompt!
        fun(&mut l).blocks[2].insts = vec![inst(&[], Op::RunFinally(V(2)))];
        fun(&mut l).blocks[2].end.0 = Term::ClaimAbort {
            prompt: V(2),
            matched: edge(3, &[]),
            unmatched: edge(4, &[]),
        };
        fun(&mut l).blocks.push(block(
            &[4, 5],
            vec![
                inst(&[], Op::Drop(V(5))),
                inst(&[], Op::PopPrompt(V(2))),
                unit(6),
            ],
            Term::Return(V(6)),
        ));
        fun(&mut l).blocks.push(block(
            &[],
            vec![inst(&[], Op::PopPrompt(V(2)))],
            Term::Propagate,
        ));
        l.sigs.push(Signature::normal(vec![R], U));
        l.funcs.insert(
            sym("cleanup"),
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![R, U],
                blocks: vec![block(
                    &[0],
                    vec![inst(&[], Op::Drop(V(0))), unit(1)],
                    Term::Return(V(1)),
                )],
            },
        );
        ok(&l);
        // Skipping finalizer before PopPrompt must fail.
        let mut l2 = l.clone();
        fun(&mut l2).blocks[2].insts.clear();
        bad(&l2, "pending finalizer");
        // Popping prompt on abort path WITHOUT ClaimAbort proving target mismatch must fail.
        fun(&mut l).blocks[2].insts.push(inst(&[], Op::PopPrompt(V(2))));
        fun(&mut l).blocks[2].end.0 = Term::Propagate;
        fun(&mut l).blocks.truncate(3);
        fun(&mut l).vals.truncate(4);
        bad(&l, "without proven target mismatch");
    }
    #[test]
    fn targeted_claim() {
        let mut s = Signature::normal(vec![], U);
        s.status = Status::ABORT;
        let er = Val::owned(Rep::Erased);
        let op_ty = Val::copy(Rep::I32);
        let mut l = prog(
            s,
            vec![P, U, op_ty, er, U, EV],
            vec![
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[5], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(0),
                                handler: HandlerId(0),
                                outer_evidence: V(5),
                                state: None,
                            },
                        ),
                    ],
                    Term::Invoke {
                        callee: Target::Prim(ABORT_UNIT),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: None,
                    },
                ),
                block(
                    &[1],
                    vec![inst(&[], Op::PopPrompt(V(0)))],
                    Term::Return(V(1)),
                ),
                block(
                    &[],
                    vec![],
                    Term::ClaimAbort {
                        prompt: V(0),
                        matched: edge(3, &[]),
                        unmatched: edge(4, &[]),
                    },
                ),
                block(
                    &[2, 3],
                    vec![
                        inst(&[], Op::Drop(V(3))),
                        inst(&[], Op::PopPrompt(V(0))),
                        unit(4),
                    ],
                    Term::Return(V(4)),
                ),
                block(&[], vec![inst(&[], Op::PopPrompt(V(0)))], Term::Propagate),
            ],
        );
        ok(&l);
        fun(&mut l).blocks[2]
            .insts
            .push(inst(&[], Op::PopPrompt(V(0))));
        bad(&l, "without proven target mismatch");
    }
    #[test]
    fn mir_import_latent_audit() {
        let mut m = mir_base();
        let ext = sym("ext");
        let imported = sym("imported");
        let sc = m.defs[&sym("main")].sig.clone();
        m.externs.insert(
            ext.clone(),
            ExternDecl {
                id: ext.clone(),
                library_digest: [1; 32],
                c_symbol: "ext".into(),
                sig: sc.clone(),
                c_sig: CSig {
                    params: vec![],
                    result: CType::Void,
                },
                thread_safe_cert: None,
                pure_cert: None,
            },
        );
        m.imports.insert(
            imported.clone(),
            ImportedDef {
                sig: sc,
                content: [3; 32],
                executed_foreign: BTreeSet::new(),
                latent_foreign: BTreeSet::from([ext.clone()]),
            },
        );
        m.exprs[0].op = M::Ref(imported, vec![]);
        mir_bad(&m, "foreign transitive closure");
        m.defs.get_mut(&sym("main")).unwrap().foreign.insert(ext);
        assert_eq!(verify_mir(&m), Ok(()));
    }
    #[test]
    fn prompt_generation_cannot_be_reused() {
        let l = prog(
            Signature::normal(vec![], U),
            vec![P, U, EV],
            vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(2),
                            state: None,
                        },
                    ),
                    inst(&[], Op::PopPrompt(V(0))),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(0),
                            outer_evidence: V(2),
                            state: None,
                        },
                    ),
                    inst(&[], Op::PopPrompt(V(0))),
                    unit(1),
                ],
                Term::Return(V(1)),
            )],
        );
        bad(&l, "generation already used");
    }
    #[test]
    fn masks_cancel_one_layer() {
        let label = Label {
            effect: sym("E"),
            args: vec![],
        };
        // A contraction outside a mask, and one on its own, are allowed.
        let l = prog(
            Signature::normal(vec![EV], U),
            vec![EV, EV, EV, EV, EV, U],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Reindex(V(0), label.clone(), vec![0], 0)),
                    inst(&[2], Op::Mask(V(1), label.clone())),
                    inst(&[3], Op::Mask(V(0), label.clone())),
                    inst(&[4], Op::Reindex(V(3), label.clone(), vec![0], 0)),
                    unit(5),
                ],
                Term::Return(V(5)),
            )],
        );
        ok(&l);
        // Joining mismatched Mask/Reindex evidence across CFG branches is still rejected.
        let l_bad_join = prog(
            Signature::normal(vec![EV, C], U),
            vec![EV, C, EV, EV, U],
            vec![
                block(&[0, 1], vec![], Term::Branch(V(1), edge(1, &[]), edge(2, &[]))),
                block(
                    &[],
                    vec![inst(&[2], Op::Reindex(V(0), label, vec![0], 0))],
                    Term::Jump(edge(3, &[2])),
                ),
                block(&[], vec![], Term::Jump(edge(3, &[0]))),
                block(&[3], vec![unit(4)], Term::Return(V(4))),
            ],
        );
        bad(&l_bad_join, "incompatible mask evidence at join");
    }
    #[test]
    fn mir_generic_effect_perform_instantiated_args_accepted() {
        let mut m = mir_base();
        let t_i64 = T(1);
        let t_var = T(2);
        let t_f64 = T(3);
        m.types.push(Ty::App(sym("Int"), vec![]));
        m.types.push(Ty::Var(Binder(0)));
        m.types.push(Ty::App(sym("Float"), vec![]));
        let eff_sym = sym("State");
        let put_sym = sym("put");
        let get_sym = sym("get");
        m.effects.insert(
            eff_sym.clone(),
            EffectDecl {
                ops: vec![
                    EffectOpDecl {
                        name: put_sym.clone(),
                        params: vec![t_var],
                        result: T(0),
                        multi: false,
                        abort: false,
                    },
                    EffectOpDecl {
                        name: get_sym.clone(),
                        params: vec![],
                        result: t_var,
                        multi: false,
                        abort: false,
                    },
                ],
            },
        );
        let lbl = Label {
            effect: eff_sym,
            args: vec![Arg::Type(t_i64)],
        };
        // expr 1: lit 42 : Int
        m.exprs.push(Expr {
            ty: t_i64,
            row: Row::default(),
            span: S,
            op: M::Lit(Literal::I64(42)),
        });
        // expr 2: Perform State[Int].get() : Int
        m.exprs.push(Expr {
            ty: t_i64,
            row: Row {
                labels: vec![lbl.clone()],
                tail: None,
            },
            span: S,
            op: M::Perform(lbl.clone(), get_sym, None, vec![]),
        });
        // expr 3: Perform State[Int].put(42) : ()
        m.exprs.push(Expr {
            ty: T(0),
            row: Row {
                labels: vec![lbl.clone()],
                tail: None,
            },
            span: S,
            op: M::Perform(lbl.clone(), put_sym.clone(), None, vec![E(1)]),
        });
        // expr 0: let _ = put(42); let _ = get(); () (references t_f64 via dummy lit so seen_t matches)
        m.exprs.push(Expr {
            ty: t_f64,
            row: Row::default(),
            span: S,
            op: M::Lit(Literal::F64(1.0f64.to_bits())),
        });
        m.exprs.push(Expr {
            ty: T(0),
            row: Row::default(),
            span: S,
            op: M::Lit(Literal::Unit),
        });
        m.exprs.push(Expr {
            ty: T(0),
            row: Row::default(),
            span: S,
            op: M::Let(Local(2), E(4), E(5)),
        });
        m.exprs.push(Expr {
            ty: T(0),
            row: Row {
                labels: vec![lbl.clone()],
                tail: None,
            },
            span: S,
            op: M::Let(Local(1), E(2), E(6)),
        });
        m.exprs[0] = Expr {
            ty: T(0),
            row: Row {
                labels: vec![lbl.clone()],
                tail: None,
            },
            span: S,
            op: M::Let(Local(0), E(3), E(7)),
        };
        assert_eq!(verify_mir(&m), Ok(()));
        // Wrong concrete result type on `put` (declared Unit, given Int) must still fail!
        m.exprs[3].ty = t_i64;
        mir_bad(&m, "result type mismatch");
    }
    #[test]
    fn fbip_box_rejected() {
        let er = Val::owned(Rep::Erased);
        let mut s = Signature::normal(vec![R], er);
        s.fbip = true;
        let l = prog(
            s,
            vec![R, er],
            vec![block(
                &[0],
                vec![inst(&[1], Op::Box(Layout(0), V(0)))],
                Term::Return(V(1)),
            )],
        );
        bad(&l, "@fbip(0) Box");
    }
    #[test]
    fn tailcall_suspend_rejected_at_emission_and_fbip() {
        let mut s = Signature::normal(vec![], U);
        s.status = Status::SUSPEND;
        let l = prog(
            s,
            vec![],
            vec![block(
                &[],
                vec![],
                Term::TailCall(Target::Prim(YIELD_UNIT), vec![]),
            )],
        );
        ok(&l);
        assert!(verify_lir_for_emission(&l).unwrap_err()[0].contains("E_NATIVE_UNSUPPORTED"));
        // Also rejected under @fbip(0) since YIELD_UNIT has no zero-allocation proof.
        let mut l_fbip = l;
        l_fbip.sigs[0].fbip = true;
        bad(&l_fbip, "zero-allocation summary");
    }
    #[test]
    fn heap_alignment_over_64_rejected_and_descriptor_offset() {
        let mut l = drop_prog();
        l.layouts[0].align = 128;
        l.layouts[0].size = 128;
        bad(&l, "invalid layout 0");
        assert_eq!(image_descriptor_id(Layout(0)), Some(BUILTIN_DESCRIPTOR_COUNT));
    }
    #[test]
    fn suspend_rejects_unpushed_prompt_and_tracks_copy_inputs() {
        let mut s = Signature::normal(vec![I], I);
        s.status = Status::SUSPEND;
        let mut l = prog(
            s,
            vec![I, U],
            vec![
                block(
                    &[0],
                    vec![],
                    Term::Invoke {
                        callee: Target::Prim(YIELD_UNIT),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: Some(Suspend {
                            edge: edge(3, &[]),
                            resume_at: B(1),
                            live_across: vec![V(0)],
                        }),
                    },
                ),
                block(&[1], vec![], Term::Return(V(0))),
                block(&[], vec![], Term::Propagate),
                block(&[], vec![], Term::Propagate),
            ],
        );
        ok(&l);
        // Omitting Copy scalar V(0) from live_across must fail!
        if let Term::Invoke {
            suspend: Some(sp), ..
        } = &mut fun(&mut l).blocks[0].end.0
        {
            sp.live_across.clear();
        }
        bad(&l, "incorrect suspend live_across");
        // Unpushed local Prompt live across suspension must fail!
        let mut s2 = Signature::normal(vec![], U);
        s2.status = Status::SUSPEND;
        let l2 = prog(
            s2,
            vec![P, EV, U, U],
            vec![
                block(
                    &[],
                    vec![
                        inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    ],
                    Term::Invoke {
                        callee: Target::Prim(YIELD_UNIT),
                        args: vec![],
                        ok: edge(1, &[]),
                        abort: edge(2, &[]),
                        suspend: Some(Suspend {
                            edge: edge(3, &[]),
                            resume_at: B(1),
                            live_across: vec![V(0), V(1)],
                        }),
                    },
                ),
                block(
                    &[2],
                    vec![
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(0),
                                handler: HandlerId(0),
                                outer_evidence: V(1),
                                state: None,
                            },
                        ),
                        inst(&[], Op::PopPrompt(V(0))),
                        unit(3),
                    ],
                    Term::Return(V(3)),
                ),
                block(&[], vec![], Term::Propagate),
                block(&[], vec![], Term::Propagate),
            ],
        );
        bad(&l2, "stack-bound prompt");
    }

    #[test]
    fn f3_evidence_escape_and_cycle_rejected() {
        let label = Label {
            effect: sym("E"),
            args: vec![],
        };
        // 1. Returning Evidence rejected
        let l_ret = prog(
            Signature::normal(vec![EV], EV),
            vec![EV],
            vec![block(&[0], vec![], Term::Return(V(0)))],
        );
        bad(&l_ret, "invalid signature");

        // 2. Storing Evidence in Heap or Pod layout rejected
        let mut l_heap = drop_prog();
        l_heap.layouts[0].fields[0] = EV;
        bad(&l_heap, "invalid layout 0");

        let mut l_pod = drop_prog();
        l_pod.layouts.push(LayoutDef {
            kind: LayoutKind::Pod,
            size: 8,
            align: 8,
            fields: vec![EV],
            offsets: vec![0],
            tag_slots: LayoutDef::every_slot([0], 1),
            allocation_class: 0,
        });
        bad(&l_pod, "invalid layout 2");

        // 3. Storing Evidence in HandlerDesc.state rejected
        let mut l_hst = drop_prog();
        l_hst.handlers[0].state = Some(EV);
        bad(&l_hst, "invalid handler state");

        // 4. TailCall passing a local Mask/Reindex frame rejected
        let mut l_tail = prog(
            Signature::normal(vec![EV], U),
            vec![EV, EV],
            vec![block(
                &[0],
                vec![inst(&[1], Op::Mask(V(0), label.clone()))],
                Term::TailCall(Target::Direct(sym("sink")), vec![V(1)]),
            )],
        );
        l_tail.funcs.insert(
            sym("sink"),
            Fun {
                sig: Sig(0),
                entry: B(0),
                vals: vec![EV, U],
                blocks: vec![block(&[0], vec![unit(1)], Term::Return(V(1)))],
            },
        );
        bad(&l_tail, "tail call cannot pass local stack evidence frame");

        // 5. Cyclic loop feeding local KtEvFrame back into itself rejected
        let l_cyc = prog(
            Signature::normal(vec![EV, C], U),
            vec![EV, C, EV, EV, EV, U],
            vec![
                block(&[0, 1], vec![], Term::Jump(edge(1, &[0]))),
                block(
                    &[2],
                    vec![
                        inst(&[3], Op::Mask(V(2), label.clone())),
                        inst(&[4], Op::Reindex(V(3), label.clone(), vec![0], 0)),
                    ],
                    Term::Branch(V(1), edge(1, &[4]), edge(2, &[])),
                ),
                block(&[], vec![unit(5)], Term::Return(V(5))),
            ],
        );
        bad(&l_cyc, "cyclic or overwritten live local evidence frame");

        // 6. @fbip(0) Mask/Reindex passes (stack-allocated KtEvFrame, 0 heap allocs)
        let mut s_fbip = Signature::normal(vec![EV], U);
        s_fbip.fbip = true;
        let l_fbip_ok = prog(
            s_fbip,
            vec![EV, EV, EV, U],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Mask(V(0), label.clone())),
                    inst(&[2], Op::Reindex(V(1), label, vec![0], 0)),
                    unit(3),
                ],
                Term::Return(V(3)),
            )],
        );
        ok(&l_fbip_ok);
    }

    #[test]
    fn f5_scoped_evidence_requires_active_scoped_prompt() {
        let skolem_lbl = Label {
            effect: sym("ScopedE"),
            args: vec![],
        };
        // Mask on a scoped label WITHOUT active scoped prompt must fail.
        let mut l_no_prompt = prog(
            Signature::normal(vec![EV], U),
            vec![EV, EV, U],
            vec![block(
                &[0],
                vec![inst(&[1], Op::Mask(V(0), skolem_lbl.clone())), unit(2)],
                Term::Return(V(2)),
            )],
        );
        l_no_prompt.handlers.push(HandlerDesc {
            label: skolem_lbl.clone(),
            scoped_instance: true,
            clauses: vec![],
            state: None,
        });
        bad(&l_no_prompt, "lacks active scoped prompt");

        // Mask + Reindex on a scoped label WHILE its scoped prompt is active succeeds!
        let mut l_ok = prog(
            Signature::normal(vec![], U),
            vec![P, EV, EV, EV, U],
            vec![block(
                &[],
                vec![
                    inst(&[0], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[1], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(0),
                            handler: HandlerId(1),
                            outer_evidence: V(1),
                            state: None,
                        },
                    ),
                    inst(&[2], Op::Mask(V(1), skolem_lbl.clone())),
                    inst(&[3], Op::Reindex(V(2), skolem_lbl.clone(), vec![0], 0)),
                    inst(&[], Op::PopPrompt(V(0))),
                    unit(4),
                ],
                Term::Return(V(4)),
            )],
        );
        l_ok.handlers.push(HandlerDesc {
            label: skolem_lbl,
            scoped_instance: true,
            clauses: vec![],
            state: None,
        });
        ok(&l_ok);
    }

    #[test]
    fn f6_handler_clause_abi_verified_for_emission() {
        let mk_handler_lir = |state: Option<Val>, clause_sig: Signature, clause_fun: Fun| -> Lir {
            let mut l = prog(
                Signature::normal(vec![], U),
                vec![U],
                vec![block(&[], vec![unit(0)], Term::Return(V(0)))],
            );
            l.sigs.push(clause_sig);
            l.funcs.insert(sym("clause"), clause_fun);
            l.handlers[0].state = state;
            l.handlers[0].clauses = vec![sym("clause")];
            l
        };

        // 1. Valid stateless clause (EV, I) -> I
        let l_stateless_ok = mk_handler_lir(
            None,
            Signature::normal(vec![EV, I], I),
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![EV, I],
                blocks: vec![block(&[0, 1], vec![], Term::Return(V(1)))],
            },
        );
        assert_eq!(verify_lir_for_emission(&l_stateless_ok), Ok(()));

        // 2. Invalid: clause missing leading Evidence param
        let l_no_ev = mk_handler_lir(
            None,
            Signature::normal(vec![I], I),
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![I],
                blocks: vec![block(&[0], vec![], Term::Return(V(0)))],
            },
        );
        let e = verify_lir_for_emission(&l_no_ev).unwrap_err();
        assert!(e.iter().any(|s| s.contains("Evidence as param 0")), "{e:?}");

        // 3. Invalid: stateful handler clause missing matching state param at index 1
        let l_missing_state = mk_handler_lir(
            Some(R),
            Signature::normal(vec![EV, I], I),
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![EV, I],
                blocks: vec![block(&[0, 1], vec![], Term::Return(V(1)))],
            },
        );
        let e = verify_lir_for_emission(&l_missing_state).unwrap_err();
        assert!(e.iter().any(|s| s.contains("does not match handler state")), "{e:?}");

        // 4. Valid stateful clause taking Borrowed Ref(0) state: (EV, BR, I) -> I
        let l_borrowed_st = mk_handler_lir(
            Some(R),
            Signature::normal(vec![EV, BR, I], I),
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![EV, BR, I],
                blocks: vec![block(&[0, 1, 2], vec![], Term::Return(V(2)))],
            },
        );
        assert_eq!(verify_lir_for_emission(&l_borrowed_st), Ok(()));

        // 5. Invalid: clause requiring unique_params
        let mut s_uniq = Signature::normal(vec![EV, R], U);
        s_uniq.unique_params.insert(1);
        let l_uniq = mk_handler_lir(
            Some(R),
            s_uniq,
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![EV, R, U],
                blocks: vec![block(
                    &[0, 1],
                    vec![inst(&[], Op::Drop(V(1))), unit(2)],
                    Term::Return(V(2)),
                )],
            },
        );
        let e = verify_lir_for_emission(&l_uniq).unwrap_err();
        assert!(e.iter().any(|s| s.contains("unique_params")), "{e:?}");

        // 6. Invalid: clause taking a non-marshalable (evidence) argument
        let l_ev_arg = mk_handler_lir(
            None,
            Signature::normal(vec![EV, I, EV], U),
            Fun {
                sig: Sig(1),
                entry: B(0),
                vals: vec![EV, I, EV, U],
                blocks: vec![block(&[0, 1, 2], vec![unit(3)], Term::Return(V(3)))],
            },
        );
        let e = verify_lir_for_emission(&l_ev_arg).unwrap_err();
        assert!(e.iter().any(|s| s.contains("not KtValue-marshalable")), "{e:?}");
    }

    #[test]
    fn f7_fbip_push_prompt_pod_dual_state_rejected() {
        let dual_v = Val::copy(Rep::Pod(Layout(1)));
        // 1. @fbip(0) PushPrompt with Dual state MUST be rejected (boxes onto heap)
        let mut s_dual = Signature::normal(vec![dual_v], U);
        s_dual.fbip = true;
        let mut l_dual = prog(
            s_dual,
            vec![dual_v, P, EV, U],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(1),
                            handler: HandlerId(0),
                            outer_evidence: V(2),
                            state: Some(V(0)),
                        },
                    ),
                    inst(&[], Op::PopPrompt(V(1))),
                    unit(3),
                ],
                Term::Return(V(3)),
            )],
        );
        l_dual.handlers[0].state = Some(dual_v);
        bad(&l_dual, "PushPrompt boxes POD/Dual state");

        // 2. @fbip(0) PushPrompt with Pod state MUST be rejected
        let pod_v = Val::copy(Rep::Pod(Layout(2)));
        let mut s_pod = Signature::normal(vec![pod_v], U);
        s_pod.fbip = true;
        let mut l_pod = prog(
            s_pod,
            vec![pod_v, P, EV, U],
            vec![block(
                &[0],
                vec![
                    inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                    inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                    inst(
                        &[],
                        Op::PushPrompt {
                            prompt: V(1),
                            handler: HandlerId(0),
                            outer_evidence: V(2),
                            state: Some(V(0)),
                        },
                    ),
                    inst(&[], Op::PopPrompt(V(1))),
                    unit(3),
                ],
                Term::Return(V(3)),
            )],
        );
        l_pod.layouts.push(LayoutDef {
            kind: LayoutKind::Pod,
            size: 8,
            align: 8,
            fields: vec![I],
            offsets: vec![0],
            tag_slots: LayoutDef::every_slot([0], 1),
            allocation_class: 0,
        });
        l_pod.handlers[0].state = Some(pod_v);
        bad(&l_pod, "PushPrompt boxes POD/Dual state");

        // 3. @fbip(0) PushPrompt with Unit / I64 / F64 / Ref non-allocating KtValue state PASSES!
        for st_val in [U, I, F, R] {
            let mut s_ok = Signature::normal(vec![st_val], U);
            s_ok.fbip = true;
            let mut l_ok = prog(
                s_ok,
                vec![st_val, P, EV, U],
                vec![block(
                    &[0],
                    vec![
                        inst(&[1], Op::Call(Target::Prim(NEW_PROMPT), vec![])),
                        inst(&[2], Op::Call(Target::Prim(ROOT_EVIDENCE), vec![])),
                        inst(
                            &[],
                            Op::PushPrompt {
                                prompt: V(1),
                                handler: HandlerId(0),
                                outer_evidence: V(2),
                                state: Some(V(0)),
                            },
                        ),
                        inst(&[], Op::PopPrompt(V(1))),
                        unit(3),
                    ],
                    Term::Return(V(3)),
                )],
            );
            l_ok.handlers[0].state = Some(st_val);
            ok(&l_ok);
        }
    }

    #[test]
    fn f9_pod_dual_singleton_tag_enforced() {
        // Dual with >1 tags rejected
        let mut l_dual = drop_prog();
        l_dual.layouts[1].tag_slots = LayoutDef::every_slot([0, 1], l_dual.layouts[1].fields.len());
        bad(&l_dual, "invalid layout 1");

        // Pod with >1 tags rejected
        let mut l_pod = drop_prog();
        l_pod.layouts.push(LayoutDef {
            kind: LayoutKind::Pod,
            size: 8,
            align: 8,
            fields: vec![I],
            offsets: vec![0],
            tag_slots: LayoutDef::every_slot([0, 1], 1),
            allocation_class: 0,
        });
        bad(&l_pod, "invalid layout 2");

        // Pod with single non-zero tag accepted
        l_pod.layouts[2].tag_slots = LayoutDef::every_slot([7], l_pod.layouts[2].fields.len());
        ok(&l_pod);
    }

    #[test]
    fn f10_boxed_pod_u32_size_overflow_rejected() {
        // Pod size fits in u32 (u32::MAX - 7, align 8), but KtBox_N = 16 + (u32::MAX - 7) overflows u32!
        let mut l_ovf8 = drop_prog();
        l_ovf8.layouts.push(LayoutDef {
            kind: LayoutKind::Pod,
            size: u32::MAX - 7,
            align: 8,
            fields: vec![],
            offsets: vec![],
            tag_slots: LayoutDef::every_slot([0], 0),
            allocation_class: 0,
        });
        bad(&l_ovf8, "invalid layout 2");

        // Pod align 32, size = u32::MAX - 31: header(16) + pad(16) + payload overflows u32!
        let mut l_ovf32 = drop_prog();
        l_ovf32.layouts.push(LayoutDef {
            kind: LayoutKind::Pod,
            size: u32::MAX - 31,
            align: 32,
            fields: vec![],
            offsets: vec![],
            tag_slots: LayoutDef::every_slot([0], 0),
            allocation_class: 0,
        });
        bad(&l_ovf32, "invalid layout 2");
    }

    #[test]
    fn the_float_parser_counts_as_allocating() {
        // Text of 128 bytes or more is copied to the heap before it is
        // parsed, so an `@fbip(0)` function cannot call the parser.
        assert!(rt_op_spec(RtOp::ParseFloat).is_some_and(|s| s.may_allocate));
    }
}
