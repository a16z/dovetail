use super::*;
use dovetail_protocol::native::NativeDraws;
use dovetail_tables::profile::LaneProfile;
use dovetail_types::MlDsa44;

// A zero terminal triple fixes the claim independently of the dot products.
// Every task still has to expand all its keys, even at zero weight.
fn with_keys(test: impl FnOnce(NativeRoundOutput, RecordKeys<'_>)) {
    let public: Vec<_> = (0..100_u8)
        .map(|tag| vec![tag; MlDsa44::SET.params().public_key_bytes()])
        .collect();
    let rows: Vec<_> = public.iter().map(Vec::as_slice).cycle().take(256).collect();
    let lane = LaneProfile::new(MlDsa44::SET, rows.len()).expect("lane");
    let keys = RecordKeys::for_verifier(lane, &rows).expect("keys");
    assert_eq!(keys.bytes().len(), 100);
    let native = NativeRoundOutput {
        draws: NativeDraws {
            rho_tail: vec![Ext6::ZERO; 6],
            lambda: vec![Ext6::ONE; MlDsa44::LIVE_ROW_CELLS],
        },
        r_top: Ext6::ZERO,
        r_tail: vec![Ext6::ZERO; 6],
        r_low: vec![Ext6::ZERO; MlDsa44::CELL_VARIABLES],
        record_weights: dovetail_protocol::native::wide_record_weights(
            Ext6::ZERO,
            &[Ext6::ZERO; 6],
        ),
        terminal: [Ext6::ZERO; 3],
        pair: [Ext6::ZERO; 2],
        target: Ext6::ZERO,
        last_claim: Ext6::ZERO,
        diagnostics: (),
    };
    test(native, keys);
}

#[test]
fn key_pass_reports_its_first_refused_task_in_key_order() {
    with_keys(|v_out, keys| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                // A refused task stops the tasks after it and none before it,
                // and the pass reports the refusal of the first in key order.
                {
                    let refused = vec![&[][..]; keys.bytes().len()];
                    let pass = KeyPass::<MlDsa44>::new();
                    let tables = pass
                        .reduction
                        .prepare(true, || {
                            prepare::<MlDsa44>(&v_out, &refused, keys.records())
                        })
                        .expect("tables");
                    assert_eq!(tables.sums.len(), 4);
                    assert!(!pass.reduction.run_task(tables, 1, evaluate));
                    assert!(!pass.reduction.run_task(tables, 3, evaluate));
                    assert!(tables.sums[3].get().is_none());
                    assert!(!pass.reduction.run_task(tables, 0, evaluate));
                    assert_eq!(tables.sums[0].get(), Some(&Err(true)));
                    assert_eq!(pass.finish(), Err(true));
                }

                // Two tasks that refuse with different kinds, the others
                // accepted: the pass reports the kind of the first in key order,
                // whichever kind that is.
                for (first, later) in [(false, true), (true, false)] {
                    let pass = KeyPass::<MlDsa44>::new();
                    let tables = pass
                        .reduction
                        .prepare(true, || {
                            prepare::<MlDsa44>(&v_out, keys.bytes(), keys.records())
                        })
                        .expect("tables");
                    assert!(pass.reduction.run_task(tables, 1, evaluate));
                    assert!(pass.reduction.run_task(tables, 3, evaluate));
                    tables.sums[2].set(Err(later)).expect("empty place");
                    tables.sums[0].set(Err(first)).expect("empty place");
                    assert_eq!(pass.finish(), Err(first));
                }
            });

        // In key order on one thread the pass has one place: the sum over
        // all its tasks, or the refusal of the first refused task.
        let pass = KeyPass::<MlDsa44>::new();
        pass.reduction.run_in_order(
            || prepare::<MlDsa44>(&v_out, keys.bytes(), keys.records()),
            evaluate,
        );
        let tables = pass
            .reduction
            .tables
            .get()
            .and_then(|built| built.as_ref().ok())
            .expect("tables");
        assert_eq!(tables.sums.len(), 1);
        assert!(matches!(tables.sums[0].get(), Some(Ok(_))));
        assert_eq!(pass.finish(), Ok(()));
        let refused = vec![&[][..]; keys.bytes().len()];
        let pass = KeyPass::<MlDsa44>::new();
        pass.reduction.run_in_order(
            || prepare::<MlDsa44>(&v_out, &refused, keys.records()),
            evaluate,
        );
        assert_eq!(pass.finish(), Err(true));
    });
}

#[test]
fn key_pass_stops_at_its_cancel_flag_and_does_not_accept_once_cancelled() {
    with_keys(|v_out, keys| {
        let no_span = tracing::Span::none();

        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                // Control: a pass that is started and left alone fills the place
                // of every task and accepts.
                let pass = KeyPass::<MlDsa44>::new();
                rayon::in_place_scope(|scope| pass.spawn(scope, &no_span, &v_out, &keys));
                let tables = pass
                    .reduction
                    .tables
                    .get()
                    .and_then(|built| built.as_ref().ok())
                    .expect("tables");
                assert_eq!(tables.sums.len(), 4);
                assert!(tables.sums.iter().all(|sums| sums.get().is_some()));
                assert_eq!(pass.finish(), Ok(()));
                // Cancelled after its last task: the same pass, with every place
                // filled, does not accept.
                pass.cancel();
                assert_eq!(pass.finish(), Err(false));

                // Cancelled before its start: no table is built, no acceptance.
                let pass = KeyPass::<MlDsa44>::new();
                pass.cancel();
                rayon::in_place_scope(|scope| pass.spawn(scope, &no_span, &v_out, &keys));
                assert!(pass.reduction.tables.get().is_none());
                assert_eq!(pass.finish(), Err(false));

                // Cancelled between the tables and the tasks: every task returns
                // without work.
                let pass = KeyPass::<MlDsa44>::new();
                let tables = pass
                    .reduction
                    .prepare(true, || {
                        prepare::<MlDsa44>(&v_out, keys.bytes(), keys.records())
                    })
                    .expect("tables");
                pass.cancel();
                rayon::in_place_scope(|scope| {
                    let pass = &pass;
                    for task in 0..tables.sums.len() {
                        scope.spawn(move |_| {
                            pass.reduction.run_task(tables, task, evaluate);
                        });
                    }
                });
                assert!(tables.sums.iter().all(|sums| sums.get().is_none()));
                assert_eq!(pass.finish(), Err(false));

                // Cancelled after the first task: the later tasks leave nothing.
                let pass = KeyPass::<MlDsa44>::new();
                let tables = pass
                    .reduction
                    .prepare(true, || {
                        prepare::<MlDsa44>(&v_out, keys.bytes(), keys.records())
                    })
                    .expect("tables");
                assert!(pass.reduction.run_task(tables, 0, evaluate));
                pass.cancel();
                for task in 1..tables.sums.len() {
                    assert!(!pass.reduction.run_task(tables, task, evaluate));
                }
                assert!(tables.sums[0].get().is_some());
                assert!(tables.sums[1..].iter().all(|sums| sums.get().is_none()));
                assert_eq!(pass.finish(), Err(false));
            });

        // In key order on one thread a cancelled pass leaves nothing.
        let pass = KeyPass::<MlDsa44>::new();
        pass.cancel();
        pass.reduction.run_in_order(
            || prepare::<MlDsa44>(&v_out, keys.bytes(), keys.records()),
            evaluate,
        );
        let tables = pass
            .reduction
            .tables
            .get()
            .and_then(|built| built.as_ref().ok())
            .expect("tables");
        assert!(tables.sums[0].get().is_none());
        assert_eq!(pass.finish(), Err(false));
    });
}
