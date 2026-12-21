use super::*;
use crate::prover::support;

/// The four fixture rows repeated to one 256-record batch.
fn fixture_rows() -> Vec<(RowPublic, RowWitness)> {
    let fixture = support::Fixture::native();
    (0..256).map(|i| fixture.rows[i % 4].clone()).collect()
}

/// The row check is the only validation of a public row on the path the
/// prover takes. Records 3 and 7 carry different invalid public rows; the
/// batch refuses with the statement error of record 3 on every pool size.
#[test]
fn from_rows_refuses_invalid_public_rows_with_the_first_rows_error() {
    let rows = fixture_rows();
    let mut bad_challenge = rows[3].0.clone();
    bad_challenge.c[0] = 2;
    let mut bad_high = rows[7].0.clone();
    bad_high.w1_prime.clear();
    let first = bad_challenge.validate().unwrap_err();
    assert_ne!(bad_high.validate().unwrap_err(), first);
    let mut references: Vec<_> = rows.iter().map(|(p, w)| (p, w)).collect();
    references[3].0 = &bad_challenge;
    references[7].0 = &bad_high;
    let profile = LaneProfile::new(ParameterSet::MlDsa44, rows.len()).unwrap();
    let check = || {
        assert_eq!(
            Batch::from_rows(profile, &references).unwrap_err(),
            BatchError::Public(PublicError::Statement(first))
        );
    };
    #[cfg(feature = "parallel")]
    for workers in [1, 2, 32] {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(check);
    }
    #[cfg(not(feature = "parallel"))]
    check();
}

/// A builder whose 256 rows were written from the fixture, with the
/// witness of each listed record replaced, and the verdicts of the writes.
fn written(replaced: &[(usize, &RowWitness)]) -> (BatchBuilder, Vec<RowCheck>) {
    let rows = fixture_rows();
    let profile = LaneProfile::new(ParameterSet::MlDsa44, rows.len()).unwrap();
    let mut builder = BatchBuilder::new(profile);
    let checks = builder
        .rows()
        .into_iter()
        .zip(&rows)
        .enumerate()
        .map(|(record, (target, (public, witness)))| {
            let witness = replaced
                .iter()
                .find(|(index, _)| *index == record)
                .map_or(witness, |&(_, witness)| witness);
            target.write(public, witness)
        })
        .collect();
    (builder, checks)
}

/// Two witnesses that fail different windows of the row check.
fn failing_witnesses() -> [(RowWitness, Column); 2] {
    let witness = fixture_rows().swap_remove(0).1;
    let mut wide = witness.clone();
    wide.z[0][0] = i32::MAX;
    let mut hint = witness;
    hint.hints[0][0] = 2;
    [(wide, Column::Z), (hint, Column::Delta)]
}

#[test]
fn finish_reports_the_failed_row_of_the_lowest_record() {
    // Pins: of two failed row verdicts, the one of the lower record index wins.
    let [(wide, z), (hint, delta)] = failing_witnesses();
    let public = || Err(PublicError::Shape);
    for (third, seventh, expected) in [(&wide, &hint, z), (&hint, &wide, delta)] {
        let (builder, checks) = written(&[(7, seventh), (3, third)]);
        assert_eq!(
            builder.finish(checks, public).unwrap_err(),
            BatchError::Window(expected)
        );
    }
}

#[test]
fn finish_reports_the_verdict_count_then_a_failed_row_then_the_public_tables() {
    // Pins: verdict count, then the first failed row verdict, then the public tables.
    let [(wide, wide_column), _] = failing_witnesses();
    let public = || Err(PublicError::Shape);
    let (builder, mut checks) = written(&[(3, &wide)]);
    checks.pop();
    assert_eq!(
        builder.finish(checks, public).unwrap_err(),
        BatchError::Shape
    );
    let (builder, checks) = written(&[(3, &wide)]);
    assert_eq!(
        builder.finish(checks, public).unwrap_err(),
        BatchError::Window(wide_column)
    );
    let (builder, checks) = written(&[]);
    assert_eq!(
        builder.finish(checks, public).unwrap_err(),
        BatchError::Public(PublicError::Shape)
    );
}

/// Constants of the tuple relation, as integers: `q`, `gamma2`, the
/// number of high parts and omega.
fn constants() -> [i64; 4] {
    let p = ParameterSet::MlDsa44.params();
    [
        i64::from(dovetail_mldsa::params::Q),
        i64::from(p.gamma2()),
        i64::from(p.high_bits_modulus()),
        i64::from(p.omega()),
    ]
}

/// The written cells of one record against the statements of the tuple
/// relation, read from the row and not from the recipe: the ranges of
/// `L`, `s`, `delta` and `e`, `delta^2 = h`, the wrap only at the two
/// ends of the high parts, the lift congruent to the coefficient modulo
/// `q`, and the slack as omega minus the hint count.
fn assert_tuple_relation(batch: &Batch, record: usize, public: &RowPublic, witness: &RowWitness) {
    let [q, gamma2, high_parts, omega] = constants();
    let cells = batch.layout().row_cells();
    let start = record * cells;
    let column = |column: Column| -> Vec<i64> {
        batch
            .cells(column)
            .values()
            .skip(start)
            .take(cells)
            .collect()
    };
    let word = |column: &[i32]| -> Vec<i64> {
        let block = &column[start..start + cells];
        block.iter().copied().map(i64::from).collect()
    };
    let flat = |polys: &[[i32; RING]]| -> Vec<i64> {
        polys.iter().flatten().copied().map(i64::from).collect()
    };
    let [response, low] = batch.words();
    assert_eq!(word(response), flat(&witness.z));
    let (w, hints, high) = (
        flat(&witness.w_approx),
        flat(&witness.hints),
        flat(&public.w1_prime),
    );
    let recovered = batch.w1_prime()[start..start + cells].iter();
    assert!(recovered.copied().map(i64::from).eq(high.iter().copied()));
    let low = word(low);
    let [sign, step, wrap] = [Column::S, Column::Delta, Column::E].map(column);
    for cell in 0..cells {
        let (l, s, delta, e, w1) = (low[cell], sign[cell], step[cell], wrap[cell], high[cell]);
        assert!((0..gamma2).contains(&l), "L at {cell}");
        assert!(s == 0 || s == 1, "s at {cell}");
        assert!(delta == 0 || delta == 2 * s - 1, "delta at {cell}");
        assert_eq!(delta * delta, hints[cell], "hint at {cell}");
        assert!(e == 0 || e == 1 || e == delta, "e at {cell}");
        assert!(e != 1 || w1 == 0, "upper wrap at {cell}");
        assert!(e != -1 || w1 == high_parts - 1, "lower wrap at {cell}");
        let lift = 2 * gamma2 * (w1 - delta) + gamma2 * s + l - e + 1 - gamma2;
        assert_eq!((lift - w[cell]).rem_euclid(q), 0, "lift at {cell}");
    }
    assert_eq!(
        batch.column(Column::Slack)[record],
        omega - hints.iter().sum::<i64>()
    );
}

#[test]
fn written_cells_satisfy_the_tuple_relation_on_every_fixture_coefficient() {
    let rows = fixture_rows();
    let references: Vec<_> = rows.iter().map(|(p, w)| (p, w)).collect();
    let profile = LaneProfile::new(ParameterSet::MlDsa44, rows.len()).unwrap();
    let batch = Batch::from_rows(profile, &references).unwrap();
    let layout = batch.layout();
    let [response, low] = batch.words();
    assert_eq!(response.len(), layout.column_cells(Column::Z));
    assert_eq!(low.len(), layout.column_cells(Column::L));
    for column in LENT {
        assert_eq!(batch.cells(column).len(), layout.column_cells(column));
    }
    assert_eq!(batch.columns(), LENT.map(|column| batch.cells(column)));
    for (record, (public, witness)) in rows.iter().enumerate() {
        assert_tuple_relation(&batch, record, public, witness);
    }
    let challenge = rows.iter().flat_map(|(p, _)| p.c.iter().copied());
    let held = batch.challenge().iter().map(|&cell| i32::from(cell));
    assert!(held.eq(challenge));
    assert_eq!(batch.challenge().len(), rows.len() * RING);
    for (column, table) in [Column::SamplerA, Column::SamplerB]
        .into_iter()
        .zip(batch.sampler())
    {
        assert_eq!(table.len(), layout.column_cells(column));
        assert!(table.iter().all(|&v| v == 0));
        assert_eq!(batch.cells(column), SignedCells::Short(table));
    }
    let [sign, step, wrap, high] = batch.tuple();
    assert!(std::ptr::eq(high, batch.w1_prime()));
    let narrow = |column: Column| match batch.cells(column) {
        SignedCells::Narrow(cells) => cells,
        SignedCells::Wide(_) | SignedCells::Short(_) => {
            panic!("{} is not held in cells of one byte", column.name())
        }
    };
    assert!(std::ptr::eq(sign, narrow(Column::S)));
    assert!(std::ptr::eq(step, narrow(Column::Delta)));
    assert!(std::ptr::eq(wrap, narrow(Column::E)));
    assert!(matches!(batch.cells(Column::Slack), SignedCells::Wide(_)));
    let quotient = batch.quotient_witness();
    assert!(std::ptr::eq(quotient.response, response));
    assert!(std::ptr::eq(quotient.low, low));
    assert!(std::ptr::eq(quotient.sign, sign));
    assert!(std::ptr::eq(quotient.step, step));
    assert!(std::ptr::eq(quotient.wrap, wrap));
    assert!(std::ptr::eq(quotient.high, batch.w1_prime()));
    assert!(std::ptr::eq(quotient.challenge, batch.challenge()));
    let original = quotient.challenge.as_ptr();
    let (challenge, release) = batch.into_quotient_challenge();
    release();
    assert_eq!(challenge.as_ptr(), original);
    assert!(challenge
        .iter()
        .copied()
        .map(i32::from)
        .eq(rows.iter().flat_map(|(p, _)| p.c.iter().copied())));
}

/// The shared tables of `s`, `delta` and `e` are the memory that every
/// reader of these columns is lent, and hold, cell by cell, the sign,
/// the step and the wrap that the tuple recipe gives each coefficient
/// of the fixture, computed here apart from the batch. Any other list
/// of columns has no shared tables.
#[test]
fn shared_tables_of_the_tuple_are_what_every_reader_is_lent() {
    let rows = fixture_rows();
    let references: Vec<_> = rows.iter().map(|(p, w)| (p, w)).collect();
    let profile = LaneProfile::new(ParameterSet::MlDsa44, rows.len()).unwrap();
    let batch = Batch::from_rows(profile, &references).unwrap();
    let columns = [Column::S, Column::Delta, Column::E];
    let shared = batch.shared_cells(&columns).unwrap();
    assert_eq!(Arc::strong_count(shared), 1);
    assert_eq!(shared.len(), columns.len());
    let mut separate: [Vec<i64>; TUPLE_COLUMNS] = std::array::from_fn(|_| Vec::new());
    for (_, witness) in &rows {
        let coefficients = witness.w_approx.iter().flatten();
        for (&w, &hint) in coefficients.zip(witness.hints.iter().flatten()) {
            let tuple = dovetail_mldsa::hint_tuple::hint_tuple(w, hint)
                .ok()
                .unwrap();
            let cells = [tuple.sign, tuple.step, tuple.wrap];
            for (column, cell) in separate.iter_mut().zip(cells) {
                column.push(i64::from(cell));
            }
        }
    }
    let [sign, step, wrap, _] = batch.tuple();
    let quotient = batch.quotient_witness();
    let lent = [sign, step, wrap];
    let read = [quotient.sign, quotient.step, quotient.wrap];
    for (slot, column) in columns.into_iter().enumerate() {
        let table = shared[slot].as_slice();
        assert_eq!(table.len(), batch.layout().column_cells(column));
        assert!(std::ptr::eq(table, lent[slot]));
        assert!(std::ptr::eq(table, read[slot]));
        assert_eq!(batch.cells(column), SignedCells::Narrow(table));
        let wide = table.iter().map(|&cell| i64::from(cell));
        assert!(wide.eq(separate[slot].iter().copied()), "{column:?}");
    }
    let others: [&[Column]; 5] = [
        &[],
        &[Column::S, Column::Delta],
        &[Column::Delta, Column::S, Column::E],
        &[Column::S, Column::Delta, Column::E, Column::Slack],
        &[Column::SamplerA],
    ];
    for other in others {
        assert!(batch.shared_cells(other).is_none());
    }
}

/// A rejection cell of `s`, `delta` or `e` written while another holder
/// of the shared tables lives changes the batch's cell and leaves that
/// holder the tables of before; with the batch as the only holder the
/// cell is written in place.
#[cfg(feature = "test-hooks")]
#[test]
fn a_rejection_cell_of_the_tuple_leaves_tables_shared_before_it_unchanged() {
    let rows = fixture_rows();
    let references: Vec<_> = rows.iter().map(|(p, w)| (p, w)).collect();
    let profile = LaneProfile::new(ParameterSet::MlDsa44, rows.len()).unwrap();
    let mut batch = Batch::from_rows(profile, &references).unwrap();
    let columns = [Column::S, Column::Delta, Column::E];
    let held = Arc::clone(batch.shared_cells(&columns).unwrap());
    let before: Vec<Vec<i8>> = (*held).clone();
    let honest = held[1][5];
    dovetail_proof::rejection::with_cheating(|| {
        batch.rejection_cell(Column::Delta, 5, i64::from(honest) + 2);
    });
    assert_eq!(*held, before);
    assert_eq!(batch.tuple()[1][5], honest + 2);
    assert!(!Arc::ptr_eq(&held, batch.shared_cells(&columns).unwrap()));
    assert_eq!(Arc::strong_count(&held), 1);
    drop(held);
    let place = batch.tuple()[0].as_ptr();
    let sign = batch.tuple()[0][0];
    dovetail_proof::rejection::with_cheating(|| {
        batch.rejection_cell(Column::S, 0, i64::from(1 - sign));
    });
    assert_eq!(batch.tuple()[0].as_ptr(), place);
    assert_eq!(batch.tuple()[0][0], 1 - sign);
}

/// A record whose commitment is 1 at every coefficient, without hints:
/// the tuple of every cell is `(L, s, delta, e) = (0, 1, 0, 0)` with the
/// high part 0. The response, the challenge and the key are the fixture's.
fn plain_row() -> (RowPublic, RowWitness) {
    let (mut public, mut witness) = fixture_rows().swap_remove(0);
    for poly in &mut witness.w_approx {
        poly.fill(1);
    }
    for poly in witness.hints.iter_mut().chain(&mut public.w1_prime) {
        poly.fill(0);
    }
    (public, witness)
}

/// The verdict and the cells `[L, s, delta, e]` and the slack of one row
/// written into tables of its own.
fn write_one(
    public: &RowPublic,
    witness: &RowWitness,
) -> (Result<(), BatchError>, [Vec<i64>; 4], i64) {
    let (verdict, [slack], [_, low], tuple, ..) = write_tables(|row| row.write(public, witness));
    let wide = |column: Vec<i8>| column.into_iter().map(i64::from).collect::<Vec<_>>();
    let [sign, step, wrap] = tuple.map(wide);
    let low = low.into_iter().map(i64::from).collect();
    (verdict, [low, sign, step, wrap], slack[0])
}

/// What one write leaves: its verdict, the slack, then the response and
/// the shifted low part, then `s`, `delta` and `e`, then the challenge
/// and the recovered high part.
type Written = (
    Result<(), BatchError>,
    [Vec<i64>; WIDE_COLUMNS],
    [Vec<i32>; WORD_COLUMNS],
    [Vec<i8>; TUPLE_COLUMNS],
    Vec<i8>,
    Vec<i8>,
);

/// One change of a row before it is written.
type Change<'a> = &'a dyn Fn(&mut RowPublic, &mut RowWitness);

/// The verdict of one write into tables of one record of their own, with
/// every witness column and the two working tables as the write left
/// them.
fn write_tables(write: impl FnOnce(BatchRow<'_>) -> RowCheck) -> Written {
    let layout = BatchLayout::new(LaneProfile::new(ParameterSet::MlDsa44, 256).unwrap());
    let cells = layout.row_cells();
    let wide = [Column::Slack];
    let mut columns = wide.map(|column| vec![0_i64; layout.record_cells(column)]);
    let mut words = [(); WORD_COLUMNS].map(|()| vec![0_i32; cells]);
    let mut tuple = [(); TUPLE_COLUMNS].map(|()| vec![0_i8; cells]);
    let mut challenge = vec![0_i8; RING];
    let mut w1_prime = vec![0_i8; cells];
    let row = BatchRow {
        set: layout.profile().parameter_set(),
        columns: columns.each_mut().map(std::vec::Vec::as_mut_slice),
        words: words.each_mut().map(std::vec::Vec::as_mut_slice),
        tuple: tuple.each_mut().map(std::vec::Vec::as_mut_slice),
        challenge: &mut challenge,
        w1_prime: &mut w1_prime,
    };
    let RowCheck(verdict) = write(row);
    (verdict, columns, words, tuple, challenge, w1_prime)
}

// Derived witness tables are irrelevant even on writes that fail partway.
fn write_without_derived(public: &RowPublic, mut witness: RowWitness) -> Written {
    witness.v.clear();
    witness.r0.clear();
    witness.r1.clear();
    witness.e.clear();
    witness.s.clear();
    witness.u.clear();
    write_tables(|row| row.write(public, &witness))
}

#[test]
fn raw_writer_uses_only_source_tables_for_verdict_and_cells() {
    let (public, witness) = plain_row();
    let changes: [Change<'_>; 8] = [
        &|_, _| (),
        &|_, w| w.z[3][RING - 1] = i32::MAX,
        &|_, w| w.hints[1][7] = 2,
        &|_, w| w.w_approx[2][9] = -1,
        &|p, _| p.w1_prime[0][0] = 1,
        &|_, w| w.hints.iter_mut().for_each(|poly| poly.fill(1)),
        &|_, w| w.z.truncate(3),
        &|p, _| p.c[0] = 2,
    ];
    let mut verdicts = Vec::new();
    for change in changes {
        let (mut public, mut witness) = (public.clone(), witness.clone());
        change(&mut public, &mut witness);
        let full = write_tables(|row| row.write(&public, &witness));
        let lean = write_without_derived(&public, witness);
        assert_eq!(lean, full);
        verdicts.push(full.0);
    }
    // The verdict of each change above, in its order.
    let mut bad_challenge = public.clone();
    bad_challenge.c[0] = 2;
    let statement = bad_challenge.validate().unwrap_err();
    let expected = [
        Ok(()),
        Err(BatchError::Window(Column::Z)),
        Err(BatchError::Window(Column::Delta)),
        Err(BatchError::Window(Column::L)),
        Err(BatchError::HighPart),
        Err(BatchError::HintWeight),
        Err(BatchError::Shape),
        Err(BatchError::Public(PublicError::Statement(statement))),
    ];
    assert_eq!(verdicts, expected);
    // The fixture row itself, with its own commitment and hints.
    let (public, witness) = fixture_rows().swap_remove(1);
    let full = write_tables(|row| row.write(&public, &witness));
    assert_eq!(full.0, Ok(()));
    let lean = write_without_derived(&public, witness);
    assert_eq!(lean, full);
}

/// The residue at which the low part of `Decompose` is `-gamma2`, its two
/// neighbours and the residue 0, each without and with a hint: the cells
/// `(L, s, delta, e)` and the high part are those of the exhaustive check
/// of the tuple recipe. The cases hold both ends of `L`, a wrap without a
/// hint, the wrap `1` from the highest high part and the wrap `-1` from
/// the lowest.
#[test]
fn corner_residues_extreme_low_parts_and_both_wraps_are_written_as_the_recipe_states() {
    let [q, gamma2, high_parts, omega] = constants();
    let corner = q - gamma2;
    let top = high_parts - 1;
    // (w, hint, [L, s, delta, e], w1)
    let cases = [
        (corner - 1, 0, [gamma2 - 1, 1, 0, 0], top),
        (corner - 1, 1, [gamma2 - 1, 1, 1, 1], 0),
        (corner, 0, [0, 0, 0, 1], 0),
        (corner, 1, [0, 0, -1, 0], top),
        (corner + 1, 0, [0, 0, 0, 0], 0),
        (corner + 1, 1, [0, 0, -1, -1], top),
        (0, 0, [gamma2 - 1, 0, 0, 0], 0),
        (0, 1, [gamma2 - 1, 0, -1, -1], top),
    ];
    let (mut public, mut witness) = plain_row();
    for (cell, &(w, hint, _, w1)) in cases.iter().enumerate() {
        // One case per module index and coefficient, spread over the row.
        let (module, coefficient) = (cell % 4, 31 * cell);
        witness.w_approx[module][coefficient] = i32::try_from(w).unwrap();
        witness.hints[module][coefficient] = hint;
        public.w1_prime[module][coefficient] = i32::try_from(w1).unwrap();
    }
    let (verdict, columns, slack) = write_one(&public, &witness);
    assert_eq!(verdict, Ok(()));
    for (cell, &(_, _, expected, _)) in cases.iter().enumerate() {
        let index = (cell % 4) * RING + 31 * cell;
        assert_eq!(columns.each_ref().map(|column| column[index]), expected);
    }
    // Every other cell is the plain one, and four of the cases hold a hint.
    let plain = columns[0].len() - cases.len();
    for (column, value) in columns.iter().zip([0, 1, 0, 0]) {
        assert!(column.iter().filter(|&&cell| cell == value).count() >= plain);
    }
    assert_eq!(slack, omega - 4);
}

/// A record without hints has the slack omega and a record with omega
/// hints the slack 0; one more hint is refused.
#[test]
fn slack_is_omega_without_hints_and_zero_at_omega_hints() {
    let [_, _, _, omega] = constants();
    let (mut public, mut witness) = plain_row();
    let (verdict, [low, sign, step, wrap], slack) = write_one(&public, &witness);
    assert_eq!((verdict, slack), (Ok(()), omega));
    assert!(low.iter().chain(&step).chain(&wrap).all(|&cell| cell == 0));
    assert!(sign.iter().all(|&cell| cell == 1));
    // A hint at the commitment 1 steps the high part from 0 to 1.
    let hints = usize::try_from(omega).unwrap();
    for coefficient in 0..hints {
        witness.hints[coefficient % 4][coefficient] = 1;
        public.w1_prime[coefficient % 4][coefficient] = 1;
    }
    let (verdict, [_, _, step, wrap], slack) = write_one(&public, &witness);
    assert_eq!((verdict, slack), (Ok(()), 0));
    assert_eq!(step.iter().sum::<i64>(), omega);
    assert!(wrap.iter().all(|&cell| cell == 0));
    witness.hints[0][RING - 1] = 1;
    public.w1_prime[0][RING - 1] = 1;
    assert_eq!(write_one(&public, &witness).0, Err(BatchError::HintWeight));
}

/// One step outside the window of the response, a hint that is not a
/// bit, a coefficient of the commitment outside `[0, q)`, a high part
/// that is not the tuple's and a missing polynomial each fail the row
/// with their own verdict; both ends of the response window pass.
#[test]
fn row_check_refuses_a_cell_outside_its_window_and_a_foreign_high_part() {
    let [q, ..] = constants();
    let p = ParameterSet::MlDsa44.params();
    let limit = i32::try_from(p.gamma1() - p.beta() - 1).unwrap();
    let (public, witness) = plain_row();
    let verdict = |change: &dyn Fn(&mut RowPublic, &mut RowWitness)| {
        let (mut public, mut witness) = (public.clone(), witness.clone());
        change(&mut public, &mut witness);
        write_one(&public, &witness).0
    };
    for inside in [-limit, limit] {
        assert_eq!(verdict(&|_, w| w.z[3][RING - 1] = inside), Ok(()));
    }
    for outside in [-limit - 1, limit + 1] {
        assert_eq!(
            verdict(&|_, w| w.z[3][RING - 1] = outside),
            Err(BatchError::Window(Column::Z))
        );
    }
    for hint in [-1, 2] {
        assert_eq!(
            verdict(&|_, w| w.hints[1][7] = hint),
            Err(BatchError::Window(Column::Delta))
        );
    }
    for coefficient in [-1, i32::try_from(q).unwrap()] {
        assert_eq!(
            verdict(&|_, w| w.w_approx[2][9] = coefficient),
            Err(BatchError::Window(Column::L))
        );
    }
    assert_eq!(
        verdict(&|p, _| p.w1_prime[0][0] = 1),
        Err(BatchError::HighPart)
    );
    assert_eq!(
        verdict(&|_, w| w.hints[0][0] = 1),
        Err(BatchError::HighPart)
    );
    assert_eq!(verdict(&|_, w| w.z.truncate(3)), Err(BatchError::Shape));
    assert_eq!(verdict(&|_, w| w.hints.truncate(3)), Err(BatchError::Shape));
    assert_eq!(
        verdict(&|_, w| w.w_approx.truncate(3)),
        Err(BatchError::Shape)
    );
}
