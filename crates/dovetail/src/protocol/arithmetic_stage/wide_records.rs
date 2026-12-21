//! Record cases also exercise the independent limb sums for rectangular layouts in debug builds.
use super::test_support::{pinned_radius, CELLS};
use super::wide_reference::{
    check_round_trace, dense_tuple_leaves, full_coordinate_dot, lift, poison_round_padding,
    round_batch, zero_batch,
};
use super::{eval_combined_summand, Ext2, Fp};
use crate::params::ParamSet;
use jolt_field::Ring;

pub(super) fn tuple_projection_uses_live_mass<P: ParamSet>() {
    let params = P::SET.params();
    let mut batch = zero_batch(1);
    for b in 0..4 {
        batch.high[256 * b] = 1 << b;
    }
    let last = (params.k() - 1) * 256;
    batch.high[last] = 15;
    batch.sign[last] = 1;
    batch.step[last] = 1;
    batch.step[256] = -1;
    batch.low[last] = 7;
    batch.wrap[0] = 1;
    let row = batch
        .as_ref()
        .project_record::<P, CELLS>(0)
        .expect("valid live tuple");
    let block_weights = [-6, 12, 9, -18, 8, -16, -12, 24];
    let mut folded: super::FoldedWitness<6> = [lift(0); 6];
    for (b, weight) in block_weights.into_iter().enumerate() {
        let i = 256 * b;
        let high = row.high[i];
        let compact: super::FoldedWitness<6> = [
            row.sign[i],
            i8::from(row.step[i] != 0),
            i8::from(row.wrap[i] != 0),
            high,
            (high >> 2) & 1,
            (high >> 3) & 1,
        ]
        .map(|v| lift(i64::from(v)));
        for (dst, src) in folded.iter_mut().zip(compact) {
            *dst += lift(weight) * src;
        }
    }
    let point = [2, 3, 4].map(lift);
    let mut cell_point = vec![lift(0); 8];
    cell_point.extend(point);
    let eq = crate::bit_table::claims::eq_table_lsb(&cell_point);
    let pack = |_, z, low| super::RecordRow::<8>::pack(z, low, folded, [lift(0); 3]);
    let packed = super::try_build_record_rows::<P, CELLS, 8>(1, &eq, &batch.z, &batch.low, pack)
        .expect("valid live planes");
    let (f1_leaves, f2_leaves) =
        packed[0].terminal_leaves_for::<P, CELLS, 4>(&batch.high, &eq, &[lift(1)], &point);
    let output = super::ArithmeticStageOutput {
        rho: Vec::new(),
        rho_r: [lift(0); 6],
        tau_f7: lift(0),
        s_c: lift(0),
        r_i: vec![lift(0); 8],
        r_j: point.to_vec(),
        r_t: Vec::new(),
        f1_leaves,
        f2_leaves,
    };
    let (shift, last_weight) = if params.k() == 6 {
        (5 * 524_091, -16)
    } else {
        (-23 * 524_167, 24)
    };
    let f1 = [shift, 7 * last_weight, last_weight, last_weight + 12, -6];
    let f2 = [-6, 12, 9, -18].map(|w| lift(w + last_weight));
    assert_eq!(output.f1_leaves, f1.map(lift));
    assert_eq!(output.f2_leaves, f2);
    let leaf_count = output.f1_leaves.len() + output.f2_leaves.len();
    assert_eq!(leaf_count, P::ARITHMETIC_LEAVES);
    let dense = dense_tuple_leaves::<P>(&batch, &eq);
    assert_eq!(output.f1_leaves.as_slice(), &dense[..5]);
    assert_eq!(output.f2_leaves.as_slice(), &dense[5..]);
    let [_, low, s, h, e] = output.f1_leaves;
    let centered = lift(shift + 37) - super::response_shift::<P>(&output.r_j);
    assert_eq!(
        eval_combined_summand::<P, _>(
            centered,
            low,
            s,
            h,
            e,
            output.f2_leaves,
            lift(1),
            lift(0),
            lift(0),
            lift(1),
            lift(1),
        ),
        lift(37)
    );
}

pub(super) fn record_pack_matches_signed_products_at_committed_endpoints<P: ParamSet>() {
    let n = CELLS;
    let minus = Fp::from_i64(-1);
    let mut eq = vec![Ext2::new(minus, minus); n];
    // The physical mass is (1,0), even though almost every limb is maximal.
    eq[n - 1] = Ext2::new(Fp::from_u64(2048), Fp::from_u64(2047));
    let radius = pinned_radius::<P>();
    let mut z = vec![radius; 2 * n];
    z[n..].fill(-radius);
    z[0] = -radius;
    let mut low = vec![261_887; 2 * n];
    low[n] = 0;
    let compact = [1, 2, 3, 4, 5, 6].map(lift);
    let weights = [[7, 8, 9].map(lift), [10, 11, 12].map(lift)];
    let pack = |t: usize, z, low| super::RecordRow::<8>::pack(z, low, compact, weights[t]);
    let rows = super::try_build_record_rows::<P, CELLS, 8>(2, &eq, &z, &low, pack)
        .expect("valid endpoints");
    assert_eq!(rows.len(), 2);
    let params = P::SET.params();
    for (t, row) in rows.iter().enumerate() {
        for (column, (cells, blocks)) in [(&z, params.l()), (&low, params.k())]
            .into_iter()
            .enumerate()
        {
            let live = &cells[t * n..][..256 * blocks];
            let terms = eq.iter().copied().zip(live.iter().copied());
            assert_eq!(row.witness[column], full_coordinate_dot(terms));
        }
        assert_eq!(&row.witness[2..], &compact);
        assert_eq!(row.weights, weights[t]);
    }
}

pub(super) fn record_pack_checks_zero_weight_cells<P: ParamSet>() {
    let n = CELLS;
    let mut eq = vec![lift(0); n];
    eq[0] = lift(1);
    let radius = pinned_radius::<P>();
    for (response, value, valid) in [
        (-radius - 1, 0, false),
        (-radius, 261_887, true),
        (radius, 0, true),
        (radius + 1, 0, false),
        (0, -1, false),
        (0, 261_888, false),
    ] {
        let mut batch = zero_batch(1);
        batch.z[1] = response;
        batch.low[1] = value;
        let rows = super::try_build_record_rows::<P, CELLS, 8>(
            1,
            &eq,
            &batch.z,
            &batch.low,
            pack_linear_columns,
        );
        if valid {
            let row = rows.expect("committed endpoint")[0];
            assert_eq!(row.witness[..2], [lift(0); 2]);
        } else {
            assert!(matches!(rows, Err(akita_error::AkitaError::InvalidProof)));
        }
    }
}

pub(super) fn projected_record_accepts_only_live_committed_endpoints<P: ParamSet>() {
    let radius = pinned_radius::<P>();
    let params = P::SET.params();
    let live_z = 256 * params.l();
    let live_low = 256 * params.k();
    let mut batch = zero_batch(1);
    batch.z[live_z..].fill(i32::MIN);
    batch.low[live_low..].fill(i32::MAX);
    batch.low[live_low - 1] = 261_887;
    let mut eq = vec![lift(0); 2048];
    eq[live_z - 1] = lift(2);
    eq[live_low - 1] = lift(-1);
    for z in [-radius - 1, -radius, radius, radius + 1] {
        batch.z[live_z - 1] = z;
        let result = batch.as_ref().project_record::<P, CELLS>(0);
        if !(-radius..=radius).contains(&z) {
            assert!(matches!(result, Err(akita_error::AkitaError::InvalidProof)));
            continue;
        }
        let row = result.expect("accepted signed endpoint and dead poison");
        let folded = super::try_build_record_rows::<P, CELLS, 8>(
            1,
            &eq,
            &row.z,
            &row.low,
            pack_linear_columns,
        )
        .expect("projected live endpoints");
        assert_eq!(folded[0].witness[0], lift(2 * i64::from(z)));
        assert_eq!(folded[0].witness[1], lift(-261_887));
    }
    batch.z[live_z - 1] = 0;
    for low in [-1, 261_888] {
        batch.low[live_low - 1] = low;
        let result = batch.as_ref().project_record::<P, CELLS>(0);
        assert!(matches!(result, Err(akita_error::AkitaError::InvalidProof)));
    }
}

pub(super) fn wide_rounds_match_dense_through_the_terminal<P: ParamSet>() {
    for records in [1, 2, 16, 32] {
        let mut batch = round_batch::<P>(records);
        if matches!(records, 1 | 16) {
            // At 87 the tuple fills all rows, so poison response block seven.
            poison_round_padding::<P>(&mut batch);
        }
        check_round_trace::<P>(records, &batch).expect("valid round trace");
    }
}

pub(super) fn dead_backing_preserves_every_round_terminals_and_leaves<P: ParamSet>() {
    let zero = check_round_trace::<P>(1, &zero_batch(1)).expect("zero witness");
    for (z, low, sign, step, high) in [
        (1, 0, 0, 0, 0),
        (0, 1, 0, 0, 0),
        (0, 0, 1, 0, 0),
        (0, 0, 0, -1, 0),
        (0, 0, 0, 0, 8),
        (0, 0, 1, 1, 1),
    ] {
        let mut batch = zero_batch(1);
        (batch.z[0], batch.low[0], batch.sign[0]) = (z, low, sign);
        (batch.step[0], batch.high[0]) = (step, high);
        // Each live control changes c0, the first 16 bytes of the dense-checked message.
        let changed = check_round_trace::<P>(1, &batch).expect("valid live control");
        assert_ne!(changed.rounds[0].0[..16], zero.rounds[0].0[..16]);
    }

    let params = P::SET.params();
    for records in [2, 32] {
        let clean =
            check_round_trace::<P>(records, &round_batch::<P>(records)).expect("clean backing");
        assert_eq!(clean.rounds.len(), if records == 2 { 12 } else { 16 });
        for (response, blocks) in [(true, params.l()), (false, params.k())] {
            // At 87 all eight tuple rows are live. Response block seven is still dead.
            if blocks == 8 {
                continue;
            }
            let mut batch = round_batch::<P>(records);
            let plane = if response {
                &mut batch.z
            } else {
                &mut batch.low
            };
            for record in plane.as_chunks_mut::<2048>().0 {
                record[256 * blocks..].fill(i32::MIN);
            }
            assert_eq!(
                check_round_trace::<P>(records, &batch).expect("dead plane"),
                clean
            );
        }
        let mut batch = round_batch::<P>(records);
        for record in batch.z.as_chunks_mut::<2048>().0 {
            record[256 * params.l()..].fill(i32::MAX);
        }
        for record in batch.low.as_chunks_mut::<2048>().0 {
            record[256 * params.k()..].fill(i32::MIN);
        }
        for plane in [
            &mut batch.sign,
            &mut batch.step,
            &mut batch.wrap,
            &mut batch.high,
        ] {
            for record in plane.as_chunks_mut::<2048>().0 {
                record[256 * params.k()..].fill(-1);
            }
        }
        assert_eq!(
            check_round_trace::<P>(records, &batch).expect("dead backing"),
            clean
        );
    }
}

pub(super) fn record_pack_rejects_incomplete_physical_planes<P: ParamSet>() {
    let batch = zero_batch(2);
    let eq = vec![lift(0); 2048];
    let lengths = [(2047, 4096, 4096), (2048, 4095, 4096), (2048, 4096, 4095)];
    for (width, z, low) in lengths {
        let rows = super::try_build_record_rows::<P, CELLS, 8>(
            2,
            &eq[..width],
            &batch.z[..z],
            &batch.low[..low],
            pack_linear_columns,
        );
        assert!(matches!(rows, Err(akita_error::AkitaError::InvalidProof)));
    }
}

pub(super) fn record_pack_rejects_a_bad_live_cell_in_the_last_record<P: ParamSet>() {
    let pitch = CELLS;
    let radius = pinned_radius::<P>();
    let mut eq = vec![lift(0); pitch];
    eq[0] = lift(1);
    for records in [2, 5] {
        let mut z = vec![0; records * pitch];
        let mut low = vec![0; records * pitch];
        let base = (records - 1) * pitch;
        let last_response = base + 256 * P::L - 1;
        let last_low = base + 256 * P::K - 1;
        let pack = |z: &[i32], low: &[i32]| {
            super::try_build_record_rows::<P, CELLS, 8>(records, &eq, z, low, pack_linear_columns)
        };
        z[last_response] = radius;
        assert_eq!(pack(&z, &low).expect("valid radius").len(), records);
        for bad in [radius + 1, -(radius + 1)] {
            z[last_response] = bad;
            let result = pack(&z, &low);
            assert!(matches!(result, Err(akita_error::AkitaError::InvalidProof)));
        }
        z[last_response] = 0;
        low[last_low] = 261_887;
        assert_eq!(pack(&z, &low).expect("valid last live cell").len(), records);
        low[last_low] += 1;
        let result = pack(&z, &low);
        assert!(matches!(result, Err(akita_error::AkitaError::InvalidProof)));
    }
}

fn pack_linear_columns(_: usize, z: Ext2, low: Ext2) -> super::RecordRow<8> {
    super::RecordRow::<8>::pack(z, low, [lift(0); 6], [lift(0); 3])
}
