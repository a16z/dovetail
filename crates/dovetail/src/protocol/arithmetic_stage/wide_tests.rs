#[cfg(feature = "prover")]
use super::test_support::{pinned_radius, CELLS};
#[cfg(feature = "prover")]
use super::wide_reference::{dense_gates, zero_batch};
#[cfg(all(feature = "prover", feature = "parallel"))]
use super::wide_reference::{
    dense_high, dense_pair, dense_vertex, poison_round_padding, round_batch,
};
use super::wide_reference::{dense_scalar, extension, full_coordinate_dot, lift, weights_input};
#[cfg(feature = "prover")]
use super::Q;
use super::{eval_combined_summand, ColumnWeights, Ext2, Fp};
use crate::params::{MlDsa65, MlDsa87, ParamSet};
use dovetail_mldsa_arith::extension::Ext6;
use jolt_field::Ring;

#[cfg(feature = "prover")]
fn wide_slices<P: ParamSet>(
    columns: &ColumnWeights,
    records: usize,
    witness: &super::ArithmeticWitness<'_>,
) -> Result<super::witness::QuotientAndResidueSlices, super::AkitaError> {
    super::compute_slices_for::<P, CELLS, 261_888>(
        columns,
        records,
        witness,
        crate::protocol::prover::NoHooks,
    )
}

#[cfg(feature = "prover")]
#[test]
fn first_reduction_uses_live_row_and_column_prefixes() {
    check_first_reduction::<MlDsa65>();
    check_first_reduction::<MlDsa87>();
}

#[cfg(feature = "prover")]
fn check_first_reduction<P: ParamSet>() {
    let params = P::SET.params();
    let pair = [Ext6::from_base(2), Ext6::from_base(3)];
    let weights = ColumnWeights::for_params(params, &weights_input(), pair);
    let columns = params.l();
    let rows = params.k();
    // The independently transposed constant tables have support only at coefficient zero.
    for u in 0..6 {
        let coord = i32::try_from(u + 1).expect("coordinate tag at most six");
        for b in 0..8 {
            let tag = 256 * coord * i32::try_from(b + 1).expect("block tag at most eight");
            let response = if b < columns { tag } else { 0 };
            let lifted = if b < rows { 2 * tag } else { 0 };
            assert_eq!(weights.response(u)[256 * b], response);
            assert_eq!(weights.lifted(u)[256 * b], lifted);
        }
        let sampled: Vec<_> = weights.sampled_padded(u).collect();
        assert_eq!(sampled[0], 768 * coord);
        assert!(sampled[1..].iter().all(|&w| w == 0));
    }
    let unpack = |words: &[u64], u: usize, width: usize| {
        let mut value = 0_i64;
        for bit in 0..width {
            let pos = width * u + bit;
            value |= i64::from((words[pos / 64] >> (pos % 64)) & 1 != 0) << bit;
        }
        value - (1_i64 << (width - 1))
    };
    for family in 0..3 {
        let mut data = zero_batch(2);
        data.low.fill(261_887); // The lifted baseline is zero.
        for t in 0..2 {
            let base = t * 2048;
            let tag = i32::try_from(t + 1).expect("record tag at most two");
            let high = i8::try_from(tag).expect("high at most two");
            match family {
                0 => data.z[base + 256 * (columns - 1)] = 200_000 * tag,
                1 => data.high[base + 256 * (rows - 1)] = high,
                _ => data.challenge[t * 256] = if t == 0 { 1 } else { -1 },
            }
        }
        let result = wide_slices::<P>(&weights, 2, &data.as_ref());
        let (quotients, residues, packed) = result.expect("two projected records");
        let lengths = (quotients.len(), residues.len(), packed.len());
        assert_eq!(lengths, (12, 12, 16));
        for t in 0..2 {
            let tag = i64::try_from(t + 1).expect("record tag at most two");
            let value = match family {
                0 => i64::try_from(columns).expect("at most seven columns") * 200_000 * tag,
                1 => i64::try_from(rows).expect("at most eight rows") * 2 * 523_776 * tag,
                _ => 3 * (3 - 2 * tag),
            };
            for u in 0..6 {
                let coord = i64::try_from(u + 1).expect("at most six coordinates");
                let expected = 256 * coord * value;
                let v = i64::from(residues[t * 6 + u]);
                let quotient = quotients[t * 6 + u];
                assert_eq!(v + i64::from(Q) * quotient, expected);
                assert!((-4_190_208..=4_190_208).contains(&v));
                assert_eq!(unpack(&packed[4 * t..][..4], u, 35), quotient);
                assert_eq!(unpack(&packed[8 + 4 * t..][..4], u, 23), v);
            }
        }
    }
}

#[cfg(feature = "prover")]
#[test]
fn tuple_projection_uses_live_mass() {
    super::wide_records::tuple_projection_uses_live_mass::<MlDsa65>();
    super::wide_records::tuple_projection_uses_live_mass::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn dead_lane_storage_has_no_effect() {
    fn check<P: ParamSet>() {
        let params = P::SET.params();
        let columns = 256 * params.l();
        let rows = 256 * params.k();
        let mut batch = zero_batch(2);
        batch.z[2048 + columns - 1] = -11;
        batch.high[2048 + rows - 1] = 15;
        let clean = batch
            .as_ref()
            .project_record::<P, CELLS>(1)
            .expect("last live markers");
        assert_eq!(clean.z[columns - 1], -11);
        assert_eq!(clean.high[rows - 1], 15);
        for lane in 0..6 {
            match lane {
                0 => batch.z[2048 + columns..].fill(i32::MIN),
                1 => batch.low[2048 + rows..].fill(i32::MAX),
                2 => batch.sign[2048 + rows..].fill(i8::MIN),
                3 => batch.step[2048 + rows..].fill(i8::MAX),
                4 => batch.wrap[2048 + rows..].fill(i8::MIN),
                _ => batch.high[2048 + rows..].fill(-1),
            }
            let poisoned = batch
                .as_ref()
                .project_record::<P, CELLS>(1)
                .expect("dead poison");
            assert_eq!(poisoned, clean);
        }
        let weights = ColumnWeights::for_params(params, &weights_input(), [Ext6::ONE; 2]);
        let reduced = |witness: &super::ArithmeticWitness<'_>| {
            wide_slices::<P>(&weights, 2, witness).expect("two records")
        };
        batch.challenge[511] = -1;
        let expected = reduced(&batch.as_ref());
        batch.challenge.resize(4096, i8::MIN);
        let mut view = batch.as_ref();
        view.challenge = &view.challenge[..512];
        assert_eq!(reduced(&view), expected);
        batch.high[2048 + rows - 1] ^= 1;
        assert_ne!(
            batch
                .as_ref()
                .project_record::<P, CELLS>(1)
                .expect("live bit"),
            clean
        );
    }

    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn malformed_live_views_are_refused_before_packing() {
    check_malformed_views::<MlDsa65>();
    check_malformed_views::<MlDsa87>();
}

#[cfg(feature = "prover")]
fn check_malformed_views<P: ParamSet>() {
    let params = P::SET.params();
    let weights = ColumnWeights::for_params(params, &weights_input(), [Ext6::ONE; 2]);
    let refused = |records, witness: &super::ArithmeticWitness<'_>| {
        let result = wide_slices::<P>(&weights, records, witness);
        assert!(matches!(result, Err(akita_error::AkitaError::InvalidProof)));
    };
    refused(3, &zero_batch(3).as_ref());
    let mut narrow = zero_batch(1);
    narrow.z.truncate(256);
    narrow.low.truncate(256);
    narrow.sign.truncate(256);
    narrow.step.truncate(256);
    narrow.wrap.truncate(256);
    narrow.high.truncate(256);
    assert!(narrow.as_ref().validate_shape::<P>(1, 256).is_err());
    assert_eq!(
        super::ArithmeticWitness::physical_pitches::<P>(65_536, 2048).unwrap(),
        (65_536 * 2048, 65_536 * 256)
    );
    assert!(super::ArithmeticWitness::physical_pitches::<P>(65_537, 2048).is_err());
    let mut batch = zero_batch(2);
    for n in [0, 1, 3, 65_536, usize::MAX] {
        refused(n, &batch.as_ref());
    }
    let wrong = ColumnWeights::new(&[Ext6::ONE; 256], [Ext6::ONE; 2]);
    let result = wide_slices::<P>(&wrong, 2, &batch.as_ref());
    assert!(matches!(result, Err(akita_error::AkitaError::InvalidProof)));
    let mut short = batch.as_ref();
    short.wrap = &short.wrap[..4095];
    refused(2, &short);
    let mut short = batch.as_ref();
    short.challenge = &short.challenge[..511];
    refused(2, &short);
    batch.challenge[511] = 2;
    refused(2, &batch.as_ref());
    batch.challenge[511] = -1;
    let i = 2048;
    let radius = (params.gamma1() - params.beta() - 1).cast_signed();
    for z in [i32::MIN, -radius - 1, radius + 1, i32::MAX] {
        batch.z[i] = z;
        refused(2, &batch.as_ref());
    }
    batch.z[i] = -radius;
    for low in [-1, 261_888, i32::MAX] {
        batch.low[i] = low;
        refused(2, &batch.as_ref());
    }
    batch.low[i] = 261_887;
    for (s, d, e, w) in [
        (2, 0, 0, 0),
        (i8::MIN, 1, 0, 0),
        (0, 1, 0, 0),
        (1, -1, 0, 0),
        (0, -1, 1, 0),
        (0, 0, -1, 0),
        (1, 1, 2, 0),
        (0, 0, 0, -1),
        (0, 0, 0, 16),
    ] {
        (batch.sign[i], batch.step[i], batch.wrap[i], batch.high[i]) = (s, d, e, w);
        refused(2, &batch.as_ref());
    }
    (batch.sign[i], batch.step[i], batch.wrap[i], batch.high[i]) = (0, -1, -1, 15);
    assert!(wide_slices::<P>(&weights, 2, &batch.as_ref()).is_ok());
}

#[cfg(feature = "prover")]
#[test]
fn record_pack_matches_signed_products_at_committed_endpoints() {
    super::wide_records::record_pack_matches_signed_products_at_committed_endpoints::<MlDsa65>();
    super::wide_records::record_pack_matches_signed_products_at_committed_endpoints::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn record_pack_checks_zero_weight_cells() {
    super::wide_records::record_pack_checks_zero_weight_cells::<MlDsa65>();
    super::wide_records::record_pack_checks_zero_weight_cells::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn projected_record_accepts_only_live_committed_endpoints() {
    super::wide_records::projected_record_accepts_only_live_committed_endpoints::<MlDsa65>();
    super::wide_records::projected_record_accepts_only_live_committed_endpoints::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn tile_bias_uses_each_tiles_record_mass() {
    check_tile_bias::<MlDsa65>();
    check_tile_bias::<MlDsa87>();
}

#[cfg(feature = "prover")]
fn check_tile_bias<P: ParamSet>() {
    let radius = pinned_radius::<P>();
    let params = P::SET.params();
    let live_z = params.l() * 256;
    let live_y = params.k() * 256;
    let minus = Fp::from_i64(-1);
    for records in [255, 256, 257] {
        let mut batch = zero_batch(records);
        let mut weights = vec![Ext2::new(minus, minus); records];
        if records == 257 {
            weights[256] = Ext2::new(Fp::from_u64(3), Fp::from_i64(-7));
        }
        for t in 0..records {
            let start = 2048 * t;
            let end = start + 2048;
            batch.z[start..start + live_z].fill(radius);
            batch.z[start] = -radius;
            batch.z[start + live_z..end].fill(i32::MIN);
            batch.low[start..start + live_y].fill(261_887);
            batch.low[start + live_y..end].fill(i32::MIN);
            batch.high[start..start + live_y].fill(15);
            batch.sign[start..start + live_y].fill(1);
        }
        // A distinct operand in the second tile detects reusing record zero there.
        batch.z[(records - 1) * 2048 + 1] = 0;
        let witness = batch.as_ref();
        let [z, y] = super::try_compute_z_and_y_lin_agg::<P, CELLS>(records, &weights, &witness)
            .expect("valid tile input");
        let dot = |scalar| full_coordinate_dot(weights.iter().map(|&w| (w, scalar)));
        let negative = dot(-radius);
        let positive = dot(radius);
        let maximal_y = dot(8_380_415);
        assert_eq!(z[0], negative, "tile record mass at N={records}");
        let marked = full_coordinate_dot(weights[..records - 1].iter().map(|&w| (w, radius)));
        assert_eq!(z[1], marked);
        assert_eq!((z.len(), y.len()), (2048, 2048));
        assert!(z[2..live_z].iter().all(|&v| v == positive));
        assert!(z[live_z..].iter().all(|&v| v == lift(0)));
        assert!(y[..live_y].iter().all(|&v| v == maximal_y));
        assert!(y[live_y..].iter().all(|&v| v == lift(0)));
    }
}

#[cfg(feature = "prover")]
#[test]
fn full_tile_products_reach_the_arithmetic_capacity() {
    fn check<P: ParamSet>() {
        use jolt_field::Zero;

        let batch = zero_batch(1);
        let mut row = batch
            .as_ref()
            .project_record::<P, CELLS>(0)
            .expect("valid zero row");
        // Probe arithmetic capacity beyond the committed response radius.
        row.z[0] = -524_288;
        row.z[1] = 524_288;
        row.low[1] = 261_887;
        row.sign[1] = 1;
        row.high[1] = 15;
        let minus = Fp::from_i64(-1);
        let weight = Ext2::new(minus, minus);
        let zero = [0_u128; 2];
        let mut zs = vec![zero; 2048];
        let mut ys = vec![zero; 2048];
        for _ in 0..256 {
            row.accumulate_tile::<P>(
                crate::integer_bounds::record_bias(P::SET),
                weight,
                &mut zs,
                &mut ys,
            );
        }
        let expected = |scalar| full_coordinate_dot(core::iter::repeat_n((weight, scalar), 256));
        let reduce = super::witness::reduce_tile;
        assert_eq!(reduce(zs[0]), <Ext2 as Zero>::zero());
        assert_eq!(reduce(zs[1]), expected(1_048_576));
        assert_eq!(reduce(ys[1]), expected(8_380_415));
    }

    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[test]
fn packed_terminal_weights_match_signed_coordinate_dots() {
    fn check<P: ParamSet>() {
        // 256 constant slots transpose to +/-4190208 at coefficient zero.
        let slot = Ext6::reduced([16_368, 8_364_049, 16_368, 8_364_049, 16_368, 8_364_049]);
        let scales = [Ext6::from_base(8_380_416), Ext6::ONE];
        let slots = vec![slot; 2048];
        let columns = ColumnWeights::for_params(P::SET.params(), &slots, scales);
        let edge = Fp::from_u64(0xffff_fffe_ffff_ffff);
        let mut eq = vec![Ext2::new(edge, Fp::from_i64(-1)); 2048];
        eq[512] = Ext2::new(Fp::from_i64(-11), Fp::from_u64(17));
        let physical = super::PackedWeights::new(&eq);
        let sampled = super::PackedWeights::new(&eq[..256]);
        for (u, sign) in [1, -1, 1, -1, 1, -1].into_iter().enumerate() {
            let signed = sign * 4_190_208;
            for (packed, plane, first) in [
                (&physical, columns.response(u), signed),
                (&physical, columns.lifted(u), -signed),
                (&sampled, columns.sampled(u), signed),
            ] {
                assert_eq!(plane[0], first);
                let terms = eq.iter().copied().zip(plane.iter().copied());
                assert_eq!(packed.dot(plane), full_coordinate_dot(terms));
            }
        }
        // Fill every low limb in a 512-term block at the arithmetic ceiling.
        for value in [-4_190_208, 4_190_208] {
            let expected = full_coordinate_dot(eq.iter().map(|&w| (w, value)));
            assert_eq!(physical.dot(&[value; 2048]), expected);
        }
    }

    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[test]
fn packed_dot_splits_513_maximal_low_limbs() {
    let limb = Fp::from_u64(u64::from(u32::MAX));
    let weight = Ext2::new(limb, limb);
    let packed = super::PackedWeights::new(&[weight; 513]);
    let expected = weight * lift(513 * 4_190_208);
    assert_eq!(packed.dot(&[4_190_208; 513]), expected);
}

#[cfg(feature = "prover")]
#[test]
fn wide_rounds_match_dense_through_the_terminal() {
    super::wide_records::wide_rounds_match_dense_through_the_terminal::<MlDsa65>();
    super::wide_records::wide_rounds_match_dense_through_the_terminal::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn quartet_band_seam_keeps_the_last_live_quartet() {
    check_quartet_band_seam::<MlDsa65>();
    check_quartet_band_seam::<MlDsa87>();
}

#[cfg(feature = "prover")]
fn check_quartet_band_seam<P: ParamSet>() {
    let pitch = CELLS;
    let last = (P::SET.params().k() * 256 - 4) / 4;
    let size = 8193 * pitch;
    let sign = vec![0_i8; size];
    let mut step = vec![0_i8; size];
    let mut wrap = vec![0_i8; size];
    let mut high = vec![0_i8; size];
    let mut rho = vec![lift(0); 8193];
    let mut eta = vec![lift(0); 8193];
    for (corner, t) in [8191, 8192].into_iter().enumerate() {
        let b = t * pitch + 4 * last;
        step[b + corner] = -1;
        wrap[b + corner] = -1;
        high[b + corner] = 15;
        high[b + 2] = 4;
        wrap[b + 3] = 1;
        rho[t] = extension(37 + corner);
        eta[t] = extension(46 + corner);
    }
    let witness = super::ArithmeticWitness {
        z: &[],
        low: &[],
        sign: &sign,
        step: &step,
        wrap: &wrap,
        high: &high,
        challenge: &[],
    };
    let sigma = extension(51);
    let x = extension(1);
    let y = extension(2);
    let weights = [
        (lift(1) - x) * (lift(1) - y),
        x * (lift(1) - y),
        (lift(1) - x) * y,
        x * y,
    ];
    for records in [8192, 8193] {
        let terms = super::quartet_terms::<P>(&witness, &rho[..records], &eta[..records], sigma);
        assert_eq!(terms.len(), 512);
        let mut expected = [lift(0); 2];
        for t in 8191..records {
            let h = weights[t - 8191];
            let e = h + weights[3];
            let gate = dense_gates(lift(0), h, e, lift(15) * h + lift(4) * weights[2]);
            expected[0] += rho[t] * gate[0];
            expected[1] += eta[t] * sigma * gate[1];
        }
        for (i, term) in terms.iter().enumerate() {
            let got = [term.correction.eval(&weights), term.usehint.eval(&weights)];
            assert_eq!(got, if i == last { expected } else { [lift(0); 2] });
        }
    }
}

#[test]
fn verifier_terminals_use_the_two_projected_planes_and_sampled_address() {
    check_verifier_terminals::<MlDsa65>();
    check_verifier_terminals::<MlDsa87>();
}

fn check_verifier_terminals<P: ParamSet>() {
    use crate::bit_table::claims::eq_table_lsb;

    let params = P::SET.params();
    let columns = ColumnWeights::for_params(
        params,
        &weights_input(),
        [Ext6::from_base(2), Ext6::from_base(3)],
    );
    let point: Vec<_> = (0..12).map(extension).collect();
    let tau: Vec<_> = (13..25).map(extension).collect();
    let rho = [extension(39)];
    let rho_r = core::array::from_fn(|u| extension(41 + u));
    let eq = eq_table_lsb(&point[..11]);
    let equality = |a, b| a * b + (lift(1) - a) * (lift(1) - b);
    let rec = equality(rho[0], point[11]);
    let mut row = core::array::from_fn(extension);
    let mass: Ext2 = eq[..256 * params.l()].iter().copied().sum();
    let radius = i64::from(params.gamma1() - params.beta() - 1);
    let shifted = row[0] + lift(radius) * mass;
    let f1_leaves = [shifted, row[1], row[2], row[3], row[4]];
    let f2_leaves = [row[5], row[6], row[7], row[8]];
    // Constant slots transpose to one nonzero coefficient per live block.
    let dot = |blocks: usize| {
        (0..blocks)
            .map(|b| {
                let tag = i64::try_from(b + 1).expect("at most eight blocks");
                eq[256 * b] * lift(256 * tag)
            })
            .sum::<Ext2>()
    };
    let coord: Ext2 = rho_r.iter().zip(1..=6).map(|(&w, u)| w * lift(u)).sum();
    row[9] = rec * coord * dot(params.l());
    row[10] = rec * lift(2) * coord * dot(params.k());
    row[11] = point
        .iter()
        .zip(&tau)
        .fold(lift(1), |acc, (&a, &b)| acc * equality(a, b));
    let sigma = extension(53);
    let mix = extension(57);
    let mut pending = super::PendingArithmeticCheck {
        output: super::ArithmeticStageOutput {
            rho: rho.to_vec(),
            rho_r,
            tau_f7: lift(0),
            s_c: lift(0),
            r_i: point[..8].to_vec(),
            r_j: point[8..11].to_vec(),
            r_t: point[11..].to_vec(),
            f1_leaves,
            f2_leaves,
        },
        terminal: dovetail_verifier::arithmetic::ArithmeticTerminal {
            running_claim: dense_scalar(&row, sigma, mix),
            r_uh: tau,
            varsigma: sigma,
            alpha_uh: mix,
        },
    };
    assert!(super::finish_verify_arithmetic_for::<P, 4>(&pending, &columns).is_ok());
    pending.output.f1_leaves[1] += lift(1);
    assert!(matches!(
        super::finish_verify_arithmetic_for::<P, 4>(&pending, &columns),
        Err(akita_error::AkitaError::InvalidProof)
    ));
    let address = &point[1..9];
    let sampled_t = [extension(61)];
    let zero_address = address.iter().fold(lift(1), |acc, &r| acc * (lift(1) - r));
    let expected = equality(rho[0], sampled_t[0]) * coord * lift(768) * zero_address;
    let sampled = super::eval_sampler_w_c(&columns, &rho, &rho_r, address, &sampled_t);
    assert_eq!(sampled, expected);
}

#[cfg(feature = "prover")]
#[test]
fn round_wire_binds_both_hint_sites_in_order() {
    check_round_wire::<MlDsa65>();
    check_round_wire::<MlDsa87>();
}

#[cfg(feature = "prover")]
fn check_round_wire<P: ParamSet>() {
    use super::{
        arithmetic_site, bind_draw_list, challenge_extension_prebound, WorkChannel, WorkClass,
        DRAW_KIND_EXTENSION,
    };
    use dovetail_proof::transcript::new_prover_channel;

    let start = || {
        let mut channel = new_prover_channel(b"linear-component-round", &[]).expect("channel");
        dovetail_proof::work::bind_schedule(&mut *channel).expect("arithmetic work schedule");
        channel
    };
    let draw = |channel: &mut super::ProverSession, order: [u32; 2]| {
        order.map(|index| {
            let site = arithmetic_site(4, index);
            bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)]).expect("bind hint");
            channel
                .work(WorkClass::UseHintScalar.bits())
                .expect("hint work");
            challenge_extension_prebound(channel, site).expect("hint mix")
        })
    };
    let mut actual = start();
    let [sigma, mix] = draw(&mut actual, [0, 1]);
    // Along this edge z=1+X, wz=2+3X, s=h=e=X, w=0, eq*alpha=mix*X.
    // The quartic adds 15*sigma*mix*(X^4-X^3) to the response product.
    let zero = lift(0);
    let one = lift(1);
    let left = super::RecordRow::<8>::pack(one, zero, [zero; 6], [lift(2), zero, zero]);
    let right = super::RecordRow::<8>::pack(
        lift(2),
        zero,
        [one, one, one, zero, zero, zero],
        [lift(5), zero, mix],
    );
    let mut values = [zero; 4];
    super::accum_pair_deg4_0234::<P, _>(&mut values, &left, &right, sigma);
    let mut next = lift(12);
    let r = super::send_arithmetic_round(&mut actual, 11, values, &mut next).expect("record round");
    let reference = |order| {
        let mut channel = start();
        let [a, b] = draw(&mut channel, order);
        let leading = lift(15) * a * b;
        for value in [lift(2), lift(3), zero - leading, leading] {
            super::send_ext2(&mut channel, value).expect("reference coefficient");
        }
        let site = arithmetic_site(5, 11);
        bind_draw_list(&mut *channel, [(site, DRAW_KIND_EXTENSION)]).expect("bind round");
        channel
            .work(WorkClass::ArithmeticAndBitTestRound.bits())
            .expect("round work");
        let x = challenge_extension_prebound(&mut *channel, site).expect("record bind");
        let claim = (one + x) * (lift(2) + lift(3) * x) + leading * x * x * x * (x - one);
        (channel.narg_string().to_vec(), x, claim)
    };
    let accepted = reference([0, 1]);
    assert_eq!(actual.narg_string(), accepted.0.as_slice());
    assert_eq!((r, next), (accepted.1, accepted.2));
    assert_ne!(reference([1, 0]), accepted);
}

#[cfg(all(feature = "prover", feature = "parallel"))]
#[test]
fn raw_parallel_subtotals_match_a_serial_record_scan() {
    use crate::params::MlDsa44;

    check_parallel_subtotals::<MlDsa44, 4>();
    check_parallel_subtotals::<MlDsa44, 32>();
    check_parallel_subtotals::<MlDsa65, 4>();
    check_parallel_subtotals::<MlDsa87, 4>();
    check_parallel_subtotals::<MlDsa65, 32>();
    check_parallel_subtotals::<MlDsa87, 32>();
}

#[cfg(all(feature = "prover", feature = "parallel"))]
fn check_parallel_subtotals<P: ParamSet, const CHUNK: usize>() {
    use crate::bit_table::claims::eq_table_lsb;

    let records = 129;
    let mut batch = round_batch::<P>(records);
    if P::HIGH_PLANES == 4 {
        poison_round_padding::<P>(&mut batch);
    }
    let witness = batch.as_ref();
    let rho: Vec<_> = (0..records).map(extension).collect();
    let eta: Vec<_> = (0..records).map(|t| extension(t + 17)).collect();
    let point = [2, 5, 11, 17, 23].map(extension);
    let prefix = eq_table_lsb(&point[..CHUNK.ilog2() as usize]);
    let pairs = P::CELLS_PER_RECORD / (2 * CHUNK);
    let sigma = extension(31);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("two worker threads");
    let parallel =
        pool.install(|| super::raw_round::<P, CHUNK>(&witness, &prefix, pairs, &rho, &eta, sigma));
    let serial = dovetail_prover::arithmetic::folding::raw_round_serial::<P, CHUNK>(
        &witness, &prefix, pairs, &rho, &eta, sigma,
    );
    for (actual, expected) in parallel.0.iter().zip(&serial.0) {
        assert_eq!(actual.correction, expected.correction);
        assert_eq!(actual.usehint, expected.usehint);
    }
    // The dense reference below assumes four high bits and 2048 cells per record.
    if P::HIGH_PLANES == 6 {
        return;
    }
    for p in [0, P::SET.params().k() * 256 / (2 * CHUNK) - 1, pairs - 1] {
        let mut samples = [[lift(0); 2]; 4];
        for t in 0..records {
            let children = [0, 1].map(|side| {
                let mut child = [lift(0); 4];
                for (corner, &weight) in prefix.iter().enumerate() {
                    let i = CHUNK * (2 * p + side) + corner;
                    let v = dense_vertex::<P>(&batch, t, i, [lift(0); 3]);
                    let fields = [v[2], v[3], v[4], dense_high(&v[5..9])];
                    for (dst, value) in child.iter_mut().zip(fields) {
                        *dst += weight * value;
                    }
                }
                child
            });
            for (sample, x) in samples.iter_mut().zip([0, 1, 2, 3].map(lift)) {
                let [s, h, e, high] = dense_pair(&children[0], &children[1], x);
                let [corr, gate] = dense_gates(s, h, e, high);
                sample[0] += rho[t] * corr;
                sample[1] += eta[t] * sigma * gate;
            }
        }
        let tail = parallel.0[p];
        for (j, got) in [tail.correction, tail.usehint].into_iter().enumerate() {
            let delta = samples[3][j] - samples[0][j];
            assert_eq!(got[0], samples[2][j]);
            let third_difference = delta + lift(3) * (samples[1][j] - samples[2][j]);
            assert_eq!(lift(6) * got[1], third_difference);
        }
    }
}

#[test]
fn four_high_planes_separately_drive_the_wide_gate() {
    fn check<P: ParamSet>() {
        let s = extension(2);
        let h = extension(3);
        let e = extension(5);
        let sigma = extension(7);
        let mix = extension(11);
        let eq = extension(13);
        for (bit, power) in [1, 2, 4, 8].into_iter().enumerate() {
            let mut planes = [lift(0); 4];
            planes[bit] = extension(bit);
            let high = lift(power) * extension(bit);
            let down = h * (lift(1) - s);
            let weight = mix * eq * sigma * e;
            let zero = lift(0);
            let actual = eval_combined_summand::<P, _>(
                zero, zero, s, h, e, planes, zero, zero, eq, sigma, mix,
            );
            assert_eq!(actual, weight * (high - lift(15) * down));
            assert_ne!(actual, weight * (high - lift(14) * down));
        }
    }

    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn dead_backing_preserves_every_round_terminals_and_leaves() {
    super::wide_records::dead_backing_preserves_every_round_terminals_and_leaves::<MlDsa65>();
    super::wide_records::dead_backing_preserves_every_round_terminals_and_leaves::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn tile_rejects_invalid_live_cells_and_pitches() {
    fn check<P: ParamSet>() {
        let mut batch = zero_batch(2);
        let radius = pinned_radius::<P>();
        let weights = [lift(1), lift(0)];
        for (z, low) in [(-radius - 1, 0), (radius + 1, 0), (0, -1), (0, 261_888)] {
            batch.z[2048] = z;
            batch.low[2048] = low;
            let result =
                super::try_compute_z_and_y_lin_agg::<P, CELLS>(2, &weights, &batch.as_ref());
            assert!(matches!(result, Err(akita_error::AkitaError::InvalidProof)));
        }
        batch.z[2048] = 0;
        batch.low[2048] = 0;
        let mut witness = batch.as_ref();
        let short = super::try_compute_z_and_y_lin_agg::<P, CELLS>(2, &weights[..1], &witness);
        assert!(matches!(short, Err(akita_error::AkitaError::InvalidProof)));
        witness.high = &witness.high[..4095];
        let short = super::try_compute_z_and_y_lin_agg::<P, CELLS>(2, &weights, &witness);
        assert!(matches!(short, Err(akita_error::AkitaError::InvalidProof)));
    }

    check::<MlDsa65>();
    check::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn record_pack_rejects_incomplete_physical_planes() {
    super::wide_records::record_pack_rejects_incomplete_physical_planes::<MlDsa65>();
    super::wide_records::record_pack_rejects_incomplete_physical_planes::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn record_pack_rejects_a_bad_live_cell_in_the_last_record() {
    super::wide_records::record_pack_rejects_a_bad_live_cell_in_the_last_record::<MlDsa65>();
    super::wide_records::record_pack_rejects_a_bad_live_cell_in_the_last_record::<MlDsa87>();
}

#[cfg(feature = "prover")]
#[test]
fn folded_response_and_lifted_weights_match_the_packed_dot() {
    check_folded_weights::<MlDsa65>();
    check_folded_weights::<MlDsa87>();
}

#[cfg(feature = "prover")]
fn check_folded_weights<P: ParamSet>() {
    let scales = [Ext6::from_base(8_380_416), Ext6::ONE];
    let params = P::SET.params();
    let columns = ColumnWeights::for_params(params, &weights_input(), scales);
    let point: Vec<_> = (0..P::CELL_VARIABLES).map(extension).collect();
    let packed = super::PackedWeights::new(&super::eq_table_lsb(&point));
    let zero = lift(0);
    let check = |response: &[i32], lifted: &[i32]| {
        let mut rows: Vec<_> = response
            .iter()
            .zip(lifted)
            .map(|(&z, &y)| {
                let weights = [lift(i64::from(z)), lift(i64::from(y)), zero];
                super::RecordRow::<8>::pack(zero, zero, [zero; 6], weights)
            })
            .collect();
        for &r in &point {
            rows = rows
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| {
                    let mut left = pair[0];
                    left.bind(pair[1], r);
                    left
                })
                .collect();
        }
        assert_eq!(rows.len(), 1);
        // Distinct folds are a fixture precondition so the dot checks below detect a slot swap.
        assert_ne!(rows[0].weights[0], rows[0].weights[1]);
        assert_eq!(rows[0].weights[0], packed.dot(response));
        assert_eq!(rows[0].weights[1], packed.dot(lifted));
    };
    for u in 0..super::LIVE_ROWS {
        check(columns.response(u), columns.lifted(u));

        let mut response = vec![0; columns.cells()];
        let mut lifted = vec![0; columns.cells()];
        for (cell, value) in (0_i32..).zip(&mut response[..256 * params.l()]) {
            *value = 1 + cell + 2048 * ((cell >> u) & 1);
        }
        let tag = i32::try_from(u + 1).expect("at most six coordinates");
        for (cell, value) in (0_i32..).zip(&mut lifted[..256 * params.k()]) {
            let slot = (cell + tag) % 256;
            *value = -(1 + slot * slot + cell / 256);
        }
        check(&response, &lifted);
    }
}

#[test]
fn packed_block_predicate_pins_the_512_term_limit() {
    assert_eq!(super::PACKED_BLOCK, 512);
    crate::integer_bounds::check_packed_block(super::PACKED_BLOCK);
    let oversized = || crate::integer_bounds::check_packed_block(513);
    assert!(std::panic::catch_unwind(oversized).is_err());
}
