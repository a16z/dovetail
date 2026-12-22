use super::prover_state::{contract_residue_slices, ResidueTieProver};
use super::verifier::{at_least, filler_weight};
use super::*;
use crate::bit_table::{
    claims::{eq_at_index_lsb, eval_linear_weight_at_point_h_masked, SliceSummaries},
    layout::{RECORD_WORDS, V_RESIDUE_BITS},
};
use dovetail_bit_test::field::from_i64;
use dovetail_mldsa_arith::quotient_bridge::factor_lifts;
use dovetail_proof::{
    field::MODULUS,
    transcript::{new_verifier_channel, FieldChannel, ProverSession, VerifierSession},
};
use jolt_field::One;

type ReceiveCommitment = Box<dyn Fn(&mut VerifierSession<'_>) -> Result<(), AkitaError>>;

// Keep the documented windows and stream lanes independent of the generated roster.
// The opening backends have distinct profile types and the stage fixture uses its
// own transcript label for both the initial commitment and every replay.
pub(super) trait Boundary<const N: usize>: ParamSet<Linear<Ext2>: Sync> {
    const WINDOWS: [(usize, usize); N];
    const STREAM_LANES: Option<[usize; 2]>;

    fn commit(prover: &mut ProverSession, words: &[u64]) -> ReceiveCommitment;
}

macro_rules! boundary {
    ($marker:ident, $module:ident, $lanes:expr, $windows:expr) => {
        impl Boundary<{ $marker::FILLER_SLICES }> for $marker {
            const WINDOWS: [(usize, usize); $marker::FILLER_SLICES] = $windows;
            const STREAM_LANES: Option<[usize; 2]> = $lanes;

            fn commit(prover: &mut ProverSession, words: &[u64]) -> ReceiveCommitment {
                use dovetail_commitment::mldsa::$module::protocol::ProofProfile;
                use dovetail_proof::$module::opening::receive_commitment;
                use dovetail_proof_prover::$module::opening::{send_commitment, OpeningProver};

                let profile = ProofProfile::load(BOUNDARY_RECORDS).unwrap();
                let pcs = OpeningProver::new(&profile).unwrap();
                let live_g = Self::LAYOUT.g_slices() * BOUNDARY_RECORDS * RING_COEFFICIENTS;
                let packed = std::sync::Arc::new(words[..live_g / 64].to_vec());
                let (commitment, _handle) = pcs.commit_g(&profile, packed, Vec::new()).unwrap();
                send_commitment(prover, b"test-g", &commitment).unwrap();
                Box::new(move |verifier| {
                    let received =
                        receive_commitment(verifier, b"test-g", &profile.g_profile(), live_g)?;
                    assert_eq!(received.digest(), commitment.digest());
                    Ok(())
                })
            }
        }
    };
}

boundary!(
    MlDsa44,
    mldsa44,
    None,
    [(116, 192), (280, 128), (281, 7), (282, 210), (283, 138)]
);
boundary!(
    MlDsa65,
    mldsa65,
    Some([469, 96]),
    [
        (129, 192),
        (379, 184),
        (380, 6),
        (381, 0),
        (382, 210),
        (383, 138)
    ]
);
boundary!(
    MlDsa87,
    mldsa87,
    Some([603, 128]),
    [
        (163, 64),
        (495, 184),
        (496, 7),
        (497, 0),
        (498, 210),
        (499, 138)
    ]
);

#[test]
fn at_least_is_the_indicator_on_the_cube() {
    for first in [0_usize, 1, 6, 7, 64, 128, 138, 184, 192, 210, 255] {
        for i in 0..RING_COEFFICIENTS {
            let point: Vec<Ext2> = (0..8)
                .map(|bit| Ext2::from_u64(((i >> bit) & 1) as u64))
                .collect();
            let expected = if i >= first {
                Ext2::one()
            } else {
                Ext2::zero()
            };
            assert_eq!(at_least(&point, first), expected, "first={first} i={i}");
        }
    }
}

#[test]
fn filler_weight_selects_exactly_the_filler_cells() {
    check_filler_weight::<MlDsa44, 5>();
    check_filler_weight::<MlDsa65, 6>();
    check_filler_weight::<MlDsa87, 6>();
}

fn check_filler_weight<P: Boundary<N>, const N: usize>() {
    let windows = filler_windows::<P, N>();
    assert_eq!(windows, P::WINDOWS);
    let layout = &P::LAYOUT;
    for slice in 0..layout.cube_slices {
        let slice_point: Vec<Ext2> = (0..layout.slice_bits)
            .map(|bit| Ext2::from_u64(((slice >> bit) & 1) as u64))
            .collect();
        let descriptor = &layout.roster[slice];
        for i in 0..RING_COEFFICIENTS {
            let point: Vec<Ext2> = (0..8)
                .map(|bit| Ext2::from_u64(((i >> bit) & 1) as u64))
                .collect();
            let filler = slice < layout.live_slices && i >= descriptor.payload_bits_per_record;
            let expected = if filler { Ext2::one() } else { Ext2::zero() };
            assert_eq!(
                filler_weight(&windows, &slice_point, &point),
                expected,
                "slice={slice} i={i}"
            );
        }
    }
}

pub(super) const BOUNDARY_RECORDS: usize = 256;

pub(super) fn boundary_points<P: ParamSet>() -> LinearPoints {
    use dovetail_proof::field::Gf128;
    LinearPoints {
        r_i: vec![Ext2::from_u64(2); 8],
        r_j: vec![Ext2::from_u64(3); P::BLOCK_VARIABLES],
        r_t: vec![Ext2::from_u64(5); 8],
        r_s_tau: vec![Ext2::from_u64(7); P::SAMPLER_SLOT_BITS],
        r_s_t: vec![Ext2::from_u64(11); 8],
        rho: vec![Ext2::from_u64(13); 8],
        rho_r: [Ext2::one(); DEGREE],
        r_e: vec![Ext2::from_u64(17); 6],
        r_h: vec![Gf128::new(19, 1); P::HASH_RECORD_VARIABLES + 8],
        xi: Ext2::from_u64(23),
    }
}

/// The table of the stage boundary fixture with every filler cell zero.
pub(super) fn boundary_words<P: Boundary<N>, const N: usize>() -> Vec<u64> {
    let layout = &P::LAYOUT;
    let records = BOUNDARY_RECORDS;
    let mut words = vec![0; layout.total_words(records)];
    let slack = (1 << P::SLACK_BITS) - 1;
    for t in 0..records {
        words[(layout.off_misc * records + t) * RECORD_WORDS] = slack;
    }
    // A full-payload slice with ones in its last word is a live control.
    words[layout.off_z * records * RECORD_WORDS + 3] = 1;
    if let Some(lanes) = P::STREAM_LANES {
        // Trade one slack bit for the hint at record 37.
        words[(layout.off_misc * records + 37) * RECORD_WORDS] -= 1;
        for (slice, i) in wide_cells::<P>(lanes) {
            words[(slice * records + 37) * RECORD_WORDS + i / 64] |= 1 << (i % 64);
        }
    }
    words
}

// Last live modules, both squeezes, sampler prefix and tail, and both V slices.
fn wide_cells<P: ParamSet>(lanes: [usize; 2]) -> [(usize, usize); 14] {
    let layout = &P::LAYOUT;
    let [sign, second] = lanes.map(|lane| 64 * lane);
    let last_high = second - 1;
    let hash = |q: usize| (q / 256, q % 256);
    [
        (layout.off_l - 1, 255),
        (layout.off_uh - 1, 255),
        (layout.off_h() - 1, 31),
        (layout.off_e() - 1, 47),
        (layout.off_sampler - 1, 63),
        hash(last_high),
        hash(sign),
        hash(sign + 64 + 127 * 8 + 7),
        hash(second),
        hash(second + 135 * 8 + 3),
        (layout.off_sampler + 22, 255),
        (layout.off_misc - 1, 183),
        (layout.v_slice, 209),
        (layout.v_res_slice(), 137),
    ]
}

#[test]
fn wide_masked_targets_and_terminal_match_individual_cells() {
    check_wide_cells::<MlDsa65, 6>();
    check_wide_cells::<MlDsa87, 6>();
}

fn check_wide_cells<P: Boundary<N>, const N: usize>() {
    use crate::bit_table::claims::eval_individual_weights_at_cell;
    let layout = &P::LAYOUT;
    let points = boundary_points::<P>();
    let mut beta = P::linear_array(Ext2::zero());
    for (i, slot) in beta.as_mut().iter_mut().enumerate() {
        *slot = Ext2::from_u64(i as u64 + 1);
    }
    let mut expected = P::linear_array(Ext2::zero());
    expected.as_mut()[P::F6_INDEX] = Ext2::from_u64(P::OMEGA) - eq_at_index_lsb(&points.rho, 37);
    let cells = wide_cells::<P>(P::STREAM_LANES.unwrap())
        .into_iter()
        .map(|(s, i)| (s, 37, i))
        .chain([(layout.off_z, 0, 192)]);
    for (s, t, i) in cells {
        let weights = eval_individual_weights_at_cell(layout, 8, &points, s, t, i).unwrap();
        let mut dot = Ext2::zero();
        for j in 0..P::LINEAR_CLAIMS {
            expected.as_mut()[j] += weights.as_ref()[j];
            dot += beta.as_ref()[j] * weights.as_ref()[j];
        }
        let index = (s * BOUNDARY_RECORDS + t) * 256 + i;
        let point: Vec<_> = (0..layout.log_n(8))
            .rev()
            .map(|b| Ext2::from_u64(((index >> b) & 1) as u64))
            .collect();
        let actual =
            eval_linear_weight_at_point_h_masked(layout, 8, &points, &beta, &point).unwrap();
        assert_eq!(actual, dot, "slice {s} coefficient {i}");
    }
    assert_eq!(
        boundary_targets::<P>(&boundary_words::<P, N>()).as_ref(),
        expected.as_ref()
    );
}

/// The upstream linear functionals of a table, including F8, so that a
/// mismatch of a linear target cannot account for a refusal.
pub(super) fn boundary_targets<P: ParamSet>(words: &[u64]) -> P::Linear<Ext2> {
    let points = boundary_points::<P>();
    SliceSummaries::compute_h_masked(&P::LAYOUT, BOUNDARY_RECORDS, words, &points)
        .unwrap()
        .linear_targets(&P::LAYOUT, &points)
        .unwrap()
}

/// Replay identical bytes on independent channels. Check the stage result
/// before EOF so unread bytes cannot turn an unexpected acceptance into a refusal.
pub(super) fn verify_fixture<P: Boundary<N>, const N: usize>(
    domain: &[u8],
    stream: &[u8],
    receive: &ReceiveCommitment,
    points: &LinearPoints,
    targets: &P::Linear<Ext2>,
    residue: &ResidueTieInput<'_>,
) -> Result<(), AkitaError> {
    let start = || {
        let mut channel = new_verifier_channel(domain, &[], stream).unwrap();
        receive(&mut channel).unwrap();
        channel
    };
    let mut production = start();
    let mut diagnostic = start();
    let actual = dovetail_verifier::bit_test::verify_bit_test_for::<P, N>(
        &mut production,
        BOUNDARY_RECORDS,
        points,
        targets,
        residue,
    );
    let traced =
        verify_bit_test_for::<P, N>(&mut diagnostic, BOUNDARY_RECORDS, points, targets, residue);
    match (actual, traced) {
        (Ok(a), Ok(b)) => {
            assert_eq!(a.g_point, b.g_point);
            assert_eq!(a.v_point, b.v_point);
            assert_eq!(a.g_value, b.g_value);
            assert_eq!(a.v_value, b.v_value);
            production.check_eof().unwrap();
            diagnostic.check_eof().unwrap();
            Ok(())
        }
        (Err(a), Err(b)) => {
            assert_eq!(std::mem::discriminant(&a), std::mem::discriminant(&b));
            // A challenge detects invalidation even when trailing bytes
            // alone would cause EOF to fail after an early rejection.
            assert!(production.challenge_bytes::<16>().is_err());
            assert!(diagnostic.challenge_bytes::<16>().is_err());
            assert!(production.check_eof().is_err());
            assert!(diagnostic.check_eof().is_err());
            Err(a)
        }
        (a, b) => panic!(
            "unexpected production/diagnostic results: {:?} / {:?}",
            a.err(),
            b.err()
        ),
    }
}

/// Commits `words`, proves the bit test against `targets` with `fault` and
/// runs the verifier of the stage on the proof.
fn run_boundary<P: Boundary<N>, const N: usize>(
    words: Vec<u64>,
    targets: &P::Linear<Ext2>,
    fault: BitTestFault,
) -> Result<(), AkitaError> {
    use dovetail_proof::transcript::new_prover_channel;

    let records = BOUNDARY_RECORDS;
    let points = boundary_points::<P>();
    let record_weights = vec![Ext6::ZERO; records];
    let residue = ResidueTieInput {
        record_weights: &record_weights,
        target: Ext6::ZERO,
        clear: ClearQuotients([0; DEGREE]),
    };
    let mut prover = new_prover_channel(b"filler-cells", &[]).unwrap();
    let receive = P::commit(&mut prover, &words);
    prove_bit_test_for::<P, N>(
        &mut prover,
        records,
        words,
        &points,
        targets,
        &record_weights,
        &[Ext2::zero(); DEGREE],
        fault,
    )
    .unwrap();
    verify_fixture::<P, N>(
        b"filler-cells",
        prover.narg_string(),
        &receive,
        &points,
        targets,
        &residue,
    )
}

#[test]
fn projection_caps_reject_overflowing_outputs() {
    for (mode, stage) in [
        (CapOverflowMode::PerWord, "verify_bit_test_word_cap"),
        (CapOverflowMode::PerGroup, "verify_bit_test_caps"),
    ] {
        let words = boundary_words::<MlDsa44, 5>();
        let targets = boundary_targets::<MlDsa44>(&words);
        let fault = BitTestFault {
            cap_overflow: Some(mode),
            ..BitTestFault::default()
        };
        assert!(matches!(
            run_boundary::<MlDsa44, 5>(words, &targets, fault),
            Err(AkitaError::InvalidProof)
        ));
        assert_eq!(last_bit_test_substage(), stage);
    }
}

#[test]
fn committed_filler_cell_is_refused_at_bit_test_terminal() {
    check_committed_filler::<MlDsa44, 5>();
    check_committed_filler::<MlDsa65, 6>();
    check_committed_filler::<MlDsa87, 6>();
}

fn check_committed_filler<P: Boundary<N>, const N: usize>() {
    type Case = (Option<(usize, usize, usize)>, bool);
    let records = BOUNDARY_RECORDS;
    // `None` is the table with every filler cell zero. `Some((slice, record, i))`
    // sets that one cell; the last payload cell of each window is a live
    // control, the first and the last filler cell are the forged ones.
    let mut cases: Vec<Case> = vec![(None, false)];
    for &(slice, payload) in &P::WINDOWS {
        if payload != 0 {
            cases.push((Some((slice, records - 1, payload - 1)), false));
        }
        if payload == 184 {
            cases.push((Some((slice, records / 2, 219)), true));
        }
        cases.push((Some((slice, 0, payload)), true));
        cases.push((Some((slice, records - 1, RING_COEFFICIENTS - 1)), true));
    }
    for (cell, filler) in cases {
        let mut words = boundary_words::<P, N>();
        if let Some((slice, record, i)) = cell {
            words[(slice * records + record) * RECORD_WORDS + i / 64] |= 1 << (i % 64);
        }
        let targets = boundary_targets::<P>(&words);
        let result = run_boundary::<P, N>(words, &targets, BitTestFault::default());
        if filler {
            assert!(
                matches!(result, Err(AkitaError::InvalidProof)),
                "cell {cell:?}"
            );
            assert_eq!(
                last_bit_test_substage(),
                "verify_bit_test_terminal",
                "cell {cell:?}"
            );
        } else {
            result.unwrap_or_else(|e| panic!("cell {cell:?} must be accepted: {e:?}"));
        }
    }
}

/// A cell that may hold a one must still hold a bit: on a payload cell of a
/// full slice the committed values two and minus one are refused by the
/// Boolean term, with every linear target moved to the forged table, and a
/// committed one through the same path is accepted.
#[test]
fn non_bit_live_cell_is_refused_at_bit_test_terminal() {
    check_non_bit::<MlDsa44, 5>();
    check_non_bit::<MlDsa65, 6>();
    check_non_bit::<MlDsa87, 6>();
}

fn check_non_bit<P: Boundary<N>, const N: usize>() {
    let layout = &P::LAYOUT;
    let records = BOUNDARY_RECORDS;
    let (record, i) = (3_usize, 5_usize);
    let cell_idx = (layout.off_z * records + record) * RING_COEFFICIENTS + i;
    let words = boundary_words::<P, N>();
    assert_eq!(
        (words[cell_idx / 64] >> (cell_idx % 64)) & 1,
        0,
        "the cell starts at zero"
    );
    let base = boundary_targets::<P>(&words);
    let mut with_one = words.clone();
    with_one[cell_idx / 64] |= 1 << (cell_idx % 64);
    let one = boundary_targets::<P>(&with_one);
    // The targets are linear in the table, so the table with the value
    // `delta` in the cell has the targets `base + delta * (one - base)`.
    let targets_for = |delta: i64| -> P::Linear<Ext2> {
        let scale = Ext2::lift_base(from_i64(delta));
        let mut out = P::linear_array(Ext2::zero());
        for ((slot, &b), &o) in out.as_mut().iter_mut().zip(base.as_ref()).zip(one.as_ref()) {
            *slot = b + scale * (o - b);
        }
        out
    };
    assert_eq!(targets_for(1).as_ref(), one.as_ref());
    assert_ne!(
        base.as_ref(),
        one.as_ref(),
        "the cell is read by a linear claim"
    );

    // Control: the table with the bit set, proved without any fault.
    run_boundary::<P, N>(with_one, &one, BitTestFault::default())
        .unwrap_or_else(|e| panic!("a set payload bit must be accepted: {e:?}"));
    for delta in [0_i64, 1, 2, -1] {
        let fault = BitTestFault {
            nonbit: Some(NonBitCellShift {
                cell_idx,
                delta_b: delta,
            }),
            ..BitTestFault::default()
        };
        let result = run_boundary::<P, N>(words.clone(), &targets_for(delta), fault);
        if delta == 0 || delta == 1 {
            result.unwrap_or_else(|e| panic!("value {delta} must be accepted: {e:?}"));
        } else {
            assert!(
                matches!(result, Err(AkitaError::InvalidProof)),
                "value {delta}"
            );
            assert_eq!(
                last_bit_test_substage(),
                "verify_bit_test_terminal",
                "value {delta}"
            );
        }
    }
}

/// Reference slice contraction in straightforward `Ext2` arithmetic (bit by bit,
/// no delayed sums, no limb splitting).
fn contract_residue_slice_reference(s_words: &[u64], per_rec: &[[Ext2; DEGREE]]) -> Ext2 {
    let mut total = Ext2::zero();
    for (rec_words, r_u) in s_words.as_chunks::<RECORD_WORDS>().0.iter().zip(per_rec) {
        for u in 0..DEGREE {
            let mut weight = Ext2::zero();
            let mut pow2 = Fp::one();
            let two = Fp::from_u64(2);
            for k in 0..V_RESIDUE_BITS {
                let bit_pos = u * V_RESIDUE_BITS + k;
                let bit = (rec_words[bit_pos / 64] >> (bit_pos % 64)) & 1;
                if bit != 0 {
                    weight += r_u[u].mul_base(pow2);
                }
                pow2 *= two;
            }
            total += weight;
        }
    }
    total
}

#[test]
fn residue_tie_block_sum_matches_reference_at_exact_worst_case() {
    // Row 18 bound: 64 records * 6 coordinates = 384 terms of at most
    //   (2^23 - 1) * (2^32 - 1) = 36_028_792_719_191_045.
    //   Exact worst-case block sum:
    //   384 * (2^23 - 1) * (2^32 - 1) = 13_835_056_402_793_496_960
    //     = 0.7499999... * 2^64 (0.415 bits of headroom below 2^64).
    let x_max: u64 = (1_u64 << 23) - 1;
    let limb_max: u64 = u64::from(u32::MAX);
    let row18_bound: u64 = 384 * x_max * limb_max;
    assert_eq!(row18_bound, 13_835_056_402_793_496_960_u64);

    // Two full blocks (128 records) so that:
    // - each 64-record block hits the exact row 18 worst case, and
    // - delaying the flush to 128 records reaches 768 * x_max * limb_max
    //   = 1.5 * 2^64 > 2^64 and overflows u64.
    let records = 128_usize;
    let mut s_words = vec![0_u64; records * RECORD_WORDS];
    for rec in 0..records {
        let off = rec * RECORD_WORDS;
        s_words[off] = u64::MAX;
        s_words[off + 1] = u64::MAX;
        s_words[off + 2] = 0x3ff; // bits 0..138 all set => every xs[u] == 2^23 - 1
    }

    // Case A: valid canonical Fp values hitting u32::MAX on low limbs (l[0], l[2])
    // and high limbs (l[1], l[3]) separately.
    let max_lo_limb = Fp::from_u64(0xffff_fffe_ffff_ffff);
    assert_eq!(max_lo_limb.to_canonical_u64() as u32, u32::MAX);
    let max_hi_limb = Fp::from_u64(MODULUS - 1);
    assert_eq!((max_hi_limb.to_canonical_u64() >> 32) as u32, u32::MAX);

    for elem in [
        Ext2::new(max_lo_limb, max_lo_limb),
        Ext2::new(max_hi_limb, max_hi_limb),
        Ext2::new(max_lo_limb, max_hi_limb),
    ] {
        let per_rec = vec![[elem; DEGREE]; records];
        let per_rec_limbs: Vec<[[u32; 4]; DEGREE]> = per_rec
            .iter()
            .map(|r_u| {
                core::array::from_fn(|u| {
                    let c0 = r_u[u].c0().to_canonical_u64();
                    let c1 = r_u[u].c1().to_canonical_u64();
                    [c0 as u32, (c0 >> 32) as u32, c1 as u32, (c1 >> 32) as u32]
                })
            })
            .collect();
        let want = contract_residue_slice_reference(&s_words, &per_rec);
        check_equal_slices(&s_words, &per_rec_limbs, want);
    }

    // Case B: exact all-four-limbs worst case (every limb == 2^32 - 1, every x == 2^23 - 1)
    // over 128 records (two full 64-record blocks).
    let limbs_exact_max = vec![[[u32::MAX; 4]; DEGREE]; records];
    let blk_sum = u128::from(row18_bound);
    let tot_limb = 2 * blk_sum;
    let want_coord = Fp::from_u128(tot_limb + (tot_limb << 32));
    check_equal_slices(
        &s_words,
        &limbs_exact_max,
        Ext2::new(want_coord, want_coord),
    );
}

/// Contract the slice alone and as a group of four copies, the two shapes the prover uses.
fn check_equal_slices(slice: &[u64], per_rec_limbs: &[[[u32; 4]; DEGREE]], want: Ext2) {
    let alone: [Ext2; 1] = contract_residue_slices(slice, slice.len(), per_rec_limbs);
    assert_eq!(alone, [want]);
    let group: [Ext2; 4] = contract_residue_slices(&slice.repeat(4), slice.len(), per_rec_limbs);
    assert_eq!(group, [want; 4]);
}

#[test]
fn residue_tie_prover_slice_contraction_matches_reference() {
    check_contraction::<MlDsa44>();
    check_contraction::<MlDsa65>();
    check_contraction::<MlDsa87>();
}

fn check_contraction<P: ParamSet>() {
    let layout = &P::LAYOUT;
    let records = 128_usize;
    let mut seed = 0x1234_5678_9abc_def0_u64;
    let mut next_u64 = || -> u64 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        seed
    };

    let eq_r_rec: Vec<Ext6> = (0..records)
        .map(|_| Ext6::reduced(core::array::from_fn(|_| next_u64())))
        .collect();
    let beta_res: [Ext2; DEGREE] =
        core::array::from_fn(|_| Ext2::new(Fp::from_u64(next_u64()), Fp::from_u64(next_u64())));

    // Seven live slices cover one group of four and a remainder of three: all-zero,
    // all-ones on bits 0..138, then pseudo-random slices that differ from each other.
    const SLICES: usize = 7;
    assert!(SLICES <= layout.live_slices);
    let slice_words = records * RECORD_WORDS;
    let mut words = vec![0_u64; SLICES * slice_words];
    for rec in 0..records {
        let off1 = slice_words + rec * RECORD_WORDS;
        words[off1] = u64::MAX;
        words[off1 + 1] = u64::MAX;
        words[off1 + 2] = 0x3ff;
    }
    for word in &mut words[2 * slice_words..] {
        *word = next_u64();
    }

    let prover = ResidueTieProver::new(layout, records, &words, &eq_r_rec, &beta_res);
    let per_rec: Vec<[Ext2; DEGREE]> = eq_r_rec
        .iter()
        .map(|&e_i| {
            let lifts = factor_lifts(e_i);
            core::array::from_fn(|u| {
                let mut acc = Ext2::zero();
                for t in 0..DEGREE {
                    acc += beta_res[t].mul_base(from_i64(i64::from(lifts[t][u])));
                }
                acc
            })
        })
        .collect();
    for s in 0..SLICES {
        let want = contract_residue_slice_reference(
            &words[s * slice_words..(s + 1) * slice_words],
            &per_rec,
        );
        assert_eq!(prover.slice_m()[s], want, "slice {s}");
    }
}

#[test]
fn fp_from_u128_reduces_canonically_above_modulus_and_2_64_up_to_residue_tie_max() {
    let p = u128::from(MODULUS);
    // Largest value the residue-tie prover can pass to Fp::from_u128 at N = 2^16
    // records (1,024 blocks of 64 records, 6 coordinates, 23-bit words):
    //   - canonical field limbs: 65_536 * 6 * (2^23 - 1) * (p - 1) < 2^106
    //   - independent 32-bit limbs: tot_max + (tot_max << 32) with
    //     tot_max = 1_024 * 384 * (2^23 - 1) * (2^32 - 1) < 2^74, combined < 2^106.
    let x_max: u128 = (1_u128 << 23) - 1;
    let max_records: u128 = 1_u128 << 16;
    let canonical_prover_max = max_records * 6 * x_max * (p - 1);
    let limb_tot_max = max_records * 6 * x_max * u128::from(u32::MAX);
    let combined_limb_max = limb_tot_max + (limb_tot_max << 32);
    assert!(canonical_prover_max < (1_u128 << 106));
    assert!(combined_limb_max < (1_u128 << 106));

    let cases = [
        0_u128,
        1,
        p - 1,
        p,
        p + 1,
        2 * p - 1,
        2 * p,
        2 * p + 1,
        u128::from(u64::MAX),
        1_u128 << 64,
        (1_u128 << 64) + 1,
        (1_u128 << 64) + 59,
        canonical_prover_max - 1,
        canonical_prover_max,
        canonical_prover_max + 1,
        combined_limb_max - 1,
        combined_limb_max,
        combined_limb_max + 1,
        1_u128 << 106,
        1_u128 << 127,
        u128::MAX - 1,
        u128::MAX,
    ];
    for v in cases {
        let reduced = Fp::from_u128(v).to_canonical_u64();
        assert!(reduced < MODULUS, "non-canonical output for {v}");
        assert_eq!(u128::from(reduced), v % p, "wrong reduction for {v}");
    }
}
