use super::*;
use crate::bit_table::layout::{
    mldsa44::{
        LAYOUT_ROUNDS_12, L_BIT_WEIGHTS, MODULE_K, MODULE_L, SLACK_BIT_WEIGHTS, W1_BITS_PER_COEFF,
        Z_BIT_WEIGHTS,
    },
    RECORD_WORDS,
};
use crate::params::{MlDsa44, MlDsa65, MlDsa87};
use dovetail_mldsa::ParameterSet;

const LOG_RECORDS: usize = BRIDGE_LOW_RECORD_BITS;
const RECORDS: usize = 1 << LOG_RECORDS;
const PROBES: [usize; 3] = [0, 37, RECORDS - 1];
const CLOSED_FORM_POSITIONS: [usize; 6] = [0, 1, 6, 127, 128, RING_COEFFICIENTS - 1];

fn points<P: ParamSet>(layout: &TableLayout<P>) -> LinearPoints {
    // Distinct non-Boolean coordinates keep every live equality factor nonzero.
    let coords = |len: usize, start: u64| -> Vec<_> {
        (0..len).map(|i| Ext2::from_u64(start + i as u64)).collect()
    };
    let (module_bits, slot_bits) = crate::bit_table::test_layout::point_widths::<P>();
    LinearPoints {
        r_i: coords(COEFF_BITS, 2),
        r_j: coords(module_bits, 13),
        r_t: coords(LOG_RECORDS, 23),
        r_s_tau: coords(slot_bits, 31),
        r_s_t: coords(LOG_RECORDS, 41),
        rho: coords(LOG_RECORDS, 53),
        rho_r: std::array::from_fn(|i| Ext2::from_u64(67 + i as u64)),
        r_e: coords(SIGN_INDEX_BITS, 79),
        r_h: (0..COEFF_BITS + LOG_RECORDS + layout.h_cube_slice_bits)
            .map(|i| Gf128::new(2 + i as u64, 1))
            .collect(),
        xi: Ext2::from_u64(89),
    }
}

fn one_hot<P: ParamSet>(claim: usize) -> P::Linear<Ext2> {
    let mut beta = P::linear_array(Ext2::zero());
    beta.as_mut()[claim] = Ext2::one();
    beta
}

fn verifier_cell<P: ParamSet>(
    layout: &TableLayout<P>,
    points: &LinearPoints,
    beta: &P::Linear<Ext2>,
    slice: usize,
    t: usize,
    i: usize,
) -> Ext2 {
    let index = ((slice * RECORDS + t) << COEFF_BITS) | i;
    let binding: Vec<_> = (0..layout.log_n(LOG_RECORDS))
        .rev()
        .map(|bit| Ext2::from_u64(((index >> bit) & 1) as u64))
        .collect();
    eval_linear_weight_at_point(layout, LOG_RECORDS, points, beta, &binding).unwrap()
}

fn late_f7(points: &LinearPoints, residue: bool, t: usize, i: usize) -> Ext2 {
    let (width, scale) = if residue {
        (V_RESIDUE_BITS, 1)
    } else {
        (V_BITS_PER_ROW, Q_MODULUS)
    };
    if i >= QUOTIENT_ROWS * width {
        return Ext2::zero();
    }
    eq_at_index_lsb(&points.rho, t)
        * points.rho_r[i / width]
        * Ext2::from_u64(scale)
        * Ext2::from_u64(1 << (i % width))
}

fn slack_mask<P: ParamSet>() -> u64 {
    let bits = match P::SET {
        ParameterSet::MlDsa44 => SLACK_BIT_WEIGHTS.len(),
        ParameterSet::MlDsa65 => 6,
        ParameterSet::MlDsa87 => 7,
    };
    (1 << bits) - 1
}

fn check_late_targets<P: ParamSet>(layout: &TableLayout<P>, pts: &LinearPoints) {
    // Put all slack bits in every record. Their sum is OMEGA at any rho.
    let mut words = vec![0; layout.total_words(RECORDS)];
    for t in 0..RECORDS {
        words[(layout.off_misc * RECORDS + t) * RECORD_WORDS] = slack_mask::<P>();
    }
    // Full contractions keep late cells visible even if the sparse group list omits them.
    let targets = |words: &[u64]| {
        SliceSummaries::unmasked(layout, RECORDS, words, pts)
            .unwrap()
            .linear_targets(layout, pts)
            .unwrap()
    };
    let baseline = targets(&words);
    let mut want = P::linear_array(Ext2::zero());
    for slice in [layout.v_slice, layout.v_slice + 1] {
        for t in PROBES {
            for i in 0..RING_COEFFICIENTS {
                let word = (slice * RECORDS + t) * RECORD_WORDS + i / 64;
                words[word] = 1_u64 << (i % 64);
                let actual = targets(&words);
                words[word] = 0;
                want.as_mut().copy_from_slice(baseline.as_ref());
                want.as_mut()[P::F7_INDEX] += late_f7(pts, slice != layout.v_slice, t, i);
                assert_eq!(
                    actual.as_ref(),
                    want.as_ref(),
                    "late targets at {slice} {t} {i}"
                );
            }
        }
    }
}

#[test]
fn late_pair_carries_only_f7() {
    check_late_pair(false);
}

#[test]
#[ignore = "all late positions for every batching vector"]
fn late_pair_carries_only_f7_every_position() {
    check_late_pair(true);
}

fn check_late_pair(every_position: bool) {
    check_late_pair_for(&LAYOUT_ROUNDS_12, every_position);
    check_late_pair_for(&MlDsa65::LAYOUT, every_position);
    check_late_pair_for(&MlDsa87::LAYOUT, every_position);
}

fn check_late_pair_for<P: ParamSet>(layout: &TableLayout<P>, every_position: bool) {
    let pts = points(layout);
    check_late_targets(layout, &pts);
    let words = vec![0; layout.total_words(RECORDS)];
    for isolated in (F1_OFFSET..P::LINEAR_CLAIMS).map(Some).chain([None]) {
        let beta = isolated.map_or_else(|| P::linear_array(Ext2::one()), one_hot::<P>);
        let all_positions = every_position || beta.as_ref()[P::F7_INDEX] != Ext2::zero();
        let summaries = SliceSummaries::unmasked(layout, RECORDS, &words, &pts).unwrap();
        let prover = LinearProver::from_summaries(layout, LOG_RECORDS, summaries, &pts, &beta);
        for slice in [layout.v_slice, layout.v_slice + 1] {
            for t in PROBES {
                let mut nonzero = false;
                for i in 0..RING_COEFFICIENTS {
                    let f7 = late_f7(&pts, slice != layout.v_slice, t, i);
                    let want = beta.as_ref()[P::F7_INDEX] * f7;
                    let dense = prover.dense_weight(slice, t, i);
                    assert_eq!(dense, want, "dense {isolated:?} {slice} {t} {i}");
                    if all_positions || CLOSED_FORM_POSITIONS.contains(&i) {
                        let closed = verifier_cell(layout, &pts, &beta, slice, t, i);
                        assert_eq!(closed, want, "closed {isolated:?} {slice} {t} {i}");
                        nonzero |= closed != Ext2::zero();
                    }
                }
                assert_eq!(nonzero, beta.as_ref()[P::F7_INDEX] != Ext2::zero());
            }
        }
    }

    // Move only the slack base. The F6 zero check must catch its first bit on V.
    let mut shifted = *layout;
    shifted.off_misc = layout.v_slice;
    let beta = one_hot::<P>(P::F6_INDEX);
    let dense = build_group_slice_weights(&shifted, &pts, beta.as_ref());
    let slice = layout.v_slice;
    let actual = eq_at_index_lsb(&pts.rho, 0) * dense[2][slice * RING_COEFFICIENTS];
    let closed = verifier_cell(&shifted, &pts, &beta, slice, 0, 0);
    let want = beta.as_ref()[P::F7_INDEX] * late_f7(&pts, false, 0, 0);
    let mismatch_found = actual == closed && actual != want;
    assert!(mismatch_found, "shifted F6 slack at slice {slice}");
}

// Record-independent factor for one claim. Scatter forward from live modules and planes.
// This oracle deliberately restates the F1/F2 loops independently.
fn roster_weights<P: ParamSet>(
    layout: &TableLayout<P>,
    points: &LinearPoints,
    claim: usize,
) -> Vec<Ext2> {
    let mut weights = vec![Ext2::zero(); layout.cube_slices * RING_COEFFICIENTS];
    let eq_i: Vec<_> = (0..RING_COEFFICIENTS)
        .map(|i| eq_at_index_lsb(&points.r_i, i))
        .collect();
    // Wide digit widths and shortened top weights from specs/mldsa-digit-range.md.
    // Keep these independent of the marker weights used by the scatter.
    let response =
        |top| -> [u64; 20] { std::array::from_fn(|i| if i == 19 { top } else { 1 << i }) };
    let z65 = response(523_895);
    let z87 = response(524_047);
    let wide_l: [u64; 18] = std::array::from_fn(|i| if i == 17 { 130_816 } else { 1 << i });
    let (rows, columns, high, z, low): (_, _, _, &[u64], &[u64]) = match P::SET {
        ParameterSet::MlDsa44 => (
            MODULE_K,
            MODULE_L,
            W1_BITS_PER_COEFF,
            &Z_BIT_WEIGHTS,
            &L_BIT_WEIGHTS,
        ),
        ParameterSet::MlDsa65 => (6, 5, 4, &z65, &wide_l),
        ParameterSet::MlDsa87 => (8, 7, 4, &z87, &wide_l),
    };
    let live = if claim == F1_OFFSET { columns } else { rows };
    for j in 0..live {
        let selector = eq_at_index_lsb(&points.r_j, j);
        if claim < F2_OFFSET {
            let (base, planes): (usize, &[u64]) = match claim - F1_OFFSET {
                0 => (layout.off_z, z),
                1 => (layout.off_l, low),
                2 => (layout.off_uh, &[1]),
                3 => (layout.off_uh + rows, &[1]),
                4 => (layout.off_uh + 2 * rows, &[1]),
                _ => unreachable!(),
            };
            for (bit, &weight) in planes.iter().enumerate() {
                let slice = base + j * planes.len() + bit;
                for (i, &ei) in eq_i.iter().enumerate() {
                    let cell = slice * RING_COEFFICIENTS + i;
                    weights[cell] = selector * ei * Ext2::from_u64(weight);
                }
            }
        } else {
            for (ic, &ei) in eq_i.iter().enumerate() {
                let coeff = j * RING_COEFFICIENTS + ic;
                let cell = coeff * high + (claim - F2_OFFSET);
                weights[cell] = selector * ei;
            }
        }
    }
    weights
}

#[test]
fn wide_module_point_breaks_live_support_and_reaches_late_slice() {
    let layout = &LAYOUT_ROUNDS_12;
    let mut wide = points(layout);
    wide.r_j.push(Ext2::from_u64(17));
    assert_eq!(layout.l_slice(5, 8), layout.v_slice);
    for claim in F1_OFFSET..MlDsa44::F3_OFFSET {
        let beta = one_hot::<MlDsa44>(claim);
        let dense = build_group_slice_weights(layout, &wide, &beta);
        let roster = roster_weights(layout, &wide, claim);
        // Both use the same three-coordinate selector on the four live modules.
        assert!(
            dense[0]
                .iter()
                .zip(&roster)
                .any(|(&w, &live)| w != Ext2::zero() && live == Ext2::zero()),
            "wide support for claim {claim}"
        );
        if claim == F1_OFFSET + 1 {
            let low = dense[0][layout.v_slice * RING_COEFFICIENTS];
            let closed = verifier_cell(layout, &wide, &beta, layout.v_slice, 0, 0);
            assert_ne!(closed, Ext2::zero());
            assert_eq!(closed, eq_at_index_lsb(&wide.r_t, 0) * low);
        }
    }
}

fn check_target_cells<P: ParamSet>(
    layout: &TableLayout<P>,
    pts: &LinearPoints,
    rosters: &[Vec<Ext2>],
    on_support: [usize; 3],
) {
    // F6 requires a hint sum of OMEGA. Select record 1 for F6 and give it all slack bits.
    // The three probe records are distinct from 1, including when the probe is a hint bit.
    let mut pts = pts.clone();
    pts.rho.fill(Ext2::zero());
    pts.rho[0] = Ext2::one();
    let mut words = vec![0; layout.total_words(RECORDS)];
    words[(layout.off_misc * RECORDS + 1) * RECORD_WORDS] = slack_mask::<P>();
    let baseline = compute_linear_targets(layout, RECORDS, &words, &pts).unwrap();
    assert!(baseline.as_ref()[F1_OFFSET..P::F3_OFFSET]
        .iter()
        .all(|&v| v == Ext2::zero()));
    let last = on_support[2];
    for (t, on) in PROBES.into_iter().zip(on_support) {
        for cell in [on, last + 1, layout.v_slice * RING_COEFFICIENTS] {
            let slice = cell / RING_COEFFICIENTS;
            let i = cell % RING_COEFFICIENTS;
            let word = (slice * RECORDS + t) * RECORD_WORDS + i / 64;
            words[word] |= 1_u64 << (i % 64);
            let targets = compute_linear_targets(layout, RECORDS, &words, &pts).unwrap();
            words[word] = 0;
            let record = eq_at_index_lsb(&pts.r_t, t);
            for (claim, roster) in rosters.iter().enumerate() {
                let delta = targets.as_ref()[claim] - baseline.as_ref()[claim];
                let want = record * roster[cell];
                assert_eq!(delta, want, "{claim} {slice} {t} {i}");
            }
        }
    }
}

#[test]
fn f1_f2_live_roster_support() {
    check_live_roster(false);
}

#[test]
#[ignore = "all closed-form positions for every live claim"]
fn f1_f2_live_roster_support_every_position() {
    check_live_roster(true);
}

fn check_live_roster(every_position: bool) {
    check_live_roster_for(&LAYOUT_ROUNDS_12, every_position);
    check_live_roster_for(&MlDsa65::LAYOUT, every_position);
    check_live_roster_for(&MlDsa87::LAYOUT, every_position);
}

fn check_live_roster_for<P: ParamSet>(layout: &TableLayout<P>, every_position: bool) {
    let pts = points(layout);
    let rosters: Vec<_> = (0..P::F3_OFFSET)
        .map(|claim| roster_weights(layout, &pts, claim))
        .collect();
    for (claim, roster) in rosters.iter().enumerate() {
        let beta = one_hot::<P>(claim);
        let dense = build_group_slice_weights(layout, &pts, beta.as_ref());
        let mut support = Vec::new();
        for (cell, &weight) in roster.iter().enumerate() {
            assert_eq!(dense[0][cell], weight, "dense {claim} {cell}");
            assert_eq!(dense[1][cell], Ext2::zero(), "group 1 {claim} {cell}");
            assert_eq!(dense[2][cell], Ext2::zero(), "group 2 {claim} {cell}");
            if weight != Ext2::zero() {
                support.push(cell);
            }
        }
        let last = support[support.len() - 1];
        let on_support = [support[0], support[support.len() / 2], last];
        check_target_cells(layout, &pts, &rosters, on_support);

        let check_closed = |slice: usize, t: usize, i: usize| {
            let want = eq_at_index_lsb(&pts.r_t, t) * roster[slice * RING_COEFFICIENTS + i];
            let closed = verifier_cell(layout, &pts, &beta, slice, t, i);
            assert_eq!(closed, want, "closed {claim} {slice} {t} {i}");
        };
        if every_position {
            for slice in 0..layout.cube_slices {
                for t in PROBES {
                    for i in 0..RING_COEFFICIENTS {
                        check_closed(slice, t, i);
                    }
                }
            }
            continue;
        }
        for slice in 0..layout.cube_slices {
            for i in [0, RING_COEFFICIENTS - 1] {
                check_closed(slice, PROBES[0], i);
            }
        }
        // Each live module has the same number of cells and spans whole slices.
        let [first, middle, last] = on_support.map(|cell| cell / RING_COEFFICIENTS);
        let v = layout.v_slice;
        for slice in [first, middle, last, last + 1, v, v + 1] {
            for t in PROBES {
                for i in CLOSED_FORM_POSITIONS {
                    check_closed(slice, t, i);
                }
            }
        }
    }
}
