use super::*;
use crate::bit_table::layout::mldsa44::LAYOUT_ROUNDS_12;
use crate::params::{MlDsa65, MlDsa87};
use dovetail_proof::field::{Fp, MODULUS};

fn ext(seed: u64) -> Ext2 {
    let a = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def0;
    let b = seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0xfedc_ba98_7654_3210;
    Ext2::new(Fp::from_u64(a % MODULUS), Fp::from_u64(b % MODULUS))
}

fn bits_msb(value: usize, width: usize) -> Vec<Ext2> {
    (0..width)
        .rev()
        .map(|bit| Ext2::from_u64(((value >> bit) & 1) as u64))
        .collect()
}

fn coords(n: usize, seed: u64) -> Vec<Ext2> {
    (0..n).map(|i| ext(seed + i as u64)).collect()
}

fn points<P: ParamSet>(layout: &TableLayout<P>, log_records: usize) -> LinearPoints {
    let vars =
        BRIDGE_FIRST_BITS + (log_records - BRIDGE_LOW_RECORD_BITS) + layout.h_cube_slice_bits;
    let r_h = (0..vars as u64)
        .map(|i| Gf128::new(i + 1, 3 * i + 7))
        .collect();
    let (module_bits, slot_bits) = crate::bit_table::test_layout::point_widths::<P>();
    LinearPoints {
        r_i: coords(COEFF_BITS, 10),
        r_j: coords(module_bits, 30),
        r_t: coords(log_records, 50),
        r_s_tau: coords(slot_bits, 90),
        r_s_t: coords(log_records, 120),
        rho: coords(log_records, 160),
        rho_r: std::array::from_fn(|i| ext(200 + i as u64)),
        r_e: coords(SIGN_INDEX_BITS, 220),
        r_h,
        xi: ext(300),
    }
}

#[test]
fn f1_f2_f6_weights_sit_on_their_own_roster_slices_only() {
    check(&LAYOUT_ROUNDS_12);
    check(&MlDsa65::LAYOUT);
    check(&MlDsa87::LAYOUT);
}

fn check<P: ParamSet>(layout: &TableLayout<P>) {
    let log = 6_usize;
    let pts = points(layout, log);
    let mut beta = P::linear_array(Ext2::zero());
    for k in (F1_OFFSET..P::F3_OFFSET).chain([P::F6_INDEX]) {
        beta.as_mut()[k] = ext(400 + k as u64);
    }
    let dense = build_group_slice_weights(layout, &pts, beta.as_ref());
    let mut nonzero = 0_usize;
    for slice in 0..layout.cube_slices {
        for (t, i) in [(0_usize, 0_usize), (37, 201), (63, 6)] {
            let each = eval_individual_weights_at_cell(layout, log, &pts, slice, t, i).unwrap();
            let mut f1_f2 = Ext2::zero();
            for k in F1_OFFSET..P::F3_OFFSET {
                f1_f2 += beta.as_ref()[k] * each.as_ref()[k];
            }
            let all = f1_f2 + beta.as_ref()[P::F6_INDEX] * each.as_ref()[P::F6_INDEX];

            // The verifier takes the Boolean binding point in MSB-first order.
            let mut p = bits_msb(slice, layout.slice_bits);
            p.extend(bits_msb(t, log));
            p.extend(bits_msb(i, COEFF_BITS));
            let got = eval_linear_weight_at_point(layout, log, &pts, &beta, &p).unwrap();
            assert_eq!(got, all, "closed form, slice {slice} t {t} i {i}");

            // Dense group 0 carries F1 and F2 with their record factor removed.
            let cell = slice * RING_COEFFICIENTS + i;
            assert_eq!(
                eq_at_index_lsb(&pts.r_t, t) * dense[0][cell],
                f1_f2,
                "dense table, slice {slice} t {t} i {i}"
            );
            nonzero += usize::from(got != Ext2::zero());
        }
    }
    assert!(nonzero > 0);
}
