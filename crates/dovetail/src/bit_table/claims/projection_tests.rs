use super::projection::{eval_projected_weight, scatter_projected_weights, visit_f3_weights_for};
use super::{eq_at_index_lsb, eq_eval, eq_table_lsb, split_binding_point, Ext2};
use crate::bit_table::test_layout::wide_layout;
use crate::params::{MlDsa65, MlDsa87, ParamSet};
use jolt_field::{One, Ring, Zero};

#[test]
fn sampler_tail_bits_have_zero_f3_weight() {
    check_sampler_tail::<MlDsa65>();
    check_sampler_tail::<MlDsa87>();
}

fn check_sampler_tail<P: ParamSet>() {
    let origin = wide_layout::<P>().sampler_start();
    let tail = origin + 23;
    let zero = Ext2::zero();
    let one = Ext2::one();
    let mut beta = vec![zero; P::LINEAR_CLAIMS];
    beta[P::F3_OFFSET + 22] = one;
    let mut plane = vec![zero; 512 * 256];
    let mut slice_basis = [zero; 512];
    slice_basis[tail] = one;
    for draw in [263, 264] {
        let mut slot_basis = [zero; 512];
        slot_basis[draw] = one;
        plane.fill(zero);
        scatter_projected_weights(
            visit_f3_weights_for::<P>(&slot_basis),
            P::F3_OFFSET,
            &beta,
            &mut plane,
        );
        for coeff in (184..256).chain([183]) {
            let want = Ext2::from_u64(u64::from(coeff == 183 && draw == 263));
            assert_eq!(plane[256 * tail + coeff], want, "draw {draw}, bit {coeff}");
            let mut coeff_basis = [zero; 256];
            coeff_basis[coeff] = one;
            for (record, terminal) in [(zero, want), (one, zero)] {
                let actual = eval_projected_weight(
                    visit_f3_weights_for::<P>(&slot_basis),
                    P::F3_OFFSET,
                    &beta,
                    &slice_basis,
                    &coeff_basis,
                    eq_eval(&[record], &[zero]),
                );
                assert_eq!(actual, terminal, "terminal at draw {draw}, bit {coeff}");
            }
        }
    }

    let point = [2, 3, 4, 5, 6, 7, 8, 9, 10].map(Ext2::from_u64);
    let slot_basis = eq_table_lsb(&point);
    let live: Vec<_> = (0..264).map(|s| eq_at_index_lsb(&point, s)).collect();
    let mut expected = vec![zero; 512 * 256];
    for column in 0..23 {
        beta.fill(zero);
        beta[P::F3_OFFSET + column] = one;
        expected.fill(zero);
        expected[256 * (origin + column)..][..256].copy_from_slice(&live[..256]);
        let start = 256 * tail + 8 * column;
        expected[start..start + 8].copy_from_slice(&live[256..]);
        plane.fill(zero);
        scatter_projected_weights(
            visit_f3_weights_for::<P>(&slot_basis),
            P::F3_OFFSET,
            &beta,
            &mut plane,
        );
        for (cell, (actual, want)) in plane.iter().zip(&expected).enumerate() {
            assert_eq!(actual, want, "column {column}, flat cell {cell}");
        }
    }
}

#[test]
fn f3_terminal_matches_physical_mle() {
    check_f3_terminal::<MlDsa65>();
    check_f3_terminal::<MlDsa87>();
}

fn check_f3_terminal<P: ParamSet>() {
    let zero = Ext2::zero();
    let one = Ext2::one();
    let mut beta = vec![zero; P::LINEAR_CLAIMS];
    for (row, weight) in beta[P::F3_OFFSET..][..23].iter_mut().zip(1..=23) {
        *row = Ext2::from_u64(weight);
    }
    let slots = eq_table_lsb(&[2, 3, 4, 5, 6, 7, 8, 9, 10].map(Ext2::from_u64));
    let mut plane = vec![zero; 512 * 256];
    scatter_projected_weights(
        visit_f3_weights_for::<P>(&slots),
        P::F3_OFFSET,
        &beta,
        &mut plane,
    );
    let slice = [3, 5, 7, 11, 13, 17, 19, 23, 29].map(Ext2::from_u64);
    let coeff = [4, 6, 8, 10, 12, 14, 16, 18].map(Ext2::from_u64);
    let coeff_weights: Vec<_> = (0..256).map(|i| eq_at_index_lsb(&coeff, i)).collect();
    let mut physical = zero;
    for (s, cells) in plane.as_chunks::<256>().0.iter().enumerate() {
        let mut inner = zero;
        for (&cell, &weight) in cells.iter().zip(&coeff_weights) {
            inner += cell * weight;
        }
        physical += eq_at_index_lsb(&slice, s) * inner;
    }
    for (z, v) in [(2, 3), (3, 4)] {
        let z = Ext2::from_u64(z);
        let v = Ext2::from_u64(v);
        let binding: Vec<_> = slice
            .iter()
            .rev()
            .chain([&v])
            .chain(coeff.iter().rev())
            .copied()
            .collect();
        assert_eq!(binding.len(), P::LAYOUT.slice_bits + 1 + 8);
        let (p, record, x) = split_binding_point(&P::LAYOUT, 1, &binding);
        let actual = eval_projected_weight(
            visit_f3_weights_for::<P>(&slots),
            P::F3_OFFSET,
            &beta,
            &eq_table_lsb(&p),
            &eq_table_lsb(&x),
            eq_eval(&[z], &record),
        );
        let expected = physical * ((one - z) * (one - v) + z * v);
        assert_eq!(actual, expected, "physical scatter MLE at record {v:?}");
    }
}

fn check_hash_terminal<I>(
    entries: impl Fn() -> I,
    offset: usize,
    beta: &[Ext2],
    oracle: impl Iterator<Item = (usize, Ext2)>,
    record_point: Ext2,
) where
    I: Iterator<Item = (usize, usize, Ext2)>,
{
    let slice = [3, 5, 7, 11, 13, 17, 19, 23, 29].map(Ext2::from_u64);
    let coeff = [4, 6, 8, 10, 12, 14, 16, 18].map(Ext2::from_u64);
    let slice_basis = eq_table_lsb(&slice);
    let coeff_basis = eq_table_lsb(&coeff);
    let mut physical = Ext2::zero();
    for (cell, weight) in oracle {
        let at_slice = eq_at_index_lsb(&slice, cell / 256);
        let at_coeff = eq_at_index_lsb(&coeff, cell % 256);
        physical += weight * at_slice * at_coeff;
    }
    for v in [0, 1, 3].map(Ext2::from_u64) {
        let actual = eval_projected_weight(
            entries(),
            offset,
            beta,
            &slice_basis,
            &coeff_basis,
            eq_eval(&[record_point], &[v]),
        );
        let one = Ext2::one();
        let expected = physical * ((one - record_point) * (one - v) + record_point * v);
        assert_eq!(actual, expected, "hash terminal at record {v:?}");
    }
}

#[test]
fn f4_weights_follow_both_squeezes() {
    check_f4::<MlDsa65>();
    check_f4::<MlDsa87>();
}

fn check_f4<P: ParamSet>() {
    use super::projection::visit_f4_weights_for;

    let [first, second] = wide_layout::<P>().stream_bits();
    let starts: Vec<_> = (first + 64..first + 1088)
        .step_by(8)
        .chain((second..second + 1088).step_by(8))
        .collect();
    let zero = Ext2::zero();
    let one = Ext2::one();
    let point = [2, 3, 4, 5, 6, 7, 8, 9, 10].map(Ext2::from_u64);
    let slots = eq_table_lsb(&point);
    let mut beta = vec![zero; P::LINEAR_CLAIMS];
    let mut mixed = beta.clone();
    let mut oracle = Vec::new();
    let mut plane = vec![zero; 512 * 256];
    let mut expected = vec![zero; plane.len()];
    let mut vertex = [zero; 512];
    let scalars = [1, 2, 3, 4, 5, 6, 7, 8].map(Ext2::from_u64);
    for (h, scalar) in scalars.into_iter().enumerate().rev() {
        beta.fill(zero);
        beta[P::F4_OFFSET + h] = one;
        let scatter = |basis: &[Ext2], dst: &mut [Ext2]| {
            scatter_projected_weights(visit_f4_weights_for::<P>(basis), P::F4_OFFSET, &beta, dst);
        };
        for draw in [128, 127, 0, 255, 256, 263] {
            plane.fill(zero);
            vertex[draw] = one;
            scatter(&vertex, &mut plane);
            assert_eq!(plane[starts[draw] + h], one, "draw {draw}, bit {h}");
            vertex[draw] = zero;
        }

        mixed[P::F4_OFFSET + h] = scalar;
        expected.fill(zero);
        for (draw, &start) in starts.iter().enumerate() {
            let weight = eq_at_index_lsb(&point, draw);
            expected[start + h] = weight;
            oracle.push((start + h, scalar * weight));
        }
        plane.fill(zero);
        scatter(&slots, &mut plane);
        for (cell, (actual, want)) in plane.iter().zip(&expected).enumerate() {
            assert_eq!(actual, want, "bit {h}, physical cell {cell}");
        }

        plane.fill(zero);
        for draw in 264..512 {
            vertex[draw] = one;
            scatter(&vertex, &mut plane);
            assert!(plane.iter().all(|&w| w == zero), "dead {draw}, bit {h}");
            vertex[draw] = zero;
        }
        let cells = starts.iter().map(|&start| start + h);
        check_hash_terminal(
            || visit_f4_weights_for::<P>(&slots),
            P::F4_OFFSET,
            &beta,
            cells.map(|cell| (cell, expected[cell])),
            Ext2::from_u64(2),
        );
    }
    check_hash_terminal(
        || visit_f4_weights_for::<P>(&slots),
        P::F4_OFFSET,
        &mixed,
        oracle.into_iter(),
        Ext2::from_u64(2),
    );
}

#[test]
fn f5_weights_follow_reverse_live_labels() {
    check_f5::<MlDsa65>(49);
    check_f5::<MlDsa87>(60);
}

fn check_f5<P: ParamSet>(tau: usize) {
    use super::super::draw_addresses::sign_word_base;
    use super::projection::{add_projected_targets, visit_f5_weights_for};

    assert_eq!(P::TAU, tau);
    let start = wide_layout::<P>().stream_bits()[0];
    let zero = Ext2::zero();
    let one = Ext2::one();
    let neg_two = -Ext2::from_u64(2);
    let mut beta = vec![zero; P::LINEAR_CLAIMS];
    beta[P::F5_INDEX] = one;
    let mut plane = vec![zero; 512 * 256];
    let mut contracted = vec![zero; plane.len()];
    contracted[sign_word_base(P::SET)..][..64].fill(one);
    let vertices = [63, tau - 1, 0, tau]
        .map(|label| std::array::from_fn(|bit| Ext2::from_u64(u64::from((label >> bit) & 1 != 0))));
    let interior = [2, 3, 4, 5, 6, 7].map(Ext2::from_u64);
    for e in vertices.into_iter().chain([interior]) {
        let labels = eq_table_lsb(&e);
        plane.fill(zero);
        scatter_projected_weights(
            visit_f5_weights_for::<P>(&labels),
            P::F5_INDEX,
            &beta,
            &mut plane,
        );

        let mut word = [zero; 64];
        for (bit, label) in (0..tau).rev().enumerate() {
            let weight = eq_at_index_lsb(&e, label);
            word[bit] = neg_two * weight;
        }
        let signs = &plane[start..start + 64];
        for (u, (&actual, &want)) in signs.iter().zip(&word).enumerate() {
            assert_eq!(actual, want, "chronological bit {u} at label point {e:?}");
        }
        let mut outside = plane[..start].iter().chain(&plane[start + 64..]);
        assert!(outside.all(|&w| w == zero));
        // With all sign bits set, the signed sum is -m(e).
        let mut mask = one;
        for label in tau..64 {
            mask -= eq_at_index_lsb(&e, label);
        }
        let mut targets = vec![zero; P::LINEAR_CLAIMS];
        add_projected_targets(
            visit_f5_weights_for::<P>(&labels),
            P::F5_INDEX,
            &contracted,
            &mut targets,
        );
        let signed = mask + targets[P::F5_INDEX];
        assert_eq!(signed, -mask, "all sign bits set at {e:?}");
        let oracle = word.into_iter().enumerate().map(|(u, w)| (start + u, w));
        check_hash_terminal(
            || visit_f5_weights_for::<P>(&labels),
            P::F5_INDEX,
            &beta,
            oracle,
            Ext2::from_u64(5),
        );
    }
}

#[test]
fn f3_target_matches_kernel_contraction_on_eight_records() {
    check_f3_target::<MlDsa65>();
    check_f3_target::<MlDsa87>();
}

fn check_f3_target<P: ParamSet>() {
    use super::projection::add_projected_targets;
    use dovetail_bit_test::simd_contract::contract_slices_groups;

    let origin = wide_layout::<P>().sampler_start();
    let tail = origin + 23;
    // (slice, record, coefficient). Bit 184 is the first tail filler bit.
    let marks = [
        (tail, 2, 55),
        (origin + 6, 5, 193),
        (tail, 2, 56),
        (tail, 5, 92),
        (tail, 5, 184),
    ];
    let mut words = vec![0_u64; 512 * 8 * 4];
    for (slice, record, bit) in marks {
        words[4 * (8 * slice + record) + bit / 64] |= 1_u64 << (bit % 64);
    }

    let z = [2, 3, 5].map(Ext2::from_u64);
    let weights = eq_table_lsb(&z);
    let slices: Vec<_> = (origin..=tail).collect();
    let groups = contract_slices_groups(&words, 8, &slices, &[&weights]).unwrap();
    let zero = Ext2::zero();
    let mut contracted = vec![zero; 512 * 256];
    for (slice, group) in slices.into_iter().zip(groups) {
        contracted[256 * slice..][..256].copy_from_slice(&group[0]);
    }

    let mut scalar = vec![zero; contracted.len()];
    for (cells, rows) in scalar
        .as_chunks_mut::<256>()
        .0
        .iter_mut()
        .zip(words.as_chunks::<32>().0)
    {
        for (row, &weight) in rows.as_chunks::<4>().0.iter().zip(&weights) {
            for (bit, cell) in cells.iter_mut().enumerate() {
                if row[bit / 64] & (1_u64 << (bit % 64)) != 0 {
                    *cell += weight;
                }
            }
        }
    }

    let mut beta = vec![zero; P::LINEAR_CLAIMS];
    for (entry, value) in beta[P::F3_OFFSET..][..23].iter_mut().zip(1..=23) {
        *entry = Ext2::from_u64(value);
    }
    let dot = |a: &[Ext2], b: &[Ext2]| a.iter().zip(b).fold(zero, |sum, (&x, &y)| sum + x * y);
    // Dead vertex 392 would read filler bit 184 for accept. Then mix all live draws.
    for coords in [[0, 0, 0, 1, 0, 0, 0, 1, 1], [2; 9]] {
        let point = coords.map(Ext2::from_u64);
        let slots = eq_table_lsb(&point);
        let mut targets = vec![zero; P::LINEAR_CLAIMS];
        add_projected_targets(
            visit_f3_weights_for::<P>(&slots),
            P::F3_OFFSET,
            &contracted,
            &mut targets,
        );
        let mut scatter = vec![zero; scalar.len()];
        scatter_projected_weights(
            visit_f3_weights_for::<P>(&slots),
            P::F3_OFFSET,
            &beta,
            &mut scatter,
        );
        assert_eq!(dot(&beta, &targets), dot(&scatter, &scalar), "scatter dot");

        for (column, &target) in targets[9..32].iter().enumerate() {
            let mut expected = zero;
            for draw in 0..264 {
                let address = if draw < 256 {
                    (origin + column, draw)
                } else {
                    (tail, 8 * column + (draw - 256))
                };
                for (slice, record, bit) in marks {
                    if address == (slice, bit) {
                        expected += eq_at_index_lsb(&point, draw) * eq_at_index_lsb(&z, record);
                    }
                }
            }
            assert_eq!(target, expected, "column {column}, slot point {coords:?}");
        }
    }
}
