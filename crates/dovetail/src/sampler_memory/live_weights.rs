//! Reference calculations and checks for the shared live-slot weights.

use dovetail_mldsa::ParameterSet;
use dovetail_proof::field::Ext2;
pub(super) use dovetail_protocol::sampler::live_weights::{live_eq_weight, live_strict_prefix};
use jolt_field::{One, Zero};

#[cfg(test)]
/// Returns (slot width, live draws) for the sampler's squeeze budget.
#[must_use]
pub const fn live_slot_domain(set: ParameterSet) -> (usize, usize) {
    let live = crate::live_draws(set);
    (live.next_power_of_two().ilog2() as usize, live)
}

// Use the inclusive bound so the full cube also fits in the point width.
fn last_live(width: usize, n: usize) -> usize {
    let last = n.checked_sub(1).expect("at least one live draw");
    assert!(last.bit_width() as usize <= width);
    last
}

#[cfg(test)]
/// Sum of the equality basis at `x` over destinations below `n`.
#[must_use]
pub fn live_indicator(n: usize, x: &[Ext2]) -> Ext2 {
    let one = Ext2::one();
    let mut last = last_live(x.len(), n);
    let mut live = one;
    // Extend the low-bit interval by one high bit. A zero in the bound
    // keeps its low-bit interval in half zero. A one admits all of half
    // zero and that interval in half one. For 264 = 256 + 8 this gives
    // (1-x[8]) + x[8] * product(1-x[i], i=3..7 inclusive).
    for &bit in x {
        let zero = one - bit;
        live = if last & 1 == 0 {
            zero * live
        } else {
            zero + bit * live
        };
        last >>= 1;
    }
    live
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
    use crate::sampler_memory::field_ops::ext_i64;
    use crate::sampler_memory::field_ops::{eq_point, lt_point};
    #[cfg(feature = "prover")]
    use crate::sampler_memory::Shape;
    use dovetail_proof::field::Fp;
    use jolt_field::Ring;

    pub(in crate::sampler_memory) fn vertex(width: usize, slot: usize) -> Vec<Ext2> {
        (0..width)
            .map(|i| ext_i64(((slot >> i) & 1) as i64))
            .collect()
    }

    fn point(width: usize, seed: i64) -> Vec<Ext2> {
        (0..width)
            .map(|i| {
                let k = seed + i as i64;
                Ext2::new(Fp::from_i64(2 + k * k), Fp::from_i64(3 + k))
            })
            .collect()
    }

    pub(in crate::sampler_memory) fn basis(x: &[Ext2], slot: usize) -> Ext2 {
        x.iter().enumerate().fold(Ext2::one(), |weight, (i, &v)| {
            let factor = if (slot >> i) & 1 == 0 {
                Ext2::one() - v
            } else {
                v
            };
            weight * factor
        })
    }

    // Enumerate the cube on each axis. Only t < d < n contributes to L.
    fn dense(n: usize, y: &[Ext2], c: &[Ext2]) -> [Ext2; 3] {
        let size = 1 << c.len();
        let sources: Vec<_> = (0..size).map(|t| basis(y, t)).collect();
        let mut weights = [Ext2::zero(); 3];
        for d in 0..size {
            if d < n {
                let dest = basis(c, d);
                weights[0] += sources[d];
                weights[1] += sources[d] * dest;
                for &source in &sources[..d] {
                    weights[2] += source * dest;
                }
            }
        }
        weights
    }

    fn check(n: usize, y: &[Ext2], c: &[Ext2]) {
        let actual = [
            live_indicator(n, y),
            live_eq_weight(n, y, c),
            live_strict_prefix(n, y, c),
        ];
        assert_eq!(actual, dense(n, y, c));
    }

    #[test]
    fn boolean_slots() {
        for t in 0..16 {
            for d in 0..16 {
                check(10, &vertex(4, t), &vertex(4, d));
            }
        }
        // All 512 Boolean sources against one fixed non-Boolean destination.
        let c = point(9, 31);
        for t in 0..512 {
            check(264, &vertex(9, t), &c);
        }
    }

    #[test]
    fn extension_points_and_full_cube() {
        for (width, n) in [(4, 10), (9, 264)] {
            for seed in 0..20 {
                let y = point(width, 2 * seed);
                let c = point(width, 2 * seed + 1);
                check(n, &y, &c);
                let size = 1 << width;
                assert_eq!(live_indicator(size, &y), Ext2::one());
                assert_eq!(live_eq_weight(size, &y, &c), eq_point(&y, &c));
                assert_eq!(live_strict_prefix(size, &y, &c), lt_point(&y, &c));
            }
        }
        for width in 0..=4 {
            for n in 1..=(1 << width) {
                check(n, &point(width, 9), &point(width, 4));
            }
        }
    }

    #[test]
    fn wrong_live_count_includes_first_padding_slot() {
        let padding = vertex(9, 264);
        let expected = dense(264, &padding, &padding);
        assert_ne!(live_indicator(265, &padding), expected[0]);
        assert_ne!(live_eq_weight(265, &padding, &padding), expected[1]);
        let source = vertex(9, 263);
        assert_ne!(
            live_strict_prefix(265, &source, &padding),
            dense(264, &source, &padding)[2]
        );
    }

    // Delay the penultimate accept to control completion. Once the counter
    // reaches zero, the writer accepts every byte on the next draw.
    fn record(n: usize, tau: usize, last: usize, j: usize) -> Vec<(usize, bool)> {
        let mut accepted = 0;
        let mut cells = Vec::with_capacity(n);
        for t in 0..n {
            let active = accepted < tau;
            let counter = if active { tau - 1 - accepted } else { 63 };
            let byte = if (j..j + tau - 2).contains(&t) || t + 1 >= last {
                j
            } else {
                255
            };
            let accept = active && byte <= 255 - counter;
            if accept {
                accepted += 1;
                if accepted == tau {
                    assert_eq!(t, last);
                }
            }
            cells.push((counter, accept));
        }
        assert_eq!(accepted, tau);
        cells
    }

    fn check_counter(c: &[Ext2], cells: &[(usize, bool)], tau: usize, flipped: bool) {
        let n = cells.len();
        let mut prior = 0;
        let mut literal = Ext2::zero();
        let mut repaired = Ext2::zero();
        let mut direct = Ext2::zero();
        let mut mass = Ext2::zero();
        for t in 0..(1 << c.len()) {
            // Unstored tail columns evaluate to zero at Boolean slots.
            let (counter, accept) = cells.get(t).copied().unwrap_or((0, false));
            let y = vertex(c.len(), t);
            let inactive = i64::from(counter == 63);
            let local = ext_i64(counter as i64 - 64 * inactive - (tau as i64 - 1));
            let cell = live_eq_weight(n, c, &y) * local;
            let a = ext_i64(i64::from(accept));
            literal += cell + lt_point(&y, c) * a;
            repaired += cell + live_strict_prefix(n, &y, c) * a;
            if t < n {
                let dest = basis(c, t);
                direct += dest * (local + ext_i64(prior));
                mass += dest;
                prior += i64::from(accept);
            }
        }
        assert_eq!(repaired, direct);
        if flipped {
            // Clearing the low bit of 63 changes i - 64D by 63.
            // Setting it on the last accepting slot changes i by one.
            let delta = if cells[n - 1].1 { 1 } else { 63 };
            let weight = basis(c, n - 1);
            assert_eq!(repaired, ext_i64(delta) * weight);
            if weight != Ext2::zero() {
                assert_ne!(repaired, Ext2::zero());
            }
        } else {
            assert_eq!(repaired, Ext2::zero());
            assert_eq!(literal, ext_i64(tau as i64) * (Ext2::one() - mass));
        }
    }

    #[test]
    fn completed_records_and_last_live_counter_bit() {
        fn compact_case<P: ParamSet>(tau: usize, late: bool) -> (usize, usize, usize, bool) {
            let (width, n) = live_slot_domain(P::SET);
            assert_eq!((width, n), (9, 264));
            assert_eq!((width, n), (P::SAMPLER_SLOT_BITS, P::LIVE_DRAWS));
            // Two squeeze blocks of 136 bytes, less the eight-byte sign word.
            assert_eq!(n + 8, P::SET.challenge_blocks() * 136);
            assert_eq!(P::SET.params().tau() as usize, tau);
            (width, n, tau, late)
        }

        assert_eq!(live_slot_domain(MlDsa44::SET), (7, 128));
        assert_eq!(
            live_slot_domain(MlDsa44::SET),
            (MlDsa44::SAMPLER_SLOT_BITS, MlDsa44::SAMPLER_SLOTS_PADDED)
        );
        for (width, n, tau, late) in [
            (4, 10, 3, false),
            (4, 10, 3, true),
            compact_case::<MlDsa65>(49, false),
            compact_case::<MlDsa87>(60, true),
        ] {
            // With every coordinate 3, the two live subcubes have total
            // mass -2 + 3*(-2)^2 for 10, or -2 + 3*(-2)^5 for 264.
            let c = vec![ext_i64(3); width];
            let off_cube_mass = (0..n).fold(Ext2::zero(), |sum, t| sum + basis(&c, t));
            assert_ne!(off_cube_mass, Ext2::one());
            let points = [
                vertex(width, n - 1),
                vertex(width, n),
                vertex(width, (1 << width) - 1),
                c,
            ];
            for j in 0..4 {
                let last = if late { n - 1 } else { j + tau - 1 };
                let mut cells = record(n, tau, last, j);
                for dest in &points {
                    check_counter(dest, &cells, tau, false);
                }
                cells[n - 1].0 ^= 1;
                for dest in &points {
                    check_counter(dest, &cells, tau, true);
                }
            }
        }
    }

    #[cfg(feature = "prover")]
    mod slot_reference;

    #[cfg(feature = "prover")]
    #[test]
    fn compact_rounds_and_terminals_match_dense_folds() {
        check_compact_rounds::<MlDsa65, { MlDsa65::SEED_BYTES }>();
        check_compact_rounds::<MlDsa87, { MlDsa87::SEED_BYTES }>();
    }

    #[cfg(feature = "prover")]
    fn check_compact_rounds<P: ParamSet, const SEED: usize>() {
        use crate::sampler_memory::layout::PieceLayout;
        for layout in [PieceLayout::two_bit(), PieceLayout::three_three_two()] {
            let w = slot_reference::prepared::<P, SEED>(layout);
            let points = [
                (vertex(9, 263), vertex(9, 263), vertex(9, 511)),
                (vertex(9, 264), vertex(9, 264), vertex(9, 263)),
                (vertex(9, 511), vertex(9, 511), vertex(9, 264)),
                (point(9, 82), point(9, 40), point(9, 10)),
                (point(9, 83), vertex(9, 264), vertex(9, 511)),
            ];
            for (y, cell, memory) in points {
                let mut ch = slot_reference::challenges(&w.layout);
                ch.r_c_slot = cell;
                ch.r_prime_slot = memory;
                slot_reference::run(&w, &ch, &y, point(1, 97)[0]);
            }
        }
    }

    #[cfg(feature = "prover")]
    #[test]
    fn inactive_counter_flip_changes_counter_terminal() {
        check_inactive_counter_flip::<MlDsa65, { MlDsa65::SEED_BYTES }>();
        check_inactive_counter_flip::<MlDsa87, { MlDsa87::SEED_BYTES }>();
    }

    #[cfg(feature = "prover")]
    fn check_inactive_counter_flip<P: ParamSet, const SEED: usize>() {
        use crate::sampler_memory::layout::PieceLayout;
        let mut w = slot_reference::prepared::<P, SEED>(PieceLayout::two_bit());
        let ch = slot_reference::isolated(false);
        let y = vertex(9, 263);
        let (initial, honest) = slot_reference::run(&w, &ch, &y, Ext2::zero());
        assert_eq!(initial, Ext2::zero());
        let tau = i64::try_from(P::TAU).expect("at most sixty accepts");
        assert_eq!(honest, ext_i64(-tau));
        assert_eq!(w.bits[0][263], 1);
        w.bits[0][263] = 0;
        w.recompute_products();
        let (false_sum, altered) = slot_reference::run(&w, &ch, &y, Ext2::zero());
        assert_eq!(false_sum, ext_i64(63));
        assert_eq!(altered - honest, ext_i64(63));
    }

    #[cfg(feature = "prover")]
    #[test]
    fn missing_last_accept_changes_sign_terminal() {
        check_missing_last_accept::<MlDsa65, { MlDsa65::SEED_BYTES }>();
        check_missing_last_accept::<MlDsa87, { MlDsa87::SEED_BYTES }>();
    }

    #[cfg(feature = "prover")]
    fn check_missing_last_accept<P: ParamSet, const SEED: usize>() {
        use crate::sampler_memory::layout::PieceLayout;
        let mut w = slot_reference::prepared::<P, SEED>(PieceLayout::two_bit());
        let ch = slot_reference::isolated(true);
        let y = vertex(9, 263);
        let last_sign = w.sign_bits[2 * P::TAU - 1];
        let target = Ext2::one() - ext_i64(2 * i64::from(last_sign));
        let honest = slot_reference::run(&w, &ch, &y, Ext2::one());
        assert_eq!(honest, (target, target));
        w.bits[6][527] = 0;
        let altered = slot_reference::run(&w, &ch, &y, Ext2::one());
        assert_eq!(altered, (Ext2::zero(), Ext2::zero()));
        assert_ne!(altered.1, honest.1);
    }

    #[cfg(feature = "prover")]
    #[test]
    fn packed_constructor_refuses_an_incomplete_record() {
        check_incomplete_record::<MlDsa65, { MlDsa65::SEED_BYTES }>();
        check_incomplete_record::<MlDsa87, { MlDsa87::SEED_BYTES }>();
    }

    #[cfg(feature = "prover")]
    fn check_incomplete_record<P: ParamSet, const SEED: usize>() {
        use crate::sampler_memory::{
            layout::PieceLayout,
            slot_check::{pack_witness, SlotCheckKernelFor},
        };
        let w = slot_reference::prepared::<P, SEED>(PieceLayout::two_bit());
        let ch = slot_reference::challenges(&w.layout);
        let (mut words, masks) = pack_witness(&w);
        words.insert(264, 1 << 6);
        let constructed = std::panic::catch_unwind(|| {
            SlotCheckKernelFor::<P>::from_packed(words, masks, w.layout, &ch, Ext2::zero())
        });
        let Err(failure) = constructed else {
            panic!("the inserted word must invalidate the compact count");
        };
        let message = failure
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| failure.downcast_ref::<&str>().copied());
        assert!(message.is_some_and(|text| text.contains("whole compact sampler records")));
    }

    #[cfg(feature = "prover")]
    #[test]
    fn changed_read_handoff_disagrees_with_slot_terminal() {
        check_read_handoff::<MlDsa65, { MlDsa65::SEED_BYTES }>();
        check_read_handoff::<MlDsa87, { MlDsa87::SEED_BYTES }>();
    }

    #[cfg(feature = "prover")]
    fn check_read_handoff<P: ParamSet, const SEED: usize>() {
        use crate::sampler_memory::{layout::PieceLayout, read_check::read_value_claim};
        let mut w = slot_reference::prepared::<P, SEED>(PieceLayout::two_bit());
        let mut ch = slot_reference::isolated(false);
        ch.alpha_c1 = Ext2::zero();
        ch.alpha_read = Ext2::one();
        ch.r_read_slot = vertex(9, 261);
        ch.r_read_slot[1] = ext_i64(2);
        ch.r_read_record = vertex(1, 1);
        let mut weights = [Ext2::zero(); 512];
        weights[261] = -Ext2::one();
        weights[263] = ext_i64(2);
        let record = [Ext2::zero(), Ext2::one()];
        let handoff = read_value_claim(&w, &weights, &record);
        let checked = slot_reference::run(&w, &ch, &vertex(9, 263), Ext2::one());
        assert_ne!(handoff, Ext2::zero());
        assert_eq!(checked, (handoff, handoff));
        w.bits[7][264 + 261] = 1;
        let changed = read_value_claim(&w, &weights, &record);
        assert_eq!(checked.1 - changed, Ext2::one());
    }

    #[test]
    fn fixed_terminal_samples_products_only_at_live_destinations() {
        check_product_destinations::<MlDsa65>();
        check_product_destinations::<MlDsa87>();
    }

    fn check_product_destinations<P: ParamSet>() {
        use crate::sampler_memory::fixed_slot_terminal;
        let zero = Ext2::zero();
        let one = Ext2::one();
        let mut leaves = [zero; 31];
        leaves[24] = one;
        let mut gamma = [zero; 7];
        gamma[0] = one;
        let c = point(9, 90);
        for y in [vertex(9, 263), vertex(9, 264), vertex(9, 511), point(9, 79)] {
            let actual = fixed_slot_terminal::<P>(
                &leaves,
                &[zero; 8],
                &c,
                &[],
                &c,
                &[],
                &[],
                &[zero; 6],
                &c,
                &[],
                zero,
                zero,
                zero,
                zero,
                zero,
                zero,
                zero,
                &gamma,
                &y,
                &[],
            );
            let expected = (0..264).fold(zero, |sum, s| sum + basis(&c, s) * basis(&y, s));
            assert_eq!(actual, expected);
        }
    }

    fn pair_openings(counter: usize, byte: usize) -> [Ext2; 31] {
        let mut leaves = [Ext2::zero(); 31];
        leaves[..6].copy_from_slice(&vertex(6, counter));
        leaves[16..24].copy_from_slice(&vertex(8, byte));
        let (bits, products) = leaves.split_at_mut(24);
        let byte_pairs = bits[16..24].as_chunks::<2>().0.iter();
        let pairs = byte_pairs.chain(bits[..6].as_chunks::<2>().0.iter());
        for (product, pair) in products.iter_mut().zip(pairs) {
            *product = pair[0] * pair[1];
        }
        leaves
    }

    fn fixed_c1<P: ParamSet>(leaves: &[Ext2; 31], y: &[Ext2], dest: &[Ext2]) -> Ext2 {
        let zero = Ext2::zero();
        crate::sampler_memory::fixed_slot_terminal::<P>(
            leaves,
            &[zero; 8],
            dest,
            &[],
            dest,
            &[],
            &[],
            &[zero; 6],
            dest,
            &[],
            zero,
            Ext2::one(),
            zero,
            zero,
            zero,
            zero,
            zero,
            &[zero; 7],
            y,
            &[],
        )
    }

    #[test]
    fn fixed_terminal_uses_the_markers_live_domain_and_counter() {
        fn check<P: ParamSet>() {
            // With no accepts and counter zero, only the initial counter offset remains.
            let leaves = pair_openings(0, 0);
            let last = vertex(P::SAMPLER_SLOT_BITS, P::LIVE_DRAWS - 1);
            let initial = i64::try_from(P::TAU - 1).expect("six-bit counter");
            assert_eq!(fixed_c1::<P>(&leaves, &last, &last), ext_i64(-initial));

            // A distinct earlier source contributes only the strict prefix.
            let mut accepted = leaves;
            accepted[6] = Ext2::one();
            let first = &[Ext2::zero(); MlDsa87::SAMPLER_SLOT_BITS][..P::SAMPLER_SLOT_BITS];
            assert_eq!(fixed_c1::<P>(&accepted, first, &last), Ext2::one());
            assert_eq!(fixed_c1::<P>(&accepted, &last, first), Ext2::zero());
            if P::LIVE_DRAWS < P::SAMPLER_SLOTS_PADDED {
                let padding = vertex(P::SAMPLER_SLOT_BITS, P::LIVE_DRAWS);
                assert_eq!(fixed_c1::<P>(&leaves, &padding, &padding), Ext2::zero());
                assert_eq!(fixed_c1::<P>(&accepted, &last, &padding), Ext2::zero());
            }
        }

        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    #[test]
    fn fixed_protocol_terminal_matches_live_destinations() {
        check_protocol_terminal::<MlDsa65>();
        check_protocol_terminal::<MlDsa87>();
    }

    fn check_protocol_terminal<P: ParamSet>() {
        use crate::sampler_memory::fixed_slot_terminal;

        let zero = Ext2::zero();
        let one = Ext2::one();
        let tau = i64::try_from(P::TAU).expect("at most sixty accepts");
        let mut leaves = pair_openings(5, 199);
        leaves[6] = one; // accept
        leaves[7] = one; // read value +1
        leaves[9] = one; // signed value -1
        leaves[12] = one; // slack 4

        let address = point(8, 11);
        let label = point(6, 23);
        let prime = vertex(9, 511);
        let read = vertex(9, 264);
        let z = [ext_i64(2), ext_i64(3)];
        let byte = basis(&address, 199);
        let target = basis(&address, 250); // 255 - counter
        for (y, dest) in [
            (vertex(9, 263), vertex(9, 263)),
            (vertex(9, 264), vertex(9, 264)),
            (vertex(9, 263), vertex(9, 264)),
            (vertex(9, 511), vertex(9, 511)),
            (point(9, 37), point(9, 53)),
        ] {
            let mut cell = zero;
            let mut prefix = zero;
            let mut before = zero;
            for slot in 0..512 {
                let source = basis(&y, slot);
                if slot < 264 {
                    let destination = basis(&dest, slot);
                    cell += source * destination;
                    prefix += before * destination;
                }
                if slot < 511 {
                    before += source;
                }
            }
            let terminal = |x: &[Ext2; 31], mix: [Ext2; 7], gamma: &[Ext2; 7]| {
                fixed_slot_terminal::<P>(
                    x,
                    &address,
                    &prime,
                    &[zero, zero],
                    &read,
                    &[one, zero],
                    &[zero, one],
                    &label,
                    &dest,
                    &[one, one],
                    mix[0],
                    mix[1],
                    mix[2],
                    mix[3],
                    mix[4],
                    mix[5],
                    mix[6],
                    gamma,
                    &y,
                    &z,
                )
            };
            let check = |family: usize, expected: Ext2| {
                let mut mix = [zero; 7];
                mix[family] = one;
                let actual = terminal(&leaves, mix, &[zero; 7]);
                assert_eq!(actual, expected, "mix {family}");
            };
            let record_cell = basis(&z, 3) * cell;
            check(1, ext_i64(6 - tau) * record_cell + basis(&z, 3) * prefix);
            // Both high bits are set. The low six bits give 7 and the margin is 51.
            check(2, ext_i64(-47) * record_cell);
            check(0, basis(&z, 0) * basis(&y, 511) * byte);
            let write = basis(&z, 0) * (target - byte - byte);
            check(5, before * write);
            check(6, write);
            check(3, -basis(&z, 2) * basis(&label, 5));
            check(4, basis(&z, 1) * basis(&y, 264));
            for k in 0..7 {
                let mut opened = leaves;
                opened[24 + k] += one;
                let mut gamma = [zero; 7];
                gamma[k] = one;
                let actual = terminal(&opened, [zero; 7], &gamma);
                assert_eq!(actual, record_cell, "pair {k}");
            }
        }
    }

    #[test]
    fn c1_matches_destination_restricted_prefix() {
        check_destination_prefix::<MlDsa65>();
        check_destination_prefix::<MlDsa87>();
    }

    fn check_destination_prefix<P: ParamSet>() {
        let tau = P::TAU;
        let last = i64::try_from(tau - 1).expect("last active counter below sixty");
        let cells = record(264, tau, 263, 0);
        for dest in [vertex(9, 263), vertex(9, 264), vertex(9, 511), point(9, 53)] {
            let destinations: Vec<_> = (0..264).map(|d| basis(&dest, d)).collect();
            let mut prior_accepts = 0_i64;
            let mut direct = Ext2::zero();
            let mut terminal_sum = Ext2::zero();
            for slot in 0..512 {
                let (counter, accept) = cells.get(slot).copied().unwrap_or((0, false));
                let mut leaves = pair_openings(counter, 0);
                let y = vertex(9, slot);
                let local = fixed_c1::<P>(&leaves, &y, &dest);
                let inactive = i64::from(counter == 63);
                let count = i64::try_from(counter).expect("six counter bits");
                let residual = count - 64 * inactive - last;
                let weight = destinations.get(slot).copied().unwrap_or_else(Ext2::zero);
                assert_eq!(local, weight * ext_i64(residual), "C1 cell at {slot}");

                leaves[6] = ext_i64(i64::from(accept));
                let actual = fixed_c1::<P>(&leaves, &y, &dest);
                let mut prefix = Ext2::zero();
                if accept {
                    for &later in destinations.iter().skip(slot + 1) {
                        prefix += later;
                    }
                }
                assert_eq!(actual - local, prefix, "C1 prefix at {slot}");
                terminal_sum += actual;
                direct += weight * ext_i64(residual + prior_accepts);
                prior_accepts += i64::from(accept);
            }
            assert_eq!(terminal_sum, direct);
            assert_eq!(direct, Ext2::zero());
        }
    }

    #[test]
    fn inactive_real_counter_bit_refused() {
        check_inactive_counter_bit::<MlDsa65>();
        check_inactive_counter_bit::<MlDsa87>();
    }

    fn check_inactive_counter_bit<P: ParamSet>() {
        let tau = P::TAU;
        let cells = record(264, tau, tau - 1, 0);
        let (counter, accept) = cells[263];
        assert_eq!((counter, accept), (63, false));
        let prior = cells[..263].iter().filter(|cell| cell.1).count();
        let prefix = ext_i64(i64::try_from(prior).expect("at most sixty prior accepts"));
        let dest = vertex(9, 263);
        let honest = fixed_c1::<P>(&pair_openings(counter, 0), &dest, &dest);
        assert_eq!(honest + prefix, Ext2::zero());

        let altered = fixed_c1::<P>(&pair_openings(counter & !1, 0), &dest, &dest);
        assert_eq!(altered - honest, ext_i64(63));
        assert_eq!(altered + prefix, ext_i64(63));
    }
}
