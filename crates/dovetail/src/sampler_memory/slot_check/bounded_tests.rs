use super::{bounded_polynomial, ext_i64, Ext2, One, Zero};
use super::{FromDenseWitness, ParamSet, Shape};
use crate::{
    params::{MlDsa65, MlDsa87},
    sampler_memory::witness::DenseWitness,
};

#[cfg(feature = "parallel")]
pub(super) fn fold_rows(values: &mut [Ext2], cols: usize, r: Ext2) -> usize {
    let pairs = values.len() / (2 * cols);
    for i in 0..pairs {
        for c in 0..cols {
            let left = values[2 * i * cols + c];
            let right = values[(2 * i + 1) * cols + c];
            values[i * cols + c] = left + r * (right - left);
        }
    }
    pairs
}

fn early_record_tables<P: ParamSet>(records: usize) -> (Vec<i16>, Vec<i16>) {
    let tau = P::TAU;
    let mut a = vec![0; 2048 * records];
    let mut b = vec![0; 2048 * records];
    for record in 0..records {
        let base = 2048 * record;
        let t = usize::from(!record.count_ones().is_multiple_of(2));
        let mut memory = [0_i16; 256];
        let mut step = 0_usize;
        for s in 0..264 {
            let accept = if t == 0 {
                s < tau
            } else {
                !(tau - 8..256).contains(&s)
            };
            let group = s / 16;
            let address = 2 + t + group % 16 + s % 3;
            let draw = if t == 1 && !accept {
                // The counter holds at seven. Both 249 and 250 exceed 255 - 7.
                249 + ((group >> (s % 16)) & 1)
            } else {
                address
            };
            a[base + 1536 + s] = i16::try_from(draw).expect("draw at most 255");
            a[base + 512 + s] = i16::from(accept);
            if accept {
                let old = memory[address];
                let negative = !(step + t).is_multiple_of(2);
                b[base + step] = i16::from(negative);
                b[base + 192 + step] = a[base + 1536 + s];
                b[base + 64 + step] = old + 1;
                memory[256 - tau + step] = old;
                memory[address] = if negative { -1 } else { 1 };
                step += 1;
            }
        }
        for (dst, value) in a[base..base + 256].iter_mut().zip(memory) {
            *dst = value + 1;
        }
    }
    (a, b)
}

fn early_point(width: usize, start: i64) -> Vec<Ext2> {
    use super::{Fp, Ring};
    (0..width)
        .map(|i| {
            let k = start + i64::try_from(i).expect("at most sixteen product weights");
            Ext2::new(Fp::from_i64(k), Fp::from_i64(2 * k + 1))
        })
        .collect()
}

fn early_challenges(layout: &super::PieceLayout, record_bits: usize) -> super::Stage2Challenges {
    let batch = early_point(7, 50);
    super::Stage2Challenges {
        r_a: early_point(8, 2),
        r_prime_slot: early_point(9, 11),
        r_t: early_point(record_bits, 21),
        r_read_slot: early_point(9, 22),
        r_read_record: early_point(record_bits, 32),
        rho: early_point(record_bits, 33),
        r_e: early_point(6, 34),
        r_c_slot: early_point(9, 40),
        r_c_record: early_point(record_bits, 49),
        alpha_addr: batch[0],
        alpha_c1: batch[1],
        alpha_c2: batch[2],
        alpha_sign: batch[3],
        alpha_read: batch[4],
        beta_val: batch[5],
        beta_final: batch[6],
        gamma_prod: early_point(layout.num_products(), 60),
    }
}

fn check_early_binds<P: ParamSet, const SEED: usize>(witness: &DenseWitness<P, SEED>) {
    use super::{SlotCheckKernelFor, SumcheckKernel};

    let ch = early_challenges(&witness.layout, 1);
    let mut kernel = SlotCheckKernelFor::<P>::new(witness, &ch, Ext2::zero());
    for (round, r) in early_point(4, 80).into_iter().enumerate() {
        let nodes = kernel.bounded_evals();
        let expected = bounded_polynomial(&nodes[..=kernel.degree_bound()]);
        let actual = kernel
            .round_polynomial(round, nodes[0] + nodes[1])
            .expect("prepared early round");
        assert_eq!(
            actual.coefficients(),
            expected.coefficients(),
            "round {round}"
        );
        assert_eq!(actual.evaluate(Ext2::zero()), nodes[0]);
        assert_eq!(actual.evaluate(Ext2::one()), nodes[1]);
        let claim = actual.evaluate(r);
        assert_eq!(claim, expected.evaluate(r));
        kernel.bind_challenge(round, r).expect("ordered early bind");
        let next = kernel.bounded_evals();
        assert_eq!(claim, next[0] + next[1], "bind {round}");
    }
}

#[test]
fn early_rounds_match_bounded_coefficients_endpoints_and_binds() {
    check_early_rounds::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_early_rounds::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_early_rounds<P: ParamSet, const SEED: usize>() {
    use super::PieceLayout;

    // Changing round0_evals to round1_evals in the dispatcher loses the first round.
    let (a, b) = early_record_tables::<P>(2);
    for layout in [PieceLayout::two_bit(), PieceLayout::three_three_two()] {
        let seeds = vec![[0; SEED]; 2];
        let witness = DenseWitness::<P, SEED>::from_sampler_tables((&a, &b), seeds, layout)
            .expect("two completed replay records");
        check_early_binds(&witness);
    }
}

#[test]
fn counter_tables_cover_both_ends_and_fall_back_past_the_end() {
    check_counter_tables::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_counter_tables::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_counter_tables<P: ParamSet, const SEED: usize>() {
    use super::{PieceLayout, COL_ACCEPT, COL_SIGN, COL_V_MINUS, COL_V_PLUS};

    // Changing += to = for sign_cls[cls][0] loses the first of two contributions.
    let (a, b) = early_record_tables::<P>(2);
    let seeds = vec![[0; SEED]; 2];
    let mut w =
        DenseWitness::<P, SEED>::from_sampler_tables((&a, &b), seeds, PieceLayout::two_bit())
            .expect("two completed replay records");
    let tau = P::TAU;
    // Constant zero exercises index zero, including the target read.
    // Three successive decrements exercise both last indices. Starting
    // at tau gives R0's first invalid decrement and R1's first invalid hold.
    for (group, counters) in [
        [0; 4],
        [tau - 1, tau - 2, tau - 3, tau - 4],
        [tau, tau - 1, tau - 1, tau - 1],
        [tau; 4],
    ]
    .into_iter()
    .enumerate()
    {
        for (j, c) in counters.into_iter().enumerate() {
            let slot = 4 * group + j;
            for h in 0..6 {
                w.bits[h][slot] = u8::from(c & (1 << h) != 0);
            }
            w.bits[COL_ACCEPT][slot] = 1;
            w.bits[COL_SIGN][slot] = 0;
            w.bits[COL_V_PLUS][slot] = 1;
            w.bits[COL_V_MINUS][slot] = 0;
        }
    }
    w.recompute_products();
    check_sign_class_bins(&w);
    check_early_binds(&w);
}

fn check_sign_class_bins<P: ParamSet, const SEED: usize>(w: &DenseWitness<P, SEED>) {
    let ch = early_challenges(&w.layout, 1);
    super::SlotCheckKernelFor::<P>::new(w, &ch, Ext2::zero()).assert_sign_class_bins();
}

#[test]
fn mixed_pair_reads_each_of_the_eight_final_draws() {
    check_mixed_pair::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_mixed_pair::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_mixed_pair<P: ParamSet, const SEED: usize>() {
    use super::{PieceLayout, SlotCheckKernelFor, SumcheckKernel};

    // Omitting the partial octet in round 3 drops the selected read.
    let (a, b) = early_record_tables::<P>(2);
    let seeds = vec![[0; SEED]; 2];
    let w = DenseWitness::<P, SEED>::from_sampler_tables((&a, &b), seeds, PieceLayout::two_bit())
        .expect("two completed replay records");
    for lane in 0..8 {
        let slot = 256 + lane;
        let mut ch = early_challenges(&w.layout, 1);
        ch.alpha_addr = Ext2::zero();
        ch.alpha_c1 = Ext2::zero();
        ch.alpha_c2 = Ext2::zero();
        ch.alpha_sign = Ext2::zero();
        ch.alpha_read = Ext2::one();
        ch.beta_val = Ext2::zero();
        ch.beta_final = Ext2::zero();
        ch.gamma_prod.fill(Ext2::zero());
        ch.r_read_record = vec![Ext2::one()];
        ch.r_read_slot = (0..9)
            .map(|bit| ext_i64(i64::from(slot & (1 << bit) != 0)))
            .collect();
        let old = ext_i64(i64::from(b[2048 + 64 + P::TAU - 8 + lane]) - 1);
        assert_ne!(old, Ext2::zero());
        let mut kernel = SlotCheckKernelFor::<P>::new(&w, &ch, old);
        for (round, &r) in ch.r_read_slot[..3].iter().enumerate() {
            kernel.bind_challenge(round, r).expect("low bit bind");
        }
        let poly = kernel.round_polynomial(3, old).expect("mixed pair round");
        let r = ext_i64(3);
        assert_eq!(poly.evaluate(Ext2::zero()), old);
        assert_eq!(poly.evaluate(Ext2::one()), Ext2::zero());
        assert_eq!(poly.evaluate(r), ext_i64(4) * old); // (1 - 3)^2
    }
}

fn late_witness<P: ParamSet, const SEED: usize>(
    layout: super::PieceLayout,
    records: usize,
) -> DenseWitness<P, SEED> {
    let (a, b) = early_record_tables::<P>(records);
    let seeds = vec![[0; SEED]; records];
    DenseWitness::<P, SEED>::from_sampler_tables((&a, &b), seeds, layout)
        .expect("completed replay records")
}

fn direct_columns<P: ParamSet, const SEED: usize>(
    w: &DenseWitness<P, SEED>,
    t: usize,
    y: &[Ext2],
) -> Vec<Ext2> {
    let mut columns = vec![Ext2::zero(); w.layout.total_columns()];
    for s in 0..264 {
        let mass = y.iter().enumerate().fold(Ext2::one(), |v, (i, &r)| {
            v * if s & (1 << i) == 0 {
                Ext2::one() - r
            } else {
                r
            }
        });
        for (value, bits) in columns.iter_mut().zip(&w.bits) {
            if bits[264 * t + s] != 0 {
                *value += mass;
            }
        }
    }
    columns
}

fn dense_slot_sum<P: ParamSet, const SEED: usize>(
    w: &DenseWitness<P, SEED>,
    ch: &super::Stage2Challenges,
    low: &[Ext2],
) -> Ext2 {
    let mut y = [Ext2::zero(); 9];
    y[..low.len()].copy_from_slice(low);
    let remaining = 9 - low.len();
    let mut sum = Ext2::zero();
    for suffix in 0..1_usize << remaining {
        for (i, bit) in y[low.len()..].iter_mut().enumerate() {
            *bit = ext_i64(i64::from(suffix & (1 << i) != 0));
        }
        for (t, z) in [Ext2::zero(), Ext2::one()].into_iter().enumerate() {
            let columns = direct_columns(w, t, &y);
            sum += super::evaluate_stage2_summand::<P>(&w.layout, &columns, ch, &y, &[z]);
        }
    }
    sum
}

#[test]
fn padded_slot_pairs_preserve_nonzero_product_residuals() {
    check_tail_products::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_tail_products::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_tail_products<P: ParamSet, const SEED: usize>() {
    use super::{PieceLayout, SlotCheckKernelFor, SumcheckKernel, COL_PRODUCTS};

    for layout in [PieceLayout::two_bit(), PieceLayout::three_three_two()] {
        let mut w = late_witness::<P, SEED>(layout, 2);
        // Keep inconsistent product bits at opposite ends of the last octet.
        // The tail must evaluate the actual columns even on inactive draws.
        let last = w.layout.total_columns() - 1;
        w.bits[COL_PRODUCTS][P::LIVE_DRAWS - 8] ^= 1;
        w.bits[last][2 * P::LIVE_DRAWS - 1] ^= 1;
        let ch = early_challenges(&w.layout, 1);
        let mut kernel = SlotCheckKernelFor::<P>::new(&w, &ch, Ext2::zero());
        for (round, r) in early_point(9, 80).into_iter().enumerate() {
            if round >= 3 {
                let nodes = kernel.bounded_evals();
                let actual = kernel.round_polynomial(round, nodes[0] + nodes[1]).unwrap();
                for (i, &node) in nodes[..=kernel.degree_bound()].iter().enumerate() {
                    assert_eq!(
                        actual.evaluate(ext_i64(i as i64)),
                        node,
                        "round {round}, node {i}"
                    );
                }
            }
            kernel.bind_challenge(round, r).unwrap();
        }
    }
}

#[test]
fn late_slot_rounds_match_the_full_cube_at_nodes_and_binds() {
    check_late_slot_rounds::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_late_slot_rounds::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_late_slot_rounds<P: ParamSet, const SEED: usize>() {
    use super::{PieceLayout, SlotCheckKernelFor, SumcheckKernel};

    // Changing + to - in the high projection's start + basis.len() reads the wrong half.
    for layout in [PieceLayout::two_bit(), PieceLayout::three_three_two()] {
        let w = late_witness::<P, SEED>(layout, 2);
        let ch = early_challenges(&w.layout, 1);
        let mut kernel = SlotCheckKernelFor::<P>::new(&w, &ch, Ext2::zero());
        let y = early_point(9, 80);
        for (round, &r) in y.iter().enumerate() {
            if round < 4 {
                kernel.bind_challenge(round, r).expect("low slot bind");
                continue;
            }
            let mut low = y[..=round].to_vec();
            let nodes: Vec<_> = (0..=kernel.degree_bound())
                .map(|i| {
                    low[round] = ext_i64(i64::try_from(i).expect("degree at most seven"));
                    dense_slot_sum(&w, &ch, &low)
                })
                .collect();
            let expected = bounded_polynomial(&nodes);
            let actual = kernel
                .round_polynomial(round, nodes[0] + nodes[1])
                .expect("packed slot round");
            assert_eq!(
                actual.coefficients(),
                expected.coefficients(),
                "round {round}"
            );
            kernel.bind_challenge(round, r).expect("late slot bind");
            let next = kernel.bounded_evals();
            assert_eq!(actual.evaluate(r), next[0] + next[1], "bind {round}");
            assert_eq!(actual.evaluate(r), dense_slot_sum(&w, &ch, &y[..=round]));
        }
    }
}

#[test]
fn materialised_rows_and_terminal_match_direct_column_openings() {
    check_materialised_rows::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_materialised_rows::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_materialised_rows<P: ParamSet, const SEED: usize>() {
    use super::{evaluate_stage2_summand, PieceLayout, SlotCheckKernelFor, SumcheckKernel};

    // Changing += to = in fold_mask_record drops the previous words' contributions.
    for layout in [PieceLayout::two_bit(), PieceLayout::three_three_two()] {
        let w = late_witness::<P, SEED>(layout, 2);
        let ch = early_challenges(&w.layout, 1);
        let y = early_point(9, 71);
        let z = early_point(1, 89);
        let mut kernel = SlotCheckKernelFor::<P>::new(&w, &ch, Ext2::zero());
        for (round, &r) in y.iter().enumerate() {
            kernel.bind_challenge(round, r).expect("slot bind");
        }
        let lo = direct_columns(&w, 0, &y);
        let hi = direct_columns(&w, 1, &y);
        let (left, right) = kernel.record_tables().split_at(lo.len());
        assert_eq!(left, lo.as_slice());
        assert_eq!(right, hi.as_slice());
        let columns: Vec<_> = lo
            .iter()
            .zip(hi)
            .map(|(&a, b)| a + z[0] * (b - a))
            .collect();
        let direct = evaluate_stage2_summand::<P>(&w.layout, &columns, &ch, &y, &z);
        let poly = kernel
            .round_polynomial(9, Ext2::zero())
            .expect("record round");
        assert_eq!(poly.evaluate(z[0]), direct);
        if columns.len() == 31 {
            let fixed = crate::sampler_memory::fixed_slot_terminal::<P>(
                columns.as_slice().try_into().expect("31 fixed openings"),
                &ch.r_a,
                &ch.r_prime_slot,
                &ch.r_t,
                &ch.r_read_slot,
                &ch.r_read_record,
                &ch.rho,
                &ch.r_e,
                &ch.r_c_slot,
                &ch.r_c_record,
                ch.alpha_addr,
                ch.alpha_c1,
                ch.alpha_c2,
                ch.alpha_sign,
                ch.alpha_read,
                ch.beta_val,
                ch.beta_final,
                ch.gamma_prod.as_slice().try_into().expect("seven products"),
                &y,
                &z,
            );
            assert_eq!(poly.evaluate(z[0]), fixed);
        }
        kernel.bind_challenge(9, z[0]).expect("record bind");
        kernel
            .finish()
            .expect("nine slot binds and one record bind");
        assert_eq!(kernel.leaves().expect("terminal openings"), columns);
    }
}

#[test]
fn eight_fold_words_read_only_five_stored_words() {
    check_fold_words::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_fold_words::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_fold_words<P: ParamSet, const SEED: usize>() {
    use super::{pack_witness, PieceLayout, SlotCheckKernelFor, SumcheckKernel};

    // Changing fold_mask::<1> to fold_mask::<2> admits the poison at slot 264.
    for layout in [PieceLayout::two_bit(), PieceLayout::three_three_two()] {
        let w = late_witness::<P, SEED>(layout, 1);
        let (packed, mut masks) = pack_witness(&w);
        let stride = w.layout.total_columns() + 1;
        assert_eq!(masks.len(), 5 * stride);
        for word in &mut masks[4 * stride..] {
            *word = (*word & 0xff) | 0x5555_5555_5555_5500;
        }
        let ch = early_challenges(&w.layout, 0);
        let probes = [0, 63, 64, 128, 192, 255]
            .into_iter()
            .chain(256..320)
            .chain([320, 384, 448, 511]);
        for s in probes {
            let mut kernel = SlotCheckKernelFor::<P>::from_packed(
                packed.clone(),
                masks.clone(),
                w.layout.clone(),
                &ch,
                Ext2::zero(),
            );
            for round in 0..9 {
                let bit = ext_i64(i64::from(s & (1 << round) != 0));
                kernel
                    .bind_challenge(round, bit)
                    .expect("Boolean slot bind");
            }
            kernel.finish().expect("one materialised record");
            let leaves = kernel.leaves().expect("terminal after nine binds");
            assert_eq!(leaves.len(), w.bits.len());
            for (c, (leaf, bits)) in leaves.iter().zip(&w.bits).enumerate() {
                let expected = bits.get(s).copied().unwrap_or(0);
                assert_eq!(*leaf, ext_i64(i64::from(expected)), "slot {s}, column {c}");
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn pooled_record_tiles_match_serial_folds() {
    check_pooled_tiles::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_pooled_tiles::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

#[cfg(feature = "parallel")]
fn check_pooled_tiles<P: ParamSet, const SEED: usize>() {
    use super::{
        evaluate_stage2_summand, pack_witness, PieceLayout, SlotCheckKernelFor, SumcheckKernel,
    };

    // Mix early completion with acceptance in the final octet across 512 records.
    // One worker visits two tiles. A three-thread pool gets tiles of 171, 171 and 170.
    // Changing fold(hi) to fold(lo) in bind_record folds the left pair twice.
    let w = late_witness::<P, SEED>(PieceLayout::two_bit(), 2);
    let (words, _) = pack_witness(&w);
    let mut ch = early_challenges(&w.layout, 1);
    ch.r_t = early_point(9, 20);
    ch.rho = early_point(9, 32);
    ch.r_read_record = early_point(9, 43);
    ch.r_c_record = early_point(9, 54);
    let y = early_point(9, 71);
    let z = early_point(9, 89);
    let direct = [direct_columns(&w, 0, &y), direct_columns(&w, 1, &y)];
    let mut packed = Vec::new();
    let mut expected = Vec::new();
    for t in 0_usize..512 {
        let row = usize::from(!t.count_ones().is_multiple_of(2));
        packed.extend_from_slice(&words[264 * row..264 * (row + 1)]);
        expected.extend_from_slice(&direct[row]);
    }
    let make_kernel = |input| {
        SlotCheckKernelFor::<P>::from_packed(
            packed.clone(),
            Vec::new(),
            w.layout.clone(),
            &ch,
            input,
        )
    };
    let initial = make_kernel(Ext2::zero()).bounded_evals();
    let run = || {
        let mut kernel = make_kernel(initial[0] + initial[1]);
        let mut coefficients = Vec::new();
        let mut claim = kernel.input_claim();
        for (round, &r) in y.iter().enumerate() {
            let poly = kernel.round_polynomial(round, claim).expect("slot round");
            let endpoints = poly.evaluate(Ext2::zero()) + poly.evaluate(Ext2::one());
            assert_eq!(endpoints, claim, "slot round {round}");
            coefficients.push(poly.coefficients().to_vec());
            claim = poly.evaluate(r);
            kernel.bind_challenge(round, r).expect("slot bind");
        }
        assert_eq!(kernel.record_tables(), expected);
        let mut rows = expected.clone();
        for (j, &r) in z.iter().enumerate() {
            let nodes = kernel.bounded_evals();
            assert_eq!(nodes[0] + nodes[1], claim);
            let reference = bounded_polynomial(&nodes[..=kernel.degree_bound()]);
            let poly = kernel.round_polynomial(9 + j, claim).expect("record round");
            assert_eq!(poly.coefficients(), reference.coefficients());
            coefficients.push(poly.coefficients().to_vec());
            claim = poly.evaluate(r);
            kernel.bind_challenge(9 + j, r).expect("record bind");
            let n = fold_rows(&mut rows, direct[0].len(), r);
            rows.truncate(n * direct[0].len());
            let stride = (512 / n) * direct[0].len();
            for (actual, serial) in kernel
                .record_tables()
                .chunks_exact(stride)
                .zip(rows.chunks_exact(direct[0].len()))
            {
                assert_eq!(&actual[..serial.len()], serial);
            }
        }
        kernel.finish().expect("all record pairs bound");
        let leaves = kernel.leaves().expect("terminal openings");
        assert_eq!(leaves, rows);
        let terminal = evaluate_stage2_summand::<P>(&w.layout, &leaves, &ch, &y, &z);
        assert_eq!(claim, terminal);
        (coefficients, claim, leaves)
    };
    let in_pool = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .expect("local sampler pool")
            .install(run)
    };
    assert_eq!(in_pool(1), in_pool(3));
}

#[test]
fn repeated_record_round_matches_dense_witness_sum() {
    check_repeated_record_round::<MlDsa65, { MlDsa65::SEED_BYTES }>();
    check_repeated_record_round::<MlDsa87, { MlDsa87::SEED_BYTES }>();
}

fn check_repeated_record_round<P: ParamSet, const SEED: usize>() {
    use super::{evaluate_stage2_summand, PieceLayout, SlotCheckKernelFor, SumcheckKernel};

    // In dense_record_round_evals, changing the pair divisor from 2 to 1 overruns the rows.
    for width in [2, 9] {
        let records = 1 << width;
        let w = late_witness::<P, SEED>(PieceLayout::two_bit(), records);
        let ch = early_challenges(&w.layout, width);
        let y = early_point(9, 71);
        let rows: Vec<_> = (0..records).map(|t| direct_columns(&w, t, &y)).collect();
        let mut kernel = SlotCheckKernelFor::<P>::new(&w, &ch, Ext2::zero());
        for (round, &r) in y.iter().enumerate() {
            kernel.bind_challenge(round, r).expect("slot bind");
        }
        let mut samples = Vec::new();
        for node in 0..=kernel.degree_bound() {
            let x = ext_i64(i64::try_from(node).expect("record degree at most seven"));
            let mut z = vec![x; width];
            let mut sum = Ext2::zero();
            for (suffix, pair) in rows.as_chunks::<2>().0.iter().enumerate() {
                for (bit, coord) in z[1..].iter_mut().enumerate() {
                    *coord = ext_i64(i64::from(suffix & (1 << bit) != 0));
                }
                let columns: Vec<_> = pair[0]
                    .iter()
                    .zip(&pair[1])
                    .map(|(&lo, &hi)| lo + x * (hi - lo))
                    .collect();
                sum += evaluate_stage2_summand::<P>(&w.layout, &columns, &ch, &y, &z);
            }
            samples.push((x, sum));
        }
        let claim = samples[0].1 + samples[1].1;
        let cached = kernel.round_polynomial(9, claim).expect("cached round");
        let dense = kernel.round_polynomial(9, claim).expect("uncached round");
        for (x, expected) in samples {
            assert_eq!(cached.evaluate(x), expected, "cached, {records} records");
            assert_eq!(dense.evaluate(x), expected, "uncached, {records} records");
        }
    }
}
