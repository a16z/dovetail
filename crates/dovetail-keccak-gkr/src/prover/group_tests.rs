use super::*;
use crate::primitives::test_rng::Rng;

/// The grouped sums with every group summed over all its positions in one loop, in the
/// order of the positions.
fn add_rows_group_by_group(
    weights: &[F],
    payloads: &[ProductChunk; PAYLOADS],
    rows: &mut [ProductChunk; FIELD_BITS],
) {
    let mut sums = [ProductChunk::ZERO; 1 << DIGIT_BITS];
    for (d, rows) in rows.as_chunks_mut::<DIGIT_BITS>().0.iter_mut().enumerate() {
        let digits: Vec<usize> = weights[..BITS]
            .iter()
            .map(|&w| usize::from(digit(w, d)))
            .collect();
        let mut starts = [0usize; (1 << DIGIT_BITS) + 1];
        for &v in &digits {
            starts[v + 1] += 1;
        }
        for v in 0..1 << DIGIT_BITS {
            starts[v + 1] += starts[v];
        }
        let mut order = [0usize; BITS];
        let mut next = starts;
        for (p, &v) in digits.iter().enumerate() {
            order[next[v]] = p;
            next[v] += 1;
        }
        for (v, sum) in sums.iter_mut().enumerate() {
            let mut acc = ProductChunk::ZERO;
            for &p in &order[starts[v]..starts[v + 1]] {
                acc.add(&payloads[p]);
            }
            *sum = acc;
        }
        for (i, row) in rows.iter_mut().enumerate().rev() {
            let (low, high) = sums[..2 << i].split_at_mut(1 << i);
            let mut acc = ProductChunk::ZERO;
            for (low, high) in low.iter_mut().zip(&*high) {
                acc.add(high);
                low.add(high);
            }
            *row = acc;
        }
    }
}

/// Row `r` by its definition: the sum of the payloads whose weight has bit `r`.
fn row_by_definition(weights: &[F], payloads: &[ProductChunk; PAYLOADS], r: usize) -> ProductChunk {
    let mut acc = ProductChunk::ZERO;
    for (w, payload) in weights[..BITS].iter().zip(payloads) {
        if [w.c0, w.c1][r / WORD_BITS] >> (r % WORD_BITS) & 1 == 1 {
            acc.add(payload);
        }
    }
    acc
}

#[test]
#[allow(
    clippy::large_stack_arrays,
    reason = "One quarter of payloads, as a worker of the product pass holds it."
)]
fn padded_group_sums_match_sums_over_whole_groups_for_any_group_sizes() {
    const BUCKET_EDGE: usize = 9;
    let mut rng = Rng::new(1601);
    let random = rng.ext_vec(BITS);
    let repeated = rng.ext();
    let pair = [rng.ext(), rng.ext()];
    // Digit values covering exact bucket boundary sizes (9, 10, and 1).
    let mut edges = random.clone();
    for (p, weight) in edges.iter_mut().enumerate().take(2 * BUCKET_EDGE + 2) {
        let v = match p {
            p if p < BUCKET_EDGE => 0x11,
            p if p <= 2 * BUCKET_EDGE => 0x22,
            _ => 0x33,
        };
        *weight = F::new(0x0101_0101_0101_0101 * v, 0x0101_0101_0101_0101 * v);
    }
    for weight in edges.iter_mut().skip(2 * BUCKET_EDGE + 2) {
        // No other position has those values in any digit.
        weight.c0 &= 0x0f0f_0f0f_0f0f_0f0f;
        weight.c1 &= 0x0f0f_0f0f_0f0f_0f0f;
    }
    let cases: [(&str, Vec<F>); 6] = [
        ("random weights", random),
        ("zero weights", vec![F::ZERO; BITS]),
        ("all-ones weights", vec![F::new(u64::MAX, u64::MAX); BITS]),
        ("one weight repeated", vec![repeated; BITS]),
        (
            "two weights",
            (0..BITS).map(|p| pair[usize::from(p % 3 == 0)]).collect(),
        ),
        ("groups at the bucket boundary", edges),
    ];
    for (name, weights) in &cases {
        let mut payloads = [ProductChunk::ZERO; PAYLOADS];
        for payload in &mut payloads[..BITS] {
            *payload = ProductChunk(std::array::from_fn(|_| rng.next_u64()));
        }
        let groups = Groups::new(weights);
        for (d, b) in groups.digits.iter().enumerate() {
            let listed = b.len1.len()
                + 2 * b.len2.len()
                + 3 * b.len3.len()
                + 4 * b.len4.len()
                + 5 * b.len5.len()
                + 6 * b.len6.len()
                + 7 * b.len7.len()
                + 8 * b.len8.len()
                + 9 * b.len9.len()
                + b.extra.len();
            let grouped = weights.iter().filter(|&&w| digit(w, d) != 0).count();
            assert_eq!(listed, grouped, "{name}, digit {d}");
        }
        // Scratch left by an earlier call must not reach the rows.
        let mut sums = [ProductChunk([u64::MAX; CHUNK_WORDS]); 1 << DIGIT_BITS];
        let mut rows = [ProductChunk([u64::MAX; CHUNK_WORDS]); FIELD_BITS];
        groups.add_rows(&payloads, &mut rows, &mut sums);
        let mut expected = [ProductChunk::ZERO; FIELD_BITS];
        add_rows_group_by_group(weights, &payloads, &mut expected);
        for (r, (row, expected)) in rows.iter().zip(&expected).enumerate() {
            assert_eq!(row.0, expected.0, "{name}, row {r}");
            assert_eq!(
                row.0,
                row_by_definition(weights, &payloads, r).0,
                "{name}, row {r}"
            );
        }
    }
    assert!(Groups::new(&cases[1].1)
        .digits
        .iter()
        .all(|b| b.extra.is_empty()));
    assert_eq!(
        Groups::new(&cases[2].1).digits[0].extra.len(),
        BITS - BUCKET_EDGE
    );
}

#[cfg(aarch64_neon_le)]
#[test]
#[allow(
    clippy::large_stack_arrays,
    reason = "One quarter of payloads, matching the prover worker layout."
)]
fn aarch64_neon_and_sha3_add_rows_match_portable_on_all_bucket_sizes() {
    let mut rng = Rng::new(4242);
    // Construct weights covering every bucket size 0..=12 plus large spills and boundary
    // digit values (1, 2, 3, 127, 128, 255).
    let mut sized_weights = vec![F::ZERO; BITS];
    let mut pos = 0;
    let bucket_plan: [(u64, usize); 14] = [
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (6, 6),
        (7, 7),
        (8, 8),
        (9, 9),
        (10, 10),
        (127, 11),
        (128, 12),
        (254, 15),
        (255, 20),
    ];
    for (val, count) in bucket_plan {
        let w = F::new(
            0x0101_0101_0101_0101_u64 * val,
            0x0101_0101_0101_0101_u64 * val,
        );
        for slot in &mut sized_weights[pos..pos + count] {
            *slot = w;
        }
        pos += count;
    }
    let mut single_weight = vec![F::ZERO; BITS];
    single_weight[0] = F::new(1, 0);

    let weight_cases: [(&str, Vec<F>); 5] = [
        ("zero", vec![F::ZERO; BITS]),
        ("single_word", single_weight),
        ("all_ones", vec![F::new(u64::MAX, u64::MAX); BITS]),
        ("all_bucket_sizes", sized_weights),
        ("random", rng.ext_vec(BITS)),
    ];

    let all_zeros_payloads = [ProductChunk::ZERO; PAYLOADS];
    let mut all_ones_payloads = [ProductChunk([u64::MAX; CHUNK_WORDS]); PAYLOADS];
    all_ones_payloads[ZERO_PAYLOAD as usize] = ProductChunk::ZERO;
    let mut random_payloads = [ProductChunk::ZERO; PAYLOADS];
    for payload in &mut random_payloads[..BITS] {
        *payload = ProductChunk(std::array::from_fn(|_| rng.next_u64()));
    }
    let payload_cases: [(&str, &[ProductChunk; PAYLOADS]); 3] = [
        ("all_zeros", &all_zeros_payloads),
        ("all_ones", &all_ones_payloads),
        ("random", &random_payloads),
    ];

    for (w_name, weights) in &weight_cases {
        let groups = Groups::new(weights);
        for (p_name, payloads) in payload_cases {
            let mut expected = [ProductChunk([u64::MAX; CHUNK_WORDS]); FIELD_BITS];
            let mut expected_sums = [ProductChunk([u64::MAX; CHUNK_WORDS]); 1 << DIGIT_BITS];
            groups.add_rows_portable(payloads, &mut expected, &mut expected_sums);

            // Exercise the baseline NEON kernel directly even when SHA3 is available.
            let mut neon_rows = [ProductChunk([u64::MAX; CHUNK_WORDS]); FIELD_BITS];
            let mut neon_sums = [ProductChunk([u64::MAX; CHUNK_WORDS]); 1 << DIGIT_BITS];
            // SAFETY: the target enables NEON and `groups.digits` comes from `Groups::new`.
            unsafe {
                aarch64_rows::add_rows_neon(
                    &groups.digits,
                    payloads,
                    &mut neon_rows,
                    &mut neon_sums,
                );
            }
            for (r, (got, exp)) in neon_rows.iter().zip(&expected).enumerate() {
                assert_eq!(got.0, exp.0, "neon mismatch w={w_name} p={p_name} row={r}");
            }

            // Exercise the runtime-detected SHA3 EOR3 kernel when supported.
            let has_sha3 = std::arch::is_aarch64_feature_detected!("sha3");
            if *w_name == "zero" && p_name == "all_zeros" {
                eprintln!("aarch64_neon_and_sha3_add_rows: has_sha3={has_sha3}");
                if std::env::var_os("DOVETAIL_REQUIRE_SHA3").as_deref() == Some("1".as_ref()) {
                    assert!(
                        has_sha3,
                        "DOVETAIL_REQUIRE_SHA3=1 set but aarch64 sha3 feature was not detected"
                    );
                }
            }
            if has_sha3 {
                let mut sha3_rows = [ProductChunk([u64::MAX; CHUNK_WORDS]); FIELD_BITS];
                let mut sha3_sums = [ProductChunk([u64::MAX; CHUNK_WORDS]); 1 << DIGIT_BITS];
                // SAFETY: `sha3` was verified above and `groups.digits` comes from `Groups::new`.
                unsafe {
                    aarch64_rows::add_rows_sha3(
                        &groups.digits,
                        payloads,
                        &mut sha3_rows,
                        &mut sha3_sums,
                    );
                }
                for (r, (got, exp)) in sha3_rows.iter().zip(&expected).enumerate() {
                    assert_eq!(got.0, exp.0, "sha3 mismatch w={w_name} p={p_name} row={r}");
                }
            }
        }
    }
    // Keep `all_zeros_payloads` mutated/used cleanly.
    assert_eq!(all_zeros_payloads[0].0, [0; CHUNK_WORDS]);
}

#[test]
fn buckets_keep_positions_in_order_across_the_ninth_entry() {
    let mut weights = vec![F::ZERO; BITS];
    for (i, weight) in weights.iter_mut().take(22).enumerate() {
        // The larger digit occurs first in the input, but last in the output.
        let byte = if i % 2 == 0 { 7 } else { 3 };
        let repeated = 0x0101_0101_0101_0101 * byte;
        *weight = F::new(repeated, repeated);
    }
    let buckets = DigitBuckets::build_digit(&weights, 0);
    assert_eq!(
        buckets.len9,
        [
            (3, [1, 3, 5, 7, 9, 11, 13, 15, 17]),
            (7, [0, 2, 4, 6, 8, 10, 12, 14, 16]),
        ]
    );
    assert_eq!(buckets.extra, [(3, 19), (3, 21), (7, 18), (7, 20)]);
}
