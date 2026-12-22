use super::*;

struct Lcg(u64);

impl Lcg {
    fn word(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    fn residue(&mut self) -> u32 {
        (self.word() % Q64) as u32
    }

    fn element(&mut self) -> Ext6 {
        Ext6(core::array::from_fn(|_| self.residue()))
    }

    fn table(&mut self, len: usize) -> Planes {
        let elements: Vec<Ext6> = (0..len).map(|_| self.element()).collect();
        Planes::from_elements(&elements)
    }
}

fn power(base: u64, mut exponent: u64) -> u64 {
    let (mut result, mut square) = (1_u64, base % Q64);
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result * square % Q64;
        }
        square = square * square % Q64;
        exponent >>= 1;
    }
    result
}

/// The product by the definition: the plain product with every
/// coefficient reduced, then `x^6 = 7`.
fn schoolbook(left: Ext6, right: Ext6) -> Ext6 {
    let mut product = [0_u64; PRODUCT];
    for i in 0..DEGREE {
        for j in 0..DEGREE {
            let term = u64::from(left.0[i]) * u64::from(right.0[j]) % Q64;
            product[i + j] = (product[i + j] + term) % Q64;
        }
    }
    let mut words = [0_u32; DEGREE];
    for (k, word) in words.iter_mut().enumerate() {
        let high = if k + DEGREE < PRODUCT {
            product[k + DEGREE]
        } else {
            0
        };
        *word = ((product[k] + NON_RESIDUE64 * high) % Q64) as u32;
    }
    Ext6(words)
}

fn pow_ext6(mut base: Ext6, mut exponent: u64) -> Ext6 {
    let mut result = Ext6::ONE;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = result * base;
        }
        base = base * base;
        exponent >>= 1;
    }
    result
}

#[test]
fn seven_is_neither_a_square_nor_a_cube_and_two_and_three_divide_q_minus_one() {
    assert_eq!((Q64 - 1) % 6, 0);
    assert_ne!(power(NON_RESIDUE64, (Q64 - 1) / 2), 1);
    assert_ne!(power(NON_RESIDUE64, (Q64 - 1) / 3), 1);
}

/// Direct irreducibility verification via Rabin's criterion and Frobenius
/// norms in `F_q[u]/(u^6 - 7)`: `u^{q^k} != u` for `1 <= k <= 5`,
/// `u^{q^6} = u`, `u^{q^2} - u` and `u^{q^3} - u` are units (nonzero norms
/// in `F_q`), and sampled nonzero elements all have nonzero Frobenius norm.
#[test]
fn frobenius_orbit_of_generator_has_period_six_and_norms_are_nonzero() {
    let x = Ext6([0, 1, 0, 0, 0, 0]);
    let mut cur = x;
    let mut orbit = [Ext6::ZERO; DEGREE];
    for (step, slot) in orbit.iter_mut().enumerate() {
        cur = pow_ext6(cur, Q64);
        *slot = cur;
        if step + 1 < DEGREE {
            assert_ne!(cur, x, "Frobenius orbit must not close before degree 6");
        } else {
            assert_eq!(cur, x, "u^(q^6) must equal u");
        }
    }

    let norm = |a: Ext6| -> Ext6 {
        let mut acc = a;
        let mut conj = a;
        for _ in 1..DEGREE {
            conj = pow_ext6(conj, Q64);
            acc = acc * conj;
        }
        acc
    };

    // Check `u^(q^2) - u` and `u^(q^3) - u` are units (Rabin's criterion for degree 6).
    for diff in [orbit[1] - x, orbit[2] - x] {
        let n = norm(diff);
        assert_ne!(n.words()[0], 0, "gcd(u^(q^d) - u, u^6 - 7) must be 1");
        assert_eq!(&n.words()[1..], &[0; DEGREE - 1]);
    }

    // Check nonzero Frobenius norms on basis combinations and random nonzero elements.
    let mut lcg = Lcg(137);
    let mut samples = vec![
        Ext6::ONE,
        x,
        x * x,
        Ext6::ONE + x,
        Ext6::ONE - x,
        Ext6([Q - 1; DEGREE]),
    ];
    for _ in 0..32 {
        let elem = lcg.element();
        if elem != Ext6::ZERO {
            samples.push(elem);
        }
    }
    for a in samples {
        let n = norm(a);
        assert_eq!(&n.words()[1..], &[0; DEGREE - 1], "norm lies in F_q");
        assert_ne!(n.words()[0], 0, "nonzero element has nonzero norm");
    }
}

#[test]
fn reductions_agree_with_the_remainder() {
    let mut lcg = Lcg(11);
    let edges = [0, 1, Q64 - 1, Q64, Q64 + 1, 2 * Q64, 3 * Q64 - 1];
    for &value in &edges {
        assert_eq!(u64::from(reduce46(value)), value % Q64);
        assert_eq!(u64::from(reduce55(value)), value % Q64);
    }
    for top in [(1_u64 << 46) - 1, (1 << 46) - Q64, (1 << 46) - Q64 - 1] {
        assert_eq!(u64::from(reduce46(top)), top % Q64);
    }
    for top in [(1_u64 << 55) - 1, (1 << 55) - Q64, 1 << 54] {
        assert_eq!(u64::from(reduce55(top)), top % Q64);
    }
    for _ in 0..20_000 {
        let value = lcg.word();
        let small = value & ((1 << 46) - 1);
        let wide = value & ((1 << 55) - 1);
        assert_eq!(u64::from(reduce46(small)), small % Q64);
        assert_eq!(u64::from(reduce55(wide)), wide % Q64);
        let multiple = (value % (1 << 23)) * Q64;
        assert_eq!(reduce46(multiple), 0);
        assert_eq!(u64::from(reduce46(multiple + Q64 - 1)), Q64 - 1);
    }
}

#[test]
fn the_product_is_the_schoolbook_product_and_the_field_laws_hold() {
    let mut lcg = Lcg(23);
    let x = Ext6([0, 1, 0, 0, 0, 0]);
    let mut sixth = Ext6::ONE;
    for _ in 0..DEGREE {
        sixth = sixth * x;
    }
    assert_eq!(sixth, Ext6::from_base(NON_RESIDUE));
    let top = Ext6([Q - 1; DEGREE]);
    assert_eq!(top * top, schoolbook(top, top));
    for _ in 0..2_000 {
        let (a, b, c) = (lcg.element(), lcg.element(), lcg.element());
        assert_eq!(a * b, schoolbook(a, b));
        assert_eq!(a * b, b * a);
        assert_eq!((a * b) * c, a * (b * c));
        assert_eq!(a * (b + c), a * b + a * c);
        assert_eq!(a - b + b, a);
        assert_eq!(a + (-a), Ext6::ZERO);
        assert_eq!(a * Ext6::ONE, a);
        let residue = lcg.residue();
        assert_eq!(a.mul_base(residue), a * Ext6::from_base(residue));
    }
}

#[test]
fn an_element_has_one_encoding_and_a_word_at_q_is_refused() {
    let mut lcg = Lcg(31);
    for _ in 0..200 {
        let element = lcg.element();
        assert_eq!(Ext6::from_bytes(&element.to_bytes()), Some(element));
    }
    let top = Ext6([Q - 1; DEGREE]);
    assert_eq!(Ext6::from_bytes(&top.to_bytes()), Some(top));
    for word in 0..DEGREE {
        for value in [Q, Q + 1, (1 << 23) - 1, 1 << 23, (1 << 24) - 1] {
            let mut bytes = top.to_bytes();
            bytes[3 * word..3 * word + 3].copy_from_slice(&value.to_le_bytes()[..3]);
            assert_eq!(Ext6::from_bytes(&bytes), None, "word {word} at {value}");
        }
    }
    assert_eq!(Ext6::new([0, 0, 0, 0, 0, Q]), None);
}

#[test]
fn the_sample_is_the_first_six_accepted_candidates() {
    // The second candidate is `2^23 - 1`, which is not below `q`.
    let mut bytes = Vec::new();
    for value in [5_u32, (1 << 23) - 1, 6, 7, 8, 9, 10, 11] {
        bytes.extend_from_slice(&value.to_le_bytes()[..3]);
    }
    assert_eq!(Ext6::sample(&bytes), Some(Ext6([5, 6, 7, 8, 9, 10])));
    // The top bit of the third byte of a candidate is not read.
    bytes[2] |= 0x80;
    assert_eq!(Ext6::sample(&bytes), Some(Ext6([5, 6, 7, 8, 9, 10])));
    assert_eq!(Ext6::sample(&bytes[..3 * 6]), None);
    assert_eq!(Ext6::sample(&[]), None);
}

fn naive_pairs(weights: &[Ext6], values: &[Ext6]) -> [Ext6; 2] {
    let half = weights.len() / 2;
    let mut sums = [Ext6::ZERO; 2];
    for cell in 0..half {
        sums[0] = sums[0] + weights[cell] * values[cell];
        sums[1] =
            sums[1] + (weights[half + cell] - weights[cell]) * (values[half + cell] - values[cell]);
    }
    sums
}

fn elements(table: &Planes) -> Vec<Ext6> {
    (0..table.len()).map(|cell| table.get(cell)).collect()
}

#[test]
fn the_sums_of_a_round_are_those_of_the_cells_one_by_one() {
    let mut lcg = Lcg(47);
    // Lengths below, at and above one block of the lazy sums.
    for len in [2, 6, 2 * BLOCK, 2 * BLOCK + 2, 6 * BLOCK + 10] {
        let weights = lcg.table(len);
        let values = lcg.table(len);
        let expected = naive_pairs(&elements(&weights), &elements(&values));
        assert_eq!(pair_sums(&weights, &values, 0, len / 2), expected);
        // The pairs in two runs add up to the pairs in one.
        let cut = len / 4;
        let [a0, a1] = pair_sums(&weights, &values, 0, cut);
        let [b0, b1] = pair_sums(&weights, &values, cut, len / 2);
        assert_eq!([a0 + b0, a1 + b1], expected);
        let base: Vec<u32> = (0..len).map(|_| lcg.residue()).collect();
        let lifted: Vec<Ext6> = base.iter().map(|&word| Ext6::from_base(word)).collect();
        assert_eq!(
            pair_sums_base(&weights, &base, 0, len / 2),
            naive_pairs(&elements(&weights), &lifted)
        );
        let mut total = Ext6::ZERO;
        for cell in 0..len {
            total = total + weights.get(cell) * values.get(cell);
        }
        assert_eq!(inner_product(&weights, &values), total);
    }
}

#[test]
fn the_sums_of_a_pair_of_rows_are_those_of_the_cells_one_by_one() {
    let mut lcg = Lcg(53);
    for row in [1, 5, BLOCK, BLOCK + 3] {
        let shared = lcg.table(row);
        let values = lcg.table(4 * row);
        let base: Vec<u32> = (0..4 * row).map(|_| lcg.residue()).collect();
        let (low, high) = (row, 3 * row);
        let mut expected = [Ext6::ZERO; 2];
        let mut expected_base = [Ext6::ZERO; 2];
        for cell in 0..row {
            let weight = shared.get(cell);
            let (f0, f1) = (values.get(low + cell), values.get(high + cell));
            expected[0] = expected[0] + weight * f0;
            expected[1] = expected[1] + weight * (f1 - f0);
            let (b0, b1) = (
                Ext6::from_base(base[low + cell]),
                Ext6::from_base(base[high + cell]),
            );
            expected_base[0] = expected_base[0] + weight * b0;
            expected_base[1] = expected_base[1] + weight * (b1 - b0);
        }
        assert_eq!(row_sums(&shared, &values, low, high), expected);
        assert_eq!(row_sums_base(&shared, &base, low, high), expected_base);
    }
}

#[test]
fn a_fold_binds_the_top_variable_cell_by_cell() {
    let mut lcg = Lcg(61);
    for len in [2, 10, 2 * BLOCK + 6] {
        for cells in [1, 7, BLOCK, 4 * BLOCK] {
            let challenge = lcg.element();
            let mut table = lcg.table(len);
            let before = elements(&table);
            table.fold_with(challenge, cells, |tasks| {
                tasks.into_iter().for_each(FoldTask::run);
            });
            assert_eq!(table.len(), len / 2);
            for cell in 0..len / 2 {
                let (low, high) = (before[cell], before[len / 2 + cell]);
                assert_eq!(table.get(cell), low + challenge * (high - low));
            }
            let base: Vec<u32> = (0..len).map(|_| lcg.residue()).collect();
            let folded = Planes::folded_base(&base, challenge, cells, |tasks| {
                tasks.into_iter().for_each(BaseFoldTask::run);
            });
            assert_eq!(folded.len(), len / 2);
            for cell in 0..len / 2 {
                let low = Ext6::from_base(base[cell]);
                let high = Ext6::from_base(base[len / 2 + cell]);
                assert_eq!(folded.get(cell), low + challenge * (high - low));
            }
        }
    }
}

fn fold_all(tasks: Vec<FoldTask<'_>>) {
    tasks.into_iter().for_each(FoldTask::run);
}

fn add_sums(tasks: Vec<FoldSumTask<'_>>) -> [Ext6; 2] {
    tasks
        .into_iter()
        .map(FoldSumTask::run)
        .fold([Ext6::ZERO; 2], |sum, part| {
            [sum[0] + part[0], sum[1] + part[1]]
        })
}

#[test]
fn a_fold_with_sums_gives_the_fold_and_the_sums_of_the_next_round() {
    let mut lcg = Lcg(67);
    for len in [4, 8, 20, 4 * BLOCK, 4 * BLOCK + 12, 4 * BLOCK + 20] {
        for cells in [1, 7, BLOCK, 4 * BLOCK] {
            let challenge = lcg.element();
            let weights = lcg.table(len);
            let values = lcg.table(len);
            let base: Vec<u32> = (0..len).map(|_| lcg.residue()).collect();
            // One fold and then the sums of the folded tables.
            let mut folded_weights = weights.clone();
            let mut folded_values = values.clone();
            folded_weights.fold_with(challenge, cells, fold_all);
            folded_values.fold_with(challenge, cells, fold_all);
            let folded_base = Planes::folded_base(&base, challenge, cells, |tasks| {
                tasks.into_iter().for_each(BaseFoldTask::run);
            });
            let expected = pair_sums(&folded_weights, &folded_values, 0, len / 4);
            let expected_base = pair_sums(&folded_weights, &folded_base, 0, len / 4);
            // Both in one pass.
            let mut left = weights.clone();
            let mut right = values.clone();
            let sums = left.fold_sum_with(&mut right, challenge, cells, add_sums);
            assert_eq!(sums, expected);
            assert_eq!((left.len(), right.len()), (len / 2, len / 2));
            assert_eq!(elements(&left), elements(&folded_weights));
            assert_eq!(elements(&right), elements(&folded_values));
            let mut left = weights.clone();
            let (bound, sums) = left.fold_sum_base_with(&base, challenge, cells, add_sums);
            assert_eq!(sums, expected_base);
            assert_eq!(elements(&left), elements(&folded_weights));
            assert_eq!(elements(&bound), elements(&folded_base));
        }
    }
}

#[test]
fn the_equality_tables_put_the_first_coordinate_on_the_top_bit() {
    let mut lcg = Lcg(71);
    assert_eq!(equality_table(&[]), vec![Ext6::ONE]);
    let point = [lcg.element(), lcg.element(), lcg.element()];
    let other = [lcg.element(), lcg.element(), lcg.element()];
    let table = equality_table(&point);
    let second = equality_table(&other);
    let joint = joint_table(&point, &other);
    assert_eq!(table.len(), 8);
    let mut total = Ext6::ZERO;
    for index in 0..8_usize {
        let mut expected = Ext6::ONE;
        for (coordinate, &value) in point.iter().enumerate() {
            let bit = (index >> (2 - coordinate)) & 1;
            expected = expected * if bit == 1 { value } else { Ext6::ONE - value };
        }
        assert_eq!(table[index], expected);
        assert_eq!(joint[index], table[index] * second[index]);
        total = total + table[index];
    }
    assert_eq!(total, Ext6::ONE);
}

#[test]
fn the_runs_of_a_table_cover_every_cell_once() {
    let mut table = Planes::zeroed(10);
    let chunks = table.chunks_mut(4);
    assert_eq!(chunks.len(), 3);
    for (index, mut chunk) in chunks.into_iter().enumerate() {
        for plane in &mut chunk {
            assert_eq!(plane.len(), if index == 2 { 2 } else { 4 });
            plane.fill(index as u32 + 1);
        }
    }
    for cell in 0..10 {
        assert_eq!(table.get(cell), Ext6([cell as u32 / 4 + 1; DEGREE]));
    }
    let mut scaled = Planes::from_base(&[1, 2, 3]);
    scaled.scale(Ext6::from_base(5));
    assert_eq!(scaled.get(2), Ext6::from_base(15));
    // The inner sum of a run with residues, and the planes of scaled
    // elements, below and above one block of the lazy sums.
    let mut lcg = Lcg(73);
    for len in [1, BLOCK, 2 * BLOCK + 5] {
        let mut table = lcg.table(len);
        let cells = elements(&table);
        let words: Vec<u32> = (0..len).map(|_| lcg.residue()).collect();
        let factor = lcg.element();
        let mut expected = Ext6::ZERO;
        for (&cell, &word) in cells.iter().zip(&words) {
            expected = expected + cell * Ext6::from_base(word);
        }
        let mut planes: [Vec<u32>; DEGREE] = core::array::from_fn(|_| vec![0; len]);
        {
            let mut planes = planes.each_mut().map(Vec::as_mut_slice);
            scaled_planes(&cells, factor, &mut planes);
        }
        for (cell, &element) in cells.iter().enumerate() {
            let scaled = Ext6(core::array::from_fn(|k| planes[k][cell]));
            assert_eq!(scaled, element * factor);
        }
        let chunks = table.chunks_mut(len);
        assert_eq!(chunk_inner(&chunks[0], &words), expected);
    }
}

#[test]
fn combine_two_records_matches_element_arithmetic() {
    let mut lcg = Lcg(91);
    let stride = 300;
    let q_count = 3;

    let mut table2 = lcg.table(2 * q_count * stride);
    let orig2 = elements(&table2);
    let factors2: Vec<[Ext6; 2]> = (0..q_count)
        .map(|_| core::array::from_fn(|_| lcg.element()))
        .collect();
    table2.combine_two_records_with(stride, &factors2, |tasks| {
        for task in tasks {
            task.run();
        }
    });
    assert_eq!(table2.len(), q_count * stride);
    for q in 0..q_count {
        for c in 0..stride {
            let want = factors2[q][0] * orig2[q * stride + c]
                + factors2[q][1] * orig2[(q + q_count) * stride + c];
            assert_eq!(table2.get(q * stride + c), want);
        }
    }
}

#[test]
fn scale_plane_slices_refuses_a_short_plane_before_any_write() {
    const LEN: usize = 256;
    let planes = [[7_u32; LEN]; 2 * DEGREE];
    for short in 0..2 * DEGREE {
        for cut in [1, 8, LEN] {
            let len = |plane: usize| if plane == short { LEN - cut } else { LEN };
            let src: [&[u32]; DEGREE] = core::array::from_fn(|k| &planes[k][..len(k)]);
            let mut dst = [[Q; LEN]; DEGREE];
            let mut index = DEGREE..;
            let mut out = dst
                .each_mut()
                .map(|plane| &mut plane[..len(index.next().expect("a plane"))]);
            let run = std::panic::AssertUnwindSafe(|| {
                scale_plane_slices(&src, Ext6::ONE, &mut out);
            });
            assert!(std::panic::catch_unwind(run).is_err(), "plane {short}");
            assert_eq!(dst, [[Q; LEN]; DEGREE], "plane {short} without {cut} words");
        }
    }
}

#[test]
#[allow(
    clippy::needless_range_loop,
    reason = "the loop is written over the index"
)]
fn scale_plane_slices_matches_schoolbook_and_reaches_bound() {
    let mut lcg = Lcg(103);
    for len in [1, 7, BLOCK, BLOCK + 5] {
        let tbl = lcg.table(len);
        let factor = lcg.element();
        let src_refs: [&[u32]; DEGREE] = core::array::from_fn(|k| tbl.planes[k].as_slice());
        let mut dst: [Vec<u32>; DEGREE] = core::array::from_fn(|_| vec![0; len]);
        {
            let mut dst_refs: [&mut [u32]; DEGREE] = dst.each_mut().map(Vec::as_mut_slice);
            scale_plane_slices(&src_refs, factor, &mut dst_refs);
        }
        for i in 0..len {
            let got = Ext6::new(core::array::from_fn(|k| dst[k][i])).expect("canonical");
            assert_eq!(got, schoolbook(tbl.get(i), factor));
        }
    }

    // Row 9 bound: scale_plane_slices acc = sum_{m=0}^{5} M[k][m] * src[m][i]
    //   <= 6 * (q - 1)^2 = 6 * 8_380_416^2 = 421_388_234_006_528 < 2^48.6 < 2^55.
    let top = Ext6([Q - 1; DEGREE]);
    let matrix = multiplication_matrix(top);
    let bound = 6_u64 * (Q64 - 1) * (Q64 - 1);
    let max_acc = matrix
        .iter()
        .map(|row| row.iter().map(|&m| m * (Q64 - 1)).sum::<u64>())
        .max()
        .expect("nonempty");
    assert!(
        max_acc >= bound / 2,
        "must reach at least half of row 9 bound"
    );
    assert!(max_acc < (1_u64 << 55));

    let src_vecs: [Vec<u32>; DEGREE] = core::array::from_fn(|_| vec![Q - 1; BLOCK]);
    let src_refs: [&[u32]; DEGREE] = core::array::from_fn(|k| src_vecs[k].as_slice());
    let mut dst: [Vec<u32>; DEGREE] = core::array::from_fn(|_| vec![0; BLOCK]);
    {
        let mut dst_refs: [&mut [u32]; DEGREE] = dst.each_mut().map(Vec::as_mut_slice);
        scale_plane_slices(&src_refs, top, &mut dst_refs);
    }
    let want = schoolbook(top, top);
    for i in 0..BLOCK {
        let got = Ext6::new(core::array::from_fn(|k| dst[k][i])).expect("canonical");
        assert_eq!(got, want);
    }
}

#[test]
#[allow(clippy::too_many_lines, reason = "the body is one sequence of steps")]
fn delayed_accumulators_in_extension_reach_bounds_and_match_schoolbook() {
    let top = Ext6([Q - 1; DEGREE]);
    let zero = Ext6::ZERO;

    // Rows 1 to 5 (add_products via pair_sums on BLOCK = 256 pairs):
    // With w0 = 0, w1 = [q - 1; 6], f0 = 0, f1 = [q - 1; 6], every
    // difference is (q - 1) + q - 0 = 2q - 1.
    //   row 3: l_sum, r_sum = 2 * (2q - 1) = 4q - 2 = 33_521_666 < 2^25 < 2^32.
    //   row 1: p0[2], p1[2] = 3 * 256 * (2q - 1)^2 = 215_750_827_539_464_960 < 2^57.6 < 2^64.
    //   row 2: p2[2]        = 3 * 256 * (4q - 2)^2 = 863_003_310_157_859_840 < 2^59.6 < 2^64.
    //   row 5: sums[5]      = 6 * 256 * (2q - 1)^2 = 431_501_655_078_929_920 < 2^58.6 < 2^64.
    let diff_max = 2 * Q64 - 1;
    let row3_bound = 2 * diff_max;
    let row1_bound = 3 * (BLOCK as u64) * diff_max * diff_max;
    let row2_bound = 3 * (BLOCK as u64) * row3_bound * row3_bound;
    let row5_bound = 6 * (BLOCK as u64) * diff_max * diff_max;
    assert!(row3_bound < u64::from(u32::MAX));
    assert!(row1_bound < u64::MAX);
    assert!(row2_bound < u64::MAX);
    assert!(row5_bound < u64::MAX);

    let mut extreme_elems = vec![zero; 2 * BLOCK];
    for elem in &mut extreme_elems[BLOCK..] {
        *elem = top;
    }
    let w_tbl = Planes::from_elements(&extreme_elems);
    let f_tbl = Planes::from_elements(&extreme_elems);
    let expected_pair = naive_pairs(&extreme_elems, &extreme_elems);
    assert_eq!(pair_sums(&w_tbl, &f_tbl, 0, BLOCK), expected_pair);
    // Also check inner_product at all (q - 1).
    let all_top = vec![top; 2 * BLOCK];
    let all_top_tbl = Planes::from_elements(&all_top);
    let mut want_ip = Ext6::ZERO;
    for _ in 0..2 * BLOCK {
        want_ip = want_ip + schoolbook(top, top);
    }
    assert_eq!(inner_product(&all_top_tbl, &all_top_tbl), want_ip);

    // Row 6 (fold_cells value):
    //   bound = (q - 1) + 6 * (q - 1) * (2q - 1) < 2^49.6 < 2^55.
    // With low = 0, high = [q - 1; 6], challenge = [q - 1; 6],
    // d_k = 2q - 1 and every entry of multiplication_matrix(top) is >= q - 7.
    let matrix = multiplication_matrix(top);
    let row6_bound = (Q64 - 1) + 6 * (Q64 - 1) * (2 * Q64 - 1);
    let row6_reached = matrix
        .iter()
        .map(|row| row.iter().map(|&m| m * (2 * Q64 - 1)).sum::<u64>())
        .max()
        .expect("nonempty");
    assert!(
        row6_reached >= row6_bound / 2,
        "must reach at least half of row 6 bound"
    );
    let mut fold_tbl = w_tbl.clone();
    fold_tbl.fold_with(top, BLOCK, fold_all);
    let want_fold = schoolbook(top, top);
    for c in 0..BLOCK {
        assert_eq!(fold_tbl.get(c), want_fold);
    }

    // Rows 7 and 8 (BaseGroupedSumTask::<4>::run lo_acc, hi_acc, value_steps):
    //   row 7 bound = 4 * (q - 1)^2 = 280_925_489_337_686 < 2^48 < 2^55.
    //   row 8 bound = (q - 1) + q - 0 = 2q - 1 < 2^24.
    let row7_bound = 4 * (Q64 - 1) * (Q64 - 1);
    let row7_reached = 4 * (Q64 - 1) * (Q64 - 1);
    assert!(row7_reached >= row7_bound / 2);
    let blocks = 2_usize;
    let stride = BLOCK;
    let quarter = blocks * stride;
    let w4_top = [top; 4];
    // Lower block base = 0 -> vlo = 0; upper block base = q - 1 -> hi_acc = 4 * (q - 1)^2.
    let mut base_max = vec![0_u32; 4 * quarter];
    for m in 0..4 {
        let start = (4 + m) * stride;
        for c in 0..stride {
            base_max[start + c] = Q - 1;
        }
    }
    let weights_q = Planes::from_elements(&extreme_elems);
    let (fused_tbl, fused_sums) =
        Planes::fold_base_grouped_sum_with(&weights_q, &base_max, stride, w4_top, BLOCK, |tasks| {
            tasks
                .into_iter()
                .map(BaseGroupedSumTask::run)
                .fold([Ext6::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
        });
    let ref_tbl = Planes::folded_base_grouped(&base_max, stride, w4_top, BLOCK, |tasks| {
        tasks.into_iter().for_each(BaseGroupedTask::run);
    });
    assert_eq!(elements(&fused_tbl), elements(&ref_tbl));
    assert_eq!(fused_sums, naive_pairs(&extreme_elems, &elements(&ref_tbl)));

    // Exact row 8 worst case: w4 = [top, 0, 0, 0], lo base = 0 -> vlo = 0,
    // hi base = 1 -> vhi = q - 1, so value_steps = (q - 1) + q - 0 = 2q - 1.
    let w4_step = [top, Ext6::ZERO, Ext6::ZERO, Ext6::ZERO];
    let mut base_step = vec![0_u32; 4 * quarter];
    for c in 0..stride {
        base_step[4 * stride + c] = 1;
    }
    let (step_tbl, step_sums) = Planes::fold_base_grouped_sum_with(
        &weights_q,
        &base_step,
        stride,
        w4_step,
        BLOCK,
        |tasks| {
            tasks
                .into_iter()
                .map(BaseGroupedSumTask::run)
                .fold([Ext6::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
        },
    );
    assert_eq!(step_tbl.get(0), Ext6::ZERO);
    assert_eq!(step_tbl.get(stride), top);
    let row8_reached = u64::from(top.words()[0]) + Q64 - u64::from(Ext6::ZERO.words()[0]);
    assert_eq!(row8_reached, 2 * Q64 - 1);
    let ref_step_tbl = Planes::folded_base_grouped(&base_step, stride, w4_step, BLOCK, |tasks| {
        tasks.into_iter().for_each(BaseGroupedTask::run);
    });
    assert_eq!(elements(&step_tbl), elements(&ref_step_tbl));
    assert_eq!(
        step_sums,
        naive_pairs(&extreme_elems, &elements(&ref_step_tbl))
    );
}

#[test]
fn grouped_base_fold_and_fused_sums_match_reference() {
    let mut lcg = Lcg(0x4242_0001_u64);
    // Leave three scalar cells after the final four-lane vector.
    let stride = 303_usize;

    // M = 4 with even block counts (fused sum path) and single block (non-fused path).
    for blocks in [1_usize, 2, 6] {
        let base: Vec<u32> = (0..4 * blocks * stride).map(|_| lcg.residue()).collect();
        let w4: [Ext6; 4] = core::array::from_fn(|_| lcg.element());
        let folded = Planes::folded_base_grouped(&base, stride, w4, 512, |tasks| {
            for task in tasks {
                task.run();
            }
        });
        assert_eq!(folded.len(), blocks * stride);
        for q in 0..blocks {
            for c in 0..stride {
                let mut want = Ext6::ZERO;
                for m in 0..4 {
                    want = want + w4[m].mul_base(base[(q * 4 + m) * stride + c]);
                }
                assert_eq!(folded.get(q * stride + c), want);
            }
        }
        if blocks >= 2 {
            let weights_tbl = lcg.table(blocks * stride);
            let (fused, sums) =
                Planes::fold_base_grouped_sum_with(&weights_tbl, &base, stride, w4, 512, |tasks| {
                    tasks
                        .into_iter()
                        .map(BaseGroupedSumTask::run)
                        .fold([Ext6::ZERO; 2], |a, b| [a[0] + b[0], a[1] + b[1]])
                });
            assert_eq!(elements(&fused), elements(&folded));
            assert_eq!(
                sums,
                pair_sums(&weights_tbl, &folded, 0, (blocks / 2) * stride)
            );
        }
    }
}
