use super::*;
use core::iter::Sum;
use core::ops::{AddAssign, Mul};
use dovetail_proof::binary_to_prime_lift::{
    check_message, encode, Coefficients, Weight, MESSAGE_BYTES,
};
use jolt_field::{Ring, Zero};

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mixed = (*state ^ (*state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

fn binary_point(variables: usize, state: &mut u64) -> Vec<Gf128> {
    (0..variables)
        .map(|_| Gf128::new(splitmix(state), splitmix(state)))
        .collect()
}

fn extension_element(state: &mut u64) -> Ext2 {
    let constant = Fp::from_u64(splitmix(state));
    Ext2::new(constant, Fp::from_u64(splitmix(state)))
}

fn bit(bits: &[u64], index: usize) -> bool {
    (bits[index / 64] >> (index % 64)) & 1 == 1
}

// One factor per variable, from the definition of the equality polynomial.
fn binary_equality(point: &[Gf128], index: usize) -> Gf128 {
    let mut product = Gf128::ONE;
    for (variable, &coordinate) in point.iter().enumerate() {
        product *= if (index >> variable) & 1 == 1 {
            coordinate
        } else {
            coordinate + Gf128::ONE
        };
    }
    product
}

// The binary claim from its definition, one cube point at a time.
fn direct_claim(bits: &[u64], point: &[Gf128]) -> Gf128 {
    let mut claim = Gf128::ZERO;
    for index in 0..1 << point.len() {
        if bit(bits, index) {
            claim += binary_equality(point, index);
        }
    }
    claim
}

// The lift of one field element at `xi`, one coefficient at a time.
fn direct_lift(entry: Gf128, xi: Ext2) -> Ext2 {
    let limbs = entry.limbs();
    let mut value = Ext2::zero();
    let mut power = Ext2::one();
    for term in 0..LIFT_TERMS {
        if (limbs[term / 64] >> (term % 64)) & 1 == 1 {
            value += power;
        }
        power *= xi;
    }
    value
}

fn direct_weight(shape: Shape, point: &[Gf128], xi: Ext2, index: usize) -> Ext2 {
    let mut value = Ext2::one();
    let mut offset = 0;
    for width in [shape.first(), shape.second(), shape.third()] {
        let chunk = &point[offset..offset + width];
        value *= direct_lift(binary_equality(chunk, index >> offset), xi);
        offset += width;
    }
    value
}

// Sum of `first[low] rest[row]` over the one bits, one row of the first
// chunk at a time. It never forms a table over the whole cube.
fn weighted_bit_sum<T>(bits: &[u64], first: &[T], rest: &[T], zero: T) -> T
where
    T: Copy + Send + Sync + AddAssign + Mul<Output = T> + Sum,
{
    let row_term = |row: &[u64], factor: T| {
        let mut sum = zero;
        for (word, &word_bits) in row.iter().enumerate() {
            let mut live = word_bits;
            while live != 0 {
                sum += first[64 * word + live.trailing_zeros() as usize];
                live &= live - 1;
            }
        }
        sum * factor
    };
    let row_words = first.len() / 64;
    #[cfg(feature = "parallel")]
    {
        bits.par_chunks_exact(row_words)
            .zip(rest)
            .map(|(row, &factor)| row_term(row, factor))
            .sum()
    }
    #[cfg(not(feature = "parallel"))]
    {
        bits.chunks_exact(row_words)
            .zip(rest)
            .map(|(row, &factor)| row_term(row, factor))
            .sum()
    }
}

fn chunked_claim(shape: Shape, bits: &[u64], point: &[Gf128]) -> Gf128 {
    let (first, rest) = point.split_at(shape.first());
    weighted_bit_sum(
        bits,
        &equality_table(first),
        &equality_table(rest),
        Gf128::ZERO,
    )
}

fn chunked_linear_sum(weight: &Weight, bits: &[u64]) -> Ext2 {
    let mut rest = Vec::with_capacity(weight.second().len() * weight.third().len());
    for &third in weight.third() {
        for &second in weight.second() {
            rest.push(second * third);
        }
    }
    weighted_bit_sum(bits, weight.first(), &rest, Ext2::zero())
}

fn small_shapes() -> Vec<Shape> {
    let mut shapes = Vec::new();
    for variables in 6..=12_usize {
        let rest = variables - 6;
        shapes.push(Shape::new(6, rest / 2, rest - rest / 2).unwrap());
        if rest >= 2 {
            shapes.push(Shape::new(7, rest - 2, 1).unwrap());
        }
    }
    shapes
}

struct Sample {
    bits: Vec<u64>,
    point: Vec<Gf128>,
    coefficients: Vec<u64>,
    claim: Gf128,
}

fn sample(shape: Shape, state: &mut u64) -> Sample {
    let bits: Vec<u64> = (0..shape.words()).map(|_| splitmix(state)).collect();
    let point = binary_point(shape.variables(), state);
    let tables = ProverTables::new(shape, &point).unwrap();
    let coefficients = tables.coefficients(&bits).unwrap();
    let claim = direct_claim(&bits, &point);
    Sample {
        bits,
        point,
        coefficients,
        claim,
    }
}

fn linear_sum(weight: &Weight, bits: &[u64], variables: usize) -> Ext2 {
    let mut sum = Ext2::zero();
    for index in 0..1 << variables {
        if bit(bits, index) {
            sum += weight.at(index);
        }
    }
    sum
}

#[test]
fn verifier_accepts_the_prover_message_on_small_cubes() {
    let mut state = 1_u64;
    let shapes = small_shapes();
    assert_eq!(shapes.len(), 12);
    for shape in shapes {
        let sample = sample(shape, &mut state);
        assert_eq!(sample.coefficients.len(), COEFFICIENTS);
        let bound = shape.coefficient_bound();
        assert!(sample.coefficients.iter().all(|&value| value <= bound));
        assert_eq!(
            chunked_claim(shape, &sample.bits, &sample.point),
            sample.claim
        );
        let message = encode(&sample.coefficients);
        assert_eq!(message.len(), MESSAGE_BYTES);
        let decoded = check_message(&message, sample.claim).unwrap();
        assert_eq!(decoded.integers(), &sample.coefficients[..]);
    }
}

#[test]
fn linear_claim_holds_at_a_random_extension_point() {
    let mut state = 2_u64;
    for shape in small_shapes() {
        let sample = sample(shape, &mut state);
        let xi = extension_element(&mut state);
        let weight = Weight::new(shape, &sample.point, xi).unwrap();
        assert_eq!(weight.shape(), shape);
        assert_eq!(
            shape.widths(),
            [shape.first(), shape.second(), shape.third()]
        );
        // The weight is the first chunk's factor times the factor of the rest.
        let upper = weight.upper();
        let low = (1_usize << shape.first()) - 1;
        let mut sum = Ext2::zero();
        for index in 0..1 << shape.variables() {
            let expected = direct_weight(shape, &sample.point, xi, index);
            assert_eq!(weight.at(index), expected);
            assert_eq!(
                weight.first()[index & low] * upper[index >> shape.first()],
                expected
            );
            if bit(&sample.bits, index) {
                sum += expected;
            }
        }
        let decoded = Coefficients::decode(&encode(&sample.coefficients)).unwrap();
        assert_eq!(decoded.evaluate(xi), sum);
        assert_eq!(chunked_linear_sum(&weight, &sample.bits), sum);
    }
}

/// The lift of the counts of a row at the point of a weight is the sum of
/// the weight's first chunk over the one bits of the row, and the
/// coefficients made of the counts are those made of the table.
#[test]
fn lifted_row_counts_are_the_sums_of_the_first_chunk_over_the_rows() {
    let mut state = 4_u64;
    for shape in small_shapes() {
        let sample = sample(shape, &mut state);
        let xi = extension_element(&mut state);
        let weight = Weight::new(shape, &sample.point, xi).unwrap();
        assert_eq!(weight.xi(), xi);
        let tables = ProverTables::new(shape, &sample.point).unwrap();
        let rows = tables.row_counts(&sample.bits).unwrap();
        let again = tables.coefficients_of(&rows).unwrap();
        assert_eq!(again, sample.coefficients);
        let lifted = rows.lifted(xi);
        let upper = weight.upper();
        assert_eq!(lifted.len(), upper.len());
        let mut sum = Ext2::zero();
        for (row, (&lift, &factor)) in lifted.iter().zip(&upper).enumerate() {
            let mut expected = Ext2::zero();
            for (low, &first) in weight.first().iter().enumerate() {
                if bit(&sample.bits, (row << shape.first()) | low) {
                    expected += first;
                }
            }
            assert_eq!(lift, expected);
            sum += lift * factor;
        }
        assert_eq!(sum, linear_sum(&weight, &sample.bits, shape.variables()));
    }
}

/// A table without a one bit has zero sums, a table of one bits has the sum
/// of the whole first chunk in every row, and a table or counts of another
/// shape are refused.
#[test]
fn row_counts_of_empty_and_full_tables_and_of_another_shape() {
    let mut state = 5_u64;
    let shape = Shape::new(7, 2, 1).unwrap();
    let point = binary_point(shape.variables(), &mut state);
    let xi = extension_element(&mut state);
    let tables = ProverTables::new(shape, &point).unwrap();
    let weight = Weight::new(shape, &point, xi).unwrap();
    let zeros = vec![0_u64; shape.words()];
    let empty = tables.row_counts(&zeros).unwrap();
    assert_eq!(empty.lifted(xi), vec![Ext2::zero(); 8]);
    let whole = weight
        .first()
        .iter()
        .fold(Ext2::zero(), |sum, &factor| sum + factor);
    let ones = vec![u64::MAX; shape.words()];
    let full = tables.row_counts(&ones).unwrap();
    assert_eq!(full.lifted(xi), vec![whole; 8]);
    assert!(tables.row_counts(&zeros[1..]).is_err());
    let narrower = Shape::new(7, 1, 1).unwrap();
    let other = ProverTables::new(narrower, &point[1..]).unwrap();
    assert_eq!(other.coefficients_of(&full), Err(BridgeError::Shape));
}

#[test]
fn all_ones_factors_attain_the_bound() {
    let shape = Shape::new(6, 1, 1).unwrap();
    let ones = Gf128::new(u64::MAX, u64::MAX);
    let tables = ProverTables {
        shape,
        masks: vec![u64::MAX; LIFT_TERMS],
        second: vec![ones; 2],
        third: vec![ones; 2],
    };
    let bits = vec![u64::MAX; shape.words()];
    let coefficients = tables.coefficients(&bits).unwrap();
    assert_eq!(coefficients[190], shape.coefficient_bound());
    assert_eq!(
        coefficients.iter().copied().max(),
        Some(shape.coefficient_bound())
    );
}

#[test]
fn expanded_count_lengths_fit_the_wide_packed_rows() {
    for (third, expected_words, entries) in [(7, 1 << 25, 1 << 24), (8, 1 << 26, 1 << 25)] {
        let shape = Shape::new(14, 10, third).unwrap();
        assert_eq!(shape.words(), expected_words);
        assert_eq!(
            count_entries(shape.words() / shape.row_words()),
            Ok(entries)
        );
    }
    assert_eq!(count_entries(usize::MAX), Err(BridgeError::Shape));
    assert_eq!(
        count_entries(usize::MAX / LIFT_TERMS),
        Err(BridgeError::Shape)
    );
}
