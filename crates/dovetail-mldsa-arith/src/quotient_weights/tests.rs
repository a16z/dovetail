use super::*;
use dovetail_mldsa::params::D_DROPPED_BITS;
use dovetail_mldsa::primitives::test_utils::{pk_encode, poly, poly_vec, shake256};

const QL: i64 = Q as i64;
const HALF: i64 = (QL - 1) / 2;

/// The generator of the fixed vector; `k01_vector.py` has the same one.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn below(&mut self, bound: i64) -> i64 {
        (self.next() % bound as u64) as i64
    }
}

/// The bytes of a key with seed and `t1` from the generator (32 seed
/// bytes, then the coefficients of `t1` in order), and `2^13 t1`
/// computed apart from the key's own decoding.
fn key_bytes(set: ParameterSet, lcg: &mut Lcg) -> (Vec<u8>, Vec<Vec<i64>>) {
    let params = set.params();
    let mut rho = [0_u8; 32];
    for byte in &mut rho {
        *byte = lcg.next() as u8;
    }
    let t1 = poly_vec(
        (0..params.k())
            .map(|_| {
                let mut coefficients = [0; RING_DEGREE];
                for coefficient in &mut coefficients {
                    *coefficient = (lcg.next() & 1023) as i32;
                }
                poly(coefficients)
            })
            .collect(),
    );
    let shifted = t1
        .polys()
        .iter()
        .map(|poly| {
            poly.coeffs()
                .iter()
                .map(|&coefficient| i64::from(coefficient) << D_DROPPED_BITS)
                .collect()
        })
        .collect();
    (pk_encode(params, &rho, &t1), shifted)
}

/// The key of [`key_bytes`], with its `2^13 t1`.
fn key(set: ParameterSet, lcg: &mut Lcg) -> (ExpandedVerifyingKey, Vec<Vec<i64>>) {
    let (pk, shifted) = key_bytes(set, lcg);
    (ExpandedVerifyingKey::new(set, &pk).unwrap(), shifted)
}

fn residues(set: ParameterSet, lcg: &mut Lcg) -> Vec<u32> {
    (0..QUOTIENT_ROWS * set.params().k() * RING_DEGREE)
        .map(|_| (lcg.next() % u64::from(Q)) as u32)
        .collect()
}

/// The matrix in the coefficient domain, canonical, by row then column.
fn coefficient_matrix(key: &ExpandedVerifyingKey) -> Vec<Vec<Vec<i64>>> {
    key.coefficient_matrix()
        .iter()
        .map(|row| {
            row.iter()
                .map(|poly| {
                    poly.coeffs()
                        .iter()
                        .map(|&coefficient| i64::from(coefficient).rem_euclid(QL))
                        .collect()
                })
                .collect()
        })
        .collect()
}

fn weights(functionals: &QuotientFunctionals, key: &ExpandedVerifyingKey) -> (Vec<i32>, Vec<i32>) {
    let mut a = vec![0; functionals.response_weights()];
    let mut b = vec![0; CHALLENGE_WEIGHTS];
    functionals.record_weights(key, &mut a, &mut b).unwrap();
    (a, b)
}

/// Schoolbook product in `Z_q[X]/(X^256 + 1)`, canonical. Inputs are
/// below `q` in magnitude.
fn negacyclic(f: &[i64], g: &[i64]) -> Vec<i64> {
    let mut out = vec![0_i64; RING_DEGREE];
    for (i, &fi) in f.iter().enumerate() {
        for (j, &gj) in g.iter().enumerate() {
            if i + j < RING_DEGREE {
                out[i + j] += fi * gj;
            } else {
                out[i + j - RING_DEGREE] -= fi * gj;
            }
        }
    }
    out.into_iter().map(|value| value.rem_euclid(QL)).collect()
}

/// `h(1/X)` from its definition: `h_0`, then `-h_(256 - j)`.
fn adjoint(h: &[i64]) -> Vec<i64> {
    (0..RING_DEGREE)
        .map(|j| {
            if j == 0 {
                h[0]
            } else {
                (-h[RING_DEGREE - j]).rem_euclid(QL)
            }
        })
        .collect()
}

fn centered_residue(value: i64) -> i32 {
    let canonical = value.rem_euclid(QL);
    (if canonical > HALF {
        canonical - QL
    } else {
        canonical
    }) as i32
}

fn dot(values: &[i64], weights: &[i32]) -> i64 {
    values
        .iter()
        .zip(weights)
        .map(|(&value, &weight)| value * i64::from(weight))
        .sum()
}

/// `ctr_q(sum_a entry_a^adj * lambda_a)` by schoolbook products.
fn pulled<'a>(entries: impl Iterator<Item = &'a Vec<i64>>, lambda: &[Vec<i64>]) -> Vec<i32> {
    let mut sum = vec![0_i64; RING_DEGREE];
    for (entry, functional) in entries.zip(lambda) {
        for (total, term) in sum.iter_mut().zip(negacyclic(&adjoint(entry), functional)) {
            *total += term;
        }
    }
    sum.into_iter().map(centered_residue).collect()
}

/// The weights of one record from the definitions, in the layout of
/// `record_weights`.
fn reference(
    params: &Params,
    matrix: &[Vec<Vec<i64>>],
    t1: &[Vec<i64>],
    residues: &[u32],
) -> (Vec<i32>, Vec<i32>) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for functional in residues.chunks_exact(params.k() * RING_DEGREE) {
        let lambda: Vec<Vec<i64>> = functional
            .as_chunks::<RING_DEGREE>()
            .0
            .iter()
            .map(|poly| poly.iter().map(|&residue| i64::from(residue)).collect())
            .collect();
        for column in 0..params.l() {
            a.extend(pulled(matrix.iter().map(|row| &row[column]), &lambda));
        }
        b.extend(pulled(t1.iter(), &lambda));
    }
    (a, b)
}

/// `(A z - c 2^13 t1 - y) mod q`, coefficient by coefficient, by
/// schoolbook products.
fn residual(
    matrix: &[Vec<Vec<i64>>],
    t1: &[Vec<i64>],
    z: &[i64],
    c: &[i64],
    y: &[i64],
) -> Vec<i64> {
    let mut x = Vec::with_capacity(y.len());
    for ((entries, shifted), y_row) in matrix.iter().zip(t1).zip(y.as_chunks::<RING_DEGREE>().0) {
        let mut sum = vec![0_i64; RING_DEGREE];
        for (entry, response) in entries.iter().zip(z.as_chunks::<RING_DEGREE>().0) {
            for (total, term) in sum.iter_mut().zip(negacyclic(entry, response)) {
                *total += term;
            }
        }
        let ct1 = negacyclic(c, shifted);
        x.extend(
            sum.iter()
                .zip(&ct1)
                .zip(y_row)
                .map(|((&az, &ct), &y)| (az - ct - y).rem_euclid(QL)),
        );
    }
    x
}

#[test]
fn weights_equal_schoolbook_adjoint_products() {
    for (index, set) in ParameterSet::ALL.into_iter().enumerate() {
        let params = set.params();
        let mut lcg = Lcg(1 + index as u64);
        let (key, t1) = key(set, &mut lcg);
        let residues = residues(set, &mut lcg);
        let functionals = QuotientFunctionals::new(set, &residues).unwrap();
        assert_eq!(functionals.parameter_set(), set);
        let (a, b) = weights(&functionals, &key);
        let (want_a, want_b) = reference(params, &coefficient_matrix(&key), &t1, &residues);
        assert_eq!(a, want_a, "{}", set.name());
        assert_eq!(b, want_b, "{}", set.name());
        for (row, functional) in residues.chunks_exact(params.k() * RING_DEGREE).enumerate() {
            let want: Vec<i32> = functional
                .iter()
                .map(|&residue| centered_residue(i64::from(residue)))
                .collect();
            assert_eq!(functionals.centered(row), want.as_slice());
            assert_eq!(
                functionals.centered_sum(row),
                want.iter().map(|&weight| i64::from(weight)).sum::<i64>()
            );
        }
    }
}

/// The adjoint identity: the functional through the weights equals its direct
/// evaluation on the residual, for responses and challenges in their
/// ranges, at the ends of the response range and for a zero challenge.
#[test]
fn functional_through_the_weights_equals_direct_evaluation() {
    for (index, set) in ParameterSet::ALL.into_iter().enumerate() {
        let params = set.params();
        let mut lcg = Lcg(100 + index as u64);
        let (key, t1) = key(set, &mut lcg);
        let matrix = coefficient_matrix(&key);
        let residues = residues(set, &mut lcg);
        let functionals = QuotientFunctionals::new(set, &residues).unwrap();
        let (a, b) = weights(&functionals, &key);
        assert!(a
            .iter()
            .chain(&b)
            .all(|&weight| i64::from(weight).abs() <= HALF));

        let bound = i64::from(params.gamma1() - params.beta()) - 1;
        let gamma = 2 * i64::from(params.gamma2());
        let cells = params.l() * RING_DEGREE;
        let functional = params.k() * RING_DEGREE;
        let response: Vec<i64> = (0..cells)
            .map(|_| lcg.below(2 * bound + 1) - bound)
            .collect();
        let ternary: Vec<i64> = (0..RING_DEGREE).map(|_| lcg.below(3) - 1).collect();
        let y: Vec<i64> = (0..functional)
            .map(|_| lcg.below(gamma + QL + 1) - gamma)
            .collect();
        let cases = [
            (response.clone(), ternary.clone()),
            (response, vec![0; RING_DEGREE]),
            (vec![bound; cells], ternary.clone()),
            (vec![-bound; cells], ternary),
        ];
        for (z, c) in &cases {
            let x = residual(&matrix, &t1, z, c, &y);
            for row in 0..QUOTIENT_ROWS {
                let lambda = &residues[row * functional..(row + 1) * functional];
                let direct = x
                    .iter()
                    .zip(lambda)
                    .map(|(&x, &weight)| x * i64::from(weight) % QL)
                    .sum::<i64>()
                    % QL;
                let through = dot(z, &a[row * cells..(row + 1) * cells])
                    - dot(c, &b[row * RING_DEGREE..(row + 1) * RING_DEGREE])
                    - dot(&y, functionals.centered(row));
                assert_eq!(through.rem_euclid(QL), direct, "{} row {row}", set.name());
            }
        }
    }
}

/// Centred coefficients of `sign * h(1/X) * X^shift`, from the
/// definition of the adjoint and the rule `X^256 = -1`.
fn shifted_adjoint(h: &[i64], shift: usize, sign: i64) -> Vec<i32> {
    (0..RING_DEGREE)
        .map(|j| {
            let (source, wrap) = if j >= shift {
                (j - shift, 1)
            } else {
                (j + RING_DEGREE - shift, -1)
            };
            let adjoint = if source == 0 {
                h[0]
            } else {
                -h[RING_DEGREE - source]
            };
            centered_residue(sign * wrap * adjoint)
        })
        .collect()
}

#[test]
fn zero_and_unit_functionals() {
    let set = ParameterSet::MlDsa44;
    let params = set.params();
    let (key, t1) = key(set, &mut Lcg(7));
    let matrix = coefficient_matrix(&key);
    let len = QUOTIENT_ROWS * params.k() * RING_DEGREE;
    let cells = params.l() * RING_DEGREE;

    let zero = QuotientFunctionals::new(set, &vec![0_u32; len]).unwrap();
    let (a, b) = weights(&zero, &key);
    assert!(a.iter().chain(&b).all(|&weight| weight == 0));
    for row in 0..QUOTIENT_ROWS {
        assert_eq!(zero.centered_sum(row), 0);
        assert!(zero.centered(row).iter().all(|&weight| weight == 0));
    }

    // One functional is `value * X^shift` in one module coordinate.
    for (row, module, shift, value) in [(0, 0, 0, 1), (3, 2, 1, Q - 1), (5, 3, 255, 1)] {
        let mut residues = vec![0_u32; len];
        residues[(row * params.k() + module) * RING_DEGREE + shift] = value;
        let unit = QuotientFunctionals::new(set, &residues).unwrap();
        let (a, b) = weights(&unit, &key);
        let sign = if value == 1 { 1 } else { -1 };
        for other in 0..QUOTIENT_ROWS {
            let a_row = &a[other * cells..(other + 1) * cells];
            let b_row = &b[other * RING_DEGREE..(other + 1) * RING_DEGREE];
            if other != row {
                assert_eq!(unit.centered_sum(other), 0);
                assert!(a_row.iter().chain(b_row).all(|&weight| weight == 0));
                continue;
            }
            assert_eq!(unit.centered_sum(other), sign);
            for (column, got) in a_row.as_chunks::<RING_DEGREE>().0.iter().enumerate() {
                let want = shifted_adjoint(&matrix[module][column], shift, sign);
                assert_eq!(got, want.as_slice(), "row {row} column {column}");
            }
            assert_eq!(
                b_row,
                shifted_adjoint(&t1[module], shift, sign).as_slice(),
                "row {row}"
            );
        }
    }
}

#[test]
fn shape_range_and_parameter_set_are_checked() {
    let set = ParameterSet::MlDsa44;
    let len = QUOTIENT_ROWS * set.params().k() * RING_DEGREE;
    assert_eq!(
        QuotientFunctionals::new(set, &vec![0_u32; len - 1]).unwrap_err(),
        Error::NonCanonical("quotient functional count")
    );
    let mut residues = vec![0_u32; len];
    residues[len - 1] = Q;
    assert_eq!(
        QuotientFunctionals::new(set, &residues).unwrap_err(),
        Error::NonCanonical("quotient functional residue")
    );
    residues[len - 1] = Q - 1;
    let functionals = QuotientFunctionals::new(set, &residues).unwrap();

    let (other, _) = key(ParameterSet::MlDsa65, &mut Lcg(9));
    let mut a = vec![0; functionals.response_weights()];
    let mut b = vec![0; CHALLENGE_WEIGHTS];
    assert_eq!(
        functionals.record_weights(&other, &mut a, &mut b),
        Err(Error::BatchParameterMismatch)
    );
}

/// The weights of keys that are expanded one after another into one
/// reused buffer are those of the kept expansion of each: several keys
/// through the buffer in their order and backwards, so that every key
/// is read after another key's values were there. A buffer of another
/// parameter set is refused as a key of it is.
#[test]
fn weights_from_reused_memory_are_those_of_the_kept_key() {
    use dovetail_mldsa::bounded::KeyScratch;

    for (index, set) in ParameterSet::ALL.into_iter().enumerate() {
        let mut lcg = Lcg(300 + index as u64);
        let functionals = QuotientFunctionals::new(set, &residues(set, &mut lcg)).unwrap();
        let keys: Vec<_> = (0..3).map(|_| key_bytes(set, &mut lcg).0).collect();
        let mut scratch = KeyScratch::new(set);
        let mut a = vec![0; functionals.response_weights()];
        let mut b = vec![0; CHALLENGE_WEIGHTS];
        for pk in keys.iter().chain(keys.iter().rev()) {
            let kept = ExpandedVerifyingKey::new(set, pk).unwrap();
            let expected = weights(&functionals, &kept);
            let lent = scratch.expand(pk).unwrap();
            functionals.weights_of(lent, &mut a, &mut b).unwrap();
            assert_eq!(a, expected.0, "{set:?}");
            assert_eq!(b, expected.1, "{set:?}");
        }
        let other = ParameterSet::ALL[(index + 1) % ParameterSet::ALL.len()];
        let (pk, _) = key_bytes(other, &mut lcg);
        let mut scratch = KeyScratch::new(other);
        assert_eq!(
            functionals.weights_of(scratch.expand(&pk).unwrap(), &mut a, &mut b),
            Err(Error::BatchParameterMismatch)
        );
    }
}

fn checksum(values: &[i32]) -> i64 {
    values
        .iter()
        .zip(1_i64..)
        .map(|(&value, position)| position * i64::from(value))
        .sum()
}

/// Values printed by `k01_vector.py` (ML-DSA-44; key from the generator
/// with seed 2026, functionals from the generator with seed 81). The
/// script expands the matrix with `hashlib`, takes its coefficient form
/// by direct evaluation at the roots, and forms every weight from the
/// definition of the adjoint with schoolbook products; the checksums are
/// `sum_i (i + 1) w_i` over the whole table of one record.
#[test]
fn fixed_vector_from_the_definitions() {
    let set = ParameterSet::MlDsa44;
    let (pk, t1) = key_bytes(set, &mut Lcg(2026));
    let key = ExpandedVerifyingKey::new(set, &pk).unwrap();
    assert_eq!(pk[..8], [0xff, 0x18, 0xbd, 0xf7, 0x64, 0x50, 0xc5, 0x90]);
    assert_eq!(t1[0][..4], [331_i64 << 13, 746 << 13, 540 << 13, 864 << 13]);
    let residues = residues(set, &mut Lcg(81));
    assert_eq!(residues[..4], [8_027_877, 2_628_746, 3_197_771, 3_153_291]);
    let functionals = QuotientFunctionals::new(set, &residues).unwrap();
    let (a, b) = weights(&functionals, &key);
    assert_eq!(
        a[..8],
        [1_663_441, 4_172_036, -1_239_587, -1_744_833, 380_080, -3_027_193, -700_109, 705_721]
    );
    assert_eq!(a[a.len() - 4..], [1_760_025, 3_394_787, 2_560_462, 600_036]);
    assert_eq!(
        b[..8],
        [1_986_940, -281_527, -2_294_357, -4_093_634, 3_757_660, -878_870, 1_407_517, 3_965_087]
    );
    assert_eq!(b[b.len() - 4..], [-2_403_041, 943_855, 3_286_127, 82_152]);
    assert_eq!(checksum(&a), 378_965_487_976);
    assert_eq!(checksum(&b), -78_957_918_536);
    let sums: Vec<i64> = (0..QUOTIENT_ROWS)
        .map(|row| functionals.centered_sum(row))
        .collect();
    assert_eq!(
        sums,
        [
            143_772_728,
            -81_383_669,
            -28_622_300,
            10_885_555,
            80_132_698,
            16_180_014
        ]
    );
}

type Refusal = &'static str;
type Block = [u8; SQUEEZE_BYTES];

// Fixed input of the independent SHAKE256 known-answer vector below.
const SEED: &[u8] = b"aerie quotient functionals vector";
const SET: ParameterSet = ParameterSet::MlDsa44;
const RESIDUES: usize = QUOTIENT_ROWS * 4 * RING_DEGREE;
const BLOCKS: usize = squeeze_blocks(SET);

/// SHAKE256 of the seed as a byte source that reads its stream in
/// pieces of `piece` bytes.
fn shake_source(piece: usize) -> impl FnMut(&mut Block) -> core::result::Result<(), Refusal> {
    let mut reader = shake256(SEED);
    move |block| {
        for part in block.chunks_mut(piece) {
            reader.read(part);
        }
        Ok(())
    }
}

#[test]
fn block_count_is_a_function_of_the_parameter_set() {
    assert_eq!(BLOCKS, 26);
    assert_eq!(squeeze_blocks(ParameterSet::MlDsa65), 38);
    assert_eq!(squeeze_blocks(ParameterSet::MlDsa87), 50);
    for set in ParameterSet::ALL {
        let residues = QUOTIENT_ROWS * set.params().k() * RING_DEGREE;
        assert_eq!(squeeze_blocks(set) * RING_DEGREE, residues + 512);
    }
}

#[test]
fn rejection_rule_at_its_boundaries() {
    // q - 1 = 0x7fe000 is the largest accepted candidate.
    assert_eq!(uniform_residue([0x00, 0xe0, 0x7f]), Some(Q - 1));
    assert_eq!(uniform_residue([0x01, 0xe0, 0x7f]), None);
    assert_eq!(uniform_residue([0xff, 0xff, 0x7f]), None);
    // The top bit of the third byte is not part of the candidate.
    assert_eq!(uniform_residue([0x00, 0xe0, 0xff]), Some(Q - 1));
    assert_eq!(uniform_residue([0xff, 0xff, 0xff]), None);
    assert_eq!(uniform_residue([0x00, 0x00, 0x80]), Some(0));
    assert_eq!(uniform_residue([0x05, 0x00, 0x00]), Some(5));

    // The same triples through the fill: q - 1, q, 2^23 - 1, 5, then zeros.
    let residues = squeeze_residues(3, 1, |block: &mut Block| {
        block.fill(0);
        block[..12].copy_from_slice(&[
            0x00, 0xe0, 0x7f, 0x01, 0xe0, 0x7f, 0xff, 0xff, 0x7f, 0x05, 0x00, 0x00,
        ]);
        Ok::<(), Refusal>(())
    })
    .unwrap();
    assert_eq!(residues, [Q - 1, 5, 0]);
}

/// Three blocks whose first and last hold accepted candidates only and
/// whose second holds rejected ones only: 512 residues are there, 513 are
/// not, and one more rejected candidate leaves 511.
#[test]
fn draw_succeeds_exactly_when_enough_candidates_are_accepted() {
    let source = |rejected_in_last: usize| {
        let mut calls = 0;
        move |block: &mut Block| {
            calls += 1;
            block.fill(if calls == 2 { 0xff } else { 0 });
            if calls == 3 {
                block[..3 * rejected_in_last].fill(0xff);
            }
            Ok::<(), Refusal>(())
        }
    };
    let full = 2 * RING_DEGREE;
    assert_eq!(squeeze_residues(full, 3, source(0)), Ok(vec![0; full]));
    assert_eq!(
        squeeze_residues(full + 1, 3, source(0)),
        Err(SampleError::Insufficient)
    );
    assert_eq!(
        squeeze_residues(full, 3, source(1)),
        Err(SampleError::Insufficient)
    );
    assert_eq!(
        squeeze_residues(full - 1, 3, source(1)),
        Ok(vec![0; full - 1])
    );
}

/// Values printed by `k01_sampler_vector.py`, which applies the rule from
/// its definition to SHAKE256 of the seed computed by `hashlib`: of the
/// 6,656 candidates of the 26 requests nine are rejected, and the
/// residues are the first 6,144 accepted ones.
#[test]
fn sampled_functionals_match_the_fixed_vector() {
    let mut first = [0_u8; 16];
    shake256(SEED).read(&mut first);
    assert_eq!(
        first,
        [
            0x7c, 0xf3, 0x2e, 0xad, 0x44, 0x38, 0xb4, 0x48, 0x7c, 0x74, 0xb8, 0x8e, 0xa5, 0xf7,
            0xf2, 0x22
        ]
    );
    let residues = squeeze_residues(RESIDUES, BLOCKS, shake_source(SQUEEZE_BYTES)).unwrap();
    assert_eq!(residues.len(), RESIDUES);
    assert_eq!(residues[..4], [3_076_988, 3_687_597, 8_145_076, 964_724]);
    assert_eq!(
        residues[residues.len() - 4..],
        [6_676_568, 7_115_139, 917_905, 7_988_446]
    );
    let checksum: u64 = residues
        .iter()
        .zip(1_u64..)
        .map(|(&residue, position)| position * u64::from(residue))
        .sum();
    assert_eq!(checksum, 79_367_066_509_127);

    let sampled = QuotientFunctionals::sample(SET, shake_source(SQUEEZE_BYTES)).unwrap();
    let direct = QuotientFunctionals::new(SET, &residues).unwrap();
    for row in 0..QUOTIENT_ROWS {
        assert_eq!(sampled.centered(row), direct.centered(row));
        assert_eq!(sampled.centered_sum(row), direct.centered_sum(row));
    }
    assert_eq!(sampled.transformed, direct.transformed);
}

#[test]
fn fill_depends_on_the_byte_stream_alone() {
    let mut stream = vec![0_u8; BLOCKS * SQUEEZE_BYTES];
    shake256(SEED).read(&mut stream);
    // The definition on the whole stream: the accepted triples in order.
    let defined: Vec<u32> = stream
        .as_chunks::<3>()
        .0
        .iter()
        .filter_map(|bytes| {
            let candidate = u32::from(bytes[0])
                | (u32::from(bytes[1]) << 8)
                | (u32::from(bytes[2] & 0x7f) << 16);
            (candidate < Q).then_some(candidate)
        })
        .take(RESIDUES)
        .collect();
    assert_eq!(defined.len(), RESIDUES);

    let mut blocks = stream.as_chunks::<SQUEEZE_BYTES>().0.iter();
    let served = squeeze_residues(RESIDUES, BLOCKS, |block: &mut Block| {
        block.copy_from_slice(blocks.next().expect("one block per request"));
        Ok::<(), Refusal>(())
    })
    .unwrap();
    assert_eq!(served, defined);
    assert!(blocks.next().is_none());
    for piece in [1, 7, 136, 1000] {
        let residues = squeeze_residues(RESIDUES, BLOCKS, shake_source(piece)).unwrap();
        assert_eq!(residues, defined, "pieces of {piece} bytes");
    }
}

#[test]
fn every_draw_makes_the_fixed_number_of_requests() {
    for set in ParameterSet::ALL {
        let mut source = shake_source(SQUEEZE_BYTES);
        let mut honest = 0;
        let sampled = QuotientFunctionals::sample(set, |block: &mut Block| {
            honest += 1;
            source(block)
        });
        assert!(sampled.is_ok(), "{}", set.name());
        assert_eq!(honest, squeeze_blocks(set), "{}", set.name());

        let mut rejected = 0;
        let failed = QuotientFunctionals::sample(set, |block: &mut Block| {
            rejected += 1;
            block.fill(0xff);
            Ok::<(), Refusal>(())
        });
        assert_eq!(failed.err(), Some(SampleError::Insufficient));
        assert_eq!(rejected, squeeze_blocks(set), "{}", set.name());
    }
}

#[test]
fn a_refusing_byte_source_is_reported() {
    let mut calls = 0;
    let refused = QuotientFunctionals::sample(SET, |block: &mut Block| {
        calls += 1;
        if calls == 2 {
            return Err("closed");
        }
        block.fill(0);
        Ok(())
    });
    assert_eq!(refused.err(), Some(SampleError::Source("closed")));
    assert_eq!(calls, 2);
}

// Independent FIPS 204 literals from the native rejection suite.
const REF_RING_DEGREE: usize = 256;
const REF_Q: i32 = 8_380_417;

fn assert_err_msg(err: Error, expected: Error, expected_msg: &str, tag: &str) {
    assert_eq!(err, expected, "{tag}");
    assert_eq!(err.to_string(), expected_msg, "{tag}: display");
}

#[test]
fn reject_quotient_functionals_bad_count_residue_and_source_all_sets() {
    let mut per_set = [0usize; 3];
    for set in ParameterSet::ALL {
        let (index, rows) = match set {
            ParameterSet::MlDsa44 => (0, 4),
            ParameterSet::MlDsa65 => (1, 6),
            ParameterSet::MlDsa87 => (2, 8),
        };
        per_set[index] += 1;
        let tag = set.name();
        let expected_len = QUOTIENT_ROWS * rows * REF_RING_DEGREE;
        let mut valid = vec![0u32; expected_len];
        valid[expected_len - 1] = REF_Q as u32 - 1;
        assert!(QuotientFunctionals::new(set, &valid).is_ok(), "{tag}");

        // Wrong residue count (len - 1 and len + 1).
        let mut long = valid.clone();
        long.push(0);
        let cnt_err = Error::NonCanonical("quotient functional count");
        let cnt_msg = "non-canonical encoding: quotient functional count";
        for bad in [&valid[..expected_len - 1], long.as_slice()] {
            let err = QuotientFunctionals::new(set, bad).unwrap_err();
            assert_err_msg(err, cnt_err, cnt_msg, tag);
        }

        // Out-of-range residues (>= q).
        let res_err = Error::NonCanonical("quotient functional residue");
        let res_msg = "non-canonical encoding: quotient functional residue";
        for bad_val in [REF_Q as u32, u32::MAX] {
            let mut bad = valid.clone();
            bad[expected_len - 1] = bad_val;
            let err = QuotientFunctionals::new(set, &bad).unwrap_err();
            assert_err_msg(err, res_err, res_msg, tag);
        }

        // Accepting byte source succeeds after all 6k + 2 requests.
        let mut ok_calls = 0usize;
        let sampled = QuotientFunctionals::sample(set, |block: &mut [u8; SQUEEZE_BYTES]| {
            ok_calls += 1;
            block.fill(0);
            Ok::<(), &str>(())
        })
        .expect(tag);
        assert_eq!(sampled.parameter_set(), set, "{tag}");
        assert_eq!(ok_calls, QUOTIENT_ROWS * rows + 2, "{tag}");

        // Failing byte source reported immediately with exact call count.
        let mut calls = 0usize;
        let sample_err = QuotientFunctionals::sample(set, |block: &mut [u8; SQUEEZE_BYTES]| {
            calls += 1;
            if calls == 2 {
                return Err("closed");
            }
            block.fill(0);
            Ok(())
        })
        .unwrap_err();
        assert_eq!(sample_err, SampleError::Source("closed"), "{tag}");
        assert_eq!(calls, 2, "{tag}");
    }
    assert_eq!(per_set, [1, 1, 1]);
}
