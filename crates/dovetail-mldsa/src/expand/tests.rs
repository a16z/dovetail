use super::*;
use crate::params::ParameterSet;
use crate::reduce::QI;

fn scalar_expansion(params: &Params, rho: &[u8; 32]) -> (Matrix, Vec<usize>) {
    let mut blocks = Vec::new();
    // Independent streaming SHAKE is the byte/domain-order oracle.
    let rows = (0..params.k)
        .map(|row| PolyVec {
            v: (0..params.l)
                .map(|col| {
                    let mut xof = crate::hash::G128::new()
                        .absorb(rho)
                        .absorb(&[col as u8, row as u8])
                        .finalize();
                    let mut poly = Poly { c: [0; 256] };
                    let mut consumed = 0usize;
                    for coefficient in &mut poly.c {
                        loop {
                            let mut bytes = [0; 3];
                            xof.read(&mut bytes);
                            consumed += 3;
                            let value =
                                u32::from_le_bytes([bytes[0], bytes[1], bytes[2] & 0x7f, 0]);
                            if value < crate::params::Q {
                                *coefficient = value as i32;
                                break;
                            }
                        }
                    }
                    blocks.push(consumed.div_ceil(SHAKE128_RATE_BYTES));
                    poly
                })
                .collect(),
        })
        .collect();
    (Matrix { rows }, blocks)
}

struct ScalarPermutation<'a, const ROUNDS: usize>(&'a mut [u64; 25]);
impl<const ROUNDS: usize> BackendClosure for ScalarPermutation<'_, ROUNDS> {
    fn call_once<B: Backend>(self) {
        B::get_p1600::<ROUNDS>()(self.0);
    }
}

// Exercise grouping and incomplete final groups at every supported width
// even when the current host has only one native SIMD width. These use
// real scalar permutations, not simulated x86 instructions.
macro_rules! test_backend {
    ($name:ident, $width:ty) => {
        struct $name;
        impl Backend for $name {
            type ParSize1600 = $width;
            fn get_p1600<const ROUNDS: usize>() -> fn(&mut [u64; 25]) {
                |state| dovetail_keccak::with_backend(ScalarPermutation::<ROUNDS>(state))
            }
        }
    };
}
test_backend!(Width1, hybrid_array::typenum::U1);
test_backend!(Width2, hybrid_array::typenum::U2);
test_backend!(Width3, hybrid_array::typenum::U3);
test_backend!(Width4, hybrid_array::typenum::U4);
test_backend!(Width8, hybrid_array::typenum::U8);

/// A matrix of the shape of `params` with no coefficient that a sampled
/// one can equal: what an expansion leaves of it is what it did not
/// write.
fn unwritten_matrix(params: &Params) -> Matrix {
    let unwritten = Poly {
        c: [-1; RING_DEGREE],
    };
    Matrix {
        rows: (0..params.k)
            .map(|_| PolyVec {
                v: vec![unwritten.clone(); params.l],
            })
            .collect(),
    }
}

/// The block counts of a usage, as the expansion counts them.
fn counts(usage: &MatrixUsage) -> Vec<usize> {
    usage
        .blocks()
        .iter()
        .map(|&blocks| usize::from(blocks))
        .collect()
}

fn check_width<B: Backend>(params: &Params, rho: &[u8; 32], expected: &(Matrix, Vec<usize>)) {
    let mut actual = unwritten_matrix(params);
    let mut blocks = vec![0; params.k * params.l];
    ExpandMatrices {
        seeds: core::slice::from_ref(rho),
        cells: params.k * params.l,
        cols: params.l,
        entries: &mut entries_of(core::slice::from_mut(&mut actual)),
        blocks: &mut blocks,
    }
    .call_once::<B>();
    assert_eq!(actual.rows, expected.0.rows);
    assert_eq!(blocks, expected.1);
    let mut bounded = unwritten_matrix(params);
    let usage = expand_matrix_with_usage_on::<B>(
        params,
        rho,
        &mut entries_of(core::slice::from_mut(&mut bounded)),
    )
    .unwrap();
    assert_eq!(bounded.rows, expected.0.rows);
    assert_eq!(counts(&usage), expected.1);
}

#[test]
fn batched_expansion_matches_streaming_for_all_sets_and_widths() {
    for set in ParameterSet::ALL {
        let params = set.params();
        for seed in [0u8, 1, 7, 63, 127, 255] {
            let rho = std::array::from_fn(|i| seed.wrapping_add((37 * i) as u8));
            let expected = scalar_expansion(params, &rho);
            assert_eq!(expand_a(params, &rho).rows, expected.0.rows);
            check_width::<Width1>(params, &rho, &expected);
            check_width::<Width2>(params, &rho, &expected);
            check_width::<Width3>(params, &rho, &expected);
            check_width::<Width4>(params, &rho, &expected);
            check_width::<Width8>(params, &rho, &expected);
        }
    }
}

/// Seeds with no structure: bytes of a xorshift sequence.
fn random_seeds(count: usize, state: &mut u64) -> Vec<[u8; 32]> {
    (0..count)
        .map(|_| {
            std::array::from_fn(|_| {
                *state ^= *state << 13;
                *state ^= *state >> 7;
                *state ^= *state << 17;
                *state as u8
            })
        })
        .collect()
}

/// The sizes that leave a tail on a kernel of this width, that fill it,
/// and that pass it by one, with one, two and three seeds.
fn batch_sizes(width: usize) -> Vec<usize> {
    let mut sizes = vec![1, 2, 3, width + 1, 2 * width + 1, 3 * width];
    sizes.extend(width.checked_sub(1).filter(|&size| size > 0));
    sizes
}

/// Several seeds through one kernel against each seed through the
/// streaming reference: the same matrices and the same block counts,
/// seed by seed, and the result of the kernel that this host selects.
fn check_batches<B: Backend>(state: &mut u64) {
    let width = <B::ParSize1600 as dovetail_keccak::Unsigned>::USIZE;
    for set in ParameterSet::ALL {
        let params = set.params();
        let cells = params.k * params.l;
        for count in batch_sizes(width) {
            let seeds = random_seeds(count, state);
            let unwritten =
                || -> Vec<Matrix> { seeds.iter().map(|_| unwritten_matrix(params)).collect() };
            let mut matrices = unwritten();
            let mut blocks = vec![0; count * cells];
            ExpandMatrices {
                seeds: &seeds,
                cells,
                cols: params.l,
                entries: &mut entries_of(&mut matrices),
                blocks: &mut blocks,
            }
            .call_once::<B>();
            let mut selected_matrices = unwritten();
            let selected =
                expand_matrices_with_usage(params, &seeds, &mut entries_of(&mut selected_matrices));
            assert_eq!(selected.len(), count);
            for (key, rho) in seeds.iter().enumerate() {
                let expected = scalar_expansion(params, rho);
                assert_eq!(matrices[key].rows, expected.0.rows, "{set:?}, key {key}");
                assert_eq!(
                    &blocks[key * cells..(key + 1) * cells],
                    expected.1.as_slice(),
                    "{set:?}, key {key} of {count}, width {width}"
                );
                let usage = selected[key].as_ref().unwrap();
                assert_eq!(selected_matrices[key].rows, expected.0.rows);
                assert_eq!(counts(usage), expected.1);
            }
        }
    }
}

#[test]
fn packed_expansion_of_several_seeds_matches_streaming_seed_by_seed() {
    let mut state = 0x243f_6a88_85a3_08d3_u64;
    check_batches::<Width1>(&mut state);
    check_batches::<Width2>(&mut state);
    check_batches::<Width3>(&mut state);
    check_batches::<Width4>(&mut state);
    check_batches::<Width8>(&mut state);
}

#[test]
fn expansion_of_no_seed_is_empty() {
    let params = ParameterSet::MlDsa44.params();
    assert_eq!(expand_matrices_with_usage(params, &[], &mut []).len(), 0);
    assert_eq!(
        expand_matrices_with_usage_on::<Width3>(params, &[], &mut []).len(),
        0
    );
}

// Script only the permutation output. Framing, grouping, sampling and
// per-lane accounting all run through the production ExpandMatrices loop.
struct Scripted<W>(core::marker::PhantomData<W>);
impl<W: hybrid_array::ArraySize> Backend for Scripted<W> {
    type ParSize1600 = W;
    fn get_p1600<const ROUNDS: usize>() -> fn(&mut [u64; 25]) {
        |state| {
            if state[24] == 0 {
                let col = (state[4] & 255) as usize;
                let row = ((state[4] >> 8) & 255) as usize;
                let delayed_entries = ((state[0] >> 8) & 255) as usize;
                state[23] = if row == 0 && col < delayed_entries {
                    state[0] & 255
                } else {
                    0
                };
            }
            state[24] += 1;
            let reject = state[24] <= state[23];
            state[..SHAKE128_RATE_BYTES / 8].fill(if reject { u64::MAX } else { 0 });
        }
    }
}

/// The seed that the scripted permutation reads: the first `entries`
/// entries of the first row each consume `delays` blocks more than five.
fn scripted_seed(delays: u8, entries: u8) -> [u8; 32] {
    let mut rho = [0; 32];
    rho[0] = delays;
    rho[1] = entries;
    rho
}

/// The scripted seeds at the block policy: five blocks everywhere, one
/// entry with a sixth (the cap exactly), two entries with a sixth, and
/// one entry with a seventh; with whether the policy admits each.
const SCRIPTS: [(u8, u8, bool); 4] = [(0, 0, true), (1, 1, true), (1, 2, false), (2, 1, false)];

/// A batch of scripted seeds through the kernel of width `W`: every seed
/// has the counts and the verdict that it has alone, whatever stands
/// beside it.
fn check_scripted_batch<W: hybrid_array::ArraySize>(scripts: &[(u8, u8, bool)]) {
    for set in ParameterSet::ALL {
        let params = set.params();
        let seeds: Vec<_> = scripts
            .iter()
            .map(|&(delays, entries, _)| scripted_seed(delays, entries))
            .collect();
        let mut matrices: Vec<Matrix> = seeds.iter().map(|_| unwritten_matrix(params)).collect();
        let results = expand_matrices_with_usage_on::<Scripted<W>>(
            params,
            &seeds,
            &mut entries_of(&mut matrices),
        );
        assert_eq!(results.len(), scripts.len());
        for (key, ((result, matrix), &(delays, entries, accept))) in
            results.iter().zip(&matrices).zip(scripts).enumerate()
        {
            let context = format!("{set:?}, key {key} of {scripts:?}");
            if accept {
                let usage = result.as_ref().unwrap();
                let expected: Vec<usize> = (0..params.k * params.l)
                    .map(|cell| 5 + usize::from(delays) * usize::from(cell < usize::from(entries)))
                    .collect();
                assert_eq!(counts(usage), expected, "{context}");
                assert_eq!(
                    usage.continuation_entry(),
                    (entries == 1).then_some(0),
                    "{context}"
                );
                assert!(
                    matrix
                        .rows
                        .iter()
                        .flat_map(|row| &row.v)
                        .flat_map(|poly| poly.c)
                        .all(|c| c == 0),
                    "{context}"
                );
            } else {
                assert_eq!(
                    result.as_ref().unwrap_err(),
                    &crate::Error::MatrixCapacity,
                    "{context}"
                );
            }
        }
    }
}

/// Refused seeds at the first, a middle and the last place of a batch,
/// alone and together, in batches that fill a kernel of the width, leave
/// a tail on it and pass it by one: the refused seed is the scripted one
/// and every other seed is admitted with its own counts.
fn check_refusals_in_batches<W: hybrid_array::ArraySize>() {
    let [five, six, two_sixths, seventh] = SCRIPTS;
    let mut sizes = vec![1, 2, 3, W::USIZE + 1, 2 * W::USIZE];
    sizes.extend(W::USIZE.checked_sub(1).filter(|&size| size > 0));
    for size in sizes {
        for refused in [two_sixths, seventh] {
            for filler in [five, six] {
                for places in [
                    vec![0],
                    vec![size / 2],
                    vec![size - 1],
                    vec![0, size / 2, size - 1],
                    (0..size).collect(),
                ] {
                    let mut scripts = vec![filler; size];
                    for place in places {
                        scripts[place] = refused;
                    }
                    check_scripted_batch::<W>(&scripts);
                }
            }
        }
    }
    // No seed refused, with the cap met exactly at each place in turn.
    for place in 0..=W::USIZE {
        let mut scripts = vec![five; W::USIZE + 1];
        scripts[place] = six;
        check_scripted_batch::<W>(&scripts);
    }
}

#[test]
fn a_refused_seed_is_refused_at_its_place_and_its_neighbours_are_not() {
    check_refusals_in_batches::<hybrid_array::typenum::U1>();
    check_refusals_in_batches::<hybrid_array::typenum::U2>();
    check_refusals_in_batches::<hybrid_array::typenum::U3>();
    check_refusals_in_batches::<hybrid_array::typenum::U4>();
    check_refusals_in_batches::<hybrid_array::typenum::U8>();
}

fn check_scripted<W: hybrid_array::ArraySize>() {
    for set in ParameterSet::ALL {
        let params = set.params();
        for (delays, entries, accept) in SCRIPTS {
            let rho = scripted_seed(delays, entries);
            let mut matrix = unwritten_matrix(params);
            let mut blocks = vec![0; params.k * params.l];
            ExpandMatrices {
                seeds: core::slice::from_ref(&rho),
                cells: params.k * params.l,
                cols: params.l,
                entries: &mut entries_of(core::slice::from_mut(&mut matrix)),
                blocks: &mut blocks,
            }
            .call_once::<Scripted<W>>();
            let expected = (0..params.k * params.l)
                .map(|cell| {
                    5 + if cell < usize::from(entries) {
                        usize::from(delays)
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(
                blocks, expected,
                "{set:?}, delays={delays}, entries={entries}"
            );
            assert!(matrix
                .rows
                .iter()
                .flat_map(|r| &r.v)
                .flat_map(|p| p.c)
                .all(|c| c == 0));
            let mut bounded_matrix = unwritten_matrix(params);
            let expanded = expand_matrices_with_usage_on::<Scripted<W>>(
                params,
                core::slice::from_ref(&rho),
                &mut entries_of(core::slice::from_mut(&mut bounded_matrix)),
            )
            .pop()
            .expect("one result for one seed");
            assert_eq!(bounded_matrix.rows, matrix.rows);
            let mut single_matrix = unwritten_matrix(params);
            let single = expand_matrix_with_usage_on::<Scripted<W>>(
                params,
                &rho,
                &mut entries_of(core::slice::from_mut(&mut single_matrix)),
            );
            assert_eq!(single_matrix.rows, matrix.rows);
            assert_eq!(single, expanded);
            if accept {
                let usage = expanded.unwrap();
                assert_eq!(counts(&usage), expected);
                assert_eq!(
                    usage.continuation_entry(),
                    if entries == 1 { Some(0) } else { None }
                );
            } else {
                assert_eq!(expanded.unwrap_err(), crate::Error::MatrixCapacity);
            }
        }
    }
}

#[test]
fn production_accounting_enforces_shared_continuation_and_seventh_block() {
    check_scripted::<hybrid_array::typenum::U1>();
    check_scripted::<hybrid_array::typenum::U2>();
    check_scripted::<hybrid_array::typenum::U4>();
    check_scripted::<hybrid_array::typenum::U8>();
}

/// The scripted seeds as keys through one reused buffer, twice in their
/// order: a key at the block policy is lent with every coefficient that
/// the script samples, a key over it is refused as a matrix over the
/// budget and nothing is lent, and the key after a refused one has its
/// own verdict.
fn check_scripted_scratch<W: hybrid_array::ArraySize>() {
    for set in ParameterSet::ALL {
        let params = set.params();
        let mut scratch = crate::bounded::KeyScratch::new(set);
        for (delays, entries, accept) in SCRIPTS.into_iter().chain(SCRIPTS) {
            let rho = scripted_seed(delays, entries);
            let pk = crate::packing::pk_encode(params, &rho, &PolyVec::zero(params.k));
            let lent = scratch.expand_on_kernel::<Scripted<W>>(&pk);
            let context = format!("{set:?}, delays={delays}, entries={entries}");
            if accept {
                let (matrix, vector) = lent.unwrap().transformed();
                assert_eq!(matrix.len(), params.k * params.l, "{context}");
                assert_eq!(vector.len(), params.k, "{context}");
                assert!(matrix.iter().flatten().all(|&c| c == 0), "{context}");
            } else {
                assert_eq!(lent.err(), Some(crate::Error::MatrixCapacity), "{context}");
            }
        }
    }
}

#[test]
fn a_key_over_the_matrix_budget_is_refused_in_reused_memory_and_the_next_is_not() {
    check_scripted_scratch::<hybrid_array::typenum::U1>();
    check_scripted_scratch::<hybrid_array::typenum::U2>();
    check_scripted_scratch::<hybrid_array::typenum::U3>();
    check_scripted_scratch::<hybrid_array::typenum::U4>();
    check_scripted_scratch::<hybrid_array::typenum::U8>();
}

#[test]
fn batched_sampler_preserves_rejections_refills_and_full_outputs() {
    let mut poly = Poly { c: [-1; 256] };
    let mut filled = 0;
    for _ in 0..7 {
        append_ntt_block(&mut poly, &mut filled, &[0xff; 168]);
    }
    assert_eq!(filled, 0);
    assert_eq!(poly.c, [-1; 256]);
    let mut block = [0xff; 168];
    // q and 2^23-1 reject; the high bit is ignored before the comparison.
    let values = [
        0,
        crate::params::Q - 1,
        crate::params::Q,
        0x7f_ffff,
        0x80_0001,
    ];
    for (out, value) in block.as_chunks_mut::<3>().0.iter_mut().zip(values) {
        out.copy_from_slice(&value.to_le_bytes()[..3]);
    }
    append_ntt_block(&mut poly, &mut filled, &block);
    assert_eq!(filled, 3);
    assert_eq!(&poly.c[..3], &[0, QI - 1, 1]);
    assert!(poly.c[3..].iter().all(|&x| x == -1));
    for _ in 0..5 {
        append_ntt_block(&mut poly, &mut filled, &[0; 168]);
    }
    assert_eq!(filled, 256);
    assert!(poly.c[3..].iter().all(|&x| x == 0));
    let full = poly.c;
    append_ntt_block(&mut poly, &mut filled, &[1; 168]);
    assert_eq!(poly.c, full);
    assert_eq!(filled, 256);
}

/// One rate block as the sponge state holds it.
fn rate_words(block: &[u8; SHAKE128_RATE_BYTES]) -> [u64; RATE_WORDS] {
    std::array::from_fn(|word| {
        u64::from_le_bytes(block[8 * word..8 * word + 8].try_into().unwrap())
    })
}

/// Every form of the parse of the state words against the walk over the
/// bytes: the same coefficients, the same count and nothing written past
/// them, from an empty polynomial, from one that a block completes at every
/// place, and from a full one.
#[test]
fn the_parse_of_state_words_matches_the_walk_over_the_bytes_of_a_block() {
    let forms = simd::forms();
    let check = |block: &[u8; SHAKE128_RATE_BYTES]| {
        for start in (0..=256).filter(|start| *start < 2 || *start >= 199) {
            let mut expected = Poly { c: [-1; 256] };
            let mut expected_filled = start;
            append_ntt_block(&mut expected, &mut expected_filled, block);
            for (name, write) in &forms {
                let mut poly = Poly { c: [-1; 256] };
                let mut filled = start;
                append_ntt_words_with(write, &mut poly.c, &mut filled, &rate_words(block));
                assert_eq!(filled, expected_filled, "{name} count from {start}");
                assert_eq!(poly.c, expected.c, "{name} coefficients from {start}");
            }
        }
    };
    let set = |block: &mut [u8; SHAKE128_RATE_BYTES], place: usize, value: u32| {
        block[3 * place..3 * place + 3].copy_from_slice(&value.to_le_bytes()[..3]);
    };
    let q = crate::params::Q;
    // No candidate accepted, every candidate accepted, and the ends of
    // the rule at every place: the bit 23 of a candidate is not read.
    check(&[0xff; SHAKE128_RATE_BYTES]);
    check(&[0; SHAKE128_RATE_BYTES]);
    for place in 0..BLOCK_CANDIDATES {
        for value in [
            q - 1,
            q,
            q + 1,
            0x7f_ffff,
            0x80_0000,
            0x80_0000 | (q - 1),
            0x80_0000 + q,
            0xff_ffff,
        ] {
            // Distinct accepted values around the place.
            let mut block = [0; SHAKE128_RATE_BYTES];
            for other in 0..BLOCK_CANDIDATES {
                set(&mut block, other, 1 + other as u32);
            }
            set(&mut block, place, value);
            check(&block);
            // The place alone among rejected candidates.
            let mut block = [0xff; SHAKE128_RATE_BYTES];
            set(&mut block, place, value);
            check(&block);
        }
    }
    // Every pattern of accepted and rejected candidates in each group of
    // eight that a vector holds, with the ends of the rule as the values.
    for group in 0..BLOCK_CANDIDATES / 8 {
        for pattern in 0..256_u32 {
            let mut block = [0; SHAKE128_RATE_BYTES];
            for place in 0..BLOCK_CANDIDATES {
                let accepted = place / 8 != group || (pattern >> (place % 8)) & 1 == 1;
                let value = if accepted { q - 1 - place as u32 } else { q };
                set(&mut block, place, value);
            }
            check(&block);
        }
    }
    // Random bytes, and random bytes with about half of the candidates
    // rejected.
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for round in 0..400 {
        let mut block = [0; SHAKE128_RATE_BYTES];
        for byte in &mut block {
            *byte = next() as u8;
        }
        if round % 2 == 1 {
            for place in 0..BLOCK_CANDIDATES {
                if next() % 2 == 0 {
                    set(&mut block, place, q + (next() % 1000) as u32);
                }
            }
        }
        check(&block);
    }
}

#[test]
fn expand_a_is_deterministic_and_uniformish() {
    let p = ParameterSet::MlDsa44.params();
    let rho = [7u8; 32];
    let a1 = expand_a(p, &rho);
    let a2 = expand_a(p, &rho);
    assert_eq!(a1.rows.len(), p.k);
    assert_eq!(a1.rows[0].len(), p.l);
    for (r1, r2) in a1.rows.iter().zip(a2.rows.iter()) {
        assert_eq!(r1, r2);
    }
    // distinct cells differ
    assert_ne!(a1.rows[0].v[0], a1.rows[0].v[1]);
    assert_ne!(a1.rows[0].v[0], a1.rows[1].v[0]);
}

#[test]
#[cfg(feature = "signing")]
fn expand_s_ranges_and_domain_separation() {
    for set in ParameterSet::ALL {
        let p = set.params();
        let rp = [3u8; 64];
        let (s1, s2) = expand_s(p, &rp);
        assert_eq!(s1.len(), p.l);
        assert_eq!(s2.len(), p.k);
        let e = p.eta as i32;
        for poly in s1.v.iter().chain(s2.v.iter()) {
            assert!(poly.c.iter().all(|&x| (-e..=e).contains(&x)));
        }
        // nonce separation: s1[0] != s2[0]
        assert_ne!(s1.v[0], s2.v[0]);
    }
}

#[test]
#[cfg(feature = "signing")]
fn expand_mask_range_and_kappa_separation() {
    for set in ParameterSet::ALL {
        let p = set.params();
        let rpp = [9u8; 64];
        let y0 = expand_mask(p, &rpp, 0).unwrap();
        let y1 = expand_mask(p, &rpp, p.l as u16).unwrap();
        let g1 = p.gamma1 as i32;
        for poly in y0.v.iter().chain(y1.v.iter()) {
            assert!(poly.c.iter().all(|&x| x > -g1 && x <= g1 && x.abs() < QI));
        }
        assert_ne!(y0.v[0], y1.v[0]);
        // FIPS kappa convention: successive attempts don't overlap
        assert_ne!(y0.v[p.l - 1], y1.v[0]);
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[test]
fn sha3_inreg_expand_matches_scalar_including_independent_refill() {
    struct PermuteOne<'a>(&'a mut [u64; 25]);
    impl dovetail_keccak::BackendClosure for PermuteOne<'_> {
        fn call_once<B: dovetail_keccak::Backend>(self) {
            let mut par = dovetail_keccak::ParState1600::<B>::default();
            par[0] = *self.0;
            B::get_par_f1600()(&mut par);
            *self.0 = par[0];
        }
    }
    let Some(token) = dovetail_keccak::Sha3Token::detect() else {
        return;
    };
    for set in ParameterSet::ALL {
        let params = set.params();
        let cells = params.k * params.l;
        let seeds: Vec<[u8; 32]> = (0..4_u8)
            .map(|s| core::array::from_fn(|i| s.wrapping_mul(37).wrapping_add(i as u8)))
            .collect();
        let mut polys = vec![[0_i32; RING_DEGREE]; seeds.len() * cells];
        let verdicts = {
            let mut refs: Vec<&mut Coefficients> = polys.iter_mut().collect();
            expand_matrices_with_usage_sha3_inreg(token, params, &seeds, &mut refs)
        };
        assert_eq!(verdicts.len(), seeds.len());
        for (seed_idx, (seed, verdict)) in seeds.iter().zip(verdicts).enumerate() {
            let (expected_mat, expected_blocks) = scalar_expansion(params, seed);
            let expected_usage = MatrixUsage::new(expected_blocks.iter().copied());
            assert_eq!(verdict, expected_usage, "usage mismatch seed={seed_idx}");
            for cell in 0..cells {
                let row = cell / params.l;
                let col = cell % params.l;
                assert_eq!(
                    polys[seed_idx * cells + cell],
                    expected_mat.rows[row].v[col].c,
                    "poly mismatch set={set:?} seed={seed_idx} cell={cell}"
                );
            }
        }
    }

    // Exercise the >5-block refill loop directly for lane 0 only, lane 1 only,
    // and both lanes simultaneously (including a multi-block refill on lane 0).
    for (filled_init, expect_blocks) in [
        ([250, RING_DEGREE], [6, 5]),
        ([RING_DEGREE, 251], [5, 6]),
        ([190, 252], [7, 6]),
    ] {
        let mut s0 = [0_u64; 25];
        let mut s1 = [0_u64; 25];
        for i in 0..25 {
            s0[i] = 0x1111_2222_3333_4444_u64.wrapping_mul((i + 1) as u64);
            s1[i] = 0x5555_6666_7777_8888_u64.wrapping_mul((i + 3) as u64);
        }
        let mut ov = dovetail_keccak::InterleavedStatePair([0_u64; 50]);
        for i in 0..25 {
            ov.0[2 * i] = s0[i];
            ov.0[2 * i + 1] = s1[i];
        }
        let mut p0 = [7_i32; RING_DEGREE];
        let mut p1 = [9_i32; RING_DEGREE];
        let mut want0 = p0;
        let mut want1 = p1;

        let got_blocks =
            finish_sha3_inreg_pair_refill(token, &mut ov, filled_init, &mut p0, &mut p1);
        assert_eq!(got_blocks, expect_blocks);

        // Reference per-lane Keccak-f[1600] via generic backend.
        let mut f = filled_init;
        let mut ref_states = [s0, s1];
        while f[0] < RING_DEGREE || f[1] < RING_DEGREE {
            for (lane, dst) in [(0, &mut want0), (1, &mut want1)] {
                if f[lane] < RING_DEGREE {
                    dovetail_keccak::with_backend(PermuteOne(&mut ref_states[lane]));
                    let mut buf = [0_u8; 168];
                    for w in 0..21 {
                        buf[8 * w..8 * w + 8].copy_from_slice(&ref_states[lane][w].to_le_bytes());
                    }
                    let mut off = 0;
                    while off < 168 && f[lane] < RING_DEGREE {
                        let cand = u32::from(buf[off])
                            | (u32::from(buf[off + 1]) << 8)
                            | ((u32::from(buf[off + 2]) & 0x7f) << 16);
                        if cand < crate::params::Q {
                            dst[f[lane]] = cand as i32;
                            f[lane] += 1;
                        }
                        off += 3;
                    }
                }
            }
        }
        assert_eq!(p0, want0);
        assert_eq!(p1, want1);
    }
}
