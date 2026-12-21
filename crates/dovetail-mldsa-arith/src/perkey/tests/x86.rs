use super::*;
use crate::perkey::x86::{eval, fill};
use dovetail_keccak::KeyBatch;
use dovetail_mldsa::primitives::test_utils::expand_matrix_with_usage_on;

fn vectors(set: ParameterSet, rng: &mut Lcg) -> SharedVectors {
    SharedVectors::new(
        set,
        &rng.elements(set.params().k() * RING_DEGREE),
        &rng.elements(set.params().l() * RING_DEGREE),
    )
}

fn coefficients<const N: usize, B: Backend>(
    params: &Params,
    pk: &[u8],
    mut squeeze: impl FnMut(&mut [State1600; N], &mut [[[u64; RATE_WORDS]; N]]),
) {
    let (rho, _) = pk_split(params, pk).unwrap();
    let seed = rho_to_words(&rho);
    let mut matrix = vec![[0; RING_DEGREE]; params.k() * params.l()];
    let usage =
        expand_matrix_with_usage_on::<B>(params, &rho, &mut matrix.iter_mut().collect::<Vec<_>>())
            .unwrap();
    for (group, entries) in matrix.chunks(N).enumerate() {
        let mut states = [[0; 25]; N];
        let mut polys = [[-1; RING_DEGREE]; N];
        for (lane, state) in states[..entries.len()].iter_mut().enumerate() {
            let i = group * N + lane;
            init_matrix_entry_state(state, &seed, i / params.l(), i % params.l());
        }
        let sixth = fill(&mut states, &mut polys, entries.len(), &mut squeeze).unwrap();
        assert_eq!(&polys[..entries.len()], entries);
        for (lane, &continued) in sixth[..entries.len()].iter().enumerate() {
            assert_eq!(continued, usage.blocks()[group * N + lane] == 6);
        }
    }
}

fn fixture<const N: usize>(kernel: KeyBatch<N>) {
    let mut rng = Lcg(0xa554_0f19);
    for set in ParameterSet::ALL {
        let params = set.params();
        let shared = vectors(set, &mut rng);
        let owned: Vec<Vec<u8>> = (0..33)
            .map(|_| {
                (0..params.public_key_bytes())
                    .map(|_| rng.word() as u8)
                    .collect()
            })
            .collect();
        let keys: Vec<_> = owned.iter().map(Vec::as_slice).collect();
        for &pk in &keys {
            coefficients::<N, TestWidth1>(params, pk, |s, b| kernel.squeeze(s, b));
        }
        let mut expected = vec![[Ext6::ZERO; 2]; keys.len()];
        shared
            .eval_keys_batch_on_two_pass::<TestWidth1>(&keys, &mut expected)
            .unwrap();
        let mut actual = vec![[Ext6::ONE; 2]; keys.len()];
        eval(kernel, &shared, &keys, &mut actual, |s, b| {
            kernel.squeeze(s, b);
        })
        .unwrap();
        assert_eq!(actual, expected);
    }
}

// A mask of delayed entries as in the portable tests. When byte 3 is
// nonzero, entry zero also exercises exact end-of-block completion.
struct Script;

impl Backend for Script {
    type ParSize1600 = hybrid_array::typenum::U1;

    fn get_p1600<const ROUNDS: usize>() -> fn(&mut State1600) {
        step
    }
}

fn step(state: &mut State1600) {
    if state[24] == 0 {
        state[21] = (state[0] >> 24) & 0xff;
    }
    scripted_mask_permute_one(state);
    let mode = state[21];
    if mode == 0 || state[22] != 0 {
        return;
    }
    let block = state[24];
    // 224 + 32 or 200 + 56, finishing at candidate 56 of block 5 or 6.
    let count = if mode == 2 && block <= 5 { 40 } else { 56 };
    let mut rate = crafted_block_pinned(count, block as u32);
    if mode == 1 && block == 5 {
        // Reject the first 24 triples.
        rate[..9].fill(u64::MAX);
    }
    if (3..=58).contains(&mode) && block == 1 {
        let offset = (mode - 3) as usize * 3;
        for (i, byte) in Q.to_le_bytes()[..3].iter().enumerate() {
            let shift = 8 * ((offset + i) % 8);
            let word = &mut rate[(offset + i) / 8];
            *word = (*word & !(0xff << shift)) | (u64::from(*byte) << shift);
        }
    }
    state[..RATE_WORDS].copy_from_slice(&rate);
}

fn script<const N: usize>(states: &mut [State1600; N], blocks: &mut [[[u64; RATE_WORDS]; N]]) {
    for block in blocks {
        for (state, dst) in states.iter_mut().zip(block) {
            step(state);
            dst.copy_from_slice(&state[..RATE_WORDS]);
        }
    }
}

fn boundaries<const N: usize>(kernel: KeyBatch<N>) {
    let mut rng = Lcg(0xb018_9476);
    let shared = vectors(SET, &mut rng);
    let mut keys: Vec<_> = (1..=58)
        .map(|mode| {
            let mut key = rng.pk_bytes();
            key[..4].copy_from_slice(&[0, 0, 0, mode]);
            key
        })
        .collect();
    for entry in 0..16 {
        let mut key = rng.pk_bytes();
        key[..2].copy_from_slice(&(1_u16 << entry).to_le_bytes());
        key[2..4].copy_from_slice(&[1, 0]);
        keys.push(key);
    }
    for key in &keys {
        coefficients::<N, Script>(SET.params(), key, script);
    }
    let refs: Vec<_> = keys.iter().map(Vec::as_slice).collect();
    let mut expected = vec![[Ext6::ZERO; 2]; keys.len()];
    shared
        .eval_keys_batch_on::<Script>(&refs, &mut expected)
        .unwrap();
    let mut actual = vec![[Ext6::ONE; 2]; keys.len()];
    eval(kernel, &shared, &refs, &mut actual, script).unwrap();
    assert_eq!(actual, expected);
}

fn refusals<const N: usize>(kernel: KeyBatch<N>) {
    let mut rng = Lcg(505);
    let shared = vectors(SET, &mut rng);
    let clean = vec![0; SET.params().public_key_bytes()];
    let long = vec![0; clean.len() + 1];
    // Two continuations within one group, across groups, or a short sixth.
    for (mask, extra) in [(3_u16, 1), (0x8001, 1), (1, 2)] {
        let mut bad = clean.clone();
        bad[..2].copy_from_slice(&mask.to_le_bytes());
        bad[2] = extra;
        for index in [0, 1, 15, 16, 32] {
            let mut keys = vec![clean.as_slice(); 33];
            keys[index] = &bad;
            let last = (index / STREAM_TILE * STREAM_TILE + STREAM_TILE - 1).min(32);
            for malformed in [None, Some(&clean[1..]), Some(long.as_slice())] {
                if let Some(key) = malformed {
                    keys[last] = key;
                }
                let mut reference = vec![[Ext6::ONE; 2]; keys.len()];
                let mut actual = reference.clone();
                let err = shared.eval_keys_batch_on::<Script>(&keys, &mut reference);
                match malformed {
                    Some(_) => assert!(matches!(err, Err(Error::InvalidLength { .. }))),
                    None => assert_eq!(err, Err(Error::MatrixCapacity)),
                }
                assert_eq!(eval(kernel, &shared, &keys, &mut actual, script), err);
                assert_eq!(actual, reference);
                assert!(actual[index..].iter().all(|pair| *pair == [Ext6::ONE; 2]));
            }
        }
    }
}

fn dots<const N: usize>(kernel: KeyBatch<N>) {
    let mut rng = Lcg(0x0331_1029);
    let mut weights = [[Q - 1; RING_DEGREE]; DEGREE];
    let mut expected = [0; DEGREE];
    let mut actual = expected;
    for _ in 0..56 {
        let poly = [(Q - 1) as i32; RING_DEGREE];
        dot_poly_planes_portable(&poly, &weights, &mut expected);
        kernel.dot_matrix(&poly, &weights, &mut actual);
    }
    assert_eq!(actual, expected);

    let mut expected = [0; DEGREE];
    let mut actual = expected;
    for _ in 0..8 {
        dot_poly_planes_portable(&[1023; RING_DEGREE], &weights, &mut expected);
        kernel.dot_packed(&[0xff; 320], &weights, &mut actual);
    }
    assert_eq!(actual, expected);

    for w in weights.iter_mut().flatten() {
        *w = (rng.word() % u64::from(Q - 1)) as u32 + 1;
    }
    // Probe every input bit independently against the ordinary unpacker.
    for bit in 0..2560 {
        let mut expected = [0; DEGREE];
        let mut actual = expected;
        let mut bytes = [0; 320];
        bytes[bit / 8] = 1 << (bit % 8);
        let mut decoded = [0; RING_DEGREE];
        dovetail_mldsa::primitives::unpack_t1(&bytes, &mut decoded);
        dot_poly_planes_portable(&decoded, &weights, &mut expected);
        kernel.dot_packed(&bytes, &weights, &mut actual);
        assert_eq!(actual, expected, "packed bit {bit}");
    }
}

fn check<const N: usize>(kernel: Option<KeyBatch<N>>) {
    if let Some(kernel) = kernel {
        fixture(kernel);
        boundaries(kernel);
        refusals(kernel);
        dots(kernel);
    } else {
        assert_ne!(
            std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref(),
            Ok("1")
        );
    }
}

#[test]
fn key_hash_and_dispatched_expansion_validate_before_writing() {
    let mut rng = Lcg(0xaa03_a527);
    let shared = vectors(SET, &mut rng);
    let good = rng.pk_bytes();
    let mut long = good.clone();
    long.push(0);
    for bad in [&good[1..], long.as_slice()] {
        for i in 0..STREAM_TILE {
            let mut keys = [good.as_slice(); STREAM_TILE];
            keys[i] = bad;
            let mut hashes = [[0xa5; 64]; STREAM_TILE];
            let mut dots = [[Ext6::ONE; 2]; STREAM_TILE];
            let err = Error::InvalidLength {
                what: "public key",
                expected: good.len(),
                got: bad.len(),
            };
            assert_eq!(
                dovetail_mldsa::public::key_hashes_into(SET, &keys, &mut hashes),
                Err(err)
            );
            assert_eq!(shared.eval_keys_batch(&keys, &mut dots), Err(err));
            assert_eq!(hashes, [[0xa5; 64]; STREAM_TILE]);
            assert_eq!(dots, [[Ext6::ONE; 2]; STREAM_TILE]);
        }
    }
}

#[test]
fn avx2_coefficients_boundaries_and_refusals() {
    check(KeyBatch::<4>::detect());
}

#[test]
fn avx512_coefficients_boundaries_and_refusals() {
    check(KeyBatch::<8>::detect());
}
