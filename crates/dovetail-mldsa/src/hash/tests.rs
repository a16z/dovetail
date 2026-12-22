use super::*;

#[test]
fn shake_streams_match_legacy_across_rates_and_chunk_boundaries() {
    use sha3_legacy::digest::{ExtendableOutput as _, Update as _, XofReader as _};
    for len in [
        0, 1, 33, 34, 135, 136, 137, 167, 168, 169, 271, 272, 335, 336, 1312, 1952, 2592,
    ] {
        let input: Vec<u8> = (0..len).map(|i| (i * 73 + i / 7) as u8).collect();
        for chunk in [1, 7, 135, 136, 167, 168, 169] {
            let mut old128 = sha3_legacy::Shake128::default();
            let mut old256 = sha3_legacy::Shake256::default();
            old128.update(&input);
            old256.update(&input);
            let mut expected128 = [0; 2199];
            let mut expected256 = [0; 2199];
            old128.finalize_xof().read(&mut expected128);
            old256.finalize_xof().read(&mut expected256);
            let mut h = H256::new().absorb(&[]);
            let mut g = G128::new().absorb(&[]);
            for part in input.chunks(chunk) {
                h = h.absorb(part).absorb(&[]);
                g = g.absorb(part).absorb(&[]);
            }
            let (mut h, mut g) = (h.finalize(), g.finalize());
            let (mut actual128, mut actual256) = (Vec::new(), Vec::new());
            for size in [0, 1, 7, 135, 136, 137, 167, 168, 169, 256, 1023] {
                let mut a = vec![0; size];
                let mut b = vec![0; size];
                g.read(&mut a);
                h.read(&mut b);
                actual128.extend(a);
                actual256.extend(b);
            }
            assert_eq!(
                actual128, expected128,
                "SHAKE128 input={len}, chunk={chunk}"
            );
            assert_eq!(
                actual256, expected256,
                "SHAKE256 input={len}, chunk={chunk}"
            );
        }
    }
}

#[test]
fn shake256_empty_matches_known_answer() {
    // SHAKE256(""), first 32 bytes; standard published value.
    let out: [u8; 32] = H256::digest(&[]);
    let want = [
        0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13, 0x23, 0x3b, 0x3f, 0xeb, 0x74, 0x3e, 0xeb,
        0x24, 0x3f, 0xcd, 0x52, 0xea, 0x62, 0xb8, 0x1b, 0x82, 0xb5, 0x0c, 0x27, 0x64, 0x6e, 0xd5,
        0x76, 0x2f,
    ];
    assert_eq!(out, want);
}

#[test]
fn multipart_absorb_equals_concat() {
    let a: [u8; 64] = H256::digest(&[b"ab", b"", b"cde"]);
    let b: [u8; 64] = H256::digest(&[b"abcde"]);
    assert_eq!(a, b);

    let mut r1 = [0u8; 200];
    G128::new()
        .absorb(b"xy")
        .absorb(b"z")
        .finalize()
        .read(&mut r1);
    let mut r2 = [0u8; 200];
    G128::new().absorb(b"xyz").finalize().read(&mut r2);
    assert_eq!(r1, r2);
}

// Model main and mu_empty_ctx_chunk_paired_sha3 on Apple Hybrid. The AArch64
// test empty_context_chunk_sha3_schedule_at_boundaries pins the actual calls.
// The builders prepend 64 + 2 bytes. shake256_streams in dovetail-keccak/src/lib.rs
// pads even an exact multiple of the 136-byte rate. With at most two streams,
// HybridBackend in aarch64.rs advances all three states until the longer ends.
// shake256_pair_blocks_64 in keccak_x2_sha3_aarch64.rs advances two per block.
fn empty_context_schedule_costs(lengths: &[usize]) -> (usize, usize) {
    let blocks = |len: usize| 1 + (66 + len) / 136;
    let mut main = 0;
    let mut new = 0;
    let mut held = false;
    for p in 0..lengths.len() / 2 {
        let i = 2 * p;
        let a = blocks(lengths[i]);
        let b = blocks(lengths[i + 1]);
        main += if a == b && a <= 2 {
            2 * a
        } else {
            3 * a.max(b)
        };

        if a > 2 || b > 2 {
            new += 3 * a.max(b);
        } else if a == b {
            new += 2 * a;
        } else if held {
            new += 2 + 4;
            held = false;
        } else {
            held = true;
        }
    }
    if held {
        new += 3 * 2;
    }
    if !lengths.len().is_multiple_of(2) {
        let b = blocks(lengths[lengths.len() - 1]);
        let odd = if b <= 2 { 2 * b } else { 3 * b };
        main += odd;
        new += odd;
    }
    (main, new)
}

#[test]
fn empty_context_chunk_state_permutations_never_worse() {
    const LENGTHS: [usize; 6] = [0, 69, 70, 205, 206, 400];
    assert_eq!(empty_context_schedule_costs(&[206, 0, 400, 400]), (21, 21));
    assert_eq!(empty_context_schedule_costs(&[69, 70, 205, 0]), (12, 6));
    for count in 0..=6 {
        for mut pattern in 0..LENGTHS.len().pow(count as u32) {
            let mut chunk = [0; 6];
            for len in &mut chunk[..count] {
                *len = LENGTHS[pattern % LENGTHS.len()];
                pattern /= LENGTHS.len();
            }
            let lengths = &chunk[..count];
            let mixed = lengths
                .as_chunks::<2>()
                .0
                .iter()
                .filter(|pair| {
                    let (a, b) = (pair[0], pair[1]);
                    matches!((a, b), (0..=69, 70..=205) | (70..=205, 0..=69))
                })
                .count();
            let (main, new) = empty_context_schedule_costs(lengths);
            assert!(new <= main, "{lengths:?} new={new} main={main}");
            if mixed >= 2 {
                assert!(new < main, "{lengths:?} new={new} main={main}");
            }
            assert_eq!(main - new, 6 * (mixed / 2), "{lengths:?}");
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[test]
fn empty_context_chunk_sha3_schedule_at_boundaries() {
    use super::MuCall::{
        Held, OddLong, OddOne, OddTwo, Portable, RegroupedOne, RegroupedTwo, SameOne, SameTwo,
    };

    let forbidden = if dovetail_keccak::Sha3Token::detect().is_some() {
        "DOVETAIL_REQUIRE_NO_SHA3"
    } else {
        "DOVETAIL_REQUIRE_AARCH64_SHA3"
    };
    assert!(std::env::var_os(forbidden).is_none(), "{forbidden} is set");

    let keys = [[0_u8; 64]; 17];
    let message = [0_u8; 400];
    let mut output = [[0_u8; 64]; 17];
    let tails = [
        (69, OddOne(16), 2),
        (205, OddTwo(16), 4),
        (400, OddLong(16), 12),
    ];
    for (tail, odd, cost) in tails {
        // Hold (2, 3) across long and same-class pairs. Flush (12, 13) after (14, 15).
        let lengths = [
            0, 69, 205, 69, 206, 0, 400, 400, 70, 205, 0, 205, 69, 70, 205, 206, tail,
        ];
        MU_CALLS.set(Some(Vec::new()));
        mu_empty_ctx_chunk(&keys, 0, &|i| &message[..lengths[i]], &mut output);
        let calls = MU_CALLS.take().unwrap();
        if dovetail_keccak::Sha3Token::detect_unpinned().is_some() {
            assert_eq!(
                calls,
                [
                    SameOne(0, 1),
                    Portable(4, 5),
                    Portable(6, 7),
                    SameTwo(8, 9),
                    RegroupedOne(3, 10),
                    RegroupedTwo(2, 11),
                    Portable(14, 15),
                    Held(12, 13),
                    odd,
                ]
            );
            // Same-class pairs cost 2 + 4, long pairs 9 + 12 + 9 and mixed pairs 18 or 12.
            let costs = empty_context_schedule_costs(&lengths);
            assert_eq!(costs, (54 + cost, 48 + cost));
        } else {
            assert_eq!(calls.len(), 0);
        }
    }
}

// Outside little-endian AArch64 with SHA3, these tests exercise the portable path.
// Split the four rotations across two libtest workers. Under Intel SDE
// one worker otherwise spends most of the job on this sweep alone.
#[test]
fn empty_context_chunk_all_class_patterns_first_two_rotations() {
    check_class_patterns(0..2);
}

#[test]
fn empty_context_chunk_all_class_patterns_last_two_rotations() {
    check_class_patterns(2..4);
}

fn check_class_patterns(rotations: core::ops::Range<usize>) {
    const CLASSES: [&[usize]; 3] = [&[0, 1, 68, 69], &[70, 71, 204, 205], &[206, 207, 400]];
    let keys: [[u8; 64]; 9] = core::array::from_fn(|i| [i as u8; 64]);
    let messages: [[u8; 400]; 9] =
        core::array::from_fn(|i| core::array::from_fn(|j| (i * 37 + j * 13) as u8));

    // Rotate every length through each position. Cache the scalar digests across patterns.
    for shift in rotations {
        let lengths: [[usize; 3]; 9] =
            core::array::from_fn(|i| CLASSES.map(|lens| lens[(i + shift) % lens.len()]));
        let expected: [[[u8; 64]; 3]; 9] = core::array::from_fn(|i| {
            lengths[i].map(|len| mu_from_tr(&keys[i], &messages[i][..len], b"").unwrap())
        });
        for count in [0_usize, 1, 2, 3, 4, 5, 9] {
            for mut pattern in 0..3_usize.pow(count as u32) {
                let mut classes = [0; 9];
                for class in &mut classes[..count] {
                    *class = pattern % 3;
                    pattern /= 3;
                }
                let mut actual = [[0_u8; 64]; 9];
                mu_empty_ctx_chunk(
                    &keys[..count],
                    0,
                    &|i| &messages[i][..lengths[i][classes[i]]],
                    &mut actual[..count],
                );
                for (i, &class) in classes[..count].iter().enumerate() {
                    assert_eq!(
                        actual[i], expected[i][class],
                        "n={count} classes={classes:?} shift={shift} i={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn empty_context_chunk_nonzero_base_matches_scalar() {
    const BASE: usize = 9;
    let cases: &[&[usize]] = &[
        &[69, 70, 0, 205, 68, 71, 1, 204],
        &[70, 69, 71, 206, 68, 205, 1], // Mixed pairs around a long pair, then an odd tail.
        &[206, 206],
        &[400, 69, 205, 206],
        &[206, 400, 207],
        &[206, 400, 207, 206, 400],
    ];
    for &lengths in cases {
        let keys: Vec<_> = (0..lengths.len()).map(|i| [i as u8; 64]).collect();
        // A chunk-local lookup would read a decoy even for the last index.
        let mut messages = vec![vec![0xff; 17]; BASE];
        for (i, &len) in lengths.iter().enumerate() {
            messages.push(vec![i as u8; len]);
        }
        let reads = std::cell::Cell::new(0_usize);
        let mut actual = vec![[0_u8; 64]; lengths.len()];
        mu_empty_ctx_chunk(
            &keys,
            BASE,
            &|i| {
                reads.set(reads.get() + 1);
                messages[i].as_slice()
            },
            &mut actual,
        );
        assert_eq!(reads.get(), lengths.len());
        for (i, tr) in keys.iter().enumerate() {
            assert_eq!(
                actual[i],
                mu_from_tr(tr, &messages[BASE + i], b"").unwrap(),
                "lengths={lengths:?} i={i}"
            );
        }
    }
}

#[test]
fn empty_context_representatives_odd_tail_matches_scalar() {
    // Reach the parallel threshold with two workers and leave a five-record tail.
    #[cfg(feature = "parallel-verifier")]
    let count = {
        let chunk_size = MU_BATCHES_PER_CHUNK * dovetail_keccak::backend_parallel_width();
        2 * MU_CHUNKS_PER_WORKER * chunk_size + 5
    };
    #[cfg(not(feature = "parallel-verifier"))]
    let count = 9;
    let lengths = [69, 70, 206, 1, 205, 68, 71];
    let keys: Vec<_> = (0..count).map(|i| [i as u8; 64]).collect();
    let messages: Vec<_> = (0..count)
        .map(|i| vec![i as u8; lengths[i % lengths.len()]])
        .collect();
    let check = || {
        let mut actual = vec![[0_u8; 64]; count];
        empty_context_representatives_into(&keys, |i| messages[i].as_slice(), &mut actual).unwrap();
        for (i, tr) in keys.iter().enumerate() {
            assert_eq!(
                actual[i],
                mu_from_tr(tr, &messages[i], b"").unwrap(),
                "count={count} i={i}"
            );
        }
    };
    #[cfg(feature = "parallel-verifier")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(check);
    #[cfg(not(feature = "parallel-verifier"))]
    check();
}

#[test]
fn empty_context_representatives_matches_general_batch() {
    assert_eq!(EMPTY_CTX_FRAME, crate::scheme::pure_prefix(b"").unwrap());
    let lengths = [0usize, 1, 7, 69, 70, 71, 80, 135, 136, 200];
    let count = 257usize;
    let key_hashes: Vec<[u8; dovetail_keccak::SHAKE256_OUTPUT_64_BYTES]> = (0..count)
        .map(|i| core::array::from_fn(|j| ((i.wrapping_mul(31) ^ j.wrapping_mul(17)) & 0xff) as u8))
        .collect();
    let messages: Vec<Vec<u8>> = (0..count)
        .map(|i| {
            let len = lengths[i % lengths.len()];
            (0..len).map(|j| ((i + j * 13) & 0xff) as u8).collect()
        })
        .collect();
    let tuple_inputs: Vec<(&[u8; 64], &[u8], &[u8])> = key_hashes
        .iter()
        .zip(&messages)
        .map(|(tr, msg)| (tr, msg.as_slice(), b"".as_slice()))
        .collect();

    let mut expected = vec![[0u8; 64]; count];
    message_representatives_into(&tuple_inputs, &mut expected).unwrap();
    let mut actual = vec![[0u8; 64]; count];
    empty_context_representatives_into(&key_hashes, |i| messages[i].as_slice(), &mut actual)
        .unwrap();
    assert_eq!(actual, expected);

    let mut empty = Vec::new();
    empty_context_representatives_into(&[], |_| b"", &mut empty).unwrap();

    let mut bad_out = vec![[0u8; 64]; count - 1];
    assert_eq!(
        empty_context_representatives_into(&key_hashes, |i| messages[i].as_slice(), &mut bad_out),
        message_representatives_into(&tuple_inputs, &mut bad_out)
    );
}

#[test]
fn empty_context_representatives_covers_uniform_and_boundary_message_lengths() {
    // Message lengths exclude the 66-byte prefix. Each batch is uniform.
    for &len in &[
        0_usize, 1, 68, 69, 70, 71, 80, 135, 136, 137, 204, 205, 206, 350,
    ] {
        for &count in &[1_usize, 2, 3, 7, 16] {
            let key_hashes: Vec<[u8; 64]> = (0..count)
                .map(|i| {
                    core::array::from_fn(|j| {
                        ((i.wrapping_mul(53) ^ j.wrapping_mul(19) ^ len) & 0xff) as u8
                    })
                })
                .collect();
            let messages: Vec<Vec<u8>> = (0..count)
                .map(|i| {
                    (0..len)
                        .map(|j| ((i.wrapping_mul(29) + j.wrapping_mul(11)) & 0xff) as u8)
                        .collect()
                })
                .collect();
            let mut actual = vec![[0_u8; 64]; count];
            empty_context_representatives_into(
                &key_hashes,
                |i| messages[i].as_slice(),
                &mut actual,
            )
            .unwrap();
            let mut portable = vec![[0_u8; 64]; count];
            mu_empty_ctx_chunk_portable(&key_hashes, 0, &|i| messages[i].as_slice(), &mut portable);
            assert_eq!(actual, portable, "len={len} count={count}");
            for i in 0..count {
                assert_eq!(
                    actual[i],
                    mu_from_tr(&key_hashes[i], &messages[i], b"").unwrap(),
                    "vs mu_from_tr len={len} i={i}"
                );
            }
        }
    }

    // Mutation control: flipping 1 bit in one message alters only that representative.
    let key_hashes = [[0x11_u8; 64], [0x22_u8; 64]];
    let m0 = vec![0x33_u8; 80];
    let m1 = vec![0x44_u8; 80];
    let mut clean = [[0_u8; 64]; 2];
    empty_context_representatives_into(&key_hashes, |i| if i == 0 { &m0 } else { &m1 }, &mut clean)
        .unwrap();
    let mut m0_bad = m0.clone();
    m0_bad[75] ^= 1;
    let mut bad = [[0_u8; 64]; 2];
    empty_context_representatives_into(
        &key_hashes,
        |i| if i == 0 { &m0_bad } else { &m1 },
        &mut bad,
    )
    .unwrap();
    assert_ne!(bad[0], clean[0]);
    assert_eq!(bad[1], clean[1]);
}

#[test]
fn empty_context_representatives_covers_pairs_of_mixed_block_counts() {
    // Message lengths exclude the 66-byte prefix: up to 69 bytes the padded input is one
    // block, from 70 to 205 bytes two blocks, above that three or more. Each row is one
    // pair of adjacent messages whose block counts differ, in both orders.
    let pairs: [(usize, usize); 12] = [
        (69, 70),
        (70, 69),
        (0, 70),
        (70, 0),
        (0, 205),
        (205, 69),
        (69, 206),
        (206, 69),
        (205, 206),
        (206, 205),
        (1, 350),
        (350, 136),
    ];
    for &(len0, len1) in &pairs {
        // Two messages (one pair) and three (one pair and an odd last message).
        for &count in &[2_usize, 3] {
            let lens = [len0, len1, len0];
            let key_hashes: Vec<[u8; 64]> = (0..count)
                .map(|i| {
                    core::array::from_fn(|j| {
                        ((i.wrapping_mul(71) ^ j.wrapping_mul(23) ^ len0 ^ (len1 << 1)) & 0xff)
                            as u8
                    })
                })
                .collect();
            let messages: Vec<Vec<u8>> = (0..count)
                .map(|i| {
                    (0..lens[i])
                        .map(|j| ((i.wrapping_mul(37) + j.wrapping_mul(7) + 1) & 0xff) as u8)
                        .collect()
                })
                .collect();
            let mut dispatched = vec![[0_u8; 64]; count];
            mu_empty_ctx_chunk(&key_hashes, 0, &|i| messages[i].as_slice(), &mut dispatched);
            let mut public = vec![[0_u8; 64]; count];
            empty_context_representatives_into(
                &key_hashes,
                |i| messages[i].as_slice(),
                &mut public,
            )
            .unwrap();
            let mut portable = vec![[0_u8; 64]; count];
            mu_empty_ctx_chunk_portable(&key_hashes, 0, &|i| messages[i].as_slice(), &mut portable);
            for i in 0..count {
                let expected = mu_from_tr(&key_hashes[i], &messages[i], b"").unwrap();
                assert_eq!(
                    dispatched[i], expected,
                    "chunk {len0},{len1} n={count} i={i}"
                );
                assert_eq!(public[i], expected, "public {len0},{len1} n={count} i={i}");
                assert_eq!(
                    portable[i], expected,
                    "portable {len0},{len1} n={count} i={i}"
                );
            }
        }
    }
}
