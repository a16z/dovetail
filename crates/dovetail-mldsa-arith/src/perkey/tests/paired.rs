use super::*;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[test]
fn streamed_paired_sha3_matches_two_pass_on_ten_thousand_keys_and_repeated_keys() {
    let Some(token) = dovetail_keccak::Sha3Token::detect() else {
        assert!(
            std::env::var_os("DOVETAIL_REQUIRE_AARCH64_SHA3").is_none(),
            "DOVETAIL_REQUIRE_AARCH64_SHA3 is set but CPU lacks sha3"
        );
        return;
    };

    let mut lcg = Lcg(1_212);
    for (set, count) in [
        (ParameterSet::MlDsa44, 10_001_usize),
        (ParameterSet::MlDsa65, 65_usize),
        (ParameterSet::MlDsa87, 65_usize),
    ] {
        let params = set.params();
        let lambda = lcg.elements(params.k() * RING_DEGREE);
        let low = lcg.elements(params.l() * RING_DEGREE);
        let shared = SharedVectors::new(set, &lambda, &low);

        let pks: Vec<Vec<u8>> = (0..count)
            .map(|_| {
                (0..params.public_key_bytes())
                    .map(|_| lcg.word() as u8)
                    .collect()
            })
            .collect();
        let pk_refs: Vec<&[u8]> = pks.iter().map(Vec::as_slice).collect();

        let mut paired_out = vec![[Ext6::ZERO; 2]; count];
        let mut two_pass_out = vec![[Ext6::ZERO; 2]; count];
        shared
            .eval_keys_batch_paired_sha3(token, &pk_refs, &mut paired_out)
            .expect("streamed paired sha3");
        shared
            .eval_keys_batch_portable_two_pass(&pk_refs, &mut two_pass_out)
            .expect("two-pass reference");
        assert_eq!(paired_out, two_pass_out, "{set:?} count={count}");

        // Odd/even tail batch sizes around tile boundaries.
        for sub in [0_usize, 1, 2, 3, 4, 5, 15, 16, 17, 31, 32, 33] {
            let mut sub_out = vec![[Ext6::ZERO; 2]; sub];
            shared
                .eval_keys_batch_paired_sha3(token, &pk_refs[..sub], &mut sub_out)
                .expect("sub paired");
            assert_eq!(sub_out, two_pass_out[..sub], "{set:?} sub={sub}");
        }

        // Repeated keys in odd/even counts.
        let repeated_idx = [0_usize, 0, 1, 0, 2, 2, 2, 1, 0, 3, 3, 0, 1, 1, 2, 0, 0];
        let rep_refs: Vec<&[u8]> = repeated_idx.iter().map(|&i| pk_refs[i]).collect();
        let mut rep_out = vec![[Ext6::ZERO; 2]; rep_refs.len()];
        shared
            .eval_keys_batch_paired_sha3(token, &rep_refs, &mut rep_out)
            .expect("repeated paired");
        for (pos, &src) in repeated_idx.iter().enumerate() {
            assert_eq!(rep_out[pos], two_pass_out[src], "{set:?} rep pos={pos}");
        }

        // Direct NEON vs portable streamed t1 dot product check.
        for pk in &pks[..8] {
            assert_eq!(
                neon::dot_t1_packed(&pk[32..], &shared.psi),
                dot_t1_packed_portable(&pk[32..], &shared.psi),
                "{set:?} dot_t1_packed"
            );
        }
    }
}

mod streamed;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
fn require_or_skip_sha3(test_name: &str) -> Option<dovetail_keccak::Sha3Token> {
    let token = dovetail_keccak::Sha3Token::detect();
    if token.is_none() {
        assert!(
            std::env::var_os("DOVETAIL_REQUIRE_AARCH64_SHA3").is_none(),
            "DOVETAIL_REQUIRE_AARCH64_SHA3 is set but CPU lacks sha3"
        );
        eprintln!(
            "SKIPPED {test_name}: CPU lacks aarch64 sha3 feature (set DOVETAIL_REQUIRE_AARCH64_SHA3=1 to fail instead of skipping)"
        );
    }
    token
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[test]
fn paired_sha3_matches_portable_on_thousands_of_random_keys() {
    let Some(token) =
        require_or_skip_sha3("paired_sha3_matches_portable_on_thousands_of_random_keys")
    else {
        return;
    };

    let mut lcg = Lcg(606);
    let sets_and_counts = [
        (ParameterSet::MlDsa44, 2_048_usize),
        (ParameterSet::MlDsa65, 64_usize),
        (ParameterSet::MlDsa87, 64_usize),
    ];

    for (set, count) in sets_and_counts {
        let params = set.params();
        let cells = params.k() * params.l();
        let lambda = lcg.elements(params.k() * RING_DEGREE);
        let low = lcg.elements(params.l() * RING_DEGREE);
        let shared = SharedVectors::new(set, &lambda, &low);

        let pks: Vec<Vec<u8>> = (0..count)
            .map(|_| {
                (0..params.public_key_bytes())
                    .map(|_| lcg.word() as u8)
                    .collect()
            })
            .collect();
        let pk_refs: Vec<&[u8]> = pks.iter().map(Vec::as_slice).collect();

        // Full batch equality: paired SHA3 vs portable fallback vs default dispatch.
        let mut paired_out = vec![[Ext6::ZERO; 2]; count];
        let mut portable_out = vec![[Ext6::ZERO; 2]; count];
        let mut dispatch_out = vec![[Ext6::ZERO; 2]; count];
        shared
            .eval_keys_batch_paired_sha3(token, &pk_refs, &mut paired_out)
            .expect("paired sha3 batch");
        shared
            .eval_keys_batch_portable(&pk_refs, &mut portable_out)
            .expect("portable batch");
        shared
            .eval_keys_batch(&pk_refs, &mut dispatch_out)
            .expect("default dispatch batch");
        assert_eq!(paired_out, portable_out, "{set:?}: paired vs portable dots");
        assert_eq!(
            dispatch_out, portable_out,
            "{set:?}: dispatch vs portable dots"
        );

        // Coefficient-for-coefficient matrix and MatrixUsage equality across every key.
        let mut paired_mat = vec![[-1_i32; RING_DEGREE]; cells];
        let mut portable_mat = vec![[-1_i32; RING_DEGREE]; cells];
        for (idx, pk) in pks.iter().enumerate() {
            let (rho, _) = pk_split(params, pk).expect("pk split");
            paired_mat.fill([-1_i32; RING_DEGREE]);
            portable_mat.fill([-1_i32; RING_DEGREE]);
            let paired_usage =
                neon::expand_matrix_paired_sha3(token, params, &rho, &mut paired_mat);
            let portable_usage = {
                let mut refs: Vec<&mut Coefficients> = portable_mat.iter_mut().collect();
                dovetail_mldsa::primitives::expand_matrices_with_usage(params, &[rho], &mut refs)
                    .pop()
                    .expect("one usage")
            };
            assert_eq!(paired_usage, portable_usage, "{set:?} key {idx}: usage");
            assert_eq!(paired_mat, portable_mat, "{set:?} key {idx}: matrix");
        }

        // Tail batch sizes (0, 1, 2, 3, 4, 5, 16, 17) and single-key eval_key.
        for sub in [0_usize, 1, 2, 3, 4, 5, 16, 17] {
            let mut sub_paired = vec![[Ext6::ZERO; 2]; sub];
            let mut sub_portable = vec![[Ext6::ZERO; 2]; sub];
            shared
                .eval_keys_batch_paired_sha3(token, &pk_refs[..sub], &mut sub_paired)
                .expect("sub paired");
            shared
                .eval_keys_batch_portable(&pk_refs[..sub], &mut sub_portable)
                .expect("sub portable");
            assert_eq!(sub_paired, sub_portable, "{set:?} sub={sub}");
        }
        assert_eq!(
            shared.eval_key(pk_refs[0]).expect("eval_key"),
            portable_out[0]
        );
        let bad: &[u8] = &[0_u8; 10];
        assert!(matches!(
            shared.eval_keys_batch_paired_sha3(token, &[bad], &mut [[Ext6::ZERO; 2]; 1]),
            Err(Error::InvalidLength { .. })
        ));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[test]
fn paired_sha3_mutation_control_detects_corrupted_lane() {
    let Some(token) = require_or_skip_sha3("paired_sha3_mutation_control_detects_corrupted_lane")
    else {
        return;
    };

    let mut lcg = Lcg(607);
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);
    let pk = lcg.pk_bytes();

    let mut portable_out = [[Ext6::ZERO; 2]; 1];
    shared
        .eval_keys_batch_portable(&[pk.as_slice()], &mut portable_out)
        .expect("portable eval");
    let portable_dz = portable_out[0][0];

    let run = |squeeze: &mut dyn FnMut(&mut dovetail_keccak::StatePair)| {
        let mut out = [[Ext6::ZERO; 2]; 1];
        neon::eval_keys_batch_paired_with_squeeze(
            &shared,
            params,
            &[pk.as_slice()],
            &mut out,
            squeeze,
        )
        .map(|()| out[0][0])
    };

    // Control 1: clean paired SHA3 matches portable d_z.
    let clean_dz = run(&mut |states| {
        token.permute_pair(states);
    })
    .expect("clean paired sha3");
    assert_eq!(clean_dz, portable_dz);

    // Control 2: flipping one bit in lane 0 of state 0 or state 1 of the
    // first permutation output causes d_z to diverge from portable.
    for corrupt_lane in [0_usize, 25_usize] {
        let mut flipped = false;
        let mutated = run(&mut |states| {
            token.permute_pair(states);
            if !flipped {
                states.0[corrupt_lane] ^= 1;
                flipped = true;
            }
        });
        assert!(
            !matches!(mutated, Ok(dz) if dz == portable_dz),
            "corrupting lane {corrupt_lane} must cause mismatch against portable d_z"
        );
    }

    // Control 3: corrupting the absorbed (col, row) byte lane before the
    // first permutation causes d_z to diverge from portable.
    let mut swapped = false;
    let mutated_coord = run(&mut |states| {
        if !swapped {
            states.0[4] ^= 0x0101;
            swapped = true;
        }
        token.permute_pair(states);
    });
    assert!(
        !matches!(mutated_coord, Ok(dz) if dz == portable_dz),
        "corrupting absorbed coordinates must cause mismatch against portable d_z"
    );
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[test]
#[allow(clippy::too_many_lines)]
fn neon_crafted_streams_match_byte_reference_and_usage_verdict() {
    use core::cmp::Ordering;
    use dovetail_keccak::StatePair;
    use dovetail_mldsa::primitives::expand_matrices_with_usage_on;
    use dovetail_mldsa::primitives::test_utils::append_ntt_block;
    use dovetail_mldsa::primitives::test_utils::poly;

    /// Build a 21-word SHAKE128 rate block whose first `valid` 3-byte
    /// candidates are deterministic values in `[0, Q)` (pinning exact
    /// accepted boundaries `0` and `Q - 1` both with and without bit 23)
    /// and whose remaining candidates are rejected (`>= Q`, including
    /// exact boundary `Q`).
    fn crafted_block(valid: usize, tag: u32) -> [u64; 21] {
        assert!(valid <= 56);
        let mut bytes = [0_u8; SHAKE128_RATE_BYTES];
        for idx in 0..56 {
            let val: u32 = match idx.cmp(&valid) {
                Ordering::Less => match idx {
                    0 => {
                        if tag & 1 == 0 {
                            0x80_0000
                        } else {
                            0
                        }
                    }
                    1 => (Q - 1) | if tag & 1 == 1 { 0x80_0000 } else { 0 },
                    2 => {
                        if tag & 1 == 1 {
                            0x80_0000
                        } else {
                            0
                        }
                    }
                    3 => (Q - 1) | if tag & 1 == 0 { 0x80_0000 } else { 0 },
                    _ => {
                        ((tag.wrapping_mul(1_009) + (idx as u32) * 31_337) % Q)
                            | if idx % 3 == 0 { 0x80_0000 } else { 0 }
                    }
                },
                Ordering::Equal => {
                    // Exact rejection boundary q (with and without bit 23).
                    Q | if tag & 1 == 1 { 0x80_0000 } else { 0 }
                }
                Ordering::Greater => {
                    // Maximum 23-bit candidate 2^23 - 1 >= Q.
                    0x7f_ffff
                }
            };
            let b = val.to_le_bytes();
            bytes[3 * idx] = b[0];
            bytes[3 * idx + 1] = b[1];
            bytes[3 * idx + 2] = b[2];
        }
        core::array::from_fn(|w| {
            u64::from_le_bytes(bytes[8 * w..8 * w + 8].try_into().expect("8 bytes"))
        })
    }

    fn words_to_bytes(words: &[u64; 21]) -> [u8; SHAKE128_RATE_BYTES] {
        let mut out = [0_u8; SHAKE128_RATE_BYTES];
        for (chunk, &w) in out.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            chunk.copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    // Scripted permutation for section 3:
    //   rho[0..2] = 16-bit mask of delayed entries (bit `entry`)
    //   rho[2]    = extra blocks per delayed entry (0 -> 5, 1 -> 6, 2 -> 7, 3 -> 8)
    fn scripted_permute_one(state: &mut [u64; 25]) {
        if state[24] == 0 {
            let col = (state[4] & 0xff) as usize;
            let row = ((state[4] >> 8) & 0xff) as usize;
            let entry = row * 4 + col;
            let delayed_mask = (state[0] & 0xffff) as u16;
            let extra_blocks = (state[0] >> 16) & 0xff;
            state[23] = if (delayed_mask >> entry) & 1 == 1 {
                extra_blocks
            } else {
                0
            };
            state[22] = entry as u64;
        }
        state[24] += 1;
        let step = state[24];
        let extra = state[23];
        let tag = ((state[22] as u32) << 8) | (step as u32);
        let valid = match extra {
            0 => 56,
            1 => 51, // 5 * 51 = 255 -> late rejection forces a 6th block
            2 => 42, // 6 * 42 = 252 -> forces a 7th block
            _ => 36, // 7 * 36 = 252 -> forces an 8th block (> 7)
        };
        let blk = crafted_block(valid, tag);
        state[..21].copy_from_slice(&blk);
    }

    struct CraftedBackend;
    impl Backend for CraftedBackend {
        type ParSize1600 = hybrid_array::typenum::U1;
        fn get_p1600<const ROUNDS: usize>() -> fn(&mut [u64; 25]) {
            scripted_permute_one
        }
    }

    // 1. Direct NEON vs byte-reference rejection parse on boundary counts.
    for valid in [0_usize, 1, 7, 8, 9, 27, 42, 51, 55, 56] {
        for init_filled in [0_usize, 248, 250, 255] {
            let words = crafted_block(valid, (valid * 13 + init_filled) as u32);
            let bytes = words_to_bytes(&words);
            let mut got = [-1_i32; RING_DEGREE];
            let mut want = poly([-1_i32; RING_DEGREE]);
            let got_n = neon::consume_shake128_block_neon(&words, &mut got, init_filled);
            let mut want_n = init_filled;
            append_ntt_block(&mut want, &mut want_n, &bytes);
            assert_eq!(got_n, want_n, "valid={valid} init={init_filled}");
            assert_eq!(got, *want.coeffs(), "valid={valid} init={init_filled}");
        }
    }

    // 2. Pair continuation cases: (5,5), (5,6), (6,5), (6,6), (7,5), (5,7),
    //    (7,6), (6,7), (>7, 5), (5, >7).
    //    56/block -> 5 blocks (5*56=280 >= 256)
    //    51/block -> 6 blocks (5*51=255 < 256, 6*51=306 >= 256)
    //    42/block -> 7 blocks (6*42=252 < 256, 7*42=294 >= 256)
    //    36/block -> 8 blocks (7*36=252 < 256 -> refused after 7)
    let cases: [(usize, usize, Option<[usize; 2]>); 10] = [
        (56, 56, Some([5, 5])),
        (56, 51, Some([5, 6])),
        (51, 56, Some([6, 5])),
        (51, 51, Some([6, 6])),
        (42, 56, Some([7, 5])),
        (56, 42, Some([5, 7])),
        (42, 51, Some([7, 6])),
        (51, 42, Some([6, 7])),
        (36, 56, None),
        (56, 36, None),
    ];
    for (v0, v1, expected_blocks) in cases {
        let mut states = StatePair([0_u64; 50]);
        let mut poly0 = [-1_i32; RING_DEGREE];
        let mut poly1 = [-1_i32; RING_DEGREE];
        let mut step = 0_u32;
        let mut history0 = Vec::new();
        let mut history1 = Vec::new();
        let res = neon::fill_pair_from_streams(
            &mut states,
            |st| {
                step += 1;
                let b0 = crafted_block(v0, step * 2);
                let b1 = crafted_block(v1, step * 2 + 1);
                st.0[..21].copy_from_slice(&b0);
                st.0[25..46].copy_from_slice(&b1);
                history0.push(words_to_bytes(&b0));
                history1.push(words_to_bytes(&b1));
            },
            &mut poly0,
            &mut poly1,
        );
        match expected_blocks {
            Some(want_blocks) => {
                assert_eq!(res, Ok(want_blocks), "pair ({v0}, {v1})");
                for (lane, (got, hist)) in [(&poly0, &history0), (&poly1, &history1)]
                    .into_iter()
                    .enumerate()
                {
                    let mut ref_poly = poly([-1_i32; RING_DEGREE]);
                    let mut filled = 0;
                    let mut used = 0;
                    for block in hist {
                        if filled == RING_DEGREE {
                            break;
                        }
                        used += 1;
                        append_ntt_block(&mut ref_poly, &mut filled, block);
                    }
                    assert_eq!(filled, RING_DEGREE);
                    assert_eq!(used, want_blocks[lane]);
                    assert_eq!(*got, *ref_poly.coeffs(), "pair ({v0}, {v1}) lane {lane}");
                }
            }
            None => {
                assert_eq!(res, Err(Error::MatrixCapacity), "pair ({v0}, {v1})");
            }
        }
    }

    // 3. Full matrix + MatrixUsage + fused dot equality against portable
    //    `expand_matrices_with_usage_on` under `scripted_permute_one`.
    let mut lcg = Lcg(707);
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);

    // Cases: (delayed_mask, extra_blocks, expect_ok)
    let matrix_cases: [(u16, u8, bool); 9] = [
        (0x0000, 0, true),  // all 16 entries at 5 blocks
        (0x0001, 1, true),  // entry 0 (even, pair 0 lane 0) at 6 blocks
        (0x0002, 1, true),  // entry 1 (odd, pair 0 lane 1) at 6 blocks
        (0x8000, 1, true),  // entry 15 (odd, pair 7 lane 1) at 6 blocks
        (0x0003, 1, false), // entries 0 and 1 at 6 blocks -> refused
        (0x8001, 1, false), // entries 0 and 15 at 6 blocks -> refused
        (0x0001, 2, false), // entry 0 at 7 blocks -> refused
        (0x8000, 2, false), // entry 15 at 7 blocks -> refused
        (0x0001, 3, false), // entry 0 at 8 blocks (> 7) -> refused
    ];
    for (delayed_mask, extra, expect_ok) in matrix_cases {
        let mut rho = [0_u8; 32];
        let mask_bytes = delayed_mask.to_le_bytes();
        rho[0] = mask_bytes[0];
        rho[1] = mask_bytes[1];
        rho[2] = extra;

        // Portable reference through expand_matrices_with_usage_on + dot_matrix_and_t1.
        let mut ref_mat = vec![[0_i32; RING_DEGREE]; params.k() * params.l()];
        let ref_usage = {
            let mut refs: Vec<&mut Coefficients> = ref_mat.iter_mut().collect();
            expand_matrices_with_usage_on::<CraftedBackend>(params, &[rho], &mut refs)
                .pop()
                .expect("one usage")
        };

        // Production NEON tile loop driven by the exact same per-state
        // scripted permutation (width 1 single-key and width 2 paired lanes).
        let mut pk = vec![0_u8; params.public_key_bytes()];
        pk[..32].copy_from_slice(&rho);
        let good_pk = vec![0_u8; params.public_key_bytes()];
        let squeeze_pair = |states: &mut StatePair| {
            let (first, second) = states.0.split_at_mut(25);
            let s0: &mut [u64; 25] = first.try_into().expect("25");
            let s1: &mut [u64; 25] = second.try_into().expect("25");
            scripted_permute_one(s0);
            scripted_permute_one(s1);
        };
        let mut single_out = [[Ext6::ZERO; 2]; 1];
        let single_res = neon::eval_keys_batch_paired_with_squeeze(
            &shared,
            params,
            &[pk.as_slice()],
            &mut single_out,
            squeeze_pair,
        );
        // The peer always finishes in five blocks. Each squeeze is thus
        // one block actually needed by the scripted key at this entry.
        let mut observed_blocks = vec![0_u8; params.k() * params.l()];
        let mut pair0_out = [[Ext6::ZERO; 2]; 2];
        let pair0_res = neon::eval_keys_batch_paired_with_squeeze(
            &shared,
            params,
            &[pk.as_slice(), good_pk.as_slice()],
            &mut pair0_out,
            |states| {
                squeeze_pair(states);
                let entry = states.0[22] as usize;
                observed_blocks[entry] += 1;
            },
        );
        let mut pair1_out = [[Ext6::ZERO; 2]; 2];
        let pair1_res = neon::eval_keys_batch_paired_with_squeeze(
            &shared,
            params,
            &[good_pk.as_slice(), pk.as_slice()],
            &mut pair1_out,
            squeeze_pair,
        );

        if expect_ok {
            let usage = ref_usage.expect("portable admits");
            assert_eq!(observed_blocks.as_slice(), usage.blocks());
            single_res.expect("production single admits");
            pair0_res.expect("production pair lane 0 admits");
            pair1_res.expect("production pair lane 1 admits");
            let zero_t1 = vec![0_u8; params.k() * 320];
            let want = shared.dot_matrix_and_t1_reference(&ref_mat, &zero_t1);
            assert_eq!(
                single_out[0], want,
                "single delayed={delayed_mask:#06x} extra={extra}"
            );
            assert_eq!(
                pair0_out[0], want,
                "pair0 delayed={delayed_mask:#06x} extra={extra}"
            );
            assert_eq!(
                pair1_out[1], want,
                "pair1 delayed={delayed_mask:#06x} extra={extra}"
            );
        } else {
            assert_eq!(
                ref_usage.unwrap_err(),
                Error::MatrixCapacity,
                "portable refuses mask={delayed_mask:#06x} extra={extra}"
            );
            assert_eq!(
                single_res.unwrap_err(),
                Error::MatrixCapacity,
                "production single refuses delayed={delayed_mask:#06x} extra={extra}"
            );
            assert_eq!(
                pair0_res.unwrap_err(),
                Error::MatrixCapacity,
                "production pair0 refuses delayed={delayed_mask:#06x} extra={extra}"
            );
            assert_eq!(
                pair1_res.unwrap_err(),
                Error::MatrixCapacity,
                "production pair1 refuses delayed={delayed_mask:#06x} extra={extra}"
            );
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[allow(clippy::too_many_lines)]
#[test]
fn new_expansion_kernels_match_present_on_10001_random_keys() {
    const TOTAL_KEYS: usize = 10_001;
    const CHUNK: usize = 97;

    let Some(_token) = dovetail_keccak::Sha3Token::detect() else {
        assert!(
            std::env::var_os("DOVETAIL_REQUIRE_AARCH64_SHA3").is_none(),
            "DOVETAIL_REQUIRE_AARCH64_SHA3 is set but CPU lacks sha3"
        );
        return;
    };

    let cells = SET.params().k() * SET.params().l();
    let mut lcg = Lcg(0x9e37_79b9_7f4a_7c15);

    let mut rhos: Vec<[u8; 32]> = Vec::with_capacity(TOTAL_KEYS);
    for _ in 0..TOTAL_KEYS {
        rhos.push(core::array::from_fn(|_| lcg.word() as u8));
    }

    // Process in prime-sized chunks (including final remainder) so remainder
    // handling for pairs and triples is exercised across all 10,001 keys
    // without allocating 160 MiB of matrices at once.
    let mut present_buf = vec![[-1_i32; RING_DEGREE]; CHUNK * cells];
    let mut inreg_buf = vec![[-1_i32; RING_DEGREE]; CHUNK * cells];

    for chunk in rhos.chunks(CHUNK) {
        let len = chunk.len() * cells;
        present_buf[..len].fill([-1_i32; RING_DEGREE]);
        inreg_buf[..len].fill([-1_i32; RING_DEGREE]);

        assert!(try_expand_matrices_with_kernel(
            ExpansionKernel::PresentPairedSha3,
            SET,
            chunk,
            &mut present_buf[..len],
        )
        .expect("present kernel"));
        assert!(try_expand_matrices_with_kernel(
            ExpansionKernel::PairedSha3InReg,
            SET,
            chunk,
            &mut inreg_buf[..len],
        )
        .expect("inreg kernel"));

        assert_eq!(inreg_buf[..len], present_buf[..len], "inreg vs present");
    }

    // Also verify streamed per-key dot equality across odd, pair, triple,
    // and multi-tile counts for all three parameter sets.
    for (set, counts) in [
        (
            ParameterSet::MlDsa44,
            &[0_usize, 1, 2, 3, 4, 5, 15, 16, 17, 31, 33, 129][..],
        ),
        (ParameterSet::MlDsa65, &[0, 1, 2, 3, 7, 17][..]),
        (ParameterSet::MlDsa87, &[0, 1, 2, 3, 7, 17][..]),
    ] {
        let params = set.params();
        let lambda = lcg.elements(params.k() * RING_DEGREE);
        let low = lcg.elements(params.l() * RING_DEGREE);
        let shared = SharedVectors::new(set, &lambda, &low);
        let max_n = counts.iter().copied().max().unwrap_or(0);
        let pks: Vec<Vec<u8>> = (0..max_n)
            .map(|_| {
                (0..params.public_key_bytes())
                    .map(|_| lcg.word() as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = pks.iter().map(Vec::as_slice).collect();

        for &n in counts {
            let mut out_present = vec![[Ext6::ZERO; 2]; n];
            let mut out_inreg = vec![[Ext6::ZERO; 2]; n];
            let mut out_portable = vec![[Ext6::ZERO; 2]; n];

            assert!(shared
                .eval_keys_batch_with_kernel(
                    ExpansionKernel::PresentPairedSha3,
                    &refs[..n],
                    &mut out_present,
                )
                .expect("present dot"));
            assert!(shared
                .eval_keys_batch_with_kernel(
                    ExpansionKernel::PairedSha3InReg,
                    &refs[..n],
                    &mut out_inreg,
                )
                .expect("inreg dot"));
            shared
                .eval_keys_batch_portable(&refs[..n], &mut out_portable)
                .expect("portable dot");

            assert_eq!(out_inreg, out_present, "{set:?} n={n}: inreg vs present");
            assert_eq!(out_inreg, out_portable, "{set:?} n={n}: inreg vs portable");
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[allow(clippy::too_many_lines)]
#[test]
fn interleaved_kernels_reject_at_every_block_position_and_handle_fifth_block_tails() {
    use dovetail_mldsa::primitives::test_utils::append_ntt_block;
    use dovetail_mldsa::primitives::test_utils::poly;

    fn block_with_rejects(reject_positions: &[usize], tag: u32) -> [u64; 21] {
        let mut bytes = [0_u8; SHAKE128_RATE_BYTES];
        for pos in 0..56 {
            let val = if reject_positions.contains(&pos) {
                match pos % 3 {
                    0 => Q,
                    1 => Q | 0x80_0000,
                    _ => 0x7f_ffff,
                }
            } else {
                let v = (tag.wrapping_mul(1_009) + (pos as u32) * 4_999) % Q;
                v | if pos % 2 == 0 { 0x80_0000 } else { 0 }
            };
            let b = val.to_le_bytes();
            bytes[3 * pos] = b[0];
            bytes[3 * pos + 1] = b[1];
            bytes[3 * pos + 2] = b[2];
        }
        core::array::from_fn(|w| {
            u64::from_le_bytes(bytes[8 * w..8 * w + 8].try_into().expect("8 bytes"))
        })
    }

    fn interleave_rate(w0: &[u64; 21], w1: &[u64; 21]) -> [u64; 42] {
        let mut out = [0_u64; 42];
        for i in 0..21 {
            out[2 * i] = w0[i];
            out[2 * i + 1] = w1[i];
        }
        out
    }

    fn words_to_bytes(words: &[u64; 21]) -> [u8; SHAKE128_RATE_BYTES] {
        let mut out = [0_u8; SHAKE128_RATE_BYTES];
        for (chunk, &w) in out.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            chunk.copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    let mut lcg = Lcg(808);
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);
    let planes = shared.phi_entry(0);

    // Reject at EVERY single candidate position 0..56, for both lanes, across
    // full blocks and every fifth-block tail alignment 248..=255.
    for pos in 0..56_usize {
        let b0 = block_with_rejects(&[pos], pos as u32 + 1);
        let b1 = block_with_rejects(&[55 - pos], pos as u32 + 100);
        let rate_pair = interleave_rate(&b0, &b1);

        for init_f in [0_usize, 224, 248, 249, 250, 251, 252, 253, 254, 255] {
            let mut got0 = [-1_i32; RING_DEGREE];
            let mut got1 = [-1_i32; RING_DEGREE];
            let f0 =
                neon::consume_interleaved_lane_to_poly_neon::<0>(&rate_pair, &mut got0, init_f);
            let f1 =
                neon::consume_interleaved_lane_to_poly_neon::<1>(&rate_pair, &mut got1, init_f);

            let mut want0 = poly([-1_i32; RING_DEGREE]);
            let mut want1 = poly([-1_i32; RING_DEGREE]);
            let mut wf0 = init_f;
            let mut wf1 = init_f;
            append_ntt_block(&mut want0, &mut wf0, &words_to_bytes(&b0));
            append_ntt_block(&mut want1, &mut wf1, &words_to_bytes(&b1));
            assert_eq!(f0, wf0, "poly lane0 pos={pos} init={init_f}");
            assert_eq!(f1, wf1, "poly lane1 pos={pos} init={init_f}");
            assert_eq!(
                got0,
                *want0.coeffs(),
                "poly lane0 coeffs pos={pos} init={init_f}"
            );
            assert_eq!(
                got1,
                *want1.coeffs(),
                "poly lane1 coeffs pos={pos} init={init_f}"
            );

            // Verify interleaved pair dot matches sequential pair dot bit-for-bit.
            let mut sums_i0 = [0_u64; DEGREE];
            let mut sums_i1 = [0_u64; DEGREE];
            let mut sums_s0 = [0_u64; DEGREE];
            let mut sums_s1 = [0_u64; DEGREE];
            let mut fi = [init_f, init_f];
            let mut fs = [init_f, init_f];
            neon::consume_and_dot_pair_interleaved_neon(
                &rate_pair,
                planes,
                &mut sums_i0,
                &mut sums_i1,
                &mut fi,
            );
            neon::consume_and_dot_pair_same_entry_neon(
                &b0,
                &b1,
                planes,
                &mut sums_s0,
                &mut sums_s1,
                &mut fs,
            );
            assert_eq!(fi, fs, "dot aligned pos={pos} init={init_f}");
            assert_eq!(
                sums_i0, sums_s0,
                "dot aligned lane0 pos={pos} init={init_f}"
            );
            assert_eq!(
                sums_i1, sums_s1,
                "dot aligned lane1 pos={pos} init={init_f}"
            );

            // Also test misaligned streams (f0 != f1).
            let alt_f = (init_f + 3).min(RING_DEGREE);
            let mut sums_m0 = [0_u64; DEGREE];
            let mut sums_m1 = [0_u64; DEGREE];
            let mut sums_r0 = [0_u64; DEGREE];
            let mut sums_r1 = [0_u64; DEGREE];
            let mut fm = [init_f, alt_f];
            let mut fr = [init_f, alt_f];
            neon::consume_and_dot_pair_interleaved_neon(
                &rate_pair,
                planes,
                &mut sums_m0,
                &mut sums_m1,
                &mut fm,
            );
            neon::consume_and_dot_pair_same_entry_neon(
                &b0,
                &b1,
                planes,
                &mut sums_r0,
                &mut sums_r1,
                &mut fr,
            );
            assert_eq!(fm, fr, "dot misaligned pos={pos} init={init_f}");
            assert_eq!(
                sums_m0, sums_r0,
                "dot misaligned lane0 pos={pos} init={init_f}"
            );
            assert_eq!(
                sums_m1, sums_r1,
                "dot misaligned lane1 pos={pos} init={init_f}"
            );
        }
    }

    // Also test a crafted seed pair whose real SHAKE128 stream hits all 56
    // candidate rejection positions across a deterministic scan (verifying
    // real SHAKE128 blocks hit every position and force block-5 tails).
    if let Some(_token) = dovetail_keccak::Sha3Token::detect() {
        let mut seen_pos = [false; 56];
        let mut seen_b5_rem = [false; 4];
        let mut hit_rhos: Vec<[u8; 32]> = Vec::new();
        let mut scan = Lcg(0xdead_beef_cafe_1234);
        let mut attempts = 0_usize;
        while (!seen_pos.iter().all(|&x| x) || !seen_b5_rem.iter().all(|&x| x)) && attempts < 8_000
        {
            let rho: [u8; 32] = core::array::from_fn(|_| scan.word() as u8);
            let mut interesting = false;
            for entry in 0..16 {
                let (row, col) = (entry / 4, entry % 4);
                let mut xof =
                    dovetail_mldsa::primitives::test_utils::shake128(&rho, &[col as u8, row as u8]);
                let mut filled = 0_usize;
                for blk in 0..5 {
                    let mut block = [0_u8; SHAKE128_RATE_BYTES];
                    xof.read(&mut block);
                    if blk == 4 {
                        let rej = 224_usize.saturating_sub(filled);
                        if rej < seen_b5_rem.len() && !seen_b5_rem[rej] {
                            seen_b5_rem[rej] = true;
                            interesting = true;
                        }
                    }
                    for (p, chunk) in block.as_chunks::<3>().0.iter().enumerate() {
                        if filled == RING_DEGREE {
                            break;
                        }
                        let val = u32::from_le_bytes([chunk[0], chunk[1], chunk[2] & 0x7f, 0]);
                        if val >= Q {
                            if !seen_pos[p] {
                                seen_pos[p] = true;
                                interesting = true;
                            }
                        } else {
                            filled += 1;
                        }
                    }
                }
            }
            if interesting {
                hit_rhos.push(rho);
            }
            attempts += 1;
        }
        assert!(
            seen_pos.iter().all(|&x| x),
            "expected real SHAKE128 rejections at all 56 block positions"
        );
        assert!(
            seen_b5_rem.iter().all(|&x| x),
            "expected real SHAKE128 block-5 rejection counts 0..=3"
        );
        let cells = params.k() * params.l();
        let len = hit_rhos.len() * cells;
        let mut ref_mat = vec![[-1_i32; RING_DEGREE]; len];
        let mut inreg_mat = vec![[-1_i32; RING_DEGREE]; len];
        assert!(try_expand_matrices_with_kernel(
            ExpansionKernel::PresentPairedSha3,
            SET,
            &hit_rhos,
            &mut ref_mat,
        )
        .expect("present"));
        assert!(try_expand_matrices_with_kernel(
            ExpansionKernel::PairedSha3InReg,
            SET,
            &hit_rhos,
            &mut inreg_mat,
        )
        .expect("inreg"));
        assert_eq!(inreg_mat, ref_mat, "crafted position-coverage seeds: inreg");
    }
}
