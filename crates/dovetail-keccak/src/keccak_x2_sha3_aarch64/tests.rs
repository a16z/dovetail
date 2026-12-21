use super::*;

fn keccak_f1600_spec(a: &mut [u64; 25]) {
    const RHO: [u32; 25] = [
        0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56,
        14,
    ];
    for rc in ROUND_CONSTANTS {
        let mut c = [0_u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                a[x + 5 * y] ^= d;
            }
        }
        let mut b = [0_u64; 25];
        for x in 0..5 {
            for y in 0..5 {
                b[y + 5 * ((2 * x + 3 * y) % 5)] = a[x + 5 * y].rotate_left(RHO[x + 5 * y]);
            }
        }
        for y in 0..5 {
            for x in 0..5 {
                a[x + 5 * y] = b[x + 5 * y] ^ (!b[(x + 1) % 5 + 5 * y] & b[(x + 2) % 5 + 5 * y]);
            }
        }
        a[0] ^= rc;
    }
}

fn require_or_skip_sha3(test_name: &str) -> Option<Sha3Token> {
    let token = Sha3Token::detect();
    if token.is_some() {
        assert!(
            std::env::var_os("DOVETAIL_REQUIRE_NO_SHA3").is_none(),
            "DOVETAIL_REQUIRE_NO_SHA3 is set but CPU advertises sha3"
        );
    } else {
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

#[test]
fn sha3_x2_zero_state_matches_known_answer() {
    let mut spec = [0_u64; 25];
    keccak_f1600_spec(&mut spec);
    assert_eq!(spec[0], 0xf125_8f79_40e1_dde7);
    assert_eq!(spec[24], 0xeaf1_ff7b_5cec_a249);

    let Some(token) = require_or_skip_sha3("sha3_x2_zero_state_matches_known_answer") else {
        return;
    };
    let mut states = StatePair([0_u64; 50]);
    token.permute_pair(&mut states);
    assert_eq!(states.0[..25], spec);
    assert_eq!(states.0[25..], spec);
}

#[test]
fn sha3_x2_two_independent_states_match_spec_over_repeated_calls() {
    let Some(token) =
        require_or_skip_sha3("sha3_x2_two_independent_states_match_spec_over_repeated_calls")
    else {
        return;
    };
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut states = StatePair(core::array::from_fn(|_| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    }));
    let mut first: [u64; 25] = states.0[..25].try_into().expect("25 lanes");
    let mut second: [u64; 25] = states.0[25..].try_into().expect("25 lanes");
    assert_ne!(first, second);
    for _ in 0..10 {
        token.permute_pair(&mut states);
        keccak_f1600_spec(&mut first);
        keccak_f1600_spec(&mut second);
        assert_eq!(states.0[..25], first);
        assert_eq!(states.0[25..], second);
    }
}

#[test]
fn sha3_x2_mutation_control_detects_corrupted_round_constant_and_lane() {
    let Some(token) =
        require_or_skip_sha3("sha3_x2_mutation_control_detects_corrupted_round_constant_and_lane")
    else {
        return;
    };

    let mut rng = 0x243f_6a88_85a3_08d3_u64;
    let init = StatePair(core::array::from_fn(|_| {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    }));
    let mut spec0: [u64; 25] = init.0[..25].try_into().expect("25 lanes");
    let mut spec1: [u64; 25] = init.0[25..].try_into().expect("25 lanes");
    keccak_f1600_spec(&mut spec0);
    keccak_f1600_spec(&mut spec1);

    // Control 1: clean permutation matches both spec states.
    let mut clean = init;
    token.permute_pair(&mut clean);
    assert_eq!(clean.0[..25], spec0);
    assert_eq!(clean.0[25..], spec1);

    // Control 2: flipping one bit in one round constant causes both states
    // of the assembly permutation to diverge from the specification.
    let mut bad_rc = ROUND_CONSTANTS;
    bad_rc[11] ^= 1;
    let mut mutated_rc = init;
    // SAFETY: `token` was obtained from `Sha3Token::detect()`, proving
    // `sha3` and baseline `neon` support; both pointers refer to live
    // arrays of the exact required lengths.
    unsafe {
        keccak_f1600_x2_sha3(&raw mut mutated_rc.0, &raw const bad_rc);
    }
    assert_ne!(
        mutated_rc.0[..25],
        spec0,
        "corrupted round constant must cause state 0 mismatch"
    );
    assert_ne!(
        mutated_rc.0[25..],
        spec1,
        "corrupted round constant must cause state 1 mismatch"
    );

    // Control 3: flipping one bit in one output lane of either state is
    // caught by the equivalence check.
    let mut bad_lane0 = clean;
    bad_lane0.0[0] ^= 1;
    assert_ne!(bad_lane0.0[..25], spec0);
    assert_eq!(bad_lane0.0[25..], spec1);

    let mut bad_lane1 = clean;
    bad_lane1.0[25] ^= 1;
    assert_eq!(bad_lane1.0[..25], spec0);
    assert_ne!(bad_lane1.0[25..], spec1);
}

fn pad_block(tail: &[u8]) -> [u8; crate::SHAKE256_RATE_BYTES] {
    let mut blk = [0_u8; crate::SHAKE256_RATE_BYTES];
    blk[..tail.len()].copy_from_slice(tail);
    blk[tail.len()] = crate::SHAKE_SUFFIX;
    blk[crate::SHAKE256_RATE_BYTES - 1] |= 0x80;
    blk
}

#[test]
fn sha3_x2_fused_shake256_matches_portable_across_block_counts_and_unaligned_inputs() {
    let Some(token) = require_or_skip_sha3(
        "sha3_x2_fused_shake256_matches_portable_across_block_counts_and_unaligned_inputs",
    ) else {
        return;
    };

    let mut rng = 0x517c_c1b7_2722_0a95_u64;
    let mut next_byte = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng.to_le_bytes()[0]
    };

    // Cover 0, 1, 2, 9 full blocks, boundary remainders (0, 1, 135), and
    // unaligned slice offsets (1 and 3 bytes into backing vectors).
    for (len0, len1, align_off) in [
        (0_usize, 0_usize, 0_usize),
        (1, 135, 0),
        (66, 135, 1),
        (136, 136, 0),
        (136, 137, 1),
        (136, 271, 3),
        (146, 200, 1),
        (272, 272, 2),
        (1312, 1312, 0),
        (1312, 1312, 3),
        (1952, 1952, 1),
        (2592, 2592, 5),
    ] {
        let full_blocks = len0 / crate::SHAKE256_RATE_BYTES;
        assert_eq!(full_blocks, len1 / crate::SHAKE256_RATE_BYTES);
        let full_bytes = full_blocks * crate::SHAKE256_RATE_BYTES;

        let mut buf0 = vec![0xaa_u8; align_off + len0];
        let mut buf1 = vec![0x55_u8; align_off + len1];
        for b in &mut buf0[align_off..] {
            *b = next_byte();
        }
        for b in &mut buf1[align_off..] {
            *b = next_byte();
        }
        let m0 = &buf0[align_off..];
        let m1 = &buf1[align_off..];
        let last0 = pad_block(&m0[full_bytes..]);
        let last1 = pad_block(&m1[full_bytes..]);

        let mut out0 = [0_u8; crate::SHAKE256_OUTPUT_64_BYTES];
        let mut out1 = [0_u8; crate::SHAKE256_OUTPUT_64_BYTES];
        token.shake256_pair_blocks_64(
            (&m0[..full_bytes], &m1[..full_bytes]),
            (&last0, &last1),
            &mut out0,
            &mut out1,
        );

        let expected = crate::shake256_64_batch(&[m0, m1]);
        assert_eq!(out0, expected[0], "stream 0 len0={len0} off={align_off}");
        assert_eq!(out1, expected[1], "stream 1 len1={len1} off={align_off}");
    }
}

#[test]
fn sha3_x2_fused_shake256_mutation_control_detects_corrupted_rc_and_input() {
    let Some(token) = require_or_skip_sha3(
        "sha3_x2_fused_shake256_mutation_control_detects_corrupted_rc_and_input",
    ) else {
        return;
    };

    let m0: Vec<u8> = (0..1312_usize)
        .map(|i| (i.wrapping_mul(17) ^ 0x33).to_le_bytes()[0])
        .collect();
    let m1: Vec<u8> = (0..1312_usize)
        .map(|i| (i.wrapping_mul(43) ^ 0xcc).to_le_bytes()[0])
        .collect();
    let full_bytes = (1312 / crate::SHAKE256_RATE_BYTES) * crate::SHAKE256_RATE_BYTES;
    let last0 = pad_block(&m0[full_bytes..]);
    let last1 = pad_block(&m1[full_bytes..]);
    let want = crate::shake256_64_batch(&[m0.as_slice(), m1.as_slice()]);

    // Control 1: clean fused call matches portable SHAKE256.
    let mut clean0 = [0_u8; 64];
    let mut clean1 = [0_u8; 64];
    token.shake256_pair_blocks_64(
        (&m0[..full_bytes], &m1[..full_bytes]),
        (&last0, &last1),
        &mut clean0,
        &mut clean1,
    );
    assert_eq!(clean0, want[0]);
    assert_eq!(clean1, want[1]);

    // Control 2: corrupted round constant causes both outputs to diverge.
    let mut bad_rc = ROUND_CONSTANTS;
    bad_rc[17] ^= 1;
    let mut rc0 = [0_u8; 64];
    let mut rc1 = [0_u8; 64];
    // SAFETY: `token` proves `sha3` and baseline `neon`; all pointers match
    // exact required sizes.
    unsafe {
        shake256_x2_absorb_blocks_squeeze64_sha3(
            m0.as_ptr(),
            m1.as_ptr(),
            full_bytes / crate::SHAKE256_RATE_BYTES,
            &raw const last0,
            &raw const last1,
            &raw mut rc0,
            &raw mut rc1,
            &raw const bad_rc,
        );
    }
    assert_ne!(rc0, want[0], "corrupted round constant must alter stream 0");
    assert_ne!(rc1, want[1], "corrupted round constant must alter stream 1");

    // Control 3: flipping one byte in stream 0 alters only stream 0.
    let mut flipped0 = m0.clone();
    flipped0[400] ^= 1;
    let mut fl0 = [0_u8; 64];
    let mut fl1 = [0_u8; 64];
    token.shake256_pair_blocks_64(
        (&flipped0[..full_bytes], &m1[..full_bytes]),
        (&last0, &last1),
        &mut fl0,
        &mut fl1,
    );
    assert_ne!(fl0, want[0], "flipped stream 0 byte must alter stream 0");
    assert_eq!(
        fl1, want[1],
        "flipped stream 0 byte must not alter stream 1"
    );
}

#[test]
fn sha3_x2_interleaved_and_absorb34_match_spec() {
    let Some(token) = require_or_skip_sha3("sha3_x2_interleaved_and_absorb34_match_spec") else {
        return;
    };
    let mut rng = 0x1234_5678_9abc_def0_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for _ in 0..32 {
        let seed0: [u64; 4] = core::array::from_fn(|_| next());
        let seed1: [u64; 4] = core::array::from_fn(|_| next());
        let suffix0 = (next() & 0xffff) | (0x1f_u64 << 16);
        let suffix1 = (next() & 0xffff) | (0x1f_u64 << 16);

        let mut ref0 = [0_u64; 25];
        let mut ref1 = [0_u64; 25];
        ref0[..4].copy_from_slice(&seed0);
        ref0[4] = suffix0;
        ref0[20] = 1_u64 << 63;
        ref1[..4].copy_from_slice(&seed1);
        ref1[4] = suffix1;
        ref1[20] = 1_u64 << 63;

        let mut st = InterleavedStatePair([0x5a5a_5a5a_5a5a_5a5a_u64; 50]);
        token.absorb_and_permute_pair_interleaved(&mut st, &seed0, &seed1, suffix0, suffix1);
        keccak_f1600_spec(&mut ref0);
        keccak_f1600_spec(&mut ref1);
        for lane in 0..25 {
            assert_eq!(st.0[2 * lane], ref0[lane], "absorb lane {lane} state 0");
            assert_eq!(st.0[2 * lane + 1], ref1[lane], "absorb lane {lane} state 1");
        }

        for step in 1..6 {
            token.permute_pair_interleaved(&mut st);
            keccak_f1600_spec(&mut ref0);
            keccak_f1600_spec(&mut ref1);
            for lane in 0..25 {
                assert_eq!(
                    st.0[2 * lane],
                    ref0[lane],
                    "step {step} lane {lane} state 0"
                );
                assert_eq!(
                    st.0[2 * lane + 1],
                    ref1[lane],
                    "step {step} lane {lane} state 1"
                );
            }
        }
    }
}

#[test]
fn sha3_x2_expand_5blocks_inreg_matches_spec_rej_ntt() {
    const Q: u32 = 8_380_417;
    let Some(token) = require_or_skip_sha3("sha3_x2_expand_5blocks_inreg_matches_spec_rej_ntt")
    else {
        return;
    };
    let mut rng = 0xfeed_face_cafe_babe_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for _ in 0..64 {
        let seed0: [u64; 4] = core::array::from_fn(|_| next());
        let seed1: [u64; 4] = core::array::from_fn(|_| next());
        let suffix0 = (next() & 0xffff) | (0x1f_u64 << 16);
        let suffix1 = (next() & 0xffff) | (0x1f_u64 << 16);

        let ref_expand = |seed: &[u64; 4], suffix: u64| -> ([i32; 256], usize) {
            let mut st = [0_u64; 25];
            st[..4].copy_from_slice(seed);
            st[4] = suffix;
            st[20] = 1_u64 << 63;
            let mut poly = [0_i32; 256];
            let mut filled = 0_usize;
            for _ in 0..5 {
                keccak_f1600_spec(&mut st);
                let mut bytes = [0_u8; 168];
                for w in 0..21 {
                    bytes[8 * w..8 * w + 8].copy_from_slice(&st[w].to_le_bytes());
                }
                for chunk in bytes.as_chunks::<3>().0 {
                    if filled == 256 {
                        break;
                    }
                    let val = u32::from_le_bytes([chunk[0], chunk[1], chunk[2] & 0x7f, 0]);
                    if val < Q {
                        poly[filled] = val.cast_signed();
                        filled += 1;
                    }
                }
            }
            (poly, filled)
        };

        let (want0, wf0) = ref_expand(&seed0, suffix0);
        let (want1, wf1) = ref_expand(&seed1, suffix1);
        let mut got0 = [-1_i32; 256];
        let mut got1 = [-1_i32; 256];
        let mut overflow = InterleavedStatePair([0_u64; 50]);
        let [f0, f1] = token.expand_pair_5blocks_inreg(
            [&seed0, &seed1],
            [suffix0, suffix1],
            &mut got0,
            &mut got1,
            &mut overflow,
        );
        assert_eq!([f0, f1], [wf0, wf1]);
        assert_eq!(got0[..f0], want0[..f0]);
        assert_eq!(got1[..f1], want1[..f1]);
    }
}

mod fused_overflow;

#[test]
#[allow(clippy::too_many_lines)]
fn sha3_x2_expand_5blocks_dot_prev_matches_inreg_and_scalar_dot() {
    const Q: u32 = 8_380_417;
    let Some(token) =
        require_or_skip_sha3("sha3_x2_expand_5blocks_dot_prev_matches_inreg_and_scalar_dot")
    else {
        return;
    };

    let ref_dot_476 =
        |polys: &[[i32; 256]; 2], weights: &[[[u32; 6]; 256]; 2], init: [u64; 6]| -> [u64; 6] {
            let mut acc = init;
            for idx in 0..Sha3Token::PIPELINED_DOT_COEFFS {
                let lane = idx / 256;
                let slot = idx % 256;
                let c = u64::from(polys[lane][slot].cast_unsigned());
                for (a, &w) in acc.iter_mut().zip(&weights[lane][slot]) {
                    *a += c * u64::from(w);
                }
            }
            acc
        };

    let mut rng = 0x71ab_cdef_0123_4567_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // 1. Random inputs (16 pairs).
    for case in 0..16_u64 {
        let seed0 = core::array::from_fn(|_| next());
        let seed1 = core::array::from_fn(|_| next());
        let suffix0 = (case & 3) | (((case >> 2) & 3) << 8) | (0x1f << 16);
        let suffix1 = ((case + 1) & 3) | (((case >> 2) & 3) << 8) | (0x1f << 16);
        let prev_polys: [[i32; 256]; 2] = core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                u32::try_from(next() % u64::from(Q))
                    .expect("residue fits u32")
                    .cast_signed()
            })
        });
        let prev_weights: [[[u32; 6]; 256]; 2] = core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                core::array::from_fn(|_| {
                    u32::try_from(next() % u64::from(Q)).expect("residue fits u32")
                })
            })
        });
        let init_sums: [u64; 6] = core::array::from_fn(|_| next() & 0x000f_ffff_ffff_ffff);

        let mut ref0 = [-1_i32; 256];
        let mut ref1 = [-1_i32; 256];
        let mut ref_ov = InterleavedStatePair([0_u64; 50]);
        let ref_f = token.expand_pair_5blocks_inreg(
            [&seed0, &seed1],
            [suffix0, suffix1],
            &mut ref0,
            &mut ref1,
            &mut ref_ov,
        );

        let mut got0 = [-1_i32; 256];
        let mut got1 = [-1_i32; 256];
        let mut got_ov = InterleavedStatePair([0_u64; 50]);
        let mut got_sums = init_sums;
        let got_f = token.expand_pair_5blocks_and_dot_prev_inreg(
            [&seed0, &seed1],
            [suffix0, suffix1],
            &mut got0,
            &mut got1,
            &mut got_ov,
            &prev_polys,
            &prev_weights,
            &mut got_sums,
        );

        assert_eq!(got_f, ref_f);
        assert_eq!(got0[..got_f[0]], ref0[..ref_f[0]]);
        assert_eq!(got1[..got_f[1]], ref1[..ref_f[1]]);
        assert_eq!(got_sums, ref_dot_476(&prev_polys, &prev_weights, init_sums));
    }

    // 2. Boundary cases: zeros, (Q - 1)^2, ML-DSA-87 max running sum,
    //    exact 476-element boundary (index 475 included, 476..512 ignored).
    let seed0 = [1, 2, 3, 4];
    let seed1 = [5, 6, 7, 8];
    let mut out0 = [0_i32; 256];
    let mut out1 = [0_i32; 256];
    let mut ov = InterleavedStatePair([0_u64; 50]);

    let zero_polys = [[0_i32; 256]; 2];
    let max_polys = [[(Q - 1).cast_signed(); 256]; 2];
    let max_weights = [[[Q - 1; 6]; 256]; 2];

    let mut sums_zero = [0_u64; 6];
    let _ = token.expand_pair_5blocks_and_dot_prev_inreg(
        [&seed0, &seed1],
        [0x1f_0000, 0x1f_0001],
        &mut out0,
        &mut out1,
        &mut ov,
        &zero_polys,
        &max_weights,
        &mut sums_zero,
    );
    assert_eq!(sums_zero, [0_u64; 6]);

    let prior_terms = 56_u64 * 256 - 476;
    let max_term = u64::from(Q - 1) * u64::from(Q - 1);
    let mut sums_max = [prior_terms * max_term; 6];
    let _ = token.expand_pair_5blocks_and_dot_prev_inreg(
        [&seed0, &seed1],
        [0x1f_0000, 0x1f_0001],
        &mut out0,
        &mut out1,
        &mut ov,
        &max_polys,
        &max_weights,
        &mut sums_max,
    );
    assert_eq!(sums_max, [56_u64 * 256 * max_term; 6]);

    // Canary test: indices 476..512 (poly1[220..256]) must NOT be added,
    // while index 475 (poly1[219]) MUST be added (mutation control).
    let mut canary_polys = [[0_i32; 256]; 2];
    canary_polys[1][220..].fill((Q - 1).cast_signed());
    let mut canary_sums = [0_u64; 6];
    let _ = token.expand_pair_5blocks_and_dot_prev_inreg(
        [&seed0, &seed1],
        [0x1f_0000, 0x1f_0001],
        &mut out0,
        &mut out1,
        &mut ov,
        &canary_polys,
        &max_weights,
        &mut canary_sums,
    );
    assert_eq!(
        canary_sums, [0_u64; 6],
        "indices 476..512 must not be touched by the 119-round kernel"
    );

    canary_polys[1][219] = 1;
    let mut mut_weights = [[[0_u32; 6]; 256]; 2];
    mut_weights[1][219][5] = 1;
    let mut mut_sums = [0_u64; 6];
    let _ = token.expand_pair_5blocks_and_dot_prev_inreg(
        [&seed0, &seed1],
        [0x1f_0000, 0x1f_0001],
        &mut out0,
        &mut out1,
        &mut ov,
        &canary_polys,
        &mut_weights,
        &mut mut_sums,
    );
    assert_ne!(mut_sums, [0_u64; 6]);
    assert_eq!(mut_sums, [0, 0, 0, 0, 0, 1]);
}

#[test]
#[allow(clippy::too_many_lines)]
fn sha3_x2_expand_5blocks_dot_prev_and_t1_matches_inreg_and_scalar_dot() {
    const Q: u32 = 8_380_417;
    let Some(token) =
        require_or_skip_sha3("sha3_x2_expand_5blocks_dot_prev_and_t1_matches_inreg_and_scalar_dot")
    else {
        return;
    };

    let ref_dot_512 =
        |polys: &[[i32; 256]; 2], weights: &[[[u32; 6]; 256]; 2], init: [u64; 6]| -> [u64; 6] {
            let mut acc = init;
            for lane in 0..2 {
                for slot in 0..256 {
                    let c = u64::from(polys[lane][slot].cast_unsigned());
                    for (a, &w) in acc.iter_mut().zip(&weights[lane][slot]) {
                        *a += c * u64::from(w);
                    }
                }
            }
            acc
        };

    let ref_dot_t1_128 =
        |packed: &[u8; 160], weights: &[[u32; 6]; 128], init: [u64; 6]| -> [u64; 6] {
            let mut acc = init;
            for (grp, chunk) in packed.as_chunks::<5>().0.iter().enumerate() {
                let g =
                    u64::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], 0, 0, 0]);
                for sub in 0..4 {
                    let c = (g >> (10 * sub)) & 0x3ff;
                    for (a, &w) in acc.iter_mut().zip(&weights[4 * grp + sub]) {
                        *a += c * u64::from(w);
                    }
                }
            }
            acc
        };

    let mut rng = 0x241a_bcde_f012_3456_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // 1. Random inputs (16 pairs).
    for case in 0..16_u64 {
        let seed0 = core::array::from_fn(|_| next());
        let seed1 = core::array::from_fn(|_| next());
        let suffix0 = (case & 3) | (((case >> 2) & 3) << 8) | (0x1f << 16);
        let suffix1 = ((case + 1) & 3) | (((case >> 2) & 3) << 8) | (0x1f << 16);
        let prev_polys: [[i32; 256]; 2] = core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                u32::try_from(next() % u64::from(Q))
                    .expect("residue fits u32")
                    .cast_signed()
            })
        });
        let prev_weights: [[[u32; 6]; 256]; 2] = core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                core::array::from_fn(|_| {
                    u32::try_from(next() % u64::from(Q)).expect("residue fits u32")
                })
            })
        });
        let t1_packed: [u8; 160] = core::array::from_fn(|_| next().to_le_bytes()[0]);
        let t1_weights: [[u32; 6]; 128] = core::array::from_fn(|_| {
            core::array::from_fn(|_| {
                u32::try_from(next() % u64::from(Q)).expect("residue fits u32")
            })
        });
        let init_z: [u64; 6] = core::array::from_fn(|_| next() & 0x000f_ffff_ffff_ffff);
        let init_c: [u64; 6] = core::array::from_fn(|_| next() & 0x000f_ffff_ffff_ffff);

        let mut ref0 = [-1_i32; 256];
        let mut ref1 = [-1_i32; 256];
        let mut ref_ov = InterleavedStatePair([0_u64; 50]);
        let ref_f = token.expand_pair_5blocks_inreg(
            [&seed0, &seed1],
            [suffix0, suffix1],
            &mut ref0,
            &mut ref1,
            &mut ref_ov,
        );

        let mut got0 = [-1_i32; 256];
        let mut got1 = [-1_i32; 256];
        let mut got_ov = InterleavedStatePair([0_u64; 50]);
        let mut got_z = init_z;
        let mut got_c = init_c;
        let got_f = token.expand_pair_5blocks_dot_prev_and_t1_inreg(
            [&seed0, &seed1],
            [suffix0, suffix1],
            &mut got0,
            &mut got1,
            &mut got_ov,
            &prev_polys,
            &prev_weights,
            &mut got_z,
            &t1_packed,
            &t1_weights,
            &mut got_c,
        );

        assert_eq!(got_f, ref_f);
        assert_eq!(got0[..got_f[0]], ref0[..ref_f[0]]);
        assert_eq!(got1[..got_f[1]], ref1[..ref_f[1]]);
        assert_eq!(got_z, ref_dot_512(&prev_polys, &prev_weights, init_z));
        assert_eq!(got_c, ref_dot_t1_128(&t1_packed, &t1_weights, init_c));
    }

    // Single-bit sweep across the final 5-byte t1 group (bytes 155..160).
    let seed0 = [1, 2, 3, 4];
    let seed1 = [5, 6, 7, 8];
    let mut out0 = [0_i32; 256];
    let mut out1 = [0_i32; 256];
    let mut ov = InterleavedStatePair([0_u64; 50]);
    let zero_polys = [[0_i32; 256]; 2];
    let zero_weights = [[[0_u32; 6]; 256]; 2];
    let unit_t1_weights: [[u32; 6]; 128] = core::array::from_fn(|i| {
        let base = u32::try_from(i + 1).expect("index fits u32");
        [base, base + 1, base + 2, base + 3, base + 4, base + 5]
    });
    for bit in 0..40_usize {
        let mut packed = [0_u8; 160];
        packed[155 + bit / 8] = 1_u8 << (bit % 8);
        let mut got_z = [0_u64; 6];
        let mut got_c = [0_u64; 6];
        let _ = token.expand_pair_5blocks_dot_prev_and_t1_inreg(
            [&seed0, &seed1],
            [0x1f_0000, 0x1f_0001],
            &mut out0,
            &mut out1,
            &mut ov,
            &zero_polys,
            &zero_weights,
            &mut got_z,
            &packed,
            &unit_t1_weights,
            &mut got_c,
        );
        assert_eq!(got_z, [0_u64; 6]);
        assert_eq!(got_c, ref_dot_t1_128(&packed, &unit_t1_weights, [0_u64; 6]));
        assert_ne!(got_c, [0_u64; 6]);
    }
}

#[test]
fn fused_dot_prev_t1_matrix_boundary_slots() {
    let Some(token) = require_or_skip_sha3("fused_dot_prev_t1_matrix_boundary_slots") else {
        return;
    };
    let seed0 = [1, 2, 3, 4];
    let seed1 = [5, 6, 7, 8];
    let mut out0 = [0_i32; 256];
    let mut out1 = [0_i32; 256];
    let mut ov = InterleavedStatePair([0_u64; 50]);
    for idx in [0_usize, 119, 120, 479, 480, 503, 504, 511] {
        let mut polys = [[0_i32; 256]; 2];
        let mut weights = [[[0_u32; 6]; 256]; 2];
        let lane = idx / 256;
        let slot = idx % 256;
        polys[lane][slot] = 1;
        weights[lane][slot][idx % 6] = 1;
        let mut got_z = [0_u64; 6];
        let mut got_c = [0_u64; 6];
        let _ = token.expand_pair_5blocks_dot_prev_and_t1_inreg(
            [&seed0, &seed1],
            [0x1f_0000, 0x1f_0001],
            &mut out0,
            &mut out1,
            &mut ov,
            &polys,
            &weights,
            &mut got_z,
            &[0_u8; 160],
            &[[0_u32; 6]; 128],
            &mut got_c,
        );
        let mut want = [0_u64; 6];
        want[idx % 6] = 1;
        assert_eq!(got_z, want, "matrix boundary slot {idx}");
        assert_eq!(got_c, [0_u64; 6]);
    }
}
