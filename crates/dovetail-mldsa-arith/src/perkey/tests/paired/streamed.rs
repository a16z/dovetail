use super::*;

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[test]
#[allow(clippy::too_many_lines)]
fn streamed_neon_crafted_boundaries_and_pair_tails() {
    use dovetail_keccak::StatePair;
    use dovetail_mldsa::primitives::test_utils::append_ntt_block;
    use dovetail_mldsa::primitives::test_utils::poly;

    fn words_to_bytes(words: &[u64; 21]) -> [u8; SHAKE128_RATE_BYTES] {
        let mut out = [0_u8; SHAKE128_RATE_BYTES];
        for (chunk, &w) in out.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            chunk.copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    let mut lcg = Lcg(1_313);
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);
    let planes = shared.phi_entry(0);

    // 1. Direct single-lane and paired-same-entry block fold vs byte reference
    //    across boundary `valid` counts and aligned/diverged `init_filled`.
    for valid in [0_usize, 1, 7, 8, 9, 27, 42, 51, 55, 56] {
        for init0 in [0_usize, 1, 7, 8, 247, 248, 249, 250, 255] {
            let w0 = crafted_block_pinned(valid, (valid * 13 + init0) as u32);
            let w1 = crafted_block_pinned(56 - valid, (valid * 29 + init0 + 5) as u32);
            let b0 = words_to_bytes(&w0);
            let b1 = words_to_bytes(&w1);

            let mut ref0 = poly([0_i32; RING_DEGREE]);
            let mut f0_want = init0;
            append_ntt_block(&mut ref0, &mut f0_want, &b0);
            let mut sum0_want = [0_u64; DEGREE];
            for s in init0..f0_want {
                for (sum, plane) in sum0_want.iter_mut().zip(planes) {
                    *sum += u64::from(ref0.coeffs()[s] as u32) * u64::from(plane[s]);
                }
            }

            let mut sum0_got = [0_u64; DEGREE];
            let f0_got = neon::consume_and_dot_block_neon(&w0, planes, &mut sum0_got, init0);
            assert_eq!(f0_got, f0_want, "single valid={valid} init={init0}");
            assert_eq!(sum0_got, sum0_want, "single sum valid={valid} init={init0}");

            // Paired same-entry: both aligned (init1 == init0) and diverged.
            for init1 in [init0, (init0 + 3).min(255)] {
                let mut ref1 = poly([0_i32; RING_DEGREE]);
                let mut f1_want = init1;
                append_ntt_block(&mut ref1, &mut f1_want, &b1);
                let mut sum1_want = [0_u64; DEGREE];
                for s in init1..f1_want {
                    for (sum, plane) in sum1_want.iter_mut().zip(planes) {
                        *sum += u64::from(ref1.coeffs()[s] as u32) * u64::from(plane[s]);
                    }
                }

                let mut sp0 = [0_u64; DEGREE];
                let mut sp1 = [0_u64; DEGREE];
                let mut filled = [init0, init1];
                neon::consume_and_dot_pair_same_entry_neon(
                    &w0,
                    &w1,
                    planes,
                    &mut sp0,
                    &mut sp1,
                    &mut filled,
                );
                assert_eq!(
                    filled,
                    [f0_want, f1_want],
                    "pair valid={valid} init=({init0},{init1})"
                );
                assert_eq!(
                    sp0, sum0_want,
                    "pair sp0 valid={valid} init=({init0},{init1})"
                );
                assert_eq!(
                    sp1, sum1_want,
                    "pair sp1 valid={valid} init=({init0},{init1})"
                );
            }
        }
    }

    // 2. Pair continuation tails: (5,5), (5,6), (6,5), (6,6) admitted;
    //    any 7-block or >7-block stream refused immediately with MatrixCapacity.
    let pair_cases: [(usize, usize, Option<[usize; 2]>); 10] = [
        (56, 56, Some([5, 5])),
        (56, 51, Some([5, 6])),
        (51, 56, Some([6, 5])),
        (51, 51, Some([6, 6])),
        (42, 56, None),
        (56, 42, None),
        (42, 51, None),
        (51, 42, None),
        (36, 56, None),
        (56, 36, None),
    ];
    for (v0, v1, expected_blocks) in pair_cases {
        let mut states = StatePair([0_u64; 50]);
        let mut s0 = [0_u64; DEGREE];
        let mut s1 = [0_u64; DEGREE];
        let mut step = 0_u32;
        let mut hist0 = Vec::new();
        let mut hist1 = Vec::new();
        let res = neon::stream_pair_same_entry_with_squeeze(
            &mut states,
            |st| {
                step += 1;
                let b0 = crafted_block_pinned(v0, step * 2);
                let b1 = crafted_block_pinned(v1, step * 2 + 1);
                st.0[..21].copy_from_slice(&b0);
                st.0[25..46].copy_from_slice(&b1);
                hist0.push(words_to_bytes(&b0));
                hist1.push(words_to_bytes(&b1));
            },
            planes,
            &mut s0,
            &mut s1,
        );
        match expected_blocks {
            Some(want_blocks) => {
                assert_eq!(res, Ok(want_blocks), "stream pair ({v0}, {v1})");
                for (lane, (got_sum, hist)) in [(s0, &hist0), (s1, &hist1)].into_iter().enumerate()
                {
                    let mut ref_poly = poly([0_i32; RING_DEGREE]);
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
                    let mut want_sum = [0_u64; DEGREE];
                    dot_poly_planes_portable(ref_poly.coeffs(), planes, &mut want_sum);
                    assert_eq!(got_sum, want_sum, "stream pair ({v0},{v1}) lane {lane}");
                }
            }
            None => {
                assert_eq!(
                    res,
                    Err(Error::MatrixCapacity),
                    "stream pair ({v0}, {v1}) refused"
                );
            }
        }
    }

    // 3. Odd single-key streamed matrix on all 9 crafted delayed_mask cases.
    let matrix_cases: [(u16, u8, bool); 9] = [
        (0x0000, 0, true),
        (0x0001, 1, true),
        (0x0002, 1, true),
        (0x8000, 1, true),
        (0x0003, 1, false),
        (0x8001, 1, false),
        (0x0001, 2, false),
        (0x8000, 2, false),
        (0x0001, 3, false),
    ];
    for (delayed_mask, extra, expect_ok) in matrix_cases {
        let mut rho = [0_u8; 32];
        let mb = delayed_mask.to_le_bytes();
        rho[0] = mb[0];
        rho[1] = mb[1];
        rho[2] = extra;

        let mut ref_mat = vec![[0_i32; RING_DEGREE]; params.k() * params.l()];
        let ref_usage = {
            let mut refs: Vec<&mut Coefficients> = ref_mat.iter_mut().collect();
            expand_matrices_with_usage_on::<CraftedWidth<hybrid_array::typenum::U1>>(
                params,
                &[rho],
                &mut refs,
            )
            .pop()
            .expect("one usage")
        };

        let seed = rho_to_words(&rho);
        let got = neon::stream_single_key_with_squeeze(&shared, params, &seed, |states| {
            let (first, second) = states.0.split_at_mut(25);
            let s0: &mut [u64; 25] = first.try_into().expect("25");
            let s1: &mut [u64; 25] = second.try_into().expect("25");
            scripted_mask_permute_one(s0);
            scripted_mask_permute_one(s1);
        });

        if expect_ok {
            let _ = ref_usage.expect("portable admits");
            let got_sums = got.expect("streamed single admits");
            let zero_t1 = vec![0_u8; params.k() * 320];
            let want_dz = shared.dot_matrix_and_t1_reference(&ref_mat, &zero_t1)[0];
            assert_eq!(
                Ext6::reduced(got_sums),
                want_dz,
                "mask={delayed_mask:#06x} extra={extra}"
            );
        } else {
            assert_eq!(ref_usage.unwrap_err(), Error::MatrixCapacity);
            assert_eq!(got.unwrap_err(), Error::MatrixCapacity);
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[test]
#[allow(clippy::too_many_lines)]
fn streamed_neon_production_loop_crafted_boundaries_and_refusals() {
    use dovetail_keccak::StatePair;

    let mut lcg = Lcg(1_414);
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);

    let make_pk = |mask: u16, extra: u8, tag: u8| -> Vec<u8> {
        let mut pk = vec![tag; params.public_key_bytes()];
        let mb = mask.to_le_bytes();
        pk[0] = mb[0];
        pk[1] = mb[1];
        pk[2] = extra;
        pk[3..32].fill(0);
        pk
    };
    let scripted_pair_squeeze = |states: &mut StatePair| {
        let (first, second) = states.0.split_at_mut(25);
        let s0: &mut [u64; 25] = first.try_into().expect("25");
        let s1: &mut [u64; 25] = second.try_into().expect("25");
        scripted_mask_permute_one(s0);
        scripted_mask_permute_one(s1);
    };
    let sentinel = [Ext6::ONE, Ext6::from_base(17)];

    // 1. Width 1 (single-key remainder path through production tile loop):
    //    all nine (mask, extra) boundary and refusal cases.
    let single_cases: [(u16, u8, bool); 9] = [
        (0x0000, 0, true),
        (0x0001, 1, true),
        (0x0002, 1, true),
        (0x8000, 1, true),
        (0x0003, 1, false),
        (0x8001, 1, false),
        (0x0001, 2, false),
        (0x8000, 2, false),
        (0x0001, 3, false),
    ];
    for (mask, extra, expect_ok) in single_cases {
        let pk = make_pk(mask, extra, 0x2b);
        let mut want = [[Ext6::ZERO; 2]; 1];
        let ref_res = shared
            .eval_keys_batch_on_two_pass::<CraftedWidth<hybrid_array::typenum::U1>>(
                &[pk.as_slice()],
                &mut want,
            );
        assert_eq!(
            ref_res.is_ok(),
            expect_ok,
            "w1 mask={mask:#06x} extra={extra}"
        );

        let mut got = [sentinel; 1];
        let res = neon::eval_keys_batch_paired_with_squeeze(
            &shared,
            params,
            &[pk.as_slice()],
            &mut got,
            scripted_pair_squeeze,
        );
        if expect_ok {
            res.expect("w1 admitted");
            assert_eq!(got, want, "w1 mask={mask:#06x} extra={extra}");
        } else {
            assert_eq!(
                res.unwrap_err(),
                Error::MatrixCapacity,
                "w1 refused mask={mask:#06x} extra={extra}"
            );
            assert_eq!(got[0], sentinel, "w1 refusal must leave out untouched");
        }
    }

    // 2. Width 2 (paired tile loop): budget exactly met in either or both
    //    lanes on matching and distinct entries.
    let valid_pairs: [((u16, u8), (u16, u8)); 6] = [
        ((0x0000, 0), (0x0000, 0)),
        ((0x0001, 1), (0x0000, 0)),
        ((0x0000, 0), (0x0001, 1)),
        ((0x0001, 1), (0x0001, 1)),
        ((0x0001, 1), (0x0002, 1)),
        ((0x8000, 1), (0x0001, 1)),
    ];
    for (idx, ((m0, e0), (m1, e1))) in valid_pairs.into_iter().enumerate() {
        let pk0 = make_pk(m0, e0, 0x40 + (idx as u8) * 2);
        let pk1 = make_pk(m1, e1, 0x41 + (idx as u8) * 2);
        let refs = [pk0.as_slice(), pk1.as_slice()];
        let mut want = [[Ext6::ZERO; 2]; 2];
        shared
            .eval_keys_batch_on_two_pass::<CraftedWidth<hybrid_array::typenum::U1>>(
                &refs, &mut want,
            )
            .expect("pair ref admits");
        let mut got = [sentinel; 2];
        neon::eval_keys_batch_paired_with_squeeze(
            &shared,
            params,
            &refs,
            &mut got,
            scripted_pair_squeeze,
        )
        .expect("pair production admits");
        assert_eq!(got, want, "valid pair idx={idx}");
    }

    // 3. Width 2 (paired tile loop): one block over in lane 0 (even) and
    //    lane 1 (odd), paired against both all-5 and budget-exactly-met peers.
    let bad_cases: [(u16, u8); 6] = [
        (0x0003, 1),
        (0x8001, 1),
        (0x0005, 1),
        (0x0001, 2),
        (0x8000, 2),
        (0x0001, 3),
    ];
    for good_peer in [(0x0000_u16, 0_u8), (0x0010, 1)] {
        let pk_good = make_pk(good_peer.0, good_peer.1, 0x61);
        for (bad_mask, bad_extra) in bad_cases {
            let pk_bad = make_pk(bad_mask, bad_extra, 0x62);
            for (lane, refs) in [
                (0_usize, [pk_bad.as_slice(), pk_good.as_slice()]),
                (1_usize, [pk_good.as_slice(), pk_bad.as_slice()]),
            ] {
                let mut got = [sentinel; 2];
                let err = neon::eval_keys_batch_paired_with_squeeze(
                    &shared,
                    params,
                    &refs,
                    &mut got,
                    scripted_pair_squeeze,
                )
                .unwrap_err();
                assert_eq!(
                    err,
                    Error::MatrixCapacity,
                    "pair bad=({bad_mask:#06x},{bad_extra}) lane={lane} peer={good_peer:?}"
                );
                assert_eq!(got, [sentinel; 2], "pair refusal must leave out untouched");
            }
        }
    }

    // 4. Mixed multi-key batches crossing STREAM_TILE = 16: all-valid
    //    prefixes and a single bad key placed in a full pair (even and odd
    //    lanes) and in the odd remainder in both tile 0 and tile 1.
    let valid_specs: [(u16, u8); 19] = [
        (0x0000, 0),
        (0x0001, 1),
        (0x0002, 1),
        (0x8000, 1),
        (0x0001, 1),
        (0x0000, 0),
        (0x0004, 1),
        (0x0004, 1),
        (0x8000, 1),
        (0x0008, 1),
        (0x0000, 0),
        (0x0010, 1),
        (0x0020, 1),
        (0x0000, 0),
        (0x0040, 1),
        (0x0080, 1),
        (0x0100, 1),
        (0x0000, 0),
        (0x8000, 1),
    ];
    let mixed_ok: Vec<Vec<u8>> = valid_specs
        .iter()
        .enumerate()
        .map(|(i, &(m, e))| make_pk(m, e, (i as u8) + 1))
        .collect();
    let mixed_refs: Vec<&[u8]> = mixed_ok.iter().map(Vec::as_slice).collect();
    let mut want_all = vec![[Ext6::ZERO; 2]; mixed_refs.len()];
    shared
        .eval_keys_batch_on_two_pass::<CraftedWidth<hybrid_array::typenum::U1>>(
            &mixed_refs,
            &mut want_all,
        )
        .expect("mixed ref admits");
    for sub in [1_usize, 2, 3, 4, 5, 8, 9, 15, 16, 17, 18, 19] {
        let mut got = vec![sentinel; sub];
        neon::eval_keys_batch_paired_with_squeeze(
            &shared,
            params,
            &mixed_refs[..sub],
            &mut got,
            scripted_pair_squeeze,
        )
        .expect("mixed production admits");
        assert_eq!(got, want_all[..sub], "mixed sub={sub}");
    }

    for (bad_mask, bad_extra) in [
        (0x0003_u16, 1_u8),
        (0x8001, 1),
        (0x0001, 2),
        (0x8000, 2),
        (0x0001, 3),
    ] {
        // Tile 0 (length 9): even pairs (0, 2, 6), odd pairs (1, 3, 7), remainder (8).
        for pos in [0_usize, 1, 2, 3, 6, 7, 8] {
            let mut batch = mixed_ok[..9].to_vec();
            batch[pos] = make_pk(bad_mask, bad_extra, 0xaa);
            let refs: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
            let mut got = vec![sentinel; refs.len()];
            assert_eq!(
                neon::eval_keys_batch_paired_with_squeeze(
                    &shared,
                    params,
                    &refs,
                    &mut got,
                    scripted_pair_squeeze,
                )
                .unwrap_err(),
                Error::MatrixCapacity,
                "tile0 bad=({bad_mask:#06x},{bad_extra}) pos={pos}"
            );
            assert!(
                got.iter().all(|&entry| entry == sentinel),
                "tile0 refusal must leave out untouched"
            );
        }

        // Tile 1 (length 19): even pair (16), odd pair (17), remainder (18).
        for pos in [16_usize, 17, 18] {
            let mut batch = mixed_ok.clone();
            batch[pos] = make_pk(bad_mask, bad_extra, 0xbb);
            let refs: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
            let mut got = vec![sentinel; refs.len()];
            assert_eq!(
                neon::eval_keys_batch_paired_with_squeeze(
                    &shared,
                    params,
                    &refs,
                    &mut got,
                    scripted_pair_squeeze,
                )
                .unwrap_err(),
                Error::MatrixCapacity,
                "tile1 bad=({bad_mask:#06x},{bad_extra}) pos={pos}"
            );
            assert!(
                got[STREAM_TILE..].iter().all(|&entry| entry == sentinel),
                "tile1 refusal must leave failing tile untouched"
            );
        }
    }

    // 5. Invalid key length in full pair (even/odd) and remainder leaves tile untouched.
    let short: &[u8] = &[0_u8; 10];
    for pos in [0_usize, 1, 2] {
        let mut refs = [
            mixed_ok[0].as_slice(),
            mixed_ok[1].as_slice(),
            mixed_ok[2].as_slice(),
        ];
        refs[pos] = short;
        let mut got = [sentinel; 3];
        assert!(matches!(
            neon::eval_keys_batch_paired_with_squeeze(
                &shared,
                params,
                &refs,
                &mut got,
                scripted_pair_squeeze,
            ),
            Err(Error::InvalidLength { .. })
        ));
        assert_eq!(got, [sentinel; 3]);
    }
}
