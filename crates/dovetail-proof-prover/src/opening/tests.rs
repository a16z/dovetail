use super::super::protocol::installed_sizes;
use super::super::shared::{prepare_opening, receive_commitment, verify_opening};
use super::*;
use akita_pcs::DensePoly;
use akita_serialization::AkitaSerialize;
use dovetail_proof::field::Fp;
use jolt_field::{One, Ring, Zero};

// The dense-kernel and live-prefix tests need one example per root
// matrix shape. The opening round trips below cover every installed count.
const ROOT_POLICY_EXAMPLES: [usize; 4] = [256, 1_024, 4_096, 32_768];

/// Verify that the negated-bit `{-1, 0}` commitment kernel produces the
/// exact same commitment bytes as Akita's general `DensePoly` field kernel
/// at each of the two root moduli.
#[test]
fn negated_bit_v_commitment_matches_general_dense_poly() {
    for records in ROOT_POLICY_EXAMPLES {
        let profile = ProofProfile::load(records).expect("load profile");
        let pcs = OpeningProver::new(&profile).expect("pcs prover");
        let g_profile = profile.g_profile();
        let g_live =
            g_profile.blocks.live_ring_elements_per_claim * g_profile.inner.matrix.ring_dimension();
        let g_words = Arc::new(vec![0_u64; g_live / 64]);
        let (g_comm, _g_handle) = pcs
            .commit_g(&profile, g_words, Vec::new())
            .expect("commit_g");

        let v_profile = profile.v_profile();
        let v_live =
            v_profile.blocks.live_ring_elements_per_claim * v_profile.inner.matrix.ring_dimension();
        let v_num_vars = v_profile.group.num_vars();
        let mut v_words = vec![0_u64; v_live / 64];
        for (i, w) in v_words.iter_mut().enumerate() {
            *w = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_55aa_55aa_55aa;
        }
        let (v_comm_fast, _) = pcs
            .commit_v(&profile, &g_comm, Arc::new(v_words.clone()), 0, Vec::new())
            .expect("commit_v negated-bit kernel");

        // General DensePoly field commitment of the exact same {-1, 0} table.
        let neg_one = -Fp::one();
        let mut evals = vec![Fp::zero(); 1_usize << v_num_vars];
        for (idx, slot) in evals.iter_mut().take(v_live).enumerate() {
            if ((v_words[idx >> 6] >> (idx & 63)) & 1) != 0 {
                *slot = neg_one;
            }
        }
        let dense = DensePoly::from_field_evals(v_num_vars, evals).expect("dense poly");
        let source = pcs
            .backend
            .import_source(vec![dense])
            .expect("import dense");
        let precommitteds =
            PrecommittedGroupProfiles::from_profiles(vec![*g_comm.profile()]).expect("pre");
        let v_comm_general = with_catalog!(profile, |cat| pcs.backend.commit(
            cat,
            &source,
            GroupContext::scheduler_with_precommitted_groups(&precommitteds),
        ))
        .expect("commit_v general dense kernel")
        .committed_group;

        let mut bytes_fast = Vec::new();
        let mut bytes_general = Vec::new();
        v_comm_fast
            .serialize_compressed(&mut bytes_fast)
            .expect("ser fast");
        v_comm_general
            .serialize_compressed(&mut bytes_general)
            .expect("ser general");
        assert_eq!(
            bytes_fast, bytes_general,
            "negated-bit fast kernel must match general DensePoly commitment at records={records}"
        );
    }
}

/// Verify that a nonzero `-1` cell immediately above `G`'s live prefix
/// is refused at every boundary:
/// 1. Prover-side Akita `commit` rejects an enlarged live-prefix source under fixed `g_profile`.
/// 2. An enlarged whole-block profile is refused at commitment if its physical width
///    changes. Otherwise the verifier refuses the commitment on receipt.
/// 3. Re-tagging that enlarged commitment's payload under the fixed `g_profile` PASSES
///    `receive_commitment`, and is then refused by Akita's `verify_opening` (both for the
///    zero prefix evaluation and for the enlarged evaluation `-eq(r*, g_live)`), while
///    opening the honest commitment to `-eq(r*, g_live)` is also refused and opening the
///    honest commitment to `0` is accepted.
#[test]
#[allow(clippy::too_many_lines)]
#[allow(clippy::explicit_auto_deref, reason = "the reborrow is written out")]
#[allow(
    clippy::similar_names,
    reason = "the names differ by the index they carry"
)]
fn above_live_prefix_committed_cell_refused() {
    use dovetail_proof::transcript::{new_prover_channel, new_verifier_channel};

    for records in ROOT_POLICY_EXAMPLES {
        let profile = ProofProfile::load(records).expect("load profile");
        let pcs = OpeningProver::new(&profile).expect("pcs prover");
        let g_profile = profile.g_profile();
        let v_profile = profile.v_profile();
        let d = g_profile.inner.matrix.ring_dimension();
        let pos_per_block = g_profile.blocks.positions_per_block;
        let block_cells = d * pos_per_block;
        let g_live = g_profile.blocks.live_ring_elements_per_claim * d;
        let v_live =
            v_profile.blocks.live_ring_elements_per_claim * v_profile.inner.matrix.ring_dimension();
        let enlarged_live = g_live + block_cells;
        let num_vars = g_profile.group.num_vars();
        let v_num_vars = v_profile.group.num_vars();

        // Place a nonzero `-1` cell at index `g_live` (first cell above G's live prefix).
        let mut words = vec![0_u64; enlarged_live / 64];
        words[g_live / 64] = 1_u64 << (g_live % 64);
        let decoder = Arc::new(NegatedBitDecoder {
            words: Arc::new(words),
            word_offset: 0,
            live_bits: enlarged_live,
            overrides: Vec::new(),
        });
        let poly = SignedBlockPoly::decoded_i8_live_prefix(
            decoder,
            enlarged_live,
            enlarged_live,
            num_vars,
        )
        .expect("enlarged live-prefix poly");
        let source = pcs
            .backend
            .import_source(vec![poly])
            .expect("import enlarged");

        // 1. Akita refuses committing an above-prefix source under the fixed G profile.
        assert!(
            with_catalog!(profile, |cat| pcs.backend.commit(
                cat,
                &source,
                GroupContext::explicit(&g_profile),
            ))
            .is_err(),
            "records={records}: committing enlarged live-prefix source under fixed G profile must fail"
        );

        // 2. An extra block can require a wider outer matrix.
        let mut enlarged_profile = g_profile;
        enlarged_profile.blocks.live_blocks += 1;
        enlarged_profile.blocks.live_ring_elements_per_claim += pos_per_block;
        let enlarged = with_catalog!(profile, |cat| pcs.backend.commit(
            cat,
            &source,
            GroupContext::explicit(&enlarged_profile),
        ));
        let geometry = enlarged_profile.derive_slice_geometry().unwrap();
        if geometry.physical_input_width() != g_profile.outer.matrix.input_width() {
            assert!(enlarged.is_err());
            continue;
        }
        let enlarged_comm = enlarged
            .expect("commit under enlarged whole-block profile")
            .committed_group;

        let mut p_bad = new_prover_channel(b"dovetail/test/above-prefix/v1", &[]).expect("p_bad");
        send_commitment(&mut *p_bad, b"commit-g", &enlarged_comm).expect("send enlarged");
        let bytes_bad = p_bad.narg_string().to_vec();
        let mut v_bad =
            new_verifier_channel(b"dovetail/test/above-prefix/v1", &[], &bytes_bad).expect("v_bad");
        assert!(
            matches!(
                receive_commitment(&mut *v_bad, b"commit-g", &g_profile, g_live),
                Err(AkitaError::InvalidProof)
            ),
            "records={records}: verifier must refuse enlarged-prefix G commitment"
        );

        // Control: honest G commitment (identical zero prefix on 0..g_live) accepted by receive_commitment.
        let honest_words = Arc::new(vec![0_u64; g_live / 64]);
        let (honest_comm, honest_handle) = pcs
            .commit_g(&profile, honest_words, Vec::new())
            .expect("honest commit_g");
        assert_ne!(
            enlarged_comm.commitment(),
            honest_comm.commitment(),
            "records={records}: above-prefix nonzero cell must change the commitment payload"
        );
        let mut p_ok = new_prover_channel(b"dovetail/test/above-prefix/v1", &[]).expect("p_ok");
        send_commitment(&mut *p_ok, b"commit-g", &honest_comm).expect("send honest");
        let bytes_ok = p_ok.narg_string().to_vec();
        let mut v_ok =
            new_verifier_channel(b"dovetail/test/above-prefix/v1", &[], &bytes_ok).expect("v_ok");
        receive_commitment(&mut *v_ok, b"commit-g", &g_profile, g_live)
            .expect("honest G commitment accepted");

        // 3. Re-tag the enlarged commitment's raw payload under the fixed `g_profile`:
        //    `receive_commitment` accepts the fixed-profile metadata, and replaying the
        //    honest commitment's opening proof against that commitment or against a
        //    different evaluation claim is refused at `verify_opening` (statement binding;
        //    live-prefix zero-weight enforcement rests on the Akita internals cited above).
        let retagged_comm = CommittedGroup::new(g_profile, enlarged_comm.commitment().clone())
            .expect("enlarged commitment shares compressed payload length with g_profile");
        let mut p_retag =
            new_prover_channel(b"dovetail/test/above-prefix/v1", &[]).expect("p_retag");
        send_commitment(&mut *p_retag, b"commit-g", &retagged_comm).expect("send retagged");
        let bytes_retag = p_retag.narg_string().to_vec();
        let mut v_retag = new_verifier_channel(b"dovetail/test/above-prefix/v1", &[], &bytes_retag)
            .expect("v_retag");
        let received_retag = receive_commitment(&mut *v_retag, b"commit-g", &g_profile, g_live)
            .expect("receive_commitment accepts re-tagged fixed-profile commitment");
        assert_eq!(received_retag.profile(), retagged_comm.profile());
        assert_eq!(received_retag.digest(), retagged_comm.digest());
        assert_eq!(
            received_retag.commitment().rows().coeffs(),
            retagged_comm.commitment().rows().coeffs()
        );

        let v_words = Arc::new(vec![0_u64; v_live / 64]);
        let (v_comm, v_handle) = pcs
            .commit_v(&profile, &honest_comm, v_words, 0, Vec::new())
            .expect("honest commit_v");
        let g_point: Vec<Ext2> = (0..num_vars)
            .map(|i| {
                Ext2::new(
                    Fp::from_u64(3 + 2 * i as u64),
                    Fp::from_u64(5 + 3 * i as u64),
                )
            })
            .collect();
        let v_point = g_point[..v_num_vars].to_vec();
        let mut eq_at_g_live = Ext2::one();
        for (bit, &coord) in g_point.iter().enumerate() {
            if (g_live >> bit) & 1 == 1 {
                eq_at_g_live *= coord;
            } else {
                eq_at_g_live *= Ext2::one() - coord;
            }
        }
        assert!(
            !eq_at_g_live.is_zero(),
            "eq(g_point, g_live) must be nonzero"
        );
        let enlarged_eval_neg = -eq_at_g_live;

        let mut p_open =
            new_prover_channel(b"dovetail/test/above-prefix-open/v1", &[]).expect("p_open");
        pcs.prove_opening(
            &profile,
            honest_comm.clone(),
            honest_handle,
            g_point.clone(),
            Ext2::zero(),
            v_comm.clone(),
            v_handle,
            v_point.clone(),
            Ext2::zero(),
            &mut p_open,
        )
        .expect("honest prove_opening");
        let open_bytes = p_open.narg_string().to_vec();
        let setup = profile.verifier_setup().expect("verifier setup");

        // Control: honest fixed-profile commitment opens cleanly to zero.
        let mut v_open_ok =
            new_verifier_channel(b"dovetail/test/above-prefix-open/v1", &[], &open_bytes)
                .expect("v_open_ok");
        verify_opening(
            &profile,
            prepare_opening(&profile, setup.clone()),
            &honest_comm,
            g_live,
            g_point.clone(),
            Ext2::zero(),
            &v_comm,
            v_live,
            v_point.clone(),
            Ext2::zero(),
            &mut *v_open_ok,
        )
        .expect("honest opening accepted");

        // 3a: honest opening proof replayed against re-tagged commitment with zero claim is refused.
        let mut v_open_3a =
            new_verifier_channel(b"dovetail/test/above-prefix-open/v1", &[], &open_bytes)
                .expect("v_open_3a");
        assert!(
            matches!(
                verify_opening(
                    &profile,
                    prepare_opening(&profile, setup.clone()),
                    &received_retag,
                    g_live,
                    g_point.clone(),
                    Ext2::zero(),
                    &v_comm,
                    v_live,
                    v_point.clone(),
                    Ext2::zero(),
                    &mut *v_open_3a,
                ),
                Err(AkitaError::InvalidProof)
            ),
            "records={records}: honest opening proof must be refused against a different commitment (claim=0)"
        );

        // 3b: honest opening proof replayed against re-tagged commitment with nonzero claim is refused.
        let mut v_open_3b =
            new_verifier_channel(b"dovetail/test/above-prefix-open/v1", &[], &open_bytes)
                .expect("v_open_3b");
        assert!(
            matches!(
                verify_opening(
                    &profile,
                    prepare_opening(&profile, setup.clone()),
                    &received_retag,
                    g_live,
                    g_point.clone(),
                    enlarged_eval_neg,
                    &v_comm,
                    v_live,
                    v_point.clone(),
                    Ext2::zero(),
                    &mut *v_open_3b,
                ),
                Err(AkitaError::InvalidProof)
            ),
            "records={records}: honest opening proof must be refused against a different commitment and claim"
        );

        // 3c: honest opening proof replayed against honest commitment with nonzero claim is refused.
        let mut v_open_3c =
            new_verifier_channel(b"dovetail/test/above-prefix-open/v1", &[], &open_bytes)
                .expect("v_open_3c");
        assert!(
            matches!(
                verify_opening(
                    &profile,
                    prepare_opening(&profile, setup),
                    &honest_comm,
                    g_live,
                    g_point,
                    enlarged_eval_neg,
                    &v_comm,
                    v_live,
                    v_point,
                    Ext2::zero(),
                    &mut *v_open_3c,
                ),
                Err(AkitaError::InvalidProof)
            ),
            "records={records}: honest opening proof must be refused against a different evaluation claim"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines, reason = "the body is one sequence of steps")]
fn negated_bit_negation_and_packing_match_portable() {
    use akita_cpu_backend::benchmark_support::{
        negate_binary_plane_or_zero, negate_binary_plane_or_zero_scalar, negate_binary_slice,
        negate_binary_slice_scalar,
    };

    let mut rng = 0x517c_c1b7_2722_0a95_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    // 1. negate_binary_plane_or_zero on D=64 and D=128: edges + random + invalid lanes.
    #[allow(
        clippy::items_after_statements,
        reason = "the helper is declared where it is used"
    )]
    fn check_plane<const D: usize>(next: &mut impl FnMut() -> u64) {
        // All zeros.
        let zeros = [0_i8; D];
        let (mut d_got, mut d_exp) = ([7_i8; D], [7_i8; D]);
        assert_eq!(
            negate_binary_plane_or_zero(&zeros, &mut d_got).unwrap(),
            negate_binary_plane_or_zero_scalar(&zeros, &mut d_exp).unwrap()
        );
        assert_eq!(d_got, d_exp);
        assert!(negate_binary_plane_or_zero(&zeros, &mut d_got).unwrap());

        // All -1.
        let all_neg = [-1_i8; D];
        assert_eq!(
            negate_binary_plane_or_zero(&all_neg, &mut d_got).unwrap(),
            negate_binary_plane_or_zero_scalar(&all_neg, &mut d_exp).unwrap()
        );
        assert_eq!(d_got, d_exp);
        assert!(!negate_binary_plane_or_zero(&all_neg, &mut d_got).unwrap());

        // Single -1 at every lane 0..D.
        for lane in 0..D {
            let mut plane = [0_i8; D];
            plane[lane] = -1;
            let r_got = negate_binary_plane_or_zero(&plane, &mut d_got).unwrap();
            let r_exp = negate_binary_plane_or_zero_scalar(&plane, &mut d_exp).unwrap();
            assert_eq!(r_got, r_exp, "D={D} lane={lane}");
            assert_eq!(d_got, d_exp, "D={D} lane={lane}");
            assert!(!r_got);
        }

        // Random valid {-1, 0} planes.
        for trial in 0..32 {
            let mut plane = [0_i8; D];
            for slot in &mut plane {
                *slot = if (next() & 1) == 0 { 0 } else { -1 };
            }
            let r_got = negate_binary_plane_or_zero(&plane, &mut d_got).unwrap();
            let r_exp = negate_binary_plane_or_zero_scalar(&plane, &mut d_exp).unwrap();
            assert_eq!(r_got, r_exp, "D={D} trial={trial}");
            assert_eq!(d_got, d_exp, "D={D} trial={trial}");
        }

        // Invalid bytes outside {-1, 0} at every lane.
        for bad_val in [1_i8, -2, 2, 127, -128] {
            for lane in 0..D {
                let mut plane = [0_i8; D];
                plane[lane] = bad_val;
                assert!(
                    negate_binary_plane_or_zero(&plane, &mut d_got).is_err(),
                    "D={D} bad_val={bad_val} lane={lane}"
                );
                assert!(negate_binary_plane_or_zero_scalar(&plane, &mut d_exp).is_err());
            }
        }
    }
    check_plane::<64>(&mut next);
    check_plane::<128>(&mut next);

    // 2. negate_binary_slice across SIMD-aligned and unaligned lengths.
    for len in [
        0_usize, 1, 7, 15, 16, 17, 31, 32, 33, 64, 128, 255, 256, 300,
    ] {
        for mode in 0..4 {
            let src: Vec<i8> = (0..len)
                .map(|i| match mode {
                    0 => 0,
                    1 => -1,
                    2 => {
                        if i == len.saturating_sub(1) {
                            -1
                        } else {
                            0
                        }
                    }
                    _ => {
                        if (next() & 1) == 0 {
                            0
                        } else {
                            -1
                        }
                    }
                })
                .collect();
            let mut got = src.clone();
            let mut exp = src;
            negate_binary_slice(&mut got).expect("valid slice");
            negate_binary_slice_scalar(&mut exp).expect("valid scalar slice");
            assert_eq!(got, exp, "len={len} mode={mode}");
        }
        if len > 0 {
            for pos in [0_usize, len / 2, len - 1] {
                for bad_val in [1_i8, -2, 127, -128] {
                    let mut got = vec![-1_i8; len];
                    got[pos] = bad_val;
                    let mut exp = got.clone();
                    assert!(
                        negate_binary_slice(&mut got).is_err(),
                        "len={len} pos={pos} bad={bad_val}"
                    );
                    assert!(negate_binary_slice_scalar(&mut exp).is_err());
                }
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines, reason = "the body is one sequence of steps")]
fn four_row_colmajor_dot_matches_portable() {
    use akita_cpu_backend::benchmark_support::{
        CrtNttParamSet, CyclotomicCrtNtt, MontCoeff, NttPrime,
    };

    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    #[allow(
        clippy::items_after_statements,
        reason = "the helper is declared where it is used"
    )]
    fn check_dim<const D: usize>(p: i32, next: &mut impl FnMut() -> u64) {
        let prime = NttPrime::<i32>::new(p);
        let params = CrtNttParamSet::<i32, 1, D>::new([prime]);
        let max_batch = CyclotomicCrtNtt::<i32, 1, D>::max_lazy_4row_dot_batch(&params);

        for count in [0_usize, 1, 2, max_batch / 2, max_batch] {
            for mode in 0..4 {
                let mut acc_got: [CyclotomicCrtNtt<i32, 1, D>; 4] =
                    core::array::from_fn(|_| CyclotomicCrtNtt::zero());
                let mut acc_exp = acc_got.clone();
                if mode >= 2 {
                    for row in 0..4 {
                        for i in 0..D {
                            let init = if mode == 2 {
                                p - 1
                            } else {
                                (next() % (p as u64)) as i32
                            };
                            let mc = MontCoeff::from_raw(init);
                            acc_got[row].limbs[0][i] = mc;
                            acc_exp[row].limbs[0][i] = mc;
                        }
                    }
                }

                let mat_storage: Vec<[[MontCoeff<i32>; D]; 4]> = (0..count)
                    .map(|c| {
                        core::array::from_fn(|row| {
                            core::array::from_fn(|i| {
                                let v = match mode {
                                    0 => 0,
                                    1 => p - 1,
                                    2 => {
                                        if (c + row + i) % 2 == 0 {
                                            p - 1
                                        } else {
                                            1
                                        }
                                    }
                                    _ => (next() % (p as u64)) as i32,
                                };
                                MontCoeff::from_raw(v)
                            })
                        })
                    })
                    .collect();
                let rhs_storage: Vec<[MontCoeff<i32>; D]> = (0..count)
                    .map(|c| {
                        core::array::from_fn(|i| {
                            let v = match mode {
                                0 => 0,
                                1 => p - 1,
                                2 => {
                                    if (c + i) % 3 == 0 {
                                        p - 1
                                    } else {
                                        0
                                    }
                                }
                                _ => (next() % (p as u64)) as i32,
                            };
                            MontCoeff::from_raw(v)
                        })
                    })
                    .collect();
                let mat_refs: Vec<&[[MontCoeff<i32>; D]; 4]> = mat_storage.iter().collect();
                let rhs_refs: Vec<&[MontCoeff<i32>; D]> = rhs_storage.iter().collect();

                CyclotomicCrtNtt::add_assign_pointwise_dot_4rows_colmajor(
                    &mut acc_got,
                    &mat_refs,
                    &rhs_refs,
                    &params,
                );
                CyclotomicCrtNtt::add_assign_pointwise_dot_4rows_colmajor_scalar(
                    &mut acc_exp,
                    &mat_refs,
                    &rhs_refs,
                    &params,
                );
                assert_eq!(
                    acc_got, acc_exp,
                    "4-row dot mismatch D={D} p={p} count={count} mode={mode}"
                );
            }
        }
    }

    // Cover all three lazy-batch prime tiers (<2^24: 32, <2^26: 12, <2^30: 6).
    for p in [8_380_417_i32, 35_389_441_i32, 998_244_353_i32] {
        check_dim::<64>(p, &mut next);
        check_dim::<128>(p, &mut next);
    }
}

// Keep the existing 32,768-record regression in the default suite.
const OPT_IN_OPENING_SIZES: [usize; 3] = [8_192, 16_384, 65_536];

#[test]
fn trimmed_and_streaming_setups_verify_openings() {
    check_openings(
        installed_sizes()
            .iter()
            .copied()
            .filter(|n| !OPT_IN_OPENING_SIZES.contains(n)),
    );
}

#[test]
#[ignore = "proves and verifies openings at 8,192, 16,384 and 65,536 records"]
fn trimmed_and_streaming_setups_verify_openings_at_opt_in_sizes() {
    check_openings(OPT_IN_OPENING_SIZES);
}

#[allow(clippy::too_many_lines)]
#[allow(clippy::explicit_auto_deref, reason = "the reborrow is written out")]
fn check_openings(sizes: impl IntoIterator<Item = usize>) {
    use dovetail_proof::transcript::{new_prover_channel, new_verifier_channel};

    let eq_at = |point: &[Ext2], idx: usize| -> Ext2 {
        let mut prod = Ext2::one();
        for (bit, &coord) in point.iter().enumerate() {
            if (idx >> bit) & 1 == 1 {
                prod *= coord;
            } else {
                prod *= Ext2::one() - coord;
            }
        }
        prod
    };

    for records in sizes {
        let profile = ProofProfile::load(records).expect("load profile");
        let pcs = OpeningProver::new(&profile).expect("pcs prover");
        let g_profile = profile.g_profile();
        let v_profile = profile.v_profile();
        let g_live =
            g_profile.blocks.live_ring_elements_per_claim * g_profile.inner.matrix.ring_dimension();
        let v_live =
            v_profile.blocks.live_ring_elements_per_claim * v_profile.inner.matrix.ring_dimension();
        let num_vars = g_profile.group.num_vars();
        let v_num_vars = v_profile.group.num_vars();

        let mut g_words = vec![0_u64; g_live / 64];
        g_words[0] = 1_u64 << 7;
        let (g_comm, g_handle) = pcs
            .commit_g(&profile, Arc::new(g_words), Vec::new())
            .expect("commit_g");

        let mut v_words = vec![0_u64; v_live / 64];
        v_words[0] = 1_u64 << 13;
        let (v_comm, v_handle) = pcs
            .commit_v(&profile, &g_comm, Arc::new(v_words), 0, Vec::new())
            .expect("commit_v");

        let g_point: Vec<Ext2> = (0..num_vars)
            .map(|i| {
                Ext2::new(
                    Fp::from_u64(11 + 2 * i as u64),
                    Fp::from_u64(17 + 3 * i as u64),
                )
            })
            .collect();
        let v_point = g_point[..v_num_vars].to_vec();
        let g_val = -eq_at(&g_point, 7);
        let v_val = -eq_at(&v_point, 13);

        let mut p_open =
            new_prover_channel(b"dovetail/test/setup-variants-open/v1", &[]).expect("p_open");
        pcs.prove_opening(
            &profile,
            g_comm.clone(),
            g_handle,
            g_point.clone(),
            g_val,
            v_comm.clone(),
            v_handle,
            v_point.clone(),
            v_val,
            &mut p_open,
        )
        .expect("prove_opening");
        let open_bytes = p_open.narg_string().to_vec();

        let full_setup = profile.verifier_setup().expect("full setup");
        let trimmed_setup = profile
            .verifier_setup_job_from_matrix(profile.verifier_matrix_job().prepare())
            .expect("trimmed setup job")
            .run()
            .expect("trimmed setup run")
            .admit(&profile)
            .expect("trimmed setup admit");
        let streaming_setup = profile.verifier_setup_streaming().expect("streaming setup");

        for (label, setup) in [
            ("full", full_setup),
            ("trimmed", trimmed_setup),
            ("streaming", streaming_setup),
        ] {
            let mut v_ok =
                new_verifier_channel(b"dovetail/test/setup-variants-open/v1", &[], &open_bytes)
                    .expect("v_ok");
            verify_opening(
                &profile,
                prepare_opening(&profile, setup.clone()),
                &g_comm,
                g_live,
                g_point.clone(),
                g_val,
                &v_comm,
                v_live,
                v_point.clone(),
                v_val,
                &mut *v_ok,
            )
            .unwrap_or_else(|e| panic!("records={records} mode={label}: accept failed: {e}"));

            let mut v_bad =
                new_verifier_channel(b"dovetail/test/setup-variants-open/v1", &[], &open_bytes)
                    .expect("v_bad");
            assert!(
                matches!(
                    verify_opening(
                        &profile,
                        prepare_opening(&profile, setup),
                        &g_comm,
                        g_live,
                        g_point.clone(),
                        g_val + Ext2::one(),
                        &v_comm,
                        v_live,
                        v_point.clone(),
                        v_val,
                        &mut *v_bad,
                    ),
                    Err(AkitaError::InvalidProof)
                ),
                "records={records} mode={label}: wrong evaluation claim must be refused"
            );
        }
    }
}

#[path = "decoder_tests.rs"]
mod decoder_tests;

#[test]
#[allow(clippy::too_many_lines, reason = "the body is one sequence of steps")]
#[cfg(feature = "test-hooks")]
fn protocol_root_row_uses_powers_not_independent_pair_at_every_installed_size() {
    use super::super::protocol::{
        Degree1024OpeningCfg, IndependentOpeningCfg, NegatedBitProducerCfg, OpeningConfig,
    };
    use akita_config::{derive_transcript_grinding_plan, CommitmentConfig, RootRowBatching};
    use akita_params::{
        ChallengeFieldOrder, GrindingPlan, GrindingRun, GrindingSite, OpeningClaimsLayout,
        PolynomialGroupLayout,
    };
    use akita_transcript::{
        ext_challenge, new_prover_channel, new_verifier_channel, NonceAtom, ProtocolSiteId,
        ProverTranscript,
    };
    use akita_types::{row_coefficients, GrindingReplay, ProverGrinding, VerifierGrinding};
    use jolt_field::One;

    assert_eq!(
        OpeningConfig::ROOT_ROW_BATCHING,
        RootRowBatching::TwoSingletonPowers
    );
    assert_eq!(
        Degree1024OpeningCfg::ROOT_ROW_BATCHING,
        RootRowBatching::TwoSingletonPowers
    );
    assert_eq!(
        NegatedBitProducerCfg::ROOT_ROW_BATCHING,
        RootRowBatching::Independent
    );
    assert_eq!(
        IndependentOpeningCfg::<false>::ROOT_ROW_BATCHING,
        RootRowBatching::Independent
    );
    assert_eq!(
        IndependentOpeningCfg::<true>::ROOT_ROW_BATCHING,
        RootRowBatching::Independent
    );

    let order = ChallengeFieldOrder::from_field(64, 2, u128::from(u64::MAX - 58))
        .expect("p64 Ext2 challenge order");
    assert_eq!(order.grind_bits(2).expect("loss 2 work bits"), 2);
    let root_site = GrindingSite::EvaluationBatch { level: 0 };
    let base_plan = GrindingPlan::new(
        vec![GrindingRun::proof_of_work(root_site, 2, order).expect("root batch work")],
        order,
    )
    .expect("root plan");
    let cont_site = ProtocolSiteId {
        family: 104,
        level: 0,
        ..ProtocolSiteId::default()
    };

    for &records in installed_sizes() {
        let profile = ProofProfile::load(records).expect("installed profile");
        let layout = OpeningClaimsLayout::from_groups(vec![
            PolynomialGroupLayout::new(
                profile.g_profile().group.num_vars(),
                profile.g_profile().group.num_polynomials(),
            ),
            PolynomialGroupLayout::new(
                profile.v_profile().group.num_vars(),
                profile.v_profile().group.num_polynomials(),
            ),
        ])
        .expect("two singleton groups");

        // Check the real typed grinding plan on the installed catalog arm vs Independent.
        let schedule = profile
            .opening_catalog()
            .validated()
            .rows()
            .next()
            .expect("installed row")
            .schedule();
        let (full_powers_plan, full_indep_plan) = match profile.opening_catalog() {
            OpeningCatalog::Standard(_) => (
                derive_transcript_grinding_plan::<OpeningConfig>(schedule, &layout, None)
                    .expect("standard powers plan"),
                derive_transcript_grinding_plan::<IndependentOpeningCfg<false>>(
                    schedule, &layout, None,
                )
                .expect("standard independent plan"),
            ),
            OpeningCatalog::Degree1024(_) => (
                derive_transcript_grinding_plan::<Degree1024OpeningCfg>(schedule, &layout, None)
                    .expect("degree-1024 powers plan"),
                derive_transcript_grinding_plan::<IndependentOpeningCfg<true>>(
                    schedule, &layout, None,
                )
                .expect("degree-1024 independent plan"),
            ),
        };
        assert_eq!(
            full_powers_plan.root_row_batching(),
            RootRowBatching::TwoSingletonPowers,
            "records={records}"
        );
        assert_eq!(
            full_indep_plan.root_row_batching(),
            RootRowBatching::Independent,
            "records={records}"
        );
        assert_eq!(full_powers_plan.runs(), full_indep_plan.runs());
        assert_ne!(
            full_powers_plan.digest().expect("powers digest"),
            full_indep_plan.digest().expect("independent digest"),
            "records={records}: powers and independent plan digests must differ"
        );

        let powers_plan = base_plan
            .clone()
            .with_root_row_batching(RootRowBatching::TwoSingletonPowers, &layout)
            .expect("selected powers root plan");
        let indep_plan = base_plan.clone();
        let session = profile.manifest_digest();

        let mut p_new = new_prover_channel(session);
        let mut g_new = ProverGrinding::new(&mut p_new, &powers_plan);
        let new_coeffs = row_coefficients::<PcsPrime, Ext2, _>(&layout, root_site, &mut g_new)
            .expect("prover root powers");
        g_new.finish().expect("new prover finish");
        let cont_new = ext_challenge::<Ext2, _>(&mut p_new, cont_site).expect("new cont");
        let proof = p_new.narg_string().to_vec();

        let mut p_old = new_prover_channel(session);
        let mut g_old = ProverGrinding::new(&mut p_old, &indep_plan);
        let old_coeffs = row_coefficients::<PcsPrime, Ext2, _>(&layout, root_site, &mut g_old)
            .expect("default independent pair");
        g_old.finish().expect("old prover finish");
        let cont_old = ext_challenge::<Ext2, _>(&mut p_old, cont_site).expect("old cont");

        let mut reference = new_prover_channel(session);
        let mut single = ProverGrinding::new(&mut reference, &indep_plan);
        let zeta = single.grinded_ext_challenge::<Ext2>(root_site).unwrap();
        single.finish().unwrap();
        assert_eq!(new_coeffs, vec![Ext2::one(), zeta], "records={records}");
        assert_eq!(new_coeffs[0], Ext2::one(), "records={records}");
        assert_ne!(old_coeffs[0], Ext2::one(), "records={records}");
        assert_ne!(new_coeffs, old_coeffs, "records={records}");
        assert_ne!(
            cont_new, cont_old,
            "records={records}: post-root continuation must diverge from independent two-draw root"
        );

        // Verifier accepts the power-row proof and reproduces both coefficients and continuation.
        let mut v_ok = new_verifier_channel(session, &proof);
        let mut g_ok = VerifierGrinding::new(&mut v_ok, &powers_plan);
        let v_coeffs = row_coefficients::<PcsPrime, Ext2, _>(&layout, root_site, &mut g_ok)
            .expect("verifier root powers");
        let pending = g_ok.finish().expect("verifier finish");
        let cont_v = ext_challenge::<Ext2, _>(&mut v_ok, cont_site).expect("verifier cont");
        pending.check_eof(v_ok).expect("verifier eof");
        assert_eq!(v_coeffs, new_coeffs);
        assert_eq!(cont_v, cont_new);

        // Pin each of the three EvaluationBatch { level: 0 } predicates individually on the
        // exact prefix sponge state:
        // (1) overlong re-encoding of the actual passing winning nonce (canonicality),
        let overlong_winner: Vec<u8> = match proof.as_slice() {
            [b0] => vec![b0 | 0x80, 0x00],
            [b0, b1] => vec![*b0, b1 | 0x80, 0x00],
            other => panic!("unexpected root nonce encoding {other:?}"),
        };
        {
            let mut v_bad = new_verifier_channel(session, &overlong_winner);
            let mut g_bad = VerifierGrinding::new(&mut v_bad, &powers_plan);
            assert!(
                row_coefficients::<PcsPrime, Ext2, _>(&layout, root_site, &mut g_bad).is_err(),
                "records={records}: overlong winner must be refused"
            );
        }
        // (2) canonical out-of-range nonce in 512..1024 witnessed to pass 2-bit work (range),
        let prefix = new_prover_channel(session);
        let oracle = prefix.verifier_message_oracle();
        let oob_passing = (512_u32..1024)
            .find(|&n| {
                let mut chk = [0_u8; 8];
                oracle(&NonceAtom::new(n).word(), &mut chk);
                u64::from_le_bytes(chk).trailing_zeros() >= 2
            })
            .expect("2-bit work-passing nonce in 512..1024");
        {
            let wire = NonceAtom::new(oob_passing).wire();
            let mut v_bad = new_verifier_channel(session, wire.as_ref());
            let mut g_bad = VerifierGrinding::new(&mut v_bad, &powers_plan);
            assert!(
                row_coefficients::<PcsPrime, Ext2, _>(&layout, root_site, &mut g_bad).is_err(),
                "records={records}: work-passing out-of-range nonce {oob_passing} must be refused"
            );
        }
        // (3) canonical in-range nonce in 0..512 witnessed to fail 2-bit work (work predicate).
        let in_range_miss = (0_u32..512)
            .find(|&n| {
                let mut chk = [0_u8; 8];
                oracle(&NonceAtom::new(n).word(), &mut chk);
                u64::from_le_bytes(chk).trailing_zeros() < 2
            })
            .expect("2-bit work-failing nonce in 0..512");
        {
            let wire = NonceAtom::new(in_range_miss).wire();
            let mut v_bad = new_verifier_channel(session, wire.as_ref());
            let mut g_bad = VerifierGrinding::new(&mut v_bad, &powers_plan);
            assert!(
                row_coefficients::<PcsPrime, Ext2, _>(&layout, root_site, &mut g_bad).is_err(),
                "records={records}: canonical work-failing nonce {in_range_miss} must be refused"
            );
        }
    }
}
