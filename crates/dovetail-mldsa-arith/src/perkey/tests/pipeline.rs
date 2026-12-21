use super::*;

#[test]
fn t1_vector_decode_and_dot_matches_portable_on_extremes_and_mutations() {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        let check_row = |row: &[u8; RING_DEGREE * 10 / 8]| {
            let mut scalar = [0_i32; RING_DEGREE];
            dovetail_mldsa::primitives::unpack_t1(row, &mut scalar);
            let expected = scalar.map(|x| x as u32);
            for (block, want) in row
                .as_chunks::<20>()
                .0
                .iter()
                .zip(expected.as_chunks::<16>().0)
            {
                assert_eq!(&neon::t1_lanes(block), want);
            }
        };
        check_row(&[0_u8; RING_DEGREE * 10 / 8]);
        check_row(&[0xff_u8; RING_DEGREE * 10 / 8]);
        for bit in 0..160 {
            let mut row = [0_u8; RING_DEGREE * 10 / 8];
            let byte = row.len() - 20 + bit / 8;
            row[byte] = 1_u8 << (bit % 8);
            check_row(&row);
        }
        let mut rng = Lcg(0x71_188);
        for _ in 0..64 {
            check_row(&core::array::from_fn(|_| rng.word() as u8));
        }
    }

    let mut rng = Lcg(0x71_288);
    for set in ParameterSet::ALL {
        let params = set.params();
        let mut shared = SharedVectors::new(
            set,
            &rng.elements(params.k() * RING_DEGREE),
            &rng.elements(params.l() * RING_DEGREE),
        );
        let mut packed = vec![0_u8; params.k() * RING_DEGREE * 10 / 8];
        assert_eq!(
            shared.dot_t1_packed(&packed),
            dot_t1_packed_portable(&packed, &shared.psi),
            "{set:?} zero t1"
        );
        packed.fill(0xff);
        assert_eq!(
            shared.dot_t1_packed(&packed),
            dot_t1_packed_portable(&packed, &shared.psi),
            "{set:?} max t1"
        );
        for _ in 0..16 {
            packed.fill_with(|| rng.word() as u8);
            assert_eq!(
                shared.dot_t1_packed(&packed),
                dot_t1_packed_portable(&packed, &shared.psi),
                "{set:?} random t1"
            );
        }

        // Extreme weights (0 and Q - 1) with extreme t1 (1023).
        shared.psi = vec![[[Q - 1; RING_DEGREE]; DEGREE]; params.k()];
        packed.fill(0xff);
        let expected_max = Ext6::reduced(
            [(params.k() as u64) * (RING_DEGREE as u64) * 1_023_u64 * u64::from(Q - 1); DEGREE],
        );
        assert_eq!(shared.dot_t1_packed(&packed), expected_max);

        // Mutation control: flipping the top bit of the last packed byte
        // moves the last coefficient from 0 to 512, which must break equality.
        shared.psi = vec![[[0_u32; RING_DEGREE]; DEGREE]; params.k()];
        shared.psi[params.k() - 1][0][RING_DEGREE - 1] = 1;
        packed.fill(0);
        let base = shared.dot_t1_packed(&packed);
        assert_eq!(base, Ext6::ZERO);
        *packed.last_mut().expect("non-empty t1") ^= 0x80;
        let flipped = shared.dot_t1_packed(&packed);
        assert_ne!(flipped, base);
        assert_eq!(flipped.words()[0], 512);
        assert_eq!(flipped, dot_t1_packed_portable(&packed, &shared.psi));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn pipelined_perkey_matches_old_and_portable_on_random_extremes_and_all_rejection_positions() {
    let mut rng = Lcg(0x188_999);

    // 1. Random inputs across all parameter sets and odd/even tile sizes.
    for set in ParameterSet::ALL {
        let params = set.params();
        let shared = SharedVectors::new(
            set,
            &rng.elements(params.k() * RING_DEGREE),
            &rng.elements(params.l() * RING_DEGREE),
        );
        let pks: Vec<Vec<u8>> = (0..33)
            .map(|_| {
                (0..params.public_key_bytes())
                    .map(|_| rng.word() as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = pks.iter().map(Vec::as_slice).collect();
        let mut portable = vec![[Ext6::ZERO; 2]; refs.len()];
        shared
            .eval_keys_batch_portable(&refs, &mut portable)
            .expect("portable");
        for n in [1_usize, 2, 3, 15, 16, 17, 33] {
            let mut got = vec![[Ext6::ONE; 2]; n];
            shared
                .eval_keys_batch(&refs[..n], &mut got)
                .expect("default");
            assert_eq!(got, portable[..n], "{set:?} default n={n}");

            let mut old_out = vec![[Ext6::ONE; 2]; n];
            let mut vec_t1_out = vec![[Ext6::ONE; 2]; n];
            let mut pipe_out = vec![[Ext6::ONE; 2]; n];
            let has_old = shared
                .try_eval_keys_batch_sha3(VerifierKernel::FusedFiveBlock, &refs[..n], &mut old_out)
                .expect("old");
            let has_vec = shared
                .try_eval_keys_batch_sha3(
                    VerifierKernel::FusedFiveBlockVecT1,
                    &refs[..n],
                    &mut vec_t1_out,
                )
                .expect("vec_t1");
            let has_pipe = shared
                .try_eval_keys_batch_sha3(
                    VerifierKernel::FusedFiveBlockPipelined,
                    &refs[..n],
                    &mut pipe_out,
                )
                .expect("pipelined");
            assert_eq!(has_old, has_vec);
            assert_eq!(has_old, has_pipe);
            if has_old {
                assert_eq!(old_out, portable[..n], "{set:?} old n={n}");
                assert_eq!(vec_t1_out, portable[..n], "{set:?} vec_t1 n={n}");
                assert_eq!(pipe_out, portable[..n], "{set:?} pipelined n={n}");
            }
        }
    }

    // 2. Extreme weights (0 and Q - 1) and extreme t1 (0 and 0xff) across
    //    ML-DSA-44 and ML-DSA-87 (largest deferred-reduction sum < 2^60).
    for set in [ParameterSet::MlDsa44, ParameterSet::MlDsa87] {
        let params = set.params();
        let cells = params.k() * params.l();
        let mut shared = SharedVectors::new(
            set,
            &vec![Ext6::ZERO; params.k() * RING_DEGREE],
            &vec![Ext6::ZERO; params.l() * RING_DEGREE],
        );
        let mut pk0 = vec![0_u8; params.public_key_bytes()];
        let mut pk1 = vec![0xff_u8; params.public_key_bytes()];
        pk0[0] = 0x42;
        pk1[0] = 0x24;
        let refs = [pk0.as_slice(), pk1.as_slice()];

        // All-zero weights.
        let mut got_zero = [[Ext6::ONE; 2]; 2];
        shared
            .eval_keys_batch(&refs, &mut got_zero)
            .expect("zero weights");
        assert_eq!(got_zero, [[Ext6::ZERO; 2]; 2]);

        // All-(Q - 1) weights on every plane of phi and psi.
        for entry in 0..cells {
            for coord in 0..DEGREE {
                for slot in 0..RING_DEGREE {
                    shared.set_phi_weight(entry, coord, slot, Q - 1);
                }
            }
        }
        shared.psi = vec![[[Q - 1; RING_DEGREE]; DEGREE]; params.k()];

        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        if shared.aos.has_psi() {
            shared.aos.set_psi(&shared.psi);
        }

        let mut portable_max = [[Ext6::ZERO; 2]; 2];
        let mut default_max = [[Ext6::ZERO; 2]; 2];
        shared
            .eval_keys_batch_portable(&refs, &mut portable_max)
            .expect("portable max");
        shared
            .eval_keys_batch(&refs, &mut default_max)
            .expect("default max");
        assert_eq!(default_max, portable_max, "{set:?} max weights");

        let mut old_max = [[Ext6::ZERO; 2]; 2];
        if shared
            .try_eval_keys_batch_sha3(VerifierKernel::FusedFiveBlock, &refs, &mut old_max)
            .expect("old max")
        {
            assert_eq!(default_max, old_max, "{set:?} pipelined vs old max");
        }
    }

    // 3. Direct coefficient boundary check (0 and Q - 1) for dot_poly_planes.
    let zero_poly = [0_i32; RING_DEGREE];
    let max_poly = [(Q - 1) as i32; RING_DEGREE];
    let max_planes = [[Q - 1; RING_DEGREE]; DEGREE];
    let mut s_zero = [0_u64; DEGREE];
    dot_poly_planes(&zero_poly, &max_planes, &mut s_zero);
    assert_eq!(s_zero, [0_u64; DEGREE]);
    let mut s_max = [0_u64; DEGREE];
    dot_poly_planes(&max_poly, &max_planes, &mut s_max);
    let want_poly_max = (RING_DEGREE as u64) * u64::from(Q - 1) * u64::from(Q - 1);
    assert_eq!(s_max, [want_poly_max; DEGREE]);

    // 4. Real SHAKE128 streams hitting a rejection in every position class
    //    0..56 and block-5 tail counts 0..=3, checked through the full
    //    pipelined per-key pass against old and portable.
    let params = SET.params();
    let mut seen_pos = [false; 56];
    let mut seen_b5_rem = [false; 4];
    let mut hit_pks: Vec<Vec<u8>> = Vec::new();
    let mut scan = Lcg(0x188_cafe_beef_0001);
    let mut attempts = 0_usize;
    while (!seen_pos.iter().all(|&x| x) || !seen_b5_rem.iter().all(|&x| x)) && attempts < 8_000 {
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
            let mut pk = vec![0_u8; params.public_key_bytes()];
            pk[..32].copy_from_slice(&rho);
            for b in &mut pk[32..] {
                *b = scan.word() as u8;
            }
            hit_pks.push(pk);
        }
        attempts += 1;
    }
    assert!(
        seen_pos.iter().all(|&x| x),
        "must cover rejections at all 56 block positions"
    );
    assert!(
        seen_b5_rem.iter().all(|&x| x),
        "must cover block-5 rejection counts 0..=3"
    );
    let shared = SharedVectors::new(
        SET,
        &rng.elements(params.k() * RING_DEGREE),
        &rng.elements(params.l() * RING_DEGREE),
    );
    let hit_refs: Vec<&[u8]> = hit_pks.iter().map(Vec::as_slice).collect();
    let mut ref_out = vec![[Ext6::ZERO; 2]; hit_refs.len()];
    let mut def_out = vec![[Ext6::ZERO; 2]; hit_refs.len()];
    shared
        .eval_keys_batch_portable(&hit_refs, &mut ref_out)
        .expect("portable position coverage");
    shared
        .eval_keys_batch(&hit_refs, &mut def_out)
        .expect("default position coverage");
    assert_eq!(
        def_out, ref_out,
        "default vs portable on all 56 rejection positions"
    );

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if wiring::has_sha3() {
        // The first pair of slot 0 uses the landed expansion. Replaying
        // every witness in slot 1 puts even entries 0 and 1 in the new
        // body. For ML-DSA-44 every pair except the starter must use it.
        let starter = rng.pk_bytes();
        let mut starter_out = [[Ext6::ZERO; 2]; 1];
        shared
            .eval_keys_batch_portable(&[starter.as_slice()], &mut starter_out)
            .unwrap();
        for (&key, &expected) in hit_refs.iter().zip(&ref_out) {
            let mut replay = [[Ext6::ONE; 2]; 2];
            neon::FUSED_T1_CALLS.with(|calls| calls.set(0));
            shared
                .eval_keys_batch(&[starter.as_slice(), key], &mut replay)
                .unwrap();
            assert_eq!(
                neon::FUSED_T1_CALLS.with(core::cell::Cell::get),
                params.k() * params.l() - 1,
                "slot 1 must run every fused pair"
            );
            assert_eq!(
                replay,
                [starter_out[0], expected],
                "slot 1 rejection replay"
            );
        }
    }

    let mut old_out = vec![[Ext6::ZERO; 2]; hit_refs.len()];
    if shared
        .try_eval_keys_batch_sha3(VerifierKernel::FusedFiveBlock, &hit_refs, &mut old_out)
        .expect("old position coverage")
    {
        assert_eq!(
            def_out, old_out,
            "pipelined vs old on all 56 rejection positions"
        );
    }

    // 5. Mutation control: flipping 1 bit in rho or t1, and probing the
    //    exact 476-element scalar/NEON split boundary (entry 1, slots 219
    //    and 220), must produce observable changes so equality checks can fail.
    let mut mutated = hit_pks[0].clone();
    mutated[0] ^= 1;
    let mut mut_out = [[Ext6::ZERO; 2]; 1];
    shared
        .eval_keys_batch(&[mutated.as_slice()], &mut mut_out)
        .expect("mutated seed");
    assert_ne!(mut_out[0][0], def_out[0][0], "seed flip must change d_z");
    assert_eq!(
        mut_out[0][1], def_out[0][1],
        "seed flip must not change d_c"
    );

    let mut split_shared = SharedVectors::new(
        SET,
        &vec![Ext6::ZERO; params.k() * RING_DEGREE],
        &vec![Ext6::ZERO; params.l() * RING_DEGREE],
    );
    split_shared.set_phi_weight(1, 0, 219, 1);
    split_shared.set_phi_weight(1, 1, 220, 1);
    let pair_refs = [hit_pks[0].as_slice(), hit_pks[1].as_slice()];
    let mut split_ref = [[Ext6::ZERO; 2]; 2];
    let mut split_def = [[Ext6::ZERO; 2]; 2];
    split_shared
        .eval_keys_batch_portable(&pair_refs, &mut split_ref)
        .expect("split portable");
    split_shared
        .eval_keys_batch(&pair_refs, &mut split_def)
        .expect("split default");
    assert_eq!(
        split_def, split_ref,
        "exact match across 219/220 scalar-NEON split"
    );
    assert!(
        split_def[0][0].words()[0] != 0 || split_def[0][0].words()[1] != 0,
        "boundary probe must observe non-zero coefficients at slots 219..=220"
    );
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[test]
fn full_overlap_t1_boundaries_match_portable() {
    let mut rng = Lcg(0x0241_abcd);
    for set in ParameterSet::ALL {
        let params = set.params();
        let shared = SharedVectors::new(
            set,
            &rng.elements(params.k() * RING_DEGREE),
            &rng.elements(params.l() * RING_DEGREE),
        );
        let pks: Vec<Vec<u8>> = (0..19)
            .map(|_| {
                (0..params.public_key_bytes())
                    .map(|_| rng.word() as u8)
                    .collect()
            })
            .collect();
        let refs: Vec<&[u8]> = pks.iter().map(Vec::as_slice).collect();
        let mut portable = vec![[Ext6::ZERO; 2]; refs.len()];
        shared
            .eval_keys_batch_portable(&refs, &mut portable)
            .expect("portable");

        let detected = wiring::has_sha3();
        assert_eq!(shared.aos.has_psi(), detected);
        let mut default_out = vec![[Ext6::ONE; 2]; refs.len()];
        neon::FUSED_T1_CALLS.with(|calls| calls.set(0));
        shared.eval_keys_batch(&refs, &mut default_out).unwrap();
        assert_eq!(default_out, portable, "{set:?} default vs portable");
        let expected_calls = if detected {
            2 * params.k() * refs.len() - refs.len().div_ceil(STREAM_TILE)
        } else {
            0
        };
        assert_eq!(
            neon::FUSED_T1_CALLS.with(core::cell::Cell::get),
            expected_calls
        );

        // Probe every t1 half-row boundary byte (start and end of each
        // 160-byte half-row) on key 0 (tile Pair 0 NEON path) and key 1
        // (overlapped scalar Block 0 + Parse 0 path).
        for key_idx in [0_usize, 1] {
            for half in 0..(2 * params.k()) {
                for edge in [0_usize, 155, 159] {
                    let mut mutated = pks.clone();
                    mutated[key_idx][32 + 160 * half + edge] ^= 0x80;
                    let mrefs: Vec<&[u8]> = mutated.iter().map(Vec::as_slice).collect();
                    let mut m_port = vec![[Ext6::ZERO; 2]; 2];
                    let mut m_def = vec![[Ext6::ONE; 2]; 2];
                    shared
                        .eval_keys_batch_portable(&mrefs[..2], &mut m_port)
                        .expect("mut portable");
                    shared
                        .eval_keys_batch(&mrefs[..2], &mut m_def)
                        .expect("mut default");
                    assert_eq!(
                        m_def, m_port,
                        "{set:?} key={key_idx} half={half} edge={edge}"
                    );
                    assert_ne!(
                        m_def[key_idx][1], portable[key_idx][1],
                        "{set:?} key={key_idx} half={half} edge={edge} must move d_c"
                    );
                    assert_eq!(
                        m_def[key_idx][0], portable[key_idx][0],
                        "{set:?} key={key_idx} half={half} edge={edge} must not move d_z"
                    );
                }
            }
        }
    }
}
