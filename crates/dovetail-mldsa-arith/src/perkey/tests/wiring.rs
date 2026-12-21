use super::*;
use dovetail_mldsa::primitives::test_utils::expand_matrix_with_usage_on;

const KERNELS: [VerifierKernel; 4] = [
    VerifierKernel::InterleavedPair,
    VerifierKernel::FusedFiveBlock,
    VerifierKernel::FusedFiveBlockVecT1,
    VerifierKernel::FusedFiveBlockPipelined,
];

pub(super) fn has_sha3() -> bool {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    let present = dovetail_keccak::Sha3Token::detect().is_some();
    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    let present = false;
    if std::env::var_os("DOVETAIL_REQUIRE_AARCH64_SHA3").is_some() {
        assert!(present, "gate requires the SHA3 kernels");
    }
    if std::env::var_os("DOVETAIL_REQUIRE_NO_SHA3").is_some() {
        assert!(!present, "gate requires portable fallback");
    }
    present
}

#[test]
fn verifier_batch_dispatch_and_tile_tails_match_portable() {
    let available = has_sha3();
    let mut rng = Lcg(505);
    let sentinel = [Ext6::ONE; 2];
    for set in ParameterSet::ALL {
        let params = set.params();
        let shared = SharedVectors::new(
            set,
            &rng.elements(params.k() * RING_DEGREE),
            &rng.elements(params.l() * RING_DEGREE),
        );
        let max_keys = 2 * STREAM_TILE + 1;
        let keys: Vec<Vec<u8>> = (0..max_keys)
            .map(|_| {
                (0..params.public_key_bytes())
                    .map(|_| rng.word() as u8)
                    .collect()
            })
            .collect();
        let keys: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        let mut reference = vec![sentinel; keys.len()];
        shared
            .eval_keys_batch_portable(&keys, &mut reference)
            .unwrap();
        // Cover every remainder modulo STREAM_TILE (0..=STREAM_TILE), plus
        // multi-tile odd/even tails.
        let mut sizes: Vec<usize> = (0..=STREAM_TILE).collect();
        sizes.extend([
            STREAM_TILE + 1,
            STREAM_TILE + 3,
            2 * STREAM_TILE - 1,
            2 * STREAM_TILE,
            max_keys,
        ]);
        for n in sizes {
            let mut out = vec![sentinel; n];
            shared.eval_keys_batch(&keys[..n], &mut out).unwrap();
            assert_eq!(out, reference[..n], "{set:?} default, {n} keys");
            for kernel in KERNELS {
                out.fill(sentinel);
                assert_eq!(
                    shared
                        .try_eval_keys_batch_sha3(kernel, &keys[..n], &mut out)
                        .unwrap(),
                    available
                );
                if available {
                    assert_eq!(out, reference[..n], "{set:?} {kernel:?}, {n} keys");
                } else {
                    assert!(out.iter().all(|&v| v == sentinel));
                }
            }
        }
    }
}

#[test]
fn all_selectable_kernels_match_portable_on_10001_keys_with_repeats() {
    // 10,001 keys (odd, > 10,000, non-zero remainder mod STREAM_TILE) with
    // deliberate repeated keys (adjacent duplicates, triple repeats, and
    // cross-tile repeats).
    const TOTAL_KEYS: usize = 10_001;

    let available = has_sha3();
    let params = SET.params();
    let mut rng = Lcg(10_001);
    let shared = SharedVectors::new(
        SET,
        &rng.elements(params.k() * RING_DEGREE),
        &rng.elements(params.l() * RING_DEGREE),
    );
    let unique_pool = 8_500_usize;
    let pool: Vec<Vec<u8>> = (0..unique_pool)
        .map(|_| {
            (0..params.public_key_bytes())
                .map(|_| rng.word() as u8)
                .collect()
        })
        .collect();
    let refs: Vec<&[u8]> = (0..TOTAL_KEYS)
        .map(|i| {
            let idx = if i % 7 == 0 {
                (i / 7) % 19
            } else if i % 13 == 1 && i > 0 {
                (i - 1) % unique_pool
            } else {
                i % unique_pool
            };
            pool[idx].as_slice()
        })
        .collect();

    let sentinel = [Ext6::ONE; 2];
    let mut reference = vec![sentinel; TOTAL_KEYS];
    shared
        .eval_keys_batch_portable(&refs, &mut reference)
        .unwrap();

    let mut default_out = vec![sentinel; TOTAL_KEYS];
    shared.eval_keys_batch(&refs, &mut default_out).unwrap();
    assert_eq!(default_out, reference, "default vs portable on 10,001 keys");

    for kernel in KERNELS {
        let mut out = vec![sentinel; TOTAL_KEYS];
        assert_eq!(
            shared
                .try_eval_keys_batch_sha3(kernel, &refs, &mut out)
                .unwrap(),
            available
        );
        if available {
            assert_eq!(out, reference, "{kernel:?} vs portable on 10,001 keys");
        } else {
            assert!(out.iter().all(|&v| v == sentinel));
        }
    }

    // Repeated keys across every tail size modulo STREAM_TILE (including single
    // key and every odd count).
    for n in 1..=(STREAM_TILE + 1) {
        let rep: Vec<&[u8]> = (0..n).map(|i| pool[i % 3].as_slice()).collect();
        let mut rep_ref = vec![sentinel; n];
        shared.eval_keys_batch_portable(&rep, &mut rep_ref).unwrap();
        let mut rep_default = vec![sentinel; n];
        shared.eval_keys_batch(&rep, &mut rep_default).unwrap();
        assert_eq!(rep_default, rep_ref, "repeated default tail n={n}");
        for kernel in KERNELS {
            let mut rep_out = vec![sentinel; n];
            assert_eq!(
                shared
                    .try_eval_keys_batch_sha3(kernel, &rep, &mut rep_out)
                    .unwrap(),
                available
            );
            if available {
                assert_eq!(rep_out, rep_ref, "repeated {kernel:?} tail n={n}");
            } else {
                assert!(rep_out.iter().all(|&v| v == sentinel));
            }
        }
    }
}

#[test]
fn exact_rejection_boundaries() {
    for (value, expected) in [(Q - 1, Some(Q - 1)), (Q, None), ((1 << 23) - 1, None)] {
        for high_bit in [0, 1 << 23] {
            let [lo, mid, hi, _] = (value | high_bit).to_le_bytes();
            assert_eq!(
                dovetail_mldsa::public::uniform_residue([lo, mid, hi]),
                expected
            );
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        use dovetail_mldsa::primitives::test_utils::append_ntt_block;
        use dovetail_mldsa::primitives::test_utils::poly;

        let boundary_vals: [u32; 6] = [
            Q - 1,
            (Q - 1) | (1 << 23),
            Q,
            Q | (1 << 23),
            (1 << 23) - 1,
            ((1 << 23) - 1) | (1 << 23),
        ];
        let mut bytes0 = [0_u8; SHAKE128_RATE_BYTES];
        let mut bytes1 = [0_u8; SHAKE128_RATE_BYTES];
        for pos in 0..56 {
            let v0 = boundary_vals[pos % boundary_vals.len()];
            let v1 = boundary_vals[(pos + 3) % boundary_vals.len()];
            bytes0[3 * pos..3 * pos + 3].copy_from_slice(&v0.to_le_bytes()[..3]);
            bytes1[3 * pos..3 * pos + 3].copy_from_slice(&v1.to_le_bytes()[..3]);
        }
        let words0: [u64; 21] = core::array::from_fn(|w| {
            u64::from_le_bytes(bytes0[8 * w..8 * w + 8].try_into().unwrap())
        });
        let words1: [u64; 21] = core::array::from_fn(|w| {
            u64::from_le_bytes(bytes1[8 * w..8 * w + 8].try_into().unwrap())
        });
        let mut rate_pair = [0_u64; 42];
        for w in 0..21 {
            rate_pair[2 * w] = words0[w];
            rate_pair[2 * w + 1] = words1[w];
        }
        let mut poly0 = [-1_i32; RING_DEGREE];
        let mut poly1 = [-1_i32; RING_DEGREE];
        let f0 = neon::consume_interleaved_lane_to_poly_neon::<0>(&rate_pair, &mut poly0, 0);
        let f1 = neon::consume_interleaved_lane_to_poly_neon::<1>(&rate_pair, &mut poly1, 0);
        let mut want0 = poly([-1_i32; RING_DEGREE]);
        let mut want1 = poly([-1_i32; RING_DEGREE]);
        let mut wf0 = 0_usize;
        let mut wf1 = 0_usize;
        append_ntt_block(&mut want0, &mut wf0, &bytes0);
        append_ntt_block(&mut want1, &mut wf1, &bytes1);
        assert_eq!(f0, wf0);
        assert_eq!(f1, wf1);
        assert_eq!(poly0, *want0.coeffs());
        assert_eq!(poly1, *want1.coeffs());
        assert!(poly0[..f0].iter().all(|&c| c == (Q - 1) as i32));
        assert!(poly1[..f1].iter().all(|&c| c == (Q - 1) as i32));
    }
}

/// Search the supplied finite set of seeds with the portable expansion and
/// its actual per-entry block counts. Only an admitted matrix counts as a hit.
fn search_sixth<B: Backend>(
    seeds: impl IntoIterator<Item = [u8; 32]>,
) -> Option<([u8; 32], usize)> {
    let params = SET.params();
    let mut matrix = vec![[0; RING_DEGREE]; params.k() * params.l()];
    let mut entries: Vec<_> = matrix.iter_mut().collect();
    for rho in seeds {
        if let Ok(usage) = expand_matrix_with_usage_on::<B>(params, &rho, &mut entries) {
            if let Some(entry) = usage.continuation_entry() {
                return Some((rho, entry));
            }
        }
    }
    None
}

/// A streamed dot can conceal coefficient errors by cancellation. Six basis
/// weights expose six individual coefficients in `d_z`. Move them through the
/// entire row-major matrix and compare each output coordinate to the portable
/// expansion. This invokes the same batch loops used by the verifier.
fn compare_every_coefficient<B: Backend>(
    rhos: &[[u8; 32]],
    evaluate: impl Fn(VerifierKernel, &SharedVectors, &[&[u8]], &mut [[Ext6; 2]]) -> Result<()>,
) {
    let params = SET.params();
    let cells = params.k() * params.l();
    let keys: Vec<Vec<u8>> = rhos
        .iter()
        .map(|rho| {
            let mut key = vec![0; params.public_key_bytes()];
            key[..32].copy_from_slice(rho);
            key
        })
        .collect();
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let mut matrices = vec![[0; RING_DEGREE]; keys.len() * cells];
    let mut entries: Vec<_> = matrices.iter_mut().collect();
    for verdict in expand_matrices_with_usage_on::<B>(params, rhos, &mut entries) {
        verdict.unwrap();
    }

    let mut shared = SharedVectors::new(
        SET,
        &vec![Ext6::ZERO; params.k() * RING_DEGREE],
        &vec![Ext6::ZERO; params.l() * RING_DEGREE],
    );
    // The scripted adapter can drive the pipelined schedule on a CPU
    // without SHA3. Only that case needs the missing half-row table.
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    if !shared.aos.has_psi() {
        shared.aos.set_psi(&shared.psi);
    }
    let mut out = vec![[Ext6::ZERO; 2]; keys.len()];
    for first in (0..cells * RING_DEGREE).step_by(DEGREE) {
        let basis = (first..(first + DEGREE).min(cells * RING_DEGREE)).enumerate();
        for (coord, pos) in basis.clone() {
            shared.set_phi_weight(pos / RING_DEGREE, coord, pos % RING_DEGREE, 1);
        }
        for kernel in KERNELS {
            out.fill([Ext6::ONE; 2]);
            evaluate(kernel, &shared, &refs, &mut out).unwrap();
            for (key, dots) in out.iter().enumerate() {
                let mut want = [0; DEGREE];
                for (coord, pos) in basis.clone() {
                    want[coord] =
                        matrices[key * cells + pos / RING_DEGREE][pos % RING_DEGREE] as u32;
                }
                assert_eq!(
                    dots[0].words(),
                    want,
                    "{kernel:?}, key {key}, first slot {first}"
                );
                assert_eq!(dots[1], Ext6::ZERO);
            }
        }
        for (coord, pos) in basis {
            shared.set_phi_weight(pos / RING_DEGREE, coord, pos % RING_DEGREE, 0);
        }
    }
}

#[test]
fn real_seeds_all_kernels_all_matrix_coefficients() {
    let mut rng = Lcg(1_313);
    let mut rhos: Vec<[u8; 32]> = (0_u8..65)
        .map(|index| {
            let mut seed = core::array::from_fn(|_| rng.word() as u8);
            seed[0] = index;
            seed
        })
        .collect();
    // An independently supplied natural witness must pass the ordinary budget
    // with exactly one continuation. Include it in a pair and a tail.
    if let Some(hex) = std::env::var_os("DOVETAIL_SIXTH_BLOCK_RHO") {
        let hex = hex.to_str().expect("hexadecimal seed");
        assert!(hex.is_ascii() && hex.len() == 64);
        let rho = core::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
        assert!(
            search_sixth::<TestWidth1>([rho]).is_some(),
            "supplied rho needs no admissible sixth block"
        );
        rhos.extend([rho; 3]);
    }
    match search_sixth::<TestWidth1>(rhos.iter().copied()) {
        Some((rho, entry)) => eprintln!("natural sixth block: rho={rho:02x?}, entry={entry}"),
        None => eprintln!(
            "no natural sixth block in {} distinct SHAKE128 seeds",
            rhos.len()
        ),
    }
    if has_sha3() {
        compare_every_coefficient::<TestWidth1>(&rhos, |kernel, shared, keys, out| {
            assert!(shared.try_eval_keys_batch_sha3(kernel, keys, out)?);
            Ok(())
        });
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod scripted {
    use super::*;
    use crate::perkey::neon::MatrixStreams;
    use dovetail_keccak::InterleavedStatePair;
    use dovetail_mldsa::primitives::test_utils::append_ntt_block;
    use dovetail_mldsa::primitives::test_utils::poly;

    type Reference = CraftedWidth<hybrid_array::typenum::U1>;

    #[derive(Clone, Copy)]
    struct Script;

    fn step_interleaved(words: &mut [u64; 50]) {
        for lane in 0..2 {
            let mut state = core::array::from_fn(|w| words[2 * w + lane]);
            scripted_mask_permute_one(&mut state);
            for (w, value) in state.into_iter().enumerate() {
                words[2 * w + lane] = value;
            }
        }
    }

    impl MatrixStreams for Script {
        fn first_pair(
            self,
            state: &mut InterleavedStatePair,
            seeds: [&[u64; 4]; 2],
            suffixes: [u64; 2],
        ) {
            state.0.fill(0);
            for lane in 0..2 {
                for (w, &value) in seeds[lane].iter().enumerate() {
                    state.0[2 * w + lane] = value;
                }
                state.0[8 + lane] = suffixes[lane];
                state.0[40 + lane] = 1 << 63;
            }
            self.next_pair(state);
        }

        fn next_pair(self, state: &mut InterleavedStatePair) {
            step_interleaved(&mut state.0);
        }

        fn first_five(
            self,
            seeds: [&[u64; 4]; 2],
            suffixes: [u64; 2],
            polys: [&mut Coefficients; 2],
            overflow: &mut InterleavedStatePair,
        ) -> [usize; 2] {
            let mut state = InterleavedStatePair([0; 50]);
            let mut result = [poly([0; RING_DEGREE]), poly([0; RING_DEGREE])];
            let mut filled = [0; 2];
            self.first_pair(&mut state, seeds, suffixes);
            for block in 0..MATRIX_BLOCKS_PER_ENTRY {
                if block != 0 {
                    self.next_pair(&mut state);
                }
                for lane in 0..2 {
                    let mut rate = [0; SHAKE128_RATE_BYTES];
                    for (w, bytes) in rate.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                        bytes.copy_from_slice(&state.0[2 * w + lane].to_le_bytes());
                    }
                    append_ntt_block(&mut result[lane], &mut filled[lane], &rate);
                }
            }
            for (lane, poly) in polys.into_iter().enumerate() {
                // A stale suffix must be observable if production skips the refill.
                poly.fill(-1);
                poly[..filled[lane]].copy_from_slice(&result[lane].coeffs()[..filled[lane]]);
            }
            if filled != [RING_DEGREE; 2] {
                *overflow = state;
            }
            filled
        }

        fn first_five_and_dot_prev(
            self,
            seeds: [&[u64; 4]; 2],
            suffixes: [u64; 2],
            polys: [&mut Coefficients; 2],
            overflow: &mut InterleavedStatePair,
            prev_polys: &[Coefficients; 2],
            prev_weights: &[[[u32; DEGREE]; RING_DEGREE]; 2],
            prev_sums: &mut [u64; DEGREE],
        ) -> [usize; 2] {
            for idx in 0..dovetail_keccak::Sha3Token::PIPELINED_DOT_COEFFS {
                let lane = idx / RING_DEGREE;
                let slot = idx % RING_DEGREE;
                let c = u64::from(prev_polys[lane][slot] as u32);
                for (acc, &w) in prev_sums.iter_mut().zip(&prev_weights[lane][slot]) {
                    *acc += c * u64::from(w);
                }
            }
            self.first_five(seeds, suffixes, polys, overflow)
        }

        fn first_five_and_dot_prev_and_t1(
            self,
            seeds: [&[u64; 4]; 2],
            suffixes: [u64; 2],
            polys: [&mut Coefficients; 2],
            overflow: &mut InterleavedStatePair,
            prev_polys: &[Coefficients; 2],
            prev_weights: &[[[u32; DEGREE]; RING_DEGREE]; 2],
            prev_sums: &mut [u64; DEGREE],
            t1_packed: &[u8; 160],
            t1_weights: &[[u32; DEGREE]; RING_DEGREE / 2],
            t1_sums: &mut [u64; DEGREE],
        ) -> [usize; 2] {
            for lane in 0..2 {
                for slot in 0..RING_DEGREE {
                    let c = u64::from(prev_polys[lane][slot] as u32);
                    for (acc, &w) in prev_sums.iter_mut().zip(&prev_weights[lane][slot]) {
                        *acc += c * u64::from(w);
                    }
                }
            }
            for (grp, chunk) in t1_packed.as_chunks::<5>().0.iter().enumerate() {
                let g =
                    u64::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], 0, 0, 0]);
                for sub in 0..4 {
                    let c = (g >> (10 * sub)) & 0x3ff;
                    for (acc, &w) in t1_sums.iter_mut().zip(&t1_weights[4 * grp + sub]) {
                        *acc += c * u64::from(w);
                    }
                }
            }
            self.first_five(seeds, suffixes, polys, overflow)
        }
    }

    fn seed(mask: u16, extra: u8) -> [u8; 32] {
        let mut rho = [0; 32];
        rho[..2].copy_from_slice(&mask.to_le_bytes());
        rho[2] = extra;
        rho
    }

    /// Read both cases from the Keccak test's `write_refill_case`. Reject
    /// missing, partial, reordered or extra data. The expected sixth state
    /// comes from the scalar specification, never from the exported words.
    #[test]
    #[ignore = "requires the conditioned DOVETAIL_FUSED_REFILL_EXPORT from the Keccak test"]
    fn conditioned_fifth_state_drives_production_refill() {
        use std::io::Read;

        let token = dovetail_keccak::Sha3Token::detect().expect("refill requires SHA3");
        let path = std::env::var_os("DOVETAIL_FUSED_REFILL_EXPORT").expect("refill fixture");
        let bytes = std::fs::read(path).expect("read conditioned export");
        let mut input = bytes.as_slice();
        for short in 0..2 {
            let mut word = [0; 8];
            input.read_exact(&mut word).unwrap();
            let packed = u64::from_le_bytes(word);
            let filled = [(packed & 0xffff_ffff) as usize, (packed >> 32) as usize];
            assert!(filled[short] < RING_DEGREE);
            assert_eq!(filled[1 - short], RING_DEGREE);
            let mut overflow = InterleavedStatePair(core::array::from_fn(|_| {
                input.read_exact(&mut word).unwrap();
                u64::from_le_bytes(word)
            }));
            let mut polys = [[0; RING_DEGREE]; 2];
            let mut expected = [[0; RING_DEGREE]; 2];
            let mut sixth = [0; 50];
            for lane in 0..2 {
                for c in &mut polys[lane] {
                    let mut slot = [0; 4];
                    input.read_exact(&mut slot).unwrap();
                    *c = i32::from_le_bytes(slot);
                }
                let mut rate = [0; SHAKE128_RATE_BYTES];
                for w in 0..25 {
                    input.read_exact(&mut word).unwrap();
                    sixth[2 * w + lane] = u64::from_le_bytes(word);
                    if w < RATE_WORDS {
                        rate[8 * w..8 * w + 8].copy_from_slice(&word);
                    }
                }
                let mut poly = poly(polys[lane]);
                let mut count = filled[lane];
                if lane == short {
                    assert!(poly.coeffs()[count..].iter().all(|&c| c == -1));
                    append_ntt_block(&mut poly, &mut count, &rate);
                }
                assert_eq!(count, RING_DEGREE);
                expected[lane] = *poly.coeffs();
            }
            let counts =
                neon::refill_fused_t1_pair(token, polys.each_mut(), &mut overflow, filled).unwrap();
            let mut blocks = [5; 2];
            blocks[short] = 6;
            assert_eq!(counts, blocks);
            assert_eq!(overflow.0, sixth, "one permutation, short lane {short}");
            assert_eq!(polys, expected, "production refill, short lane {short}");
        }
        assert_eq!(input.len(), 0);
    }

    #[test]
    fn sixth_block_supplies_the_last_coefficient() {
        let (rho, entry) = search_sixth::<Reference>((0..=u16::MAX).map(|mask| seed(mask, 1)))
            .expect("the scripted search must produce an admitted six-block matrix");
        assert_eq!(entry, 0);
        // Each five-block prefix supplies 5 * 51 = 255 coefficients at its
        // delayed entry. The sixth block starts with Q - 1.
        let params = SET.params();
        let mut matrix = vec![[0; RING_DEGREE]; params.k() * params.l()];
        let usage = expand_matrix_with_usage_on::<Reference>(
            params,
            &rho,
            &mut matrix.iter_mut().collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(usage.blocks()[entry], 6);
        assert_eq!(matrix[entry][RING_DEGREE - 1], (Q - 1) as i32);

        // Single-key sixth-block path (even and odd entry parity).
        for single in [[rho], [seed(1 << 1, 1)]] {
            compare_every_coefficient::<Reference>(&single, |kernel, shared, keys, out| {
                neon::eval_verifier_batch(kernel, Script, shared, keys, out)
            });
        }

        // Odd key count: exercises both pair lanes, both adjacent-entry
        // parities in FusedFiveBlock, and the odd single-key tail.
        let rhos = [
            rho,
            seed(1 << 1, 1),
            seed(1 << 15, 1),
            rho,
            seed(0, 0),
            rho,
            seed(1 << 15, 1),
        ];
        compare_every_coefficient::<Reference>(&rhos, |kernel, shared, keys, out| {
            neon::eval_verifier_batch(kernel, Script, shared, keys, out)
        });
    }

    #[test]
    fn verifier_refuses_a_second_continuation_or_short_sixth_block() {
        let params = SET.params();
        let mut rng = Lcg(505);
        let mut shared = SharedVectors::new(
            SET,
            &rng.elements(params.k() * RING_DEGREE),
            &rng.elements(params.l() * RING_DEGREE),
        );
        if !shared.aos.has_psi() {
            shared.aos.set_psi(&shared.psi);
        }
        let sentinel = [Ext6::ONE; 2];
        // seed(0b0011, 1): two entries in the same fused pair (0, 1) need block 6.
        // seed(0b0101, 1): two entries in different pairs (0, 2) need block 6.
        // Either entry of the pair can still be short after block 6.
        for bad in [
            seed(0b0011, 1),
            seed(0b0101, 1),
            seed(0b0001, 2),
            seed(0b0010, 2),
        ] {
            for batch_len in [1_usize, 3, STREAM_TILE] {
                let mut indices = vec![0];
                if batch_len > 1 {
                    indices.push(1);
                    indices.push(batch_len - 1);
                }
                for index in indices {
                    let mut keys = vec![vec![0; params.public_key_bytes()]; batch_len];
                    keys[index][..32].copy_from_slice(&bad);
                    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                    let mut malformed = refs.clone();
                    malformed[batch_len - 1] = &[];
                    let length = Error::InvalidLength {
                        what: "public key",
                        expected: params.public_key_bytes(),
                        got: 0,
                    };
                    let untouched = vec![sentinel; batch_len];
                    for (batch, error) in [(&refs, Error::MatrixCapacity), (&malformed, length)] {
                        let mut reference = untouched.clone();
                        let expected =
                            shared.eval_keys_batch_on::<Reference>(batch, &mut reference);
                        assert_eq!(expected, Err(error));
                        assert_eq!(reference, untouched, "portable published a refused tile");
                        for kernel in KERNELS {
                            let mut out = untouched.clone();
                            let actual =
                                neon::eval_verifier_batch(kernel, Script, &shared, batch, &mut out);
                            assert_eq!(
                                actual, expected,
                                "{kernel:?} seed={bad:?} key={index} n={batch_len}"
                            );
                            assert_eq!(out, reference, "{kernel:?} published a refused tile");
                        }
                    }
                }
            }
        }
    }
}
