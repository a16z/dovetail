use super::reference::{
    assert_prover_matches_reference, ext6_mul_ref, extract_transformed_key_unpacked,
};
use super::*;

#[path = "prepared_checks.rs"]
mod prepared_checks;
#[path = "fold_round_trips.rs"]
mod round_trips;

use prepared_checks::{check_compact_enumeration, check_dead_backing, check_first_reduction};
use round_trips::{
    check_draw_live_rows, check_prepared_terminals, check_signed_claim, check_signed_replay,
};

#[test]
fn y_cell_residue_matches_i64_rem_euclid_across_ranges() {
    let gamma2 = i64::from(PARAMETER_SET.params().gamma2());
    let q = i64::from(Q);
    let reference = |high: i8, step: i8, sign: i8, low: i32, wrap: i8| -> i32 {
        let v = 2 * gamma2 * (i64::from(high) - i64::from(step))
            + gamma2 * i64::from(sign)
            + i64::from(low)
            - i64::from(wrap)
            + (1 - gamma2);
        v.rem_euclid(q) as i32
    };

    // Row 17 bound for honest low in [0, 95_231] and arbitrary i8 parts:
    //   max |v| <= 190_464 * 255 + 95_232 * 128 + 128 + 95_231 + 95_231 = 60_948_606 < 2^31.
    let honest_bound = 60_853_375_i64 + 95_231;
    let mut max_abs_v = 0_i64;

    for high in [0_i8, 1, 22, 43, 63, -128, 127] {
        for step in [-1_i8, 0, 1, -128, 127] {
            for sign in [0_i8, 1, -128, 127] {
                for low in [
                    0_i32,
                    1,
                    95_230,
                    95_231,
                    -95_231,
                    1_000_000_000,
                    -1_000_000_000,
                ] {
                    for wrap in [-1_i8, 0, 1, -128, 127] {
                        let v = 2 * gamma2 * (i64::from(high) - i64::from(step))
                            + gamma2 * i64::from(sign)
                            + i64::from(low)
                            - i64::from(wrap)
                            + (1 - gamma2);
                        if (0..=95_231).contains(&low) {
                            max_abs_v = max_abs_v.max(v.abs());
                        }
                        let got = y_cell_residue::<MlDsa44>(high, step, sign, low, wrap);
                        let want = reference(high, step, sign, low, wrap);
                        assert_eq!(
                            got, want,
                            "high={high} step={step} sign={sign} low={low} wrap={wrap}"
                        );
                    }
                }
            }
        }
    }
    assert!(
        max_abs_v >= honest_bound / 2,
        "max |v| = {max_abs_v} must reach at least half of row 17 honest bound {honest_bound}"
    );
}

#[test]
fn fold_block_wide_matches_reference_and_hits_16_term_bound() {
    // Row 10 bound: 4M-term sum acc[s] = sum_{m<M, row<4} lam_fold[m][row][k][s] * polys[m][row][s]
    //   For M = 4: 16 terms:
    //   unpacked 24-bit bound: 16 * (q - 1) * (2^24 - 1) = 2_249_600_755_392_512 < 2^51 < 2^55.
    //   canonical bound:       16 * (q - 1)^2            = 1_123_701_957_350_744 < 2^50 < 2^55.
    let q64 = u64::from(Q);
    let terms = (MODULE_K * WIDE_FOLD) as u64;
    let row10_bound = terms * (q64 - 1) * ((1_u64 << 24) - 1);
    assert!(row10_bound < (1_u64 << 55));

    let top = Ext6::new([Q - 1; DEGREE]).expect("canonical");
    let lam_elems = vec![top; MODULE_K * RING_DEGREE];
    let lam_one = PreparedLambda::new(MODULE_K, &lam_elems);
    let lam_fold: [PreparedLambda; WIDE_FOLD] = core::array::from_fn(|_| lam_one.clone());

    for word_val in [Q - 1, (1_u32 << 24) - 1] {
        let polys = [[[word_val; RING_DEGREE]; MODULE_K]; WIDE_FOLD];
        let reached = terms * (q64 - 1) * u64::from(word_val);
        if word_val == (1_u32 << 24) - 1 {
            assert!(
                reached >= row10_bound / 2,
                "must reach at least half of row 10 bound"
            );
        }
        for negate in [false, true] {
            let mut dst: [Vec<u32>; DEGREE] = core::array::from_fn(|_| vec![0_u32; RING_DEGREE]);
            {
                let mut dst_refs: [&mut [u32]; DEGREE] = dst.each_mut().map(Vec::as_mut_slice);
                fold_block_wide(&polys, &lam_fold, top, negate, &mut dst_refs);
            }

            // Reference: exact element arithmetic per term without delayed sums.
            let mut sum = Ext6::ZERO;
            for _ in 0..terms {
                sum = sum + ext6_mul_ref(top, Ext6::from_base(word_val % Q));
            }
            if negate {
                sum = Ext6::ZERO - sum;
            }
            let want = ext6_mul_ref(sum, top);
            for s in 0..RING_DEGREE {
                let got = Ext6::new(core::array::from_fn(|k| dst[k][s])).expect("canonical");
                assert_eq!(got, want, "word={word_val} negate={negate} slot={s}");
            }
        }
    }
}

#[test]
#[allow(
    clippy::bool_to_int_with_if,
    reason = "the branch states the pattern under test"
)]
#[allow(clippy::implicit_clone, reason = "the copy of the bytes is intended")]
fn native_sumcheck_max_magnitude_witness_and_delayed_sum_bounds() {
    use dovetail_mldsa::hoisted::ExpandedVerifyingKey;

    // Build 3 deterministic valid public keys (non-full 4-key batch of 3).
    let pks: Vec<Vec<u8>> = (0..3_u64)
        .map(|k| {
            let mut seed = [0_u8; 32];
            seed[..8].copy_from_slice(&(k + 5001).to_le_bytes());
            keygen_internal(PARAMETER_SET, &seed).0.to_vec()
        })
        .collect();
    let own_keys: Vec<RecordKey<'_>> = pks.iter().map(|pk| RecordKey::Own(pk.as_slice())).collect();

    // Case A: 512 records (= BIND_TASK_RECORDS) with witness cells chosen within
    // admitted format ranges to drive every NTT slot of z^ and c^ to q - 1 and
    // every y_cell_residue to q - 1:
    //   - z_poly = [-1, 0, ..., 0] (|z| <= 1 <= 131_072) -> slot_residues == [q - 1; 256]
    //   - c_poly = [-1, 0, ..., 0] (|c| <= 1)            -> slot_residues == [q - 1; 256]
    //   - (high=0, step=0, sign=0, low=95_230, wrap=0)   -> y_cell_residue == q - 1
    let records = BIND_TASK_RECORDS;
    let owners: Vec<usize> = (0..records).map(|i| i % 3).collect();
    let mut z = vec![0_i32; records * CELLS_PER_RECORD];
    let mut challenge = vec![0_i8; records * RING_DEGREE];
    for rec in 0..records {
        for blk in 0..MODULE_K {
            z[rec * CELLS_PER_RECORD + blk * RING_DEGREE] = -1;
        }
        challenge[rec * RING_DEGREE] = -1;
    }
    let low = vec![95_230_i32; records * CELLS_PER_RECORD];
    let sign = vec![0_i8; records * CELLS_PER_RECORD];
    let step = vec![0_i8; records * CELLS_PER_RECORD];
    let wrap = vec![0_i8; records * CELLS_PER_RECORD];
    let high = vec![0_i8; records * CELLS_PER_RECORD];

    assert_eq!(
        y_cell_residue::<MlDsa44>(0, 0, 0, 95_230, 0),
        (Q - 1) as i32
    );
    let mut z_check = [0_i32; RING_DEGREE];
    z_check[0] = -1;
    assert_eq!(slot_residues(&z_check), [Q - 1; RING_DEGREE]);

    let wit_a = NativeWitness {
        z: &z,
        low: &low,
        sign: &sign,
        step: &step,
        wrap: &wrap,
        high: &high,
        challenge: &challenge,
    };
    assert_prover_matches_reference("max-ntt-512", records, &own_keys, &owners, &wit_a, true);

    // Verify bound reach (>= half of each bound) for rows 11, 13, 14, 15:
    let q64 = u64::from(Q);
    // Row 11 (eval_quad 5-term acc): canonical bound 5 * (q - 1)^2 < 2^48.4 < 2^55.
    let row11_bound = 5 * (q64 - 1) * (q64 - 1);
    let exp0 = ExpandedVerifyingKey::new(PARAMETER_SET, &pks[0]).expect("expand");
    let (mat0, vec0) = extract_transformed_key_unpacked(exp0.transformed_key());
    let mut max_row11 = 0_u64;
    for row in 0..MODULE_K {
        for s in 0..RING_DEGREE {
            let mut acc = 0_u64;
            for col in 0..MODULE_K {
                acc += u64::from(mat0[row * MODULE_K + col][s]) * (q64 - 1);
            }
            let neg_t = u64::from(sub_residues(0, vec0[row][s]));
            acc += neg_t * (q64 - 1);
            max_row11 = max_row11.max(acc);
        }
    }
    assert!(
        max_row11 >= row11_bound / 2,
        "row 11 max {max_row11} must reach at least half of {row11_bound}"
    );

    // Row 13 (eval_quad dot_poly_planes, 4 * 256 terms):
    //   bound = 4 * 256 * (q - 1)^2 = 71_916_925_270_447_616 < 2^56 < 2^64.
    let row13_bound = 4 * (RING_DEGREE as u64) * (q64 - 1) * (q64 - 1);
    let v_max = [(Q - 1) as i32; RING_DEGREE];
    let planes_max = [[Q - 1; RING_DEGREE]; DEGREE];
    let mut dot_sums = [0_u64; DEGREE];
    for _ in 0..MODULE_K {
        dot_poly_planes(&v_max, &planes_max, &mut dot_sums);
    }
    for &s in &dot_sums {
        assert_eq!(s, row13_bound);
    }
    assert!(dot_sums[0] >= row13_bound / 2);

    // Rows 14 and 15 (transforms dot_poly_planes & bind_chunk over 512 records):
    // Replay the same transcript draws used in max-ntt-512 to check actual sums reached.
    let mut ch_check = new_prover_channel(DOMAIN, b"max-ntt-512").expect("ch");
    let out_check =
        prove_raw_native_sumcheck::<MlDsa44, { MlDsa44::K }, { MlDsa44::CELLS_PER_RECORD }>(
            &mut ch_check,
            records,
            &own_keys,
            &owners,
            &wit_a,
            NativeFault::AllowUnsatisfied,
        )
        .expect("prove check");
    // Row 14: 4 * 256 products of (q - 1) * transposed(lambda)[c][j], bound = 4 * 256 * (q - 1)^2.
    let mut row14_sums = [0_u64; DEGREE];
    for blk in 0..MODULE_K {
        let t_vec = transposed(&out_check.draws.lambda[blk * RING_DEGREE..(blk + 1) * RING_DEGREE]);
        for elem in &t_vec {
            let words = elem.words();
            for c in 0..DEGREE {
                row14_sums[c] += (q64 - 1) * u64::from(words[c]);
            }
        }
    }
    let max_row14 = row14_sums.into_iter().max().expect("nonempty");
    assert!(
        max_row14 >= row13_bound / 2,
        "row 14 max {max_row14} must reach at least half of {row13_bound}"
    );
    // Row 15: bind_chunk accumulates 512 records of weight[k] * (q - 1),
    //   bound = 512 * (q - 1)^2 = 35_958_462_635_223_808 < 2^55 < 2^64.
    let row15_bound = (BIND_TASK_RECORDS as u64) * (q64 - 1) * (q64 - 1);
    let eq_r = &out_check.record_weights;
    let mut row15_sums = [0_u64; DEGREE];
    for &w in eq_r {
        let words = w.words();
        for k in 0..DEGREE {
            row15_sums[k] += u64::from(words[k]) * (q64 - 1);
        }
    }
    let max_row15 = row15_sums.into_iter().max().expect("nonempty");
    assert!(
        max_row15 >= row15_bound / 2,
        "row 15 max {max_row15} must reach at least half of {row15_bound}"
    );

    // Case B: largest admitted integer magnitudes in every witness position
    // (z = +/-131_072, challenge = +/-1, y at extreme high/step/sign/low/wrap),
    // verified byte-equal against slow reference.
    let recs_b = 8_usize;
    let owners_b: Vec<usize> = (0..recs_b).map(|i| i % 3).collect();
    let z_limit = RESPONSE_LIMIT as i32;
    let z_b: Vec<i32> = (0..recs_b * CELLS_PER_RECORD)
        .map(|i| if i % 2 == 0 { z_limit } else { -z_limit })
        .collect();
    let c_b: Vec<i8> = (0..recs_b * RING_DEGREE)
        .map(|i| if i % 2 == 0 { 1 } else { -1 })
        .collect();
    let high_b: Vec<i8> = (0..recs_b * CELLS_PER_RECORD)
        .map(|i| if i % 2 == 0 { 43 } else { 0 })
        .collect();
    let step_b: Vec<i8> = (0..recs_b * CELLS_PER_RECORD)
        .map(|i| if i % 2 == 0 { -1 } else { 1 })
        .collect();
    let sign_b: Vec<i8> = (0..recs_b * CELLS_PER_RECORD)
        .map(|i| if i % 2 == 0 { 1 } else { 0 })
        .collect();
    let low_b: Vec<i32> = (0..recs_b * CELLS_PER_RECORD)
        .map(|i| if i % 2 == 0 { 95_231 } else { 0 })
        .collect();
    let wrap_b: Vec<i8> = (0..recs_b * CELLS_PER_RECORD)
        .map(|i| if i % 2 == 0 { -1 } else { 1 })
        .collect();
    let wit_b = NativeWitness {
        z: &z_b,
        low: &low_b,
        sign: &sign_b,
        step: &step_b,
        wrap: &wrap_b,
        high: &high_b,
        challenge: &c_b,
    };
    assert_prover_matches_reference("max-int-mag-8", recs_b, &own_keys, &owners_b, &wit_b, true);
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[test]
fn wide_round_kernels_at_every_supported_level_match_the_portable_forms() {
    use dovetail_mldsa_arith::extension::x86_rt::{at, Checked, Level};

    fn fold_agrees(
        want: &[Vec<u32>; DEGREE],
        kernel: impl FnOnce(&mut [&mut [u32]; DEGREE]),
    ) -> bool {
        let mut got: [Vec<u32>; DEGREE] = core::array::from_fn(|_| vec![0; RING_DEGREE]);
        kernel(&mut got.each_mut().map(Vec::as_mut_slice));
        got == *want
    }

    let mut lcg = Lcg(0x2930_0008);
    let found: Vec<Checked> = Level::ALL.into_iter().filter_map(Checked::new).collect();
    println!(
        "x86_rt: wide round of the native quotient: {} levels checked of {}",
        found.len(),
        Level::ALL.len()
    );
    match std::env::var("DOVETAIL_REQUIRE_X86_LEVELS").as_deref() {
        Ok("1") => {
            assert_eq!(
                found.len(),
                Level::ALL.len(),
                "a required x86 level did not run"
            );
        }
        Ok("0") | Err(std::env::VarError::NotPresent) => {}
        _ => panic!("DOVETAIL_REQUIRE_X86_LEVELS must be 0, 1 or unset"),
    }
    for checked in found {
        for class in 0..5_u32 {
            let mut word = |bound: bool| match class {
                0 => 0,
                1 => Q - 1,
                4 if bound => (1_u32 << 24) - 1,
                _ => (lcg.next_u64() % Q64) as u32,
            };
            let table: [[u32; RING_DEGREE]; WIDE_FOLD] =
                core::array::from_fn(|_| core::array::from_fn(|_| word(false)));
            let polys: [[[u32; RING_DEGREE]; MODULE_K]; WIDE_FOLD] = core::array::from_fn(|_| {
                core::array::from_fn(|_| core::array::from_fn(|_| word(true)))
            });
            let (mut want, mut got) = (table, table);
            init_backward_diffs::<{ MlDsa44::K }>(&mut want);
            at::init_backward_diffs(checked, &mut got);
            assert_eq!(got, want, "differences, {checked:?}, class {class}");
            for step in 0..2 * WIDE_EVALS {
                step_backward_diffs::<{ MlDsa44::K }>(&mut want);
                at::step_backward_diffs(checked, &mut got);
                assert_eq!(got, want, "step {step}, {checked:?}, class {class}");
            }
            let lam: Vec<Ext6> = (0..MODULE_K * RING_DEGREE).map(|_| lcg.ext6()).collect();
            let prepared = PreparedLambda::new(MODULE_K, &lam);
            let lam_fold: [PreparedLambda; WIDE_FOLD] =
                core::array::from_fn(|_| prepared.scaled(lcg.ext6()));
            for negate in [false, true] {
                let scale = lcg.ext6();
                let mut want: [Vec<u32>; DEGREE] =
                    core::array::from_fn(|_| vec![0_u32; RING_DEGREE]);
                let mut dst = want.each_mut().map(Vec::as_mut_slice);
                fold_block_wide(&polys, &lam_fold, scale, negate, &mut dst);
                let fold = |dst: &mut [&mut [u32]; DEGREE]| {
                    at::fold_block_wide(checked, &polys, &lam_fold, scale, negate, dst);
                };
                assert!(
                    fold_agrees(&want, fold),
                    "fold, {checked:?}, class {class}, negate {negate}"
                );
                let wrong_fold = |dst: &mut [&mut [u32]; DEGREE]| {
                    fold(dst);
                    dst[DEGREE - 1][RING_DEGREE - 1] ^= 1;
                };
                assert!(
                    !fold_agrees(&want, wrong_fold),
                    "missed a bit at {checked:?}"
                );
                if class >= 1 {
                    // The other sign gives other words.
                    assert!(!fold_agrees(&want, |dst| {
                        at::fold_block_wide(checked, &polys, &lam_fold, scale, !negate, dst);
                    }));
                }
            }
        }
    }
}

#[test]
fn fold_block_wide_matches_scalar_at_both_word_bounds_and_signs() {
    check_scalar_fold::<MlDsa65, { MlDsa65::K }>();
    check_scalar_fold::<MlDsa87, { MlDsa87::K }>();
}

fn check_scalar_fold<P: ParamSet, const K: usize>() {
    let top = Ext6::new([Q - 1; DEGREE]).expect("q - 1 is canonical");
    let lambda = vec![top; K * RING_DEGREE];
    let weights = PreparedLambda::new(K, &lambda);
    let lam_fold = core::array::from_fn(|_| weights.clone());
    let terms = WIDE_FOLD * P::SET.params().k();

    for word in [Q - 1, (1_u32 << 24) - 1] {
        let polys = [[[word; RING_DEGREE]; K]; WIDE_FOLD];
        let term = ext6_mul_ref(top, Ext6::from_base(word % Q));
        let sum = (0..terms).fold(Ext6::ZERO, |acc, _| acc + term);
        for negate in [false, true] {
            let mut dst = [[0_u32; RING_DEGREE]; DEGREE];
            let mut planes = dst.each_mut().map(AsMut::as_mut);
            fold_block_wide(&polys, &lam_fold, top, negate, &mut planes);
            let signed = if negate { -sum } else { sum };
            let expected = ext6_mul_ref(signed, top);
            for (plane, value) in dst.iter().zip(expected.words()) {
                assert_eq!(plane, &[value; RING_DEGREE], "word={word} negate={negate}");
            }
        }
    }
}

#[test]
fn fold_block_wide_needs_the_last_live_row_of_the_fourth_record() {
    check_last_live_row::<MlDsa65, { MlDsa65::K }>();
    check_last_live_row::<MlDsa87, { MlDsa87::K }>();
}

fn check_last_live_row<P: ParamSet, const K: usize>() {
    let row = P::SET.params().k() - 1;
    let slot = RING_DEGREE - 1;
    let tag = Ext6::new([1, 2, 3, 4, 5, 6]).expect("coordinates at most six are canonical");
    let lam_fold = core::array::from_fn(|m| {
        let mut lambda = vec![Ext6::ZERO; K * RING_DEGREE];
        if m == WIDE_FOLD - 1 {
            lambda[row * RING_DEGREE + slot] = tag;
        }
        PreparedLambda::new(K, &lambda)
    });
    let mut polys = [[[0_u32; RING_DEGREE]; K]; WIDE_FOLD];
    let mut fold = |word| {
        polys[WIDE_FOLD - 1][row][slot] = word;
        let mut dst = [[0_u32; RING_DEGREE]; DEGREE];
        let mut planes = dst.each_mut().map(AsMut::as_mut);
        fold_block_wide(&polys, &lam_fold, Ext6::ONE, false, &mut planes);
        dst
    };
    let mut expected = [[0_u32; RING_DEGREE]; DEGREE];
    for (plane, word) in expected.iter_mut().zip(tag.words()) {
        plane[slot] = word;
    }
    assert_eq!(fold(1), expected);
    let dropped = fold(0);
    assert_ne!(dropped, expected);
    assert_eq!(dropped, [[0; RING_DEGREE]; DEGREE]);
}

struct RectangularBatch {
    owners: [usize; 8],
    response: Vec<i32>,
    low: Vec<i32>,
    parts: Vec<i8>,
    challenge: Vec<i8>,
    lambda: Vec<Ext6>,
    low_point: Vec<Ext6>,
    pair: [Ext6; 2],
}

impl RectangularBatch {
    fn new<P: ParamSet>() -> Self {
        let p = P::SET.params();
        let owners = RECTANGULAR_OWNERS;
        let cells = p.k().max(p.l()).next_power_of_two() * RING_DEGREE;
        let len = owners.len() * cells;
        let neutral = i32::try_from(p.gamma2() - 1).expect("low below 2^18");
        let mut response = vec![0; len];
        let mut low = vec![neutral; len];
        let mut challenge = vec![0; len];
        for rec in 0..owners.len() {
            let base = rec * cells;
            for b in 0..p.l() {
                let cell = base + (b + 1) * RING_DEGREE - 1;
                response[cell] = i32::try_from((rec + 1) * (b + 1)).expect("tag at most 56");
            }
            for a in 0..p.k() {
                let cell = base + (a + 1) * RING_DEGREE - 1;
                low[cell] -= i32::try_from((rec + 2) * (a + 1)).expect("tag at most 72");
            }
            challenge[(rec + 1) * RING_DEGREE - 1] = if rec % 2 == 0 { -1 } else { 1 };
        }
        let lambda = (1..=p.k() * RING_DEGREE)
            .map(|i| {
                let tag = u64::try_from(i).expect("row tag at most 2048");
                Ext6::reduced([tag, 2, 3, 4, 5, 6])
            })
            .collect();
        let low_point = (0..cells.ilog2())
            .map(|i| Ext6::reduced([u64::from(i) + 2, 1, 0, 0, 0, 0]))
            .collect();
        Self {
            owners,
            response,
            low,
            parts: vec![0; len],
            challenge,
            lambda,
            low_point,
            pair: [
                Ext6::reduced([2, 3, 5, 7, 1, 0]),
                Ext6::reduced([3, 1, 4, 1, 5, 9]),
            ],
        }
    }

    fn run<P: ParamSet, const K: usize, const CELLS: usize>(
        &self,
        top: Ext6,
        tail: Ext6,
        packed: &[u8],
    ) -> NativeRoundOutput {
        let mut point = vec![tail];
        point.extend_from_slice(&self.low_point);
        run_prepared::<P, K, CELLS>(PreparedInput {
            record_keys: &self.owners,
            witness: NativeWitness {
                z: &self.response,
                low: &self.low,
                high: &self.parts,
                step: &self.parts,
                sign: &self.parts,
                wrap: &self.parts,
                challenge: &self.challenge,
            },
            draws: NativeDraws {
                rho_tail: vec![Ext6::from_base(3)],
                lambda: self.lambda.clone(),
            },
            r_top: top,
            point,
            packed_keys: packed.to_vec(),
            pair: self.pair,
        })
        .expect("prepared native tables")
    }
}

fn tagged_keys<P: ParamSet>() -> Vec<u8> {
    let p = P::SET.params();
    let mut packed = Vec::new();
    let mut ordinal = 0_u32;
    for _ in 0..3 {
        for count in [p.k() * p.l(), p.k()] {
            for _ in 0..count {
                ordinal += 1;
                for _ in 0..RING_DEGREE {
                    packed.extend_from_slice(&ordinal.to_le_bytes()[..3]);
                }
            }
        }
    }
    assert_eq!(packed.len(), 3 * packed_key_bytes(P::SET));
    packed
}

fn monomial_slots() -> [u32; RING_DEGREE] {
    let mut poly = [0; RING_DEGREE];
    poly[RING_DEGREE - 1] = 1;
    slot_residues(&poly)
}

fn project_slots(low: &[Ext6], words: &[u32]) -> Ext6 {
    low.iter()
        .zip(words)
        .fold(Ext6::ZERO, |acc, (&e, &w)| acc + e.mul_base(w))
}

#[test]
fn prepared_native_dead_backing_is_ignored() {
    check_dead_backing::<MlDsa65, { MlDsa65::K }, { MlDsa65::CELLS_PER_RECORD }>();
    check_dead_backing::<MlDsa87, { MlDsa87::K }, { MlDsa87::CELLS_PER_RECORD }>();
}

#[test]
fn prepared_native_first_reduction_and_six_quotients_match_the_target() {
    check_first_reduction::<MlDsa65, { MlDsa65::K }, { MlDsa65::CELLS_PER_RECORD }>();
    check_first_reduction::<MlDsa87, { MlDsa87::K }, { MlDsa87::CELLS_PER_RECORD }>();
}

#[test]
fn prepared_native_terminals_agree_on_second_record_and_last_key() {
    check_prepared_terminals::<MlDsa65, { MlDsa65::K }, { MlDsa65::CELLS_PER_RECORD }>();
    check_prepared_terminals::<MlDsa87, { MlDsa87::K }, { MlDsa87::CELLS_PER_RECORD }>();
}

#[test]
fn prepared_native_both_key_readers_follow_compact_enumeration() {
    check_compact_enumeration::<MlDsa65, { MlDsa65::K }, { MlDsa65::CELLS_PER_RECORD }>();
    check_compact_enumeration::<MlDsa87, { MlDsa87::K }, { MlDsa87::CELLS_PER_RECORD }>();
}

#[test]
fn prepared_native_draw_consumes_only_live_rows_on_both_channels() {
    check_draw_live_rows::<MlDsa65>();
    check_draw_live_rows::<MlDsa87>();
}

#[test]
fn prepared_native_lift_accepts_full_width_low_backing() {
    check_full_width_lift::<MlDsa65>();
    check_full_width_lift::<MlDsa87>();
}

fn check_full_width_lift<P: ParamSet>() {
    let gamma = i64::from(P::SET.params().gamma2());
    for low in [i32::MIN, i32::MAX] {
        for (high, step, sign, wrap) in [(-128, 127, -128, 127), (127, -128, 127, -128)] {
            let lift = 2 * gamma * (i64::from(high) - i64::from(step))
                + gamma * i64::from(sign)
                + i64::from(low)
                - i64::from(wrap)
                + 1
                - gamma;
            let actual = y_cell_residue::<P>(high, step, sign, low, wrap);
            assert_eq!(i64::from(actual), lift.rem_euclid(i64::from(Q)));
        }
    }
}

#[test]
fn native_cube_has_the_selected_live_edges() {
    check_live_edges::<MlDsa65, { MlDsa65::K }, { MlDsa65::CELLS_PER_RECORD }>((
        5, 4, 44, 5, 30, 1536, 1280,
    ));
    check_live_edges::<MlDsa87, { MlDsa87::K }, { MlDsa87::CELLS_PER_RECORD }>((
        7, 6, 62, 7, 56, 2048, 1792,
    ));
}

fn check_live_edges<P: ParamSet, const K: usize, const CELLS: usize>(
    expected: (usize, usize, usize, usize, usize, usize, usize),
) {
    let rows = P::K;
    let columns = P::L;
    let blocks = P::BLOCKS;
    let row_end = P::LIVE_ROW_CELLS;
    let column_end = columns * RING_DEGREE;
    let last_grid = (rows - 1) * blocks + columns - 1;
    let edges = (
        rows - 1,
        columns - 1,
        last_grid,
        columns, // first dead position in padded row zero
        P::MATRIX_POLYS,
        row_end,
        column_end,
    );
    assert_eq!(edges, expected);
    assert_eq!((blocks, blocks * blocks), (8, 64));
    assert_eq!(P::CELLS_PER_RECORD, 2048);
    assert_eq!(P::BLOCK_VARIABLES, 3);
    assert_eq!(P::CELL_VARIABLES, 11);

    let mut batch = RectangularBatch::new::<P>();
    batch.response[column_end] = 1;
    // ML-DSA-87 fills every physical row.
    if row_end < P::CELLS_PER_RECORD {
        batch.low[row_end] = 0;
    }
    let built = batch.run::<P, K, CELLS>(Ext6::ZERO, Ext6::ZERO, &tagged_keys::<P>());
    let response = &built.diagnostics.transformed.0[..2048];
    assert_ne!(response[column_end - 1], 0);
    assert!(response[column_end..].iter().all(|&word| word == 0));
    assert_eq!(built.diagnostics.coefficients.len(), 2048);
    assert_ne!(built.diagnostics.coefficients[row_end - 1], [0; DEGREE]);
    let dead_rows = &built.diagnostics.coefficients[row_end..];
    assert!(dead_rows.iter().all(|v| *v == [0; DEGREE]));
}

#[test]
fn native_key_readers_use_the_matrix_prefix_before_the_vector() {
    // Key two, last column: matrix and vector tags in the first and last rows.
    check_matrix_prefix::<MlDsa65, { MlDsa65::K }, { MlDsa65::CELLS_PER_RECORD }>(
        [(0, 77, 103), (255, 102, 108)],
        390,
    );
    check_matrix_prefix::<MlDsa87, { MlDsa87::K }, { MlDsa87::CELLS_PER_RECORD }>(
        [(0, 135, 185), (255, 184, 192)],
        696,
    );
}

fn check_matrix_prefix<P: ParamSet, const K: usize, const CELLS: usize>(
    slots: [(usize, u32, u32); 2],
    sum: u32,
) {
    let mut batch = RectangularBatch::new::<P>();
    batch.owners.fill(2);
    batch.lambda.fill(Ext6::ZERO);
    batch.lambda[0] = Ext6::ONE;
    batch.lambda[P::LIVE_ROW_CELLS - 1] = Ext6::ONE;
    let neutral = batch.low[0];
    batch.low.fill(neutral);
    let last_column = (P::L - 1) * RING_DEGREE;
    batch.response.fill(0);
    let cells = P::CELLS_PER_RECORD;
    for record in batch.response.chunks_exact_mut(cells) {
        record[last_column] = 1;
    }
    batch.challenge.fill(0);
    let live = batch.owners.len() * RING_DEGREE;
    for poly in batch.challenge[..live].as_chunks_mut::<RING_DEGREE>().0 {
        poly[0] = -1;
    }

    let built = batch.run::<P, K, CELLS>(Ext6::ZERO, Ext6::ZERO, &tagged_keys::<P>());
    let scale = Ext6::ONE - Ext6::from_base(3);
    for (slot, matrix, vector) in slots {
        assert_eq!(
            built.diagnostics.tables[0][last_column + slot],
            scale.mul_base(matrix)
        );
        assert_eq!(built.diagnostics.tables[2][slot], -scale.mul_base(vector));
    }
    // All records agree. At each off-grid point the group scales sum to one.
    assert_eq!(
        built.diagnostics.off_grid,
        [Ext6::from_base(sum); WIDE_EVALS]
    );
}

#[test]
fn signed_native_claim_matches_both_terminals_with_and_without_a_tail() {
    check_signed_claim::<
        MlDsa65,
        { MlDsa65::K },
        { MlDsa65::CELLS_PER_RECORD },
        { MlDsa65::GAMMA2_I32 },
    >();
    check_signed_claim::<
        MlDsa87,
        { MlDsa87::K },
        { MlDsa87::CELLS_PER_RECORD },
        { MlDsa87::GAMMA2_I32 },
    >();
}

#[test]
fn signed_native_and_arithmetic_replay_and_refuse_swapped_entry() {
    check_signed_replay::<
        MlDsa65,
        { MlDsa65::K },
        { MlDsa65::CELLS_PER_RECORD },
        { MlDsa65::GAMMA2_I32 },
    >();
    check_signed_replay::<
        MlDsa87,
        { MlDsa87::K },
        { MlDsa87::CELLS_PER_RECORD },
        { MlDsa87::GAMMA2_I32 },
    >();
}
