mod wiring;

use super::*;
use crate::quotient_native::KeySums;
use dovetail_keccak::SHAKE128_RATE_BYTES;
use dovetail_mldsa::hoisted::ExpandedVerifyingKey;
use dovetail_mldsa::primitives::test_utils::{expand_a, pk_decode, pk_encode, poly_vec};
use dovetail_mldsa::primitives::{ntt, shift_left_d};

const SET: ParameterSet = ParameterSet::MlDsa44;

struct Lcg(u64);

impl Lcg {
    fn word(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    fn element(&mut self) -> Ext6 {
        Ext6::reduced(core::array::from_fn(|_| self.word()))
    }

    fn elements(&mut self, count: usize) -> Vec<Ext6> {
        (0..count).map(|_| self.element()).collect()
    }

    fn pk_bytes(&mut self) -> Vec<u8> {
        (0..SET.params().public_key_bytes())
            .map(|_| self.word() as u8)
            .collect()
    }
}

fn schoolbook_dots(pk: &[u8], lambda: &[Ext6], low: &[Ext6]) -> [Ext6; 2] {
    let params = SET.params();
    let (rho, t1) = pk_decode(params, pk).expect("canonical pk");
    let mat = expand_a(params, &rho);
    let mut dz = Ext6::ZERO;
    for a in 0..params.k() {
        for b in 0..params.l() {
            for s in 0..RING_DEGREE {
                let w = mat.rows[a].polys()[b].coeffs()[s].rem_euclid(Q as i32) as u32;
                let phi = lambda[a * RING_DEGREE + s] * low[b * RING_DEGREE + s];
                dz = dz + phi.mul_base(w);
            }
        }
    }
    let mut dc = Ext6::ZERO;
    for a in 0..params.k() {
        let mut poly = *t1.polys()[a].coeffs();
        shift_left_d(&mut poly);
        ntt(&mut poly);
        for s in 0..RING_DEGREE {
            let w = poly[s].rem_euclid(Q as i32) as u32;
            let phi = lambda[a * RING_DEGREE + s] * low[s];
            dc = dc + phi.mul_base(w);
        }
    }
    [dz, dc]
}

#[test]
fn dot_pass_equals_key_sums_and_schoolbook_reference() {
    let mut lcg = Lcg(101);
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);

    let pks: Vec<Vec<u8>> = (0..7).map(|_| lcg.pk_bytes()).collect();
    let pk_refs: Vec<&[u8]> = pks.iter().map(Vec::as_slice).collect();
    let scales = lcg.elements(pks.len());

    let mut batch_out = vec![[Ext6::ZERO; 2]; pks.len()];
    shared
        .eval_keys_batch(&pk_refs, &mut batch_out)
        .expect("all random keys within matrix budget");

    let mut sums = KeySums::new(SET);
    let mut dot_wz = Ext6::ZERO;
    let mut dot_wc = Ext6::ZERO;
    for ((pk, &scale), &batch_dots) in pks.iter().zip(&scales).zip(&batch_out) {
        let single_dots = shared.eval_key(pk).expect("single key");
        let expanded = ExpandedVerifyingKey::new(SET, pk).expect("expanded");
        let transformed_dots = shared
            .eval_transformed(expanded.transformed_key())
            .expect("same set");
        let ref_dots = schoolbook_dots(pk, &lambda, &low);

        assert_eq!(batch_dots, single_dots);
        assert_eq!(single_dots, transformed_dots);
        assert_eq!(single_dots, ref_dots);

        sums.add(expanded.transformed_key(), scale)
            .expect("add key");
        dot_wz = dot_wz + scale * single_dots[0];
        dot_wc = dot_wc + scale * single_dots[1];
    }
    assert_eq!(sums.openings(&lambda, &low), [dot_wz, dot_wc]);
}

#[test]
fn dot_pass_is_independent_of_word_representative() {
    let mut lcg = Lcg(202);
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);

    let pk = lcg.pk_bytes();
    let (rho, _) = pk_decode(params, &pk).expect("pk");
    let mat = expand_a(params, &rho);
    let base_entries: Vec<Coefficients> = mat
        .rows
        .iter()
        .flat_map(|r| r.polys().iter().map(|p| *p.coeffs()))
        .collect();
    let want = shared.dot_matrix_and_t1(&base_entries, &pk[32..])[0];

    for shift in [1_i32, -1, -3, 7] {
        let shifted: Vec<Coefficients> = base_entries
            .iter()
            .map(|poly| poly.map(|w| w + shift * Q as i32))
            .collect();
        assert_eq!(shared.dot_matrix_any_rep(&shifted), want);
    }
}

#[test]
fn zero_t1_gives_zero_dc_and_matches_key_sums() {
    let mut lcg = Lcg(303);
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);

    let rho: [u8; 32] = core::array::from_fn(|_| lcg.word() as u8);
    let pk = pk_encode(
        params,
        &rho,
        &poly_vec(vec![dovetail_mldsa::Poly::default(); params.k()]),
    );
    let dots = shared.eval_key(&pk).expect("zero t1 key");
    assert_eq!(dots[1], Ext6::ZERO);

    let expanded = ExpandedVerifyingKey::new(SET, &pk).expect("expanded");
    let mut sums = KeySums::new(SET);
    sums.add(expanded.transformed_key(), Ext6::ONE)
        .expect("add");
    assert_eq!(sums.openings(&lambda, &low), dots);
}

#[test]
fn dot_poly_planes_portable_exact_on_extreme_inputs() {
    // Extreme values: every word and plane entry equals Q - 1, accumulated 16 times.
    let max_words = [(Q - 1) as i32; RING_DEGREE];
    let max_planes = [[Q - 1; RING_DEGREE]; DEGREE];
    let mut got_max = [0_u64; DEGREE];
    for _ in 0..16 {
        dot_poly_planes_portable(&max_words, &max_planes, &mut got_max);
    }
    let expected = 16_u64 * RING_DEGREE as u64 * u64::from(Q - 1) * u64::from(Q - 1);
    assert_eq!(got_max, [expected; DEGREE]);
}

/// Direct `AArch64` NEON vs portable scalar equality check on random and
/// extreme `(Q - 1)` inputs. Compiled only on `aarch64` with `neon` (never
/// run vacuously as portable-vs-portable on x86; execute via aarch64 host
/// or `qemu-aarch64`).
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[test]
fn neon_dot_poly_planes_matches_portable_on_random_and_extreme_inputs() {
    let mut lcg = Lcg(404);
    let mut words = [0_i32; RING_DEGREE];
    let mut planes = [[0_u32; RING_DEGREE]; DEGREE];
    for _ in 0..8 {
        for s in 0..RING_DEGREE {
            words[s] = (lcg.word() % u64::from(Q)) as i32;
            for plane in &mut planes {
                plane[s] = (lcg.word() % u64::from(Q)) as u32;
            }
        }
        let mut got_neon = [0_u64; DEGREE];
        let mut got_dispatch = [0_u64; DEGREE];
        let mut want = [0_u64; DEGREE];
        neon::dot_poly_planes(&words, &planes, &mut got_neon);
        dot_poly_planes(&words, &planes, &mut got_dispatch);
        dot_poly_planes_portable(&words, &planes, &mut want);
        assert_eq!(got_neon, want);
        assert_eq!(got_dispatch, want);
    }

    // Extreme values: every word and plane entry equals Q - 1, accumulated 16 times.
    let max_words = [(Q - 1) as i32; RING_DEGREE];
    let max_planes = [[Q - 1; RING_DEGREE]; DEGREE];
    let mut got_max = [0_u64; DEGREE];
    let mut want_max = [0_u64; DEGREE];
    for _ in 0..16 {
        neon::dot_poly_planes(&max_words, &max_planes, &mut got_max);
        dot_poly_planes_portable(&max_words, &max_planes, &mut want_max);
    }
    assert_eq!(got_max, want_max);
    let expected = 16_u64 * RING_DEGREE as u64 * u64::from(Q - 1) * u64::from(Q - 1);
    assert_eq!(got_max, [expected; DEGREE]);
}

/// Scripted Keccak backend whose squeeze emits `u64::MAX` (all rejected)
/// for the first `7` blocks and `0` thereafter, forcing every entry past
/// the bounded `ExpandA` matrix budget.
struct AlwaysOverBudget;

impl Backend for AlwaysOverBudget {
    type ParSize1600 = hybrid_array::typenum::U1;

    fn get_p1600<const ROUNDS: usize>() -> fn(&mut [u64; 25]) {
        |state| {
            state[24] += 1;
            let fill = if state[24] <= 7 { u64::MAX } else { 0 };
            state[..SHAKE128_RATE_BYTES / 8].fill(fill);
        }
    }
}

#[test]
fn budget_refusal_and_invalid_length_are_enforced() {
    let mut lcg = Lcg(505);
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);

    // Wrong key length refused.
    assert!(matches!(
        shared.eval_key(&[0_u8; 10]),
        Err(Error::InvalidLength { .. })
    ));

    // Over-budget key refused with MatrixCapacity, leaving `out` untouched.
    let pk = lcg.pk_bytes();
    let sentinel = [Ext6::ONE, Ext6::from_base(7)];
    let mut out = [sentinel; 1];
    let err = shared
        .eval_keys_batch_on::<AlwaysOverBudget>(&[pk.as_slice()], &mut out)
        .unwrap_err();
    assert_eq!(err, Error::MatrixCapacity);
    assert_eq!(out[0], sentinel, "error must not partially overwrite out");
}

/// Build a 21-word SHAKE128 rate block whose first `valid` 3-byte
/// candidates are deterministic values in `[0, Q)` (pinning exact accepted
/// boundaries `0` and `Q - 1` both with and without bit 23) and whose
/// remaining candidates are rejected (`>= Q`, including exact boundary `Q`).
#[allow(
    clippy::comparison_chain,
    reason = "the three cases follow the order of the candidates in the block"
)]
fn crafted_block_pinned(valid: usize, tag: u32) -> [u64; RATE_WORDS] {
    assert!(valid <= 56);
    let mut bytes = [0_u8; SHAKE128_RATE_BYTES];
    for idx in 0..56 {
        let val: u32 = if idx < valid {
            match idx {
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
                        | if idx.is_multiple_of(3) { 0x80_0000 } else { 0 }
                }
            }
        } else if idx == valid {
            Q | if tag & 1 == 1 { 0x80_0000 } else { 0 }
        } else {
            0x7f_ffff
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

/// Scripted per-state permutation using `rho[0..2]` as a 16-bit mask of
/// delayed entries and `rho[2]` as extra blocks (`0 -> 5`, `1 -> 6`,
/// `2 -> 7`, `>=3 -> 8`).
fn scripted_mask_permute_one(state: &mut [u64; 25]) {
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
        1 => 51,
        2 => 42,
        _ => 36,
    };
    let blk = crafted_block_pinned(valid, tag);
    state[..RATE_WORDS].copy_from_slice(&blk);
    if step == 6 {
        // A skipped continuation must change the dot even when only the
        // very first candidate of the sixth block is needed.
        state[0] = (state[0] & !0xff_ffff) | u64::from(Q - 1);
    }
}

struct CraftedWidth<W>(core::marker::PhantomData<W>);
impl<W: hybrid_array::ArraySize> Backend for CraftedWidth<W> {
    type ParSize1600 = W;
    fn get_p1600<const ROUNDS: usize>() -> fn(&mut [u64; 25]) {
        scripted_mask_permute_one
    }
}

struct ScalarPerm<'a, const ROUNDS: usize>(&'a mut [u64; 25]);
impl<const ROUNDS: usize> BackendClosure for ScalarPerm<'_, ROUNDS> {
    fn call_once<B: Backend>(self) {
        B::get_p1600::<ROUNDS>()(self.0);
    }
}

macro_rules! perkey_width_backend {
    ($name:ident, $width:ty) => {
        struct $name;
        impl Backend for $name {
            type ParSize1600 = $width;
            fn get_p1600<const ROUNDS: usize>() -> fn(&mut [u64; 25]) {
                |state| dovetail_keccak::with_backend(ScalarPerm::<ROUNDS>(state))
            }
        }
    };
}
perkey_width_backend!(TestWidth1, hybrid_array::typenum::U1);
perkey_width_backend!(TestWidth2, hybrid_array::typenum::U2);
perkey_width_backend!(TestWidth3, hybrid_array::typenum::U3);
perkey_width_backend!(TestWidth4, hybrid_array::typenum::U4);
perkey_width_backend!(TestWidth8, hybrid_array::typenum::U8);

#[test]
fn streamed_portable_matches_two_pass_on_ten_thousand_keys_and_all_widths() {
    let mut lcg = Lcg(909);

    // 1. 10,001 random ML-DSA-44 keys (odd count > 10^4) plus ML-DSA-65/87.
    for (set, count) in [
        (ParameterSet::MlDsa44, 10_001_usize),
        (ParameterSet::MlDsa65, 129_usize),
        (ParameterSet::MlDsa87, 129_usize),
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

        let mut streamed = vec![[Ext6::ZERO; 2]; count];
        let mut two_pass = vec![[Ext6::ZERO; 2]; count];
        shared
            .eval_keys_batch_portable(&pk_refs, &mut streamed)
            .expect("streamed portable");
        shared
            .eval_keys_batch_portable_two_pass(&pk_refs, &mut two_pass)
            .expect("two-pass portable");
        assert_eq!(streamed, two_pass, "{set:?} count={count}");

        // Repeated keys in odd/even counts and mixed schedules.
        let repeated_idx = [0_usize, 0, 1, 0, 2, 2, 2, 1, 0, 3, 3, 0, 1, 1, 2, 0, 0];
        let rep_refs: Vec<&[u8]> = repeated_idx.iter().map(|&i| pk_refs[i]).collect();
        let mut rep_streamed = vec![[Ext6::ZERO; 2]; rep_refs.len()];
        let mut rep_two_pass = vec![[Ext6::ZERO; 2]; rep_refs.len()];
        shared
            .eval_keys_batch_portable(&rep_refs, &mut rep_streamed)
            .expect("repeated streamed");
        shared
            .eval_keys_batch_portable_two_pass(&rep_refs, &mut rep_two_pass)
            .expect("repeated two-pass");
        assert_eq!(rep_streamed, rep_two_pass, "{set:?} repeated");
        for (pos, &src) in repeated_idx.iter().enumerate() {
            assert_eq!(rep_streamed[pos], two_pass[src], "{set:?} rep pos={pos}");
        }
    }

    // 2. Explicit backend widths 1, 2, 3, 4, 8 across tile and tail counts.
    let params = SET.params();
    let lambda = lcg.elements(params.k() * RING_DEGREE);
    let low = lcg.elements(params.l() * RING_DEGREE);
    let shared = SharedVectors::new(SET, &lambda, &low);
    let pks: Vec<Vec<u8>> = (0..33).map(|_| lcg.pk_bytes()).collect();
    let pk_refs: Vec<&[u8]> = pks.iter().map(Vec::as_slice).collect();
    for sub in [0_usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
        let mut want = vec![[Ext6::ZERO; 2]; sub];
        shared
            .eval_keys_batch_on_two_pass::<TestWidth1>(&pk_refs[..sub], &mut want)
            .expect("ref");
        let mut got = vec![[Ext6::ZERO; 2]; sub];
        shared
            .eval_keys_batch_on::<TestWidth1>(&pk_refs[..sub], &mut got)
            .expect("w1");
        assert_eq!(got, want, "w1 sub={sub}");
        shared
            .eval_keys_batch_on::<TestWidth2>(&pk_refs[..sub], &mut got)
            .expect("w2");
        assert_eq!(got, want, "w2 sub={sub}");
        shared
            .eval_keys_batch_on::<TestWidth3>(&pk_refs[..sub], &mut got)
            .expect("w3");
        assert_eq!(got, want, "w3 sub={sub}");
        shared
            .eval_keys_batch_on::<TestWidth4>(&pk_refs[..sub], &mut got)
            .expect("w4");
        assert_eq!(got, want, "w4 sub={sub}");
        shared
            .eval_keys_batch_on::<TestWidth8>(&pk_refs[..sub], &mut got)
            .expect("w8");
        assert_eq!(got, want, "w8 sub={sub}");
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn streamed_portable_crafted_boundaries_and_refusals() {
    let mut lcg = Lcg(1_010);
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

    let cases: [(u16, u8, bool); 9] = [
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

    // Single-key crafted cases across widths 1, 2, 4, 8.
    for (mask, extra, expect_ok) in cases {
        let pk = make_pk(mask, extra, 0x3c);
        let mut want = [[Ext6::ZERO; 2]; 1];
        let ref_res = shared
            .eval_keys_batch_on_two_pass::<CraftedWidth<hybrid_array::typenum::U1>>(
                &[pk.as_slice()],
                &mut want,
            );
        assert_eq!(ref_res.is_ok(), expect_ok, "mask={mask:#06x} extra={extra}");

        macro_rules! check_w {
            ($w:ty) => {{
                let sentinel = [Ext6::ONE, Ext6::from_base(11)];
                let mut got = [sentinel; 1];
                let res = shared.eval_keys_batch_on::<CraftedWidth<$w>>(&[pk.as_slice()], &mut got);
                if expect_ok {
                    res.expect("admitted");
                    assert_eq!(got, want, "mask={mask:#06x} extra={extra}");
                } else {
                    assert_eq!(res.unwrap_err(), Error::MatrixCapacity);
                    assert_eq!(got[0], sentinel, "error must leave out untouched");
                }
            }};
        }
        check_w!(hybrid_array::typenum::U1);
        check_w!(hybrid_array::typenum::U2);
        check_w!(hybrid_array::typenum::U4);
        check_w!(hybrid_array::typenum::U8);
    }

    // Mixed multi-key batches exercising asymmetric block counts (5 vs 6,
    // 6 vs 5, 6 vs 6 on distinct keys) in both full-width and remainder paths.
    let mixed_ok = [
        make_pk(0x0000, 0, 1),
        make_pk(0x0001, 1, 2),
        make_pk(0x0002, 1, 3),
        make_pk(0x8000, 1, 4),
        make_pk(0x0001, 1, 5),
        make_pk(0x0000, 0, 6),
        make_pk(0x0004, 1, 7),
        make_pk(0x0004, 1, 8),
        make_pk(0x8000, 1, 9),
    ];
    let mixed_refs: Vec<&[u8]> = mixed_ok.iter().map(Vec::as_slice).collect();
    let mut want = vec![[Ext6::ZERO; 2]; mixed_refs.len()];
    shared
        .eval_keys_batch_on_two_pass::<CraftedWidth<hybrid_array::typenum::U1>>(
            &mixed_refs,
            &mut want,
        )
        .expect("mixed two-pass");
    for sub in [2_usize, 3, 4, 5, 8, 9] {
        let mut got = vec![[Ext6::ZERO; 2]; sub];
        shared
            .eval_keys_batch_on::<CraftedWidth<hybrid_array::typenum::U2>>(
                &mixed_refs[..sub],
                &mut got,
            )
            .expect("mixed w2");
        assert_eq!(got, want[..sub], "mixed w2 sub={sub}");
        shared
            .eval_keys_batch_on::<CraftedWidth<hybrid_array::typenum::U8>>(
                &mixed_refs[..sub],
                &mut got,
            )
            .expect("mixed w8");
        assert_eq!(got, want[..sub], "mixed w8 sub={sub}");
    }

    // One refused key placed among valid keys in a full-width group and in
    // a tail across widths 1, 2, 4, and 8.
    let sentinel = [Ext6::ONE, Ext6::from_base(13)];
    for bad_case in [
        (0x0003_u16, 1_u8),
        (0x8001, 1),
        (0x0001, 2),
        (0x8000, 2),
        (0x0001, 3),
    ] {
        for pos in [0_usize, 1, 2, 7, 8] {
            let mut batch = mixed_ok.clone();
            batch[pos] = make_pk(bad_case.0, bad_case.1, 99);
            let refs: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
            macro_rules! check_bad_w {
                ($w:ty) => {{
                    let mut got = vec![sentinel; refs.len()];
                    assert_eq!(
                        shared
                            .eval_keys_batch_on::<CraftedWidth<$w>>(&refs, &mut got)
                            .unwrap_err(),
                        Error::MatrixCapacity,
                        "bad={bad_case:?} pos={pos}"
                    );
                    assert!(
                        got.iter().all(|&entry| entry == sentinel),
                        "bad={bad_case:?} pos={pos} must leave out untouched"
                    );
                }};
            }
            check_bad_w!(hybrid_array::typenum::U1);
            check_bad_w!(hybrid_array::typenum::U2);
            check_bad_w!(hybrid_array::typenum::U4);
            check_bad_w!(hybrid_array::typenum::U8);
        }
    }
}

#[test]
fn worst_case_accumulators_do_not_overflow_all_parameter_sets() {
    // Every 3-byte candidate equals Q - 1 (alternating bit 23 = 0/1 to
    // exercise the 23-bit mask), and every weight plane entry equals Q - 1.
    let mut max_bytes = [0_u8; SHAKE128_RATE_BYTES];
    for idx in 0_usize..56 {
        let val = (Q - 1) | if idx.is_multiple_of(2) { 0x80_0000 } else { 0 };
        let b = val.to_le_bytes();
        max_bytes[3 * idx] = b[0];
        max_bytes[3 * idx + 1] = b[1];
        max_bytes[3 * idx + 2] = b[2];
    }
    let max_block: [u64; RATE_WORDS] = core::array::from_fn(|w| {
        u64::from_le_bytes(max_bytes[8 * w..8 * w + 8].try_into().expect("8 bytes"))
    });
    let max_planes = [[Q - 1; RING_DEGREE]; DEGREE];

    for set in ParameterSet::ALL {
        let params = set.params();
        let cells = params.k() * params.l();
        let expected_z = (cells as u64)
            .checked_mul(RING_DEGREE as u64)
            .and_then(|n| n.checked_mul(u64::from(Q - 1)))
            .and_then(|n| n.checked_mul(u64::from(Q - 1)))
            .expect("exact u64 bound");

        let mut sums_portable = [0_u64; DEGREE];
        for _ in 0..cells {
            let mut filled = 0_usize;
            for _ in 0..MATRIX_BLOCKS_PER_ENTRY {
                consume_and_dot_shake128_words(
                    &max_block,
                    &max_planes,
                    &mut sums_portable,
                    &mut filled,
                );
            }
            assert_eq!(filled, RING_DEGREE);
        }
        assert_eq!(sums_portable, [expected_z; DEGREE], "{set:?} portable");

        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        {
            let mut sums_neon = [0_u64; DEGREE];
            let mut sums_pair0 = [0_u64; DEGREE];
            let mut sums_pair1 = [0_u64; DEGREE];
            for _ in 0..cells {
                let mut filled = 0_usize;
                let mut pair_filled = [0_usize; 2];
                for _ in 0..MATRIX_BLOCKS_PER_ENTRY {
                    filled = neon::consume_and_dot_block_neon(
                        &max_block,
                        &max_planes,
                        &mut sums_neon,
                        filled,
                    );
                    neon::consume_and_dot_pair_same_entry_neon(
                        &max_block,
                        &max_block,
                        &max_planes,
                        &mut sums_pair0,
                        &mut sums_pair1,
                        &mut pair_filled,
                    );
                }
                assert_eq!(filled, RING_DEGREE);
                assert_eq!(pair_filled, [RING_DEGREE, RING_DEGREE]);
            }
            assert_eq!(sums_neon, [expected_z; DEGREE], "{set:?} neon single");
            assert_eq!(sums_pair0, [expected_z; DEGREE], "{set:?} neon pair0");
            assert_eq!(sums_pair1, [expected_z; DEGREE], "{set:?} neon pair1");
        }

        // Worst-case t1: every 10-bit coefficient = 1023 (all 0xff bytes),
        // every psi weight = Q - 1.
        let max_psi = vec![[[Q - 1; RING_DEGREE]; DEGREE]; params.k()];
        let max_t1 = vec![0xff_u8; params.k() * RING_DEGREE * 10 / 8];
        let expected_c = Ext6::reduced(
            [(params.k() as u64) * (RING_DEGREE as u64) * 1_023_u64 * u64::from(Q - 1); DEGREE],
        );
        assert_eq!(
            dot_t1_packed_portable(&max_t1, &max_psi),
            expected_c,
            "{set:?} t1 portable"
        );
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        assert_eq!(
            neon::dot_t1_packed(&max_t1, &max_psi),
            expected_c,
            "{set:?} t1 neon"
        );
    }
}

#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
mod paired;

mod pipeline;

#[cfg(target_arch = "x86_64")]
mod x86;
