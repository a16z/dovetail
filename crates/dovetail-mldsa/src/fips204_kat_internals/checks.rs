use super::{
    ref_params, SigVerCase, GAMMA2_44, GAMMA2_65_87, OMEGA_44, OMEGA_65, OMEGA_87,
    REF_D_DROPPED_BITS, REF_Q, REF_RING_DEGREE,
};
use crate::error::{Error, Result};
use crate::hint_tuple::{
    hint_slack, hint_slack_for, hint_tuple, hint_tuple_for, top_high_part, HintTuple,
};
use crate::params::ParameterSet;
use crate::rounding::{decompose_const, use_hint_const, GAMMA2_32, GAMMA2_88};
use crate::witness::VerifiedSignature;

// ---- independent FIPS 204 reference helpers (using sha3_legacy) ----

pub(super) fn ref_shake256(parts: &[&[u8]], out: &mut [u8]) {
    use sha3_legacy::digest::{ExtendableOutput as _, Update as _, XofReader as _};
    let mut hasher = sha3_legacy::Shake256::default();
    for part in parts {
        hasher.update(part);
    }
    hasher.finalize_xof().read(out);
}

pub(super) fn ref_shake256_64(parts: &[&[u8]]) -> [u8; 64] {
    let mut out = [0u8; 64];
    ref_shake256(parts, &mut out);
    out
}

/// Independent FIPS 204 Algorithm 36 (`Decompose`).
pub(super) fn ref_decompose(gamma2: i32, r: i32) -> (i32, i32) {
    let alpha = 2 * gamma2;
    let r_plus = r.rem_euclid(REF_Q);
    let mut r0 = r_plus.rem_euclid(alpha);
    if r0 > gamma2 {
        r0 -= alpha;
    }
    if r_plus - r0 == REF_Q - 1 {
        (0, r0 - 1)
    } else {
        ((r_plus - r0) / alpha, r0)
    }
}

/// Independent FIPS 204 Algorithm 40 (`UseHint`).
pub(super) fn ref_use_hint(gamma2: i32, high_parts: i32, hint: i32, r: i32) -> i32 {
    let (r1, r0) = ref_decompose(gamma2, r);
    if hint == 1 && r0 > 0 {
        return (r1 + 1).rem_euclid(high_parts);
    }
    if hint == 1 && r0 <= 0 {
        return (r1 - 1).rem_euclid(high_parts);
    }
    r1
}

/// Independent FIPS 204 Algorithm 29 (`SampleInBall`) over `sha3_legacy::Shake256`.
pub(super) fn ref_sample_in_ball(tau: u32, c_tilde: &[u8]) -> [i32; REF_RING_DEGREE] {
    use sha3_legacy::digest::{ExtendableOutput as _, Update as _, XofReader as _};
    let mut hasher = sha3_legacy::Shake256::default();
    hasher.update(c_tilde);
    let mut reader = hasher.finalize_xof();
    let mut sign_bytes = [0u8; 8];
    reader.read(&mut sign_bytes);
    let mut signs = u64::from_le_bytes(sign_bytes);
    let mut c = [0i32; REF_RING_DEGREE];
    for i in (REF_RING_DEGREE - tau as usize)..REF_RING_DEGREE {
        let j = loop {
            let mut b = [0u8; 1];
            reader.read(&mut b);
            let idx = usize::from(b[0]);
            if idx <= i {
                break idx;
            }
        };
        c[i] = c[j];
        c[j] = 1 - 2 * ((signs & 1) as i32);
        signs >>= 1;
    }
    c
}

/// Independent FIPS 204 `SimpleBitUnpack` of `t1` (10 bits/coeff) shifted by `2^d`.
pub(super) fn ref_shifted_t1(set: ParameterSet, pk: &[u8]) -> Vec<[i32; REF_RING_DEGREE]> {
    let p = ref_params(set);
    assert_eq!(pk.len(), p.public_key_bytes);
    let poly_bytes = REF_RING_DEGREE * 10 / 8;
    let mut polys = Vec::with_capacity(p.k);
    for chunk in pk[32..].chunks_exact(poly_bytes) {
        let mut coeffs = [0i32; REF_RING_DEGREE];
        let mut acc = 0u64;
        let mut nbits = 0usize;
        let mut idx = 0usize;
        for &byte in chunk {
            acc |= u64::from(byte) << nbits;
            nbits += 8;
            while nbits >= 10 {
                let val = (acc & 0x3ff) as i32;
                acc >>= 10;
                nbits -= 10;
                coeffs[idx] = val << REF_D_DROPPED_BITS;
                idx += 1;
            }
        }
        assert_eq!(idx, REF_RING_DEGREE);
        polys.push(coeffs);
    }
    assert_eq!(polys.len(), p.k);
    polys
}

/// Independent FIPS 204 Algorithm 28 (`w1Encode`).
pub(super) fn ref_w1_encode(set: ParameterSet, w1: &crate::PolyVec) -> Vec<u8> {
    let p = ref_params(set);
    let bits = p.w1_bits as usize;
    let mut out = Vec::with_capacity(p.w1_encode_bytes);
    for poly in w1.polys() {
        let mut acc = 0u64;
        let mut nbits = 0usize;
        for &coeff in poly.coeffs() {
            assert!((0..p.high_bits_modulus as i32).contains(&coeff));
            acc |= u64::from(coeff as u32) << nbits;
            nbits += bits;
            while nbits >= 8 {
                out.push((acc & 0xff) as u8);
                acc >>= 8;
                nbits -= 8;
            }
        }
        assert_eq!(nbits, 0);
    }
    assert_eq!(out.len(), p.w1_encode_bytes);
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SigPrecheck {
    WellFormedInRange,
    ZOutOfRange,
    HintCounts,
    HintOrder,
    HintPadding,
}

/// Independent FIPS 204 Algorithm 21 (`HintBitUnpack`) and `||z||_inf < gamma1 - beta` precheck.
pub(super) fn ref_sig_precheck(set: ParameterSet, sig: &[u8]) -> SigPrecheck {
    let p = ref_params(set);
    assert_eq!(sig.len(), p.signature_bytes);
    let ct = p.c_tilde_bytes;
    let zb = p.z_bits as usize;
    let z_poly_bytes = REF_RING_DEGREE * zb / 8;
    let g1 = p.gamma1 as i32;
    let bound = g1 - p.beta as i32;
    let mask = (1u64 << zb) - 1;
    let mut z_bad = false;
    let mut off = ct;
    for _ in 0..p.l {
        let mut acc = 0u64;
        let mut nbits = 0usize;
        let mut count = 0usize;
        for &byte in &sig[off..off + z_poly_bytes] {
            acc |= u64::from(byte) << nbits;
            nbits += 8;
            while nbits >= zb {
                let v = (acc & mask) as i32;
                acc >>= zb;
                nbits -= zb;
                let w = g1 - v;
                if w.abs() >= bound {
                    z_bad = true;
                }
                count += 1;
            }
        }
        assert_eq!(count, REF_RING_DEGREE);
        off += z_poly_bytes;
    }

    let omega = p.omega as usize;
    let y = &sig[off..];
    assert_eq!(y.len(), omega + p.k);
    let mut index = 0usize;
    for i in 0..p.k {
        let end = usize::from(y[omega + i]);
        if end < index || end > omega {
            return SigPrecheck::HintCounts;
        }
        let mut first = true;
        while index < end {
            if !first && y[index] <= y[index - 1] {
                return SigPrecheck::HintOrder;
            }
            first = false;
            index += 1;
        }
    }
    if y[index..omega].iter().any(|&b| b != 0) {
        return SigPrecheck::HintPadding;
    }
    if z_bad {
        SigPrecheck::ZOutOfRange
    } else {
        SigPrecheck::WellFormedInRange
    }
}

pub(super) fn check_verified_shape(
    set: ParameterSet,
    sig: &[u8],
    verified: &VerifiedSignature,
    tag: &str,
) {
    let p = ref_params(set);
    assert_eq!(verified.c_tilde(), &sig[..p.c_tilde_bytes], "{tag}");
    assert_eq!(verified.z().polys().len(), p.l, "{tag}");
    assert_eq!(verified.hints().polys().len(), p.k, "{tag}");
    assert_eq!(verified.w1_prime().polys().len(), p.k, "{tag}");
    assert_eq!(verified.w_approx().polys().len(), p.k, "{tag}");
}

pub(super) fn assert_expected_rejection(
    case: &SigVerCase<'_>,
    err: Error,
    tag: &str,
) -> SigPrecheck {
    let pre = ref_sig_precheck(case.set, case.signature);
    match pre {
        SigPrecheck::HintPadding => {
            assert_eq!(err, Error::NonCanonical("hint padding"), "{tag}");
        }
        SigPrecheck::HintOrder => {
            assert_eq!(
                err,
                Error::NonCanonical("hint positions not increasing"),
                "{tag}"
            );
        }
        SigPrecheck::HintCounts => {
            assert_eq!(err, Error::NonCanonical("hint counts"), "{tag}");
        }
        SigPrecheck::ZOutOfRange | SigPrecheck::WellFormedInRange => {
            assert_eq!(err, Error::VerificationFailed, "{tag}");
        }
    }
    if case.reason == "modified signature - hint" {
        assert!(
            matches!(pre, SigPrecheck::HintPadding | SigPrecheck::HintOrder),
            "{tag}: expected hint decode refusal, got {pre:?}"
        );
    } else {
        assert_eq!(
            pre,
            SigPrecheck::WellFormedInRange,
            "{tag}: ACVP non-hint failure should reach challenge check"
        );
    }
    pre
}

fn hint_tuple_for_set(set: ParameterSet, w: i32, hint: i32) -> Result<HintTuple> {
    match set {
        ParameterSet::MlDsa44 => hint_tuple_for::<GAMMA2_44>(w, hint),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => hint_tuple_for::<GAMMA2_65_87>(w, hint),
    }
}

fn lift_for_set(set: ParameterSet, tuple: HintTuple) -> i32 {
    match set {
        ParameterSet::MlDsa44 => tuple.lift_for::<GAMMA2_44>(),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => tuple.lift_for::<GAMMA2_65_87>(),
    }
}

fn hint_slack_for_set(set: ParameterSet, hints: impl IntoIterator<Item = i32>) -> Result<i32> {
    match set {
        ParameterSet::MlDsa44 => hint_slack_for::<OMEGA_44>(hints),
        ParameterSet::MlDsa65 => hint_slack_for::<OMEGA_65>(hints),
        ParameterSet::MlDsa87 => hint_slack_for::<OMEGA_87>(hints),
    }
}

pub(super) fn decompose_crate(set: ParameterSet, r: i32) -> (i32, i32) {
    match set {
        ParameterSet::MlDsa44 => decompose_const::<GAMMA2_88>(r),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => decompose_const::<GAMMA2_32>(r),
    }
}

pub(super) fn use_hint_crate(set: ParameterSet, h: i32, r: i32) -> i32 {
    match set {
        ParameterSet::MlDsa44 => use_hint_const::<GAMMA2_88>(h, r),
        ParameterSet::MlDsa65 | ParameterSet::MlDsa87 => use_hint_const::<GAMMA2_32>(h, r),
    }
}

pub(super) fn visit_hint_coefficients(
    verified: &VerifiedSignature,
    mut visit: impl FnMut(i32, i32, i32),
) {
    for ((w_poly, h_poly), w1_poly) in verified
        .w_approx()
        .polys()
        .iter()
        .zip(verified.hints().polys())
        .zip(verified.w1_prime().polys())
    {
        for ((&w, &h), &w1) in w_poly
            .coeffs()
            .iter()
            .zip(h_poly.coeffs())
            .zip(w1_poly.coeffs())
        {
            visit(w, h, w1);
        }
    }
}

pub(super) fn assert_hint_tuples_and_slack(
    set: ParameterSet,
    verified: &VerifiedSignature,
    tag: &str,
) {
    let p = ref_params(set);
    let gamma2 = p.gamma2 as i32;
    let alpha = 2 * gamma2;
    let high_parts = p.high_bits_modulus as i32;
    let top = top_high_part(set);

    let mut all_hints = Vec::with_capacity(p.k * REF_RING_DEGREE);
    let mut hint_ones = 0i32;

    visit_hint_coefficients(verified, |w, h, w1| {
        assert!(h == 0 || h == 1, "{tag}: non-binary hint");
        all_hints.push(h);
        hint_ones += h;

        let tuple = hint_tuple_for_set(set, w, h).expect("valid verified (w, h)");
        assert_eq!(tuple.high, w1, "{tag}: tuple.high vs w1_prime");
        assert_eq!(
            tuple.high,
            ref_use_hint(gamma2, high_parts, h, w),
            "{tag}: tuple.high vs FIPS UseHint"
        );
        assert!((0..gamma2).contains(&tuple.low), "{tag}: (T2)");
        assert_eq!(tuple.low_key(), i64::from(tuple.low), "{tag}: low_key");
        assert_eq!(tuple.sign * (tuple.sign - 1), 0, "{tag}: (T3)");
        assert_eq!(
            tuple.step * (tuple.step - 2 * tuple.sign + 1),
            0,
            "{tag}: (T4)"
        );
        assert_eq!(
            tuple.wrap * (tuple.wrap - 1) * (tuple.wrap - tuple.step),
            0,
            "{tag}: (T5)"
        );
        let wrap_term = 2 * i64::from(tuple.wrap) * i64::from(tuple.high)
            + top * i64::from(tuple.wrap) * (i64::from(tuple.wrap) - 1);
        assert_eq!(wrap_term, 0, "{tag}: (T7)");
        assert_eq!(tuple.step * tuple.step, h, "{tag}: delta^2 == h");

        let lift = lift_for_set(set, tuple);
        assert_eq!(lift.rem_euclid(REF_Q), w, "{tag}: lift mod q");
        assert!((-alpha..=REF_Q).contains(&lift), "{tag}: lift range");

        if set == ParameterSet::MlDsa44 {
            assert_eq!(hint_tuple(w, h), Ok(tuple), "{tag}: 44 tuple agreement");
            assert_eq!(tuple.lift(), lift, "{tag}: 44 lift agreement");
        }
    });

    assert!(
        hint_ones > 0,
        "{tag}: expected nontrivial hints in ACVP vector"
    );
    let expected_slack = p.omega as i32 - hint_ones;
    assert_eq!(
        hint_slack_for_set(set, all_hints.iter().copied()),
        Ok(expected_slack),
        "{tag}: hint_slack_for"
    );
    if set == ParameterSet::MlDsa44 {
        assert_eq!(
            hint_slack(all_hints),
            Ok(expected_slack),
            "{tag}: 44 hint_slack agreement"
        );
    }
}
