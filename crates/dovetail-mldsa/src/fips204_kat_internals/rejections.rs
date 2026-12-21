//! Targeted rejection rows and bounded-prepare coverage for ML-DSA-44, 65, and 87.
//!
//! `message_representatives_into` checks every context before processing any
//! chunk. The small-batch test exercises each input position with and without
//! `parallel-verifier`.
//!
//! The stored NIST ACVP cases lack response norm and hint count refusals.
//! These tests exercise `||z||_inf < gamma1 - beta` and
//! `Error::NonCanonical("hint counts")`. With `signing` they also check
//! `BoundedVerifyingKey::prepare` acceptance for all three parameter sets.
//!
//! Default-feature limit: `BoundedVerifyingKey::prepare` fixes an empty context,
//! while every accepting pure NIST ACVP case in `sigver_pure.bin` carries a
//! non-empty context. Real-key accepting `prepare` coverage therefore runs under
//! `#[cfg(feature = "signing")]` using the official NIST `keygen.bin` keypairs;
//! default builds exercise `prepare` acceptance on synthetic `t1 = 0` keys and
//! `prepare` refusals on the stored NIST cases.

use crate::bounded::{BoundedVerifyingKey, KeyScratch};
use crate::error::Error;
use crate::expand::sample_in_ball;
use crate::hash::challenge_hash;
use crate::hoisted::test_support::{direct_public_key, direct_signature};
use crate::hoisted::ExpandedVerifyingKey;
use crate::packing::{pk_decode, sig_decode, sig_encode};
use crate::params::ParameterSet;
use crate::public;
use crate::scheme::verify;
use crate::PolyVec;

use super::{
    ref_params, ref_sample_in_ball, ref_sig_precheck, set_index, SigPrecheck, SigVerCase,
    SigVerMode, REF_RING_DEGREE,
};

#[cfg(any(feature = "prover", feature = "signing"))]
use super::{parse_keygen, KEYGEN_BYTES};

#[cfg(feature = "prover")]
use super::REF_Q;
#[cfg(feature = "prover")]
use crate::bounded::MATRIX_BLOCKS_PER_ENTRY;

#[cfg(feature = "signing")]
use super::{assert_hint_tuples_and_slack, ref_shake256_64, ref_w1_encode};
#[cfg(feature = "signing")]
use crate::bounded::PreparedBatch;
#[cfg(feature = "signing")]
use crate::packing::sk_decode;
#[cfg(feature = "signing")]
use crate::scheme::{sign, sign_internal};

const MSG_VERIFY_FAILED: &str = "signature verification failed";
const MSG_HINT_COUNTS: &str = "non-canonical encoding: hint counts";
const MSG_HINT_ORDER: &str = "non-canonical encoding: hint positions not increasing";
const MSG_HIGH_BITS: &str = "non-canonical encoding: high bits";
const MSG_CTX_TOO_LONG: &str = "context exceeds 255 bytes";

fn assert_err_msg(err: Error, expected: Error, expected_msg: &str, tag: &str) {
    assert_eq!(err, expected, "{tag}");
    assert_eq!(err.to_string(), expected_msg, "{tag}: display");
}

fn assert_invalid_len(err: Error, what: &'static str, expected: usize, got: usize, tag: &str) {
    let want = Error::InvalidLength {
        what,
        expected,
        got,
    };
    let msg = format!("{what}: expected {expected} bytes, got {got}");
    assert_err_msg(err, want, &msg, tag);
}

struct SigPaths<'a> {
    case: &'a SigVerCase<'a>,
    is_pure: bool,
    expanded: ExpandedVerifyingKey,
    bounded: BoundedVerifyingKey,
    mu: [u8; 64],
    tag: String,
}

impl<'a> SigPaths<'a> {
    fn from_accepting(case: &'a SigVerCase<'a>, is_pure: bool) -> Self {
        let tag = format!(
            "{} tgId={} tcId={} pure={is_pure}",
            case.set.name(),
            case.tg_id,
            case.tc_id
        );
        let (pk, msg, ctx, sig) = (case.pk, case.message, case.context, case.signature);
        let expanded = ExpandedVerifyingKey::new(case.set, pk).expect(&tag);
        let bounded = BoundedVerifyingKey::new(case.set, pk).expect(&tag);
        let mu: [u8; 64] = if is_pure {
            assert!(verify(case.set, pk, msg, ctx, sig).is_ok(), "{tag}");
            assert!(expanded.verify(msg, ctx, sig).is_ok(), "{tag}");
            expanded.message_representative(msg, ctx).expect(&tag)
        } else {
            let mu: [u8; 64] = case.mu.try_into().expect("64-byte mu");
            assert!(expanded.verify_with_mu(&mu, sig).is_ok(), "{tag}");
            mu
        };
        Self {
            case,
            is_pure,
            expanded,
            bounded,
            mu,
            tag,
        }
    }

    fn assert_refused(&self, bad_sig: &[u8], expected: Error, expected_msg: &str) {
        let case = self.case;
        let tag = &self.tag;
        let (pk, msg, ctx) = (case.pk, case.message, case.context);
        let decode_err = sig_decode(case.set.params(), bad_sig).err().expect(tag);
        assert_err_msg(decode_err, expected, expected_msg, tag);
        if self.is_pure {
            let e1 = verify(case.set, pk, msg, ctx, bad_sig).unwrap_err();
            assert_err_msg(e1, expected, expected_msg, tag);
            let e2 = self.expanded.verify(msg, ctx, bad_sig).unwrap_err();
            assert_err_msg(e2, expected, expected_msg, tag);
        }
        let res3 = self.expanded.verify_with_mu(&self.mu, bad_sig);
        assert_err_msg(res3.unwrap_err(), expected, expected_msg, tag);
        let e4 = self.bounded.prepare(msg, bad_sig).unwrap_err();
        assert_err_msg(e4, expected, expected_msg, tag);
    }
}

fn for_each_accepting_path(mut check: impl FnMut(&SigPaths<'_>)) {
    for mode in [SigVerMode::Pure, SigVerMode::ExternalMu] {
        mode.for_each_accepting(|case| {
            let paths = SigPaths::from_accepting(case, mode == SigVerMode::Pure);
            check(&paths);
        });
    }
}

// Positions of the norm-bound rows: every polynomial of z at its first
// coefficient, at one interior coefficient and at its last coefficient.
fn z_norm_positions(l: usize) -> Vec<(usize, usize)> {
    (0..l)
        .flat_map(|poly_idx| {
            let interior = (97 * poly_idx + 1) % REF_RING_DEGREE;
            [0, interior, REF_RING_DEGREE - 1].map(|coeff_idx| (poly_idx, coeff_idx))
        })
        .collect()
}

// Returns the number of rows skipped because the stored coefficient already
// has the value of the row.
fn check_z_norm_on_case(paths: &SigPaths<'_>) -> usize {
    let case = paths.case;
    let p = case.set.params();
    let rp = ref_params(case.set);
    let bound = rp.gamma1 as i32 - rp.beta as i32;
    let tag = &paths.tag;
    let (pk, msg, ctx, sig) = (case.pk, case.message, case.context, case.signature);

    let parts = sig_decode(p, sig).expect(tag);
    assert!(!parts.z.exceeds_norm(bound), "{tag}: base z in range");

    let positions = z_norm_positions(rp.l);
    assert_eq!(positions.len(), 3 * rp.l, "{tag}: three rows a polynomial");
    let mut skipped = 0usize;
    for (poly_idx, coeff_idx) in positions {
        let orig = parts.z.v[poly_idx].c[coeff_idx];
        let mut below_rows = 0usize;
        for (coeff, expect_hash) in [
            (bound, false),
            (-bound, false),
            (bound - 1, true),
            (-(bound - 1), true),
        ] {
            if orig == coeff {
                // The stored coefficient is this value already, so writing it
                // changes nothing. The base z is in range (asserted above), so
                // this can only be one of the two accepted values; the row of
                // the other sign holds this position (counted below).
                assert!(expect_hash, "{tag}: stored z[{poly_idx}][{coeff_idx}]");
                skipped += 1;
                continue;
            }
            below_rows += usize::from(expect_hash);
            let mut z_mut = parts.z.clone();
            z_mut.v[poly_idx].c[coeff_idx] = coeff;
            let mutated = sig_encode(p, &parts.c_tilde, &z_mut, &parts.h);

            // Earlier checks pass: canonical signature decode succeeds with exact z and h.
            let decoded = sig_decode(p, &mutated).expect(tag);
            assert_eq!(decoded.c_tilde, parts.c_tilde, "{tag}");
            assert_eq!(decoded.z, z_mut, "{tag}");
            assert_eq!(decoded.h, parts.h, "{tag}");
            let want_pre = if expect_hash {
                SigPrecheck::WellFormedInRange
            } else {
                SigPrecheck::ZOutOfRange
            };
            assert_eq!(ref_sig_precheck(case.set, &mutated), want_pre, "{tag}");

            if paths.is_pure {
                let e1 = verify(case.set, pk, msg, ctx, &mutated).unwrap_err();
                assert_err_msg(e1, Error::VerificationFailed, MSG_VERIFY_FAILED, tag);
                let e2 = paths.expanded.verify(msg, ctx, &mutated).unwrap_err();
                assert_err_msg(e2, Error::VerificationFailed, MSG_VERIFY_FAILED, tag);
            }
            let e3 = paths.expanded.verify_with_mu(&paths.mu, &mutated);
            let e3 = e3.unwrap_err();
            assert_err_msg(e3, Error::VerificationFailed, MSG_VERIFY_FAILED, tag);

            // Pin that +/- (gamma1 - beta) fails at the norm check before hashing w1',
            // while +/- (gamma1 - beta - 1) passes the norm check and fails at challenge hash.
            let c = sample_in_ball(p, &decoded.c_tilde);
            let mut hash_called = false;
            let core_res = paths.expanded.verify_core(decoded, c, |w1_bytes| {
                hash_called = true;
                (challenge_hash(p, &paths.mu, w1_bytes), ())
            });
            assert_eq!(core_res.unwrap_err(), Error::VerificationFailed, "{tag}");
            let pos = format!("{tag}: z[{poly_idx}][{coeff_idx}]={coeff}");
            assert_eq!(hash_called, expect_hash, "{pos}");
        }
        let pos = format!("{tag}: z[{poly_idx}][{coeff_idx}]");
        // Cannot fail: a coefficient equals at most one of the two accepted
        // values, so the row of the other sign ran. The skips are counted and
        // pinned by the caller.
        assert!(below_rows >= 1, "{pos}: no row just below the bound");
    }
    skipped
}

#[test]
fn reject_z_norm_bound_on_acvp_and_direct_signatures() {
    let mut skipped = [0usize; 3];
    for_each_accepting_path(|paths| {
        skipped[set_index(paths.case.set)] += check_z_norm_on_case(paths);
    });
    // Rows skipped over the stored cases, per parameter set: the number of
    // norm positions at which a stored coefficient already equals one of the
    // two accepted boundary values (the figure observed on the stored files).
    assert_eq!(skipped, [0, 0, 0], "skipped norm rows");

    // Also hold the norm check on public APIs directly with t1 = 0 signatures
    // whose challenge hash matches even when ||z||_inf >= gamma1 - beta.
    let mut direct_counts = [0usize; 3];
    let mut direct_rows = [0usize; 3];
    for set in ParameterSet::ALL {
        direct_counts[set_index(set)] += 1;
        let rp = ref_params(set);
        let bound = rp.gamma1 as i32 - rp.beta as i32;
        let pk = direct_public_key(set);
        let bounded = BoundedVerifyingKey::new(set, &pk)
            .unwrap_or_else(|err| panic!("{} direct bounded key: {err}", set.name()));
        let zero_h = PolyVec::zero(rp.k);
        let msg = b"norm-bound";
        let name = set.name();
        for (poly_idx, coeff_idx) in z_norm_positions(rp.l) {
            for (coeff, accept) in [
                (bound - 1, true),
                (-(bound - 1), true),
                (bound, false),
                (-bound, false),
            ] {
                direct_rows[set_index(set)] += 1;
                let mut z = PolyVec::zero(rp.l);
                z.v[poly_idx].c[coeff_idx] = coeff;
                let (key, mu, sig) = direct_signature(set, msg, b"", &z, &zero_h);
                let tag = format!("{name} direct z[{poly_idx}][{coeff_idx}]={coeff}");
                if accept {
                    assert!(verify(set, &pk, msg, b"", &sig).is_ok(), "{tag}");
                    assert!(key.verify(msg, b"", &sig).is_ok(), "{tag}");
                    assert!(key.verify_with_mu(&mu, &sig).is_ok(), "{tag}");
                    assert!(bounded.prepare(msg, &sig).is_ok(), "{tag}");
                } else {
                    let errs = [
                        verify(set, &pk, msg, b"", &sig).unwrap_err(),
                        key.verify(msg, b"", &sig).unwrap_err(),
                        key.verify_with_mu(&mu, &sig).unwrap_err(),
                        bounded.prepare(msg, &sig).unwrap_err(),
                    ];
                    for err in errs {
                        assert_err_msg(err, Error::VerificationFailed, MSG_VERIFY_FAILED, &tag);
                    }
                }
            }
        }
    }
    assert_eq!(direct_counts, [1, 1, 1]);
    // Four values at three coefficients of each of the l = 4, 5, 7 polynomials.
    assert_eq!(direct_rows, [48, 60, 84]);
}

fn check_hint_weight_at_and_over_omega(paths: &SigPaths<'_>) {
    let case = paths.case;
    let p = case.set.params();
    let rp = ref_params(case.set);
    let omega = rp.omega as usize;
    let hint_off = rp.signature_bytes - (omega + rp.k);
    let tag = &paths.tag;
    let parts = sig_decode(p, case.signature).expect(tag);

    // 1. Exact omega ones (the format's maximum admitted weight): sig_decode
    // accepts, and verification fails later at the challenge comparison.
    let mut h_at_omega = parts.h.clone();
    let mut ones: usize = h_at_omega
        .v
        .iter()
        .flat_map(|poly| &poly.c)
        .filter(|&&c| c != 0)
        .count();
    assert!(ones < omega, "{tag}: expected hint slack below omega");
    for slot in &mut h_at_omega.v[rp.k - 1].c {
        if ones == omega {
            break;
        }
        if *slot == 0 {
            *slot = 1;
            ones += 1;
        }
    }
    assert_eq!(ones, omega, "{tag}: exact omega weight");
    let sig_at_omega = sig_encode(p, &parts.c_tilde, &parts.z, &h_at_omega);
    let dec_at_omega = sig_decode(p, &sig_at_omega).expect(tag);
    assert_eq!(dec_at_omega.h, h_at_omega, "{tag}");
    let pre_ok = ref_sig_precheck(case.set, &sig_at_omega);
    assert_eq!(pre_ok, SigPrecheck::WellFormedInRange, "{tag}");
    let e_cmp = paths.expanded.verify_with_mu(&paths.mu, &sig_at_omega);
    let e_cmp = e_cmp.unwrap_err();
    assert_err_msg(e_cmp, Error::VerificationFailed, MSG_VERIFY_FAILED, tag);

    // 2. More than omega ones (omega + 1): the FIPS 204 HintBitPack region is
    // omega + k bytes (omega position slots then k cumulative count bytes), so
    // an (omega + 1)-th one overflows into y[omega] (the first count byte) and
    // sets the last count byte to omega + 1. Placing the (omega + 1)-th one at
    // index `first` keeps y[omega] == first and all counts 0..k-1 valid, so
    // `end > omega` at polynomial k - 1 is the first check to refuse.
    let first = omega.div_ceil(2);
    let last = omega - first;
    let mut h_over = PolyVec::zero(rp.k);
    h_over.v[0].c[..first].fill(1);
    h_over.v[rp.k - 1].c[..last].fill(1);
    h_over.v[rp.k - 1].c[first] = 1;
    let sig_over = sig_encode(p, &parts.c_tilde, &parts.z, &h_over);
    assert_eq!(sig_over[hint_off + omega], first as u8, "{tag}");
    let end_byte = sig_over[hint_off + omega + rp.k - 1];
    assert_eq!(end_byte, (omega + 1) as u8, "{tag}");
    let pre_over = ref_sig_precheck(case.set, &sig_over);
    assert_eq!(pre_over, SigPrecheck::HintCounts, "{tag}");
    let want = Error::NonCanonical("hint counts");
    paths.assert_refused(&sig_over, want, MSG_HINT_COUNTS);
}

fn check_hint_count_byte_mutations(paths: &SigPaths<'_>) {
    let case = paths.case;
    let rp = ref_params(case.set);
    let omega = rp.omega as usize;
    let hint_off = rp.signature_bytes - (omega + rp.k);
    let sig = case.signature;
    let tag = &paths.tag;

    // Direct cumulative count byte mutations on the accepting NIST signature:
    // (a) final count > omega, (b) first count > omega, (c) final count == 255,
    // (d) decreasing count at poly 1, (e) decreasing count at poly k - 1.
    let c0 = sig[hint_off + omega];
    let c_prev = sig[hint_off + omega + rp.k - 2];
    assert!(c0 > 0, "{tag}: poly 0 must carry hints");
    assert!(c_prev > 0, "{tag}: poly k - 2 must carry hints");
    let count_mutations = [
        (hint_off + omega + rp.k - 1, (omega + 1) as u8),
        (hint_off + omega, (omega + 1) as u8),
        (hint_off + omega + rp.k - 1, u8::MAX),
        (hint_off + omega + 1, c0 - 1),
        (hint_off + omega + rp.k - 1, c_prev - 1),
    ];
    for (byte_pos, new_val) in count_mutations {
        let mut bad = sig.to_vec();
        bad[byte_pos] = new_val;
        let pre = ref_sig_precheck(case.set, &bad);
        assert_eq!(pre, SigPrecheck::HintCounts, "{tag}: pos={byte_pos}");
        let want = Error::NonCanonical("hint counts");
        paths.assert_refused(&bad, want, MSG_HINT_COUNTS);
    }
}

#[test]
fn reject_hint_counts_and_over_omega_weight_on_acvp() {
    for_each_accepting_path(|paths| {
        check_hint_weight_at_and_over_omega(paths);
        check_hint_count_byte_mutations(paths);
    });
}

#[test]
fn reject_duplicate_hint_position_on_acvp() {
    for_each_accepting_path(|paths| {
        let case = paths.case;
        let rp = ref_params(case.set);
        let omega = rp.omega as usize;
        let hint_off = rp.signature_bytes - (omega + rp.k);
        let tag = &paths.tag;
        assert!(case.signature[hint_off + omega] >= 2, "{tag}");

        let mut bad = case.signature.to_vec();
        // Equal consecutive indices pin `<=` against weakening to `<`.
        bad[hint_off + 1] = bad[hint_off];
        assert_eq!(ref_sig_precheck(case.set, &bad), SigPrecheck::HintOrder);
        let want = Error::NonCanonical("hint positions not increasing");
        paths.assert_refused(&bad, want, MSG_HINT_ORDER);
    });
}

#[test]
fn reject_context_too_long_on_acvp() {
    let ctx_255 = [0x5Au8; 255];
    let ctx_256 = [0x5Au8; 256];

    SigVerMode::Pure.for_each_accepting(|case| {
        let tag = format!("{} tcId={}", case.set.name(), case.tc_id);
        let (pk, msg, ctx, sig) = (case.pk, case.message, case.context, case.signature);
        let expanded = ExpandedVerifyingKey::new(case.set, pk).expect(&tag);
        assert!(verify(case.set, pk, msg, ctx, sig).is_ok(), "{tag}");
        assert!(expanded.verify(msg, ctx, sig).is_ok(), "{tag}");

        // Boundary 255 bytes passes pure_prefix; verification fails later at challenge hash.
        assert_ne!(ctx, ctx_255.as_slice(), "{tag}");
        assert!(expanded.message_representative(msg, &ctx_255).is_ok());
        assert!(public::message_representative(pk, msg, &ctx_255).is_ok());
        assert!(public::mu_from_tr(expanded.tr(), msg, &ctx_255).is_ok());
        let e_255 = verify(case.set, pk, msg, &ctx_255, sig).unwrap_err();
        assert_err_msg(e_255, Error::VerificationFailed, MSG_VERIFY_FAILED, &tag);

        // 256 bytes refuses at pure_prefix on every pure-mode entry point.
        let errs = [
            verify(case.set, pk, msg, &ctx_256, sig).unwrap_err(),
            expanded.verify(msg, &ctx_256, sig).unwrap_err(),
            expanded.message_representative(msg, &ctx_256).unwrap_err(),
            public::message_representative(pk, msg, &ctx_256).unwrap_err(),
            public::mu_from_tr(expanded.tr(), msg, &ctx_256).unwrap_err(),
        ];
        for err in errs {
            assert_err_msg(err, Error::ContextTooLong, MSG_CTX_TOO_LONG, &tag);
        }
    });
}

#[test]
fn reject_context_too_long_in_batch_representatives_on_acvp() {
    // With parallel verification the last context follows four chunks of
    // 64 kernel batches. Checking contexts one chunk at a time would allow
    // earlier writes before refusal. This input spans multiple chunks for
    // any MU_BATCHES_PER_CHUNK up to 256. The serial path uses one chunk.
    let count = 4 * 64 * dovetail_keccak::backend_parallel_width() + 1;
    let ctx_255 = [0x5Au8; 255];
    let ctx_256 = [0x5Au8; 256];
    let untouched = [0xA5u8; 64];

    SigVerMode::Pure.for_each_accepting(|case| {
        let tag = format!("{} tcId={}", case.set.name(), case.tc_id);
        let expanded = ExpandedVerifyingKey::new(case.set, case.pk).expect(&tag);
        let tr = expanded.tr();
        let mut inputs = vec![(tr, b"m".as_slice(), b"".as_slice()); count];
        inputs[0] = (tr, case.message, case.context);

        // 255 bytes in the last place: every row is written, equals the
        // representative of its input alone, and row 0 verifies the stored signature.
        inputs[count - 1].2 = ctx_255.as_slice();
        let mut out = vec![untouched; count];
        public::message_representatives_into(&inputs, &mut out).expect(&tag);
        for ((row_tr, row_msg, row_ctx), row) in inputs.iter().zip(&out) {
            let alone = public::mu_from_tr(row_tr, row_msg, row_ctx).expect(&tag);
            assert_eq!(*row, alone, "{tag}");
        }
        let accepted = expanded.verify_with_mu(&out[0], case.signature);
        assert!(accepted.is_ok(), "{tag}");

        // 256 bytes in the last place: the batch is refused and no row is written.
        inputs[count - 1].2 = ctx_256.as_slice();
        let mut out = vec![untouched; count];
        let err = public::message_representatives_into(&inputs, &mut out).unwrap_err();
        assert_err_msg(err, Error::ContextTooLong, MSG_CTX_TOO_LONG, &tag);
        let kept = out.iter().all(|row| *row == untouched);
        assert!(kept, "{tag}: a row was written before the refusal");
    });
}

#[test]
fn reject_context_too_long_at_every_place_of_a_small_batch() {
    // Each batch fits in one chunk. Frame construction must reject a long
    // context at any position before writing the first representative.
    let tr = [7u8; 64];
    let ctx_255 = [0x5Au8; 255];
    let ctx_256 = [0x5Au8; 256];
    let untouched = [0xA5u8; 64];
    let mut rows = 0usize;

    for count in [1usize, 2, 5] {
        for bad in 0..count {
            let tag = format!("batch of {count}, place {bad}");
            let mut inputs = vec![(&tr, b"m".as_slice(), b"".as_slice()); count];

            // 255 bytes: every row is written and equals the representative
            // of its input alone.
            inputs[bad].2 = ctx_255.as_slice();
            let mut out = vec![untouched; count];
            public::message_representatives_into(&inputs, &mut out).expect(&tag);
            for ((row_tr, row_msg, row_ctx), row) in inputs.iter().zip(&out) {
                let alone = public::mu_from_tr(row_tr, row_msg, row_ctx).expect(&tag);
                assert_eq!(*row, alone, "{tag}");
            }

            // 256 bytes: the batch is refused and no row is written.
            inputs[bad].2 = ctx_256.as_slice();
            let mut out = vec![untouched; count];
            let err = public::message_representatives_into(&inputs, &mut out).unwrap_err();
            assert_err_msg(err, Error::ContextTooLong, MSG_CTX_TOO_LONG, &tag);
            let kept = out.iter().all(|row| *row == untouched);
            assert!(kept, "{tag}: a row was written before the refusal");
            rows += 1;
        }
    }
    assert_eq!(rows, 8);
}

#[test]
fn reject_pk_and_sig_short_and_long_lengths_on_acvp() {
    SigVerMode::Pure.for_each_accepting(|case| {
        let p = case.set.params();
        let rp = ref_params(case.set);
        let tag = format!("{} tcId={}", case.set.name(), case.tc_id);
        let (pk, msg, ctx, sig) = (case.pk, case.message, case.context, case.signature);
        let expanded = ExpandedVerifyingKey::new(case.set, pk).expect(&tag);
        let bounded = BoundedVerifyingKey::new(case.set, pk).expect(&tag);
        let mu = expanded.message_representative(msg, ctx).expect(&tag);
        assert!(verify(case.set, pk, msg, ctx, sig).is_ok(), "{tag}");
        let mut good_scratch = KeyScratch::new(case.set);
        let good_batch = BoundedVerifyingKey::new_batch(case.set, &[pk]);
        let good_hashes = public::key_hashes(case.set, &[pk]);
        assert!(good_batch[0].is_ok(), "{tag}: new_batch");
        assert!(good_scratch.expand(pk).is_ok(), "{tag}: scratch");
        assert!(public::shifted_t1(case.set, pk).is_ok(), "{tag}: t1");
        assert_eq!(good_hashes[0].expect(&tag), *expanded.tr(), "{tag}");
        assert!(pk_decode(p, pk).is_ok(), "{tag}: pk_decode");

        // Public key one byte short and one byte long across every key-decoding path.
        let mut pk_long = pk.to_vec();
        pk_long.push(0);
        for bad_pk in [&pk[..rp.public_key_bytes - 1], pk_long.as_slice()] {
            let got = bad_pk.len();
            let mut scratch = KeyScratch::new(case.set);
            let batch = BoundedVerifyingKey::new_batch(case.set, &[bad_pk]);
            let hashes = public::key_hashes(case.set, &[bad_pk]);
            let errs = [
                verify(case.set, bad_pk, msg, ctx, sig).unwrap_err(),
                ExpandedVerifyingKey::new(case.set, bad_pk).unwrap_err(),
                BoundedVerifyingKey::new(case.set, bad_pk).unwrap_err(),
                *batch[0].as_ref().unwrap_err(),
                scratch.expand(bad_pk).unwrap_err(),
                public::shifted_t1(case.set, bad_pk).unwrap_err(),
                hashes[0].unwrap_err(),
                pk_decode(p, bad_pk).unwrap_err(),
            ];
            for err in errs {
                assert_invalid_len(err, "public key", rp.public_key_bytes, got, &tag);
            }
        }

        // Signature one byte short and one byte long across every sig-decoding path.
        let mut sig_long = sig.to_vec();
        sig_long.push(0);
        for bad_sig in [&sig[..rp.signature_bytes - 1], sig_long.as_slice()] {
            let got = bad_sig.len();
            let errs = [
                verify(case.set, pk, msg, ctx, bad_sig).unwrap_err(),
                expanded.verify(msg, ctx, bad_sig).unwrap_err(),
                expanded.verify_with_mu(&mu, bad_sig).unwrap_err(),
                bounded.prepare(msg, bad_sig).unwrap_err(),
                sig_decode(p, bad_sig).err().expect(&tag),
            ];
            for err in errs {
                assert_invalid_len(err, "signature", rp.signature_bytes, got, &tag);
            }
        }
    });
}

#[test]
fn reject_wrong_c_tilde_length_in_public_challenge_on_acvp() {
    SigVerMode::Pure.for_each_accepting(|case| {
        let rp = ref_params(case.set);
        let tag = format!("{} tcId={}", case.set.name(), case.tc_id);
        let c_tilde = &case.signature[..rp.c_tilde_bytes];

        // Unmodified seed succeeds and matches independent SampleInBall.
        let got_c = public::challenge(case.set, c_tilde).expect(&tag);
        assert_eq!(got_c.coeffs(), &ref_sample_in_ball(rp.tau, c_tilde));

        // Short, long, and empty seeds refuse with exact InvalidLength.
        let mut long_seed = c_tilde.to_vec();
        long_seed.push(0);
        for bad in [&c_tilde[..rp.c_tilde_bytes - 1], long_seed.as_slice(), &[]] {
            let err = public::challenge(case.set, bad).unwrap_err();
            assert_invalid_len(err, "challenge seed", rp.c_tilde_bytes, bad.len(), &tag);
        }

        // Cross-parameter-set confusion refuses with the target set's expected length.
        for other in ParameterSet::ALL.into_iter().filter(|&s| s != case.set) {
            let want_len = ref_params(other).c_tilde_bytes;
            let err = public::challenge(other, c_tilde).unwrap_err();
            assert_invalid_len(err, "challenge seed", want_len, c_tilde.len(), &tag);
        }
    });
}

#[test]
fn reject_bad_w1_shape_and_range_in_public_w1_challenge_on_acvp() {
    SigVerMode::Pure.for_each_accepting(|case| {
        let rp = ref_params(case.set);
        let m = rp.high_bits_modulus as i32;
        let tag = format!("{} tcId={}", case.set.name(), case.tc_id);
        let key = ExpandedVerifyingKey::new(case.set, case.pk).expect(&tag);
        let mu = key
            .message_representative(case.message, case.context)
            .expect(&tag);
        let verified = key
            .verify(case.message, case.context, case.signature)
            .expect(&tag);
        let w1: Vec<[i32; REF_RING_DEGREE]> = verified
            .w1_prime()
            .polys()
            .iter()
            .map(|poly| *poly.coeffs())
            .collect();

        // Unmodified w1 vector succeeds and reproduces c_tilde.
        let got = public::w1_challenge(case.set, &mu, &w1).expect(&tag);
        assert_eq!(got.as_slice(), verified.c_tilde(), "{tag}");

        // Wrong polynomial count (k - 1 and k + 1).
        let want = Error::NonCanonical("high bits");
        let mut too_many = w1.clone();
        too_many.push([0; REF_RING_DEGREE]);
        for bad in [&w1[..rp.k - 1], too_many.as_slice()] {
            let err = public::w1_challenge(case.set, &mu, bad).unwrap_err();
            assert_err_msg(err, want, MSG_HIGH_BITS, &tag);
        }

        // Coefficient below 0 and at high_bits_modulus (44 for 44; 16 for 65/87).
        for (poly_idx, coeff_idx, bad_val) in [(0, 0, -1), (rp.k - 1, REF_RING_DEGREE - 1, m)] {
            let mut bad = w1.clone();
            bad[poly_idx][coeff_idx] = bad_val;
            let err = public::w1_challenge(case.set, &mu, &bad).unwrap_err();
            assert_err_msg(err, want, MSG_HIGH_BITS, &tag);
        }

        // Exact top valid value (m - 1 = 43 for 44; 15 for 65/87) is accepted.
        let mut at_top = w1;
        at_top[rp.k - 1][REF_RING_DEGREE - 1] = m - 1;
        let out = public::w1_challenge(case.set, &mu, &at_top).expect(&tag);
        assert_eq!(out.len(), rp.c_tilde_bytes, "{tag}");
    });
}

#[test]
fn sampler_squeeze_block_counts_are_one_two_two_all_sets() {
    // Literals: the SHAKE256 blocks squeezed for the challenge sampler are
    // 1, 2, 2 for ML-DSA-44, 65, 87, which is 136, 272, 272 bytes.
    let blocks = ParameterSet::ALL.map(ParameterSet::challenge_blocks);
    assert_eq!(blocks, [1, 2, 2]);

    // The stream that `prepare` records has that length, read from the record.
    let msg = b"sampler-blocks";
    let mut lens = [0usize; 3];
    for set in ParameterSet::ALL {
        let rp = ref_params(set);
        let name = set.name();
        let pk = direct_public_key(set);
        let bounded = BoundedVerifyingKey::new(set, &pk)
            .unwrap_or_else(|err| panic!("{name} direct bounded key: {err}"));
        let (zero_z, zero_h) = (PolyVec::zero(rp.l), PolyVec::zero(rp.k));
        let (_, _, sig) = direct_signature(set, msg, b"", &zero_z, &zero_h);
        let record = bounded
            .prepare(msg, &sig)
            .unwrap_or_else(|err| panic!("{name} direct prepare: {err}"));
        lens[set_index(set)] = record.hash_trace().sample_in_ball().output().len();
    }
    assert_eq!(lens, [136, 272, 272]);
}

#[test]
#[cfg(feature = "prover")]
fn reject_stored_bounded_key_mutations_all_sets() {
    let mut per_set = [0usize; 3];
    for case in parse_keygen(KEYGEN_BYTES) {
        per_set[set_index(case.set)] += 1;
        let rp = ref_params(case.set);
        let tag = format!("{} keyGen tcId={}", case.set.name(), case.tc_id);
        let bounded = BoundedVerifyingKey::new(case.set, case.pk).expect(&tag);
        let mut bytes = Vec::new();
        bounded.write_stored(case.pk, &mut bytes);
        assert_eq!(bytes.len(), BoundedVerifyingKey::stored_bytes(case.set));
        assert!(BoundedVerifyingKey::read_stored(case.set, case.pk, &bytes).is_some());

        // Reject short, long and empty stored keys.
        let mut long = bytes.clone();
        long.push(0);
        for bad in [&bytes[..bytes.len() - 1], long.as_slice(), &[]] {
            let res = BoundedVerifyingKey::read_stored(case.set, case.pk, bad);
            assert!(res.is_none(), "{tag}: len");
        }

        // Reject mismatched public key bytes.
        let mut other_pk = case.pk.to_vec();
        *other_pk.last_mut().expect("non-empty pk") ^= 1;
        assert!(BoundedVerifyingKey::read_stored(case.set, &other_pk, &bytes).is_none());

        // Reject block counts below the ordinary budget of five.
        let blocks_off = rp.public_key_bytes;
        for low in [0u8, (MATRIX_BLOCKS_PER_ENTRY - 1) as u8] {
            let mut bad = bytes.clone();
            bad[blocks_off] = low;
            assert!(BoundedVerifyingKey::read_stored(case.set, case.pk, &bad).is_none());
        }

        // Allow one six-block entry. Reject seven blocks or two sixes.
        let blocks_end = blocks_off + rp.k * rp.l;
        let mut ok_six = bytes.clone();
        ok_six[blocks_off..blocks_end].fill(MATRIX_BLOCKS_PER_ENTRY as u8);
        ok_six[blocks_off] = 6;
        let res_six = BoundedVerifyingKey::read_stored(case.set, case.pk, &ok_six);
        assert!(res_six.is_some(), "{tag}: single 6-block entry");
        let mut bad_seven = bytes.clone();
        bad_seven[blocks_off] = 7;
        assert!(BoundedVerifyingKey::read_stored(case.set, case.pk, &bad_seven).is_none());
        let mut bad_two = bytes.clone();
        bad_two[blocks_off] = 6;
        bad_two[blocks_off + 1] = 6;
        assert!(BoundedVerifyingKey::read_stored(case.set, case.pk, &bad_two).is_none());

        // Accept 0 and q - 1 and reject matrix coefficients outside [0, q).
        let matrix_off = blocks_end + dovetail_keccak::SHAKE256_OUTPUT_64_BYTES;
        for val in [0, REF_Q - 1] {
            let mut ok_mat = bytes.clone();
            ok_mat[matrix_off..matrix_off + 4].copy_from_slice(&val.to_le_bytes());
            let res = BoundedVerifyingKey::read_stored(case.set, case.pk, &ok_mat);
            assert!(res.is_some(), "{tag}: mat={val}");
        }
        for val in [REF_Q, -1] {
            let mut bad = bytes.clone();
            bad[matrix_off..matrix_off + 4].copy_from_slice(&val.to_le_bytes());
            assert!(BoundedVerifyingKey::read_stored(case.set, case.pk, &bad).is_none());
        }

        // Vector coefficients must have magnitude strictly below 9q.
        let vec_tail = bytes.len() - 4;
        let bound = 9 * REF_Q;
        for val in [bound - 1, -(bound - 1)] {
            let mut ok_vec = bytes.clone();
            ok_vec[vec_tail..].copy_from_slice(&val.to_le_bytes());
            let res = BoundedVerifyingKey::read_stored(case.set, case.pk, &ok_vec);
            assert!(res.is_some(), "{tag}: vec={val}");
        }
        for val in [bound, -bound, i32::MIN] {
            let mut bad = bytes.clone();
            bad[vec_tail..].copy_from_slice(&val.to_le_bytes());
            assert!(BoundedVerifyingKey::read_stored(case.set, case.pk, &bad).is_none());
        }
    }
    assert_eq!(per_set, [3, 3, 3]);
}

#[test]
#[cfg(feature = "signing")]
fn reject_secret_key_wrong_length_on_acvp_keygen() {
    let mut per_set = [0usize; 3];
    for case in parse_keygen(KEYGEN_BYTES) {
        per_set[set_index(case.set)] += 1;
        let p = case.set.params();
        let tag = format!("{} keyGen tcId={}", case.set.name(), case.tc_id);
        let expected = case.sk.len();
        assert!(sk_decode(p, case.sk).is_ok(), "{tag}");
        let ok_sig = sign(case.set, case.sk, b"m", b"", &[0; 32]);
        assert!(ok_sig.is_ok(), "{tag}");

        let mut sk_long = case.sk.to_vec();
        sk_long.push(0);
        for bad_sk in [&case.sk[..expected - 1], sk_long.as_slice()] {
            let got = bad_sk.len();
            let e1 = sk_decode(p, bad_sk).err().expect(&tag);
            let e2 = sign(case.set, bad_sk, b"m", b"", &[0; 32]).unwrap_err();
            let e3 = sign_internal(case.set, bad_sk, &[b"m"], &[0; 32]).unwrap_err();
            for err in [e1, e2, e3] {
                assert_invalid_len(err, "secret key", expected, got, &tag);
            }
        }
    }
    assert_eq!(per_set, [3, 3, 3]);
}

#[cfg(feature = "signing")]
fn assert_prepare_rejections_from_valid(
    set: ParameterSet,
    bounded: &BoundedVerifyingKey,
    msg: &[u8],
    sig: &[u8],
    tag: &str,
) {
    let p = set.params();
    let rp = ref_params(set);
    let bound = rp.gamma1 as i32 - rp.beta as i32;
    let omega = rp.omega as usize;
    let hint_off = rp.signature_bytes - (omega + rp.k);
    let parts = sig_decode(p, sig).expect(tag);

    // Norm bound +/- (gamma1 - beta) and just below (gamma1 - beta - 1) at the
    // first, one interior and the last coefficient of every polynomial of z.
    // These rows do not isolate the norm check: `prepare` gives the same
    // `VerificationFailed` when the challenge hash fails, as it does for the
    // value just below the bound. The norm check is held by
    // `reject_z_norm_bound_on_acvp_and_direct_signatures`.
    for (poly_idx, coeff_idx) in z_norm_positions(rp.l) {
        let orig = parts.z.v[poly_idx].c[coeff_idx];
        let below = if orig == bound - 1 {
            -(bound - 1)
        } else {
            bound - 1
        };
        for coeff in [bound, -bound, below] {
            let mut z_mut = parts.z.clone();
            z_mut.v[poly_idx].c[coeff_idx] = coeff;
            let bad = sig_encode(p, &parts.c_tilde, &z_mut, &parts.h);
            let err = bounded.prepare(msg, &bad).unwrap_err();
            assert_err_msg(err, Error::VerificationFailed, MSG_VERIFY_FAILED, tag);
        }
    }

    // Hint count > omega and decreasing cumulative count.
    let mut bad_over = sig.to_vec();
    bad_over[hint_off + omega + rp.k - 1] = (omega + 1) as u8;
    let err_over = bounded.prepare(msg, &bad_over).unwrap_err();
    let hint_err = Error::NonCanonical("hint counts");
    assert_err_msg(err_over, hint_err, MSG_HINT_COUNTS, tag);

    let mut bad_dec = sig.to_vec();
    let i = (0..rp.k - 1)
        .find(|&i| bad_dec[hint_off + omega + i] > 0)
        .unwrap_or_else(|| panic!("{tag}: no hint before the last polynomial"));
    bad_dec[hint_off + omega + i + 1] = bad_dec[hint_off + omega + i] - 1;
    let err_dec = bounded.prepare(msg, &bad_dec).unwrap_err();
    assert_err_msg(err_dec, hint_err, MSG_HINT_COUNTS, tag);

    // Signature length (short and long) and mutated message.
    let mut sig_long = sig.to_vec();
    sig_long.push(0);
    for bad_sig in [&sig[..rp.signature_bytes - 1], sig_long.as_slice()] {
        let err = bounded.prepare(msg, bad_sig).unwrap_err();
        assert_invalid_len(err, "signature", rp.signature_bytes, bad_sig.len(), tag);
    }
    let mut bad_msg = msg.to_vec();
    bad_msg[0] ^= 1;
    let err_msg = bounded.prepare(&bad_msg, sig).unwrap_err();
    assert_err_msg(err_msg, Error::VerificationFailed, MSG_VERIFY_FAILED, tag);
}

#[test]
#[cfg(feature = "signing")]
fn bounded_prepare_accepts_and_rejects_empty_context_acvp_keys() {
    let mut per_set = [0usize; 3];
    let msg = b"Bounded preparation with empty context.";
    let rnd = [0u8; 32];

    for case in parse_keygen(KEYGEN_BYTES) {
        per_set[set_index(case.set)] += 1;
        let rp = ref_params(case.set);
        let tag = format!("{} keyGen tcId={}", case.set.name(), case.tc_id);
        let sig = sign(case.set, case.sk, msg, b"", &rnd).expect(&tag);
        let verified = verify(case.set, case.pk, msg, b"", &sig).expect(&tag);
        let bounded = BoundedVerifyingKey::new(case.set, case.pk).expect(&tag);

        let record = bounded.prepare(msg, &sig).expect(&tag);
        let ref_tr = ref_shake256_64(&[case.pk]);
        let ref_mu = ref_shake256_64(&[&ref_tr, &[0u8, 0u8], msg]);
        assert_eq!(record.parameter_set(), case.set, "{tag}");
        assert_eq!(record.tr(), &ref_tr, "{tag}: tr");
        assert_eq!(record.mu(), &ref_mu, "{tag}: mu");
        let rv = record.verified();
        assert_eq!(rv.c_tilde(), verified.c_tilde(), "{tag}");
        assert_eq!(rv.z(), verified.z(), "{tag}");
        assert_eq!(rv.hints(), verified.hints(), "{tag}");
        assert_eq!(rv.w1_prime(), verified.w1_prime(), "{tag}");
        assert_eq!(rv.w_approx(), verified.w_approx(), "{tag}");
        let ref_c = ref_sample_in_ball(rp.tau, rv.c_tilde());
        assert_eq!(rv.challenge().coeffs(), &ref_c, "{tag}");
        let ref_w1 = ref_w1_encode(case.set, rv.w1_prime());
        assert_eq!(record.w1_encoded(), ref_w1.as_slice(), "{tag}");
        let trace_hash = record.hash_trace().challenge_hash().output();
        assert_eq!(trace_hash, rv.c_tilde(), "{tag}");
        let trace_len = record.hash_trace().sample_in_ball().output().len();
        let want_len = case.set.challenge_blocks() * dovetail_keccak::SHAKE256_RATE_BYTES;
        assert_eq!(trace_len, want_len, "{tag}");
        assert_hint_tuples_and_slack(case.set, rv, &tag);

        let batch = PreparedBatch::new(case.set, vec![record]).expect(&tag);
        assert_eq!(batch.parameter_set(), case.set, "{tag}");
        assert_eq!(batch.records().len(), 1, "{tag}");

        assert_prepare_rejections_from_valid(case.set, &bounded, msg, &sig, &tag);
    }
    assert_eq!(per_set, [3, 3, 3]);
}
