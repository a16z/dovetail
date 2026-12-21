//! NIST ACVP FIPS 204 known-answer and differential tests for ML-DSA-65 and
//! ML-DSA-87, with ML-DSA-44 run through the same harness as a control.
//!
//! Embedded fixtures under `tests/fips204_kats/` are extracted verbatim from
//! `usnistgov/ACVP-Server` (`ML-DSA-sigVer-FIPS204` and `ML-DSA-keyGen-FIPS204`)
//! and verified against `tests/fips204_kats/SHA256SUMS.txt`. All public-API and
//! crate-internal KAT tests live in this single `#[cfg(test)]` module so the
//! fixture parsers and FIPS 204 reference functions are defined once without
//! widening module visibility.
//!
//! Scope limits (see `tests/fips204_kats/README.md` for details): no accepting
//! NIST case runs through `BoundedVerifyingKey::prepare` (all upstream pure
//! accepts have non-empty context while `prepare` fixes empty context), no
//! `sigGen` or pre-hash vectors are included, `keygen_internal` runs only under
//! `signing`, and no NIST case triggers `||z||_inf >= gamma1 - beta` or bad
//! hint counts.

use crate::bounded::{BoundedVerifyingKey, KeyScratch};
use crate::error::Error;
use crate::expand::sample_in_ball;
use crate::hash::challenge_hash;
use crate::hoisted::ExpandedVerifyingKey;
use crate::packing::{pk_decode, pk_encode, sig_decode, sig_encode, w1_encode};
#[cfg(feature = "signing")]
use crate::packing::{sk_decode, sk_encode, sk_len};
use crate::params::ParameterSet;
use crate::public;
use crate::rounding::{GAMMA2_32, GAMMA2_88};
#[cfg(feature = "signing")]
use crate::scheme::keygen_internal;
use crate::scheme::verify;

mod checks;

use checks::{
    assert_expected_rejection, assert_hint_tuples_and_slack, check_verified_shape, decompose_crate,
    ref_decompose, ref_sample_in_ball, ref_shake256, ref_shake256_64, ref_shifted_t1,
    ref_sig_precheck, ref_use_hint, ref_w1_encode, use_hint_crate, visit_hint_coefficients,
    SigPrecheck,
};

// ---- FIPS 204 Table 1 and Table 2 literal parameters for reference checks ----

const REF_Q: i32 = 8_380_417;
const REF_RING_DEGREE: usize = 256;
const REF_D_DROPPED_BITS: u32 = 13;

struct RefParams {
    k: usize,
    l: usize,
    eta: u32,
    tau: u32,
    beta: u32,
    gamma1: u32,
    gamma2: u32,
    omega: u32,
    c_tilde_bytes: usize,
    z_bits: u32,
    high_bits_modulus: u32,
    w1_bits: u32,
    w1_encode_bytes: usize,
    public_key_bytes: usize,
    signature_bytes: usize,
    nist_category: u8,
}

const REF_ML_DSA_44: RefParams = RefParams {
    k: 4,
    l: 4,
    eta: 2,
    tau: 39,
    beta: 78,
    gamma1: 131_072,
    gamma2: 95_232,
    omega: 80,
    c_tilde_bytes: 32,
    z_bits: 18,
    high_bits_modulus: 44,
    w1_bits: 6,
    w1_encode_bytes: 768,
    public_key_bytes: 1312,
    signature_bytes: 2420,
    nist_category: 2,
};

const REF_ML_DSA_65: RefParams = RefParams {
    k: 6,
    l: 5,
    eta: 4,
    tau: 49,
    beta: 196,
    gamma1: 524_288,
    gamma2: 261_888,
    omega: 55,
    c_tilde_bytes: 48,
    z_bits: 20,
    high_bits_modulus: 16,
    w1_bits: 4,
    w1_encode_bytes: 768,
    public_key_bytes: 1952,
    signature_bytes: 3309,
    nist_category: 3,
};

const REF_ML_DSA_87: RefParams = RefParams {
    k: 8,
    l: 7,
    eta: 2,
    tau: 60,
    beta: 120,
    gamma1: 524_288,
    gamma2: 261_888,
    omega: 75,
    c_tilde_bytes: 64,
    z_bits: 20,
    high_bits_modulus: 16,
    w1_bits: 4,
    w1_encode_bytes: 1024,
    public_key_bytes: 2592,
    signature_bytes: 4627,
    nist_category: 5,
};

const fn ref_params(set: ParameterSet) -> &'static RefParams {
    match set {
        ParameterSet::MlDsa44 => &REF_ML_DSA_44,
        ParameterSet::MlDsa65 => &REF_ML_DSA_65,
        ParameterSet::MlDsa87 => &REF_ML_DSA_87,
    }
}

const GAMMA2_44: i32 = REF_ML_DSA_44.gamma2 as i32;
const GAMMA2_65_87: i32 = REF_ML_DSA_65.gamma2 as i32;
const OMEGA_44: i32 = REF_ML_DSA_44.omega as i32;
const OMEGA_65: i32 = REF_ML_DSA_65.omega as i32;
const OMEGA_87: i32 = REF_ML_DSA_87.omega as i32;

const SIGVER_PURE_BYTES: &[u8] = include_bytes!("../tests/fips204_kats/sigver_pure.bin");
const SIGVER_EXTMU_BYTES: &[u8] = include_bytes!("../tests/fips204_kats/sigver_extmu.bin");
const KEYGEN_BYTES: &[u8] = include_bytes!("../tests/fips204_kats/keygen.bin");
const MANIFEST_TEXT: &str = include_str!("../tests/fips204_kats/SHA256SUMS.txt");

// ---- binary KAT parser ----

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> &'a [u8] {
        let end = self.pos.checked_add(n).expect("reader overflow");
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        slice
    }

    fn read_u8(&mut self) -> u8 {
        self.read_exact(1)[0]
    }

    fn read_u32(&mut self) -> u32 {
        u32::from_le_bytes(self.read_exact(4).try_into().expect("u32"))
    }

    fn read_bytes(&mut self) -> &'a [u8] {
        let len = usize::try_from(self.read_u32()).expect("usize");
        self.read_exact(len)
    }

    fn finish(self) {
        assert_eq!(self.pos, self.buf.len(), "trailing bytes in KAT fixture");
    }
}

fn set_from_id(id: u8) -> ParameterSet {
    match id {
        0 => ParameterSet::MlDsa44,
        1 => ParameterSet::MlDsa65,
        2 => ParameterSet::MlDsa87,
        other => panic!("unknown parameter set id {other}"),
    }
}

fn set_index(set: ParameterSet) -> usize {
    match set {
        ParameterSet::MlDsa44 => 0,
        ParameterSet::MlDsa65 => 1,
        ParameterSet::MlDsa87 => 2,
    }
}

struct SigVerCase<'a> {
    set: ParameterSet,
    passes: bool,
    tg_id: u32,
    tc_id: u32,
    pk: &'a [u8],
    message: &'a [u8],
    context: &'a [u8],
    mu: &'a [u8],
    signature: &'a [u8],
    reason: &'a str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SigVerMode {
    Pure,
    ExternalMu,
}

impl SigVerMode {
    fn cases(self) -> Vec<SigVerCase<'static>> {
        match self {
            Self::Pure => parse_sigver(SIGVER_PURE_BYTES, *b"ACVPSVP1"),
            Self::ExternalMu => parse_sigver(SIGVER_EXTMU_BYTES, *b"ACVPSVM1"),
        }
    }

    fn for_each_accepting(self, mut check: impl FnMut(&SigVerCase<'_>)) {
        let mut counts = [0usize; 3];
        for case in self.cases().iter().filter(|case| case.passes) {
            counts[set_index(case.set)] += 1;
            check(case);
        }
        let expected = match self {
            Self::Pure => [3, 3, 3],
            Self::ExternalMu => [2, 2, 2],
        };
        assert_eq!(counts, expected, "{self:?}");
    }
}

fn all_sigver_cases() -> impl Iterator<Item = SigVerCase<'static>> {
    SigVerMode::Pure
        .cases()
        .into_iter()
        .chain(SigVerMode::ExternalMu.cases())
}

fn parse_sigver(bytes: &[u8], expected_magic: [u8; 8]) -> Vec<SigVerCase<'_>> {
    let mut r = Reader::new(bytes);
    assert_eq!(r.read_exact(8), &expected_magic, "sigVer fixture magic");
    let count = usize::try_from(r.read_u32()).expect("count");
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let set = set_from_id(r.read_u8());
        let passes = match r.read_u8() {
            0 => false,
            1 => true,
            other => panic!("invalid passes byte {other}"),
        };
        let tg_id = r.read_u32();
        let tc_id = r.read_u32();
        let pk = r.read_bytes();
        let message = r.read_bytes();
        let context = r.read_bytes();
        let mu = r.read_bytes();
        let signature = r.read_bytes();
        let reason = core::str::from_utf8(r.read_bytes()).expect("utf-8 reason");
        out.push(SigVerCase {
            set,
            passes,
            tg_id,
            tc_id,
            pk,
            message,
            context,
            mu,
            signature,
            reason,
        });
    }
    r.finish();
    out
}

struct KeyGenCase<'a> {
    set: ParameterSet,
    tg_id: u32,
    tc_id: u32,
    seed: [u8; 32],
    pk: &'a [u8],
    sk: &'a [u8],
}

fn parse_keygen(bytes: &[u8]) -> Vec<KeyGenCase<'_>> {
    let mut r = Reader::new(bytes);
    assert_eq!(r.read_exact(8), b"ACVPKGN1", "keyGen fixture magic");
    let count = usize::try_from(r.read_u32()).expect("count");
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let set = set_from_id(r.read_u8());
        let tg_id = r.read_u32();
        let tc_id = r.read_u32();
        let seed: [u8; 32] = r.read_bytes().try_into().expect("32-byte seed");
        let pk = r.read_bytes();
        let sk = r.read_bytes();
        out.push(KeyGenCase {
            set,
            tg_id,
            tc_id,
            seed,
            pk,
            sk,
        });
    }
    r.finish();
    out
}

// ---- public-API tests ----

#[test]
fn fips204_table_1_matches_crate_params() {
    use crate::params::{D_DROPPED_BITS, Q, RING_DEGREE};
    use crate::reduce::QI;

    assert_eq!(Q, REF_Q as u32);
    assert_eq!(QI, REF_Q);
    assert_eq!(RING_DEGREE, REF_RING_DEGREE);
    assert_eq!(D_DROPPED_BITS, REF_D_DROPPED_BITS);
    assert_eq!(GAMMA2_88, REF_ML_DSA_44.gamma2 as i32);
    assert_eq!(GAMMA2_32, REF_ML_DSA_65.gamma2 as i32);
    assert_eq!(GAMMA2_32, REF_ML_DSA_87.gamma2 as i32);

    for set in ParameterSet::ALL {
        let crate_p = set.params();
        let ref_p = ref_params(set);
        let name = set.name();
        assert_eq!(crate_p.k(), ref_p.k, "{name}: k");
        assert_eq!(crate_p.l(), ref_p.l, "{name}: l");
        assert_eq!(crate_p.eta(), ref_p.eta, "{name}: eta");
        assert_eq!(crate_p.tau(), ref_p.tau, "{name}: tau");
        assert_eq!(crate_p.beta(), ref_p.beta, "{name}: beta");
        assert_eq!(crate_p.gamma1(), ref_p.gamma1, "{name}: gamma1");
        assert_eq!(crate_p.gamma2(), ref_p.gamma2, "{name}: gamma2");
        assert_eq!(crate_p.omega(), ref_p.omega, "{name}: omega");
        assert_eq!(
            crate_p.c_tilde_bytes(),
            ref_p.c_tilde_bytes,
            "{name}: c_tilde_bytes"
        );
        assert_eq!(crate_p.z_bits(), ref_p.z_bits, "{name}: z_bits");
        assert_eq!(
            crate_p.high_bits_modulus(),
            ref_p.high_bits_modulus,
            "{name}: high_bits_modulus"
        );
        assert_eq!(crate_p.w1_bits(), ref_p.w1_bits, "{name}: w1_bits");
        assert_eq!(
            crate_p.w1_encode_bytes(),
            ref_p.w1_encode_bytes,
            "{name}: w1_encode_bytes"
        );
        assert_eq!(
            crate_p.public_key_bytes(),
            ref_p.public_key_bytes,
            "{name}: public_key_bytes"
        );
        assert_eq!(
            crate_p.signature_bytes(),
            ref_p.signature_bytes,
            "{name}: signature_bytes"
        );
        assert_eq!(
            crate_p.nist_category(),
            ref_p.nist_category,
            "{name}: nist_category"
        );
    }
}

#[test]
fn embedded_kat_manifest_sha256_matches() {
    use core::fmt::Write as _;
    use sha2::{Digest, Sha256};

    let embedded: [(&str, &[u8]); 3] = [
        ("sigver_pure.bin", SIGVER_PURE_BYTES),
        ("sigver_extmu.bin", SIGVER_EXTMU_BYTES),
        ("keygen.bin", KEYGEN_BYTES),
    ];

    let mut checked = 0usize;
    for line in MANIFEST_TEXT.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (want_hash, name) = line
            .split_once("  ")
            .expect("manifest line must have `<sha256>  <filename>`");
        let (_, payload) = embedded
            .iter()
            .find(|(file_name, _)| *file_name == name)
            .unwrap_or_else(|| panic!("unexpected manifest file {name}"));
        let mut digest = String::with_capacity(64);
        for byte in Sha256::digest(payload) {
            write!(&mut digest, "{byte:02x}").expect("write hex");
        }
        assert_eq!(digest, want_hash, "sha256 mismatch for {name}");
        checked += 1;
    }
    assert_eq!(checked, embedded.len(), "manifest file count");
}

#[test]
fn acvp_sigver_pure_verdicts_and_error_classes() {
    let cases = SigVerMode::Pure.cases();
    assert_eq!(cases.len(), 22);

    let mut per_set_counts = [(0usize, 0usize); 3];
    for case in &cases {
        let idx = set_index(case.set);
        let tag = format!(
            "{} tgId={} tcId={} reason={}",
            case.set.name(),
            case.tg_id,
            case.tc_id,
            case.reason
        );
        let expanded = ExpandedVerifyingKey::new(case.set, case.pk).expect(&tag);
        let direct_res = verify(
            case.set,
            case.pk,
            case.message,
            case.context,
            case.signature,
        );
        let hoisted_res = expanded.verify(case.message, case.context, case.signature);

        if case.passes {
            per_set_counts[idx].0 += 1;
            let v1 = direct_res.expect(&tag);
            let v2 = hoisted_res.expect(&tag);
            check_verified_shape(case.set, case.signature, &v1, &tag);
            assert_eq!(v1.c_tilde(), v2.c_tilde(), "{tag}");
            assert_eq!(v1.w1_prime(), v2.w1_prime(), "{tag}");
            assert_eq!(v1.w_approx(), v2.w_approx(), "{tag}");
        } else {
            per_set_counts[idx].1 += 1;
            let err1 = direct_res.unwrap_err();
            let err2 = hoisted_res.unwrap_err();
            assert_eq!(err1, err2, "{tag}: direct vs hoisted error");
            assert_expected_rejection(case, err1, &tag);
        }
    }
    // 3 accepting per set; 4/4/5 rejecting (ML-DSA-87 has both hint_padding and hint_order in pure).
    assert_eq!(per_set_counts, [(3, 4), (3, 4), (3, 5)]);
}

#[test]
fn acvp_sigver_external_mu_verdicts_and_error_classes() {
    let cases = SigVerMode::ExternalMu.cases();
    assert_eq!(cases.len(), 19);

    let mut per_set_counts = [(0usize, 0usize); 3];
    let mut hint_kinds = [[false; 2]; 3];
    let mut record_hint = |idx: usize, pre: SigPrecheck| match pre {
        SigPrecheck::HintPadding => hint_kinds[idx][0] = true,
        SigPrecheck::HintOrder => hint_kinds[idx][1] = true,
        _ => {}
    };
    for case in SigVerMode::Pure.cases() {
        if !case.passes {
            let pre = ref_sig_precheck(case.set, case.signature);
            record_hint(set_index(case.set), pre);
        }
    }

    for case in &cases {
        let idx = set_index(case.set);
        let tag = format!(
            "{} extMu tgId={} tcId={} reason={}",
            case.set.name(),
            case.tg_id,
            case.tc_id,
            case.reason
        );
        let mu: [u8; 64] = case.mu.try_into().expect("64-byte mu");
        let expanded = ExpandedVerifyingKey::new(case.set, case.pk).expect(&tag);
        let res = expanded.verify_with_mu(&mu, case.signature);
        if case.passes {
            per_set_counts[idx].0 += 1;
            let verified = res.expect(&tag);
            check_verified_shape(case.set, case.signature, &verified, &tag);
        } else {
            per_set_counts[idx].1 += 1;
            let pre = assert_expected_rejection(case, res.unwrap_err(), &tag);
            record_hint(idx, pre);
        }
    }
    assert_eq!(per_set_counts, [(2, 5), (2, 4), (2, 4)]);
    // Every parameter set (44, 65, 87) covers both hint_padding and hint_order across the suite.
    assert_eq!(hint_kinds, [[true, true]; 3]);
}

#[test]
fn harness_controls_fail_on_mutations_and_wrong_context() {
    SigVerMode::Pure.for_each_accepting(|case| {
        let tag = format!("{} tcId={}", case.set.name(), case.tc_id);
        assert!(verify(
            case.set,
            case.pk,
            case.message,
            case.context,
            case.signature
        )
        .is_ok());

        // Mutate message.
        let mut bad_msg = case.message.to_vec();
        bad_msg[0] ^= 1;
        assert_eq!(
            verify(case.set, case.pk, &bad_msg, case.context, case.signature).unwrap_err(),
            Error::VerificationFailed,
            "{tag}: message bit flip"
        );

        // Mutate context.
        assert!(
            !case.context.is_empty(),
            "{tag}: expected non-empty ACVP context"
        );
        let mut bad_ctx = case.context.to_vec();
        bad_ctx[0] ^= 1;
        assert_eq!(
            verify(case.set, case.pk, case.message, &bad_ctx, case.signature).unwrap_err(),
            Error::VerificationFailed,
            "{tag}: context bit flip"
        );

        // Mutate c_tilde.
        let mut bad_sig = case.signature.to_vec();
        bad_sig[0] ^= 1;
        assert_eq!(
            verify(case.set, case.pk, case.message, case.context, &bad_sig).unwrap_err(),
            Error::VerificationFailed,
            "{tag}: c_tilde bit flip"
        );

        // Mutate public key.
        let mut bad_pk = case.pk.to_vec();
        bad_pk[0] ^= 1;
        assert_eq!(
            verify(
                case.set,
                &bad_pk,
                case.message,
                case.context,
                case.signature
            )
            .unwrap_err(),
            Error::VerificationFailed,
            "{tag}: pk bit flip"
        );

        // Length rejections and cross-parameter-set confusion.
        assert!(matches!(
            verify(
                case.set,
                case.pk,
                case.message,
                case.context,
                &case.signature[..case.signature.len() - 1]
            ),
            Err(Error::InvalidLength { .. })
        ));
        for other in ParameterSet::ALL.into_iter().filter(|&s| s != case.set) {
            assert!(matches!(
                verify(other, case.pk, case.message, case.context, case.signature),
                Err(Error::InvalidLength { .. })
            ));
        }

        // BoundedVerifyingKey::new admits every selected ACVP key, while prepare
        // fixes empty context and must reject non-empty-context ACVP signatures.
        let bounded = BoundedVerifyingKey::new(case.set, case.pk).expect(&tag);
        assert_eq!(
            bounded.prepare(case.message, case.signature).unwrap_err(),
            Error::VerificationFailed,
            "{tag}: bounded prepare must reject non-empty context"
        );
    });
}

#[test]
fn hint_tuple_for_and_slack_on_verified_acvp_signatures() {
    let mut checked = [0usize; 3];

    SigVerMode::Pure.for_each_accepting(|case| {
        let tag = format!("{} pure tcId={}", case.set.name(), case.tc_id);
        let verified = verify(
            case.set,
            case.pk,
            case.message,
            case.context,
            case.signature,
        )
        .expect(&tag);
        assert_hint_tuples_and_slack(case.set, &verified, &tag);
        checked[set_index(case.set)] += 1;
    });

    SigVerMode::ExternalMu.for_each_accepting(|case| {
        let tag = format!("{} extMu tcId={}", case.set.name(), case.tc_id);
        let mu: [u8; 64] = case.mu.try_into().expect("64-byte mu");
        let verified = ExpandedVerifyingKey::new(case.set, case.pk)
            .expect(&tag)
            .verify_with_mu(&mu, case.signature)
            .expect(&tag);
        assert_hint_tuples_and_slack(case.set, &verified, &tag);
        checked[set_index(case.set)] += 1;
    });

    assert_eq!(checked, [5, 5, 5]);
}

#[test]
fn public_components_and_hash_schedule_match_independent_fips204_on_acvp() {
    SigVerMode::Pure.for_each_accepting(|case| {
        let rp = ref_params(case.set);
        let tag = format!("{} pure tcId={}", case.set.name(), case.tc_id);
        let key = ExpandedVerifyingKey::new(case.set, case.pk).expect(&tag);
        let verified = key
            .verify(case.message, case.context, case.signature)
            .expect(&tag);

        // Public key hash tr = SHAKE256(pk, 64).
        let ref_tr = ref_shake256_64(&[case.pk]);
        assert_eq!(key.tr(), &ref_tr, "{tag}: key.tr");
        let hashes = public::key_hashes(case.set, &[case.pk]);
        assert_eq!(hashes, vec![Ok(ref_tr)], "{tag}: public::key_hashes");

        // BoundedVerifyingKey::new_batch and KeyScratch::expand.
        let batch = BoundedVerifyingKey::new_batch(case.set, &[case.pk]);
        assert_eq!(
            batch[0].as_ref().expect(&tag).verifying_key().tr(),
            &ref_tr,
            "{tag}: bounded batch tr"
        );
        let mut scratch = KeyScratch::new(case.set);
        let lent = scratch.expand(case.pk).expect(&tag);
        assert_eq!(lent.params().parameter_set(), case.set, "{tag}");

        // Shifted t1 decoding matches independent 10-bit SimpleBitUnpack << 13.
        let ref_t1 = ref_shifted_t1(case.set, case.pk);
        let pub_t1 = public::shifted_t1(case.set, case.pk).expect(&tag);
        let hoisted_t1 = key.shifted_t1();
        assert_eq!(pub_t1, hoisted_t1, "{tag}: shifted_t1 public vs hoisted");
        for (poly, expected) in pub_t1.polys().iter().zip(&ref_t1) {
            assert_eq!(poly.coeffs(), expected, "{tag}: shifted_t1 vs ref");
        }

        // Pure message representative mu = SHAKE256(tr || 0x00 || len(ctx) || ctx || msg, 64).
        let frame = [0u8, u8::try_from(case.context.len()).expect("ctx <= 255")];
        let ref_mu = ref_shake256_64(&[&ref_tr, &frame, case.context, case.message]);
        assert_eq!(
            key.message_representative(case.message, case.context),
            Ok(ref_mu),
            "{tag}: hoisted mu"
        );
        assert_eq!(
            public::message_representative(case.pk, case.message, case.context),
            Ok(ref_mu),
            "{tag}: public::message_representative"
        );
        assert_eq!(
            public::mu_from_tr(&ref_tr, case.message, case.context),
            Ok(ref_mu),
            "{tag}: public::mu_from_tr"
        );

        // SampleInBall matches independent FIPS 204 Algorithm 29 over sha3_legacy.
        let ref_c = ref_sample_in_ball(rp.tau, verified.c_tilde());
        let pub_c = public::challenge(case.set, verified.c_tilde()).expect(&tag);
        assert_eq!(pub_c.coeffs(), &ref_c, "{tag}: public::challenge vs ref");
        assert_eq!(
            verified.challenge().coeffs(),
            &ref_c,
            "{tag}: verified.challenge vs ref"
        );

        // w1Encode + challenge hash schedule matches independent w1Encode + sha3_legacy.
        let ref_w1_bytes = ref_w1_encode(case.set, verified.w1_prime());
        let mut ref_c_tilde = vec![0u8; rp.c_tilde_bytes];
        ref_shake256(&[&ref_mu, &ref_w1_bytes], &mut ref_c_tilde);
        assert_eq!(
            ref_c_tilde.as_slice(),
            verified.c_tilde(),
            "{tag}: ref c_tilde"
        );
        let w1_arrays: Vec<[i32; REF_RING_DEGREE]> = verified
            .w1_prime()
            .polys()
            .iter()
            .map(|poly| *poly.coeffs())
            .collect();
        assert_eq!(
            public::w1_challenge(case.set, &ref_mu, &w1_arrays),
            Ok(ref_c_tilde),
            "{tag}: public::w1_challenge"
        );
    });
}

#[test]
fn acvp_keygen_public_keys_sizes_decoding_and_tr() {
    let cases = parse_keygen(KEYGEN_BYTES);
    assert_eq!(cases.len(), 9);

    let mut per_set = [0usize; 3];
    for case in &cases {
        let rp = ref_params(case.set);
        let tag = format!(
            "{} keyGen tgId={} tcId={}",
            case.set.name(),
            case.tg_id,
            case.tc_id
        );
        per_set[set_index(case.set)] += 1;

        assert_eq!(case.pk.len(), rp.public_key_bytes, "{tag}: pk length");

        // Independent FIPS 204 Algorithm 6 seed expansion for rho = H(xi || k || l, 128)[..32].
        let mut expanded = [0u8; 128];
        ref_shake256(&[&case.seed, &[rp.k as u8], &[rp.l as u8]], &mut expanded);
        assert_eq!(&case.pk[..32], &expanded[..32], "{tag}: pk rho");
        assert_eq!(&case.sk[..32], &expanded[..32], "{tag}: sk rho");
        assert_eq!(&case.sk[32..64], &expanded[96..128], "{tag}: sk K");

        // Independent tr = SHAKE256(pk, 64) matches sk[64..128], ExpandedVerifyingKey, and key_hashes.
        let ref_tr = ref_shake256_64(&[case.pk]);
        assert_eq!(&case.sk[64..128], ref_tr.as_slice(), "{tag}: sk tr");
        let key = ExpandedVerifyingKey::new(case.set, case.pk).expect(&tag);
        assert_eq!(key.tr(), &ref_tr, "{tag}: ExpandedVerifyingKey::tr");
        assert_eq!(
            public::key_hashes(case.set, &[case.pk]),
            vec![Ok(ref_tr)],
            "{tag}: public::key_hashes"
        );
        let bounded = BoundedVerifyingKey::new(case.set, case.pk).expect(&tag);
        assert_eq!(bounded.verifying_key().tr(), &ref_tr, "{tag}: bounded tr");
        let mut scratch = KeyScratch::new(case.set);
        assert_eq!(
            scratch
                .expand(case.pk)
                .expect(&tag)
                .params()
                .parameter_set(),
            case.set,
            "{tag}: scratch expand"
        );

        // Public key decoding matches independent 10-bit SimpleBitUnpack << 13, and rejects bad length.
        let ref_t1 = ref_shifted_t1(case.set, case.pk);
        let pub_t1 = public::shifted_t1(case.set, case.pk).expect(&tag);
        assert_eq!(pub_t1, key.shifted_t1(), "{tag}: shifted_t1");
        for (poly, expected) in pub_t1.polys().iter().zip(&ref_t1) {
            assert_eq!(poly.coeffs(), expected, "{tag}: shifted_t1 vs ref");
        }
        assert!(matches!(
            public::shifted_t1(case.set, &case.pk[..case.pk.len() - 1]),
            Err(Error::InvalidLength { .. })
        ));
        let mut extended = case.pk.to_vec();
        extended.push(0);
        assert!(matches!(
            public::shifted_t1(case.set, &extended),
            Err(Error::InvalidLength { .. })
        ));
    }
    assert_eq!(per_set, [3, 3, 3]);
}

#[test]
#[cfg(feature = "signing")]
fn acvp_keygen_internal_matches_official_vectors() {
    let cases = parse_keygen(KEYGEN_BYTES);
    assert_eq!(cases.len(), 9);
    for case in &cases {
        let tag = format!(
            "{} keyGen tgId={} tcId={}",
            case.set.name(),
            case.tg_id,
            case.tc_id
        );
        let (pk, sk) = keygen_internal(case.set, &case.seed);
        assert_eq!(pk.as_slice(), case.pk, "{tag}: pk");
        assert_eq!(sk.as_slice(), case.sk, "{tag}: sk");
    }
}

// ---- crate-internal tests ----

#[test]
fn acvp_keygen_pk_decode_encode_roundtrip() {
    let cases = parse_keygen(KEYGEN_BYTES);
    assert_eq!(cases.len(), 9);
    for case in &cases {
        let p = case.set.params();
        let tag = format!(
            "{} keyGen tgId={} tcId={}",
            case.set.name(),
            case.tg_id,
            case.tc_id
        );
        let (rho, t1) = pk_decode(p, case.pk).expect(&tag);
        assert_eq!(rho.as_slice(), &case.pk[..32], "{tag}: pk rho");
        assert_eq!(rho.as_slice(), &case.sk[..32], "{tag}: sk rho");
        assert_eq!(t1.polys().len(), p.k(), "{tag}: t1 poly count");
        for poly in t1.polys() {
            assert!(
                poly.coeffs().iter().all(|&c| (0..1024).contains(&c)),
                "{tag}: t1 range"
            );
        }
        assert_eq!(
            pk_encode(p, &rho, &t1).as_slice(),
            case.pk,
            "{tag}: pk roundtrip"
        );
        assert!(matches!(
            pk_decode(p, &case.pk[..case.pk.len() - 1]),
            Err(Error::InvalidLength { .. })
        ));

        #[cfg(feature = "signing")]
        {
            assert_eq!(case.sk.len(), sk_len(p), "{tag}: sk length");
            let parts = sk_decode(p, case.sk).expect(&tag);
            assert_eq!(parts.rho, rho, "{tag}: sk_decode rho");
            let reencoded = sk_encode(
                p, &parts.rho, &parts.key, &parts.tr, &parts.s1, &parts.s2, &parts.t0,
            );
            assert_eq!(reencoded.as_slice(), case.sk, "{tag}: sk roundtrip");
        }
    }
}

#[test]
fn acvp_sigver_sig_decode_encode_roundtrip_and_hint_refusals() {
    let mut decoded_ok = 0usize;
    let mut hint_refused = 0usize;

    for case in all_sigver_cases() {
        let p = case.set.params();
        let tag = format!(
            "{} tgId={} tcId={} passes={} reason={}",
            case.set.name(),
            case.tg_id,
            case.tc_id,
            case.passes,
            case.reason
        );
        // Public key from every sigVer vector must also round-trip through pk_decode/pk_encode.
        let (rho, t1) = pk_decode(p, case.pk).expect(&tag);
        assert_eq!(
            pk_encode(p, &rho, &t1).as_slice(),
            case.pk,
            "{tag}: pk roundtrip"
        );

        if case.reason == "modified signature - hint" {
            let err = sig_decode(p, case.signature).err().expect(&tag);
            assert!(
                matches!(
                    err,
                    Error::NonCanonical("hint padding" | "hint positions not increasing")
                ),
                "{tag}: unexpected sig_decode error {err:?}"
            );
            hint_refused += 1;
        } else {
            let parts = sig_decode(p, case.signature).expect(&tag);
            assert_eq!(
                parts.c_tilde.as_slice(),
                &case.signature[..p.c_tilde_bytes()],
                "{tag}"
            );
            assert_eq!(parts.z.polys().len(), p.l(), "{tag}");
            assert_eq!(parts.h.polys().len(), p.k(), "{tag}");
            assert_eq!(
                sig_encode(p, &parts.c_tilde, &parts.z, &parts.h).as_slice(),
                case.signature,
                "{tag}: sig roundtrip"
            );
            decoded_ok += 1;
        }
    }

    assert_eq!(decoded_ok, 33);
    assert_eq!(hint_refused, 8);
}

#[test]
fn acvp_verified_decompose_use_hint_w1_encode_sample_in_ball_and_challenge_hash() {
    let mut checked = 0usize;
    for case in all_sigver_cases().filter(|case| case.passes) {
        let p = case.set.params();
        let rp = ref_params(case.set);
        let gamma2 = rp.gamma2 as i32;
        let high_parts = rp.high_bits_modulus as i32;
        let tag = format!(
            "{} tgId={} tcId={}",
            case.set.name(),
            case.tg_id,
            case.tc_id
        );

        let key = ExpandedVerifyingKey::new(case.set, case.pk).expect(&tag);
        let (mu, verified) = if case.mu.is_empty() {
            let mu = key
                .message_representative(case.message, case.context)
                .expect(&tag);
            let v = key
                .verify(case.message, case.context, case.signature)
                .expect(&tag);
            (mu, v)
        } else {
            let mu: [u8; 64] = case.mu.try_into().expect("64-byte mu");
            let v = key.verify_with_mu(&mu, case.signature).expect(&tag);
            (mu, v)
        };

        // Direct Decompose and UseHint checks on every coefficient of (w_approx, hints).
        visit_hint_coefficients(&verified, |w, h, w1| {
            assert_eq!(
                decompose_crate(case.set, w),
                ref_decompose(gamma2, w),
                "{tag}: decompose_const vs FIPS"
            );
            let uh = use_hint_crate(case.set, h, w);
            assert_eq!(uh, w1, "{tag}: use_hint_const vs w1_prime");
            assert_eq!(
                uh,
                ref_use_hint(gamma2, high_parts, h, w),
                "{tag}: use_hint_const vs FIPS"
            );
        });

        // Direct w1_encode check against independent FIPS 204 Algorithm 28 bit-packer.
        let w1_bytes = w1_encode(p, verified.w1_prime());
        assert_eq!(
            w1_bytes,
            ref_w1_encode(case.set, verified.w1_prime()),
            "{tag}: w1_encode vs ref"
        );

        // Direct challenge_hash check against verified c_tilde and independent sha3_legacy.
        let c_tilde = challenge_hash(p, &mu, &w1_bytes);
        assert_eq!(
            c_tilde.as_slice(),
            verified.c_tilde(),
            "{tag}: challenge_hash vs c_tilde"
        );
        let mut ref_ct = vec![0u8; rp.c_tilde_bytes];
        ref_shake256(&[&mu, &w1_bytes], &mut ref_ct);
        assert_eq!(c_tilde, ref_ct, "{tag}: challenge_hash vs sha3_legacy");

        // Direct sample_in_ball check against verified challenge and independent sha3_legacy.
        let c = sample_in_ball(p, verified.c_tilde());
        assert_eq!(
            &c,
            verified.challenge(),
            "{tag}: sample_in_ball vs verified"
        );
        assert_eq!(
            c.coeffs(),
            &ref_sample_in_ball(rp.tau, verified.c_tilde()),
            "{tag}: sample_in_ball vs ref"
        );

        checked += 1;
    }
    assert_eq!(checked, 15);
}

mod rejections;
