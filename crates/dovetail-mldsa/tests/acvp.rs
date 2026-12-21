//! NIST ACVP known-answer tests (FIPS 204 revision), distilled from
//! the official `internalProjection.json` files (see `tests/acvp/`).
//!
//! Coverage: fixed keyGen and pure/internal sigGen expected bytes (signing
//! feature), and pure/internal/supplied-mu sigVer verdicts for all three sets.
//! Unsupported modes remain in the immutable source fixtures only.
#![deny(clippy::undocumented_unsafe_blocks)]
// Use the names and signed coefficient representation from the ML-DSA arithmetic.
#![allow(clippy::module_name_repetitions, clippy::similar_names)]
#![allow(clippy::cast_possible_wrap)]

use dovetail_mldsa::hoisted::ExpandedVerifyingKey;
use dovetail_mldsa::scheme::verify;
#[cfg(feature = "signing")]
use dovetail_mldsa::scheme::{keygen_internal, sign, sign_internal};
use dovetail_mldsa::ParameterSet;

// ---- tiny fixture format: `key = value` lines, blank-line records ----

type Record = std::collections::HashMap<String, String>;

fn parse_kat(text: &str) -> Vec<Record> {
    let mut records = Vec::new();
    let mut cur = Record::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            if !cur.is_empty() {
                records.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once(" = ") {
            cur.insert(k.to_string(), v.to_string());
        } else if let Some(k) = line.strip_suffix(" =") {
            cur.insert(k.to_string(), String::new());
        } else {
            panic!("malformed kat line: {line}");
        }
    }
    if !cur.is_empty() {
        records.push(cur);
    }
    records
}

fn hex(s: &str) -> Vec<u8> {
    assert!(s.len().is_multiple_of(2), "odd hex length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn set(rec: &Record) -> ParameterSet {
    match rec["set"].as_str() {
        "ML-DSA-44" => ParameterSet::MlDsa44,
        "ML-DSA-65" => ParameterSet::MlDsa65,
        "ML-DSA-87" => ParameterSet::MlDsa87,
        other => panic!("unknown set {other}"),
    }
}

#[test]
#[cfg(feature = "signing")]
fn acvp_keygen() {
    let recs = parse_kat(include_str!("acvp/keygen.kat"));
    assert!(recs.len() >= 9);
    for rec in &recs {
        let set = set(rec);
        let seed: [u8; 32] = hex(&rec["seed"]).try_into().unwrap();
        let (pk, sk) = keygen_internal(set, &seed);
        assert_eq!(
            pk,
            hex(&rec["pk"]),
            "pk tcId={} {}",
            rec["tcId"],
            rec["set"]
        );
        assert_eq!(
            sk.as_slice(),
            hex(&rec["sk"]).as_slice(),
            "sk tcId={} {}",
            rec["tcId"],
            rec["set"]
        );
    }
}

#[test]
#[cfg(feature = "signing")]
fn acvp_siggen() {
    let recs = parse_kat(include_str!("acvp/siggen.kat"));
    assert!(recs.len() >= 24);
    for rec in &recs {
        let set = set(rec);
        let sk = hex(&rec["sk"]);
        let rnd: [u8; 32] = match rec.get("rnd") {
            Some(r) => hex(r).try_into().unwrap(),
            None => [0u8; 32],
        };
        let want = hex(&rec["signature"]);
        let tag = format!("tcId={} {}", rec["tcId"], rec["set"]);

        let got = match (rec["interface"].as_str(), rec.get("mu")) {
            ("internal", Some(_)) => continue, // external-mu signing is unsupported
            ("internal", None) => {
                let msg = hex(&rec["message"]);
                sign_internal(set, &sk, &[&msg], &rnd).unwrap()
            }
            ("external", _) => {
                let msg = hex(&rec["message"]);
                let ctx = hex(rec.get("context").map_or("", String::as_str));
                match rec["prehash"].as_str() {
                    "pure" => sign(set, &sk, &msg, &ctx, &rnd).unwrap(),
                    "preHash" => continue, // outside the supported pure mode
                    other => panic!("prehash mode {other}"),
                }
            }
            (other, _) => panic!("interface {other}"),
        };
        assert_eq!(got, want, "{tag}");
    }
}

#[test]
fn acvp_sigver() {
    let recs = parse_kat(include_str!("acvp/sigver.kat"));
    assert!(recs.len() >= 40);
    for rec in &recs {
        let set = set(rec);
        let pk = hex(&rec["pk"]);
        let sig = hex(&rec["signature"]);
        let expect_ok = rec["passes"] == "true";
        let tag = format!(
            "tcId={} {} reason={}",
            rec["tcId"], rec["set"], rec["reason"]
        );

        let outcome = match (rec["interface"].as_str(), rec.get("mu")) {
            ("internal", Some(mu)) => {
                let mu: [u8; 64] = hex(mu).try_into().unwrap();
                ExpandedVerifyingKey::new(set, &pk)
                    .unwrap()
                    .verify_with_mu(&mu, &sig)
                    .map(|_| ())
            }
            ("internal", None) => {
                let msg = hex(&rec["message"]);
                ExpandedVerifyingKey::new(set, &pk)
                    .unwrap()
                    .verify_with_mu(&digest64(&[&digest64(&[&pk]), &msg]), &sig)
                    .map(|_| ())
            }
            ("external", _) => {
                let msg = hex(&rec["message"]);
                let ctx = hex(rec.get("context").map_or("", String::as_str));
                match rec["prehash"].as_str() {
                    "pure" => verify(set, &pk, &msg, &ctx, &sig).map(|_| ()),
                    "preHash" => continue, // outside the supported pure mode
                    other => panic!("prehash mode {other}"),
                }
            }
            (other, _) => panic!("interface {other}"),
        };
        assert_eq!(outcome.is_ok(), expect_ok, "{tag}");
    }
}

// Independent SHAKE oracle for the internal sigVer message representative.
fn digest64(parts: &[&[u8]]) -> [u8; 64] {
    use sha3_legacy::digest::{ExtendableOutput, Update, XofReader};
    let mut hash = sha3_legacy::Shake256::default();
    for part in parts {
        hash.update(part);
    }
    let mut result = [0; 64];
    hash.finalize_xof().read(&mut result);
    result
}
