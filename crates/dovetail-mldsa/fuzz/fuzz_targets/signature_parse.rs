#![no_main]
use dovetail_mldsa::{
    bounded::BoundedVerifyingKey, hoisted::ExpandedVerifyingKey, scheme, ParameterSet,
};
use libfuzzer_sys::fuzz_target;

// Independent byte encoder for the values admitted by verification. This
// detects accepting two hint encodings for the same verified polynomial.
fn reencode(
    p: &dovetail_mldsa::Params,
    v: &dovetail_mldsa::witness::VerifiedSignature,
) -> Vec<u8> {
    let mut bytes = v.c_tilde().to_vec();
    let mut accumulator = 0u64;
    let mut bits = 0;
    for poly in v.z().polys() {
        for &z in poly.coeffs() {
            accumulator |= ((i64::from(p.gamma1()) - i64::from(z)) as u64) << bits;
            bits += p.z_bits();
            while bits >= 8 {
                bytes.push(accumulator as u8);
                accumulator >>= 8;
                bits -= 8;
            }
        }
    }
    assert_eq!(bits, 0);
    let start = bytes.len();
    bytes.resize(p.signature_bytes(), 0);
    let mut count = 0;
    for (row, poly) in v.hints().polys().iter().enumerate() {
        for (position, &hint) in poly.coeffs().iter().enumerate() {
            assert!(hint == 0 || hint == 1);
            if hint == 1 {
                bytes[start + count] = position as u8;
                count += 1;
            }
        }
        assert!(count <= p.omega() as usize);
        bytes[start + p.omega() as usize + row] = count as u8;
    }
    bytes
}

// Payload: parameter-set byte, canonical public key, then arbitrary signature.
// The fixed empty message lets committed accepting seeds reach the full predicate.
fuzz_target!(|data: &[u8]| {
    let Some((&profile, rest)) = data.split_first() else {
        return;
    };
    let set = ParameterSet::ALL[usize::from(profile) % 3];
    let p = set.params();
    if rest.len() < p.public_key_bytes() {
        return;
    }
    let (pk, sig) = rest.split_at(p.public_key_bytes());
    let Ok(key) = ExpandedVerifyingKey::new(set, pk) else {
        return;
    };
    let cold = scheme::verify(set, pk, b"", b"", sig);
    let hot = key.verify(b"", b"", sig);
    assert_eq!(cold.is_ok(), hot.is_ok());
    if let Ok(verified) = hot {
        assert_eq!(reencode(p, &verified), sig);
        for poly in verified.z().polys() {
            assert!(poly
                .coeffs()
                .iter()
                .all(|c| c.unsigned_abs() < p.gamma1() - p.beta()));
        }
        assert_eq!(verified.c_tilde(), &sig[..p.c_tilde_bytes()]);
    }
    if let Ok(bounded) = BoundedVerifyingKey::new(set, pk) {
        if bounded.prepare(b"", sig).is_ok() {
            assert!(cold.is_ok());
        }
    }
});
