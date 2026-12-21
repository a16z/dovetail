use super::*;

/// The two wide parameter sets use a second sampler block.
pub(super) const WIDE: bool = !matches!(P::SET, ParameterSet::MlDsa44);

/// Key pair `k` of the suite, of the selected set. Its first seed is the seed
/// the suite has always used for ML-DSA-44; a later seed is taken only when
/// the key of an earlier one is not admitted.
pub(super) fn real_key_pair(k: usize) -> (Vec<u8>, Vec<u8>) {
    admitted_key_pair(P::SET, |attempt| {
        let mut seed = [0_u8; 32];
        seed[..8].copy_from_slice(&(k as u64 + 701).to_le_bytes());
        seed[8..12].copy_from_slice(&attempt.to_le_bytes());
        seed
    })
}

/// A signature of the selected set under key pair `pair`, with the signing
/// randomness that starts with `tag`. Its first randomness is the one the
/// suite has always used for ML-DSA-44.
pub(super) fn real_signature(pair: &(Vec<u8>, Vec<u8>), message: &[u8], tag: u64) -> Vec<u8> {
    admitted_signature(P::SET, &pair.0, &pair.1, message, |attempt| {
        let mut rnd = [0_u8; 32];
        rnd[..8].copy_from_slice(&tag.to_le_bytes());
        rnd[8..12].copy_from_slice(&attempt.to_le_bytes());
        rnd
    })
}

/// Real signed rows of the selected set: record `idx` is signed under key
/// pair `idx % distinct_keys`.
pub(super) fn generate_real_batch(
    records: usize,
    distinct_keys: usize,
) -> (Statement, Vec<Vec<u8>>) {
    let pairs: Vec<(Vec<u8>, Vec<u8>)> = (0..distinct_keys).map(real_key_pair).collect();
    let build_one = |idx: usize| -> (PublicRecord, Vec<u8>) {
        let key_idx = idx % distinct_keys;
        let msg = format!("protocol-test/{records}/{idx}").into_bytes();
        let sig = real_signature(&pairs[key_idx], &msg, idx as u64 + 13);
        let rec = PublicRecord::new(&pairs[key_idx].0, &msg).expect("public record");
        (rec, sig)
    };
    #[cfg(feature = "parallel")]
    let (public_records, signatures): (Vec<_>, Vec<_>) = {
        use rayon::prelude::*;
        (0..records).into_par_iter().map(build_one).unzip()
    };
    #[cfg(not(feature = "parallel"))]
    let (public_records, signatures): (Vec<_>, Vec<_>) = (0..records).map(build_one).unzip();
    let statement = Statement::new(public_records).expect("statement");
    (statement, signatures)
}

pub(super) fn sig_slices(sigs: &[Vec<u8>]) -> Vec<&[u8]> {
    sigs.iter().map(Vec::as_slice).collect()
}

/// Offsets in a Dovetail v1 envelope: the 32-byte `ParallelHash256` statement digest, the
/// manifest digest and the body magic behind the 96 fixed bytes.
pub(super) const ROOT_AT: std::ops::Range<usize> = 28..60;
pub(super) const MANIFEST_AT: std::ops::Range<usize> = 60..92;
pub(super) const BODY_MAGIC_AT: std::ops::Range<usize> = 96..104;
/// Repair the length in a wider envelope to reach the binding check.
pub(super) fn with_the_body_length_read_here_mended(stored: &[u8]) -> Vec<u8> {
    let mut bytes = stored.to_vec();
    let rest = u32::try_from(bytes.len() - BODY_MAGIC_AT.start).expect("length of a test proof");
    bytes[MANIFEST_AT.end..BODY_MAGIC_AT.start].copy_from_slice(&rest.to_le_bytes());
    bytes
}

/// Flip one byte at `native_offset` inside the native stream of an encoded protocol envelope.
#[cfg(any(feature = "parallel-verifier", feature = "test-hooks"))]
pub(super) fn flip_native_stream_byte(
    proof: &[u8],
    records: usize,
    native_offset: usize,
) -> Vec<u8> {
    let env = ProofEnvelope::decode_for::<P>(proof).expect("valid control envelope");
    let stmt = env.statement;
    let manifest = env.manifest;
    let body = env
        .bind_and_decode_body_for::<P>(records, &stmt, &manifest)
        .expect("valid control body");
    let mut native = body.native.to_vec();
    native[native_offset] ^= 0x01;
    ProofEnvelope::encode_for::<P>(records, &stmt, &manifest, &body.hash, &native)
        .expect("re-encode forged envelope")
}
