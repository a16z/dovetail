//! Independent SP 800-185 reference for the v1 statement fixtures.
use sha3_legacy::{
    digest::{ExtendableOutput, Update, XofReader},
    CShake256, CShake256Core, Shake256,
};

pub(crate) fn shake64(input: &[u8]) -> [u8; 64] {
    let mut hash = Shake256::default();
    hash.update(input);
    let mut result = [0; 64];
    hash.finalize_xof().read(&mut result);
    result
}

pub(crate) fn digest(encoded: &[u8], key_bytes: usize, custom: &[u8]) -> [u8; 32] {
    // Parse the fixture bytes directly. Preserve the header and each
    // length-prefixed message, replacing only the key with its SHAKE256 hash.
    let (header, mut records) = encoded.split_at(28);
    let count = u32::from_le_bytes(header[24..].try_into().unwrap());
    let mut input = header.to_vec();
    for _ in 0..count {
        let (key, rest) = records.split_at(key_bytes);
        input.extend_from_slice(&shake64(key));
        let len = u32::from_le_bytes(rest[..4].try_into().unwrap());
        let (message, next) = rest.split_at(4 + usize::try_from(len).unwrap());
        input.extend_from_slice(message);
        records = next;
    }
    assert_eq!(records, b"");

    let mut root = CShake256::from_core(CShake256Core::new_with_function_name(
        b"ParallelHash",
        custom,
    ));
    root.update(&[2, 0x20, 0]); // left_encode(8192)
    let blocks = input.chunks(8192);
    // The header ensures a positive block count. Encode it as the shortest
    // big-endian integer followed by its byte length.
    let count = blocks.len().to_be_bytes();
    for block in blocks {
        root.update(&shake64(block));
    }
    let first = count.iter().position(|&x| x != 0).unwrap();
    root.update(&count[first..]);
    root.update(&[u8::try_from(count.len() - first).unwrap()]);
    root.update(&[1, 0, 2]); // right_encode(256)
    let mut digest = [0; 32];
    root.finalize_xof().read(&mut digest);
    digest
}
