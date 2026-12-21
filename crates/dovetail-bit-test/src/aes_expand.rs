//! SHAKE-rooted AES-128/CTR64LE bulk expansion.
use aes::Aes128Enc;
use ctr::cipher::{InnerIvInit, KeyInit, StreamCipher, StreamCipherSeek};
use shake::{
    digest::{ExtendableOutput, Update, XofReader},
    Shake256,
};

fn random_bytes(seed: &[u8], len: usize) -> Vec<u8> {
    let mut h = Shake256::default();
    h.update(seed);
    let mut bytes = vec![0; len];
    h.finalize_xof().read(&mut bytes);
    bytes
}

type Cipher = ctr::Ctr64LE<Aes128Enc>;

// Bytes of one piece of a one-shot expansion: a whole number of cipher
// blocks, so that every piece starts at a block of the stream.
const PIECE_BYTES: usize = 1 << 16;

/// Expand the key once per domain. Each cursor starts at the initial counter.
pub(crate) struct ExpansionKey {
    cipher: Aes128Enc,
    iv: aes::Block,
}

impl ExpansionKey {
    pub(crate) fn new(domain: &[u8]) -> Self {
        let mut framed = b"dovetail/bit-test/packed/aes128ctr-expansion/v1".to_vec();
        framed.extend_from_slice(&(domain.len() as u64).to_le_bytes());
        framed.extend_from_slice(domain);
        let material = random_bytes(&framed, 32);
        let (key, iv) = material.split_at(16);
        Self {
            cipher: Aes128Enc::new_from_slice(key).expect("16-byte AES key"),
            iv: aes::Block::try_from(iv).expect("16-byte initial counter"),
        }
    }

    /// Each cursor starts at its block's byte offset and retains any partial
    /// counter block between consecutive tiles.
    pub(crate) fn cursors(&self, blocks: usize, width: usize) -> Result<Vec<Expansion>, String> {
        (0..blocks)
            .map(|block| {
                let mut cursor = self.stream();
                cursor.seek(block * width)?;
                Ok(cursor)
            })
            .collect()
    }

    pub(crate) fn stream(&self) -> Expansion {
        Expansion(Cipher::from_core(ctr::CtrCore::inner_iv_init(
            self.cipher.clone(),
            &self.iv,
        )))
    }
}

pub(crate) struct Expansion(Cipher);
impl Expansion {
    pub(crate) fn new(domain: &[u8]) -> Self {
        ExpansionKey::new(domain).stream()
    }
    pub(crate) fn seek(&mut self, offset: usize) -> Result<(), String> {
        self.0
            .try_seek(offset as u64)
            .map_err(|_| "AES counter stream exhausted".to_string())
    }
    pub(crate) fn fill(&mut self, bytes: &mut [u8]) -> Result<(), String> {
        self.0
            .try_write_keystream(bytes)
            .map_err(|_| "AES counter stream exhausted".to_string())
    }
}
/// The first `len` bytes of a domain's stream. Every piece is filled by a
/// stream of its own that starts at the piece's offset; an expansion of at
/// least two pieces fills them on the pool when the build has one.
pub fn expand(domain: &[u8], len: usize) -> Result<Vec<u8>, String> {
    let key = ExpansionKey::new(domain);
    let mut bytes = vec![0; len];
    let fill_piece = |(piece, part): (usize, &mut [u8])| -> Result<(), String> {
        let mut stream = key.stream();
        stream.seek(piece * PIECE_BYTES)?;
        stream.fill(part)
    };
    #[cfg(feature = "parallel")]
    {
        if len >= 2 * PIECE_BYTES {
            use rayon::prelude::*;
            bytes
                .par_chunks_mut(PIECE_BYTES)
                .enumerate()
                .try_for_each(fill_piece)?;
            return Ok(bytes);
        }
    }
    bytes
        .chunks_mut(PIECE_BYTES)
        .enumerate()
        .try_for_each(fill_piece)?;
    Ok(bytes)
}
/// Report the hardware family selected by `RustCrypto` on supported hosts.
#[allow(unexpected_cfgs)]
#[must_use]
pub fn backend() -> &'static str {
    if cfg!(aes_backend = "soft") {
        return "rustcrypto-aes-software-forced";
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if std::arch::is_aarch64_feature_detected!("aes") {
        return "rustcrypto-aes-armv8";
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if std::arch::is_x86_feature_detected!("aes") && std::arch::is_x86_feature_detected!("sse2") {
        return "rustcrypto-aes-ni";
    }
    "rustcrypto-aes-software"
}
#[cfg(test)]
mod tests {
    use super::*;
    use aes::{
        cipher::{BlockCipherEncrypt, KeyIvInit},
        Aes128,
    };
    #[allow(unused_imports)]
    use jolt_field::Ring as _;

    fn expand_key(key: &[u8; 16], iv: &[u8; 16], len: usize) -> Result<Vec<u8>, String> {
        let mut bytes = vec![0; len];
        Cipher::new(key.into(), iv.into())
            .try_apply_keystream(&mut bytes)
            .map_err(|_| "AES counter stream exhausted".to_string())?;
        Ok(bytes)
    }

    #[test]
    fn known_aes_block_and_ctr_partial_blocks() {
        assert_eq!(
            expand_key(&[0; 16], &[0; 16], 16).unwrap(),
            [
                0x66, 0xe9, 0x4b, 0xd4, 0xef, 0x8a, 0x2c, 0x3b, 0x88, 0x4c, 0xfa, 0x59, 0xca, 0x34,
                0x2b, 0x2e
            ]
        );
        let key = [0x42; 16];
        let cipher = Aes128::new((&key).into());
        for length in [0usize, 1, 15, 16, 17, 255, 256, 513] {
            let mut iv = [0x24; 16];
            iv[..8].copy_from_slice(&(u64::MAX - 1).to_le_bytes());
            let mut expected = Vec::new();
            for block in 0..length.div_ceil(16) {
                let mut counter = iv;
                counter[..8]
                    .copy_from_slice(&(u64::MAX - 1).wrapping_add(block as u64).to_le_bytes());
                let mut encrypted = aes::Block::from(counter);
                cipher.encrypt_block(&mut encrypted);
                expected.extend_from_slice(&encrypted);
            }
            expected.truncate(length);
            assert_eq!(expand_key(&key, &iv, length).unwrap(), expected);
        }
    }
    #[test]
    fn arbitrary_seek_preserves_the_original_stream() {
        let expected = expand(b"seek exactness", 20000).unwrap();
        let mut stream = Expansion::new(b"seek exactness");
        for offset in [8193, 1, 4095, 0, 17, 4097, 16383, 15, 16] {
            for len in [1, 15, 16, 17, 135, 136, 4097] {
                if offset + len > expected.len() {
                    continue;
                }
                let mut actual = vec![0xa5; len];
                stream.seek(offset).unwrap();
                stream.fill(&mut actual).unwrap();
                assert_eq!(actual, expected[offset..offset + len]);
            }
        }
    }
    // Lengths below one piece, at the ends of a piece and of two, off them by
    // less than a cipher block and by a whole block, and of several pieces
    // with a last piece that ends inside a block.
    #[test]
    fn expansion_in_pieces_is_the_one_stream() {
        for len in [
            0,
            1,
            17,
            PIECE_BYTES - 1,
            PIECE_BYTES,
            PIECE_BYTES + 1,
            2 * PIECE_BYTES - 16,
            2 * PIECE_BYTES - 1,
            2 * PIECE_BYTES,
            2 * PIECE_BYTES + 1,
            2 * PIECE_BYTES + 16,
            5 * PIECE_BYTES + 4097,
        ] {
            let mut expected = vec![0xa5; len];
            Expansion::new(b"pieces of one stream")
                .fill(&mut expected)
                .unwrap();
            assert_eq!(expand(b"pieces of one stream", len).unwrap(), expected);
        }
    }
    #[test]
    fn domain_separation_and_prefix_stability() {
        assert_eq!(
            expand(b"first", 100).unwrap(),
            expand(b"first", 101).unwrap()[..100]
        );
        assert_ne!(
            expand(b"first", 100).unwrap(),
            expand(b"second", 100).unwrap()
        );
    }
}
