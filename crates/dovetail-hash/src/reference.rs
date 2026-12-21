//! Reference data and independent checks for the hash relation.

use crate::layout::SourceLayout;
use dovetail_keccak_gkr::chain::reference::permute;
use dovetail_mldsa::params::{ParameterSet, RING_DEGREE};

pub(crate) const RATE_BYTES: usize = 136;

/// Exercise the actual descriptor for each set.
pub(crate) fn layout_for_set(set: ParameterSet) -> SourceLayout {
    match set {
        ParameterSet::MlDsa44 => crate::mldsa44::layout::SELECTED,
        ParameterSet::MlDsa65 => crate::mldsa65::layout::SELECTED,
        ParameterSet::MlDsa87 => crate::mldsa87::layout::SELECTED,
    }
}

pub(crate) fn layout_for(set: ParameterSet, sampler_blocks: usize) -> SourceLayout {
    let p = set.params();
    SourceLayout::new(
        p.k(),
        RING_DEGREE,
        usize::try_from(p.w1_bits()).unwrap(),
        sampler_blocks,
        p.c_tilde_bytes(),
    )
}

pub(crate) fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub(crate) fn pad_shake256(message: &[u8]) -> Vec<u8> {
    let blocks = message.len() / RATE_BYTES + 1;
    let mut padded = Vec::with_capacity(blocks * RATE_BYTES);
    padded.extend_from_slice(message);
    padded.push(0x1f);
    padded.resize(blocks * RATE_BYTES, 0);
    *padded.last_mut().unwrap() ^= 0x80;
    padded
}

/// SHAKE-256 by the byte sponge of FIPS 202, for outputs of at most one rate block.
pub(crate) fn shake256(message: &[u8], len: usize) -> Vec<u8> {
    assert!(len <= RATE_BYTES);
    let mut state = [0u64; 25];
    let mut offset = 0;
    for &byte in message {
        state[offset / 8] ^= u64::from(byte) << (8 * (offset % 8));
        offset += 1;
        if offset == RATE_BYTES {
            state = permute(&state);
            offset = 0;
        }
    }
    state[offset / 8] ^= 0x1f << (8 * (offset % 8));
    state[(RATE_BYTES - 1) / 8] ^= 0x80 << 56;
    state = permute(&state);
    state
        .iter()
        .flat_map(|lane| lane.to_le_bytes())
        .take(len)
        .collect()
}

#[test]
fn shake256_of_the_empty_message() {
    assert_eq!(
        shake256(&[], 8),
        [0x46, 0xb9, 0xdd, 0x2b, 0x0b, 0xa8, 0x8d, 0x13]
    );
}
