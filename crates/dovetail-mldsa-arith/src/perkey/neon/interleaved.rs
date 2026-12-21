use super::{
    consume_and_dot_lane_interleaved_neon, consume_and_dot_pair_interleaved_neon,
    consume_interleaved_lane_to_poly_neon, dot_poly_planes, dot_poly_planes_from,
    dot_t1_half_row_neon, dot_t1_packed, dot_t1_packed_scalar_unpack, entry_suffix,
    refill_fused_t1_pair, rho_to_words, MatrixStreams, SharedVectors, STREAM_TILE,
};
use crate::extension::{Ext6, DEGREE};
use dovetail_keccak::{InterleavedStatePair, Sha3Token};
use dovetail_mldsa::bounded::{MATRIX_BLOCKS_PER_ENTRY, MAX_MATRIX_ENTRIES};
use dovetail_mldsa::params::{Params, RING_DEGREE};
use dovetail_mldsa::primitives::pk_split;
use dovetail_mldsa::primitives::Coefficients;
use dovetail_mldsa::{Error, Result};

/// Stream two keys' `SHAKE128` streams for one shared matrix entry `planes`
/// using the lane-interleaved permutation with sparse round-0 absorb.
#[cfg(target_endian = "little")]
#[inline]
fn stream_pair_same_entry_interleaved(
    token: impl MatrixStreams,
    states: &mut InterleavedStatePair,
    seeds: [&[u64; 4]; 2],
    suffix: u64,
    planes: &[[u32; RING_DEGREE]; DEGREE],
    sums0: &mut [u64; DEGREE],
    sums1: &mut [u64; DEGREE],
) -> Result<[usize; 2]> {
    let mut filled = [0_usize; 2];
    token.first_pair(states, seeds, [suffix; 2]);
    let rate_pair: &[u64; 42] = states.0[..42]
        .try_into()
        .expect("42 interleaved rate words");
    consume_and_dot_pair_interleaved_neon(rate_pair, planes, sums0, sums1, &mut filled);
    for _ in 1..MATRIX_BLOCKS_PER_ENTRY {
        token.next_pair(states);
        let rate_pair: &[u64; 42] = states.0[..42]
            .try_into()
            .expect("42 interleaved rate words");
        consume_and_dot_pair_interleaved_neon(rate_pair, planes, sums0, sums1, &mut filled);
    }
    let mut blocks = [MATRIX_BLOCKS_PER_ENTRY; 2];
    if filled[0] < RING_DEGREE || filled[1] < RING_DEGREE {
        token.next_pair(states);
        let rate_pair: &[u64; 42] = states.0[..42]
            .try_into()
            .expect("42 interleaved rate words");
        if filled[0] < RING_DEGREE {
            blocks[0] = MATRIX_BLOCKS_PER_ENTRY + 1;
            filled[0] =
                consume_and_dot_lane_interleaved_neon::<0>(rate_pair, planes, sums0, filled[0]);
            if filled[0] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
        if filled[1] < RING_DEGREE {
            blocks[1] = MATRIX_BLOCKS_PER_ENTRY + 1;
            filled[1] =
                consume_and_dot_lane_interleaved_neon::<1>(rate_pair, planes, sums1, filled[1]);
            if filled[1] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
    }
    Ok(blocks)
}

/// Stream one key's `k * l` matrix two entries at a time using the
/// lane-interleaved permutation with sparse round-0 absorb.
#[cfg(target_endian = "little")]
#[inline]
fn stream_single_key_interleaved(
    token: impl MatrixStreams,
    shared: &SharedVectors,
    params: &Params,
    seed: &[u64; 4],
) -> Result<[u64; DEGREE]> {
    let cells = params.k() * params.l();
    assert!(
        cells.is_multiple_of(2),
        "ML-DSA matrix entry count must be even"
    );
    let mut sums = [0_u64; DEGREE];
    let mut had_sixth = false;
    let mut states = InterleavedStatePair([0_u64; 50]);

    for pair in 0..(cells / 2) {
        let entry0 = 2 * pair;
        let entry1 = entry0 + 1;
        let planes0 = shared.phi_entry(entry0);
        let planes1 = shared.phi_entry(entry1);
        let s0 = entry_suffix(entry0 / params.l(), entry0 % params.l());
        let s1 = entry_suffix(entry1 / params.l(), entry1 % params.l());

        let mut filled = [0_usize; 2];
        token.first_pair(&mut states, [seed; 2], [s0, s1]);
        let rate_pair: &[u64; 42] = states.0[..42]
            .try_into()
            .expect("42 interleaved rate words");
        filled[0] =
            consume_and_dot_lane_interleaved_neon::<0>(rate_pair, planes0, &mut sums, filled[0]);
        filled[1] =
            consume_and_dot_lane_interleaved_neon::<1>(rate_pair, planes1, &mut sums, filled[1]);

        for _ in 1..MATRIX_BLOCKS_PER_ENTRY {
            token.next_pair(&mut states);
            let rate_pair: &[u64; 42] = states.0[..42]
                .try_into()
                .expect("42 interleaved rate words");
            filled[0] = consume_and_dot_lane_interleaved_neon::<0>(
                rate_pair, planes0, &mut sums, filled[0],
            );
            filled[1] = consume_and_dot_lane_interleaved_neon::<1>(
                rate_pair, planes1, &mut sums, filled[1],
            );
        }
        if filled[0] < RING_DEGREE || filled[1] < RING_DEGREE {
            token.next_pair(&mut states);
            let rate_pair: &[u64; 42] = states.0[..42]
                .try_into()
                .expect("42 interleaved rate words");
            if filled[0] < RING_DEGREE {
                if had_sixth {
                    return Err(Error::MatrixCapacity);
                }
                had_sixth = true;
                filled[0] = consume_and_dot_lane_interleaved_neon::<0>(
                    rate_pair, planes0, &mut sums, filled[0],
                );
                if filled[0] < RING_DEGREE {
                    return Err(Error::MatrixCapacity);
                }
            }
            if filled[1] < RING_DEGREE {
                if had_sixth {
                    return Err(Error::MatrixCapacity);
                }
                had_sixth = true;
                filled[1] = consume_and_dot_lane_interleaved_neon::<1>(
                    rate_pair, planes1, &mut sums, filled[1],
                );
                if filled[1] < RING_DEGREE {
                    return Err(Error::MatrixCapacity);
                }
            }
        }
    }

    Ok(sums)
}

/// Streamed lane-interleaved paired-`SHA3` per-key batch pass (default `AArch64`
/// production path): pairs two keys on the same matrix entry with sparse
/// round-0 absorb, zero entry/exit lane transposes, and aligned `vtrn` decoding
/// free of store-to-load forwarding hazards.
#[cfg(target_endian = "little")]
pub(in crate::perkey) fn eval_keys_batch_paired_sha3(
    token: impl MatrixStreams,
    shared: &SharedVectors,
    params: &Params,
    pks: &[&[u8]],
    out: &mut [[Ext6; 2]],
) -> Result<()> {
    assert_eq!(pks.len(), out.len(), "output length matches key count");
    let cells = params.k() * params.l();
    let cols = params.l();
    let mut seeds = [[0_u64; 4]; STREAM_TILE];
    let mut states = InterleavedStatePair([0_u64; 50]);

    for (pk_chunk, out_chunk) in pks.chunks(STREAM_TILE).zip(out.chunks_mut(STREAM_TILE)) {
        let count = pk_chunk.len();
        for (idx, &pk) in pk_chunk.iter().enumerate() {
            let (rho, _) = pk_split(params, pk)?;
            seeds[idx] = rho_to_words(&rho);
        }

        let mut sums = [[0_u64; DEGREE]; STREAM_TILE];
        let mut had_sixth = [false; STREAM_TILE];
        let pairs = count / 2;

        if pairs > 0 {
            for entry in 0..cells {
                let (row, col) = (entry / cols, entry % cols);
                let suffix = entry_suffix(row, col);
                let planes = shared.phi_entry(entry);
                for pair in 0..pairs {
                    let k0 = 2 * pair;
                    let k1 = k0 + 1;
                    let (left, right) = sums.split_at_mut(k1);
                    let [b0, b1] = stream_pair_same_entry_interleaved(
                        token,
                        &mut states,
                        [&seeds[k0], &seeds[k1]],
                        suffix,
                        planes,
                        &mut left[k0],
                        &mut right[0],
                    )?;
                    if b0 == MATRIX_BLOCKS_PER_ENTRY + 1 {
                        if had_sixth[k0] {
                            return Err(Error::MatrixCapacity);
                        }
                        had_sixth[k0] = true;
                    }
                    if b1 == MATRIX_BLOCKS_PER_ENTRY + 1 {
                        if had_sixth[k1] {
                            return Err(Error::MatrixCapacity);
                        }
                        had_sixth[k1] = true;
                    }
                }
            }
        }

        if !count.is_multiple_of(2) {
            let last = count - 1;
            sums[last] = stream_single_key_interleaved(token, shared, params, &seeds[last])?;
        }

        for (idx, (&pk, dst)) in pk_chunk.iter().zip(out_chunk.iter_mut()).enumerate() {
            let d_z = Ext6::reduced(sums[idx]);
            let d_c = shared.dot_t1_packed(&pk[32..]);
            *dst = [d_z, d_c];
        }
    }
    Ok(())
}

/// Fill two entries and return their actual block counts. Only short lanes
/// consume the next output from the state saved by the fused assembly.
#[cfg(target_endian = "little")]
#[inline]
fn expand_fused_pair(
    streams: impl MatrixStreams,
    seeds: [&[u64; 4]; 2],
    suffixes: [u64; 2],
    [poly0, poly1]: [&mut Coefficients; 2],
    overflow: &mut InterleavedStatePair,
) -> Result<[usize; 2]> {
    let mut filled = streams.first_five(seeds, suffixes, [poly0, poly1], overflow);
    let mut b0 = MATRIX_BLOCKS_PER_ENTRY;
    let mut b1 = MATRIX_BLOCKS_PER_ENTRY;
    if filled[0] < RING_DEGREE || filled[1] < RING_DEGREE {
        streams.next_pair(overflow);
        let rate_pair: &[u64; 42] = overflow.0[..42]
            .try_into()
            .expect("42 interleaved rate words");
        if filled[0] < RING_DEGREE {
            b0 += 1;
            filled[0] = consume_interleaved_lane_to_poly_neon::<0>(rate_pair, poly0, filled[0]);
            if filled[0] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
        if filled[1] < RING_DEGREE {
            b1 += 1;
            filled[1] = consume_interleaved_lane_to_poly_neon::<1>(rate_pair, poly1, filled[1]);
            if filled[1] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
    }
    Ok([b0, b1])
}

/// Fill two entries while interleaving the scalar 64-bit dot of the first 476
/// coefficients of `prev_polys` against `prev_weights` into `prev_sums`. Only
/// short lanes consume block 6 from the exported fifth-block state.
#[cfg(target_endian = "little")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn expand_fused_pair_and_dot_prev(
    streams: impl MatrixStreams,
    seeds: [&[u64; 4]; 2],
    suffixes: [u64; 2],
    [poly0, poly1]: [&mut Coefficients; 2],
    overflow: &mut InterleavedStatePair,
    prev_polys: &[Coefficients; 2],
    prev_weights: &[[[u32; DEGREE]; RING_DEGREE]; 2],
    prev_sums: &mut [u64; DEGREE],
) -> Result<[usize; 2]> {
    let mut filled = streams.first_five_and_dot_prev(
        seeds,
        suffixes,
        [poly0, poly1],
        overflow,
        prev_polys,
        prev_weights,
        prev_sums,
    );
    let mut b0 = MATRIX_BLOCKS_PER_ENTRY;
    let mut b1 = MATRIX_BLOCKS_PER_ENTRY;
    if filled[0] < RING_DEGREE || filled[1] < RING_DEGREE {
        streams.next_pair(overflow);
        let rate_pair: &[u64; 42] = overflow.0[..42]
            .try_into()
            .expect("42 interleaved rate words");
        if filled[0] < RING_DEGREE {
            b0 += 1;
            filled[0] = consume_interleaved_lane_to_poly_neon::<0>(rate_pair, poly0, filled[0]);
            if filled[0] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
        if filled[1] < RING_DEGREE {
            b1 += 1;
            filled[1] = consume_interleaved_lane_to_poly_neon::<1>(rate_pair, poly1, filled[1]);
            if filled[1] < RING_DEGREE {
                return Err(Error::MatrixCapacity);
            }
        }
    }
    Ok([b0, b1])
}

/// Fill two entries while interleaving the full scalar 64-bit dot of all 512
/// coefficients of `prev_polys` and one 128-coefficient half-row of packed `t1`.
/// Only short lanes consume block 6 from the exported fifth-block state.
#[cfg(target_endian = "little")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn expand_fused_pair_and_dot_prev_and_t1(
    streams: impl MatrixStreams,
    seeds: [&[u64; 4]; 2],
    suffixes: [u64; 2],
    [poly0, poly1]: [&mut Coefficients; 2],
    overflow: &mut InterleavedStatePair,
    prev_polys: &[Coefficients; 2],
    prev_weights: &[[[u32; DEGREE]; RING_DEGREE]; 2],
    prev_sums: &mut [u64; DEGREE],
    t1_packed: &[u8; 160],
    t1_weights: &[[u32; DEGREE]; RING_DEGREE / 2],
    t1_sums: &mut [u64; DEGREE],
) -> Result<[usize; 2]> {
    let filled = streams.first_five_and_dot_prev_and_t1(
        seeds,
        suffixes,
        [poly0, poly1],
        overflow,
        prev_polys,
        prev_weights,
        prev_sums,
        t1_packed,
        t1_weights,
        t1_sums,
    );
    refill_fused_t1_pair(streams, [poly0, poly1], overflow, filled)
}

/// Stage two adjacent entries of one key, then reuse their two weight planes
/// across the tile. Commit outputs only after every key in the tile succeeds.
#[cfg(target_endian = "little")]
pub(super) fn eval_keys_batch_fused<const VEC_T1: bool>(
    streams: impl MatrixStreams,
    shared: &SharedVectors,
    pks: &[&[u8]],
    out: &mut [[Ext6; 2]],
) -> Result<()> {
    assert_eq!(pks.len(), out.len(), "output length matches key count");
    let params = shared.params;
    let cells = params.k() * params.l();
    assert!(
        cells.is_multiple_of(2) && cells <= MAX_MATRIX_ENTRIES,
        "matrix entry count must be even and within MAX_MATRIX_ENTRIES"
    );
    let mut polys = [[0_i32; RING_DEGREE]; 2];
    let mut overflow = InterleavedStatePair([0; 50]);
    for (keys, outputs) in pks.chunks(STREAM_TILE).zip(out.chunks_mut(STREAM_TILE)) {
        let mut seeds = [[0; 4]; STREAM_TILE];
        for (seed, &pk) in seeds.iter_mut().zip(keys) {
            let (rho, _) = pk_split(params, pk)?;
            *seed = rho_to_words(&rho);
        }
        let mut sums = [[0_u64; DEGREE]; STREAM_TILE];
        let mut had_sixth = [false; STREAM_TILE];
        for entry in (0..cells).step_by(2) {
            let suffixes = [entry, entry + 1].map(|e| entry_suffix(e / params.l(), e % params.l()));
            let planes = [shared.phi_entry(entry), shared.phi_entry(entry + 1)];
            for (key, seed) in seeds[..keys.len()].iter().enumerate() {
                let counts = expand_fused_pair(
                    streams,
                    [seed; 2],
                    suffixes,
                    polys.each_mut(),
                    &mut overflow,
                )?;
                for (lane, count) in counts.into_iter().enumerate() {
                    if count > MATRIX_BLOCKS_PER_ENTRY {
                        if had_sixth[key] {
                            return Err(Error::MatrixCapacity);
                        }
                        had_sixth[key] = true;
                    }
                    dot_poly_planes(&polys[lane], planes[lane], &mut sums[key]);
                }
            }
        }
        for ((dst, &pk), sum) in outputs.iter_mut().zip(keys).zip(sums) {
            let d_c = if VEC_T1 {
                dot_t1_packed(&pk[32..], &shared.psi)
            } else {
                dot_t1_packed_scalar_unpack(&pk[32..], &shared.psi)
            };
            *dst = [Ext6::reduced(sum), d_c];
        }
    }
    Ok(())
}

/// Double-buffer matrix pairs. The first pair uses NEON for the first
/// packed half-row. While half-rows remain, each subsequent pair dots the
/// previous pair and its own half-row during expansion. Extra pairs on
/// ML-DSA-65 and ML-DSA-87 retain the 476-slot kernel and NEON tail.
/// The final matrix pair of each tile drains in NEON.
#[cfg(target_endian = "little")]
#[allow(clippy::too_many_lines)]
pub(super) fn eval_keys_batch_fused_pipelined(
    streams: impl MatrixStreams,
    shared: &SharedVectors,
    pks: &[&[u8]],
    out: &mut [[Ext6; 2]],
) -> Result<()> {
    assert_eq!(pks.len(), out.len(), "output length matches key count");
    let params = shared.params;
    let cells = params.k() * params.l();
    let t1_halves = 2 * params.k();
    assert!(
        cells.is_multiple_of(2) && cells <= MAX_MATRIX_ENTRIES && t1_halves <= cells / 2,
        "matrix entry count must be even, within MAX_MATRIX_ENTRIES, and cover all t1 half-rows"
    );
    let mut polys_buf = [[[0_i32; RING_DEGREE]; 2]; 2];
    let mut overflow = InterleavedStatePair([0; 50]);
    for (keys, outputs) in pks.chunks(STREAM_TILE).zip(out.chunks_mut(STREAM_TILE)) {
        let mut seeds = [[0; 4]; STREAM_TILE];
        for (seed, &pk) in seeds.iter_mut().zip(keys) {
            let (rho, _) = pk_split(params, pk)?;
            *seed = rho_to_words(&rho);
        }
        let mut sums_z = [[0_u64; DEGREE]; STREAM_TILE];
        let mut sums_c = [[0_u64; DEGREE]; STREAM_TILE];
        let mut had_sixth = [false; STREAM_TILE];
        let mut pending: Option<(usize, usize, usize)> = None;
        let mut cur_buf = 0_usize;

        for entry in (0..cells).step_by(2) {
            let pair_idx = entry / 2;
            let suffixes = [entry, entry + 1].map(|e| entry_suffix(e / params.l(), e % params.l()));
            for (key, seed) in seeds[..keys.len()].iter().enumerate() {
                let counts = if let Some((prev_buf, prev_entry, prev_key)) = pending {
                    let (buf0, buf1) = polys_buf.split_at_mut(1);
                    let (cur_polys, prev_polys) = if cur_buf == 0 {
                        (&mut buf0[0], &buf1[0])
                    } else {
                        (&mut buf1[0], &buf0[0])
                    };
                    debug_assert_ne!(cur_buf, prev_buf);
                    if pair_idx < t1_halves {
                        let t1_start = 32 + 160 * pair_idx;
                        let t1_chunk: &[u8; 160] = keys[key][t1_start..t1_start + 160]
                            .try_into()
                            .expect("160-byte t1 half-row");
                        expand_fused_pair_and_dot_prev_and_t1(
                            streams,
                            [seed; 2],
                            suffixes,
                            cur_polys.each_mut(),
                            &mut overflow,
                            prev_polys,
                            shared.phi_aos_pair(prev_entry),
                            &mut sums_z[prev_key],
                            t1_chunk,
                            shared.aos.psi_half(pair_idx),
                            &mut sums_c[key],
                        )?
                    } else {
                        let counts = expand_fused_pair_and_dot_prev(
                            streams,
                            [seed; 2],
                            suffixes,
                            cur_polys.each_mut(),
                            &mut overflow,
                            prev_polys,
                            shared.phi_aos_pair(prev_entry),
                            &mut sums_z[prev_key],
                        )?;
                        dot_poly_planes_from::<220>(
                            &prev_polys[1],
                            shared.phi_entry(prev_entry + 1),
                            &mut sums_z[prev_key],
                        );
                        counts
                    }
                } else {
                    let counts = expand_fused_pair(
                        streams,
                        [seed; 2],
                        suffixes,
                        polys_buf[cur_buf].each_mut(),
                        &mut overflow,
                    )?;
                    let t1_chunk: &[u8; 160] = keys[key][32..192]
                        .try_into()
                        .expect("first 160-byte t1 half-row");
                    dot_t1_half_row_neon(t1_chunk, shared.psi_row(0), 0, &mut sums_c[key]);
                    counts
                };
                for count in counts {
                    if count > MATRIX_BLOCKS_PER_ENTRY {
                        if had_sixth[key] {
                            return Err(Error::MatrixCapacity);
                        }
                        had_sixth[key] = true;
                    }
                }
                pending = Some((cur_buf, entry, key));
                cur_buf ^= 1;
            }
        }

        if let Some((last_buf, last_entry, last_key)) = pending {
            dot_poly_planes(
                &polys_buf[last_buf][0],
                shared.phi_entry(last_entry),
                &mut sums_z[last_key],
            );
            dot_poly_planes(
                &polys_buf[last_buf][1],
                shared.phi_entry(last_entry + 1),
                &mut sums_z[last_key],
            );
        }

        for ((dst, sum_z), sum_c) in outputs.iter_mut().zip(sums_z).zip(sums_c) {
            *dst = [Ext6::reduced(sum_z), Ext6::reduced(sum_c)];
        }
    }
    Ok(())
}

/// Persistent in-register 5-block two-state `SHA3` matrix expansion
/// with sparse round-0 absorb, zero 168-byte block stores, and exact block-6
/// continuation and `5 + 1` budget enforcement.
#[cfg(target_endian = "little")]
pub(in crate::perkey) fn expand_matrices_paired_sha3_inreg(
    token: Sha3Token,
    params: &Params,
    rhos: &[[u8; 32]],
    out: &mut [Coefficients],
) -> Result<()> {
    let cells = params.k() * params.l();
    let cols = params.l();
    assert_eq!(out.len(), rhos.len() * cells);
    assert!(cells.is_multiple_of(2) && cells <= MAX_MATRIX_ENTRIES);

    let mut overflow_state = InterleavedStatePair([0_u64; 50]);
    let mut block_counts = [0_usize; MAX_MATRIX_ENTRIES];

    for (rho, entries) in rhos.iter().zip(out.chunks_exact_mut(cells)) {
        let seed = rho_to_words(rho);
        for (pair, pair_polys) in entries.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let [poly0, poly1] = pair_polys;
            let e0 = 2 * pair;
            let e1 = e0 + 1;
            let s0 = entry_suffix(e0 / cols, e0 % cols);
            let s1 = entry_suffix(e1 / cols, e1 % cols);
            let [b0, b1] = expand_fused_pair(
                token,
                [&seed; 2],
                [s0, s1],
                [poly0, poly1],
                &mut overflow_state,
            )?;
            block_counts[e0] = b0;
            block_counts[e1] = b1;
        }
        let _ = dovetail_mldsa::primitives::matrix_usage(&block_counts[..cells])?;
    }
    Ok(())
}
