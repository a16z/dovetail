//! Write the disjoint regions of the early commitment table.

use dovetail_commitment::mldsa::aggregate::range_bits::FAMILY_SLACK;
use dovetail_proof::field::Gf128;
use dovetail_protocol::sampler::layout::{COL_BYTE, COL_PRODUCTS};
use dovetail_tables::prime_sources::range::range_families_for;
use dovetail_types::{
    bit_table::layout::{RECORD_WORDS, RING_COEFFICIENTS, SAMPLER_COLUMNS},
    Error, ParamSet,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

const TRACE_TARGET: &str = "dovetail::protocol::prover";

/// Records per parallel task when bit-transposing `z` and `L` directly into `table_words`.
pub const RANGE_TILE_RECORDS: usize = 64;

/// Split plane-major output into disjoint record tiles. Each task can write
/// every output plane for its input rows before reading the next tile.
fn plane_tiles(dst: &mut [u64], plane_words: usize, tile_words: usize) -> Vec<Vec<&mut [u64]>> {
    let planes = dst.len() / plane_words;
    let mut tiles: Vec<_> = (0..plane_words.div_ceil(tile_words))
        .map(|_| Vec::with_capacity(planes))
        .collect();
    for plane in dst.chunks_exact_mut(plane_words) {
        for (tile, chunk) in tiles.iter_mut().zip(plane.chunks_mut(tile_words)) {
            tile.push(chunk);
        }
    }
    tiles
}

/// Fill one set of planes per live module of a range-checked column (`z` or `L`) directly
/// into `table_words` using `BitRule::encode` and the packed 64-row transpose,
/// eliminating the intermediate `BitPlanes` allocation and copy.
pub fn fill_range_module_slices<P: ParamSet, const FAMILY: usize>(
    dst: &mut [u64],
    column: &[i32],
    records: usize,
) -> Result<(), Error> {
    let rule = const { range_families_for(P::SET)[FAMILY].rule };
    let slice_words = records * RECORD_WORDS;
    let tile_words = RANGE_TILE_RECORDS * RECORD_WORDS;
    let mod_words = rule.bits as usize * slice_words;

    let fill_module = |(module, mod_dst): (usize, &mut [u64])| -> bool {
        let tiles = plane_tiles(mod_dst, slice_words, tile_words);
        let fill_tile = |(tile_idx, mut bit_planes): (usize, Vec<&mut [u64]>)| -> bool {
            let base_rec = tile_idx * RANGE_TILE_RECORDS;
            let tile_recs = bit_planes[0].len() / RECORD_WORDS;
            let mut planes = [0_u64; 64];
            for r_off in 0..tile_recs {
                let record = base_rec + r_off;
                let src_base = RING_COEFFICIENTS * (module + P::BLOCKS * record);
                let cells_rec = &column[src_base..src_base + RING_COEFFICIENTS];
                for (w, cells64) in cells_rec.as_chunks::<64>().0.iter().enumerate() {
                    let mut valid = true;
                    for (dst, &val) in planes.iter_mut().zip(cells64) {
                        let word = rule.encode(i64::from(val));
                        valid &= word.is_some();
                        *dst = u64::from(word.unwrap_or_default());
                    }
                    if !valid {
                        return false;
                    }
                    dovetail_keccak_gkr::transpose64(&mut planes);
                    let word_idx = r_off * RECORD_WORDS + w;
                    for (dst, &plane) in bit_planes.iter_mut().zip(&planes) {
                        dst[word_idx] = plane;
                    }
                }
            }
            true
        };
        #[cfg(feature = "parallel")]
        {
            tiles.into_par_iter().enumerate().all(fill_tile)
        }
        #[cfg(not(feature = "parallel"))]
        {
            tiles.into_iter().enumerate().all(fill_tile)
        }
    };

    #[cfg(feature = "parallel")]
    let ok = dst
        .par_chunks_exact_mut(mod_words)
        .enumerate()
        .all(fill_module);
    #[cfg(not(feature = "parallel"))]
    let ok = dst.chunks_exact_mut(mod_words).enumerate().all(fill_module);
    if !ok {
        return Err(Error::InvalidProof);
    }
    Ok(())
}

/// Pack exactly-one (sign) or nonzero (step/wrap) predicates, eight signed
/// bytes at a time. The masked byte addition never carries between lanes.
#[inline]
#[must_use]
pub fn pack_predicates<const EXACT_ONE: bool>(cells: &[i8]) -> u64 {
    const ONES: u64 = 0x0101_0101_0101_0101;
    const LOW7: u64 = ONES * 127;
    const HIGH: u64 = ONES << 7;
    const GATHER: u64 = 0x0102_0408_1020_4080;
    let mut packed = 0;
    for (group, chunk) in cells.as_chunks::<8>().0.iter().enumerate() {
        let x = u64::from_le_bytes(chunk.map(i8::cast_unsigned));
        let diff = if EXACT_ONE { x ^ ONES } else { x };
        let nonzero = ((diff & LOW7) + LOW7) | diff;
        let marks = if EXACT_ONE { !nonzero } else { nonzero };
        let lanes = (marks & HIGH) >> 7;
        packed |= (lanes.wrapping_mul(GATHER) >> 56) << (8 * group);
    }
    packed
}

fn fill_i8_slice<P: ParamSet, const EXACT_ONE: bool>(
    out: &mut [u64],
    column: &[i8],
    module: usize,
) {
    let fill_rows = |(tile, words): (usize, &mut [u64])| {
        for (row, dst) in words
            .as_chunks_mut::<RECORD_WORDS>()
            .0
            .iter_mut()
            .enumerate()
        {
            let record = tile * RANGE_TILE_RECORDS + row;
            let base = RING_COEFFICIENTS * (module + P::BLOCKS * record);
            let cells = &column[base..base + RING_COEFFICIENTS];
            for (word, chunk) in dst.iter_mut().zip(cells.as_chunks::<64>().0) {
                *word = pack_predicates::<EXACT_ONE>(chunk);
            }
        }
    };
    let tile_words = RANGE_TILE_RECORDS * RECORD_WORDS;
    #[cfg(feature = "parallel")]
    out.par_chunks_mut(tile_words)
        .enumerate()
        .for_each(fill_rows);
    #[cfg(not(feature = "parallel"))]
    out.chunks_mut(tile_words).enumerate().for_each(fill_rows);
}

/// Records per parallel tile when transposing `PreparedSource::words()` into `G`: 512 records
/// write 16 KiB per slice (one 16 KiB page), avoiding page-level false sharing.
const HASH_SLICE_TILE_RECORDS: usize = 512;
/// Inner record sub-tile keeping active source pages within L1 DTLB capacity (16 x 16 KiB pages).
const HASH_SLICE_SUBTILE_RECORDS: usize = 64;

/// Fill the hash-source slices of `G` directly from `PreparedSource::words()`.
///
/// Parallelizes over 16 KiB-aligned record tiles and groups four adjacent slices (`128 B`, one
/// 128 B cache-line group) per record inside a 64-record L1-DTLB sub-tile, eliminating the 4 KiB
/// power-of-two stride aliasing and 4x cache-line read amplification of per-slice scans.
pub fn fill_hash_slices<P: ParamSet>(dst: &mut [u64], hash_words: &[Gf128], records: usize) {
    let _span =
        tracing::info_span!(target: TRACE_TARGET, "dovetail.witness.fill_g_keccak").entered();
    if records == 0 || dst.is_empty() {
        return;
    }
    let slice_words = records * RECORD_WORDS;
    debug_assert_eq!(dst.len() % slice_words, 0);
    let n_slices = dst.len() / slice_words;
    let tile_recs = if records >= 2048 {
        HASH_SLICE_TILE_RECORDS
    } else {
        HASH_SLICE_SUBTILE_RECORDS.min(records)
    };
    let tile_words = tile_recs * RECORD_WORDS;
    let n_tiles = records.div_ceil(tile_recs);

    let mut cursors: Vec<_> = dst
        .chunks_exact_mut(slice_words)
        .map(|slice| slice.chunks_mut(tile_words))
        .collect();
    let mut tiles = Vec::with_capacity(n_slices * n_tiles);
    for _ in 0..n_tiles {
        tiles.extend(cursors.iter_mut().filter_map(Iterator::next));
    }

    let fill_tile = |(tile_idx, slice_tiles): (usize, &mut [&mut [u64]])| {
        let base_rec = tile_idx * tile_recs;
        let actual_recs = slice_tiles[0].len() / RECORD_WORDS;
        let mut sub = 0;
        while sub < actual_recs {
            let sub_end = (sub + HASH_SLICE_SUBTILE_RECORDS).min(actual_recs);
            for (g, group) in slice_tiles.chunks_mut(4).enumerate() {
                let h0 = 4 * g;
                for r in sub..sub_end {
                    let base = (base_rec + r) * P::HASH_SOURCE_GF128_WORDS + 2 * h0;
                    let words = &hash_words[base..base + 2 * group.len()];
                    let off = r * RECORD_WORDS;
                    for (slice, pair) in group.iter_mut().zip(words.as_chunks::<2>().0) {
                        let [a, b] = pair[0].limbs();
                        let [c, d] = pair[1].limbs();
                        slice[off..off + RECORD_WORDS].copy_from_slice(&[a, b, c, d]);
                    }
                }
            }
            sub = sub_end;
        }
    };

    #[cfg(feature = "parallel")]
    tiles
        .par_chunks_mut(n_slices)
        .enumerate()
        .for_each(fill_tile);
    #[cfg(not(feature = "parallel"))]
    tiles.chunks_mut(n_slices).enumerate().for_each(fill_tile);
}

/// Scatter the transposed base and product columns into G. Draw bytes live in H.
pub fn fill_sampler_slices<P: ParamSet>(dst: &mut [u64], masks: &[u64], records: usize) {
    let row_words = masks.len() / records;
    const {
        assert!(P::LIVE_DRAWS == 128 || P::LIVE_DRAWS == 256 + 8);
        assert!(COL_BYTE == 16 && COL_PRODUCTS == 24);
        assert!(SAMPLER_COLUMNS == 23);
    }
    let stride = row_words / P::SAMPLER_WORDS_PER_COLUMN;
    let tile_words = RANGE_TILE_RECORDS * RECORD_WORDS;
    let tiles = plane_tiles(dst, records * RECORD_WORDS, tile_words);
    let fill = |(tile, mut slices): (usize, Vec<&mut [u64]>)| {
        let start = tile * RANGE_TILE_RECORDS * row_words;
        let rows = slices[0].len() / RECORD_WORDS;
        for (t, row) in masks[start..start + rows * row_words]
            .chunks_exact(row_words)
            .enumerate()
        {
            let off = t * RECORD_WORDS;
            // Short columns share a slice in pairs. Wide columns share only
            // the tail slice, which must start empty even on a rewrite.
            if P::LIVE_DRAWS > RING_COEFFICIENTS {
                slices[SAMPLER_COLUMNS][off..off + RECORD_WORDS].fill(0);
            }
            for (g, group) in row.chunks_exact(stride).enumerate() {
                let base = &group[..COL_BYTE];
                let products = &group[COL_PRODUCTS..][..SAMPLER_COLUMNS - COL_BYTE];
                for (col, &mask) in base.iter().chain(products).enumerate() {
                    if P::LIVE_DRAWS == 128 {
                        slices[col / 2][off + 2 * (col % 2) + g] = mask;
                    } else if g < RECORD_WORDS {
                        slices[col][off + g] = mask;
                    } else {
                        let bit = 8 * col;
                        slices[SAMPLER_COLUMNS][off + bit / 64] |= (mask & 255) << (bit % 64);
                    }
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    tiles.into_par_iter().enumerate().for_each(fill);
    #[cfg(not(feature = "parallel"))]
    tiles.into_iter().enumerate().for_each(fill);
}

/// Split zeroed G. The alignment slice after slack at wide sets has no writer.
pub fn early_regions<P: ParamSet>(words: &mut [u64], records: usize) -> [&mut [u64]; 6] {
    let layout = &P::LAYOUT;
    let stride = records * RECORD_WORDS;
    let (h, rest) = words.split_at_mut(layout.off_z * stride);
    let (z, rest) = rest.split_at_mut((layout.off_l - layout.off_z) * stride);
    let (low, rest) = rest.split_at_mut((layout.off_uh - layout.off_l) * stride);
    let (uh, rest) = rest.split_at_mut((layout.off_sampler - layout.off_uh) * stride);
    let (sampler, rest) = rest.split_at_mut((layout.off_misc - layout.off_sampler) * stride);
    let (slack, _alignment) = rest.split_at_mut(stride);
    [h, z, low, uh, sampler, slack]
}

/// Fill three `UseHint` slices per live row and exactly one slack slice.
pub fn fill_usehint_and_slack_slices<P: ParamSet>(
    uh_dst: &mut [u64],
    misc_dst: &mut [u64],
    sign: &[i8],
    step: &[i8],
    wrap: &[i8],
    slack: &[i64],
    records: usize,
) -> Result<(), Error> {
    let slice_words = records * RECORD_WORDS;
    let fill_uh = |(rel, slice_dst): (usize, &mut [u64])| {
        let kind = rel / P::K;
        let module = rel % P::K;
        match kind {
            0 => fill_i8_slice::<P, true>(slice_dst, sign, module),
            1 => fill_i8_slice::<P, false>(slice_dst, step, module),
            _ => fill_i8_slice::<P, false>(slice_dst, wrap, module),
        }
    };
    #[cfg(feature = "parallel")]
    uh_dst
        .par_chunks_exact_mut(slice_words)
        .enumerate()
        .for_each(fill_uh);
    #[cfg(not(feature = "parallel"))]
    uh_dst
        .chunks_exact_mut(slice_words)
        .enumerate()
        .for_each(fill_uh);

    let rule = const { range_families_for(P::SET)[FAMILY_SLACK].rule };
    for (record, dst_rec) in misc_dst
        .as_chunks_mut::<RECORD_WORDS>()
        .0
        .iter_mut()
        .enumerate()
    {
        let enc = rule.encode(slack[record]).ok_or(Error::InvalidProof)?;
        dst_rec[0] = u64::from(enc);
    }
    Ok(())
}
