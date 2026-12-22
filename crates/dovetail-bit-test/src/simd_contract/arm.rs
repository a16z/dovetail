#[allow(clippy::wildcard_imports)] // Only parallel builds import the Rayon traits.
use super::*;
use crate::field::MODULUS;
use crate::simd_materialize::arm::{
    accumulate_word_packed_raw, add_mod_lazy, build_packed_lut, canonicalize, transpose_8x64,
    EPSILON,
};
use core::arch::aarch64::{uint64x2_t, vdupq_n_u64, vld1q_u64, vst1q_u64};

/// Fused 3-group accumulation reusing each 4-byte mask load across all three
/// L1d-resident 4 KiB LUTs while keeping four NEON lanes active per group.
#[inline(always)]
#[allow(clippy::needless_pass_by_value)] // Each slice needs exclusive access for writes.
unsafe fn accumulate_word_packed_3(
    masks: &[u8; 64],
    luts: [&[[u64; 2]; 256]; 3],
    dsts: [&mut [[u64; 2]]; 3],
    eps: uint64x2_t,
) {
    debug_assert!(dsts[0].len() >= 64 && dsts[1].len() >= 64 && dsts[2].len() >= 64);
    let lp0 = luts[0].as_ptr();
    let lp1 = luts[1].as_ptr();
    let lp2 = luts[2].as_ptr();
    let dp0 = dsts[0].as_mut_ptr();
    let dp1 = dsts[1].as_mut_ptr();
    let dp2 = dsts[2].as_mut_ptr();
    let masks_ptr = masks.as_ptr();
    for group in 0..16_usize {
        let off = 4 * group;
        // SAFETY: caller verified NEON availability; every `u8` mask is in
        // `0..256` (valid for 256-entry LUTs), and `dst{0,1,2}` hold >= 64 slots.
        unsafe {
            let q = u32::from_le(masks_ptr.add(off).cast::<u32>().read_unaligned());
            let m0 = (q & 0xff) as usize;
            let m1 = ((q >> 8) & 0xff) as usize;
            let m2 = ((q >> 16) & 0xff) as usize;
            let m3 = (q >> 24) as usize;

            macro_rules! accum4 {
                ($lp:expr, $dp:expr) => {{
                    let b0 = vld1q_u64($lp.add(m0).cast());
                    let b1 = vld1q_u64($lp.add(m1).cast());
                    let b2 = vld1q_u64($lp.add(m2).cast());
                    let b3 = vld1q_u64($lp.add(m3).cast());
                    let a0 = vld1q_u64($dp.add(off).cast());
                    let a1 = vld1q_u64($dp.add(off + 1).cast());
                    let a2 = vld1q_u64($dp.add(off + 2).cast());
                    let a3 = vld1q_u64($dp.add(off + 3).cast());
                    vst1q_u64($dp.add(off).cast(), add_mod_lazy(a0, b0, eps));
                    vst1q_u64($dp.add(off + 1).cast(), add_mod_lazy(a1, b1, eps));
                    vst1q_u64($dp.add(off + 2).cast(), add_mod_lazy(a2, b2, eps));
                    vst1q_u64($dp.add(off + 3).cast(), add_mod_lazy(a3, b3, eps));
                }};
            }
            accum4!(lp0, dp0);
            accum4!(lp1, dp1);
            accum4!(lp2, dp2);
        }
    }
}

type SliceAcc = [[u64; 2]; SLICE_RECORD_BITS];
type Lut256 = [[u64; 2]; 256];

/// L2-resident batch of group octets built once per macro-pass in standalone
/// group contraction (`128 * 3 * 4 KiB = 1.5 MiB` at 3 groups).
const OCT_BATCH: usize = 128;
/// Choose the number of slices processed together in one panel so the panel's
/// group accumulators (`<= 48 KiB`) plus one active octet LUT triple (`12 KiB`)
/// fit inside a 64 KiB E-core L1d and 128 KiB P-core L1d.
#[inline]
fn group_slice_panel(groups: usize) -> usize {
    (12 / groups.max(1)).clamp(1, 4)
}

#[inline(always)]
#[allow(clippy::similar_names)] // Table and accumulator indices name the same group.
unsafe fn accumulate_group_octet(
    rows: &[u64],
    t0: usize,
    groups: usize,
    luts: &[Lut256],
    slice_acc: &mut [SliceAcc],
    eps: uint64x2_t,
) {
    if groups == 3 {
        let (s0, rest) = slice_acc.split_at_mut(1);
        let (s1, s2) = rest.split_at_mut(1);
        let acc0 = &mut s0[0];
        let acc1 = &mut s1[0];
        let acc2 = &mut s2[0];
        let lut0 = &luts[0];
        let lut1 = &luts[1];
        let lut2 = &luts[2];
        for word_idx in 0..SLICE_RECORD_WORDS {
            let r: [u64; 8] =
                std::array::from_fn(|k| rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]);
            if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                continue;
            }
            let cb = word_idx * 64;
            // SAFETY: caller verified NEON; `cb + 64 <= SLICE_RECORD_BITS`.
            unsafe {
                let masks = transpose_8x64(&r);
                accumulate_word_packed_3(
                    &masks,
                    [lut0, lut1, lut2],
                    [
                        &mut acc0[cb..cb + 64],
                        &mut acc1[cb..cb + 64],
                        &mut acc2[cb..cb + 64],
                    ],
                    eps,
                );
            }
        }
    } else {
        for word_idx in 0..SLICE_RECORD_WORDS {
            let r: [u64; 8] =
                std::array::from_fn(|k| rows[(t0 + k) * SLICE_RECORD_WORDS + word_idx]);
            if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                continue;
            }
            // SAFETY: caller verified NEON availability.
            let masks = unsafe { transpose_8x64(&r) };
            let cb = word_idx * 64;
            for g in 0..groups {
                // SAFETY: caller verified NEON; 256-entry LUT covers all u8
                // masks and `cb + 64 <= SLICE_RECORD_BITS`.
                unsafe {
                    accumulate_word_packed_raw(
                        &masks,
                        luts[g].as_ptr(),
                        slice_acc[g][cb..cb + 64].as_mut_ptr(),
                        eps,
                    );
                }
            }
        }
    }
}

fn canonicalize_group_accs(
    group_acc: &[SliceAcc],
    num_slices: usize,
    groups: usize,
) -> Vec<Vec<[E; SLICE_RECORD_BITS]>> {
    let map_slice = |pos: usize| {
        (0..groups)
            .map(|g| {
                let slot = pos * groups + g;
                std::array::from_fn(|i| {
                    E::new(
                        canonicalize(group_acc[slot][i][0]),
                        canonicalize(group_acc[slot][i][1]),
                    )
                })
            })
            .collect()
    };
    #[cfg(feature = "parallel")]
    {
        (0..num_slices).into_par_iter().map(map_slice).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..num_slices).map(map_slice).collect()
    }
}

pub(super) unsafe fn contract_slices_groups(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    group_weights: &[&[E]],
) -> Vec<Vec<[E; SLICE_RECORD_BITS]>> {
    if slice_indices.is_empty() {
        return Vec::new();
    }
    let groups = group_weights.len();
    let num_slices = slice_indices.len();
    let slice_words = records * SLICE_RECORD_WORDS;
    let octets = records / 8;
    let slice_panel = group_slice_panel(groups);

    let mut group_acc = vec![[[0_u64; 2]; SLICE_RECORD_BITS]; num_slices * groups];
    let mut luts: Vec<[[u64; 2]; 256]> = vec![[[0_u64; 2]; 256]; OCT_BATCH.min(octets) * groups];

    let mut oct_base = 0_usize;
    while oct_base < octets {
        let block_len = OCT_BATCH.min(octets - oct_base);
        let active_luts = &mut luts[..block_len * groups];

        let fill_lut_row = |(d_oct, dst): (usize, &mut [[[u64; 2]; 256]])| {
            // SAFETY: caller verified NEON availability.
            let modulus = unsafe { vdupq_n_u64(MODULUS) };
            let t0 = (oct_base + d_oct) * 8;
            for g in 0..groups {
                // SAFETY: caller verified NEON availability; slice has 8 weights.
                dst[g] = unsafe { build_packed_lut(&group_weights[g][t0..t0 + 8], modulus) };
            }
        };
        #[cfg(feature = "parallel")]
        active_luts
            .par_chunks_exact_mut(groups)
            .enumerate()
            .for_each(fill_lut_row);
        #[cfg(not(feature = "parallel"))]
        active_luts
            .chunks_exact_mut(groups)
            .enumerate()
            .for_each(fill_lut_row);

        let active_luts: &[[[u64; 2]; 256]] = &luts[..block_len * groups];
        let run_panel = |(chunk, panel_acc): (&[usize], &mut [[[u64; 2]; SLICE_RECORD_BITS]])| {
            // SAFETY: caller verified NEON availability.
            let eps = unsafe { vdupq_n_u64(EPSILON) };
            for d_oct in 0..block_len {
                let t0 = (oct_base + d_oct) * 8;
                let oct_luts = &active_luts[d_oct * groups..(d_oct + 1) * groups];
                for (local_s, &slice_idx) in chunk.iter().enumerate() {
                    let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
                    let slot_base = local_s * groups;
                    // SAFETY: caller verified NEON availability and slice bounds.
                    unsafe {
                        accumulate_group_octet(
                            rows,
                            t0,
                            groups,
                            oct_luts,
                            &mut panel_acc[slot_base..slot_base + groups],
                            eps,
                        );
                    }
                }
            }
        };

        #[cfg(feature = "parallel")]
        slice_indices
            .par_chunks(slice_panel)
            .zip(group_acc.par_chunks_mut(slice_panel * groups))
            .for_each(run_panel);
        #[cfg(not(feature = "parallel"))]
        slice_indices
            .chunks(slice_panel)
            .zip(group_acc.chunks_mut(slice_panel * groups))
            .for_each(run_panel);

        oct_base += block_len;
    }

    canonicalize_group_accs(&group_acc, num_slices, groups)
}

#[allow(clippy::large_stack_arrays)] // Octets reuse a 32 KiB stack tile to avoid heap use.
unsafe fn contract_bridge_one_slice(
    rows: &[u64],
    e1: &[E],
    e2_luts: &[(usize, [[u64; 2]; 256])],
) -> E {
    // Eight rows halve table passes and read 256 B per high index.
    // The 32 KiB accumulator and 4 KiB table target 64 or 128 KiB L1d caches.
    const T_LO_TILE: usize = 8;
    // SAFETY: caller verified NEON availability.
    let eps = unsafe { vdupq_n_u64(EPSILON) };

    let mut total = E::zero();
    let mut acc = [[[0_u64; 2]; SLICE_RECORD_BITS]; T_LO_TILE];
    let mut row_vals = [E::zero(); SLICE_RECORD_BITS];

    for t_lo_base in (0..BRIDGE_LOW_RECORDS).step_by(T_LO_TILE) {
        for slot in &mut acc {
            slot.fill([0_u64; 2]);
        }
        let mut tile_nonzero = [false; T_LO_TILE];
        for (oct, (row_count, lut)) in e2_luts.iter().enumerate() {
            let t_hi_base = oct * 8;
            for dt in 0..T_LO_TILE {
                let t_lo = t_lo_base + dt;
                let dst = &mut acc[dt];
                for word_idx in 0..SLICE_RECORD_WORDS {
                    let mut r = [0_u64; 8];
                    let mut any = 0_u64;
                    for (k, slot) in r.iter_mut().enumerate().take(*row_count) {
                        let t = (t_hi_base + k) * BRIDGE_LOW_RECORDS + t_lo;
                        let w =
                            // SAFETY: e2 chunks retain their lengths, so the high index
                            // is below records/64. With t_lo < 64 and word_idx
                            // < 4 this fits the aligned 4*records u64s in the slice.
                            unsafe { *rows.get_unchecked(t * SLICE_RECORD_WORDS + word_idx) };
                        *slot = w;
                        any |= w;
                    }
                    if any == 0 {
                        continue;
                    }
                    tile_nonzero[dt] = true;
                    let coeff_base = word_idx * 64;
                    // SAFETY: caller verified NEON; 256-entry LUT covers all u8 masks
                    // and `coeff_base + 64 <= SLICE_RECORD_BITS`.
                    unsafe {
                        let masks = transpose_8x64(&r);
                        accumulate_word_packed_raw(
                            &masks,
                            lut.as_ptr(),
                            dst[coeff_base..coeff_base + 64].as_mut_ptr(),
                            eps,
                        );
                    }
                }
            }
        }
        for dt in 0..T_LO_TILE {
            if !tile_nonzero[dt] {
                continue;
            }
            let t_lo = t_lo_base + dt;
            let e1_row = &e1[t_lo * SLICE_RECORD_BITS..(t_lo + 1) * SLICE_RECORD_BITS];
            let acc_row = &acc[dt];
            for i in 0..SLICE_RECORD_BITS {
                row_vals[i] = E::new(canonicalize(acc_row[i][0]), canonicalize(acc_row[i][1]));
            }
            total += crate::extension_kernels::dot_one(&row_vals, e1_row);
        }
    }
    total
}

pub(super) unsafe fn contract_slices_bridge(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    e1: &[E],
    e2: &[E],
) -> Vec<E> {
    if slice_indices.is_empty() {
        return Vec::new();
    }
    let slice_words = records * SLICE_RECORD_WORDS;
    // SAFETY: caller verified NEON availability.
    let modulus = unsafe { vdupq_n_u64(MODULUS) };
    let e2_luts: Vec<(usize, [[u64; 2]; 256])> = e2
        .chunks(8)
        .map(|chunk| {
            // SAFETY: caller verified NEON availability; `chunk.len() <= 8`.
            (chunk.len(), unsafe { build_packed_lut(chunk, modulus) })
        })
        .collect();
    let run = |&slice_idx: &usize| -> E {
        let rows = &words[slice_idx * slice_words..(slice_idx + 1) * slice_words];
        // SAFETY: caller verified NEON availability and slice bounds.
        unsafe { contract_bridge_one_slice(rows, e1, &e2_luts) }
    };
    #[cfg(feature = "parallel")]
    let out: Vec<E> = slice_indices.par_iter().map(run).collect();
    #[cfg(not(feature = "parallel"))]
    let out: Vec<E> = slice_indices.iter().map(run).collect();
    out
}

const TILE: usize = 32;
const BRIDGE_OCTET: usize = 8 * BRIDGE_LOW_RECORDS;
type Masks = [[u8; 64]; SLICE_RECORD_WORDS];

/// Contract eight adjacent coefficients at a time. Each table entry has four
/// little-endian u32 limbs (low and high for each component). Each limb sum
/// is below 2^37, even when every one of the 32 entries is maximal.
#[inline(always)]
unsafe fn contract_tile(masks: &[Masks], tables: &[Lut256], dst: &mut SliceAcc) {
    use core::arch::aarch64::{
        vaddq_u64, vaddw_high_u32, vaddw_u32, vbslq_u64, vcltq_u64, vget_low_u32, vld1q_u32,
        vmovn_u64, vmull_n_u32, vshlq_n_u64, vshrq_n_u64, vuzp1q_u64, vuzp2q_u64,
    };
    debug_assert_eq!(masks.len(), tables.len());
    debug_assert!(masks.len() <= TILE);
    // SAFETY: the dispatcher checked NEON. Each byte indexes a complete
    // 16-byte table entry with u64 alignment. Each destination load/store
    // covers exactly one pair, and NEON needs no additional alignment.
    unsafe {
        let zero = vdupq_n_u64(0);
        let eps = vdupq_n_u64(EPSILON);
        for (word, block) in dst.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            for (column, lanes) in block.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut a = [zero; 8];
                let mut b = [zero; 8];
                let mut any_nonzero = false;
                for (mask, table) in masks.iter().zip(tables) {
                    let bytes: &[u8; 8] = mask[word][column * 8..][..8].try_into().unwrap();
                    if u64::from_ne_bytes(*bytes) == 0 {
                        continue;
                    }
                    any_nonzero = true;
                    for i in 0..8 {
                        let pair = vld1q_u32(table[usize::from(bytes[i])].as_ptr().cast());
                        a[i] = vaddw_u32(a[i], vget_low_u32(pair));
                        b[i] = vaddw_high_u32(b[i], pair);
                    }
                }
                if !any_nonzero {
                    continue;
                }
                for i in 0..8 {
                    let low = vuzp1q_u64(a[i], b[i]);
                    let high = vaddq_u64(vuzp2q_u64(a[i], b[i]), vshrq_n_u64::<32>(low));
                    // Fold the carry using 2^64 = 59 mod p. The correction
                    // is canonical, as required by add_mod_lazy. The low
                    // 64 bits of the tile sum may be noncanonical.
                    let carry = vmovn_u64(vshrq_n_u64::<32>(high));
                    let correction = vmull_n_u32(carry, 59);
                    let bottom = vaddq_u64(low, vshlq_n_u64::<32>(vuzp2q_u64(a[i], b[i])));
                    let ptr = lanes[i].as_mut_ptr();
                    let partial = add_mod_lazy(bottom, correction, eps);
                    let prev = vld1q_u64(ptr);
                    let reduced = vaddq_u64(prev, eps);
                    let canonical = vbslq_u64(vcltq_u64(reduced, prev), reduced, prev);
                    vst1q_u64(ptr, add_mod_lazy(partial, canonical, eps));
                }
            }
        }
    }
}

const GROUP_OCTETS: usize = BRIDGE_OCTET / 8;

/// Read records in order. Each group of eight records produces one group
/// mask and contributes one row to eight bridge transposes. The zeros in
/// the last, partial bridge octet match its short subset-sum table.
#[allow(clippy::large_stack_arrays)] // 16 KiB for one bridge octet.
unsafe fn transpose_octet(
    rows: &[u64],
    groups: &mut [Masks],
    bridge: &mut [Masks],
    oct: usize,
    stride: usize,
) {
    let mut columns = [[[0_u64; 8]; SLICE_RECORD_WORDS]; BRIDGE_LOW_RECORDS];
    for (idx, chunk) in rows
        .as_chunks::<{ 8 * SLICE_RECORD_WORDS }>()
        .0
        .iter()
        .enumerate()
    {
        let hi = idx / (BRIDGE_LOW_RECORDS / 8);
        let lo = idx % (BRIDGE_LOW_RECORDS / 8) * 8;
        let chunk = chunk.as_chunks::<SLICE_RECORD_WORDS>().0;
        for (w, mask) in groups[idx].iter_mut().enumerate() {
            let r = std::array::from_fn(|i| chunk[i][w]);
            let any = r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7];
            if any == 0 {
                for i in 0..8 {
                    columns[lo + i][w][hi] = 0;
                }
                *mask = [0_u8; 64];
                continue;
            }
            for (i, &x) in r.iter().enumerate() {
                columns[lo + i][w][hi] = x;
            }
            // SAFETY: the dispatcher checked NEON and r holds eight words.
            *mask = unsafe { transpose_8x64(&r) };
        }
    }
    for (lo, column) in columns.iter().enumerate() {
        for (mask, r) in bridge[lo * stride + oct].iter_mut().zip(column) {
            if (r[0] | r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7]) == 0 {
                *mask = [0_u8; 64];
                continue;
            }
            // SAFETY: the dispatcher checked NEON and r holds eight words.
            *mask = unsafe { transpose_8x64(r) };
        }
    }
}

struct FusedScratch {
    tables: Vec<Lut256>,
    groups: Vec<Masks>,
    bridge: Vec<Masks>,
    bridge_acc: Vec<SliceAcc>,
}

impl FusedScratch {
    fn new(panel: usize, records: usize) -> Self {
        let bridge_len = records.div_ceil(BRIDGE_OCTET).min(TILE);
        Self {
            tables: vec![[[0; 2]; 256]; TILE],
            groups: vec![[[0; 64]; SLICE_RECORD_WORDS]; panel * GROUP_OCTETS],
            bridge: vec![[[0; 64]; SLICE_RECORD_WORDS]; panel * BRIDGE_LOW_RECORDS * bridge_len],
            bridge_acc: vec![[[0; 2]; SLICE_RECORD_BITS]; panel * BRIDGE_LOW_RECORDS],
        }
    }

    unsafe fn contract_groups(
        &mut self,
        group_weights: &[&[E]],
        shared: Option<&[Lut256]>,
        first: usize,
        count: usize,
        sums: &mut [SliceAcc],
    ) {
        // SAFETY: the dispatcher checked NEON. The caller transposed
        // count records per slice, and each table covers eight records.
        unsafe {
            let modulus = vdupq_n_u64(MODULUS);
            for start in (0..count / 8).step_by(TILE) {
                let len = (count / 8 - start).min(TILE);
                let octet = first / 8 + start;
                for (g, weights) in group_weights.iter().enumerate() {
                    let tables = if let Some(shared) = shared {
                        &shared[g * (weights.len() / 8) + octet..][..len]
                    } else {
                        let tables = &mut self.tables[..len];
                        let weights = &weights[octet * 8..][..len * 8];
                        for (table, chunk) in tables.iter_mut().zip(weights.as_chunks::<8>().0) {
                            *table = build_packed_lut(chunk, modulus);
                        }
                        &tables[..]
                    };
                    for (s, row) in sums.chunks_exact_mut(group_weights.len()).enumerate() {
                        contract_tile(
                            &self.groups[s * GROUP_OCTETS + start..][..len],
                            tables,
                            &mut row[g],
                        );
                    }
                }
            }
        }
    }
}

// All panels use the same group weights. Share their tables when at least
// four panels can reuse them, but keep per-tile scratch for larger requests
// than three groups of 32,768 records or when a single worker runs the call.
#[cfg(feature = "parallel")]
pub(super) fn shared_table_count(groups: usize, octets: usize, panels: usize) -> Option<usize> {
    const MAX_TABLES: usize = (48 << 20) / core::mem::size_of::<Lut256>();
    let count = groups.checked_mul(octets)?;
    (panels >= 4 && count <= MAX_TABLES && rayon::current_num_threads() > 1).then_some(count)
}

#[cfg(feature = "parallel")]
unsafe fn shared_group_tables(
    weights: &[&[E]],
    octets: usize,
    panels: usize,
) -> Option<Vec<Lut256>> {
    let count = shared_table_count(weights.len(), octets, panels)?;
    Some(
        (0..count)
            .into_par_iter()
            .map(|i| {
                let chunk = &weights[i / octets][(i % octets) * 8..][..8];
                // SAFETY: the dispatcher checked NEON, and each group has exactly
                // eight initialized weights per octet. The result owns its table.
                unsafe { build_packed_lut(chunk, vdupq_n_u64(MODULUS)) }
            })
            .collect(),
    )
}

pub(super) unsafe fn contract_slices_groups_and_bridge(
    words: &[u64],
    records: usize,
    slice_indices: &[usize],
    group_weights: &[&[E]],
    e1: &[E],
    e2: &[E],
) -> GroupsAndBridge {
    let groups = group_weights.len();
    let slice_words = records * SLICE_RECORD_WORDS;
    let panel = slice_indices.len().min(4);
    let mut group_acc = vec![[[0; 2]; SLICE_RECORD_BITS]; slice_indices.len() * groups];
    let mut bridge_out = vec![E::zero(); slice_indices.len()];

    #[cfg(feature = "parallel")]
    // SAFETY: NEON was checked by the dispatcher. Group lengths equal
    // records, which is a positive multiple of 64.
    let shared = unsafe {
        shared_group_tables(
            group_weights,
            records / 8,
            slice_indices.len().div_ceil(panel),
        )
    };
    #[cfg(not(feature = "parallel"))]
    let shared: Option<Vec<Lut256>> = None;

    // Workers never synchronize between tiles. Each panel still builds
    // its short bridge tables locally from the high-record factors.
    let run = |scratch: &mut FusedScratch,
               ((indices, sums), out): ((&[usize], &mut [SliceAcc]), &mut [E])| {
        scratch.bridge_acc.fill([[0; 2]; SLICE_RECORD_BITS]);
        // SAFETY: the dispatcher checked NEON. Each transpose receives
        // eight initialized u64s and each table takes at most eight weights.
        unsafe {
            let modulus = vdupq_n_u64(MODULUS);
            for (batch, factors) in e2.chunks(TILE * 8).enumerate() {
                let base = batch * TILE * BRIDGE_OCTET;
                let n = factors.len().div_ceil(8);
                for (oct, chunk) in factors.chunks(8).enumerate() {
                    let first = base + oct * BRIDGE_OCTET;
                    let count = chunk.len() * BRIDGE_LOW_RECORDS;
                    for (s, &index) in indices.iter().enumerate() {
                        let offset = index * slice_words + first * SLICE_RECORD_WORDS;
                        transpose_octet(
                            &words[offset..][..count * SLICE_RECORD_WORDS],
                            &mut scratch.groups[s * GROUP_OCTETS..][..count / 8],
                            &mut scratch.bridge[s * BRIDGE_LOW_RECORDS * n..],
                            oct,
                            n,
                        );
                    }
                    scratch.contract_groups(group_weights, shared.as_deref(), first, count, sums);
                }
                let tables = &mut scratch.tables[..n];
                for (table, chunk) in tables.iter_mut().zip(factors.chunks(8)) {
                    *table = build_packed_lut(chunk, modulus);
                }
                for (masks, acc) in scratch
                    .bridge
                    .chunks_exact(n)
                    .zip(&mut scratch.bridge_acc)
                    .take(indices.len() * BRIDGE_LOW_RECORDS)
                {
                    contract_tile(masks, tables, acc);
                }
            }
        }
        for (value, acc) in out
            .iter_mut()
            .zip(scratch.bridge_acc.as_chunks::<BRIDGE_LOW_RECORDS>().0)
        {
            for (row, weights) in acc.iter().zip(e1.as_chunks::<SLICE_RECORD_BITS>().0) {
                let vals = row.map(|[a, b]| E::new(canonicalize(a), canonicalize(b)));
                *value += crate::extension_kernels::dot_one(&vals, weights);
            }
        }
    };
    #[cfg(feature = "parallel")]
    slice_indices
        .par_chunks(panel)
        .zip(group_acc.par_chunks_mut(panel * groups))
        .zip(bridge_out.par_chunks_mut(panel))
        .for_each_init(|| FusedScratch::new(panel, records), run);
    #[cfg(not(feature = "parallel"))]
    {
        let mut scratch = FusedScratch::new(panel, records);
        for item in slice_indices
            .chunks(panel)
            .zip(group_acc.chunks_mut(panel * groups))
            .zip(bridge_out.chunks_mut(panel))
        {
            run(&mut scratch, item);
        }
    }
    (
        canonicalize_group_accs(&group_acc, slice_indices.len(), groups),
        bridge_out,
    )
}
