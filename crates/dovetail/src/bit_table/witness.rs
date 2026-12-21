//! Independent witness checks for the protocol writer.
use super::draw_addresses::draw_byte_start;
use super::layout::{SliceSource, RECORD_WORDS, RING_COEFFICIENTS, SAMPLER_COLUMNS};
use super::set_roster::source_layout;
use crate::params::ParamSet;
use dovetail_tables::challenge::derive::layout::SamplerLayout;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Sampler column ordinals in `SAMPLER_COLUMN_ROSTER`.
const COL_COUNTER: usize = 0;
const COL_ACCEPT: usize = 6;
const COL_PLUS: usize = 7;
const COL_MINUS: usize = 8;
const COL_SIGN: usize = 9;
const COL_SLACK: usize = 10;
const COL_DRAW_PROD: usize = 16;
const COL_COUNTER_PROD: usize = 20;

#[derive(Clone, Copy, Default)]
struct SamplerChecks {
    bad_bytes: u64,
    accept: u64,
    steps: u64,
    slack: u64,
    incomplete: u64,
    challenge: u64,
    draw_mismatch: u64,
}

impl SamplerChecks {
    fn plus(self, other: Self) -> Self {
        Self {
            bad_bytes: self.bad_bytes + other.bad_bytes,
            accept: self.accept + other.accept,
            steps: self.steps + other.steps,
            slack: self.slack + other.slack,
            incomplete: self.incomplete + other.incomplete,
            challenge: self.challenge + other.challenge,
            draw_mismatch: self.draw_mismatch + other.draw_mismatch,
        }
    }

    fn total(self) -> u64 {
        self.bad_bytes
            + self.accept
            + self.steps
            + self.slack
            + self.incomplete
            + self.challenge
            + self.draw_mismatch
    }
}

trait WitnessShape: ParamSet {
    const SAMPLER: SamplerLayout = SamplerLayout::for_set(Self::SET);
    const SAMPLER_CELLS: usize = Self::SAMPLER.cells_per_table();
    const HASH_WORDS: usize = source_layout(Self::SET).words();
    const COLUMN_WORDS: usize = Self::LIVE_DRAWS.div_ceil(64);
    const PACKED_WORDS: usize = SAMPLER_COLUMNS * Self::COLUMN_WORDS;
    const CELLS: usize = Self::BLOCKS * RING_COEFFICIENTS;
    const LIVE_CELLS: usize = Self::K * RING_COEFFICIENTS;
}

impl<P: ParamSet> WitnessShape for P {}

#[inline]
fn set_col_bit<P: ParamSet>(out: &mut [u64], column: usize, slot: usize) {
    out[P::COLUMN_WORDS * column + slot / 64] |= 1_u64 << (slot % 64);
}

/// Replay one record's live sampler slots into packed bit columns
/// and cross-check against `a`, `b`, and the draw bytes in `hash_words`.
fn build_sampler_record<P: ParamSet>(
    a: &[i16],
    b: &[i16],
    hash_record_words: &[dovetail_proof::field::Gf128],
    out: &mut [u64],
) -> SamplerChecks {
    let mut checks = SamplerChecks::default();
    let mut memory = [0_i64; RING_COEFFICIENTS];
    let mut accepted = 0_usize;

    for slot in 0..P::LIVE_DRAWS {
        let h_bit = draw_byte_start::<P>(slot);
        let byte_i64 = i64::from(a[P::SAMPLER.a_draw() + slot]);
        if !(0..256).contains(&byte_i64) {
            checks.bad_bytes += 1;
            continue;
        }
        let byte = byte_i64 as u8;
        let h_word = hash_record_words[h_bit / 128].limbs()[(h_bit % 128) / 64];
        let h_byte = ((h_word >> (h_bit % 64)) & 0xff) as u8;
        if h_byte != byte {
            checks.draw_mismatch += 1;
        }

        let active = accepted < P::TAU;
        let counter: u8 = if active {
            u8::try_from(P::TAU - 1 - accepted).unwrap_or(0)
        } else {
            63
        };
        let accept = active && u16::from(byte) <= 255 - u16::from(counter);
        let high = active && byte >= 192;
        let margin = if high {
            63_i64 - i64::from(byte & 63) - i64::from(counter)
        } else {
            0
        };
        let slack = margin + 64 * (i64::from(active) - i64::from(accept));
        if !(0..64).contains(&slack) {
            checks.slack += 1;
        }

        for bit in 0..6 {
            if (counter >> bit) & 1 == 1 {
                set_col_bit::<P>(out, COL_COUNTER + bit, slot);
            }
            if (slack >> bit) & 1 == 1 {
                set_col_bit::<P>(out, COL_SLACK + bit, slot);
            }
        }
        // 4 two-bit draw-byte chunk products q_c = b_{2c} * b_{2c+1}.
        for chunk in 0..4 {
            let b0 = (byte >> (2 * chunk)) & 1;
            let b1 = (byte >> (2 * chunk + 1)) & 1;
            if (b0 & b1) == 1 {
                set_col_bit::<P>(out, COL_DRAW_PROD + chunk, slot);
            }
        }
        // 3 two-bit counter chunk products r_c = ibar_{2c} * ibar_{2c+1}.
        for chunk in 0..3 {
            let c0 = (counter >> (2 * chunk)) & 1;
            let c1 = (counter >> (2 * chunk + 1)) & 1;
            if (c0 & c1) == 1 {
                set_col_bit::<P>(out, COL_COUNTER_PROD + chunk, slot);
            }
        }

        if i64::from(accept) != i64::from(a[SamplerLayout::A_ACCEPT + slot]) {
            checks.accept += 1;
        }
        if !accept {
            continue;
        }

        let position = usize::from(byte);
        let target = usize::from(255 - counter);
        let value = memory[position];
        let negative = b[SamplerLayout::B_SIGN + accepted] == 1;
        set_col_bit::<P>(out, COL_ACCEPT, slot);
        if value == 1 {
            set_col_bit::<P>(out, COL_PLUS, slot);
        } else if value == -1 {
            set_col_bit::<P>(out, COL_MINUS, slot);
        }
        if negative {
            set_col_bit::<P>(out, COL_SIGN, slot);
        }
        if i64::from(b[P::SAMPLER.b_position() + accepted]) != byte_i64
            || i64::from(b[P::SAMPLER.b_v() + accepted]) != value + 1
        {
            checks.steps += 1;
        }
        let written: i64 = if negative { -1 } else { 1 };
        memory[target] += value;
        memory[position] += written - value;
        accepted += 1;
    }

    if accepted < P::TAU {
        checks.incomplete += 1;
    }
    if (0..RING_COEFFICIENTS)
        .any(|cell| memory[cell] != i64::from(a[SamplerLayout::A_CHALLENGE + cell]) - 1)
    {
        checks.challenge += 1;
    }
    checks
}

pub(crate) fn build_sampler_columns_for<P: ParamSet>(
    a: &[i16],
    b: &[i16],
    hash_words: &[dovetail_proof::field::Gf128],
    records: usize,
) -> Result<Vec<u64>, String> {
    check_sampler_extents::<P>(records, a.len(), b.len(), hash_words.len())?;
    let mut out = vec![0_u64; P::PACKED_WORDS * records];
    #[cfg(feature = "parallel")]
    let checks = out
        .par_chunks_exact_mut(P::PACKED_WORDS)
        .zip(a.par_chunks_exact(P::SAMPLER_CELLS))
        .zip(b.par_chunks_exact(P::SAMPLER_CELLS))
        .zip(hash_words.par_chunks_exact(P::HASH_WORDS))
        .map(|(((dst, a_rec), b_rec), h_rec)| build_sampler_record::<P>(a_rec, b_rec, h_rec, dst))
        .reduce(SamplerChecks::default, SamplerChecks::plus);
    #[cfg(not(feature = "parallel"))]
    let checks = out
        .chunks_exact_mut(P::PACKED_WORDS)
        .zip(a.chunks_exact(P::SAMPLER_CELLS))
        .zip(b.chunks_exact(P::SAMPLER_CELLS))
        .zip(hash_words.chunks_exact(P::HASH_WORDS))
        .map(|(((dst, a_rec), b_rec), h_rec)| build_sampler_record::<P>(a_rec, b_rec, h_rec, dst))
        .fold(SamplerChecks::default(), SamplerChecks::plus);
    if checks.total() != 0 {
        return Err(format!(
            "sampler replay check failed: bad_bytes={} accept={} steps={} slack={} incomplete={} challenge={} draw_mismatch={}",
            checks.bad_bytes,
            checks.accept,
            checks.steps,
            checks.slack,
            checks.incomplete,
            checks.challenge,
            checks.draw_mismatch,
        ));
    }
    Ok(out)
}

/// Check UseHint constraints U1-U4 on every cell of `(s, h, e, w1)`.
fn verify_usehint_cells<P: ParamSet>(
    sign: &[i8],
    step: &[i8],
    wrap: &[i8],
    high: &[i8],
) -> Result<(), String> {
    let top = i64::from(P::SET.params().high_bits_modulus()) - 1;
    let check_cell = |s: i8, d: i8, e_signed: i8, w: i8| -> bool {
        let s = i64::from(s);
        let d = i64::from(d);
        let e_signed = i64::from(e_signed);
        let w = i64::from(w);
        if !(0..=top).contains(&w) {
            return false;
        }
        if (s != 0 && s != 1) || (d != 0 && d != 2 * s - 1) || !(-1..=1).contains(&e_signed) {
            return false;
        }
        let h = i64::from(d != 0);
        let e = i64::from(e_signed != 0);
        let w0 = w & 1;
        // Check that e * (1 - 2 * w0) recovers the signed wrap e_signed.
        if e * (1 - 2 * w0) != e_signed {
            return false;
        }
        // U1: e * (1 - w0) * W = 0
        let u1 = e * (1 - w0) * w;
        // U2: e * w0 * (W - top) = 0
        let u2 = e * w0 * (w - top);
        // U3: e * w0 * (1 - h + s) = 0
        let u3 = e * w0 * (1 - h + s);
        // The canonical range check above already excludes invalid high encodings.
        u1 == 0 && u2 == 0 && u3 == 0
    };
    let ok = high.len().is_multiple_of(P::CELLS)
        && [sign, step, wrap].iter().all(|col| col.len() == high.len())
        && (0..high.len()).step_by(P::CELLS).all(|base| {
            let live_end = base + P::LIVE_CELLS;
            (base..live_end).all(|i| check_cell(sign[i], step[i], wrap[i], high[i]))
                && high[live_end..base + P::CELLS].iter().all(|&w| w == 0)
        });
    if !ok {
        return Err("UseHint U1-U4 check failed on witness cell".into());
    }
    Ok(())
}

/// Cross-check the packed `w1` entries in `H` against the
/// UseHint `high` column for every record, module, and ring coefficient.
pub(crate) fn verify_hash_w1_matches_high_for<P: ParamSet>(
    words: &[u64],
    high: &[i8],
    records: usize,
) -> Result<(), String> {
    let slice_words = records * RECORD_WORDS;
    let check_record = |record: usize| -> bool {
        {
            // Only live rows have packed high bits. Check the padding in the raw column.
            let base = record * P::CELLS;
            let live_end = base + P::LIVE_CELLS;
            let Some(dead_high) = high.get(live_end..base + P::CELLS) else {
                return false;
            };
            if dead_high.iter().any(|&w| w != 0) {
                return false;
            }
        }
        for j in 0..P::K {
            let high_base = RING_COEFFICIENTS * (j + P::BLOCKS * record);
            let cell_high = &high[high_base..high_base + RING_COEFFICIENTS];
            for (ic, &expected_i8) in cell_high.iter().enumerate() {
                let Ok(expected) = u8::try_from(expected_i8) else {
                    return false;
                };
                let base_bit = P::HIGH_PLANES * (RING_COEFFICIENTS * j + ic);
                let mut reconstructed = 0_u8;
                for h in 0..P::HIGH_PLANES {
                    let coord = base_bit + h;
                    let slice = coord / RING_COEFFICIENTS;
                    let bit_in_slice = coord % RING_COEFFICIENTS;
                    let word =
                        words[slice * slice_words + record * RECORD_WORDS + bit_in_slice / 64];
                    let bit = ((word >> (bit_in_slice % 64)) & 1) as u8;
                    reconstructed |= bit << h;
                }
                if reconstructed != expected {
                    return false;
                }
            }
        }
        true
    };
    #[cfg(feature = "parallel")]
    let ok = (0..records).into_par_iter().all(check_record);
    #[cfg(not(feature = "parallel"))]
    let ok = (0..records).all(check_record);
    if !ok {
        return Err("packed w1 bits in H slices disagree with UseHint high column".into());
    }
    Ok(())
}

/// Fill one hash slice from two adjacent binary field elements.
pub(crate) fn fill_hash_slice_for<P: ParamSet>(
    out: &mut [u64],
    h_index: usize,
    hash_words: &[dovetail_proof::field::Gf128],
) {
    for (record, dst) in out.as_chunks_mut::<RECORD_WORDS>().0.iter_mut().enumerate() {
        let base = record * P::HASH_WORDS + 2 * h_index;
        let lo = hash_words[base].limbs();
        let hi = hash_words[base + 1].limbs();
        dst[0] = lo[0];
        dst[1] = lo[1];
        dst[2] = hi[0];
        dst[3] = hi[1];
    }
}

fn check_sampler_extents<P: ParamSet>(
    records: usize,
    a: usize,
    b: usize,
    hash: usize,
) -> Result<(), String> {
    if records.checked_mul(P::SAMPLER_CELLS) != Some(a)
        || a != b
        || records.checked_mul(P::HASH_WORDS) != Some(hash)
    {
        return Err("sampler inputs must cover exactly the requested records".into());
    }
    Ok(())
}

/// Fill the sampler portion of one slice from checked, record-major column masks.
pub(crate) fn fill_sampler_slice_for<P: ParamSet>(slice: usize, dst: &mut [u64], packed: &[u64]) {
    let records = packed.chunks_exact(P::PACKED_WORDS);
    assert_eq!(records.remainder().len(), 0);
    assert_eq!(dst.len(), records.len() * RECORD_WORDS);
    let rows = dst
        .as_chunks_mut::<RECORD_WORDS>()
        .0
        .iter_mut()
        .zip(records);
    match P::LAYOUT.roster[slice].source {
        SliceSource::SamplerPair { odd, .. } => {
            // The last unpaired column occupies only the low half.
            let start = (slice - P::LAYOUT.off_sampler) * RECORD_WORDS;
            let len = if odd.is_some() {
                RECORD_WORDS
            } else {
                P::COLUMN_WORDS
            };
            for (dst, src) in rows {
                dst[..len].copy_from_slice(&src[start..start + len]);
                dst[len..].fill(0);
            }
        }
        SliceSource::SamplerPrefix { .. } => {
            let start = (slice - P::LAYOUT.off_sampler) * P::COLUMN_WORDS;
            for (dst, src) in rows {
                dst.copy_from_slice(&src[start..start + RECORD_WORDS]);
            }
        }
        SliceSource::SamplerTail { draws_per_column } => {
            let mask = (1_u64 << draws_per_column) - 1;
            for (dst, src) in rows {
                dst.fill(0);
                for (column, words) in src.chunks_exact(P::COLUMN_WORDS).enumerate() {
                    let (_, bit) = P::ROSTER.sampler_cell(column, RING_COEFFICIENTS);
                    dst[bit / 64] |= (words[RECORD_WORDS] & mask) << (bit % 64);
                }
            }
        }
        _ => {}
    }
}

mod replay_tests;
mod tests;
