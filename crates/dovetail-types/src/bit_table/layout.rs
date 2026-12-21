//! Unified ML-DSA witness bit-table layout as compile-time data.
//! Historical size annotations below describe ML-DSA-44. The selected
//! 12-round layout takes the live dimensions from the parameter-set roster.
//!
//! Table coordinates are `x = (i: 8 | t: l | slice: s)` from low to high:
//! coefficient/intra-slice bit `i in 0..256`, record index `t in 0..2^l`,
//! and slice index `slice in 0..2^s`. Each live slice holds 256 bits per
//! record (`4` packed `u64` words per record). Slices `0..S_V` form the
//! pre-challenge group `G`, slices `S_V` and `S_V + 1` form the two-slice late
//! group `V` (six 35-bit functional quotients `V` and six 23-bit residues `v`),
//! and slices `live_slices..cube_slices` are absent (zero by definition).

use crate::params::{MlDsa44, MlDsa65, MlDsa87, ParamSet, Selected};

/// Ring degree and bits per record in one slice.
pub const RING_COEFFICIENTS: usize = 256;
/// Address bits for `i in 0..256`.
pub const COEFF_BITS: usize = 8;
/// Packed `u64` words per record in one slice.
pub const RECORD_WORDS: usize = RING_COEFFICIENTS / 64;

/// ML-DSA prime modulus `q`.
pub const Q_MODULUS: u64 = 8_380_417;
/// Bits of one Keccak-f\[1600\] state.
pub const KECCAK_STATE_BITS: usize = 1600;
/// Functional quotients `V`: 6 rows, 35 signed offset-binary bits per row
/// (`[-2^34, 2^34 - 1]`, 210 bits in slice `v_slice`), plus 6 residues `v` of
/// 23 signed offset-binary bits per row (`[-2^22, 2^22 - 1]`, 138 bits in slice
/// `v_slice + 1`).
pub const QUOTIENT_ROWS: usize = 6;
pub const V_BITS_PER_ROW: usize = 35;
pub const V_TOTAL_BITS: usize = QUOTIENT_ROWS * V_BITS_PER_ROW;
pub const V_HALF_SHIFT: i64 = 1_i64 << (V_BITS_PER_ROW - 1);
pub const V_RESIDUE_BITS: usize = 23;
pub const V_RESIDUE_TOTAL_BITS: usize = QUOTIENT_ROWS * V_RESIDUE_BITS;
pub const V_RESIDUE_HALF_SHIFT: i64 = 1_i64 << (V_RESIDUE_BITS - 1);
pub const SAMPLER_BASE_COLUMNS: usize = 16;
pub const SAMPLER_PRODUCT_COLUMNS: usize = 7;
pub const SAMPLER_COLUMNS: usize = SAMPLER_BASE_COLUMNS + SAMPLER_PRODUCT_COLUMNS;
pub const V_SLICES: usize = 2;
const _: () = assert!(V_TOTAL_BITS == 210 && V_TOTAL_BITS <= RING_COEFFICIENTS);
const _: () = assert!(V_RESIDUE_TOTAL_BITS == 138 && V_RESIDUE_TOTAL_BITS <= RING_COEFFICIENTS);

pub mod mldsa44;
pub use mldsa44::*;

/// Keccak GKR cut schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashSchedule {
    /// 12-round pieces (at ML-DSA-44, 16 pieces, 14 cut states, 117 H slices, 284 live in 512).
    Rounds12,
}

impl HashSchedule {
    /// Short name for CLI, logs, and transcript domain binding.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rounds12 => "12-round",
        }
    }

    /// Stable numeric tag for transcript encoding.
    #[must_use]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Rounds12 => 12,
        }
    }

    /// Returns the static bit-table layout for this schedule and parameter set `P`.
    #[must_use]
    pub const fn layout_for<P: ParamSet>(self) -> &'static TableLayout<P> {
        match self {
            Self::Rounds12 => &P::LAYOUT,
        }
    }
}

/// Logical class of a slice in the joint bit table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceClass {
    /// Hash-source bits (`w1`, squeeze stream, `c_tilde`, Keccak cut states).
    Hash,
    /// Response `z` bit planes.
    Response,
    /// Low-part `L` bit planes.
    LowPart,
    /// Three-bit UseHint gadget planes (`s`, `h`, `e`).
    UseHint,
    /// Sampler trace columns (16 base columns and 7 two-bit address-chunk products).
    Sampler,
    /// Hint slack bits.
    Misc,
    /// Late-committed functional quotient (`V`) and residue (`v`) bits.
    Quotient,
    /// Padded absent slices above `live_slices` (zero by definition).
    Absent,
}

impl SliceClass {
    /// All slice classes in table order.
    pub const ALL: [Self; 8] = [
        Self::Hash,
        Self::Response,
        Self::LowPart,
        Self::UseHint,
        Self::Sampler,
        Self::Misc,
        Self::Quotient,
        Self::Absent,
    ];

    /// Human-readable class label.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Hash => "H",
            Self::Response => "z",
            Self::LowPart => "L",
            Self::UseHint => "UseHint",
            Self::Sampler => "sampler",
            Self::Misc => "misc",
            Self::Quotient => "V",
            Self::Absent => "absent",
        }
    }
}

/// Logical identity of one sampler bit column across the live draws of a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerColumn {
    /// Counter bit `0..6` of `ibar = 255 - i` (63 when inactive).
    CounterBit(u8),
    /// Acceptance indicator `acc`.
    Accept,
    /// Read value equals `+1` (`v+`).
    ReadPlus,
    /// Read value equals `-1` (`v-`).
    ReadMinus,
    /// Step sign bit `sigma`.
    Sign,
    /// Carry slack bit `0..6` of `slk`.
    SlackBit(u8),
    /// Two-bit draw-byte chunk product `q_c = b_{2c} * b_{2c+1}`, `c in 0..4`.
    DrawChunkProduct(u8),
    /// Two-bit counter chunk product `r_c = ibar_{2c} * ibar_{2c+1}`, `c in 0..3`.
    CounterChunkProduct(u8),
}

/// Ordered roster of the 23 sampler columns (16 base + 7 two-bit chunk products).
pub const SAMPLER_COLUMN_ROSTER: [SamplerColumn; SAMPLER_COLUMNS] = [
    SamplerColumn::CounterBit(0),
    SamplerColumn::CounterBit(1),
    SamplerColumn::CounterBit(2),
    SamplerColumn::CounterBit(3),
    SamplerColumn::CounterBit(4),
    SamplerColumn::CounterBit(5),
    SamplerColumn::Accept,
    SamplerColumn::ReadPlus,
    SamplerColumn::ReadMinus,
    SamplerColumn::Sign,
    SamplerColumn::SlackBit(0),
    SamplerColumn::SlackBit(1),
    SamplerColumn::SlackBit(2),
    SamplerColumn::SlackBit(3),
    SamplerColumn::SlackBit(4),
    SamplerColumn::SlackBit(5),
    SamplerColumn::DrawChunkProduct(0),
    SamplerColumn::DrawChunkProduct(1),
    SamplerColumn::DrawChunkProduct(2),
    SamplerColumn::DrawChunkProduct(3),
    SamplerColumn::CounterChunkProduct(0),
    SamplerColumn::CounterChunkProduct(1),
    SamplerColumn::CounterChunkProduct(2),
];

/// Exact witness source of one slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceSource {
    /// Hash-source bits `[256 * h_index, 256 * h_index + live_bits)` per record.
    HashBits { h_index: usize },
    /// Bit `bit in 0..18` of response polynomial `module in 0..4`.
    ResponseBit { module: usize, bit: usize },
    /// Bit `bit in 0..17` of low-part polynomial `module in 0..4`.
    LowPartBit { module: usize, bit: usize },
    /// Sign bit `s` of UseHint for `module in 0..4`.
    UseHintSign { module: usize },
    /// Hint bit `h` of UseHint for `module in 0..4`.
    UseHintHint { module: usize },
    /// Wrap bit `e` of UseHint for `module in 0..4`.
    UseHintWrap { module: usize },
    /// Up to two sampler columns packed at `i in 0..128` (`even`) and `i in 128..256` (`odd`).
    SamplerPair {
        even: SamplerColumn,
        odd: Option<SamplerColumn>,
    },
    /// Draws 0..256 of one column, in coefficient order.
    SamplerPrefix { column: SamplerColumn },
    /// At bit `i`, column `i / draws_per_column`, draw `256 + i % draws_per_column`.
    SamplerTail { draws_per_column: usize },
    /// All-zero committed slice immediately before the late pair.
    Alignment,
    /// Hint slack bits `0..7` at `i in 0..7`.
    HintSlack,
    /// Six 35-bit functional quotients `V` at `i in 0..210` (slice `v_slice`).
    QuotientBits,
    /// Six 23-bit residues `v` at `i in 0..138` (slice `v_slice + 1`).
    ResidueBits,
    /// Absent padding slice above `live_slices`, zero everywhere.
    Absent,
}

/// Complete compile-time descriptor of one slice in the cube.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceDescriptor {
    /// Zero-based slice index in `0..cube_slices`.
    pub index: usize,
    /// Slice class.
    pub class: SliceClass,
    /// Exact witness source for this slice.
    pub source: SliceSource,
    /// Number of payload bits per record inside this slice (`<= 256`; remainder are zero fillers).
    pub payload_bits_per_record: usize,
}

/// Complete static layout of the unified bit table for one hash schedule.
#[derive(Clone, Copy, Debug)]
pub struct TableLayout<P: ParamSet = Selected> {
    pub(super) marker: core::marker::PhantomData<P>,
    pub schedule: HashSchedule,
    pub h_bits: usize,
    pub h_slices: usize,
    pub h_cube_slice_bits: usize,
    pub off_z: usize,
    pub off_l: usize,
    pub off_uh: usize,
    pub off_sampler: usize,
    pub off_misc: usize,
    pub v_slice: usize,
    pub live_slices: usize,
    pub slice_bits: usize,
    pub cube_slices: usize,
    pub roster: &'static [SliceDescriptor],
}

impl<P: ParamSet> TableLayout<P> {
    /// First required zero bit in a committed slice with filler.
    /// Absent slices above the committed table have no filler window.
    #[must_use]
    pub const fn filler_window(&self, slice: usize) -> Option<(usize, usize)> {
        if slice < self.live_slices {
            let first = self.roster[slice].payload_bits_per_record;
            if first < RING_COEFFICIENTS {
                return Some((slice, first));
            }
        }
        None
    }

    /// Total cube variables `d_U = 8 + log2(records) + slice_bits`.
    #[must_use]
    pub const fn log_n(&self, log_records: usize) -> usize {
        COEFF_BITS + log_records + self.slice_bits
    }

    /// Slice index of the 23-bit residue slice (`v_slice + 1`).
    #[must_use]
    pub const fn v_res_slice(&self) -> usize {
        self.v_slice + 1
    }

    /// Aligned pair index `v_slice / 2` of the 2-slice late group `{v_slice, v_slice + 1}`.
    #[must_use]
    pub const fn v_pair_index(&self) -> usize {
        self.v_slice / 2
    }

    /// Number of live slices in the pre-challenge group `G` (`0..v_slice`).
    #[must_use]
    pub const fn g_slices(&self) -> usize {
        self.v_slice
    }

    /// Number of absent padding slices (`cube_slices - live_slices`).
    #[must_use]
    pub const fn absent_slices(&self) -> usize {
        self.cube_slices - self.live_slices
    }

    /// Total packed `u64` words across the full padded cube.
    #[must_use]
    pub const fn total_words(&self, records: usize) -> usize {
        self.cube_slices * records * RECORD_WORDS
    }

    /// Packed `u64` words across all live slices (`G` and `V`).
    #[must_use]
    pub const fn live_words(&self, records: usize) -> usize {
        self.live_slices * records * RECORD_WORDS
    }

    /// First slice of `s` (UseHint sign bit).
    #[must_use]
    pub const fn off_s(&self) -> usize {
        self.off_uh
    }

    /// First slice of `h` (UseHint hint bit).
    #[must_use]
    pub const fn off_h(&self) -> usize {
        self.off_uh + P::K
    }

    /// First slice of `e` (UseHint wrap bit).
    #[must_use]
    pub const fn off_e(&self) -> usize {
        self.off_uh + 2 * P::K
    }

    /// Slice index for bit `bit` of response module `module`.
    #[must_use]
    pub const fn z_slice(&self, module: usize, bit: usize) -> usize {
        self.off_z + module * P::RESPONSE_PLANES + bit
    }

    /// Slice index for bit `bit` of low-part module `module`.
    #[must_use]
    pub const fn l_slice(&self, module: usize, bit: usize) -> usize {
        self.off_l + module * P::LOW_PLANES + bit
    }

    /// Slice range `(start, end)` of a slice class.
    #[must_use]
    pub const fn class_range(&self, class: SliceClass) -> (usize, usize) {
        match class {
            SliceClass::Hash => (0, self.h_slices),
            SliceClass::Response => (self.off_z, self.off_l),
            SliceClass::LowPart => (self.off_l, self.off_uh),
            SliceClass::UseHint => (self.off_uh, self.off_sampler),
            SliceClass::Sampler => (self.off_sampler, self.off_misc),
            SliceClass::Misc => (self.off_misc, self.v_slice),
            SliceClass::Quotient => (self.v_slice, self.live_slices),
            SliceClass::Absent => (self.live_slices, self.cube_slices),
        }
    }

    /// Total payload bits per record summed over all live slices.
    #[must_use]
    pub const fn payload_bits_per_record(&self) -> usize {
        let mut total = 0;
        let mut i = 0;
        while i < self.live_slices {
            total += self.roster[i].payload_bits_per_record;
            i += 1;
        }
        total
    }
}

pub(crate) const fn build_roster<P: ParamSet, const CUBE: usize>(
    h_bits: usize,
) -> [SliceDescriptor; CUBE] {
    const fn sampler_descriptor<P: ParamSet>(rel: usize) -> (SliceClass, SliceSource, usize) {
        if P::ROSTER.squeeze_blocks == 1 {
            let even_col = 2 * rel;
            let odd_col = even_col + 1;
            let odd = if odd_col < SAMPLER_COLUMNS {
                Some(SAMPLER_COLUMN_ROSTER[odd_col])
            } else {
                None
            };
            let payload = if odd.is_some() {
                RING_COEFFICIENTS
            } else {
                P::LIVE_DRAWS
            };
            (
                SliceClass::Sampler,
                SliceSource::SamplerPair {
                    even: SAMPLER_COLUMN_ROSTER[even_col],
                    odd,
                },
                payload,
            )
        } else if rel < SAMPLER_COLUMNS {
            let column = SAMPLER_COLUMN_ROSTER[rel];
            (
                SliceClass::Sampler,
                SliceSource::SamplerPrefix { column },
                RING_COEFFICIENTS,
            )
        } else {
            let draws_per_column = P::LIVE_DRAWS - RING_COEFFICIENTS;
            (
                SliceClass::Sampler,
                SliceSource::SamplerTail { draws_per_column },
                SAMPLER_COLUMNS * draws_per_column,
            )
        }
    }

    let r = P::ROSTER;
    let h_slices = r.response - r.hash;
    let off_z = r.response;
    let off_l = r.low;
    let off_uh = r.sign;
    let off_h = r.hint;
    let off_e = r.wrap;
    let off_sampler = r.sampler;
    let off_misc = r.slack;
    let v_slice = r.quotient;
    assert!(r.used <= CUBE);

    let mut out = [SliceDescriptor {
        index: 0,
        class: SliceClass::Absent,
        source: SliceSource::Absent,
        payload_bits_per_record: 0,
    }; CUBE];

    let mut index = 0;
    while index < CUBE {
        let (class, source, payload_bits_per_record) = if index < h_slices {
            let start = index * RING_COEFFICIENTS;
            let rem = h_bits - start;
            let payload = if rem < RING_COEFFICIENTS {
                rem
            } else {
                RING_COEFFICIENTS
            };
            (
                SliceClass::Hash,
                SliceSource::HashBits { h_index: index },
                payload,
            )
        } else if index < off_l {
            let rel = index - off_z;
            (
                SliceClass::Response,
                SliceSource::ResponseBit {
                    module: rel / P::RESPONSE_PLANES,
                    bit: rel % P::RESPONSE_PLANES,
                },
                RING_COEFFICIENTS,
            )
        } else if index < off_uh {
            let rel = index - off_l;
            (
                SliceClass::LowPart,
                SliceSource::LowPartBit {
                    module: rel / P::LOW_PLANES,
                    bit: rel % P::LOW_PLANES,
                },
                RING_COEFFICIENTS,
            )
        } else if index < off_h {
            (
                SliceClass::UseHint,
                SliceSource::UseHintSign {
                    module: index - off_uh,
                },
                RING_COEFFICIENTS,
            )
        } else if index < off_e {
            (
                SliceClass::UseHint,
                SliceSource::UseHintHint {
                    module: index - off_h,
                },
                RING_COEFFICIENTS,
            )
        } else if index < off_sampler {
            (
                SliceClass::UseHint,
                SliceSource::UseHintWrap {
                    module: index - off_e,
                },
                RING_COEFFICIENTS,
            )
        } else if index < off_misc {
            let rel = index - off_sampler;
            sampler_descriptor::<P>(rel)
        } else if index == off_misc {
            (SliceClass::Misc, SliceSource::HintSlack, P::SLACK_BITS)
        } else if index == v_slice {
            (
                SliceClass::Quotient,
                SliceSource::QuotientBits,
                V_TOTAL_BITS,
            )
        } else if index == v_slice + 1 {
            (
                SliceClass::Quotient,
                SliceSource::ResidueBits,
                V_RESIDUE_TOTAL_BITS,
            )
        } else {
            (SliceClass::Absent, SliceSource::Absent, 0)
        };
        out[index] = SliceDescriptor {
            index,
            class,
            source,
            payload_bits_per_record,
        };
        index += 1;
    }
    // The alignment slice shares the zero payload of padding, but belongs to G.
    if r.alignment < v_slice {
        let alignment = &mut out[r.alignment];
        alignment.class = SliceClass::Misc;
        alignment.source = SliceSource::Alignment;
    }
    out
}

pub use self::SELECTED_LAYOUT as OPENING_LAYOUT;

pub const SELECTED_LAYOUT: TableLayout = Selected::LAYOUT;

impl<P: ParamSet> TableLayout<P> {
    pub(crate) const fn new(roster: &'static [SliceDescriptor]) -> Self {
        let r = P::ROSTER;
        Self {
            marker: core::marker::PhantomData,
            schedule: HashSchedule::Rounds12,
            h_bits: r.hash_bits,
            h_slices: r.response - r.hash,
            h_cube_slice_bits: (r.response - r.hash).next_power_of_two().ilog2() as usize,
            off_z: r.response,
            off_l: r.low,
            off_uh: r.sign,
            off_sampler: r.sampler,
            off_misc: r.slack,
            v_slice: r.quotient,
            live_slices: r.used,
            slice_bits: r.cube.ilog2() as usize,
            cube_slices: r.cube,
            roster,
        }
    }
}

const fn check_layout<P: ParamSet>() {
    let t = &P::LAYOUT;
    let r = &P::ROSTER;
    assert!(matches!(t.schedule, HashSchedule::Rounds12));
    let resolved = t.schedule.layout_for::<P>();
    assert!(resolved.h_bits == t.h_bits && resolved.live_slices == t.live_slices);
    assert!(resolved.cube_slices == t.cube_slices);
    // Sparse F5 reads one slice. The paired layout indexes it from bit zero.
    let sign_start = P::SIGN_BITS_OFFSET % RING_COEFFICIENTS;
    assert!(sign_start + P::TAU <= RING_COEFFICIENTS);
    assert!(r.squeeze_blocks != 1 || sign_start == 0);
    assert!(t.h_bits == r.hash_bits && t.h_slices == r.response - r.hash);
    assert!(t.z_slice(r.l - 1, r.response_planes - 1) + 1 == r.low);
    assert!(t.l_slice(r.k - 1, r.low_planes - 1) + 1 == r.sign);
    assert!(t.off_s() == r.sign && t.off_h() == r.hint && t.off_e() == r.wrap);
    assert!(t.v_slice.is_multiple_of(2) && t.v_res_slice() == r.residue);
    assert!(t.live_slices == r.used && t.cube_slices == r.cube && t.roster.len() == r.cube);

    let mut end = 0;
    let mut c = 0;
    while c < SliceClass::ALL.len() {
        let class = SliceClass::ALL[c];
        let (start, next) = t.class_range(class);
        assert!(start == end && start < next);
        while end < next {
            let d = &t.roster[end];
            assert!(d.index == end && d.class as usize == class as usize);
            let payload = d.payload_bits_per_record;
            assert!(payload <= RING_COEFFICIENTS);
            if end < r.used {
                let filler = match t.filler_window(end) {
                    Some((slice, first)) => {
                        assert!(slice == end && first < RING_COEFFICIENTS);
                        RING_COEFFICIENTS - first
                    }
                    None => 0,
                };
                assert!(payload + filler == RING_COEFFICIENTS);
            } else {
                assert!(payload == 0 && t.filler_window(end).is_none());
            }
            end += 1;
        }
        c += 1;
    }
    assert!(end == r.cube);
}

const _: () = {
    check_layout::<MlDsa44>();
    check_layout::<MlDsa65>();
    check_layout::<MlDsa87>();
};

#[cfg(test)]
mod tests {
    use super::mldsa44::{
        CUBE_SLICES_ROUNDS_12, H_SLICES_ROUNDS_12, LAYOUT_ROUNDS_12, LIVE_SLICES_ROUNDS_12,
        L_SLICES, MISC_SLICES, SAMPLER_SLICES, USEHINT_SLICES, Z_SLICES,
    };
    use super::*;
    use crate::bit_table::draw_addresses::{draw_byte_bit, sign_word_base};
    use crate::bit_table::live_support::F1Family;
    use crate::bit_table::test_layout::{wide_layout, LAYOUT_65, LAYOUT_87};
    use dovetail_mldsa::ParameterSet;

    #[test]
    fn largest_packed_cube_has_33_address_bits() {
        fn check<P: ParamSet>() {
            assert_eq!(P::LAYOUT.log_n(crate::MAX_RECORDS.ilog2() as usize), 33);
            assert_eq!(P::LAYOUT.total_words(crate::MAX_RECORDS), 1 << 27);
        }
        check::<MlDsa44>();
        check::<MlDsa65>();
        check::<MlDsa87>();
    }

    #[test]
    fn layout_roster_matches_12_round_schedule() {
        let layout = HashSchedule::Rounds12.layout_for::<MlDsa44>();
        assert_eq!(layout.h_slices, H_SLICES_ROUNDS_12);
        assert_eq!(layout.live_slices, LIVE_SLICES_ROUNDS_12);
        assert_eq!(layout.cube_slices, CUBE_SLICES_ROUNDS_12);
        assert_eq!(layout.absent_slices(), 228);
        assert_eq!(layout.log_n(15), 32);
        assert_eq!(layout.roster.len(), 512);

        let mut counts = [0_usize; 8];
        for (idx, desc) in layout.roster.iter().enumerate() {
            assert_eq!(desc.index, idx);
            let pos = SliceClass::ALL
                .iter()
                .position(|&c| c == desc.class)
                .unwrap();
            counts[pos] += 1;
            if desc.class == SliceClass::Absent {
                assert_eq!(desc.source, SliceSource::Absent);
                assert_eq!(desc.payload_bits_per_record, 0);
            } else {
                assert!(desc.payload_bits_per_record > 0 && desc.payload_bits_per_record <= 256);
            }
        }
        assert_eq!(counts[0], layout.h_slices);
        assert_eq!(counts[1], Z_SLICES);
        assert_eq!(counts[2], L_SLICES);
        assert_eq!(counts[3], USEHINT_SLICES);
        assert_eq!(counts[4], SAMPLER_SLICES);
        assert_eq!(counts[5], MISC_SLICES);
        assert_eq!(counts[6], V_SLICES);
        assert_eq!(counts[7], layout.absent_slices());
    }

    #[test]
    fn marker_layout_matches_the_44_static_layout() {
        let t = &MlDsa44::LAYOUT;
        let old = &LAYOUT_ROUNDS_12;
        assert_eq!(t.schedule, old.schedule);
        assert_eq!(t.h_bits, old.h_bits);
        assert_eq!(t.h_slices, old.h_slices);
        assert_eq!(t.h_cube_slice_bits, old.h_cube_slice_bits);
        assert_eq!(t.off_z, old.off_z);
        assert_eq!(t.off_l, old.off_l);
        assert_eq!(t.off_uh, old.off_uh);
        assert_eq!(t.off_sampler, old.off_sampler);
        assert_eq!(t.off_misc, old.off_misc);
        assert_eq!(t.v_slice, old.v_slice);
        assert_eq!(t.live_slices, old.live_slices);
        assert_eq!(t.slice_bits, old.slice_bits);
        assert_eq!(t.cube_slices, old.cube_slices);
        assert_eq!(t.roster.len(), 512);
        for slice in 0..512 {
            assert_eq!(t.roster[slice], old.roster[slice], "slice {slice}");
        }

        // Supply one fewer source bit to the marker builder with all starts fixed.
        const SHORT: [SliceDescriptor; 512] =
            build_roster::<MlDsa44, 512>(MlDsa44::LAYOUT.h_bits - 1);
        assert_ne!(SHORT[t.h_slices - 1], old.roster[t.h_slices - 1]);
    }

    #[test]
    fn wide_layouts_realise_the_expected_geometry() {
        check_geometry::<MlDsa65>();
        check_geometry::<MlDsa87>();
    }

    fn check_geometry<P: ParamSet>() {
        let expected = wide_layout::<P>();
        let ends = expected.ends;
        let counts = expected.counts;

        let t = HashSchedule::Rounds12.layout_for::<P>();
        assert_eq!(t.h_bits, expected.hash_bits);
        assert_eq!(P::SET.params().c_tilde_bytes() * 8, expected.seed_bits);
        let r = &P::ROSTER;
        assert_eq!((r.k, r.l), (expected.k, expected.l));
        let sampler = (SAMPLER_COLUMNS, r.live_draws, r.squeeze_blocks);
        assert_eq!(sampler, (23, 264, 2));
        let alignment = t
            .roster
            .iter()
            .position(|d| d.source == SliceSource::Alignment)
            .unwrap();
        let actual = [
            t.off_z,
            t.off_l,
            t.off_s(),
            t.off_h(),
            t.off_e(),
            t.off_sampler,
            t.off_misc,
            alignment,
            t.v_slice,
            t.v_res_slice(),
            t.live_slices,
            t.cube_slices,
        ];
        assert_eq!(actual, ends);
        let mut start = t.class_range(SliceClass::Hash).0;
        assert_eq!(start, 0);
        for (end, count) in actual.into_iter().zip(counts) {
            assert_eq!(end - start, count);
            start = end;
        }
        assert_eq!(t.h_slices, ends[0]);
        assert_eq!((t.h_cube_slice_bits, t.slice_bits), (8, 9));
        assert_eq!(t.filler_window(alignment), Some((alignment, 0)));
        // Reusing the 44 builder's slack + 1 quotient would skip the alignment.
        assert_ne!(t.off_misc + 1, ends[8]);
    }

    #[test]
    fn wide_sampler_tail_slice_has_184_payload_bits() {
        check_tail::<MlDsa65>();
        check_tail::<MlDsa87>();
    }

    fn check_tail<P: ParamSet>() {
        let t = &P::LAYOUT;
        let tail = t.off_sampler + 23;
        let d = &t.roster[tail];
        assert_eq!(tail + 1, t.off_misc);
        let draws_per_column = 8;
        assert_eq!(d.source, SliceSource::SamplerTail { draws_per_column });
        assert_eq!(d.payload_bits_per_record, 184);
        assert_eq!(t.filler_window(tail), Some((tail, 184)));
        // Treating the tail as another full column would admit bit 184.
        assert!(!owns_cell(d, SliceClass::Sampler, 184));
        assert!(owns_cell(d, SliceClass::Sampler, 183));
    }

    fn owns_cell(d: &SliceDescriptor, class: SliceClass, bit: usize) -> bool {
        d.class == class && bit < d.payload_bits_per_record
    }

    fn visit<P: ParamSet>(
        seen: &mut [[bool; RING_COEFFICIENTS]],
        cell: (usize, usize),
        class: SliceClass,
    ) -> SliceSource {
        let (slice, bit) = cell;
        let d = &P::LAYOUT.roster[slice];
        assert!(owns_cell(d, class, bit), "{class:?} at {cell:?}");
        assert!(!seen[slice][bit], "duplicate {cell:?}");
        seen[slice][bit] = true;
        d.source
    }

    fn visit_f1<P: ParamSet>(seen: &mut [[bool; RING_COEFFICIENTS]]) {
        use SliceClass::{LowPart, Response, UseHint};
        use SliceSource::{LowPartBit, ResponseBit, UseHintHint, UseHintSign, UseHintWrap};

        let r = &P::ROSTER;
        for family in [
            F1Family::Response,
            F1Family::Low,
            F1Family::Sign,
            F1Family::Hint,
            F1Family::Tuple,
        ] {
            for module in 0..r.f1_modules(family) {
                for bit in 0..r.f1_planes(family) {
                    let slice = r.f1_slice(family, module, bit);
                    let (class, source) = match family {
                        F1Family::Response => (Response, ResponseBit { module, bit }),
                        F1Family::Low => (LowPart, LowPartBit { module, bit }),
                        F1Family::Sign => (UseHint, UseHintSign { module }),
                        F1Family::Hint => (UseHint, UseHintHint { module }),
                        F1Family::Tuple => (UseHint, UseHintWrap { module }),
                    };
                    for i in 0..RING_COEFFICIENTS {
                        assert_eq!(visit::<P>(seen, (slice, i), class), source);
                    }
                }
            }
        }
    }

    fn visit_hash_inputs<P: ParamSet>(seen: &mut [[bool; RING_COEFFICIENTS]]) {
        let r = &P::ROSTER;
        let mut hash_cell = |cell: (usize, usize)| {
            let source = visit::<P>(seen, cell, SliceClass::Hash);
            assert_eq!(source, SliceSource::HashBits { h_index: cell.0 });
        };
        for module in 0..r.f2_modules() {
            for i in 0..RING_COEFFICIENTS {
                for bit in 0..r.high_planes {
                    hash_cell(r.f2_cell(module, i, bit));
                }
            }
        }
        let set = P::SET;
        for draw in 0..r.live_draws {
            for bit in 0..8 {
                let address = draw_byte_bit(set, draw, bit);
                hash_cell((address / RING_COEFFICIENTS, address % RING_COEFFICIENTS));
            }
        }
        for bit in 0..64 {
            let address = sign_word_base(set) + bit;
            let cell = (address / RING_COEFFICIENTS, address % RING_COEFFICIENTS);
            let d = &P::LAYOUT.roster[cell.0];
            assert!(owns_cell(d, SliceClass::Hash, cell.1));
            if bit < P::TAU {
                hash_cell(cell);
            }
        }
    }

    fn visit_sampler<P: ParamSet>(seen: &mut [[bool; RING_COEFFICIENTS]]) {
        let r = &P::ROSTER;
        for (column, &name) in SAMPLER_COLUMN_ROSTER.iter().enumerate() {
            for draw in 0..r.live_draws {
                let cell = r.sampler_cell(column, draw);
                let source = visit::<P>(seen, cell, SliceClass::Sampler);
                if P::SET == ParameterSet::MlDsa44 {
                    let SliceSource::SamplerPair { even, odd } = source else {
                        panic!("expected a column pair at {cell:?}");
                    };
                    let owner = if cell.1 < 128 { Some(even) } else { odd };
                    assert_eq!((owner, cell.1 % 128), (Some(name), draw));
                } else if draw < 256 {
                    assert_eq!(source, SliceSource::SamplerPrefix { column: name });
                    assert_eq!(cell, (r.sampler + column, draw));
                } else {
                    let draws_per_column = 8;
                    assert_eq!(source, SliceSource::SamplerTail { draws_per_column });
                    let bit = draws_per_column * column + (draw - 256);
                    assert_eq!(cell, (r.sampler + 23, bit));
                }
            }
        }
    }

    #[test]
    fn layouts_agree_with_the_live_address_visitor() {
        check_visitor::<MlDsa44>();
        check_visitor::<MlDsa65>();
        check_visitor::<MlDsa87>();
    }

    fn check_visitor<P: ParamSet>() {
        let r = &P::ROSTER;
        let t = &P::LAYOUT;
        let mut seen = vec![[false; RING_COEFFICIENTS]; r.cube];
        visit_f1::<P>(&mut seen);
        visit_hash_inputs::<P>(&mut seen);
        visit_sampler::<P>(&mut seen);

        // F6 revisits the F1 hint planes and also uses every slack bit.
        for module in 0..r.k {
            assert!(seen[r.hint + module].iter().all(|&used| used));
        }
        for bit in 0..=P::SET.params().omega().ilog2() as usize {
            let tag = visit::<P>(&mut seen, (r.slack, bit), SliceClass::Misc);
            assert_eq!(tag, SliceSource::HintSlack);
        }
        for (slice, width, tag) in [
            (r.quotient, V_TOTAL_BITS, SliceSource::QuotientBits),
            (r.residue, V_RESIDUE_TOTAL_BITS, SliceSource::ResidueBits),
        ] {
            for bit in 0..width {
                assert_eq!(
                    visit::<P>(&mut seen, (slice, bit), SliceClass::Quotient),
                    tag
                );
            }
        }
        // F8 overlaps F2/F4/F5 and also weights the last hash slice's filler.
        let (start, end) = t.class_range(SliceClass::Hash);
        for (d, row) in t.roster[start..end].iter().zip(&mut seen[start..end]) {
            let h_index = d.index;
            assert_eq!(d.class, SliceClass::Hash);
            assert_eq!(d.source, SliceSource::HashBits { h_index });
            let remaining = r.hash_bits - h_index * RING_COEFFICIENTS;
            assert_eq!(d.payload_bits_per_record, remaining.min(RING_COEFFICIENTS));
            assert!(row[d.payload_bits_per_record..].iter().all(|&used| !used));
            row.fill(true);
        }
        for (d, row) in t.roster.iter().zip(&seen) {
            assert_eq!(r.is_late(d.index), d.class == SliceClass::Quotient);
            if d.index >= r.used {
                assert_eq!(d.source, SliceSource::Absent);
            }
            for (bit, &used) in row.iter().enumerate() {
                let weighted = d.index < r.response || bit < d.payload_bits_per_record;
                assert_eq!(used, weighted, "slice {}, bit {bit}", d.index);
            }
        }
        // Shortening a full response slice would exclude its last F1 coefficient.
        let short = SliceDescriptor {
            payload_bits_per_record: RING_COEFFICIENTS - 1,
            ..t.roster[r.response]
        };
        let last = RING_COEFFICIENTS - 1;
        assert!(!owns_cell(&short, SliceClass::Response, last));
    }

    #[test]
    fn filler_windows_match_the_schedule() {
        check_windows::<MlDsa44>(&[(116, 192), (280, 128), (281, 7), (282, 210), (283, 138)]);
        check_windows::<MlDsa65>(&LAYOUT_65.fillers);
        check_windows::<MlDsa87>(&LAYOUT_87.fillers);
    }

    fn check_windows<P: ParamSet>(expected: &[(usize, usize)]) {
        let t = &P::LAYOUT;
        let windows = (0..t.cube_slices).filter_map(|slice| t.filler_window(slice));
        assert!(windows.eq(expected.iter().copied()));
        // A full final hash slice would drop the first window.
        assert_eq!(t.filler_window(t.h_slices - 1), Some(expected[0]));
    }
}
