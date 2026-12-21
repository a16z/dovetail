//! Record layout and dimensions of the two sampler tables.
use super::invalid;
use crate::batch_layout::Column;
use akita_error::AkitaError;
use dovetail_proof::field::Ext2;
pub const CAP: usize = 128;
pub const TAU: usize = 39;
pub const FIRST: i64 = 217;
pub const OUTPUT_BYTES: usize = 136;
// Fixed offsets of the sub-columns in a record's block of 1024 cells of each
// table. Cells A[768:896] and B[256:1024] are unused and zero.
/// Each record's challenge cells, `c + 1`, start A's record block; the batch
/// checks them against its private challenge when it takes the sampler tables.
pub(crate) const A_CHALLENGE: usize = 0;
/// The time of the last write to each challenge cell, `phi`.
pub(super) const A_LAST: usize = 256;
/// The accept bit `a` of each candidate.
pub(super) const A_ACCEPT: usize = 512;
/// The scan's auxiliary byte `g`: the slack of the comparison of a candidate
/// with its bound, relations (Z2) and (Z3).
pub(super) const A_AUX: usize = 640;
/// The candidate byte `d`.
pub(super) const A_DRAW: usize = 896;
/// The sign bit of each step, in chronological order.
pub(super) const B_SIGN: usize = 0;
/// The value read at each step plus one, `v1`.
pub(super) const B_V: usize = 64;
/// The time read at each step, `theta`: the time of the latest write to the
/// step's position.
pub(super) const B_TIME: usize = 128;
/// The position `J` of each step.
pub(super) const B_POSITION: usize = 192;
/// Step slots per record; steps `TAU..STEPS` are padding.
pub const STEPS: usize = 64;

/// Bits per byte. Set-independent.
const BITS_PER_BYTE: usize = 8;
/// Bytes per 64-bit Keccak sponge lane. Set-independent.
const BYTES_PER_LANE: usize = 8;
/// Sign bytes read first by FIPS 204 Algorithm 29 (`SampleInBall`), yielding
/// 64 sign bits. Set-independent.
pub const SIGN_BYTES: usize = 8;
/// Total sign bits in the 8-byte sign word of `SampleInBall`. Set-independent.
pub const SIGN_BITS_TOTAL: usize = SIGN_BYTES * BITS_PER_BYTE;
/// Maximum challenge weight `tau` supported by the 6-bit counters and time keys.
const MAX_TAU: usize = SIGN_BITS_TOTAL - 1;
/// Bits per SHAKE-256 sponge rate block (`OUTPUT_BYTES * 8 = 1088`). Set-independent.
pub const SHAKE256_RATE_BITS: usize = OUTPUT_BYTES * BITS_PER_BYTE;
/// Length in bits of the SHAKE-256 `1111` domain suffix plus the first `1` of
/// `pad10*1`. Set-independent.
pub const SHAKE_PAD_PREFIX_BITS: usize = 5;
/// Minimum sampler squeeze-block count supported by [`SamplerLayout`].
pub const MIN_SQUEEZE_BLOCKS: usize = 1;
/// Maximum sampler squeeze-block count supported by [`SamplerLayout`].
pub const MAX_SQUEEZE_BLOCKS: usize = 2;
/// Slabs in the sampler byte range family (`g` and `d`).
const BYTE_SLABS: usize = 2;
/// Live memory-forest slots per active step: read, move, and sign write.
const MEMORY_LIVE_STEP_ROLES: usize = 3;
/// Step-slot quarters in the memory forest half: read, move, sign write, and
/// one unused quarter.
const MEMORY_STEP_QUARTERS: usize = 4;
/// Total degree of each memory denominator in `(alpha, epsilon)` (except step 0's move).
const MEMORY_DENOM_DEGREE: usize = 2;
/// Base terms of the sampler zero-check (`(Z1)` to `(Z8)` in `memory.rs`).
const BASE_ZERO_CHECK_TERMS: usize = 8;
/// Additional zero-check term forcing `a_k = 0` on candidate padding slots.
const PADDING_CANDIDATE_TERMS: usize = 1;

/// Parameter-generic `SampleInBall` relation layout over the ML-DSA parameter
/// set and the SHAKE-256 squeeze-block count (1 or 2).
///
/// Together the two content claims read all 64 sign bits in `SamplerB`.
/// The live step mask excludes padding steps `tau..64` from the forest.
/// Forcing those sign cells to zero would discard stream bits.
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct SamplerLayout {
    set: dovetail_mldsa::ParameterSet,
    squeeze_blocks: usize,
}

impl SamplerLayout {
    /// Sign bytes preceding candidate draws (always 8).
    pub const SIGN_BYTES: usize = SIGN_BYTES;
    /// Offset of the challenge cells `c + 1` in table A (always 0).
    pub const A_CHALLENGE: usize = A_CHALLENGE;
    /// Offset of the last-write times `phi` in table A (always 256).
    pub const A_LAST: usize = crate::batch_layout::RING;
    /// Offset of the accept bits `a` in table A (always 512).
    pub const A_ACCEPT: usize = Self::A_LAST + crate::batch_layout::RING;
    /// Offset of the sign bits `sigma` in table B (always 0).
    pub const B_SIGN: usize = B_SIGN;

    /// Construct the default sampler layout for `set` using
    /// [`dovetail_mldsa::ParameterSet::challenge_blocks`]: 1 squeeze block
    /// for ML-DSA-44 and 2 squeeze blocks for ML-DSA-65 and ML-DSA-87.
    #[inline]
    #[must_use]
    pub const fn for_set(set: dovetail_mldsa::ParameterSet) -> Self {
        Self {
            set,
            squeeze_blocks: set.challenge_blocks(),
        }
    }

    /// ML-DSA parameter set of this layout.
    #[inline]
    #[must_use]
    pub const fn parameter_set(self) -> dovetail_mldsa::ParameterSet {
        self.set
    }

    /// Number of SHAKE-256 squeeze blocks (1 or 2).
    #[inline]
    #[must_use]
    pub const fn squeeze_blocks(self) -> usize {
        self.squeeze_blocks
    }

    /// Challenge Hamming weight `tau` (FIPS 204 Table 1): 39, 49, or 60.
    #[inline]
    #[must_use]
    pub const fn tau(self) -> usize {
        self.set.params().tau() as usize
    }

    /// First Fisher-Yates target index `256 - tau` (FIPS 204 Algorithm 29):
    /// 217, 207, or 196; also the count of public initial memory triples.
    #[inline]
    #[must_use]
    pub const fn first(self) -> i64 {
        (crate::batch_layout::RING as u32 - self.set.params().tau()) as i64
    }

    /// Sign bits consumed from the 64-bit sign word: `tau` of 64.
    #[inline]
    #[must_use]
    pub const fn sign_bits_used(self) -> usize {
        self.tau()
    }

    /// Unused trailing sign bits in the 64-bit sign word: `64 - tau`.
    #[inline]
    #[must_use]
    pub const fn sign_bits_unused(self) -> usize {
        SIGN_BITS_TOTAL - self.sign_bits_used()
    }

    /// Squeezed output bytes from SHAKE-256: `squeeze_blocks * 136` (136 or 272).
    #[inline]
    #[must_use]
    pub const fn output_bytes(self) -> usize {
        self.squeeze_blocks * OUTPUT_BYTES
    }

    /// Candidate bytes available after the 8 sign bytes (the rejection cap):
    /// 128 for 1 block, 264 for 2 blocks.
    #[inline]
    #[must_use]
    pub const fn cap(self) -> usize {
        self.output_bytes() - SIGN_BYTES
    }

    /// Power-of-two candidate subcolumn width holding [`Self::cap`]: 128 for
    /// 1 block, 512 for 2 blocks.
    #[inline]
    #[must_use]
    pub const fn candidate_slots(self) -> usize {
        self.cap().next_power_of_two()
    }

    /// Padding candidate slots above [`Self::cap`] inside [`Self::candidate_slots`]:
    /// 0 for 1 block, 248 for 2 blocks.
    ///
    /// Padding slots require `a_k = 0` to exclude them from routing. Their
    /// candidate bytes are zero. The writer also zeros `g_k`, though its range
    /// check permits any byte. Once all `tau` positions are accepted before
    /// the cap, both (Z2) and (Z3) vanish on padding, independent of `g_k`.
    #[inline]
    #[must_use]
    pub const fn candidate_padding(self) -> usize {
        self.candidate_slots() - self.cap()
    }

    /// Power-of-two step slots per record, `tau.next_power_of_two()` (64 for
    /// all three standardized parameter sets).
    #[inline]
    #[must_use]
    pub const fn steps(self) -> usize {
        self.tau().next_power_of_two()
    }

    /// Padding step slots per record, `steps - tau`: 25, 15, or 4.
    #[inline]
    #[must_use]
    pub const fn padding_steps(self) -> usize {
        self.steps() - self.tau()
    }

    /// Challenge seed `c_tilde` length in bytes (FIPS 204 Table 1): 32, 48, or 64.
    #[inline]
    #[must_use]
    pub const fn seed_bytes(self) -> usize {
        self.set.params().c_tilde_bytes()
    }

    /// Challenge seed `c_tilde` length in bits: 256, 384, or 512.
    #[inline]
    #[must_use]
    pub const fn seed_bits(self) -> usize {
        self.seed_bytes() * BITS_PER_BYTE
    }

    /// 64-bit sponge lanes absorbed by `c_tilde`: 4, 6, or 8.
    #[inline]
    #[must_use]
    pub const fn seed_lanes(self) -> usize {
        self.seed_bytes() / BYTES_PER_LANE
    }

    /// Absorbing SHAKE-256 blocks for `SampleInBall(c_tilde)`: 1 for all three
    /// sets since `seed_bytes < 136`.
    #[inline]
    #[must_use]
    pub const fn absorb_blocks(self) -> usize {
        self.seed_bytes() / OUTPUT_BYTES + 1
    }

    /// First bit position of the 5-bit SHAKE-256 padding prefix (`1111` domain
    /// suffix plus initial `1` of `pad10*1`) in the absorbed block: 256, 384,
    /// or 512.
    #[inline]
    #[must_use]
    pub const fn pad_prefix_start_bit(self) -> usize {
        self.seed_bits()
    }

    /// Exclusive end bit position of the 5-bit SHAKE-256 padding prefix:
    /// 261, 389, or 517.
    #[inline]
    #[must_use]
    pub const fn pad_prefix_end_bit(self) -> usize {
        self.seed_bits() + SHAKE_PAD_PREFIX_BITS
    }

    /// Final bit position of `pad10*1` in the absorbed block: 1087 for all
    /// three sets.
    #[inline]
    #[must_use]
    pub const fn last_pad_bit(self) -> usize {
        self.absorb_blocks() * SHAKE256_RATE_BITS - 1
    }

    /// Byte offset holding the SHAKE-256 `0x1f` padding prefix in the absorbed
    /// block: 32, 48, or 64.
    #[inline]
    #[must_use]
    pub const fn pad_prefix_byte(self) -> usize {
        self.seed_bytes()
    }

    /// Byte offset holding the final `0x80` bit of `pad10*1` in the absorbed
    /// block: 135 for all three sets.
    #[inline]
    #[must_use]
    pub const fn last_pad_byte(self) -> usize {
        self.absorb_blocks() * OUTPUT_BYTES - 1
    }

    /// Padded module dimension `max(k, l).next_power_of_two()`: 4, 8, or 8.
    ///
    /// Mirrors [`crate::batch_layout::padded_dimension`] in `const fn` form
    /// because `batch_layout::padded_dimension` is non-`const`.
    #[inline]
    #[must_use]
    pub const fn padded_module_dimension(self) -> usize {
        let params = self.set.params();
        let max_dim = if params.k() >= params.l() {
            params.k()
        } else {
            params.l()
        };
        max_dim.next_power_of_two()
    }

    /// Offset of the auxiliary bytes `g` in table A: 640 for 1 squeeze block,
    /// 1024 for 2 squeeze blocks.
    #[inline]
    #[must_use]
    pub const fn a_aux(self) -> usize {
        Self::A_ACCEPT + self.candidate_slots()
    }

    /// Offset of the candidate bytes `d` in table A:
    /// `a_aux + max(RING, candidate_slots)` (896 for 1 squeeze block, leaving
    /// the ML-DSA-44 gap `[768, 896)`, and 1536 for 2 squeeze blocks).
    #[inline]
    #[must_use]
    pub const fn a_draw(self) -> usize {
        let stride = if self.candidate_slots() >= crate::batch_layout::RING {
            self.candidate_slots()
        } else {
            crate::batch_layout::RING
        };
        self.a_aux() + stride
    }

    /// Offset of the values read plus one `v1` in table B (always 64).
    #[inline]
    #[must_use]
    pub const fn b_v(self) -> usize {
        Self::B_SIGN + self.steps()
    }

    /// Offset of the times read `theta` in table B (always 128).
    #[inline]
    #[must_use]
    pub const fn b_time(self) -> usize {
        self.b_v() + self.steps()
    }

    /// Offset of the step positions `J` in table B (always 192).
    #[inline]
    #[must_use]
    pub const fn b_position(self) -> usize {
        self.b_time() + self.steps()
    }

    /// Cells per record in each sampler table (`SamplerA` and `SamplerB`):
    /// the power-of-two size covering both the coefficient cube
    /// `padded_module_dimension * 256` and every sampler subcolumn.
    /// Evaluates to 1024 for ML-DSA-44 with 1 squeeze block, and 2048 for
    /// ML-DSA-65 and ML-DSA-87.
    #[inline]
    #[must_use]
    pub const fn cells_per_table(self) -> usize {
        let coeff_cells = self.padded_module_dimension() * crate::batch_layout::RING;
        let draw_end = self.a_draw() + self.candidate_slots();
        let position_end = self.b_position() + self.steps();
        let needed = if draw_end >= position_end {
            draw_end
        } else {
            position_end
        };
        let raw = if coeff_cells >= needed {
            coeff_cells
        } else {
            needed
        };
        raw.next_power_of_two()
    }

    /// Local coordinate count per record in each sampler table,
    /// `log2(cells_per_table)`: 10 for ML-DSA-44 with 1 block, 11 otherwise.
    #[inline]
    #[must_use]
    pub const fn table_vars(self) -> usize {
        self.cells_per_table().ilog2() as usize
    }

    /// Cells per record of the sampler byte range family (`g` and `d` slabs):
    /// `2 * candidate_slots` (256 for 1 block, 1024 for 2 blocks).
    #[inline]
    #[must_use]
    pub const fn byte_cells_per_record(self) -> usize {
        BYTE_SLABS * self.candidate_slots()
    }

    /// Cells per record of the sampler time-key range family (`k - theta`):
    /// `steps` (64 for all three sets).
    #[inline]
    #[must_use]
    pub const fn time_cells_per_record(self) -> usize {
        self.steps()
    }

    /// Maximal aligned dyadic windows `(table, first_cell, free_vars)` covering
    /// every cell of `SamplerA` and `SamplerB` outside the nine sampler
    /// subcolumns.
    ///
    /// In a single-block row the unused cells are B[256..1024] and
    /// A[768..896]. In a two-block row, A fills all 2,048 cells. The
    /// padding slots inside its candidate windows belong to those windows.
    #[inline]
    #[must_use]
    pub fn unused_windows(self) -> Vec<(Column, usize, usize)> {
        let total = self.cells_per_table();
        let cand = self.candidate_slots();
        let steps = self.steps();
        let step_ranges = [
            (Self::B_SIGN, Self::B_SIGN + steps),
            (self.b_v(), self.b_v() + steps),
            (self.b_time(), self.b_time() + steps),
            (self.b_position(), self.b_position() + steps),
        ];
        let table_a_ranges = [
            (
                Self::A_CHALLENGE,
                Self::A_CHALLENGE + crate::batch_layout::RING,
            ),
            (Self::A_LAST, Self::A_LAST + crate::batch_layout::RING),
            (Self::A_ACCEPT, Self::A_ACCEPT + cand),
            (self.a_aux(), self.a_aux() + cand),
            (self.a_draw(), self.a_draw() + cand),
        ];
        let mut windows = Vec::new();
        push_complement_windows(&mut windows, Column::SamplerB, total, &step_ranges);
        push_complement_windows(&mut windows, Column::SamplerA, total, &table_a_ranges);
        windows
    }

    /// Public multilinear selector of real candidate slots (`k < cap`) over
    /// `point` of length [`SamplerWork::candidate_vars`]: evaluates to `1` on
    /// Boolean indices `k < cap` and `0` on padding slots `k >= cap`.
    /// With one block all 128 slots are live. With two blocks the first
    /// 264 of 512 slots are live.
    #[inline]
    pub fn candidate_live_selector(self, point: &[Ext2]) -> Result<Ext2, AkitaError> {
        use jolt_field::{One, Zero};
        let vars = self.work().candidate_vars();
        if point.len() != vars {
            return Err(invalid("sampler candidate selector shape"));
        }
        let cap = self.cap();
        if cap == self.candidate_slots() {
            return Ok(Ext2::one());
        }
        let one = Ext2::one();
        let mut acc = Ext2::zero();
        let mut prefix = one;
        for (bit, &coord) in point.iter().enumerate().rev() {
            if (cap >> bit) & 1 == 1 {
                acc += prefix * (one - coord);
                prefix *= coord;
            } else {
                prefix *= one - coord;
            }
        }
        Ok(acc)
    }

    /// Public multilinear selector of padding candidate slots (`k >= cap`)
    /// over `point` of length [`SamplerWork::candidate_vars`]: `1 - live`,
    /// evaluating to `0` on real slots `k < cap` and `1` on padding slots
    /// `k >= cap`.
    #[inline]
    pub fn candidate_padding_selector(self, point: &[Ext2]) -> Result<Ext2, AkitaError> {
        use jolt_field::One;
        Ok(Ext2::one() - self.candidate_live_selector(point)?)
    }

    /// Associated widths, forest degree bounds, and work-step exponents.
    #[inline]
    #[must_use]
    pub const fn work(self) -> SamplerWork {
        SamplerWork { layout: self }
    }
}

/// Counter/index bit widths, forest degree bounds, and work-step exponents of
/// the sampler relation for a [`SamplerLayout`].
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct SamplerWork {
    layout: SamplerLayout,
}

impl SamplerWork {
    /// Bit width and coordinate count of a challenge cell index `x < 256` (8).
    pub const CELL_VARS: usize = crate::batch_layout::COEFFICIENT_VARIABLES;

    /// Underlying sampler layout.
    #[inline]
    #[must_use]
    pub const fn layout(self) -> SamplerLayout {
        self.layout
    }

    /// Bit width and coordinate count of a step index `t < steps`, time read
    /// `theta`, and time key `t - theta` (6 for all three sets).
    #[inline]
    #[must_use]
    pub const fn step_vars(self) -> usize {
        self.layout.steps().ilog2() as usize
    }

    /// Upper coordinates of a sign-pair claim above the parity bit (5).
    #[inline]
    #[must_use]
    pub const fn sign_pair_vars(self) -> usize {
        self.step_vars() - 1
    }

    /// Bit width of the acceptance counter `n_k in [0, tau]` and last-write
    /// time `phi in [0, tau]`: 6 for all three sets (`39, 49, 60 < 64`).
    #[inline]
    #[must_use]
    pub const fn count_bits(self) -> u32 {
        (self.layout.tau() as u32).bit_width()
    }

    /// Bit width and coordinate count of a candidate slot index
    /// `k < candidate_slots` and of the prefix-count reductions: 7 for 1
    /// squeeze block, 9 for 2 squeeze blocks.
    #[inline]
    #[must_use]
    pub const fn candidate_vars(self) -> usize {
        self.layout.candidate_slots().ilog2() as usize
    }

    /// Bit width of exclusive draw-end offsets in `[9, output_bytes]`:
    /// 8 for 1 squeeze block (max 136), 9 for 2 squeeze blocks (max 272).
    #[inline]
    #[must_use]
    pub const fn draw_end_bits(self) -> u32 {
        (self.layout.output_bytes() as u32).bit_width()
    }

    /// Cell coordinate count of the sampler zero-check cube:
    /// `max(CELL_VARS, candidate_vars, step_vars)` (8 for 1 block, 9 for 2 blocks).
    #[inline]
    #[must_use]
    pub const fn zero_check_cell_vars(self) -> usize {
        let a = Self::CELL_VARS;
        let b = self.candidate_vars();
        let c = self.step_vars();
        let ab = if a >= b { a } else { b };
        if ab >= c {
            ab
        } else {
            c
        }
    }

    /// Slot coordinates per forest half (`SLOT_VARS`): power-of-two width
    /// holding both the memory half (`4 * steps + 256 = 512`) and the routing
    /// half (`candidate_slots + steps`): 9 for 1 squeeze block, 10 for 2 blocks.
    #[inline]
    #[must_use]
    pub const fn slot_vars(self) -> usize {
        let memory_half = (MEMORY_STEP_QUARTERS * self.layout.steps() + crate::batch_layout::RING)
            .next_power_of_two();
        let routing_half =
            (self.layout.candidate_slots() + self.layout.steps()).next_power_of_two();
        let slots = if memory_half >= routing_half {
            memory_half
        } else {
            routing_half
        };
        slots.ilog2() as usize
    }

    /// Local coordinate count of one bit plane of the sampler byte range
    /// family (`K1`): `candidate_vars + 1` (8 for 1 block, 10 for 2 blocks).
    #[inline]
    #[must_use]
    pub const fn byte_plane_vars(self) -> usize {
        self.candidate_vars() + 1
    }

    /// Local coordinate count of one bit plane of the sampler time-key range
    /// family (`K2`): `step_vars` (6 for all three sets).
    #[inline]
    #[must_use]
    pub const fn time_plane_vars(self) -> usize {
        self.step_vars()
    }

    /// Live slots of the routing half of one record: `cap + tau`.
    #[inline]
    #[must_use]
    pub const fn routing_slots(self) -> usize {
        self.layout.cap() + self.layout.tau()
    }

    /// Total-degree upper bound of the routing numerator in `(alpha, epsilon)`
    /// when padding candidate slots are masked to `[0, 1]`: `routing_slots - 1`.
    #[inline]
    #[must_use]
    pub const fn routing_degree_bound(self) -> usize {
        self.routing_slots() - 1
    }

    /// Total-degree upper bound of the routing numerator in `(alpha, epsilon)`
    /// even if all `candidate_slots` carry degree-1 denominators:
    /// `candidate_slots + tau - 1`.
    #[inline]
    #[must_use]
    pub const fn routing_unmasked_degree_bound(self) -> usize {
        self.layout.candidate_slots() + self.layout.tau() - 1
    }

    /// Live slots of the memory half of one record: a read, a move, and a sign
    /// write per live step plus one final cell per ring coefficient,
    /// `3 * tau + 256` (373, 403, or 436).
    #[inline]
    #[must_use]
    pub const fn memory_slots(self) -> usize {
        MEMORY_LIVE_STEP_ROLES * self.layout.tau() + crate::batch_layout::RING
    }

    /// Total-degree upper bound of the cleared memory test polynomial
    /// `n^M Q + P d^M` in `(alpha, epsilon)`:
    /// `2 * memory_slots + (256 - tau) - 2 = 5 * tau + 766` (961, 1011, or 1066).
    #[inline]
    #[must_use]
    pub const fn memory_degree_bound(self) -> usize {
        MEMORY_DENOM_DEGREE * self.memory_slots() + (crate::batch_layout::RING - self.layout.tau())
            - MEMORY_DENOM_DEGREE
    }

    /// Controlling total-degree bound for the sampler:
    /// maximum of [`Self::memory_degree_bound`] and
    /// [`Self::routing_unmasked_degree_bound`] (always `memory_degree_bound`:
    /// 961, 1011, or 1066).
    #[inline]
    #[must_use]
    pub const fn pair_degree_bound(self) -> usize {
        let mem = self.memory_degree_bound();
        let route = self.routing_unmasked_degree_bound();
        if mem >= route {
            mem
        } else {
            route
        }
    }

    /// The sampler work exponent `g` for the forest pair satisfies
    /// `2^g |Ext2| >= 2^128 d`. Since `|Ext2| = (2^64 - 59)^2 < 2^128`,
    /// this requires `d < 2^g`. The minimum is 10 for degrees 961 and 1011,
    /// and 11 for degree 1066.
    #[inline]
    #[must_use]
    pub const fn sampler_pair_bits(self) -> u32 {
        (self.pair_degree_bound() + 1).next_power_of_two().ilog2()
    }

    /// Number of terms in the sampler zero-check: 8 for 1 squeeze block
    /// (`(Z1)` to `(Z8)`), and 9 for 2 squeeze blocks when adding the
    /// candidate padding term `candidate_padding_selector * a = 0`.
    #[inline]
    #[must_use]
    pub const fn zero_check_terms(self) -> usize {
        if self.layout.candidate_padding() > 0 {
            BASE_ZERO_CHECK_TERMS + PADDING_CANDIDATE_TERMS
        } else {
            BASE_ZERO_CHECK_TERMS
        }
    }

    /// Number of coordinate draws for the zero-check
    /// point at `2^record_vars` records: `zero_check_cell_vars + record_vars`.
    #[inline]
    #[must_use]
    pub const fn zero_check_point_draws(self, record_vars: usize) -> usize {
        self.zero_check_cell_vars() + record_vars
    }
}

#[inline]
fn push_complement_windows(
    out: &mut Vec<(Column, usize, usize)>,
    table: Column,
    total: usize,
    used_sorted: &[(usize, usize)],
) {
    let mut cursor = 0;
    for &(start, end) in used_sorted {
        if cursor < start {
            push_dyadic_windows(out, table, cursor, start);
        }
        cursor = end;
    }
    if cursor < total {
        push_dyadic_windows(out, table, cursor, total);
    }
}

#[inline]
fn push_dyadic_windows(
    out: &mut Vec<(Column, usize, usize)>,
    table: Column,
    mut lo: usize,
    hi: usize,
) {
    while lo < hi {
        let rem = hi - lo;
        let vars = lo.trailing_zeros().min(rem.ilog2()) as usize;
        out.push((table, lo, vars));
        lo += 1_usize << vars;
    }
}

const _: () = {
    let mut idx = 0;
    while idx < dovetail_mldsa::ParameterSet::ALL.len() {
        let set = dovetail_mldsa::ParameterSet::ALL[idx];
        let default_layout = SamplerLayout::for_set(set);
        let tau = default_layout.tau();
        // 6-bit counters and time keys require `tau <= 63` (`tau < steps == 64`).
        assert!(tau > 0 && tau <= MAX_TAU && tau < default_layout.steps());
        assert!(default_layout.steps() == SIGN_BITS_TOTAL);
        assert!(default_layout.seed_bytes().is_multiple_of(BYTES_PER_LANE));
        assert!(SamplerLayout::production(set, set.challenge_blocks()).is_some());
        idx += 1;
    }

    let Some(layout) = SamplerLayout::production(dovetail_mldsa::ParameterSet::MlDsa44, 1) else {
        panic!("ML-DSA-44 single-block layout must be supported");
    };
    let work = layout.work();
    assert!(SamplerLayout::production(dovetail_mldsa::ParameterSet::MlDsa44, 2).is_none());
    assert!(layout.cap() == CAP);
    assert!(layout.tau() == TAU);
    assert!(layout.first() == FIRST);
    assert!(layout.output_bytes() == OUTPUT_BYTES);
    assert!(SamplerLayout::A_CHALLENGE == A_CHALLENGE);
    assert!(SamplerLayout::A_LAST == A_LAST);
    assert!(SamplerLayout::A_ACCEPT == A_ACCEPT);
    assert!(layout.a_aux() == A_AUX);
    assert!(layout.a_draw() == A_DRAW);
    assert!(SamplerLayout::B_SIGN == B_SIGN);
    assert!(layout.b_v() == B_V);
    assert!(layout.b_time() == B_TIME);
    assert!(layout.b_position() == B_POSITION);
    assert!(layout.steps() == STEPS);
    assert!(layout.cells_per_table() == 1024);
    assert!(layout.table_vars() == 10);
    let base_pair_bits = 10;
    assert!(work.sampler_pair_bits() == base_pair_bits);
    assert!(SamplerLayout::production(dovetail_mldsa::ParameterSet::MlDsa65, 1).is_none());
    let Some(layout_65_two) = SamplerLayout::production(dovetail_mldsa::ParameterSet::MlDsa65, 2)
    else {
        panic!("ML-DSA-65 two-block layout must be supported");
    };
    assert!(layout_65_two.work().sampler_pair_bits() == base_pair_bits);
    assert!(SamplerLayout::production(dovetail_mldsa::ParameterSet::MlDsa87, 1).is_none());
    let Some(layout_87_two) = SamplerLayout::production(dovetail_mldsa::ParameterSet::MlDsa87, 2)
    else {
        panic!("ML-DSA-87 two-block layout must be supported");
    };
    assert!(layout_87_two.work().sampler_pair_bits() == base_pair_bits + 1);
};

impl SamplerLayout {
    /// Admit exactly the squeeze count of the production descriptor.
    #[inline]
    #[must_use]
    pub const fn production(set: dovetail_mldsa::ParameterSet, blocks: usize) -> Option<Self> {
        if blocks == set.challenge_blocks() {
            Some(Self::for_set(set))
        } else {
            None
        }
    }
}

const _: () = {
    use dovetail_mldsa::ParameterSet::MlDsa44;
    let Some(layout) = SamplerLayout::production(MlDsa44, 1) else {
        panic!("the production ML-DSA-44 sampler takes one block");
    };
    assert!(layout.output_bytes() == OUTPUT_BYTES && layout.cells_per_table() == 1024);
};

mod selected_blocks {
    use super::{SamplerLayout, MAX_SQUEEZE_BLOCKS, MIN_SQUEEZE_BLOCKS};
    use dovetail_mldsa::ParameterSet;

    const _: () = {
        let blocks = SamplerLayout::for_set(ParameterSet::MlDsa44).squeeze_blocks();
        assert!(blocks == MIN_SQUEEZE_BLOCKS);
        let blocks = SamplerLayout::for_set(ParameterSet::MlDsa65).squeeze_blocks();
        assert!(blocks == MAX_SQUEEZE_BLOCKS);
        let blocks = SamplerLayout::for_set(ParameterSet::MlDsa87).squeeze_blocks();
        assert!(blocks == MAX_SQUEEZE_BLOCKS);
        assert!(ParameterSet::MlDsa65.challenge_blocks() == MAX_SQUEEZE_BLOCKS);
    };
}

#[cfg(test)]
mod tests;
