//! The rule of a range as bits, for the prover and for the verifier.
//!
//! A value `v` of a range `[0, top]` is written in `bits` bits, where `bits`
//! is the least number with `top < 2^bits`. With `half = 2^(bits - 1)` and
//! `top_weight = top + 1 - half`, the bits below the highest carry their
//! binary weights `2^i` and the highest bit carries `top_weight`:
//!
//! `v = sum_{i < bits - 1} 2^i b_i + top_weight * b_{bits - 1}`.
//!
//! Since `half <= top < 2 * half`, the top weight lies in `[1, half]`. A
//! vector with the highest bit clear gives a value of `[0, half - 1]`, and a
//! vector with it set a value of `[top_weight, top]`. The two intervals cover
//! `[0, top]` and nothing else, so every vector of `bits` bits gives a value
//! of the range and every value of the range has a vector. A value of
//! `[top_weight, half - 1]` has two vectors; [`BitRule::encode`] returns the
//! one with the highest bit clear.
//!
//! A column whose range does not start at zero is committed shifted: the
//! value written in bits is `x + shift` for the cell `x` of the column.
//!
//! Nothing here reads a witness. The weights and the shift are what a
//! verifier needs to evaluate the weighted sum of the bit planes of a column
//! at a point.

/// Most bits of a rule of this module: the bits of the response.
pub const MAX_BITS: usize = 18;

/// Coordinates of the plane index in the bit table of one column. The table
/// of a column stacks its planes with the plane index on the top address
/// bits: bit `plane * cells + cell` of the table is bit `plane` of the word
/// of the cell `cell`, for a column of `cells` cells.
pub const PLANE_VARIABLES: u32 = 5;

/// Planes of the bit table of one column. The planes from the bits of the
/// column's rule up to this number are zero.
pub const PLANES: usize = 1 << PLANE_VARIABLES;

/// How the values of one range are written in bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitRule {
    /// Name of the range: the name of its column where the range is that of
    /// the cells of one column.
    pub name: &'static str,
    /// Added to a cell before it is written in bits.
    pub shift: i64,
    /// The largest shifted value: the shifted values are `0..=top`.
    pub top: i64,
    /// Bits of one cell: the least number with `top < 2^bits`.
    pub bits: u32,
}

macro_rules! bit_rule_constructor {
    ($constructor:ident, $limit:ident) => {
        /// The rule of the cells `-shift..=top - shift`.
        const fn $constructor(name: &'static str, shift: i64, top: i64) -> Self {
            assert!(top >= 1, "a range of one value has no bit");
            let mut bits = 1;
            while top >> bits != 0 {
                bits += 1;
            }
            assert!(bits as usize <= $limit, "unsupported range");
            Self {
                name,
                shift,
                top,
                bits,
            }
        }
    };
}

impl BitRule {
    bit_rule_constructor!(new, MAX_BITS);

    /// `2^(bits - 1)`: the least shifted value that the canonical word
    /// writes with the highest bit set.
    #[inline]
    #[must_use]
    pub const fn half(self) -> i64 {
        1 << (self.bits - 1)
    }

    /// Weight of the highest bit, `top + 1 - half`.
    #[inline]
    #[must_use]
    pub const fn top_weight(self) -> i64 {
        self.top + 1 - self.half()
    }

    /// Weight of bit `bit`: `2^bit` below the highest bit and
    /// [`Self::top_weight`] at it.
    ///
    /// # Panics
    ///
    /// Panics for a bit that the rule does not have.
    #[inline]
    #[must_use]
    pub const fn weight(self, bit: u32) -> u64 {
        assert!(bit < self.bits, "the rule has no such bit");
        let weight = if bit + 1 == self.bits {
            self.top_weight()
        } else {
            1 << bit
        };
        weight.cast_unsigned()
    }

    /// The weights of the bits, the lowest bit first.
    ///
    /// # Panics
    ///
    /// Panics when `BITS` is not the number of bits of the rule.
    #[must_use]
    pub const fn table<const BITS: usize>(self) -> [u64; BITS] {
        assert!(BITS == self.bits as usize, "one weight a bit");
        let mut weights = [0; BITS];
        let mut bit = 0;
        while bit < self.bits {
            weights[bit as usize] = self.weight(bit);
            bit += 1;
        }
        weights
    }

    /// The weights of the bits, the lowest bit first, for a reader that
    /// takes the rule as a value.
    pub fn weights(self) -> impl Iterator<Item = u64> {
        (0..self.bits).map(move |bit| self.weight(bit))
    }

    /// Whether `value` is a cell of the column's range.
    #[inline]
    #[must_use]
    pub const fn contains(self, value: i64) -> bool {
        -self.shift <= value && value <= self.top - self.shift
    }

    /// The canonical word of the cell `value`: bit `i` of the result is bit
    /// `i` of the cell. The shifted value itself below [`Self::half`], and
    /// `half + (shifted - top_weight)` from there on. `None` for a value
    /// outside the range.
    #[inline]
    #[must_use]
    pub fn encode(self, value: i64) -> Option<u32> {
        let shifted = value.checked_add(self.shift)?;
        if !(0..=self.top).contains(&shifted) {
            return None;
        }
        let half = self.half();
        let word = if shifted < half {
            shifted
        } else {
            half + (shifted - self.top_weight())
        };
        u32::try_from(word).ok()
    }

    /// The cell that the bits of `word` stand for: the weighted sum of the
    /// bits, less the shift. Every word of `bits` bits gives a cell of the
    /// range. `None` for a word with a bit above the rule's bits.
    #[inline]
    #[must_use]
    pub fn decode(self, word: u32) -> Option<i64> {
        if word >> self.bits != 0 {
            return None;
        }
        let word = i64::from(word);
        let low = word & (self.half() - 1);
        let high = word >> (self.bits - 1);
        Some(low + self.top_weight() * high - self.shift)
    }
}

/// `gamma1` of ML-DSA-44, the masking range of the response. The lane
/// asserts at compile time that this constant, [`BETA`] and [`GAMMA2`] are
/// those of the parameter set of the signature scheme.
pub const GAMMA1: i64 = 1 << 17;

/// `beta` of ML-DSA-44: `tau * eta`, 39 times 2.
pub const BETA: i64 = 78;

/// `gamma2` of ML-DSA-44: `(q - 1) / 88` for the modulus `q = 8380417`.
pub const GAMMA2: i64 = (8_380_417 - 1) / 88;

/// Largest absolute value of a cell of the response: `gamma1 - beta - 1`.
pub const RESPONSE_BOUND: i64 = GAMMA1 - BETA - 1;

/// Largest cell of the shifted low part: `gamma2 - 1`.
pub const LOW_TOP: i64 = GAMMA2 - 1;

/// The response `z`: cells `-130993..=130993`, written as `z + 130993` in 18
/// bits with the top weight 130,915.
pub const RESPONSE: BitRule = BitRule::new("z", RESPONSE_BOUND, 2 * RESPONSE_BOUND);

/// The shifted low part `L`: cells `0..=95231`, written in 17 bits with the
/// top weight 29,696.
pub const LOW: BitRule = BitRule::new("L", 0, LOW_TOP);

// The shift and the two largest shifted values of the installed layouts.
const _: () = assert!(RESPONSE.shift == 130_993 && RESPONSE.top == 261_986);
const _: () = assert!(LOW.shift == 0 && LOW.top == 95_231);

/// Bits of one cell of the response.
pub const RESPONSE_BITS: usize = 18;

/// Bits of one cell of the shifted low part.
pub const LOW_BITS: usize = 17;

/// Weights of the bit planes of the response, the lowest bit first.
pub const RESPONSE_WEIGHTS: [u64; RESPONSE_BITS] = RESPONSE.table();

/// Weights of the bit planes of the shifted low part, the lowest bit first.
pub const LOW_WEIGHTS: [u64; LOW_BITS] = LOW.table();

const _: () = assert!(RESPONSE.bits == 18 && RESPONSE.top_weight() == 130_915);
const _: () = assert!(LOW.bits == 17 && LOW.top_weight() == 29_696);

/// A byte of the sampler, auxiliary or candidate: cells `0..=255`, written
/// in 8 bits with binary weights.
pub const BYTES: BitRule = BitRule::new("sampler_bytes", 0, 255);

/// The time key of a step of the sampler, the step index less the time that
/// the step reads: values `0..=63`, written in 6 bits with binary weights.
/// The key is no column of a group: a verifier forms the value that the
/// weighted sum of the planes is compared with from the step index and the
/// reading of the time.
pub const TIMES: BitRule = BitRule::new("sampler_times", 0, 63);

/// The slack of the hint weight, one cell a record: cells `0..=80`, written
/// in 7 bits with the top weight 17.
pub const SLACK: BitRule = BitRule::new("slack", 0, 80);

const _: () = assert!(BYTES.bits == 8 && BYTES.top_weight() == 128);
const _: () = assert!(TIMES.bits == 6 && TIMES.top_weight() == 32);
const _: () = assert!(SLACK.bits == 7 && SLACK.top_weight() == 17);

pub(in crate::mldsa) mod wide {
    use super::BitRule;

    const WIDE_MAX_BITS: usize = 20;
    const LOW_TOP: i64 = (8_380_417 - 1) / 32 - 1;

    impl BitRule {
        bit_rule_constructor!(with_wide_limit, WIDE_MAX_BITS);

        /// A shifted range containing zero, with at most twenty planes.
        pub(super) const fn new_wide(name: &'static str, shift: i64, top: i64) -> Self {
            assert!(shift >= 0 && shift <= top, "shift outside range");
            Self::with_wide_limit(name, shift, top)
        }
    }

    /// The response of the selected wide set, shifted by its absolute bound.
    pub const fn response(beta: i64) -> BitRule {
        let shift = (1 << 19) - beta - 1;
        BitRule::new_wide("z", shift, 2 * shift)
    }
    /// The shifted low part of the selected wide set.
    pub const LOW: BitRule = BitRule::new("L", 0, LOW_TOP);
    /// The hint slack of the selected wide set.
    pub const fn slack(omega: i64) -> BitRule {
        BitRule::new("slack", 0, omega)
    }

    // At capacity the low planes sum to 524,287 and the top weighs at most
    // 524,288. Both the weighted sum and the largest canonical word are at
    // most 1,048,575. Even top + 1 fits i64. Subtracting an admitted shift
    // leaves an i64 between -1,048,575 and 1,048,575.
    const _: () = {
        assert!(WIDE_MAX_BITS < u32::BITS as usize);
        assert!(WIDE_MAX_BITS < i64::BITS as usize - 1);
        let full = BitRule::new_wide("capacity", 0, (1 << WIDE_MAX_BITS) - 1);
        assert!(full.bits as usize == WIDE_MAX_BITS && full.half() == 524_288);
        let mut sum = 0_u64;
        let mut bit = 0;
        while bit < full.bits {
            sum += full.weight(bit);
            bit += 1;
        }
        assert!(sum == 1_048_575);
        assert!(full.half() + (full.top - full.top_weight()) == 1_048_575);
    };
}

const _: () = {
    use crate::mldsa::mldsa44::{SELECTED_LOW, SELECTED_RESPONSE, SELECTED_SLACK};
    const fn check(selected: BitRule, legacy: BitRule) {
        let a = selected.name.as_bytes();
        let b = legacy.name.as_bytes();
        assert!(a.len() == b.len());
        let mut i = 0;
        while i < a.len() {
            assert!(a[i] == b[i]);
            i += 1;
        }
        assert!(selected.shift == legacy.shift && selected.top == legacy.top);
        assert!(selected.bits == legacy.bits);
        let mut bit = 0;
        while bit < legacy.bits {
            assert!(selected.weight(bit) == legacy.weight(bit));
            bit += 1;
        }
    }
    check(SELECTED_RESPONSE, RESPONSE);
    check(SELECTED_LOW, LOW);
    check(SELECTED_SLACK, SLACK);
};

/// Coordinates of a cell of the coefficient cube inside one record, the
/// lowest first; the record coordinates stand above them.
pub const LOCAL_VARIABLES: u32 = 10;

/// Polynomials of the group of range bits. Every bit plane of the five
/// families of [`FAMILIES`] is held by these polynomials, each on the
/// coefficient cube.
pub const BITS_POLYNOMIALS: usize = 38;

/// Where one bit plane of a family lives in the group of range bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneAddress {
    /// Polynomial of the group.
    pub slot: usize,
    /// Local cell of a record at which the plane starts. The plane fills
    /// the local cells `cell | y` for every `y` below `2^free` of its
    /// family; the low `free` bits of `cell` are clear.
    pub cell: u32,
}

/// One family of bit planes inside the group of range bits: a range, the
/// sub-cube of the coefficient cube on which each of its planes is a table,
/// and the place of each plane in the polynomials of the group.
///
/// A plane of the family is a table on the `free` lowest local coordinates
/// and the record coordinates. Plane `p` is read from the polynomial and the
/// cells that [`Self::address`] gives. A claim on the family weights the
/// cells of plane `p` with [`BitRule::weight`] of `p` and every other cell
/// of the group with zero: the weight of a cell is the sum over the
/// addresses of the family, and it is no product over the coordinates of
/// the plane index, which would give a weight to an address that no plane
/// of the family has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Family {
    /// Weights, shift and number of the planes.
    pub rule: BitRule,
    /// First polynomial of the group that holds a plane of the family.
    pub first_slot: usize,
    /// Planes of the family that one polynomial holds, a power of two: the
    /// plane index inside a polynomial is written on the local coordinates
    /// from `free` up.
    pub slot_planes: u32,
    /// Lowest local coordinates that are coordinates of a plane.
    pub free: u32,
    /// Local cell offset shared by every plane of the family: the fixed
    /// local coordinates above those of the plane index.
    pub base: u32,
}

impl Family {
    /// Polynomials of the group that hold a plane of the family.
    #[must_use]
    pub const fn slots(self) -> usize {
        self.rule.bits.div_ceil(self.slot_planes) as usize
    }

    /// Variables of one plane at `2^records` records.
    #[must_use]
    pub const fn variables(self, records: u32) -> u32 {
        self.free + records
    }

    /// Polynomial and first local cell of plane `plane`.
    ///
    /// # Panics
    ///
    /// Panics for a plane that the family does not have.
    #[must_use]
    pub const fn address(self, plane: u32) -> PlaneAddress {
        assert!(plane < self.rule.bits, "the family has no such plane");
        PlaneAddress {
            slot: self.first_slot + (plane / self.slot_planes) as usize,
            cell: self.base | ((plane % self.slot_planes) << self.free),
        }
    }
}

/// Index of the response in [`FAMILIES`].
pub const FAMILY_RESPONSE: usize = 0;
/// Index of the shifted low part in [`FAMILIES`].
pub const FAMILY_LOW: usize = 1;
/// Index of the sampler bytes in [`FAMILIES`].
pub const FAMILY_BYTES: usize = 2;
/// Index of the sampler time keys in [`FAMILIES`].
pub const FAMILY_TIMES: usize = 3;
/// Index of the hint slack in [`FAMILIES`].
pub const FAMILY_SLACK: usize = 4;

/// The five families of the group of range bits, in the order of their
/// polynomials.
///
/// The response and the low part have one polynomial a plane, each plane on
/// the whole coefficient cube: the polynomials 0 to 17 and 18 to 34.
///
/// The bytes have eight planes on the 8 lowest local coordinates, the slot
/// of the sampler on the lowest seven and the block on the eighth, 0 for the
/// auxiliary byte and 1 for the candidate byte. Four planes a polynomial, on
/// the two highest local coordinates: the polynomials 35 and 36.
///
/// The times have six planes on the 6 lowest local coordinates, the step of
/// the sampler, in the polynomial 37, at the local cells below 512 with the
/// plane index on the coordinates 6 to 8. The plane indices 6 and 7 name no
/// plane.
///
/// The slack has seven planes of one cell a record, in the polynomial 37 at
/// the local cells 512 to 518.
pub const FAMILIES: [Family; 5] = [
    Family {
        rule: RESPONSE,
        first_slot: 0,
        slot_planes: 1,
        free: LOCAL_VARIABLES,
        base: 0,
    },
    Family {
        rule: LOW,
        first_slot: 18,
        slot_planes: 1,
        free: LOCAL_VARIABLES,
        base: 0,
    },
    Family {
        rule: BYTES,
        first_slot: 35,
        slot_planes: 4,
        free: 8,
        base: 0,
    },
    Family {
        rule: TIMES,
        first_slot: 37,
        slot_planes: 8,
        free: 6,
        base: 0,
    },
    Family {
        rule: SLACK,
        first_slot: 37,
        slot_planes: 8,
        free: 0,
        base: 1 << 9,
    },
];

// The polynomials of the families are those of the group and no other, each
// family after the one before it; the times and the slack share the last.
const _: () = {
    let [response, low, bytes, times, slack] = FAMILIES;
    assert!(response.first_slot == 0 && response.slots() == RESPONSE_BITS);
    assert!(low.first_slot == RESPONSE_BITS && low.slots() == LOW_BITS);
    assert!(bytes.first_slot == RESPONSE_BITS + LOW_BITS && bytes.slots() == 2);
    assert!(times.first_slot == bytes.first_slot + 2 && times.slots() == 1);
    assert!(slack.first_slot == times.first_slot && slack.slots() == 1);
    assert!(times.first_slot + 1 == BITS_POLYNOMIALS);
    // The planes of the times lie below the local cell 512 and those of the
    // slack from it on.
    assert!(times.address(TIMES.bits - 1).cell + (1 << times.free) <= slack.base);
    assert!(slack.address(SLACK.bits - 1).cell < 1 << LOCAL_VARIABLES);
    // The planes of the bytes fill their two polynomials.
    assert!(bytes.address(BYTES.bits - 1).cell + (1 << bytes.free) == 1 << LOCAL_VARIABLES);
    // The polynomials of one family are planes of one stacked bit table, a
    // polynomial holds a power of two of plane indices, and the fixed local
    // coordinates of a family lie above those of its plane index.
    let mut index = 0;
    while index < FAMILIES.len() {
        let family = FAMILIES[index];
        assert!(family.slots() <= PLANES);
        assert!(family.slot_planes.is_power_of_two());
        assert!(family.base & ((family.slot_planes << family.free) - 1) == 0);
        index += 1;
    }
};

/// A digit of the row quotient, a balanced base-eight digit: cells `-4..=3`,
/// written as the digit plus 4 in 3 bits with binary weights.
pub const QUOTIENT_DIGIT: BitRule = BitRule::new("quotient_digit", 4, 7);

const _: () = assert!(QUOTIENT_DIGIT.bits == 3 && QUOTIENT_DIGIT.top_weight() == 4);

/// Polynomials of the late group of bits: polynomial `j` is plane `j` of
/// [`QUOTIENT_DIGIT`] for every digit of every quotient row of every record.
pub const QUOTIENT_BITS: usize = 3;

/// Digits of one row quotient, the least significant first.
pub const QUOTIENT_DIGITS: u32 = 12;

/// Coordinates of the digit index in a cell of the late group of bits. They
/// are the highest coordinates of the cell, above the record coordinates.
/// The digit indices from [`QUOTIENT_DIGITS`] up name no digit: a claim on
/// the quotient weights their cells with zero.
pub const QUOTIENT_DIGIT_VARIABLES: u32 = 4;

/// Base of the digits of the row quotient: a claim on the quotient weights
/// the cells of the digit `t` with `QUOTIENT_DIGIT_BASE^t`.
pub const QUOTIENT_DIGIT_BASE: u64 = 8;

/// What the shifts of the twelve digits add to the weighted sum of the
/// planes: `4 * (8^12 - 1) / 7`. The sum of the planes, weighted by the rule
/// and by the power of the base of each digit, is the row quotient plus this
/// constant.
pub const QUOTIENT_SHIFT_SUM: u64 = {
    let mut sum = 0;
    let mut power = 1;
    let mut digit = 0;
    while digit < QUOTIENT_DIGITS {
        sum += QUOTIENT_DIGIT.shift.cast_unsigned() * power;
        power *= QUOTIENT_DIGIT_BASE;
        digit += 1;
    }
    sum
};

const _: () = assert!(QUOTIENT_BITS == QUOTIENT_DIGIT.bits as usize);
const _: () = assert!(QUOTIENT_DIGITS <= 1 << QUOTIENT_DIGIT_VARIABLES);
const _: () = assert!(QUOTIENT_SHIFT_SUM == 39_268_272_420);

#[cfg(test)]
mod tests;
