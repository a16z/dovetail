use super::{ParameterSet, Params, HALF, PROVER_SUM_LIMIT, Q, RING};

/// Maximum exponent `shift` for which `1_u64 << (shift + 1)` fits in `u64`
/// without overflowing when testing the next power of two.
const MAX_CELL_BOUND_SHIFT: u32 = 61;

/// Exact integer bounds for the row-quotient module congruence `(Q1)`:
/// `Y = <z, a_r> - <c, b_r> - <y, l_r> = q * V` for any FIPS 204 `ParameterSet`.
///
/// With centered weights `|a_r|, |b_r|, |l_r| <= (q - 1) / 2`, response cells
/// `|z_j| <= gamma1 - beta - 1` (`l * 256` live cells), ternary challenge
/// cells `|c_j| <= 1` (`tau` nonzero in an honest witness, at most `256` for
/// arbitrary ternary `c`), and lifted commitment cells `y_j` of `(N2)` in
/// `[-2 * gamma2, q]` (`|y_j| <= q`, `k * 256` live cells):
///
/// - `|<z, a_r>| <= l * 256 * ((q - 1) / 2) * (gamma1 - beta - 1)`
/// - `|<c, b_r>| <= tau * ((q - 1) / 2)` (honest) or `256 * ((q - 1) / 2)` (ternary)
/// - `|<y, l_r>| <= k * 256 * ((q - 1) / 2) * q`
///
/// Because every weight interval is symmetric around zero, the worst-case
/// interval of `Y` is `[-row_sum_max, +row_sum_max]` and the integer quotient
/// `V = Y / q` satisfies `|V| <= floor(row_sum_max / q)`.
///
/// The three bounds above count live cells. They are bounds of `Y` when each
/// side meets one of the two choices of the soundness condition of
/// `crate::batch_layout::CubeGeometry`: (A) every weight is zero on the
/// padded cells of the side (`a_(i,r,j) = 0` for `j >= l * 256`,
/// `l_(r,j) = 0` for `j >= k * 256`), or (B) every padded cell of the side
/// is forced to zero, with the two clauses of (B) and the condition (R) on
/// the readings of `w1`. Under either choice `Y` is a sum over live cells.
/// They are not bounds of `Y` when a side meets neither. The bounds on the
/// whole padded cube ([`QuotientBounds::padded_row_sum_max`] and
/// [`QuotientBounds::padded_quotient_max`]) weight all
/// `max(k, l).next_power_of_two() * 256` cells of both sides and so hold
/// with either choice and with neither, provided the range rule of the
/// response and the identities and ranges that give `y` in
/// `[-2 * gamma2, q]` are checked at every cell of the cube.
///
/// With `CELL_BOUND = 1 << 28`, the largest 64-bit
/// sums for a padded block of `2,048` cells (`MlDsa65` and `MlDsa87`) are
/// `4,895,131,319,975,018,496` for the row sum (above `2^62`) and
/// `9,214,364,837,600,034,816` for the first-round difference
/// `direct[2] - shared[2]` (`0.0977` percent below `i64::MAX`); nothing wraps
/// in `i64`, and a cell bound of `1 << 27` keeps every sum strictly below
/// `2^62` (see [`QuotientBounds::max_prover_cell_bound`] and
/// [`max_prover_cell_bound`]).
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct QuotientBounds {
    k: usize,
    l: usize,
    tau: u32,
    gamma1: u32,
    beta: u32,
    gamma2: u32,
}

impl QuotientBounds {
    /// Row-quotient bounds for `set`.
    #[inline]
    #[must_use]
    pub const fn for_set(set: ParameterSet) -> Self {
        Self::for_params(set.params())
    }

    /// Row-quotient bounds for `params`.
    #[inline]
    #[must_use]
    pub const fn for_params(params: &Params) -> Self {
        Self {
            k: params.k(),
            l: params.l(),
            tau: params.tau(),
            gamma1: params.gamma1(),
            beta: params.beta(),
            gamma2: params.gamma2(),
        }
    }

    /// Live module rows `k` (`w` side).
    #[inline]
    #[must_use]
    pub const fn k(self) -> usize {
        self.k
    }

    /// Live module columns `l` (`z` side).
    #[inline]
    #[must_use]
    pub const fn l(self) -> usize {
        self.l
    }

    /// Maximum magnitude of `<z, a_r>`:
    /// `l * RING * ((Q - 1) / 2) * (gamma1 - beta - 1)`.
    ///
    /// Counts the `l * RING` live cells: it assumes that every padded cell
    /// of the `z` side has weight zero or holds zero (choice (A) or (B) of
    /// the soundness condition of `crate::batch_layout::CubeGeometry`).
    /// [`QuotientBounds::padded_response_dot_max`] drops that assumption.
    #[inline]
    #[must_use]
    pub const fn response_dot_max(self) -> u128 {
        let z_max = (self.gamma1 - self.beta - 1) as u128;
        (self.l as u128) * (RING as u128) * (HALF as u128) * z_max
    }

    /// Maximum magnitude of `<c, b_r>` for an honest challenge of weight `tau`:
    /// `tau * ((Q - 1) / 2)`.
    #[inline]
    #[must_use]
    pub const fn challenge_dot_max_honest(self) -> u128 {
        (self.tau as u128) * (HALF as u128)
    }

    /// Maximum magnitude of `<c, b_r>` for an arbitrary ternary challenge
    /// `c in {-1, 0, 1}^256`: `RING * ((Q - 1) / 2)`.
    #[inline]
    #[must_use]
    pub const fn challenge_dot_max_ternary(self) -> u128 {
        (RING as u128) * (HALF as u128)
    }

    /// Exact minimum lifted value `y` of `(N2)`: `-2 * gamma2`.
    #[inline]
    #[must_use]
    pub const fn lifted_min(self) -> i64 {
        -2 * (self.gamma2 as i64)
    }

    /// Exact maximum lifted value `y` of `(N2)`: `Q`.
    #[inline]
    #[must_use]
    pub const fn lifted_max(self) -> i64 {
        Q as i64
    }

    /// Maximum magnitude of `<y, l_r>`: `k * RING * ((Q - 1) / 2) * Q`.
    ///
    /// Counts the `k * RING` live cells: it assumes that every padded cell
    /// of the `w` side has weight zero, or holds a zero tuple with a zero
    /// reading of `w1` while `kappa` counts live cells (choice (A), or (B)
    /// with (R), of the soundness condition of
    /// `crate::batch_layout::CubeGeometry`).
    /// [`QuotientBounds::padded_lifted_dot_max`] drops that assumption.
    #[inline]
    #[must_use]
    pub const fn lifted_dot_max(self) -> u128 {
        (self.k as u128) * (RING as u128) * (HALF as u128) * (Q as u128)
    }

    /// Exact maximum magnitude of `Y = <z, a_r> - <c, b_r> - <y, l_r>` for an
    /// honest challenge of weight `tau`.
    #[inline]
    #[must_use]
    pub const fn row_sum_max_honest(self) -> u128 {
        self.response_dot_max() + self.challenge_dot_max_honest() + self.lifted_dot_max()
    }

    /// Exact maximum magnitude of `Y = <z, a_r> - <c, b_r> - <y, l_r>` for an
    /// arbitrary ternary challenge `c in {-1, 0, 1}^256`.
    #[inline]
    #[must_use]
    pub const fn row_sum_max_ternary(self) -> u128 {
        self.response_dot_max() + self.challenge_dot_max_ternary() + self.lifted_dot_max()
    }

    /// Exact maximum magnitude of the row quotient `V = Y / Q` for an honest
    /// challenge of weight `tau` (`4_357_841_419`, `6_771_577_712`,
    /// `9_051_199_589`).
    #[inline]
    #[must_use]
    pub const fn quotient_max_honest(self) -> u128 {
        self.row_sum_max_honest() / (Q as u128)
    }

    /// Exact maximum magnitude of the row quotient `V = Y / Q` for an
    /// arbitrary ternary challenge (`4_357_841_527`, `6_771_577_815`,
    /// `9_051_199_687`).
    #[inline]
    #[must_use]
    pub const fn quotient_max_ternary(self) -> u128 {
        self.row_sum_max_ternary() / (Q as u128)
    }

    /// Two's-complement signed bit width needed to hold
    /// `[-quotient_max_ternary, +quotient_max_ternary]` (`34`, `34`, `35`),
    /// where width `w` represents `[-2^(w - 1), 2^(w - 1) - 1]` (`|V| < 2^(w - 1)`).
    ///
    /// The live bound assumes the padding conditions of `CubeGeometry`.
    /// On the whole cube the ML-DSA-65 box allows padded `w1` up to 15,
    /// giving `9_118_215_231 >= 2^33`. With (R), the tuple identities and
    /// the range of `L` at padded cells, `|V| <= 7_106_915_375 < 2^33`.
    /// See [`QuotientBounds::padded_quotient_signed_bits`].
    #[inline]
    #[must_use]
    pub const fn quotient_signed_bits(self) -> u32 {
        1 + self.quotient_max_ternary().bit_width()
    }

    /// Minimal number of balanced base-8 digits (each in `[-4, 3]`) whose
    /// interval `I_d = [-4 * (8^d - 1) / 7, 3 * (8^d - 1) / 7]` contains
    /// `[-quotient_max_ternary, +quotient_max_ternary]` (`12` for all three
    /// sets).
    #[inline]
    #[must_use]
    pub const fn balanced_base8_digits(self) -> u32 {
        let bound = self.quotient_max_ternary();
        let mut depth = 0_u32;
        let mut upper = 0_u128;
        while upper < bound {
            depth += 1;
            upper = 8 * upper + 3;
        }
        depth
    }

    /// Whether the existing `MlDsa44` quotient digit layout (`QUOTIENT_DIGITS
    /// = 12` balanced base-8 digits, `3` bit planes per digit) holds every
    /// admitted quotient of this parameter set.
    #[inline]
    #[must_use]
    pub const fn fits_existing_digit_layout(self) -> bool {
        self.balanced_base8_digits()
            <= dovetail_commitment::mldsa::aggregate::range_bits::QUOTIENT_DIGITS
    }

    /// Conservative no-wrap bound on `|Y - Q * V|` for any `V` representable
    /// in `depth` balanced base-8 digits (`depth <= 20`):
    /// `row_sum_max_ternary() + Q * 4 * (8^depth - 1) / 7`.
    #[inline]
    #[must_use]
    pub const fn no_wrap_bound_for_digits(self, depth: u32) -> u128 {
        assert!(depth <= 20, "digit depth overflows balanced interval bound");
        let max_v = 4 * ((1_u128 << (3 * depth)) - 1) / 7;
        self.row_sum_max_ternary() + (Q as u128) * max_v
    }

    /// Padded cells per record on one side of the coefficient cube:
    /// `max(k, l).next_power_of_two() * RING` (`1024`, `2048`, `2048`).
    #[inline]
    const fn padded_cells(self) -> usize {
        let max_dim = if self.k >= self.l { self.k } else { self.l };
        max_dim.next_power_of_two() * RING
    }

    /// Maximum magnitude of `<z, a_r>` when all `padded_cells` cells of the
    /// `z` side carry a weight and a response cell at its range bound:
    /// `padded_cells * ((Q - 1) / 2) * (gamma1 - beta - 1)`.
    #[inline]
    #[must_use]
    pub const fn padded_response_dot_max(self) -> u128 {
        let z_max = (self.gamma1 - self.beta - 1) as u128;
        (self.padded_cells() as u128) * (HALF as u128) * z_max
    }

    /// Maximum magnitude of `<y, l_r>` when all `padded_cells` cells of the
    /// `w` side carry a weight and a lifted cell of magnitude at most `Q`:
    /// `padded_cells * ((Q - 1) / 2) * Q`.
    #[inline]
    #[must_use]
    pub const fn padded_lifted_dot_max(self) -> u128 {
        (self.padded_cells() as u128) * (HALF as u128) * (Q as u128)
    }

    /// Maximum magnitude of `Y = <z, a_r> - <c, b_r> - <y, l_r>` on the whole
    /// padded cube, padding included, for an arbitrary ternary challenge:
    /// every one of the `padded_cells` cells of each side at its range bound
    /// against a weight of magnitude `(Q - 1) / 2`
    /// (`36_520_529_224_531_968`, `76_414_445_939_589_120`,
    /// `76_415_098_137_083_904`).
    ///
    /// Premise: the range rule of the response and the identities and ranges
    /// that put `y` in `[-2 * gamma2, Q]` hold at padded cells as at live
    /// ones. No premise on the weights of padded cells.
    ///
    /// If padded cells satisfy only the ranges
    /// `w1 in [0, (Q - 1) / (2 * gamma2) - 1]`, `L in [0, gamma2 - 1]`,
    /// `s in {0, 1}`, `delta in {-1, 0, 1}`, and `e in {-1, 0, 1}`, then
    /// `(N2)` puts `y` in `[-3 * gamma2, Q + gamma2]` (attained at
    /// `(w1, s, L, delta, e) = (0, 0, 0, 1, 1)` and
    /// `(top, 1, gamma2 - 1, -1, -1)`). Replacing `Q` by `Q + gamma2` in
    /// `padded_cells * ((Q - 1) / 2) * |y|_max` raises `|Y|` to
    /// `36_929_148_118_106_112`, `78_661_849_854_246_912`,
    /// `78_662_502_051_741_696` and `|V| = floor(|Y| / Q)` to
    /// `4_406_600_306`, `9_386_388_511`, `9_386_466_335`, still `34`, `35`,
    /// `35` signed bits, `12` balanced base-8 digits, and a 12-digit no-wrap
    /// bound of at most `407_746_999_800_940_836` (`MlDsa87`, a factor
    /// `22.6` below `P64 / 2`).
    #[inline]
    #[must_use]
    pub const fn padded_row_sum_max(self) -> u128 {
        self.padded_response_dot_max()
            + self.challenge_dot_max_ternary()
            + self.padded_lifted_dot_max()
    }

    /// Maximum magnitude of the row quotient `V = Y / Q` on the whole padded
    /// cube (`4_357_841_527`, `9_118_215_231`, `9_118_293_055`); for
    /// `MlDsa44`, which has no padding, it equals
    /// [`QuotientBounds::quotient_max_ternary`].
    #[inline]
    #[must_use]
    pub const fn padded_quotient_max(self) -> u128 {
        self.padded_row_sum_max() / (Q as u128)
    }

    /// Two's-complement signed bit width needed to hold
    /// `[-padded_quotient_max, +padded_quotient_max]` (`34`, `35`, `35`),
    /// where width `w` represents `[-2^(w - 1), 2^(w - 1) - 1]` (`|V| < 2^(w - 1)`).
    ///
    /// Width convention: the result is the least `w` with
    /// `padded_quotient_max < 2^(w - 1)`, that is `1` plus the bit length of
    /// the bound, so `2^(w - 2) <= padded_quotient_max < 2^(w - 1)`. For
    /// every integer `V` with `|V| <= padded_quotient_max` this gives
    /// `|V| < 2^(w - 1)`; that `V` obeys the bound is the premise of
    /// [`QuotientBounds::padded_row_sum_max`], not a fact this width adds.
    /// A compile-time assertion of this module holds both inequalities for
    /// the three sets.
    #[inline]
    #[must_use]
    pub const fn padded_quotient_signed_bits(self) -> u32 {
        1 + self.padded_quotient_max().bit_width()
    }

    /// Minimal number of balanced base-8 digits whose interval contains
    /// `[-padded_quotient_max, +padded_quotient_max]` (`12` for all three
    /// sets).
    #[inline]
    #[must_use]
    pub const fn padded_balanced_base8_digits(self) -> u32 {
        let bound = self.padded_quotient_max();
        let mut depth = 0_u32;
        let mut upper = 0_u128;
        while upper < bound {
            depth += 1;
            upper = 8 * upper + 3;
        }
        depth
    }

    /// No-wrap bound on `|Y - Q * V|` on the whole padded cube for any `V`
    /// representable in `depth` balanced base-8 digits (`depth <= 20`):
    /// `padded_row_sum_max() + Q * 4 * (8^depth - 1) / 7`.
    #[inline]
    #[must_use]
    pub const fn padded_no_wrap_bound_for_digits(self, depth: u32) -> u128 {
        assert!(depth <= 20, "digit depth overflows balanced interval bound");
        let max_v = 4 * ((1_u128 << (3 * depth)) - 1) / 7;
        self.padded_row_sum_max() + (Q as u128) * max_v
    }

    /// Upper bound on `|direct[2] - shared[2]|` in the prover's first-round
    /// `pair_sums` over live cells when every cell has magnitude at most
    /// `cell_bound`: `((l + k) * (RING / 2)) * (2 * cell_bound) * (Q - 1)`.
    #[inline]
    #[must_use]
    pub const fn prover_pair_diff_max(self, cell_bound: u64) -> u128 {
        let pairs = ((self.l + self.k) * (RING / 2)) as u128;
        pairs * (2 * cell_bound as u128) * ((Q - 1) as u128)
    }

    /// Upper bound on `|direct[2] - shared[2]|` when `pair_sums` runs over
    /// padded blocks of `padded_dimension * RING` cells on both sides.
    ///
    /// At `CELL_BOUND = 1 << 28` on a `2,048`-cell
    /// padded block (`MlDsa65` and `MlDsa87`) this is
    /// `9,214,364,837,600,034,816` (`0.0977` percent below `i64::MAX`, above
    /// `2^62`). At `1 << 27` it drops to `4,607,182,418,800,017,408 < 2^62`.
    #[inline]
    #[must_use]
    pub const fn prover_padded_pair_diff_max(self, cell_bound: u64) -> u128 {
        let pairs = self.padded_cells() as u128;
        pairs * (2 * cell_bound as u128) * ((Q - 1) as u128)
    }

    /// Upper bound on the prover's 64-bit `(Q1)` row sum
    /// `direct[0] + direct[1] - row_sum(c, b_r) - (shared[0] + shared[1])`
    /// over padded blocks of `padded_dimension * RING` cells on both sides
    /// and `RING` challenge cells when every cell has magnitude at most
    /// `cell_bound`: `(2 * padded_cells + RING) * cell_bound * ((Q - 1) / 2)`.
    ///
    /// At `CELL_BOUND = 1 << 28` on a `2,048`-cell
    /// padded block (`MlDsa65` and `MlDsa87`) this is
    /// `4,895,131,319,975,018,496` (above `2^62`, below `i64::MAX`). At
    /// `1 << 27` it drops to `2,447,565,659,987,509,248 < 2^62`.
    #[inline]
    #[must_use]
    pub const fn prover_padded_row_sum_max(self, cell_bound: u64) -> u128 {
        let terms = (2 * self.padded_cells() + RING) as u128;
        terms * (cell_bound as u128) * (HALF as u128)
    }

    /// Upper bound on `|(1 - gamma2) * sum_{p < k * 128} l_(r, 2p)|`, the
    /// even-weight offset of the prover's first round.
    #[inline]
    #[must_use]
    pub const fn prover_offset_max(self) -> u128 {
        let even_terms = (self.k * (RING / 2)) as u128;
        ((self.gamma2 - 1) as u128) * even_terms * (HALF as u128)
    }

    /// Upper bound on `|direct[0] - shared[0] + offsets[row]|` on a padded
    /// block when every cell has magnitude at most `cell_bound`.
    #[inline]
    #[must_use]
    pub const fn prover_padded_constant_max(self, cell_bound: u64) -> u128 {
        let padded_cells = self.padded_cells() as u128;
        let even_offset = ((self.gamma2 - 1) as u128) * (padded_cells / 2) * (HALF as u128);
        padded_cells * (cell_bound as u128) * (HALF as u128) + even_offset
    }

    /// Largest magnitude across all 64-bit integer sums of
    /// a padded block (`row_sum`, `constant[row]`,
    /// and `direct[2] - shared[2]`) at cell bound `cell_bound`.
    ///
    /// The bound covers each partial sum under four assumptions.
    ///
    /// 1. Every cell of `z`, `c`, and the lifted value `y` including its
    ///    constant term has magnitude at most `cell_bound`.
    /// 2. Centered weights. Every weight `a_(i,r,j)`, `b_(i,r,j)` and
    ///    `l_(r,j)` has magnitude at most `(Q - 1) / 2 = 4,190,208`, so a
    ///    difference of two weights has magnitude at most `Q - 1`. With
    ///    weights in `[0, Q - 1]` the row-sum bound doubles to
    ///    `9,790,262,639,950,036,992` on blocks of `2,048` cells, above
    ///    `i64::MAX`.
    /// 3. Block size. A block has at most `2,048` cells a side (the padded
    ///    cube of `MlDsa65` and `MlDsa87`; `1,024` for `MlDsa44`) and `256`
    ///    challenge cells.
    /// 4. The bound is not raised. On blocks of `2,048` cells the largest
    ///    sum is the pair difference `2,048 * 2 * cell_bound * (Q - 1)`; the
    ///    largest `cell_bound` for which it is at most
    ///    `i64::MAX = 9,223,372,036,854,775,807` is `268,697,856`, which is
    ///    `1 << 28` plus `262,400` (a factor of about `1.000977`). At
    ///    `268,697,857` it is above `i64::MAX`.
    ///
    /// Figures at `cell_bound = 1 << 28`:
    ///
    /// - `MlDsa44`, blocks of `1,024` cells: row sum at most
    ///   `2,591,540,110,575,009,792` (below `2^62`), `constant[row]` at most
    ///   `1,151,999,912,001,404,928` (below `2^61`), of which the offset
    ///   `(gamma2 - 1) * 512 * (Q - 1) / 2` is `204,307,301,400,576` (below
    ///   `2^48`), pair difference at most
    ///   `4,607,182,418,800,017,408 = 2^62 - 2^52`.
    /// - `MlDsa65` and `MlDsa87`, blocks of `2,048` cells: row sum at most
    ///   `4,895,131,319,975,018,496` (above `2^62`), `constant[row]` at most
    ///   `2,304,714,907,066,564,608` (below `2^61`), of which the offset
    ///   `(gamma2 - 1) * 1,024 * (Q - 1) / 2` is `1,123,697,666,555,904`
    ///   (above `2^48`, below `2^50`), pair difference at most
    ///   `9,214,364,837,600,034,816 = 2^63 - 2^53`, which is
    ///   `2^53 - 1 = 9,007,199,254,740,991` below `i64::MAX` (`0.0977`
    ///   percent).
    ///
    /// The pair-difference bound is met when the cells of `z` and the lifted
    /// values alternate in sign at the bound against weights that alternate
    /// in sign at `(Q - 1) / 2`, with opposite signs on the two sides;
    /// nothing in the gate excludes that pattern. Both sides use the padded
    /// block, equal to `k * RING` for ML-DSA-44. With the bound
    /// of [`QuotientBounds::max_prover_cell_bound`] (`1 << 27`) in the place
    /// of `1 << 28`, and premises 1 to 3, every sum is below `2^62`.
    #[inline]
    #[must_use]
    pub const fn prover_max_sum(self, cell_bound: u64) -> u128 {
        let row = self.prover_padded_row_sum_max(cell_bound);
        let constant = self.prover_padded_constant_max(cell_bound);
        let quad = self.prover_padded_pair_diff_max(cell_bound);
        let max_rc = if row >= constant { row } else { constant };
        if max_rc >= quad {
            max_rc
        } else {
            quad
        }
    }

    /// Largest power-of-two prover cell bound for which every 64-bit integer
    /// sum on a padded block stays strictly below `2^62` (`1 << 28` for
    /// `MlDsa44`, `1 << 27` for `MlDsa65` and `MlDsa87`).
    #[inline]
    #[must_use]
    pub const fn max_prover_cell_bound(self) -> u64 {
        let mut bound = 1_u64;
        while bound <= (1_u64 << MAX_CELL_BOUND_SHIFT)
            && self.prover_max_sum(bound << 1) < PROVER_SUM_LIMIT
        {
            bound <<= 1;
        }
        assert!(
            self.prover_max_sum(bound) < PROVER_SUM_LIMIT,
            "no power-of-two cell bound keeps prover 64-bit sums below 2^62"
        );
        bound
    }
}

/// Row-quotient bounds for `set`.
#[inline]
#[must_use]
pub const fn quotient_bounds(set: ParameterSet) -> QuotientBounds {
    QuotientBounds::for_set(set)
}

/// Largest power-of-two prover cell bound for `set` such that every 64-bit
/// integer sum in the bound on a padded block stays strictly below
/// `2^62` (`1 << 28` for `MlDsa44`, `1 << 27` for `MlDsa65` and `MlDsa87`).
#[inline]
#[must_use]
pub const fn max_prover_cell_bound(set: ParameterSet) -> u64 {
    quotient_bounds(set).max_prover_cell_bound()
}
