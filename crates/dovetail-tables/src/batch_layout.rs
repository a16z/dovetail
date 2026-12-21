//! Canonical table identities and LSB-first batch addressing.
//!
//! The first eight index bits select a coefficient, followed by the padded
//! module index and then the live record index. Records are never padded.
//! The hint slack has one cell per record and no lower index bits.
use crate::profile::LaneProfile;
use dovetail_mldsa::{params::RING_DEGREE, Params};

/// Coefficient count and low-coordinate cube size.
pub const RING: usize = RING_DEGREE;
/// Low-coordinate bits selecting a coefficient.
pub const COEFFICIENT_VARIABLES: usize = 8;

/// Stable main-table identity. The columns of the signed hint tuple
/// `(L, s, delta, e)` are those of `dovetail_mldsa::hint_tuple`; every
/// column but the slack has one cell per coefficient of every module index.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(usize)]
pub enum Column {
    /// Centered response.
    Z = 0,
    /// Shifted low part `L` of the approximate commitment, in `[0, gamma2)`.
    L = 1,
    /// Sign bit `s` of the low part.
    S = 2,
    /// Hint step `delta`: zero without a hint, `2s - 1` with one.
    Delta = 3,
    /// Wrap `e` of the high part, in `{-1, 0, 1}`.
    E = 4,
    /// Hint slack: omega minus the record's hint count, one cell per record.
    Slack = 5,
    /// Sampler A cells; zero until the sampler tables are attached.
    SamplerA = 6,
    /// Sampler B cells; zero until the sampler tables are attached.
    SamplerB = 7,
}
impl Column {
    /// Every main column exactly once, in index order.
    pub const ALL: [Self; 8] = [
        Self::Z,
        Self::L,
        Self::S,
        Self::Delta,
        Self::E,
        Self::Slack,
        Self::SamplerA,
        Self::SamplerB,
    ];
    /// Stable index in the main table registry.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
    /// The column's name in the format's roster.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Z => "z",
            Self::L => "L",
            Self::S => "s",
            Self::Delta => "delta",
            Self::E => "e",
            Self::Slack => "slack",
            Self::SamplerA => "sampler_A",
            Self::SamplerB => "sampler_B",
        }
    }
}

/// Both module indices are zero-padded to this power-of-two dimension.
#[must_use]
pub fn padded_dimension(params: &Params) -> usize {
    params.k().max(params.l()).next_power_of_two()
}

/// Checked main-table cube for one admitted profile; all record rows are live.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BatchLayout {
    profile: LaneProfile,
}
impl BatchLayout {
    /// Profile admission precedes any allocation.
    #[must_use]
    pub const fn new(profile: LaneProfile) -> Self {
        Self { profile }
    }
    /// Trusted profile selecting this layout.
    #[must_use]
    pub const fn profile(self) -> LaneProfile {
        self.profile
    }
    /// Number of live records.
    #[must_use]
    pub fn rows(self) -> usize {
        self.profile.batch_size()
    }
    /// Padded module dimension.
    #[must_use]
    pub fn dimension(self) -> usize {
        padded_dimension(self.profile.descriptor().parameter_set().params())
    }
    /// Cells in one record's coefficient/module block.
    #[must_use]
    pub fn row_cells(self) -> usize {
        self.dimension() * RING
    }
    /// Number of cells per main column on the coefficient cube.
    #[must_use]
    pub fn cells(self) -> usize {
        self.rows() * self.row_cells()
    }
    /// Cells of one record in a main column: one in the slack, the
    /// coefficient/module block in every other column.
    #[must_use]
    pub fn record_cells(self, column: Column) -> usize {
        match column {
            Column::Slack => 1,
            Column::Z
            | Column::L
            | Column::S
            | Column::Delta
            | Column::E
            | Column::SamplerA
            | Column::SamplerB => self.row_cells(),
        }
    }
    /// Number of cells of a main column.
    #[must_use]
    pub fn column_cells(self, column: Column) -> usize {
        self.rows() * self.record_cells(column)
    }
    /// Variables in coefficient, module, record order, low bit first.
    #[must_use]
    pub fn num_vars(self) -> usize {
        self.cells().ilog2() as usize
    }
    /// Checked flat address; padding modules are included in the address space.
    #[must_use]
    pub fn index(self, row: usize, module: usize, coefficient: usize) -> Option<usize> {
        (row < self.rows() && module < self.dimension() && coefficient < RING)
            .then(|| (row * self.dimension() + module) * RING + coefficient)
    }
    /// Public matrix address: coefficient, column module, row module, record.
    #[must_use]
    pub fn matrix_index(self, row: usize, i: usize, j: usize, coefficient: usize) -> Option<usize> {
        (row < self.rows() && i < self.dimension() && j < self.dimension() && coefficient < RING)
            .then(|| ((row * self.dimension() + i) * self.dimension() + j) * RING + coefficient)
    }
}

/// Per-record coefficient cube geometry for any FIPS 204 `ParameterSet`.
///
/// The `w` side holds `k * 256` live cells (approximate commitment, hint tuple
/// `(L, s, delta, e)`, high part `w1`) and the `z` side holds `l * 256` live
/// cells (response `z`). Both sides share one padded Boolean cube of
/// `padded_dimension = max(k, l).next_power_of_two()` module blocks
/// (`256 * padded_dimension` cells, `8 + log2(padded_dimension)` local
/// variables). Padding cells are `k * 256..padded_cells` on the `w` side and
/// `l * 256..padded_cells` on the `z` side; an honest witness holds zero
/// there.
///
/// Committed columns with padded cells, per set. The columns of the two
/// sides are `z` (`z` side) and `L`, `s`, `delta`, `e` (`w` side) of
/// [`Column`]; cell ranges are local to a record and inclusive:
///
/// - `MlDsa44` (`k = l = 4`, cube of `1,024` cells): none on either side.
/// - `MlDsa65` (`k = 6`, `l = 5`, cube of `2,048` cells): `z` at cells
///   `1280..=2047` (`768` cells); each of `L`, `s`, `delta`, `e` at cells
///   `1536..=2047` (`512` cells, module blocks `6` and `7`).
/// - `MlDsa87` (`k = 8`, `l = 7`, cube of `2,048` cells): `z` at cells
///   `1792..=2047` (`256` cells); no padded cell on the `w` side.
///
/// The high part `w1` and its bit tables are not committed columns: they are
/// readings of the hash source. The slack has one cell per record and the
/// sampler columns are cells of neither side; nothing below is about them,
/// nor about a column that a later wiring adds.
///
/// Soundness condition of any wiring of these forms. No range rule, tuple
/// identity or hint-weight identity forces a padded cell to zero. A wiring
/// must meet (R), and for each of the two sides one of (A) and (B); the
/// choice may differ between the sides.
///
/// (R) Readings, required under both choices. For every record and every
/// cell of the module blocks `k..padded_dimension` of the `w` side, the
/// reading of `w1` and the reading of each bit table of `w1` are defined as
/// `0`. The wiring must fix this as a public fact: the hash source has no
/// positions for those blocks. (R) does not depend on the weights of (Q1):
/// sum-check (A) of the quotient stage ends in the value of `w1` at a point
/// of the padded cube, and the tuple zero-check, stated over the whole cube,
/// ends in the values of `w1` and of its bit tables at such a point, so
/// without (R) these content claims have no answer under either choice.
/// Such blocks exist for `MlDsa65` only (blocks `6` and `7`).
///
/// (A) Zero weights. For every record `i`, every live row `r` and every
/// padded cell `j` of the side, the linear form of the quotient relation
/// (Q1) has weight zero: `a_(i,r,j) = 0` for `j >= l * 256` on the `z` side,
/// `l_(r,j) = 0` for `j >= k * 256` on the `w` side.
///
/// (B) Zero cells. For every record and every padded cell `j` of the side, a
/// check inside the proof against the public selector
/// [`CubeGeometry::padding_selector`] forces to zero every committed column
/// of the side that has padded cells (the list above): `z` on the `z` side,
/// and each of `L`, `s`, `delta`, `e` on the `w` side. Two clauses go with
/// (B):
///
/// 1. On the `w` side,
///    `kappa = (1 - gamma2) sum_r eq(rho_row, r) sum_j l_(r,j)` in the
///    batched relation sums, for every live row `r`, the live `w` cells
///    `j < k * 256` only. Because the lifted commitment value of (N2) is
///    `y = 2 gamma2 w1 + gamma2 s + L - 2 gamma2 delta - e + (1 - gamma2)`,
///    an all-zero tuple `(s, delta, e, L, w1) = (0, 0, 0, 0, 0)` on a
///    padded `w` cell lifts to `y = 1 - gamma2`, not `0`: `-261,887` for
///    `gamma2 = (q - 1) / 32 = 261,888` (`MlDsa65`, which has `512` padded
///    `w` cells, and `MlDsa87`, which has none) and `-95,231` for
///    `gamma2 = (q - 1) / 88 = 95,232` (`MlDsa44`, which has none).
///    Summing `kappa` over padded `w` cells shifts the relation of row `r`
///    by `(1 - gamma2) sum_{j >= k * 256} l_(r,j)`; unless that sum is `0`
///    modulo `q`, this breaks completeness for honest `MlDsa65` signatures.
/// 2. For every committed column of the list above and every padded cell of
///    it, the zero-check is on the integer value of the cell
///    (`padding_selector * value = 0`), not on the bit planes or digits of
///    a shifted encoding of the value. For `z` the range rule holds the bit
///    planes of `z + (gamma1 - beta - 1)`, whose all-zero planes decode to
///    `z = -(gamma1 - beta - 1)`, not `0`. For `L` the range rule has shift
///    `0`, so all-zero planes and a zero value agree. For `s`, `delta` and
///    `e` the clause applies to the value under any encoding.
///
/// What differs: under (A) a padded cell of the side has weight zero in (Q1),
/// which admits any value there (the range rule and, on the `w` side, the tuple
/// and hint-weight checks still read it); under (B) with its two clauses and (R) it has any weight,
/// holds zero, its lifted value without the constant is zero and `kappa`
/// counts live cells. What does not differ: when each side meets (A) or (B), for every record
/// and every live row the integer `Y` of (Q1) is a sum over live cells, so
/// the bounds of `crate::quotient::QuotientBounds` that count live cells
/// hold under (A) and under (B) alike, and so do its bounds on the whole
/// padded cube. On a side that meets neither, the padded cells are free
/// cells of the prover against the six congruences of a record; the bounds
/// that count live cells then do not hold, and the bounds on the whole
/// padded cube hold under their own premise only (the range rule of the
/// response and the identities and ranges of the lifted value checked at
/// every cell of the cube).
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub struct CubeGeometry {
    k: usize,
    l: usize,
    padded_dim: usize,
}

impl CubeGeometry {
    /// Coefficient cube geometry of `set`.
    #[inline]
    #[must_use]
    pub const fn for_set(set: dovetail_mldsa::ParameterSet) -> Self {
        Self::for_params(set.params())
    }

    /// Coefficient cube geometry of `params`.
    #[inline]
    #[must_use]
    pub const fn for_params(params: &Params) -> Self {
        let k = params.k();
        let l = params.l();
        let max_dim = if k >= l { k } else { l };
        Self {
            k,
            l,
            padded_dim: max_dim.next_power_of_two(),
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

    /// Power-of-two padded module dimension, `max(k, l).next_power_of_two()`.
    #[inline]
    #[must_use]
    pub const fn padded_dimension(self) -> usize {
        self.padded_dim
    }

    /// Module coordinate count, `log2(padded_dimension)`.
    #[inline]
    #[must_use]
    pub const fn module_variables(self) -> usize {
        self.padded_dim.ilog2() as usize
    }

    /// Local variable count of one record's coefficient cube:
    /// `COEFFICIENT_VARIABLES + module_variables` (`10` for `MlDsa44`, `11`
    /// for `MlDsa65` and `MlDsa87`).
    #[inline]
    #[must_use]
    pub const fn local_variables(self) -> usize {
        COEFFICIENT_VARIABLES + self.module_variables()
    }

    /// Total cells of one record on the padded coefficient cube.
    #[inline]
    #[must_use]
    pub const fn padded_cells(self) -> usize {
        self.padded_dim * RING
    }

    /// Live cells of one record on the `w` side (`k * RING`).
    #[inline]
    #[must_use]
    pub const fn w_cells(self) -> usize {
        self.k * RING
    }

    /// Live cells of one record on the `z` side (`l * RING`).
    #[inline]
    #[must_use]
    pub const fn z_cells(self) -> usize {
        self.l * RING
    }

    /// Padding module blocks on the `w` side (`padded_dimension - k`).
    #[inline]
    #[must_use]
    pub const fn w_padding_modules(self) -> usize {
        self.padded_dim - self.k
    }

    /// Padding module blocks on the `z` side (`padded_dimension - l`).
    #[inline]
    #[must_use]
    pub const fn z_padding_modules(self) -> usize {
        self.padded_dim - self.l
    }

    /// Padding cells of one record on the `w` side (`(padded_dimension - k) * RING`).
    #[inline]
    #[must_use]
    pub const fn w_padding_cells(self) -> usize {
        self.padded_cells() - self.w_cells()
    }

    /// Padding cells of one record on the `z` side (`(padded_dimension - l) * RING`).
    #[inline]
    #[must_use]
    pub const fn z_padding_cells(self) -> usize {
        self.padded_cells() - self.z_cells()
    }

    /// Whether local cell `cell` is a padding cell on the `w` side.
    #[inline]
    #[must_use]
    pub const fn is_w_padding(self, cell: usize) -> bool {
        cell >= self.w_cells() && cell < self.padded_cells()
    }

    /// Whether local cell `cell` is a padding cell on the `z` side.
    #[inline]
    #[must_use]
    pub const fn is_z_padding(self, cell: usize) -> bool {
        cell >= self.z_cells() && cell < self.padded_cells()
    }

    /// Half-open range of local padding cells on the `w` side.
    #[inline]
    #[must_use]
    pub const fn w_padding_range(self) -> core::ops::Range<usize> {
        self.w_cells()..self.padded_cells()
    }

    /// Half-open range of local padding cells on the `z` side.
    #[inline]
    #[must_use]
    pub const fn z_padding_range(self) -> core::ops::Range<usize> {
        self.z_cells()..self.padded_cells()
    }

    /// Whether both sides fill the padded cube without padding (`k == l == padded_dimension`).
    #[inline]
    #[must_use]
    pub const fn fills_cube(self) -> bool {
        self.k == self.padded_dim && self.l == self.padded_dim
    }

    /// Whether a `w`-side record block has length `padded_cells` and is zero on
    /// every `w`-side padding cell.
    ///
    /// A predicate on a witness held in the clear: it says that an honest
    /// witness is well formed and proves nothing to a verifier. See the
    /// soundness condition of [`CubeGeometry`].
    #[inline]
    #[must_use]
    pub const fn w_padding_is_zero(self, record: &[i64]) -> bool {
        if record.len() != self.padded_cells() {
            return false;
        }
        let mut cell = self.w_cells();
        while cell < self.padded_cells() {
            if record[cell] != 0 {
                return false;
            }
            cell += 1;
        }
        true
    }

    /// Whether a `z`-side record block has length `padded_cells` and is zero on
    /// every `z`-side padding cell.
    ///
    /// A predicate on a witness held in the clear: it says that an honest
    /// witness is well formed and proves nothing to a verifier. See the
    /// soundness condition of [`CubeGeometry`].
    #[inline]
    #[must_use]
    pub const fn z_padding_is_zero(self, record: &[i64]) -> bool {
        if record.len() != self.padded_cells() {
            return false;
        }
        let mut cell = self.z_cells();
        while cell < self.padded_cells() {
            if record[cell] != 0 {
                return false;
            }
            cell += 1;
        }
        true
    }

    /// Live cells of one record on `side`: `k * RING` on the `w` side and
    /// `l * RING` on the `z` side.
    #[inline]
    #[must_use]
    pub const fn live_cells(self, side: CubeSide) -> usize {
        match side {
            CubeSide::W => self.w_cells(),
            CubeSide::Z => self.z_cells(),
        }
    }

    /// The public selector of the padded cells of `side` at local cell
    /// `cell`: `1` on a padded cell of the cube, `0` on a live cell and on
    /// every index outside the cube.
    ///
    /// The selector is a function of `(k, l)` alone, so a verifier computes
    /// it without the witness. On the cube it is the indicator of
    /// `live_cells(side)..padded_cells`, and with the indicator of the live
    /// cells it partitions the cube. Under choice (B) of the soundness
    /// condition of [`CubeGeometry`] it is the table against which a check
    /// inside the proof forces to zero the value of every committed column
    /// at its padded cells (`z` on the `z` side; `L`, `s`, `delta`, `e` on
    /// the `w` side, with a `kappa` that counts live cells). Under choice
    /// (A) it is the set on which the weights of (Q1) are zero. Under both
    /// choices the readings of `w1` and of its bit tables are zero on the
    /// padded module blocks of the `w` side (condition (R)).
    #[inline]
    #[must_use]
    pub const fn padding_selector(self, side: CubeSide, cell: usize) -> u8 {
        let padded = match side {
            CubeSide::W => self.is_w_padding(cell),
            CubeSide::Z => self.is_z_padding(cell),
        };
        padded as u8
    }

    /// Number of cells of the cube on which the selector of `side` is `1`:
    /// `padded_cells - live_cells(side)`.
    #[inline]
    #[must_use]
    pub const fn padding_selector_weight(self, side: CubeSide) -> usize {
        self.padded_cells() - self.live_cells(side)
    }
}

/// A side of the padded coefficient cube of one record.
#[derive(Clone, Copy)]
#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
pub enum CubeSide {
    /// The commitment side: the hint tuple `(L, s, delta, e)` and the high
    /// part, `k * 256` live cells.
    W,
    /// The response side: `z`, `l * 256` live cells.
    Z,
}

/// Coefficient cube geometry for `set`.
#[inline]
#[must_use]
pub const fn cube_geometry(set: dovetail_mldsa::ParameterSet) -> CubeGeometry {
    CubeGeometry::for_set(set)
}

const _: () = {
    use dovetail_mldsa::ParameterSet;
    let g44 = cube_geometry(ParameterSet::MlDsa44);
    assert!(g44.padded_dimension() == 4);
    assert!(g44.module_variables() == 2);
    assert!(g44.local_variables() == 10);
    assert!(g44.padded_cells() == 1 << 10);
    assert!(g44.w_cells() == 1024 && g44.z_cells() == 1024);
    assert!(g44.w_padding_cells() == 0 && g44.z_padding_cells() == 0);
    assert!(g44.fills_cube());

    let g65 = cube_geometry(ParameterSet::MlDsa65);
    assert!(g65.padded_dimension() == 8);
    assert!(g65.local_variables() == 11);
    assert!(g65.w_cells() == 1536 && g65.z_cells() == 1280);
    assert!(g65.w_padding_cells() == 512 && g65.z_padding_cells() == 768);
    assert!(!g65.fills_cube());

    let g87 = cube_geometry(ParameterSet::MlDsa87);
    assert!(g87.padded_dimension() == 8);
    assert!(g87.local_variables() == 11);
    assert!(g87.w_cells() == 2048 && g87.z_cells() == 1792);
    assert!(g87.w_padding_cells() == 0 && g87.z_padding_cells() == 256);
    assert!(!g87.fills_cube());

    assert!(g44.padding_selector_weight(CubeSide::W) == 0);
    assert!(g44.padding_selector_weight(CubeSide::Z) == 0);
    assert!(g65.padding_selector_weight(CubeSide::W) == 512);
    assert!(g65.padding_selector_weight(CubeSide::Z) == 768);
    assert!(g87.padding_selector_weight(CubeSide::W) == 0);
    assert!(g87.padding_selector_weight(CubeSide::Z) == 256);
};

/// The zero tuple, each basis vector and a mixed tuple in (w1, s, L, delta, e) order.
#[cfg(test)]
pub(crate) const LIFT_CELLS: [[i64; 5]; 7] = [
    [0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 0, 1, 0],
    [0, 0, 0, 0, 1],
    [3, 1, 5, -1, 1],
];

#[cfg(test)]
mod tests {
    use super::*;
    use dovetail_mldsa::ParameterSet;

    #[test]
    fn main_column_order_and_names_are_stable() {
        assert_eq!(
            Column::ALL.map(Column::name),
            [
                "z",
                "L",
                "s",
                "delta",
                "e",
                "slack",
                "sampler_A",
                "sampler_B"
            ]
        );
        let off_lane = [Column::Z, Column::L, Column::Slack].map(Column::index);
        assert_eq!(off_lane, [0, 1, 5]);
        assert_eq!(Column::ALL.map(Column::index), [0, 1, 2, 3, 4, 5, 6, 7]);
    }
    #[test]
    fn indices_are_lsb_first_and_the_slack_has_one_cell_per_record() {
        let layout = BatchLayout::new(LaneProfile::new(ParameterSet::MlDsa44, 256).unwrap());
        assert_eq!(
            (layout.dimension(), layout.cells(), layout.num_vars()),
            (4, 1 << 18, 18)
        );
        for column in Column::ALL {
            let per_record = if column == Column::Slack { 1 } else { 1 << 10 };
            assert_eq!(layout.record_cells(column), per_record);
            assert_eq!(layout.column_cells(column), 256 * per_record);
        }
        assert_eq!(layout.index(1, 2, 3), Some(1539));
        assert_eq!(layout.index(256, 0, 0), None);
        assert_eq!(layout.index(0, 4, 0), None);
        assert_eq!(layout.index(0, 0, 256), None);
        for (row, module, coefficient) in
            [(usize::MAX, 0, 0), (0, usize::MAX, 0), (0, 0, usize::MAX)]
        {
            assert_eq!(layout.index(row, module, coefficient), None);
        }
        for (row, i, j, coefficient) in [
            (usize::MAX, 0, 0, 0),
            (0, usize::MAX, 0, 0),
            (0, 0, usize::MAX, 0),
            (0, 0, 0, usize::MAX),
        ] {
            assert_eq!(layout.matrix_index(row, i, j, coefficient), None);
        }
        assert_eq!(padded_dimension(ParameterSet::MlDsa65.params()), 8);
        let large = BatchLayout::new(LaneProfile::new(ParameterSet::MlDsa44, 1024).unwrap());
        assert_eq!((large.cells(), large.num_vars()), (1 << 20, 20));
    }

    #[test]
    fn cube_geometry_matches_fips_204_ranks_and_padding_for_all_sets() {
        // FIPS 204 Table 1 ranks (k, l) and independent power-of-two padding.
        let cases = [
            (ParameterSet::MlDsa44, 4_usize, 4_usize, 4_usize, 10_usize),
            (ParameterSet::MlDsa65, 6, 5, 8, 11),
            (ParameterSet::MlDsa87, 8, 7, 8, 11),
        ];
        assert_eq!(cases.len(), ParameterSet::ALL.len());
        for (set, k, l, dim, local) in cases {
            let g = cube_geometry(set);
            assert_eq!(g, CubeGeometry::for_params(set.params()), "{}", set.name());
            assert_eq!((g.k(), g.l()), (k, l), "{}", set.name());
            assert_eq!(g.padded_dimension(), dim, "{}", set.name());
            assert_eq!(
                g.padded_dimension(),
                padded_dimension(set.params()),
                "{}",
                set.name()
            );
            assert_eq!(g.local_variables(), local, "{}", set.name());
            assert_eq!(g.module_variables(), local - 8, "{}", set.name());
            assert_eq!(g.padded_cells(), dim * 256, "{}", set.name());
            assert_eq!(g.w_cells(), k * 256, "{}", set.name());
            assert_eq!(g.z_cells(), l * 256, "{}", set.name());
            assert_eq!(g.w_padding_modules(), dim - k, "{}", set.name());
            assert_eq!(g.z_padding_modules(), dim - l, "{}", set.name());
            assert_eq!(g.w_padding_cells(), (dim - k) * 256, "{}", set.name());
            assert_eq!(g.z_padding_cells(), (dim - l) * 256, "{}", set.name());
            assert_eq!(g.w_padding_range(), k * 256..dim * 256, "{}", set.name());
            assert_eq!(g.z_padding_range(), l * 256..dim * 256, "{}", set.name());
            // Exhaustive check over every local cell in the padded cube plus one past.
            for cell in 0..=g.padded_cells() {
                assert_eq!(
                    g.is_w_padding(cell),
                    (k * 256..dim * 256).contains(&cell),
                    "{} w cell {cell}",
                    set.name()
                );
                assert_eq!(
                    g.is_z_padding(cell),
                    (l * 256..dim * 256).contains(&cell),
                    "{} z cell {cell}",
                    set.name()
                );
            }

            let layout = BatchLayout::new(LaneProfile::new(set, 256).unwrap());
            let geometry = cube_geometry(set);
            assert_eq!(geometry.padded_dimension(), layout.dimension());
            assert_eq!(geometry.padded_cells(), layout.row_cells());
            assert_eq!(geometry.local_variables() + 8, layout.num_vars());
        }
    }

    #[test]
    fn padding_zero_rule_accepts_zero_and_refuses_every_nonzero_padding_cell() {
        for set in ParameterSet::ALL {
            let g = cube_geometry(set);
            let mut w_rec = vec![0_i64; g.padded_cells()];
            let mut z_rec = vec![0_i64; g.padded_cells()];
            // Live cells may be nonzero.
            w_rec[..g.w_cells()].fill(17);
            z_rec[..g.z_cells()].fill(-19);
            assert!(g.w_padding_is_zero(&w_rec), "{}", set.name());
            assert!(g.z_padding_is_zero(&z_rec), "{}", set.name());
            assert!(!g.w_padding_is_zero(&w_rec[..g.padded_cells() - 1]));
            assert!(!g.z_padding_is_zero(&z_rec[..g.padded_cells() - 1]));
            // Flipping any single padding cell violates the zero rule.
            for cell in g.w_padding_range() {
                w_rec[cell] = 1;
                assert!(!g.w_padding_is_zero(&w_rec), "{} w cell {cell}", set.name());
                w_rec[cell] = 0;
            }
            for cell in g.z_padding_range() {
                z_rec[cell] = -1;
                assert!(!g.z_padding_is_zero(&z_rec), "{} z cell {cell}", set.name());
                z_rec[cell] = 0;
            }
        }
    }

    /// Smallest power of two that is at least `n`, by doubling.
    fn power_of_two_at_least(n: usize) -> usize {
        let mut power = 1;
        while power < n {
            power *= 2;
        }
        power
    }

    #[test]
    fn padding_selector_partitions_the_cube_for_all_sets() {
        const COEFFICIENTS: usize = 256;
        // FIPS 204 Table 1 ranks (k, l).
        let cases = [
            (ParameterSet::MlDsa44, 4_usize, 4_usize),
            (ParameterSet::MlDsa65, 6, 5),
            (ParameterSet::MlDsa87, 8, 7),
        ];
        assert_eq!(cases.len(), ParameterSet::ALL.len());
        for (set, k, l) in cases {
            let g = cube_geometry(set);
            let cube = power_of_two_at_least(k.max(l)) * COEFFICIENTS;
            for (side, live) in [
                (CubeSide::W, k * COEFFICIENTS),
                (CubeSide::Z, l * COEFFICIENTS),
            ] {
                assert_eq!(g.live_cells(side), live, "{} {side:?}", set.name());
                let mut ones = 0;
                let mut zeros = 0;
                for cell in 0..cube {
                    let selected = g.padding_selector(side, cell);
                    // On the cube the selector is the indicator of the cells
                    // at and above the live count.
                    assert_eq!(
                        selected,
                        u8::from(cell >= live),
                        "{} {side:?} cell {cell}",
                        set.name()
                    );
                    ones += usize::from(selected == 1);
                    zeros += usize::from(selected == 0);
                }
                assert_eq!(zeros, live, "{} {side:?}", set.name());
                assert_eq!(ones, cube - live, "{} {side:?}", set.name());
                assert_eq!(ones + zeros, cube, "{} {side:?}", set.name());
                assert_eq!(
                    g.padding_selector_weight(side),
                    cube - live,
                    "{} {side:?}",
                    set.name()
                );
                // Outside the cube the selector is zero.
                for cell in [cube, cube + 1, 2 * cube, usize::MAX] {
                    assert_eq!(g.padding_selector(side, cell), 0, "{} {side:?}", set.name());
                }
            }
        }
    }

    #[test]
    fn zero_tuple_lifts_to_one_minus_gamma2_and_zero_response_planes_are_nonzero() {
        use crate::{
            prime_sources::range::range_planes_for, profile::response_bound, quotient::lifted,
        };
        use dovetail_mldsa::params::Q;
        use dovetail_proof::field::Ext2;
        use jolt_field::{Ring, Zero};

        let zero = Ext2::zero();

        // (set, gamma2 divisor of Q - 1, expected y on an all-zero tuple, padded w cells)
        let cases = [
            (ParameterSet::MlDsa44, 88_u32, -95_231_i64, 0_usize),
            (ParameterSet::MlDsa65, 32, -261_887, 512),
            (ParameterSet::MlDsa87, 32, -261_887, 0),
        ];
        assert_eq!(cases.len(), ParameterSet::ALL.len());
        for (set, g2_div, expected_y, expected_w_padding) in cases {
            let params = set.params();
            let gamma2 = i64::from(params.gamma2());
            assert_eq!(gamma2, i64::from((Q - 1) / g2_div), "{}", set.name());
            // (N2): y = 2 * gamma2 * w1 + gamma2 * s + L - 2 * gamma2 * delta - e + (1 - gamma2)
            // at (w1, s, L, delta, e) = (0, 0, 0, 0, 0).
            let lift = |w1: i64, s: i64, low: i64, delta: i64, wrap: i64| -> i64 {
                2 * gamma2 * w1 + gamma2 * s + low - 2 * gamma2 * delta - wrap + (1 - gamma2)
            };
            let y_int = lift(0, 0, 0, 0, 0);
            assert_eq!(y_int, expected_y, "{}", set.name());
            assert_ne!(y_int, 0, "{}", set.name());

            // In the batched relation, y° = 0 on an all-zero tuple while the
            // constant term (1 - gamma2) remains nonzero.
            let y_deg = lifted(params, [zero; 5]);
            assert_eq!(y_deg, zero, "{}", set.name());
            let y_ext = y_deg + Ext2::from_i64(1 - gamma2);
            assert_eq!(y_ext, Ext2::from_i64(expected_y), "{}", set.name());
            assert_ne!(y_ext, zero, "{}", set.name());
            assert_eq!(
                cube_geometry(set).w_padding_cells(),
                expected_w_padding,
                "{}",
                set.name()
            );

            // All-zero bit planes of the shifted response rule decode to
            // -(gamma1 - beta - 1), not 0.
            let decoded_zero_planes = range_planes_for(set).response().decode(0).unwrap();
            assert_eq!(
                decoded_zero_planes,
                -i64::from(response_bound(set)),
                "{}",
                set.name()
            );
            assert_ne!(decoded_zero_planes, 0, "{}", set.name());
        }
    }

    /// The form (N2) of the doc of [`CubeGeometry`], written here as the
    /// independent reference that the crate's lift code is compared with:
    /// `y` at the cell `(w1, s, L, delta, e)`.
    fn reference_lift(gamma2: i64, [w1, s, low, delta, wrap]: [i64; 5]) -> i64 {
        2 * gamma2 * w1 + gamma2 * s + low - 2 * gamma2 * delta - wrap + (1 - gamma2)
    }

    #[test]
    fn lifted_coefficients_match_the_integer_form() {
        use crate::quotient::lifted;
        use dovetail_proof::field::Ext2;
        use jolt_field::Ring;

        let cases = [
            (ParameterSet::MlDsa44, -95_231_i64),
            (ParameterSet::MlDsa65, -261_887),
            (ParameterSet::MlDsa87, -261_887),
        ];
        assert_eq!(cases.len(), ParameterSet::ALL.len());
        for (set, expected_y) in cases {
            let params = set.params();
            let gamma2 = i64::from(params.gamma2());
            let y_zero = reference_lift(gamma2, [0; 5]);
            assert_eq!(y_zero, expected_y, "{}", set.name());

            for cell in LIFT_CELLS {
                assert_eq!(
                    lifted(params, cell.map(Ext2::from_i64)),
                    Ext2::from_i64(reference_lift(gamma2, cell) - y_zero),
                    "{} {cell:?}",
                    set.name()
                );
            }
        }
    }
}
