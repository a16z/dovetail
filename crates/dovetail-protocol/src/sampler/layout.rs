//! Fixed column indices and dimensions shared by both sampler checks.

/// Memory cells per record (polynomial degree of ML-DSA).
pub const COEFFICIENTS: usize = 256;
/// Address variables (`log2(COEFFICIENTS)`).
pub const ADDRESS_VARIABLES: usize = 8;
/// Counter bit width (`ibar` below `P::TAU` when active, `63` when inactive).
pub const COUNTER_BITS: usize = 6;
/// Draw-byte bit width.
pub const BYTE_BITS: usize = 8;
/// Base committed sampler bit columns per slot before address-piece products.
///
/// Order: `ibar_0..ibar_5` (6), `acc` (1), `v_plus` (1), `v_minus` (1),
/// `sign` (1), `slk_0..slk_5` (6).
pub const BASE_SAMPLER_COLUMNS: usize = 16;
/// First column of `ibar` bits.
pub const COL_COUNTER: usize = 0;
/// Column of the accept bit `acc`.
pub const COL_ACCEPT: usize = 6;
/// Column of the positive read-value indicator `v+`.
pub const COL_V_PLUS: usize = 7;
/// Column of the negative read-value indicator `v-`.
pub const COL_V_MINUS: usize = 8;
/// Column of the step sign bit `sigma`.
pub const COL_SIGN: usize = 9;
/// First column of comparison slack `slk` bits.
pub const COL_SLACK: usize = 10;
/// First column of the 8 draw-byte bits `b_0..b_7` (read from the hash source).
pub const COL_BYTE: usize = BASE_SAMPLER_COLUMNS;
/// First column of the committed product bits.
pub const COL_PRODUCTS: usize = BASE_SAMPLER_COLUMNS + BYTE_BITS;

/// True when the slot cube extends past the last live draw.
#[must_use]
pub const fn has_padding<P: dovetail_types::ParamSet>() -> bool {
    P::LIVE_DRAWS != P::SAMPLER_SLOTS_PADDED
}
