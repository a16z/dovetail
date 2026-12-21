use super::witness::{record_bias, ArithmeticWitness};
use super::HintColumns;
use akita_error::AkitaError;
use dovetail_proof::field::{Ext2, Fp};
use dovetail_protocol::arithmetic::response_shift;
use dovetail_types::{bit_table::layout::RING_COEFFICIENTS, ParamSet};
use jolt_field::Field;
use jolt_field::{ExtField, One, Ring, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Compact slab columns: sign, hint, wrap, high, then high planes from bit two.
/// The aggregate tables carry the response and low part during the cell rounds.
pub type FoldedWitness<const F: usize> = [Ext2; F];

/// Record columns prepend the response and low part to the compact slab columns.
/// The public weights are stored separately.
#[derive(Clone, Copy)]
pub struct RecordRow<const R: usize> {
    pub witness: [Ext2; R],
    pub weights: [Ext2; 3],
}

impl<const R: usize> RecordRow<R> {
    pub fn bind(&mut self, other: Self, r: Ext2) {
        for (dst, v) in self
            .witness
            .iter_mut()
            .zip(other.witness)
            .chain(self.weights.iter_mut().zip(other.weights))
        {
            *dst += r * (v - *dst);
        }
    }
}

#[inline]
fn build_lut4(eq: &[Ext2]) -> [Ext2; 16] {
    let mut lut = [Ext2::zero(); 16];
    lut[1] = eq[0];
    lut[2] = eq[1];
    lut[3] = eq[0] + eq[1];
    for m in 4..8 {
        lut[m] = lut[m - 4] + eq[2];
    }
    for m in 8..16 {
        lut[m] = lut[m - 8] + eq[3];
    }
    lut
}

#[inline]
fn fold_bits_4(s: &[i8], lut: &[Ext2; 16]) -> Ext2 {
    let m = usize::from(s[0] != 0)
        | (usize::from(s[1] != 0) << 1)
        | (usize::from(s[2] != 0) << 2)
        | (usize::from(s[3] != 0) << 3);
    lut[m]
}

pub fn build_octet_luts(weights: &[Ext2]) -> Vec<[Ext2; 256]> {
    weights
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| {
            let lo = build_lut4(&w[..4]);
            let hi = build_lut4(&w[4..]);
            core::array::from_fn(|m| hi[m >> 4] + lo[m & 15])
        })
        .collect()
}

#[inline]
fn fold_nonzero_octets(bytes: &[i8], luts: &[[Ext2; 256]]) -> Ext2 {
    let mut sum = Ext2::zero();
    for (group, lut) in bytes.as_chunks::<8>().0.iter().zip(luts) {
        let word = load_octet(group);
        if word == 0 {
            continue;
        }
        // Each seven-bit addition is at most 254. The high bit marks
        // precisely the nonzero lanes, including any negative i8.
        let low = 0x7f7f_7f7f_7f7f_7f7f;
        sum += lut[octet_mask(word | ((word & low) + low), 7)];
    }
    sum
}

#[inline]
fn fold_high_octets(bytes: &[i8], luts: &[[Ext2; 256]], bits: &mut [Ext2]) {
    for (group, lut) in bytes.as_chunks::<8>().0.iter().zip(luts) {
        let word = load_octet(group);
        if word == 0 {
            continue;
        }
        for (k, value) in bits.iter_mut().enumerate() {
            let m = octet_mask(word, (k + 2) as u32);
            if m != 0 {
                *value += lut[m];
            }
        }
    }
}

/// Evaluate `[eq_scale * eq_1(tau, X)]` at `X in [0, 2, 3, 4]`.
#[inline]
pub fn eq_round_factor_0234(eq_scale: Ext2, tau: Ext2) -> [Ext2; 4] {
    let e0 = Ext2::one() - tau;
    let de = tau - e0;
    let e2 = e0 + de + de;
    let e3 = e2 + de;
    let e4 = e3 + de;
    [eq_scale * e0, eq_scale * e2, eq_scale * e3, eq_scale * e4]
}

/// Evaluate degree-2 `sum_p w(p, X) * agg(p, X)` at `X in [0, 2, 3, 4]`.
#[inline]
pub fn eval_deg2_inner(w: &[Ext2], agg: &[Ext2]) -> [Ext2; 4] {
    let pairs = w.len() / 2;
    let mut p0 = Ext2::zero();
    let mut p1 = Ext2::zero();
    let mut p2 = Ext2::zero();
    for p in 0..pairs {
        let w0 = w[2 * p];
        let w1 = w[2 * p + 1];
        let a0 = agg[2 * p];
        let a1 = agg[2 * p + 1];
        p0 += w0 * a0;
        p1 += w1 * a1;
        p2 += (w1 - w0) * (a1 - a0);
    }
    eval_deg2(p0, p1, p2)
}

/// The two Boolean evaluations come from the preceding round. Only
/// U1(2) and its leading coefficient require fresh products.
#[inline]
fn accum_u1_tail(tail: &mut [Ext2; 2], left: [Ext2; 4], right: [Ext2; 4], weight: Ext2) {
    if left[3].is_zero() && right[3].is_zero() {
        return;
    }
    let slope: [Ext2; 4] = core::array::from_fn(|k| right[k] - left[k]);
    let at_two: [Ext2; 4] = core::array::from_fn(|k| right[k] + slope[k]);
    tail[0] += weight * (at_two[3] * (at_two[2] + at_two[1] * at_two[0]));
    tail[1] += weight * (slope[3] * (slope[1] * slope[0]));
}

/// Convert cubic basis sums `[S(0), S(1), S(2), S_c3]` to evaluations at `X in [0, 2, 3, 4]`.
#[inline]
fn finish_cubic_0234(c: [Ext2; 4]) -> [Ext2; 4] {
    let s0 = c[0];
    let s1 = c[1];
    let s2 = c[2];
    let c3 = c[3];
    let e3 = s0 - s1.mul_base(Fp::from_u64(3))
        + s2.mul_base(Fp::from_u64(3))
        + c3.mul_base(Fp::from_u64(6));
    let e4 = s0.mul_base(Fp::from_u64(3)) - s1.mul_base(Fp::from_u64(8))
        + s2.mul_base(Fp::from_u64(6))
        + c3.mul_base(Fp::from_u64(24));
    [s0, s2, e3, e4]
}

#[inline]
fn eval_deg2(p0: Ext2, p1: Ext2, p2: Ext2) -> [Ext2; 4] {
    let two_p1 = p1 + p1;
    let two_p2 = p2 + p2;
    let e2 = two_p1 - p0 + two_p2;
    let e3 = two_p1 + p1 - (p0 + p0) + two_p2 + two_p2 + two_p2;
    let four_p1 = two_p1 + two_p1;
    let six_p2 = two_p2 + two_p2 + two_p2;
    let e4 = four_p1 - (p0 + p0 + p0) + six_p2 + six_p2;
    [p0, e2, e3, e4]
}

/// Evaluate `eval_combined_summand` at `X in [0, 2, 3, 4]` for record-round pairs
/// after the physical cell rounds, with response, low and all compact tuple columns present.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn accum_pair_deg4_0234<P: ParamSet, const R: usize>(
    acc: &mut [Ext2; 4],
    left: &RecordRow<R>,
    right: &RecordRow<R>,
    varsigma: Ext2,
) {
    let [wz0, wy0, eq0] = left.weights;
    let [wz1, wy1, eq1] = right.weights;
    let v0 = &left.witness;
    let v1 = &right.witness;
    let gamma2_fp = Fp::from_u64(P::GAMMA2);
    let alpha_fp = Fp::from_u64(2 * P::GAMMA2);
    let one = Ext2::one();
    let top_fp = Fp::from_i64(P::TOP_HIGH_PART);

    let wz = eval_deg2(wz0 * v0[0], wz1 * v1[0], (wz1 - wz0) * (v1[0] - v0[0]));
    let mut low = v0[1];
    let dlow = v1[1] - low;
    let mut s = v0[2];
    let ds = v1[2] - s;
    let mut h = v0[3];
    let dh = v1[3] - h;
    let mut e = v0[4];
    let de = v1[4] - e;
    let mut w1 = v0[5];
    let dw1 = v1[5] - w1;
    const {
        assert!(R == P::RECORD_COLUMNS);
    }
    // Only six-plane records need the four extra slopes for the range gate.
    let mut upper = [Ext2::zero(); 4];
    let mut slopes = upper;
    if P::HIGH_PLANES == 6 {
        upper.copy_from_slice(&v0[6..]);
        slopes = core::array::from_fn(|i| v1[6 + i] - upper[i]);
    }
    let mut wy = wy0;
    let dwy = wy1 - wy0;
    let mut eq = eq0;
    let deq = eq1 - eq0;
    for slot in 0..4 {
        let hs = h * s;
        let delta = hs + hs - h;
        let h_one_minus_s = h - hs;
        let wrap = e * (one - h_one_minus_s - h_one_minus_s);
        let y_circ = (w1 - delta).mul_base(alpha_fp) + s.mul_base(gamma2_fp) + low - wrap;
        let u1 = if P::HIGH_PLANES == 6 {
            let [w2, w3, w4, w5] = upper;
            w5 * (w4 + w3 * w2)
        } else {
            Ext2::zero()
        };
        let u2 = e * (w1 - h_one_minus_s.mul_base(top_fp));
        acc[slot] += wz[slot] + wy * y_circ + eq * (u1 + varsigma * u2);
        if slot < 3 {
            for (value, slope) in [
                (&mut low, dlow),
                (&mut s, ds),
                (&mut h, dh),
                (&mut e, de),
                (&mut w1, dw1),
                (&mut wy, dwy),
                (&mut eq, deq),
            ] {
                *value += if slot == 0 { slope + slope } else { slope };
            }
            if P::HIGH_PLANES == 6 {
                for (value, slope) in upper.iter_mut().zip(slopes) {
                    *value += if slot == 0 { slope + slope } else { slope };
                }
            }
        }
    }
}

/// Split `N` `Ext2` weights into four `u32` limb arrays `(c0_lo, c0_hi, c1_lo, c1_hi)`
/// for exact `u32 * u6 -> u64` accumulation without `u128` multiplications.
pub struct LimbWeights<const N: usize> {
    l0: [u32; N],
    l1: [u32; N],
    l2: [u32; N],
    l3: [u32; N],
}

impl<const N: usize> LimbWeights<N> {
    pub fn lanes(&self) -> [&[u32; N]; 4] {
        [&self.l0, &self.l1, &self.l2, &self.l3]
    }

    /// Sum the live response and low planes using the full physical pitch.
    /// The caller bounds the limb mass for this pitch and response offset.
    pub fn fold_record<P: ParamSet>(
        &self,
        response: &[i32],
        low: &[i32],
        offset: i32,
    ) -> Result<([u64; 4], [u64; 4]), AkitaError> {
        let weights = self.lanes();
        let z = &response[..P::L * RING_COEFFICIENTS];
        let lo = &low[..P::LIVE_ROW_CELLS];
        let radius = P::Z_SHIFT_I32;
        let mut zs = [0_u64; 4];
        let mut ls = [0_u64; 4];
        // Bias every physical response cell so its total bias is constant.
        // The low limb bound requires the committed range even at zero weight.
        for i in 0..P::CELLS_PER_RECORD {
            let value = z.get(i).copied().unwrap_or(0);
            let low = lo.get(i).copied().unwrap_or(0);
            if P::L < P::BLOCKS {
                if !(-radius..=radius).contains(&value) || !(0..P::GAMMA2_I32).contains(&low) {
                    return Err(AkitaError::InvalidProof);
                }
            } else {
                debug_assert!((-offset..=offset).contains(&value));
                debug_assert!((0..1 << 22).contains(&low));
            }
            for lane in 0..4 {
                let w = u64::from(weights[lane][i]);
                zs[lane] += w * (value + offset) as u64;
                ls[lane] += w * low as u64;
            }
        }
        Ok((zs, ls))
    }

    pub fn from_slice(weights: &[Ext2]) -> Self {
        assert_eq!(weights.len(), N);
        let mut l0 = [0_u32; N];
        let mut l1 = [0_u32; N];
        let mut l2 = [0_u32; N];
        let mut l3 = [0_u32; N];
        for i in 0..N {
            let c0 = weights[i].c0().to_canonical_u64();
            let c1 = weights[i].c1().to_canonical_u64();
            l0[i] = c0 as u32;
            l1[i] = (c0 >> 32) as u32;
            l2[i] = c1 as u32;
            l3[i] = (c1 >> 32) as u32;
        }
        Self { l0, l1, l2, l3 }
    }
}

/// Fold up to 64 raw high cells, masked to six bits at 44 or four at 65 and 87, into one `Ext2`
/// using 32-bit limbs (`64 * (2^32 - 1) * 63 < 2^44 < 2^64`).
#[inline]
fn fold_w1_limbs<P: ParamSet, const CHUNK: usize>(w_s: &[i8], lw: &LimbWeights<CHUNK>) -> Ext2 {
    const {
        assert!(CHUNK <= 64 && CHUNK.is_multiple_of(4));
    }
    debug_assert_eq!(w_s.len(), CHUNK);
    let mut s0 = 0_u64;
    let mut s1 = 0_u64;
    let mut s2 = 0_u64;
    let mut s3 = 0_u64;
    for k in 0..CHUNK {
        let v = u64::from((w_s[k] as u8) & P::HIGH_MASK_U8);
        s0 += u64::from(lw.l0[k]) * v;
        s1 += u64::from(lw.l1[k]) * v;
        s2 += u64::from(lw.l2[k]) * v;
        s3 += u64::from(lw.l3[k]) * v;
    }
    Ext2::new(
        Fp::from_u128(u128::from(s0) + (u128::from(s1) << 32)),
        Fp::from_u128(u128::from(s2) + (u128::from(s3) << 32)),
    )
}

// Evaluate round five directly from the raw planes. The first stored cells
// already include its challenge, halving the number of cells in each tile.
pub(super) const SWITCH_ROUND: usize = 6;
/// Number of raw cells that [`fold_raw_tile`] folds into one stored cell.
pub const TILE_CELLS: usize = 1 << SWITCH_ROUND;

/// Round six folds groups of 64. Live rows end on a group boundary,
/// so padding never contributes to the compact slab.
#[inline]
pub fn fold_raw_tile<'a, P: ParamSet, const F: usize>(
    witness: impl Into<HintColumns<'a>>,
    base: usize,
    limbs: &LimbWeights<TILE_CELLS>,
    luts: &[[Ext2; 256]],
) -> FoldedWitness<F> {
    let witness = witness.into();
    const {
        assert!(F == P::FOLDED_COLUMNS && P::LIVE_ROW_CELLS.is_multiple_of(TILE_CELLS));
    }
    let mut out = [Ext2::zero(); F];
    if P::LIVE_ROW_CELLS < P::CELLS_PER_RECORD && base % P::CELLS_PER_RECORD >= P::LIVE_ROW_CELLS {
        return out;
    }
    let range = base..base + TILE_CELLS;
    for (dst, plane) in out[..3]
        .iter_mut()
        .zip([witness.sign, witness.step, witness.wrap])
    {
        *dst = fold_nonzero_octets(&plane[range.clone()], luts);
    }
    let high = &witness.high[range];
    out[3] = fold_w1_limbs::<P, _>(high, limbs);
    fold_high_octets(high, luts, &mut out[4..]);
    out
}

/// The unweighted coefficient-suffix polynomials for the lifted correction
/// and the batched UseHint relation. The sums over records already include
/// their respective record equality weights. Workers retain just P(2) and
/// the leading cubic coefficient. P(0) and P(1) are shared across workers.
#[derive(Clone, Copy, Default)]
pub struct HintCubics {
    pub correction: [Ext2; 2],
    pub usehint: [Ext2; 2],
}

impl HintCubics {
    #[inline]
    fn accum_hint<P: ParamSet>(
        &mut self,
        left: [Ext2; 4],
        right: [Ext2; 4],
        rho: Ext2,
        eta_sigma: Ext2,
    ) {
        let [s0, h0, e0, w0] = left;
        let [s1, h1, e1, w1] = right;
        let no_wrap = e0.is_zero() && e1.is_zero();
        if no_wrap && h0.is_zero() && h1.is_zero() {
            return;
        }
        let ds = s1 - s0;
        let dh = h1 - h0;
        let de = e1 - e0;
        let top = Fp::from_i64(P::TOP_HIGH_PART);
        let s = s1 + ds;
        let h = h1 + dh;
        let e = e1 + de;
        let hs = h * s;
        let mut at_two = (hs + hs - h).mul_base(Fp::from_u64(2 * P::GAMMA2));
        if !e.is_zero() {
            let b = e * (h - hs);
            at_two += e - b - b;
            self.usehint[0] += eta_sigma * (e * (w1 + (w1 - w0)) - b.mul_base(top));
        }
        self.correction[0] += rho * at_two;
        if !no_wrap {
            // [X^3] e h (1-s) = -de dh ds.
            let mixed = de * (dh * ds);
            self.correction[1] += rho * (mixed + mixed);
            self.usehint[1] += eta_sigma * mixed.mul_base(top);
        }
    }
}

pub struct SuffixCubics(pub Vec<HintCubics>);

impl SuffixCubics {
    pub fn new(pairs: usize) -> Self {
        Self(vec![HintCubics::default(); pairs])
    }

    #[must_use]
    pub fn merge(mut self, other: Self) -> Self {
        for (dst, src) in self.0.iter_mut().zip(other.0) {
            for k in 0..2 {
                dst.correction[k] += src.correction[k];
                dst.usehint[k] += src.usehint[k];
            }
        }
        self
    }

    pub fn message(
        &self,
        previous: &[[Ext2; 2]],
        wy: &[Ext2],
        rest: &[Ext2],
        ed_alpha: &[Ext2; 4],
    ) -> [Ext2; 4] {
        debug_assert_eq!(previous.len(), 2 * self.0.len());
        let mut usehint = [Ext2::zero(); 4];
        let mut correction = [Ext2::zero(); 4];
        for (p, (tail, &weight)) in self.0.iter().zip(rest).enumerate() {
            let left = previous[2 * p];
            let right = previous[2 * p + 1];
            let y = finish_cubic_0234([left[0], right[0], tail.correction[0], tail.correction[1]]);
            let u = [left[1], right[1], tail.usehint[0], tail.usehint[1]];
            let lo = wy[2 * p];
            let hi = wy[2 * p + 1];
            let step = hi - lo;
            let at_two = hi + step;
            let at_three = at_two + step;
            let weight_y = [lo, at_two, at_three, at_three + step];
            for k in 0..4 {
                usehint[k] += weight * u[k];
                correction[k] += weight_y[k] * y[k];
            }
        }
        let u = finish_cubic_0234(usehint);
        core::array::from_fn(|k| ed_alpha[k] * u[k] - correction[k])
    }

    pub fn bind(&self, previous: &[[Ext2; 2]], r: Ext2) -> Vec<[Ext2; 2]> {
        // Newton form on 0, 1, 2 with the monomial cubic coefficient last.
        let prod = r * (r - Ext2::one());
        let half = prod.mul_base(Fp::from_u64(2).inverse().expect("two invertible"));
        let w = [
            Ext2::one() - r + half,
            r - prod,
            half,
            prod * (r - Ext2::from_u64(2)),
        ];
        self.0
            .iter()
            .zip(previous.as_chunks::<2>().0)
            .map(|(tail, children)| {
                let bind = |column: usize, t: [Ext2; 2]| {
                    w[0] * children[0][column]
                        + w[1] * children[1][column]
                        + w[2] * t[0]
                        + w[3] * t[1]
                };
                [bind(0, tail.correction), bind(1, tail.usehint)]
            })
            .collect()
    }
}

#[inline]
fn load_octet(high: &[i8]) -> u64 {
    let bytes: &[i8; 8] = high.try_into().expect("eight high coefficients");
    u64::from_le_bytes(bytes.map(|b| b as u8))
}

#[inline]
fn octet_mask(word: u64, bit: u32) -> usize {
    (((word >> bit) & 0x0101_0101_0101_0101).wrapping_mul(0x0102_0408_1020_4080) >> 56) as usize
}

/// At round two each endpoint of a folded bit is one of sixteen subset
/// sums. Cache the value and slope of
/// every eight-bit mask for the two remaining cubic basis entries.
struct RoundTwoMasks {
    at_two: [Ext2; 256],
    slope: [Ext2; 256],
}

impl RoundTwoMasks {
    fn new(subsets: &[Ext2; 16]) -> Self {
        let slope = core::array::from_fn(|m| subsets[m >> 4] - subsets[m & 15]);
        let at_two = core::array::from_fn(|m| subsets[m >> 4] + slope[m]);
        Self { at_two, slope }
    }

    #[inline]
    fn accumulate(&self, dst: &mut [Ext2; 2], high: &[i8], weight: Ext2) {
        let word = load_octet(high);
        let mask = |bit| octet_mask(word, bit);
        let a = mask(5);
        if a == 0 {
            return;
        }
        let b = mask(3);
        let c = mask(2);
        let d = mask(4);
        dst[0] += weight * (self.at_two[a] * (self.at_two[d] + self.at_two[b] * self.at_two[c]));
        dst[1] += weight * (self.slope[a] * (self.slope[b] * self.slope[c]));
    }
}

#[inline]
fn slice_any_nonzero_i8(slice: &[i8]) -> bool {
    let (chunks, tail) = slice.as_chunks::<8>();
    let mut acc = 0_u64;
    for chunk in chunks {
        acc |= u64::from_le_bytes(chunk.map(|b| b as u8));
    }
    if acc != 0 {
        return true;
    }
    tail.iter().any(|&v| v != 0)
}

/// Compute the off-grid value and leading coefficient from raw groups of
/// four to 32 cells. Both endpoints already came from the children.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_sparse_raw_rec<'a, P: ParamSet, const CHUNK: usize>(
    t: usize,
    witness: impl Into<HintColumns<'a>>,
    lw: &LimbWeights<CHUNK>,
    quad: &[Ext2; 16],
    octets: &[[Ext2; 256]],
    round_two: Option<&RoundTwoMasks>,
    partial: &mut SuffixCubics,
    wy_scale: Ext2,
    eq_uh_t_val: Ext2,
    varsigma: Ext2,
) {
    let witness = witness.into();
    const {
        assert!(matches!(CHUNK, 4 | 8 | 16 | 32));
    }

    let fold_flag = |raw: &[i8]| {
        if CHUNK == 4 {
            fold_bits_4(raw, quad)
        } else {
            fold_nonzero_octets(raw, octets)
        }
    };
    let pairs_per_rec = partial.0.len().min(P::LIVE_ROW_CELLS / (2 * CHUNK));
    let eta_sigma = eq_uh_t_val * varsigma;
    let rec_raw = t * P::CELLS_PER_RECORD;
    let s_rec = &witness.sign[rec_raw..rec_raw + P::CELLS_PER_RECORD];
    let h_rec = &witness.step[rec_raw..rec_raw + P::CELLS_PER_RECORD];
    let e_rec = &witness.wrap[rec_raw..rec_raw + P::CELLS_PER_RECORD];
    let hi_rec = &witness.high[rec_raw..rec_raw + P::CELLS_PER_RECORD];
    let span = 2 * CHUNK;
    for p in 0..pairs_per_rec {
        let b0 = (2 * p) * CHUNK;
        let b1 = b0 + CHUNK;

        let h_any = slice_any_nonzero_i8(&h_rec[b0..b0 + span]);
        let e_any = slice_any_nonzero_i8(&e_rec[b0..b0 + span]);
        if h_any || e_any {
            let s0_f = fold_flag(&s_rec[b0..b1]);
            let s1_f = fold_flag(&s_rec[b1..b1 + CHUNK]);
            let h0_f = fold_flag(&h_rec[b0..b1]);
            let h1_f = fold_flag(&h_rec[b1..b1 + CHUNK]);
            let (e0_f, e1_f) = if e_any {
                (fold_flag(&e_rec[b0..b1]), fold_flag(&e_rec[b1..b1 + CHUNK]))
            } else {
                (Ext2::zero(), Ext2::zero())
            };
            let (w1_0, w1_1) = if e_any {
                (
                    fold_w1_limbs::<P, CHUNK>(&hi_rec[b0..b0 + CHUNK], lw),
                    fold_w1_limbs::<P, CHUNK>(&hi_rec[b1..b1 + CHUNK], lw),
                )
            } else {
                (Ext2::zero(), Ext2::zero())
            };
            partial.0[p].accum_hint::<P>(
                [s0_f, h0_f, e0_f, w1_0],
                [s1_f, h1_f, e1_f, w1_1],
                wy_scale,
                eta_sigma,
            );
        }

        if P::HIGH_PLANES == 6 {
            if let Some(masks) = round_two {
                masks.accumulate(
                    &mut partial.0[p].usehint,
                    &hi_rec[b0..b0 + span],
                    eq_uh_t_val,
                );
                continue;
            }
            let mut left = [Ext2::zero(); 4];
            let mut right = left;
            fold_high_octets(&hi_rec[b0..b1], octets, &mut left);
            fold_high_octets(&hi_rec[b1..b1 + CHUNK], octets, &mut right);
            accum_u1_tail(&mut partial.0[p].usehint, left, right, eq_uh_t_val);
        }
    }
}

/// Compute raw suffix subtotals using the configured record scheduler.
pub fn raw_round<'a, P: ParamSet, const CHUNK: usize>(
    witness: impl Into<HintColumns<'a>>,
    prefix: &[Ext2],
    pairs: usize,
    rho: &[Ext2],
    eq_t: &[Ext2],
    varsigma: Ext2,
) -> SuffixCubics {
    raw_round_impl::<P, CHUNK, { cfg!(feature = "parallel") }>(
        witness.into(),
        prefix,
        pairs,
        rho,
        eq_t,
        varsigma,
    )
}

/// Accumulate raw suffix subtotals in record order without splitting the scan.
#[cfg(feature = "test-support")]
pub fn raw_round_serial<'a, P: ParamSet, const CHUNK: usize>(
    witness: impl Into<HintColumns<'a>>,
    prefix: &[Ext2],
    pairs: usize,
    rho: &[Ext2],
    eq_t: &[Ext2],
    varsigma: Ext2,
) -> SuffixCubics {
    raw_round_impl::<P, CHUNK, false>(witness.into(), prefix, pairs, rho, eq_t, varsigma)
}

/// Each worker accumulates into a small suffix table. Record and suffix
/// factors commute in the field, so the suffix weight is applied once at
/// message construction instead of once per record.
#[inline]
fn raw_round_impl<P: ParamSet, const CHUNK: usize, const PARALLEL: bool>(
    witness: HintColumns<'_>,
    prefix: &[Ext2],
    pairs: usize,
    rho: &[Ext2],
    eq_t: &[Ext2],
    varsigma: Ext2,
) -> SuffixCubics {
    let limbs = LimbWeights::<CHUNK>::from_slice(prefix);
    let quad = build_lut4(&prefix[..4]);
    let octets = build_octet_luts(prefix);
    let masks = (P::HIGH_PLANES == 6 && CHUNK == 4).then(|| RoundTwoMasks::new(&quad));
    let fill = |mut acc: SuffixCubics, t: usize| {
        eval_sparse_raw_rec::<P, CHUNK>(
            t,
            witness,
            &limbs,
            &quad,
            &octets,
            masks.as_ref(),
            &mut acc,
            rho[t],
            eq_t[t],
            varsigma,
        );
        acc
    };
    #[cfg(feature = "parallel")]
    if PARALLEL {
        return (0..rho.len())
            .into_par_iter()
            .with_min_len((rho.len() / (4 * rayon::current_num_threads())).max(32))
            .fold(|| SuffixCubics::new(pairs), fill)
            .reduce_with(SuffixCubics::merge)
            .expect("nonempty record cube");
    }
    (0..rho.len()).fold(SuffixCubics::new(pairs), fill)
}

#[inline]
pub fn bind_witness_pair<const F: usize>(
    left: FoldedWitness<F>,
    right: FoldedWitness<F>,
    r: Ext2,
) -> FoldedWitness<F> {
    core::array::from_fn(|k| left[k] + r * (right[k] - left[k]))
}

/// The pair producer either materializes two raw groups or binds four existing
/// cells to two. Consume the two new cells before leaving the tile.
#[allow(clippy::too_many_arguments)]
pub fn eval_slab_tile<P: ParamSet, const F: usize>(
    pairs: usize,
    rho: &[Ext2],
    eq_t: &[Ext2],
    varsigma: Ext2,
    mut pair: impl FnMut(usize, usize) -> (FoldedWitness<F>, FoldedWitness<F>),
) -> SuffixCubics {
    const {
        assert!(F == P::FOLDED_COLUMNS);
    }
    let mut sums = SuffixCubics::new(pairs);
    for (local, (&scale, &eta)) in rho.iter().zip(eq_t).enumerate() {
        let eta_sigma = eta * varsigma;
        for (p, basis) in sums.0.iter_mut().enumerate() {
            let (left, right) = pair(local, p);
            basis.accum_hint::<P>(
                [left[0], left[1], left[2], left[3]],
                [right[0], right[1], right[2], right[3]],
                scale,
                eta_sigma,
            );
            if P::HIGH_PLANES == 6 {
                accum_u1_tail(
                    &mut basis.usehint,
                    [left[4], left[5], left[6], left[7]],
                    [right[4], right[5], right[6], right[7]],
                    eta,
                );
            }
        }
    }
    sums
}

impl<const R: usize> RecordRow<R> {
    pub fn pack<const F: usize>(
        z: Ext2,
        low: Ext2,
        compact: FoldedWitness<F>,
        weights: [Ext2; 3],
    ) -> Self {
        const {
            assert!(R == F + 2);
        }
        Self {
            witness: core::array::from_fn(|i| match i {
                0 => z,
                1 => low,
                _ => compact[i - 2],
            }),
            weights,
        }
    }
}

impl<const R: usize> RecordRow<R> {
    pub fn terminal_leaves_for<P: ParamSet, const C: usize, const H: usize>(
        &self,
        high: &[i8],
        eq_ij: &[Ext2],
        eq_t: &[Ext2],
        r_j: &[Ext2],
    ) -> ([Ext2; 5], [Ext2; H]) {
        const {
            assert!(R == P::RECORD_COLUMNS && H == P::HIGH_PLANES && C == P::CELLS_PER_RECORD);
            assert!(R == H + 4 && H >= 2);
        }
        let live = &eq_ij[..P::LIVE_ROW_CELLS];
        let tables = if eq_t.len() >= 32 {
            build_octet_luts(live)
        } else {
            Vec::new()
        };
        let bit_one = |(row, &eta): (&[i8], &Ext2)| {
            let row = &row[..live.len()];
            let bit: Ext2 = if tables.is_empty() {
                row.iter()
                    .zip(live)
                    .filter(|(h, _)| **h & 2 != 0)
                    .map(|(_, &w)| w)
                    .sum()
            } else {
                row.as_chunks::<8>()
                    .0
                    .iter()
                    .zip(&tables)
                    .map(|(octet, lut)| lut[octet_mask(load_octet(octet), 1)])
                    .sum()
            };
            eta * bit
        };
        if P::L < P::BLOCKS {
            assert_eq!(high.len(), C * eq_t.len());
        }
        let high = &high[..C * eq_t.len()];
        #[cfg(feature = "parallel")]
        let one = high
            .par_chunks_exact(P::CELLS_PER_RECORD)
            .zip(eq_t)
            .map(bit_one)
            .sum::<Ext2>();
        #[cfg(not(feature = "parallel"))]
        let one = high
            .as_chunks::<C>()
            .0
            .iter()
            .zip(eq_t)
            .map(|(row, weight)| bit_one((row, weight)))
            .sum::<Ext2>();
        // The slab carries the high value and planes two and above.
        // Once bit one is known, linearity determines bit zero.
        let mut bits = [Ext2::zero(); H];
        bits[2..].copy_from_slice(&self.witness[6..]);
        bits[1] = one;
        let mut upper = bits[H - 1];
        for &bit in bits[1..H - 1].iter().rev() {
            upper = upper + upper + bit;
        }
        bits[0] = self.witness[5] - (upper + upper);
        #[cfg(debug_assertions)]
        if P::L == P::BLOCKS {
            let direct: Ext2 = high
                .as_chunks::<C>()
                .0
                .iter()
                .zip(eq_t)
                .map(|(row, &eta)| {
                    let bit: Ext2 = row
                        .iter()
                        .zip(eq_ij)
                        .filter(|(h, _)| **h & 1 != 0)
                        .map(|(_, &w)| w)
                        .sum();
                    eta * bit
                })
                .sum();
            debug_assert_eq!(bits[0], direct);
        }
        let shift = if P::L == P::BLOCKS {
            Ext2::lift_base(Fp::from_i64(P::Z_SHIFT))
        } else {
            response_shift::<P>(r_j)
        };
        let mut f1 = core::array::from_fn(|i| self.witness[i]);
        f1[0] += shift;
        (f1, bits)
    }
}

/// Fold physical record weights of mass one against two borrowed witness planes.
/// Each response suffix still contributes its weight times the arithmetic bias.
pub fn try_build_record_rows<P: ParamSet, const C: usize, const R: usize>(
    records: usize,
    eq_ij: &[Ext2],
    z: &[i32],
    low: &[i32],
    #[cfg(feature = "test-support")] hooks: impl super::ArithmeticHooks,
    pack: impl Fn(usize, Ext2, Ext2) -> RecordRow<R> + Sync,
) -> Result<Vec<RecordRow<R>>, AkitaError> {
    if P::L < P::BLOCKS {
        let (cells, _) = ArithmeticWitness::physical_pitches::<P>(records, eq_ij.len())?;
        if z.len() != cells || low.len() != cells {
            return Err(AkitaError::InvalidProof);
        }
    }

    const {
        assert!(C == P::CELLS_PER_RECORD && R == P::RECORD_COLUMNS);
        let limb_mass = C as u128 * u32::MAX as u128;
        assert!(limb_mass * (2 * record_bias::<P>()) <= u64::MAX as u128);
        let max_low = if P::L < P::BLOCKS {
            P::GAMMA2 as u128 - 1
        } else {
            (1 << 22) - 1
        };
        assert!(limb_mass * max_low <= u64::MAX as u128);
    }
    let limbs = LimbWeights::<C>::from_slice(eq_ij);
    let bias = super::witness::record_bias_field(record_bias::<P>());
    let coordinate = |[lo, hi]: [u64; 2]| Fp::from_u128(u128::from(lo) + (u128::from(hi) << 32));
    let field = |[a, b, c, d]: [u64; 4]| Ext2::new(coordinate([a, b]), coordinate([c, d]));
    let eval_rec = |(t, (response, low)): (usize, (&[i32], &[i32]))| {
        let (zs, ls) = limbs.fold_record::<P>(response, low, record_bias::<P>() as i32)?;
        #[cfg(feature = "test-support")]
        if P::L < P::BLOCKS {
            hooks.check_fold::<P>(
                limbs.lanes().map(<[u32; C]>::as_slice),
                response,
                low,
                (zs, ls),
            )?;
        }
        Ok(pack(t, field(zs) - bias, field(ls)))
    };

    #[cfg(feature = "parallel")]
    let pairs = z
        .par_chunks_exact(P::CELLS_PER_RECORD)
        .zip(low.par_chunks_exact(P::CELLS_PER_RECORD));
    #[cfg(not(feature = "parallel"))]
    let pairs = z.as_chunks::<C>().0.iter().zip(low.as_chunks::<C>().0);

    pairs
        .take(records)
        .enumerate()
        .map(|(i, (a, b))| eval_rec((i, (a, b))))
        .collect()
}
