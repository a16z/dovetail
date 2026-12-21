//! Lookup tables, mask folds and polynomial calculations for packed slot rounds.
use super::field_ops::{base_eval6_from_array, eq_table_into, scale_i64, BaseEval6, Eval6};
use crate::sampler::layout::{PieceSpec, MAX_STAGE2_DEGREE};
use dovetail_proof::{
    field::{Ext2, Fp},
    sumcheck::UnivariatePoly,
};
use dovetail_protocol::sampler::{field_ops::ext_i64, layout::COL_BYTE};
use dovetail_types::{MlDsa87, ParamSet};
use jolt_field::{Field, One, Ring, Zero};

/// Linear coefficients and one-hot lookup table for one address piece.
#[derive(Clone, Copy, Debug)]
pub struct PieceLinear {
    spec: PieceSpec,
    eq_vals: [Ext2; 8],
    coeffs: [Ext2; 8],
}

impl PieceLinear {
    pub fn from_point(spec: PieceSpec, point: &[Ext2], complement: bool) -> Self {
        let slice = &point[spec.bit_offset..spec.bit_offset + spec.width];
        let mut eq_vals = [Ext2::zero(); 8];
        let w = &mut eq_vals[..1 << slice.len()];
        eq_table_into(slice, w);
        if complement {
            w.reverse();
        }

        let mut coeffs = [Ext2::zero(); 8];
        if spec.width == 2 {
            coeffs[0] = w[0];
            coeffs[1] = w[1] - w[0];
            coeffs[2] = w[2] - w[0];
            coeffs[3] = w[3] - w[2] - w[1] + w[0];
        } else {
            debug_assert_eq!(spec.width, 3);
            coeffs[0] = w[0];
            coeffs[1] = w[1] - w[0];
            coeffs[2] = w[2] - w[0];
            coeffs[3] = w[4] - w[0];
            coeffs[4] = w[3] - w[2] - w[1] + w[0];
            coeffs[5] = w[5] - w[4] - w[1] + w[0];
            coeffs[6] = w[6] - w[4] - w[2] + w[0];
            coeffs[7] = w[7] - w[6] - w[5] - w[3] + w[4] + w[2] + w[1] - w[0];
        }
        Self {
            spec,
            eq_vals,
            coeffs,
        }
    }

    pub fn scale(&mut self, factor: Ext2) {
        for v in &mut self.eq_vals {
            *v *= factor;
        }
        for c in &mut self.coeffs {
            *c *= factor;
        }
    }

    #[inline]
    pub fn eval(&self, x: &[Ext2]) -> Ext2 {
        let b = self.spec.bit_col_start;
        if self.spec.width == 2 {
            self.coeffs[0]
                + self.coeffs[1] * x[b]
                + self.coeffs[2] * x[b + 1]
                + self.coeffs[3] * x[self.spec.prod_cols[0]]
        } else {
            self.coeffs[0]
                + self.coeffs[1] * x[b]
                + self.coeffs[2] * x[b + 1]
                + self.coeffs[3] * x[b + 2]
                + self.coeffs[4] * x[self.spec.prod_cols[0]]
                + self.coeffs[5] * x[self.spec.prod_cols[1]]
                + self.coeffs[6] * x[self.spec.prod_cols[2]]
                + self.coeffs[7] * x[self.spec.prod_cols[3]]
        }
    }

    #[inline]
    fn is_honest_packed(&self, s: u64) -> bool {
        let b = self.spec.bit_col_start;
        if self.spec.width == 2 {
            let x0 = (s >> b) & 1;
            let x1 = (s >> (b + 1)) & 1;
            let p01 = (s >> self.spec.prod_cols[0]) & 1;
            p01 == (x0 & x1)
        } else {
            let x0 = (s >> b) & 1;
            let x1 = (s >> (b + 1)) & 1;
            let x2 = (s >> (b + 2)) & 1;
            let p01 = (s >> self.spec.prod_cols[0]) & 1;
            let p02 = (s >> self.spec.prod_cols[1]) & 1;
            let p12 = (s >> self.spec.prod_cols[2]) & 1;
            let p012 = (s >> self.spec.prod_cols[3]) & 1;
            p01 == (x0 & x1) && p02 == (x0 & x2) && p12 == (x1 & x2) && p012 == (p01 & x2)
        }
    }

    #[inline]
    pub fn eval_packed_fast(&self, s: u64, honest: bool) -> Ext2 {
        let b = self.spec.bit_col_start;
        if honest || self.is_honest_packed(s) {
            let mask = (1_u64 << self.spec.width) - 1;
            let idx = ((s >> b) & mask) as usize;
            return self.eq_vals[idx];
        }
        self.eval_packed(s)
    }

    #[inline]
    fn eval_packed(&self, s: u64) -> Ext2 {
        let b = self.spec.bit_col_start;
        if self.is_honest_packed(s) {
            let mask = (1_u64 << self.spec.width) - 1;
            let idx = ((s >> b) & mask) as usize;
            return self.eq_vals[idx];
        }
        let mut sum = self.coeffs[0];
        if (s >> b) & 1 != 0 {
            sum += self.coeffs[1];
        }
        if (s >> (b + 1)) & 1 != 0 {
            sum += self.coeffs[2];
        }
        if self.spec.width == 2 {
            if (s >> self.spec.prod_cols[0]) & 1 != 0 {
                sum += self.coeffs[3];
            }
        } else {
            if (s >> (b + 2)) & 1 != 0 {
                sum += self.coeffs[3];
            }
            for k in 0..4 {
                if (s >> self.spec.prod_cols[k]) & 1 != 0 {
                    sum += self.coeffs[4 + k];
                }
            }
        }
        sum
    }

    pub fn fill_pair_lut(&self, r0: Ext2, out: &mut [Ext2; 64]) {
        let n = self.spec.one_hot_len();
        let one_minus = Ext2::one() - r0;
        for v0 in 0..n {
            let left = one_minus * self.eq_vals[v0];
            for v1 in 0..n {
                out[v0 | (v1 << self.spec.width)] = left + r0 * self.eq_vals[v1];
            }
        }
    }

    #[inline]
    pub fn eval_pair_packed(
        &self,
        s0: u64,
        s1: u64,
        honest: bool,
        r0: Ext2,
        lut: &[Ext2; 64],
    ) -> Ext2 {
        if honest || (self.is_honest_packed(s0) && self.is_honest_packed(s1)) {
            let b = self.spec.bit_col_start;
            let mask = (1_u64 << self.spec.width) - 1;
            let v0 = ((s0 >> b) & mask) as usize;
            let v1 = ((s1 >> b) & mask) as usize;
            return lut[v0 | (v1 << self.spec.width)];
        }
        let a0 = self.eval_packed(s0);
        let a1 = self.eval_packed(s1);
        a0 + r0 * (a1 - a0)
    }

    pub fn fill_group_lut<const G: usize>(&self, eq_g: &[Ext2; G], out: &mut [[Ext2; 8]; G]) {
        let n = self.spec.one_hot_len();
        for (j, &w) in eq_g.iter().enumerate() {
            for v in 0..n {
                out[j][v] = w * self.eq_vals[v];
            }
        }
    }

    #[inline]
    pub fn eval_group_packed<const G: usize>(
        &self,
        s: &[u64],
        honest: bool,
        eq_g: &[Ext2; G],
        lut: &[[Ext2; 8]; G],
    ) -> Ext2 {
        debug_assert_eq!(s.len(), G);
        if honest || s.iter().all(|&word| self.is_honest_packed(word)) {
            let b = self.spec.bit_col_start;
            let mask = (1_u64 << self.spec.width) - 1;
            let mut sum = Ext2::zero();
            for j in 0..G {
                sum += lut[j][((s[j] >> b) & mask) as usize];
            }
            return sum;
        }
        let mut sum = Ext2::zero();
        for j in 0..G {
            sum += eq_g[j] * self.eval_packed(s[j]);
        }
        sum
    }

    // Both endpoints use the same piece coefficients after the column fold.
    #[inline]
    pub fn eval_line_slices(&self, lo: &[Ext2], hi: &[Ext2]) -> (Ext2, Ext2) {
        let b = self.spec.bit_col_start;
        if self.spec.width == 2 {
            let p0 = self.spec.prod_cols[0];
            let (b0_0, b0_1) = (lo[b], hi[b]);
            let (b1_0, b1_1) = (lo[b + 1], hi[b + 1]);
            let (p0_0, p0_1) = (lo[p0], hi[p0]);
            let v0 = self.coeffs[0]
                + self.coeffs[1] * b0_0
                + self.coeffs[2] * b1_0
                + self.coeffs[3] * p0_0;
            let dv = self.coeffs[1] * (b0_1 - b0_0)
                + self.coeffs[2] * (b1_1 - b1_0)
                + self.coeffs[3] * (p0_1 - p0_0);
            (v0, dv)
        } else {
            let [p01, p02, p12, p012] = self.spec.prod_cols;
            let v0 = self.coeffs[0]
                + self.coeffs[1] * lo[b]
                + self.coeffs[2] * lo[b + 1]
                + self.coeffs[3] * lo[b + 2]
                + self.coeffs[4] * lo[p01]
                + self.coeffs[5] * lo[p02]
                + self.coeffs[6] * lo[p12]
                + self.coeffs[7] * lo[p012];
            let dv = self.coeffs[1] * (hi[b] - lo[b])
                + self.coeffs[2] * (hi[b + 1] - lo[b + 1])
                + self.coeffs[3] * (hi[b + 2] - lo[b + 2])
                + self.coeffs[4] * (hi[p01] - lo[p01])
                + self.coeffs[5] * (hi[p02] - lo[p02])
                + self.coeffs[6] * (hi[p12] - lo[p12])
                + self.coeffs[7] * (hi[p012] - lo[p012]);
            (v0, dv)
        }
    }
}

// A stored word may carry just one live byte.
/// Evaluate a Boolean column from its low BYTES slot-mask bytes. The sum
/// of all weights is `mass`, including when this is one half of a full fold.
#[inline]
pub fn fold_mask<const BYTES: usize>(bits: u64, subsets: &[[Ext2; 256]], mass: Ext2) -> Ext2 {
    let full = u64::MAX >> (64 - 8 * BYTES);
    let mask = bits & full;
    if mask == 0 {
        return Ext2::zero();
    }
    if mask == full {
        return mass;
    }
    let bytes = mask.to_le_bytes();
    let mut value = subsets[0][usize::from(bytes[0])];
    for g in 1..BYTES {
        value += subsets[g][usize::from(bytes[g])];
    }
    value
}

/// Precomputed round-0 byte-piece multi-point lookup tables.
pub struct Round0ByteLut {
    /// For 4x2-bit layout (`2+2+2+2`): product of low two pieces (256 entries, 32 KiB).
    pair_lo: Vec<Eval6>,
    /// For 4x2-bit layout (`2+2+2+2`): product of high two pieces (256 entries, 32 KiB).
    pair_hi: Vec<Eval6>,
    /// For 3-piece layout (`3+3+2`): per-piece `Eval6` tables of sizes `64, 64, 16`.
    piece_luts: Vec<Vec<Eval6>>,
    /// Precomputed `a1 - a0` for each 2-bit piece pair (`num_b == 4`), used by `mem_lead`.
    piece_step: [[Ext2; 16]; 4],
    /// Pre-packed base-field `slr(x) = slr0 + x * (slr1 - slr0)` for `slr0, slr1 in -2..=2`.
    slr_pf: [BaseEval6; 25],
}

impl Round0ByteLut {
    /// Evaluate the byte selector at six nodes and accumulate the degree-six
    /// memory coefficient omitted by the interpolation nodes.
    #[inline]
    pub fn eval_pair(
        &self,
        pieces: &[PieceLinear],
        s0: u64,
        s1: u64,
        honest: bool,
        rw_t: Ext2,
        acc_d: i64,
        slr_d: i64,
        mem_lead: &mut Ext2,
    ) -> Eval6 {
        let num_b = pieces.len();
        if honest && num_b == 4 {
            let lo0 = ((s0 >> COL_BYTE) & 0xF) as usize;
            let lo1 = ((s1 >> COL_BYTE) & 0xF) as usize;
            let hi0 = ((s0 >> (COL_BYTE + 4)) & 0xF) as usize;
            let hi1 = ((s1 >> (COL_BYTE + 4)) & 0xF) as usize;
            if acc_d != 0 && slr_d != 0 {
                let d0 = self.piece_step[0][(lo0 & 3) | ((lo1 & 3) << 2)];
                let d1 = self.piece_step[1][((lo0 >> 2) & 3) | (((lo1 >> 2) & 3) << 2)];
                let d2 = self.piece_step[2][(hi0 & 3) | ((hi1 & 3) << 2)];
                let d3 = self.piece_step[3][((hi0 >> 2) & 3) | (((hi1 >> 2) & 3) << 2)];
                let bp_prod_d = (d0 * d1) * (d2 * d3);
                *mem_lead += scale_i64(rw_t, acc_d * slr_d) * bp_prod_d;
            }
            self.pair_lo[lo0 | (lo1 << 4)] * self.pair_hi[hi0 | (hi1 << 4)]
        } else if honest {
            let mut bp_lines = [Eval6::zero(); 4];
            for (idx, piece) in pieces.iter().enumerate() {
                let b = piece.spec.bit_col_start;
                let mask = (1_u64 << piece.spec.width) - 1;
                let v0_p = ((s0 >> b) & mask) as usize;
                let v1_p = ((s1 >> b) & mask) as usize;
                bp_lines[idx] = self.piece_luts[idx][v0_p | (v1_p << piece.spec.width)];
            }
            Eval6::mul_pieces(&bp_lines, num_b)
        } else {
            let mut bp_lines = [Eval6::zero(); 4];
            let mut bp_step = [Ext2::zero(); 4];
            for idx in 0..num_b {
                let a0 = pieces[idx].eval_packed_fast(s0, false);
                let a1 = pieces[idx].eval_packed_fast(s1, false);
                let step = a1 - a0;
                bp_step[idx] = step;
                bp_lines[idx] = Eval6::line6(a0, step);
            }
            if num_b == 4 && acc_d != 0 && slr_d != 0 {
                let bp_prod_d = (bp_step[0] * bp_step[1]) * (bp_step[2] * bp_step[3]);
                *mem_lead += scale_i64(rw_t, acc_d * slr_d) * bp_prod_d;
            }
            Eval6::mul_pieces(&bp_lines, num_b)
        }
    }

    #[inline]
    pub fn scale_by_sign_minus_read(&self, value: Eval6, slr0: i64, slr1: i64) -> Eval6 {
        let slr_idx = ((slr0 + 2) * 5 + (slr1 + 2)) as usize;
        value.mul_base_prepacked(&self.slr_pf[slr_idx])
    }

    pub fn build(byte_pieces: &[PieceLinear]) -> Self {
        let num_b = byte_pieces.len();
        let mut pair_lo = Vec::new();
        let mut pair_hi = Vec::new();
        let mut piece_luts = Vec::new();
        let mut piece_step = [[Ext2::zero(); 16]; 4];

        if num_b == 4 {
            let mut p_eval = [[Eval6::zero(); 16]; 4];
            for (idx, piece) in byte_pieces.iter().enumerate() {
                for v0 in 0..4 {
                    let a0 = piece.eq_vals[v0];
                    for v1 in 0..4 {
                        let step = piece.eq_vals[v1] - a0;
                        let k = v0 | (v1 << 2);
                        p_eval[idx][k] = Eval6::line6(a0, step);
                        piece_step[idx][k] = step;
                    }
                }
            }
            pair_lo = vec![Eval6::zero(); 256];
            pair_hi = vec![Eval6::zero(); 256];
            for b0 in 0..16 {
                let p0_0 = b0 & 3;
                let p1_0 = (b0 >> 2) & 3;
                for b1 in 0..16 {
                    let p0_1 = b1 & 3;
                    let p1_1 = (b1 >> 2) & 3;
                    let idx = b0 | (b1 << 4);
                    pair_lo[idx] = p_eval[0][p0_0 | (p0_1 << 2)] * p_eval[1][p1_0 | (p1_1 << 2)];
                    pair_hi[idx] = p_eval[2][p0_0 | (p0_1 << 2)] * p_eval[3][p1_0 | (p1_1 << 2)];
                }
            }
        } else {
            for piece in byte_pieces {
                let n = piece.spec.one_hot_len();
                let mut lut = vec![Eval6::zero(); n * n];
                for v0 in 0..n {
                    let a0 = piece.eq_vals[v0];
                    for v1 in 0..n {
                        lut[v0 | (v1 << piece.spec.width)] =
                            Eval6::line6(a0, piece.eq_vals[v1] - a0);
                    }
                }
                piece_luts.push(lut);
            }
        }

        let mut slr_pf = [base_eval6_from_array([Fp::zero(); 6]); 25];
        for s0 in -2_i64..=2 {
            for s1 in -2_i64..=2 {
                let sd = s1 - s0;
                let arr = core::array::from_fn(|x| Fp::from_i64(s0 + (x as i64) * sd));
                slr_pf[((s0 + 2) * 5 + (s1 + 2)) as usize] = base_eval6_from_array(arr);
            }
        }

        Self {
            pair_lo,
            pair_hi,
            piece_luts,
            piece_step,
            slr_pf,
        }
    }
}

/// Build `eq_slice.len() / 8` 256-entry byte subset-sum lookup tables from `eq_slice`.
pub fn build_byte_subsets(eq_slice: &[Ext2]) -> Vec<[Ext2; 256]> {
    debug_assert_eq!(eq_slice.len() % 8, 0);
    let num_bytes = eq_slice.len() / 8;
    let mut subsets = vec![[Ext2::zero(); 256]; num_bytes];
    for (g, tbl) in subsets.iter_mut().enumerate() {
        for bit in 0..8 {
            let w = eq_slice[8 * g + bit];
            let step = 1_usize << bit;
            for prev in 0..step {
                tbl[prev | step] = tbl[prev] + w;
            }
        }
    }
    subsets
}

#[inline]
pub fn extrapolate_deg3(v: [Ext2; 4]) -> [Ext2; 8] {
    let mut out = [Ext2::zero(); 8];
    out[..4].copy_from_slice(&v);
    for x in 4..8 {
        out[x] = scale_i64(out[x - 1], 4) - scale_i64(out[x - 2], 6) + scale_i64(out[x - 3], 4)
            - out[x - 4];
    }
    out
}

#[inline]
pub fn extrapolate_deg6(v: [Ext2; 6], lead6: Ext2) -> [Ext2; 8] {
    let mut out = [Ext2::zero(); 8];
    out[..6].copy_from_slice(&v);
    let delta6 = scale_i64(lead6, 720);
    for x in 6..8 {
        out[x] = scale_i64(out[x - 1], 6) - scale_i64(out[x - 2], 15) + scale_i64(out[x - 3], 20)
            - scale_i64(out[x - 4], 15)
            + scale_i64(out[x - 5], 6)
            - out[x - 6]
            + delta6;
    }
    out
}

pub fn strict_suffix(dest: &[Ext2], prefix: &mut [Ext2]) {
    let mut mass = Ext2::zero();
    for (&value, weight) in dest.iter().zip(prefix).rev() {
        *weight = mass;
        mass += value;
    }
}

// Newton divided differences on the consecutive nodes 0..=degree.
pub fn bounded_polynomial(values: &[Ext2]) -> UnivariatePoly<Ext2> {
    let mut storage = [Ext2::zero(); MAX_STAGE2_DEGREE + 1];
    let diff = &mut storage[..values.len()];
    diff.copy_from_slice(values);
    for order in 1..diff.len() {
        let step = i64::try_from(order).expect("slot degree at most seven");
        let inv = ext_i64(step).inverse().expect("nonzero interpolation step");
        for i in (order..diff.len()).rev() {
            diff[i] = (diff[i] - diff[i - 1]) * inv;
        }
    }
    let degree = diff.len() - 1;
    let mut coeffs = vec![Ext2::zero(); diff.len()];
    coeffs[0] = diff[degree];
    for i in (0..degree).rev() {
        let node = ext_i64(i64::try_from(i).expect("slot node below seven"));
        for j in (1..=degree - i).rev() {
            coeffs[j] = coeffs[j - 1] - node * coeffs[j];
        }
        coeffs[0] = diff[i] - node * coeffs[0];
    }
    UnivariatePoly::new(coeffs)
}

#[inline]
pub fn mul_pieces(vals: &[Ext2; 4], count: usize) -> Ext2 {
    match count {
        4 => (vals[0] * vals[1]) * (vals[2] * vals[3]),
        3 => (vals[0] * vals[1]) * vals[2],
        2 => vals[0] * vals[1],
        1 => vals[0],
        _ => Ext2::one(),
    }
}

// Both rounds evaluate the same lines after selecting their counter classes.
#[inline]
fn counter_nodes(
    num_i: usize,
    mut l_val: [Ext2; 4],
    l_step: [Ext2; 4],
    mut t_val: [Ext2; 4],
    t_step: [Ext2; 4],
) -> ([Ext2; 6], Eval6) {
    let mut label_arr = [Ext2::zero(); 6];
    let mut target_arr = [Ext2::zero(); 6];
    for x in 0..6 {
        label_arr[x] = mul_pieces(&l_val, num_i);
        target_arr[x] = mul_pieces(&t_val, num_i);
        for idx in 0..num_i {
            l_val[idx] += l_step[idx];
            t_val[idx] += t_step[idx];
        }
    }
    (label_arr, Eval6::from_array6(target_arr))
}

const MAX_CLASSES: usize = MlDsa87::R0_COUNTER_CLASSES;

/// Evaluate label and target pieces at all six nodes for each round-0 counter class.
pub fn round0_counter_tables<P: ParamSet>(
    labels: &[PieceLinear],
    targets: &[PieceLinear],
) -> ([[Ext2; 6]; MAX_CLASSES], [Eval6; MAX_CLASSES]) {
    let num_i = targets.len();

    let mut label_pair_eq = [[Ext2::zero(); 6]; MAX_CLASSES];
    let mut target_pair_eq = [Eval6::zero(); MAX_CLASSES];
    let mut fill_pair_cls = |cls: usize, c0: usize, c1: usize| {
        let mut l_val = [Ext2::zero(); 4];
        let mut l_step = [Ext2::zero(); 4];
        let mut t_val = [Ext2::zero(); 4];
        let mut t_step = [Ext2::zero(); 4];
        for idx in 0..num_i {
            let spec = labels[idx].spec;
            let mask = (1_usize << spec.width) - 1;
            let i0 = (c0 >> spec.bit_offset) & mask;
            let i1 = (c1 >> spec.bit_offset) & mask;
            let l0 = labels[idx].eq_vals[i0];
            l_val[idx] = l0;
            l_step[idx] = labels[idx].eq_vals[i1] - l0;
            let t0 = targets[idx].eq_vals[i0];
            t_val[idx] = t0;
            t_step[idx] = targets[idx].eq_vals[i1] - t0;
        }
        (label_pair_eq[cls], target_pair_eq[cls]) =
            counter_nodes(num_i, l_val, l_step, t_val, t_step);
    };
    for c in 0..P::TAU {
        fill_pair_cls(c, c, c);
    }
    for c in 1..P::TAU {
        fill_pair_cls(P::TAU + c - 1, c, c - 1);
    }

    (label_pair_eq, target_pair_eq)
}

/// Evaluate label and target pieces at all six nodes for each round-1 counter class.
pub fn round1_counter_tables<P: ParamSet>(
    labels: &[PieceLinear],
    label_luts: &[[Ext2; 64]; 4],
    target_luts: &[[Ext2; 64]; 4],
) -> (Vec<[Ext2; 6]>, Vec<Eval6>) {
    let num_i = labels.len();
    let mut label_r1_eq = vec![[Ext2::zero(); 6]; P::R1_COUNTER_CLASSES];
    let mut target_r1_eq = vec![Eval6::zero(); P::R1_COUNTER_CLASSES];
    for cls in 0..P::R1_COUNTER_CLASSES {
        let c0 = cls >> 3;
        let d1 = (cls >> 2) & 1;
        let d2 = (cls >> 1) & 1;
        let d3 = cls & 1;
        if c0 < d1 + d2 + d3 {
            continue;
        }
        let c1 = c0 - d1;
        let c2 = c1 - d2;
        let c3 = c2 - d3;
        let mut l_val = [Ext2::zero(); 4];
        let mut l_step = [Ext2::zero(); 4];
        let mut t_val = [Ext2::zero(); 4];
        let mut t_step = [Ext2::zero(); 4];
        for idx in 0..num_i {
            let spec = labels[idx].spec;
            let mask = (1_usize << spec.width) - 1;
            let v0 = (c0 >> spec.bit_offset) & mask;
            let v1 = (c1 >> spec.bit_offset) & mask;
            let v2 = (c2 >> spec.bit_offset) & mask;
            let v3 = (c3 >> spec.bit_offset) & mask;
            let lo_idx = v0 | (v1 << spec.width);
            let hi_idx = v2 | (v3 << spec.width);
            let llo = label_luts[idx][lo_idx];
            l_val[idx] = llo;
            l_step[idx] = label_luts[idx][hi_idx] - llo;
            let tlo = target_luts[idx][lo_idx];
            t_val[idx] = tlo;
            t_step[idx] = target_luts[idx][hi_idx] - tlo;
        }
        (label_r1_eq[cls], target_r1_eq[cls]) = counter_nodes(num_i, l_val, l_step, t_val, t_step);
    }

    (label_r1_eq, target_r1_eq)
}
