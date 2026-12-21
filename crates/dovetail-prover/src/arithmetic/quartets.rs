use super::HintColumns;
use dovetail_proof::field::{Ext2, Fp};
use dovetail_types::ParamSet;
use jolt_field::{ExtField, One, Ring, Zero};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// A quartet bit plane is one of fifteen nonempty subsets, or zero.
/// Products commute, so 120 unordered pairs and 680 unordered triples
/// cover the two monomials in U1. Cache both the bin numbers and their
/// four-corner polynomial expansions outside the record loop.
struct MaskBins {
    pair_index: [u16; 256],
    triple_index: [u16; 4096],
    pair_corners: Vec<u64>,
    triple_corners: Vec<u64>,
}

impl MaskBins {
    fn new() -> Self {
        let mut out = Self {
            pair_index: [0; 256],
            triple_index: [0; 4096],
            pair_corners: Vec::with_capacity(120),
            triple_corners: Vec::with_capacity(680),
        };
        let outer = |a: usize, b: u64, width: u32| {
            let mut bits = 0;
            for i in 0..4 {
                if a & (1 << i) != 0 {
                    bits |= b << (width * i);
                }
            }
            bits
        };
        for a in 1..16 {
            for b in a..16 {
                let id = out.pair_corners.len() as u16;
                out.pair_index[(a << 4) | b] = id;
                out.pair_index[(b << 4) | a] = id;
                out.pair_corners.push(outer(a, b as u64, 4));
                for c in b..16 {
                    let id = out.triple_corners.len() as u16;
                    for (x, y, z) in [
                        (a, b, c),
                        (a, c, b),
                        (b, a, c),
                        (b, c, a),
                        (c, a, b),
                        (c, b, a),
                    ] {
                        out.triple_index[(x << 8) | (y << 4) | z] = id;
                    }
                    out.triple_corners.push(outer(a, outer(b, c as u64, 4), 16));
                }
            }
        }
        out
    }

    #[inline]
    fn add_high(&self, bins: &mut [Ext2], high: &[i8], eta: Ext2) {
        let bytes: &[i8; 4] = high.try_into().expect("four high coefficients");
        let word = u32::from_le_bytes(bytes.map(|b| b as u8));
        let mask =
            |bit: u32| (((word >> bit) & 0x0101_0101).wrapping_mul(0x0102_0408) >> 24) as usize;
        let a = mask(5);
        if a != 0 {
            let d = mask(4);
            if d != 0 {
                bins[usize::from(self.pair_index[(a << 4) | d])] += eta;
            }
            let b = mask(3);
            let c = mask(2);
            if b != 0 && c != 0 {
                let id = self.triple_index[(a << 8) | (b << 4) | c];
                bins[self.pair_corners.len() + usize::from(id)] += eta;
            }
        }
    }

    fn expand(&self, bins: &[Ext2], out: &mut QuartetCubic) {
        let (pairs, triples) = bins.split_at(self.pair_corners.len());
        let scatter = |masses: &[Ext2], corners: &[u64], dst: &mut [Ext2]| {
            for (&mass, &mask) in masses.iter().zip(corners) {
                if !mass.is_zero() {
                    let mut bits = mask;
                    while bits != 0 {
                        dst[bits.trailing_zeros() as usize] += mass;
                        bits &= bits - 1;
                    }
                }
            }
        };
        scatter(pairs, &self.pair_corners, out.pair.as_flattened_mut());
        scatter(
            triples,
            &self.triple_corners,
            out.triple.as_flattened_mut().as_flattened_mut(),
        );
    }
}

#[derive(Default)]
pub struct QuartetCubic {
    pair: [[Ext2; 4]; 4],
    triple: [[[Ext2; 4]; 4]; 4],
}

pub fn quartet_weights(x: Ext2, y: Ext2) -> [Ext2; 4] {
    let xy = x * y;
    [Ext2::one() - x - y + xy, x - xy, y - xy, xy]
}

impl QuartetCubic {
    pub fn add_mapped(&mut self, src: &Self, map: impl Fn(Ext2) -> Ext2) {
        for (dst, &v) in self
            .pair
            .as_flattened_mut()
            .iter_mut()
            .zip(src.pair.as_flattened())
        {
            *dst += map(v);
        }
        for (dst, &v) in self
            .triple
            .as_flattened_mut()
            .as_flattened_mut()
            .iter_mut()
            .zip(src.triple.as_flattened().as_flattened())
        {
            *dst += map(v);
        }
    }

    pub fn eval(&self, weights: &[Ext2; 4]) -> Ext2 {
        let mut out = Ext2::zero();
        for (i, &wi) in weights.iter().enumerate() {
            for (j, &wj) in weights.iter().enumerate() {
                let inner: Ext2 = weights
                    .iter()
                    .zip(&self.triple[i][j])
                    .map(|(&wk, &v)| wk * v)
                    .sum();
                out += wi * wj * (self.pair[i][j] + inner);
            }
        }
        out
    }
}

/// Per quartet position, sum the record weights for the possible sign masks
/// at each active step corner. Wraps have their own masses, including the
/// exceptional coefficient where a wrap occurs without a step.
#[derive(Default)]
struct HintQuartetBins {
    step_by_sign: [[Ext2; 16]; 4],
    wrap: [Ext2; 4],
    wrap_step_nonpositive: [[[Ext2; 4]; 4]; 4],
}

#[derive(Default)]
pub struct QuartetTerms {
    pub correction: QuartetCubic,
    pub usehint: QuartetCubic,
}

#[allow(clippy::op_ref, reason = "a slice is compared with a fixed array")]
pub fn quartet_terms<'a, P: ParamSet>(
    witness: impl Into<HintColumns<'a>>,
    rho: &[Ext2],
    eq_t: &[Ext2],
    varsigma: Ext2,
) -> Vec<QuartetTerms> {
    let witness = witness.into();
    const QUARTETS: usize = 32; // 128 consecutive bytes per witness plane per row
    let stripes = P::CELLS_PER_RECORD / (4 * QUARTETS);
    const {
        assert!(P::LIVE_ROW_CELLS.is_multiple_of(4 * QUARTETS));
    }
    const BAND: usize = 8192;
    let jobs = rho.len().div_ceil(BAND) * stripes;
    // Only the six-plane range gate needs subset bins. A zero-length
    // vector keeps the wide path free of bin allocations.
    let masks = (P::HIGH_PLANES == 6).then(MaskBins::new);
    let n_bins = masks
        .as_ref()
        .map_or(0, |m| m.pair_corners.len() + m.triple_corners.len());
    let fill = |job: usize| {
        let stripe = (job % stripes) * QUARTETS;
        let start = (job / stripes) * BAND;
        let mut high_bins = vec![Ext2::zero(); QUARTETS * n_bins];
        let mut hint_bins: Vec<_> = (0..QUARTETS).map(|_| HintQuartetBins::default()).collect();
        let mut terms: Vec<_> = (0..QUARTETS).map(|_| QuartetTerms::default()).collect();
        if 4 * stripe >= P::LIVE_ROW_CELLS {
            return terms;
        }
        for t in start..(start + BAND).min(rho.len()) {
            let eta_sigma = eq_t[t] * varsigma;
            for (p, bin) in hint_bins.iter_mut().enumerate() {
                let b = t * P::CELLS_PER_RECORD + 4 * (stripe + p);
                let high = &witness.high[b..b + 4];
                if let Some(masks) = &masks {
                    masks.add_high(&mut high_bins[p * n_bins..(p + 1) * n_bins], high, eq_t[t]);
                }
                let h = &witness.step[b..b + 4];
                let e = &witness.wrap[b..b + 4];
                if h == &[0; 4] && e == &[0; 4] {
                    continue;
                }
                let s = &witness.sign[b..b + 4];
                let sign = usize::from(s[0] != 0)
                    | (usize::from(s[1] != 0) << 1)
                    | (usize::from(s[2] != 0) << 2)
                    | (usize::from(s[3] != 0) << 3);
                for (j, &step) in h.iter().enumerate() {
                    if step != 0 {
                        bin.step_by_sign[j][sign] += rho[t];
                    }
                }
                if e == &[0; 4] {
                    continue;
                }
                let u = &mut terms[p].usehint;
                for (i, &wrap) in e.iter().enumerate() {
                    if wrap != 0 {
                        bin.wrap[i] += rho[t];
                        for j in 0..4 {
                            let w = u64::from((high[j] as u8) & P::HIGH_MASK_U8);
                            u.pair[i][j] += eta_sigma.mul_base(Fp::from_u64(w));
                            if h[j] != 0 {
                                for (k, &sign_bit) in s.iter().enumerate() {
                                    if sign_bit == 0 {
                                        bin.wrap_step_nonpositive[i][j][k] += rho[t];
                                        u.triple[i][j][k] += eta_sigma;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (p, (term, bin)) in terms.iter_mut().zip(hint_bins).enumerate() {
            debug_assert!(4 * (stripe + p) < P::LIVE_ROW_CELLS);
            for i in 0..4 {
                for j in 0..4 {
                    let mut signed_step = Ext2::zero();
                    for (mask, &mass) in bin.step_by_sign[i].iter().enumerate() {
                        if mask & (1 << j) == 0 {
                            signed_step -= mass;
                        } else {
                            signed_step += mass;
                        }
                    }
                    // The four weights sum to one, so the same wrap mass
                    // in each j column represents the linear wrap term.
                    term.correction.pair[i][j] =
                        signed_step.mul_base(Fp::from_u64(2 * P::GAMMA2)) + bin.wrap[i];
                    for k in 0..4 {
                        let mass = bin.wrap_step_nonpositive[i][j][k];
                        term.correction.triple[i][j][k] = Ext2::zero() - mass - mass;
                        term.usehint.triple[i][j][k] =
                            term.usehint.triple[i][j][k].mul_base(Fp::from_i64(-P::TOP_HIGH_PART));
                    }
                }
            }
            if let Some(masks) = &masks {
                masks.expand(&high_bins[p * n_bins..(p + 1) * n_bins], &mut term.usehint);
            }
        }
        terms
    };
    #[cfg(feature = "parallel")]
    let bands: Vec<_> = (0..jobs).into_par_iter().map(fill).collect();
    #[cfg(not(feature = "parallel"))]
    let bands: Vec<_> = (0..jobs).map(fill).collect();
    let mut bands = bands.into_iter();
    let mut total: Vec<_> = bands.by_ref().take(stripes).flatten().collect();
    for (index, band) in bands.enumerate() {
        let start = (index % stripes) * QUARTETS;
        for (dst, src) in total[start..start + QUARTETS].iter_mut().zip(band) {
            dst.correction.add_mapped(&src.correction, |v| v);
            dst.usehint.add_mapped(&src.usehint, |v| v);
        }
    }
    total
}
