//! Lookup accumulation choices, independent of the selector-stream schedule.
//! All table coordinates are canonical. `Config::validate` bounds the entire
//! matrix by 2^28 entries, so a coordinate receives at most 2^28 additions.
//! Its unreduced sum is <2^92: u128 and (u64 low, u64 carry) are both exact.
use crate::field::{E, F, MODULUS};
use crate::packed_projection::VerifierAccumulation;
#[allow(unused_imports)]
use jolt_field::Ring as _;
use jolt_field::Zero;

pub(crate) enum Accumulator {
    Scalar(Vec<E>),
    Simd(Vec<E>),
    Delayed(Vec<[u128; 2]>),
    DelayedSimd(Vec<([u64; 2], [u64; 2])>),
}
impl Accumulator {
    pub(crate) fn new(kind: VerifierAccumulation, len: usize) -> Self {
        match kind {
            VerifierAccumulation::Scalar => Self::Scalar(vec![E::zero(); len]),
            VerifierAccumulation::Simd => Self::Simd(vec![E::zero(); len]),
            VerifierAccumulation::Delayed => Self::Delayed(vec![[0; 2]; len]),
            VerifierAccumulation::DelayedSimd => Self::DelayedSimd(vec![([0; 2], [0; 2]); len]),
        }
    }
    pub(crate) fn add(&mut self, offset: usize, selectors: &[u8], table: &[E; 81]) {
        match self {
            Self::Scalar(v) => {
                for (dst, &s) in v[offset..].iter_mut().zip(selectors) {
                    *dst += table[s as usize];
                }
            }
            Self::Simd(v) => {
                for (dst, &s) in v[offset..].iter_mut().zip(selectors) {
                    *dst = crate::simd_field::add(*dst, table[s as usize]);
                }
            }
            Self::Delayed(v) => {
                let raw: [[u64; 2]; 81] = core::array::from_fn(|i| {
                    [
                        table[i].c0().to_canonical_u64(),
                        table[i].c1().to_canonical_u64(),
                    ]
                });
                for (dst, &s) in v[offset..].iter_mut().zip(selectors) {
                    let pair = raw[s as usize];
                    dst[0] += u128::from(pair[0]);
                    dst[1] += u128::from(pair[1]);
                }
            }
            Self::DelayedSimd(v) => {
                let raw: [[u64; 2]; 81] = core::array::from_fn(|i| {
                    [
                        table[i].c0().to_canonical_u64(),
                        table[i].c1().to_canonical_u64(),
                    ]
                });
                for (dst, &s) in v[offset..].iter_mut().zip(selectors) {
                    add_carry(&mut dst.0, &mut dst.1, raw[s as usize]);
                }
            }
        }
    }
    pub(crate) fn finish(self) -> Vec<E> {
        match self {
            Self::Scalar(v) | Self::Simd(v) => v,
            Self::Delayed(v) => v.into_iter().map(|x| from_wide(x[0], x[1])).collect(),
            Self::DelayedSimd(v) => v
                .into_iter()
                .map(|(lo, hi)| {
                    from_wide(
                        u128::from(lo[0]) | (u128::from(hi[0]) << 64),
                        u128::from(lo[1]) | (u128::from(hi[1]) << 64),
                    )
                })
                .collect(),
        }
    }
}
/// Every call is bounded by the validated <=2^28 canonical summands.
/// Write x=lo+2^64*hi and use 2^64=59 (mod p). Here hi<2^28,
/// so 59*hi<2^34. If the first addition carries, its low word is <2^34;
/// adding the carry correction 59 cannot overflow. One subtraction suffices.
#[inline(always)]
pub(crate) fn reduce_wide(x: u128) -> F {
    let hi = (x >> 64) as u64;
    debug_assert!(hi < (1 << 28));
    let (lo, carry) = (x as u64).overflowing_add(hi * 59);
    let corrected = lo + u64::from(carry) * 59;
    F::from_u64(if corrected >= MODULUS {
        corrected - MODULUS
    } else {
        corrected
    })
}
fn from_wide(a: u128, b: u128) -> E {
    E::new(reduce_wide(a), reduce_wide(b))
}
#[inline(always)]
fn add_carry(lo: &mut [u64; 2], hi: &mut [u64; 2], value: [u64; 2]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the AArch64 baseline supplies NEON. Each array holds exactly
    // two initialized, u64-aligned lanes. The mutable halves are disjoint.
    // Each canonical add contributes at most one carry per lane, bounded
    // by the 2^28 entries allowed by Config::validate.
    unsafe {
        use std::arch::aarch64::{vaddq_u64, vcltq_u64, vld1q_u64, vst1q_u64, vsubq_u64};
        let previous = vld1q_u64(lo.as_ptr());
        let next = vaddq_u64(previous, vld1q_u64(value.as_ptr()));
        // Comparison lanes are all ones on carry; subtracting them adds one.
        let carries = vcltq_u64(next, previous);
        vst1q_u64(hi.as_mut_ptr(), vsubq_u64(vld1q_u64(hi.as_ptr()), carries));
        vst1q_u64(lo.as_mut_ptr(), next);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for lane in 0..2 {
        let (next, carry) = lo[lane].overflowing_add(value[lane]);
        lo[lane] = next;
        hi[lane] += u64::from(carry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use jolt_field::Ring as _;
    #[test]
    fn pseudo_mersenne_reduction_matches_wide_remainder() {
        let check = |x: u128| {
            assert_eq!(
                reduce_wide(x).to_canonical_u64(),
                (x % u128::from(MODULUS)) as u64
            );
        };
        for hi in [0u64, 1, 43, (1 << 28) - 1] {
            for lo in [0, 1, MODULUS - 1, MODULUS, u64::MAX - 59, u64::MAX] {
                check((u128::from(hi) << 64) | u128::from(lo));
            }
        }
        let mut state = 719u64;
        for _ in 0..10000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            check((u128::from(state & ((1 << 28) - 1)) << 64) | u128::from(state.rotate_left(29)));
        }
    }
    #[test]
    fn repeated_near_modulus_values_preserve_all_carries() {
        let table = [E::new(F::from_u64(MODULUS - 1), F::from_u64(MODULUS - 59)); 81];
        for kind in [
            VerifierAccumulation::Scalar,
            VerifierAccumulation::Simd,
            VerifierAccumulation::Delayed,
            VerifierAccumulation::DelayedSimd,
        ] {
            let mut accumulator = Accumulator::new(kind, 3);
            let mut expected = E::zero();
            for _ in 0..65537 {
                accumulator.add(0, &[0, 40, 80], &table);
                expected += table[0];
            }
            assert_eq!(accumulator.finish(), vec![expected; 3]);
        }
    }
}
