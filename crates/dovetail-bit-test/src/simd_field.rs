//! Canonical-coordinate NEON addition for F_(2^64-59)^2.
//!
//! This accelerates additions only. Extension multiplication uses the audited
//! scalar field backend. No assumptions about the field object's memory layout
//! are made: lanes enter and leave through canonical coordinate accessors.
use crate::field::E;
#[cfg(target_arch = "aarch64")]
use crate::field::{F, MODULUS};
use jolt_field::Fold;
#[allow(unused_imports)]
use jolt_field::Ring as _;

/// The two independent base coordinates occupy the two u64 NEON lanes.
#[inline(always)]
#[must_use]
pub fn add(a: E, b: E) -> E {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory in the AArch64 target ABI; all inputs are
        // canonical field representatives. The kernel performs no memory IO.
        unsafe { add_neon(a, b) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a + b
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_neon(a: E, b: E) -> E {
    use std::arch::aarch64::{
        vaddq_u64, vandq_u64, vcltq_u64, vdupq_n_u64, vgetq_lane_u64, vsetq_lane_u64, vsubq_u64,
    };
    let av = vsetq_lane_u64::<1>(
        a.c1().to_canonical_u64(),
        vdupq_n_u64(a.c0().to_canonical_u64()),
    );
    let bv = vsetq_lane_u64::<1>(
        b.c1().to_canonical_u64(),
        vdupq_n_u64(b.c0().to_canonical_u64()),
    );
    // Canonical a+b = a-(p-b), adding p exactly on unsigned borrow.
    // Unlike carry-then-canonicalize, this needs only one comparison.
    let modulus = vdupq_n_u64(MODULUS);
    let gap = vsubq_u64(modulus, bv);
    let borrow = vcltq_u64(av, gap);
    let canonical = vaddq_u64(vsubq_u64(av, gap), vandq_u64(borrow, modulus));
    E::new(
        F::from_u64(vgetq_lane_u64::<0>(canonical)),
        F::from_u64(vgetq_lane_u64::<1>(canonical)),
    )
}

/// In-place source fold using the backend's precomputed challenge matrix.
/// Each extension coordinate reduces a sum of two products once. Arithmetic
/// stays in the pinned field backend and needs no field-layout assumptions.
pub fn fold(values: &mut Vec<E>, challenge: E) {
    let backend = crate::extension_kernels::selected();
    if values.len() >= 2
        && values.len().is_multiple_of(2)
        && backend != crate::extension_kernels::Backend::Scalar
    {
        return crate::extension_kernels::fold(values, challenge, backend);
    }
    let half = values.len() / 2;
    let context = E::precompute(challenge);
    for i in 0..half {
        values[i] = E::fold_one(&context, values[i], values[i + half]);
    }
    values.truncate(half);
}

#[must_use]
pub const fn backend() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "neon-u64x2-add-scalar-mul"
    } else {
        "scalar"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{F, MODULUS};
    #[allow(unused_imports)]
    use jolt_field::Ring as _;
    use jolt_field::{One, Zero};

    #[test]
    fn selected_folds_preserve_small_and_odd_length_behavior() {
        use crate::extension_kernels::{with_backend, Backend};
        let r = E::new(F::from_u64(7), F::from_u64(11));
        for n in [0, 1, 2, 3, 5, 16] {
            let source: Vec<E> = (0..n)
                .map(|i| E::new(F::from_u64(i), F::from_u64(i + 1)))
                .collect();
            let half = source.len() / 2;
            let expected: Vec<E> = (0..half)
                .map(|i| source[i] + r * (source[i + half] - source[i]))
                .collect();
            for backend in [Backend::Scalar, Backend::Deferred, Backend::Packed] {
                let mut actual = source.clone();
                with_backend(backend, || fold(&mut actual, r));
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn canonical_add_matches_scalar_at_boundaries_and_randomly() {
        let boundaries = [
            0,
            1,
            58,
            59,
            60,
            MODULUS / 2,
            MODULUS - 60,
            MODULUS - 2,
            MODULUS - 1,
        ];
        for &a in &boundaries {
            for &b in &boundaries {
                let x = E::new(F::from_u64(a), F::from_u64(b));
                let y = E::new(F::from_u64(b), F::from_u64(a));
                assert_eq!(add(x, y), x + y);
            }
        }
        let mut state = 19u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            F::from_u64(state % MODULUS)
        };
        for _ in 0..10000 {
            let x = E::new(next(), next());
            let y = E::new(next(), next());
            assert_eq!(add(x, y), x + y);
        }
    }

    #[test]
    fn folds_match_scalar_including_zero_and_one() {
        let source: Vec<E> = (0..32)
            .map(|i| E::new(F::from_u64(MODULUS - 1 - i), F::from_u64(i * i)))
            .collect();
        for challenge in [
            E::zero(),
            E::one(),
            E::new(F::from_u64(MODULUS - 1), F::from_u64(19)),
        ] {
            let (lo, hi) = source.split_at(source.len() / 2);
            let expected: Vec<_> = lo
                .iter()
                .zip(hi)
                .map(|(&a, &b)| a + challenge * (b - a))
                .collect();
            let mut actual = source.clone();
            fold(&mut actual, challenge);
            assert_eq!(actual, expected);
        }
    }
}
