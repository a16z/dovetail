//! Low-level operations shared with Dovetail protocol arithmetic.
//! Callers supply fixed-size coefficient buffers in row-major order.
//! The key constructors and mutable key storage stay in this crate.

#[cfg(target_arch = "x86_64")]
pub use crate::expand::append_rate;
pub use crate::expand::{expand_matrices_with_usage, expand_matrices_with_usage_on};
pub use crate::ntt::{add_reversed_products, invntt_tomont, ntt};
pub use crate::packing::{pk_split, unpack_t1};
pub use crate::poly::{shift_left_d, Coefficients};
pub use crate::reduce::{center, freeze, reduce32};

/// Apply the same continuation budget to the counts from a SIMD kernel.
pub fn matrix_usage(counts: &[usize]) -> crate::Result<crate::bounded::MatrixUsage> {
    if counts.len() > crate::bounded::MAX_MATRIX_ENTRIES {
        return Err(crate::Error::MatrixCapacity);
    }
    crate::bounded::MatrixUsage::new(counts.iter().copied())
}

/// Reference operations for cross-crate arithmetic tests.
#[cfg(feature = "test-utils")]
pub mod test_utils {
    pub use crate::expand::{append_ntt_block, expand_a, expand_matrix_with_usage_on};
    pub use crate::packing::{pk_decode, pk_encode};
    use crate::{Poly, PolyVec};

    #[must_use]
    pub fn poly(c: super::Coefficients) -> Poly {
        Poly { c }
    }

    #[must_use]
    pub fn poly_vec(v: Vec<Poly>) -> PolyVec {
        PolyVec { v }
    }

    #[must_use]
    pub fn shake128(seed: &[u8], suffix: &[u8]) -> crate::hash::G128Reader {
        crate::hash::G128::new()
            .absorb(seed)
            .absorb(suffix)
            .finalize()
    }

    #[must_use]
    pub fn shake256(seed: &[u8]) -> crate::hash::H256Reader {
        crate::hash::H256::new().absorb(seed).finalize()
    }
}
