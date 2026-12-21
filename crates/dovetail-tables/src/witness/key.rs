//! Shared immutable prover preprocessing.

use crate::relation::{KeyPublic, RowPublic};
use crate::witness::{exact_product, quotient_ntt, Error, Part, Result};
use dovetail_mldsa::params::RING_DEGREE;
use std::sync::{Arc, OnceLock};

/// One per-key owner of public tables and lazily cached prover transforms.
/// Build once and reuse for all rows. Raw-table keys support arithmetic checks;
/// constructing witnesses from prepared records requires a native-bound key.
pub struct ProverKey {
    public: Arc<KeyPublic>,
    quotient_images: OnceLock<KeyImages<u32, RING_DEGREE>>,
    product_images: OnceLock<KeyImages<u64, { 2 * RING_DEGREE }>>,
}

pub(crate) struct KeyImages<T, const N: usize> {
    pub(crate) a: Vec<Vec<[T; N]>>,
    pub(crate) t1: Vec<[T; N]>,
}

impl ProverKey {
    /// Retain validated immutable tables without copying or expanding them.
    #[must_use]
    pub fn new(public: Arc<KeyPublic>) -> Self {
        Self {
            public,
            quotient_images: OnceLock::new(),
            product_images: OnceLock::new(),
        }
    }

    /// Shared verifier-facing key.
    #[must_use]
    pub fn public(&self) -> &Arc<KeyPublic> {
        &self.public
    }

    pub(crate) fn validate_row(&self, row: &RowPublic) -> Result<()> {
        if !Arc::ptr_eq(&self.public, &row.key) && self.public != row.key {
            return Err(Error::Relation(Part::Key));
        }
        Ok(row.validate()?)
    }

    /// Cached quotient-transform images of the immutable key.
    #[must_use]
    pub(crate) fn quotient_images(&self) -> &KeyImages<u32, RING_DEGREE> {
        self.quotient_images.get_or_init(|| {
            let ntt = quotient_ntt::Ntt::get();
            KeyImages {
                a: self
                    .public
                    .a()
                    .iter()
                    .map(|r| r.iter().map(|p| ntt.forward(p)).collect())
                    .collect(),
                t1: self
                    .public
                    .t1_shifted()
                    .iter()
                    .map(|p| ntt.forward(p))
                    .collect(),
            }
        })
    }

    /// Cached exact-product images of the immutable key.
    #[must_use]
    pub(crate) fn product_images(&self) -> &KeyImages<u64, { 2 * RING_DEGREE }> {
        self.product_images.get_or_init(|| {
            let ntt = exact_product::Ntt::get();
            KeyImages {
                a: self
                    .public
                    .a()
                    .iter()
                    .map(|r| r.iter().map(|p| ntt.forward(p)).collect())
                    .collect(),
                t1: self
                    .public
                    .t1_shifted()
                    .iter()
                    .map(|p| ntt.forward(p))
                    .collect(),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::witness::{row_from_prepared, row_from_prepared_with_scratch, RowScratch};
    use dovetail_mldsa::{bounded::BoundedVerifyingKey, scheme, ParameterSet};

    #[test]
    fn row_export_recovers_after_modulus_quotient_failure() {
        let set = ParameterSet::MlDsa44;
        let (pk, sk) = scheme::keygen_internal(set, &[41; 32]);
        let native = BoundedVerifyingKey::new(set, &pk).unwrap();
        let prepare = |message: &[u8]| {
            let signature = scheme::sign(set, &sk, message, b"", &[0; 32]).unwrap();
            native.prepare(message, &signature).unwrap()
        };
        let first = prepare(b"quotient failure");
        let next = prepare(b"scratch recovery");
        let public = Arc::new(crate::relation::key_public(native.verifying_key()));
        let key = ProverKey::new(Arc::clone(&public));
        let faulty = ProverKey::new(public);
        let (other_pk, _) = scheme::keygen_internal(set, &[42; 32]);
        let other = BoundedVerifyingKey::new(set, &other_pk).unwrap();
        let other = ProverKey::new(Arc::new(crate::relation::key_public(other.verifying_key())));
        // Test-only cache corruption preserves canonical key binding and row
        // admission, reaching the arithmetic guard after scratch is populated.
        let images = other.quotient_images();
        assert!(faulty
            .quotient_images
            .set(KeyImages {
                a: images.a.clone(),
                t1: images.t1.clone(),
            })
            .is_ok());
        let mut scratch = RowScratch::default();
        assert_eq!(
            row_from_prepared_with_scratch(&faulty, &first, &mut scratch),
            Err(Error::Relation(Part::ModulusQuotient))
        );
        // A different record must replace the failed record's live transforms.
        assert_ne!(first.verified().z(), next.verified().z());
        let expected = row_from_prepared(&key, &next).unwrap();
        let actual = row_from_prepared_with_scratch(&key, &next, &mut scratch).unwrap();
        assert_eq!(actual, expected);
    }
}
