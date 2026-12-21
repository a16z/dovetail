//! Coefficient-domain public keys and public rows, with their validation.
//!
//! Compiled with `prover` only: a build without it keeps the descriptors, the
//! bounds and the error type, and reads no coefficient form of a key.
//!
//! The aggregate prover writes each prepared record directly into batch
//! columns without constructing a coefficient-domain key. Callers supplying
//! their own rows use [`RowPublic::validate_values`] to check the public values.

mod validation;

use crate::relation::{Coefficients, Result};
use dovetail_keccak::SHAKE256_OUTPUT_64_BYTES;
use dovetail_mldsa::{hoisted::ExpandedVerifyingKey, params::RING_DEGREE, ParameterSet};
use std::sync::Arc;

/// Public coefficient matrix and shifted public-key vector.
pub struct KeyPublic {
    set: ParameterSet,
    tr: Option<[u8; SHAKE256_OUTPUT_64_BYTES]>,
    /// Centered coefficient-domain matrix, k rows by l columns.
    a: Vec<Coefficients>,
    /// Canonical public-key coefficients multiplied by `2^D_DROPPED_BITS`.
    t1_shifted: Coefficients,
}

impl PartialEq for KeyPublic {
    fn eq(&self, other: &Self) -> bool {
        self.set == other.set
            && self.tr == other.tr
            && self.a == other.a
            && self.t1_shifted == other.t1_shifted
    }
}

impl Eq for KeyPublic {}

impl KeyPublic {
    /// Validate untrusted coefficient tables once. These tables have no key-hash
    /// provenance and cannot be used with `row_from_prepared`. Use `key_public`
    /// to construct a key bound to native canonical-key preprocessing.
    pub fn new(set: ParameterSet, a: Vec<Coefficients>, t1_shifted: Coefficients) -> Result<Self> {
        let key = Self {
            set,
            tr: None,
            a,
            t1_shifted,
        };
        validation::key(&key)?;
        Ok(key)
    }

    /// Standardized profile validated at construction.
    #[must_use]
    pub fn parameter_set(&self) -> ParameterSet {
        self.set
    }

    /// Canonical native key hash, absent for unbound coefficient tables.
    #[must_use]
    pub fn tr(&self) -> Option<&[u8; SHAKE256_OUTPUT_64_BYTES]> {
        self.tr.as_ref()
    }

    /// Centered coefficient matrix.
    #[must_use]
    pub fn a(&self) -> &[Coefficients] {
        &self.a
    }

    /// Canonical shifted public-key vector.
    #[must_use]
    pub fn t1_shifted(&self) -> &Coefficients {
        &self.t1_shifted
    }
}

impl std::fmt::Debug for KeyPublic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeyPublic")
            .field("parameter_set", &self.set)
            .field(
                "matrix_shape",
                &(self.set.params().k(), self.set.params().l()),
            )
            .field("t1_polynomials", &self.t1_shifted.len())
            .finish_non_exhaustive()
    }
}

/// Public coefficients for one signature; callers authenticate A, t1, c and w1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowPublic {
    /// Shared key coefficients, constructed once per key.
    pub key: std::sync::Arc<KeyPublic>,
    /// Sparse coefficient-domain challenge with tau entries in {-1,1}.
    pub c: [i32; RING_DEGREE],
    /// Recovered high bits, k polynomials.
    pub w1_prime: Coefficients,
}

/// Recover coefficient-domain A and shifted t1 from cached expansion.
#[must_use]
pub fn key_public(key: &ExpandedVerifyingKey) -> KeyPublic {
    let a = key
        .coefficient_matrix()
        .iter()
        .map(|row| row.iter().map(|p| *p.coeffs()).collect())
        .collect();
    let mut public = KeyPublic::new(
        key.params().parameter_set(),
        a,
        key.shifted_t1()
            .polys()
            .iter()
            .map(|p| *p.coeffs())
            .collect(),
    )
    .expect("native key expansion satisfies coefficient windows");
    public.tr = Some(*key.tr());
    public
}

/// Aggregate verifier constructor from transported challenge seed and high bits.
/// Callers must authenticate these values and check the final challenge hash.
/// This verifier reconstruction does not enforce the `SampleInBall` draw cap.
/// Exceeding the frozen cap has probability below 2^-202 per row across the
/// three sets (log2 probability -202.93 for ML-DSA-44 at cap 128, -463.58 for
/// ML-DSA-65 at cap 264, and -364.64 for ML-DSA-87 at cap 264);
/// the proving lane rejects such rows because its fixed circuit cannot encode
/// their rejection trace. Provers must use `crate::prover::batch::BatchRow::write_prepared`
/// or `crate::witness::row_from_prepared`, which both enforce the cap.
pub fn row_public_from_parts(
    key: &Arc<KeyPublic>,
    seed: &[u8],
    w1_prime: Coefficients,
) -> Result<RowPublic> {
    let params = key.parameter_set().params();
    let c = *dovetail_mldsa::public::challenge(params.parameter_set(), seed)?.coeffs();
    let public = RowPublic {
        key: Arc::clone(key),
        c,
        w1_prime,
    };
    public.validate()?;
    Ok(public)
}

impl RowPublic {
    /// Validate mutable row data and its profile; immutable key tables were
    /// already validated at key construction.
    pub fn validate(&self) -> Result<()> {
        Self::validate_values(self.key.parameter_set(), &self.c, &self.w1_prime)
    }

    /// Validate the challenge and the recovered high bits of one row of
    /// `set`, the mutable values of a row, for a caller that holds them
    /// without the coefficient tables of the key. [`Self::validate`] is this
    /// check under the parameter set of the row's key.
    pub fn validate_values(
        set: ParameterSet,
        c: &[i32; RING_DEGREE],
        w1_prime: &Coefficients,
    ) -> Result<()> {
        validation::row_values(set.params(), c, w1_prime)
    }
}

#[cfg(test)]
mod tests {
    use super::{key_public, row_public_from_parts, KeyPublic, RowPublic};
    use crate::relation::{Error, Part};
    use dovetail_mldsa::hoisted::ExpandedVerifyingKey;
    use dovetail_mldsa::params::{D_DROPPED_BITS, Q, RING_DEGREE};
    use dovetail_mldsa::public;
    use dovetail_mldsa::ParameterSet;
    use std::sync::Arc;

    fn check_key_windows(set: ParameterSet, valid_key: &KeyPublic) {
        let name = set.name();
        let half_q = i32::try_from(Q / 2).unwrap();
        let max_shifted = i32::try_from(1023_u32 << D_DROPPED_BITS).unwrap();
        let mut a = valid_key.a().to_vec();
        let mut t1 = valid_key.t1_shifted().clone();

        // Exact endpoints of A and shifted t1 are accepted.
        a[0][0][0] = -half_q;
        a[0][0][1] = half_q;
        t1[0][0] = 0;
        t1[0][1] = max_shifted;
        assert!(KeyPublic::new(set, a.clone(), t1.clone()).is_ok());

        for bad_a in [-half_q - 1, half_q + 1] {
            let mut mutated = a.clone();
            mutated[0][0][0] = bad_a;
            assert_eq!(
                KeyPublic::new(set, mutated, t1.clone()),
                Err(Error::Window(Part::A)),
                "{name} bad_a={bad_a}"
            );
        }
        for bad_t1 in [-1, 1, 1024_i32 << D_DROPPED_BITS] {
            let mut mutated = t1.clone();
            mutated[0][0] = bad_t1;
            assert_eq!(
                KeyPublic::new(set, a.clone(), mutated),
                Err(Error::Window(Part::T1Shifted)),
                "{name} bad_t1={bad_t1}"
            );
        }

        let mut short_a = a.clone();
        short_a.pop();
        assert_eq!(
            KeyPublic::new(set, short_a, t1.clone()),
            Err(Error::Shape(Part::A))
        );
        let mut narrow_a = a.clone();
        narrow_a[0].pop();
        assert_eq!(
            KeyPublic::new(set, narrow_a, t1.clone()),
            Err(Error::Shape(Part::A))
        );
        let mut short_t1 = t1;
        short_t1.pop();
        assert_eq!(
            KeyPublic::new(set, a, short_t1),
            Err(Error::Shape(Part::T1Shifted))
        );
    }

    fn check_row_validation_against_native(set: ParameterSet, key: &Arc<KeyPublic>) {
        let p = set.params();
        let name = set.name();
        let high_mod = i32::try_from(p.high_bits_modulus()).unwrap();
        let seed = vec![0x5a_u8; p.c_tilde_bytes()];
        let native_c = *public::challenge(set, &seed).unwrap().coeffs();

        let mut w1 = vec![[0_i32; RING_DEGREE]; p.k()];
        w1[p.k() - 1][RING_DEGREE - 1] = high_mod - 1;
        let row = row_public_from_parts(key, &seed, w1.clone()).unwrap();
        assert_eq!(row.c, native_c, "{name}");
        assert_eq!(row.w1_prime, w1, "{name}");

        let mu = [0x3c_u8; 64];
        assert!(public::w1_challenge(set, &mu, &w1).is_ok(), "{name}");

        // Out-of-range high bits are refused by both statement and native.
        for bad_high in [-1, high_mod] {
            let mut bad_w1 = w1.clone();
            bad_w1[0][0] = bad_high;
            assert_eq!(
                RowPublic::validate_values(set, &native_c, &bad_w1),
                Err(Error::Window(Part::W1Prime)),
                "{name} bad_high={bad_high}"
            );
            assert!(public::w1_challenge(set, &mu, &bad_w1).is_err());
        }
        let mut short_w1 = w1.clone();
        short_w1.pop();
        assert_eq!(
            RowPublic::validate_values(set, &native_c, &short_w1),
            Err(Error::Shape(Part::W1Prime))
        );
        assert!(public::w1_challenge(set, &mu, &short_w1).is_err());

        // Wrong challenge weight or magnitude is refused.
        let mut low_weight_c = native_c;
        let nonzero_pos = low_weight_c.iter().position(|&x| x != 0).unwrap();
        low_weight_c[nonzero_pos] = 0;
        assert_eq!(
            RowPublic::validate_values(set, &low_weight_c, &w1),
            Err(Error::Window(Part::C))
        );
        let mut high_weight_c = native_c;
        let zero_pos = high_weight_c.iter().position(|&x| x == 0).unwrap();
        high_weight_c[zero_pos] = 1;
        assert_eq!(
            RowPublic::validate_values(set, &high_weight_c, &w1),
            Err(Error::Window(Part::C))
        );
        let mut wide_c = native_c;
        wide_c[nonzero_pos] = 2;
        assert_eq!(
            RowPublic::validate_values(set, &wide_c, &w1),
            Err(Error::Window(Part::C))
        );
    }

    /// Ties `key_public`, `KeyPublic::new`, `row_public_from_parts`, and
    /// `RowPublic::validate_values` to `dovetail-mldsa`'s
    /// `ExpandedVerifyingKey`, `public::shifted_t1`, `public::challenge`, and
    /// `public::w1_challenge` across ML-DSA-44, 65, and 87.
    ///
    /// Runs only with feature `prover` enabled (`mod rows` is gated by
    /// `#[cfg(feature = "prover")]`).
    ///
    /// Not covered: independent recomputation of `ExpandA` beyond
    /// `ExpandedVerifyingKey::coefficient_matrix` (which `key_public` copies),
    /// native self-consistency (`public::w1_challenge` output length vs
    /// `Params::c_tilde_bytes`), signature verification, and `SampleInBall`
    /// draw caps.
    #[test]
    fn key_public_and_row_validation_agree_with_native_across_all_sets() {
        for set in ParameterSet::ALL {
            let p = set.params();
            let name = set.name();
            for byte in [0x00_u8, 0xff_u8, 0xa5_u8] {
                let pk = vec![byte; p.public_key_bytes()];
                let evk = ExpandedVerifyingKey::new(set, &pk).unwrap();
                let kp = key_public(&evk);
                assert_eq!(kp.parameter_set(), set, "{name}");
                assert_eq!(kp.tr(), Some(evk.tr()), "{name}");

                let native_a = evk.coefficient_matrix();
                assert_eq!(kp.a().len(), native_a.len(), "{name}");
                for (row, native_row) in kp.a().iter().zip(&native_a) {
                    assert_eq!(row.len(), native_row.len(), "{name}");
                    for (poly, native_poly) in row.iter().zip(native_row) {
                        assert_eq!(poly, native_poly.coeffs(), "{name}");
                    }
                }

                let native_t1 = public::shifted_t1(set, &pk).unwrap();
                assert_eq!(kp.t1_shifted().len(), native_t1.polys().len());
                for (poly, native_poly) in kp.t1_shifted().iter().zip(native_t1.polys()) {
                    assert_eq!(poly, native_poly.coeffs(), "{name}");
                }

                if byte == 0xa5 {
                    check_key_windows(set, &kp);
                    check_row_validation_against_native(set, &Arc::new(kp));
                }
            }
        }
    }
}
