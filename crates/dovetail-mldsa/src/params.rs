//! ML-DSA parameter sets (FIPS 204).
//!
//! Values are transcribed from FIPS 204 and cross-checked in tests
//! against the encoding-size identities they must satisfy.

/// ML-DSA modulus, shared by all parameter sets.
pub const Q: u32 = 8_380_417;

/// Ring degree of `Z_q[X] / (X^256 + 1)`.
pub const RING_DEGREE: usize = 256;

/// Dropped bits `d` in the public-key rounding of `t` into `t1`.
pub const D_DROPPED_BITS: u32 = 13;

/// The three standardized ML-DSA parameter sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ParameterSet {
    /// ML-DSA-44 (NIST category 2).
    MlDsa44,
    /// ML-DSA-65 (NIST category 3).
    MlDsa65,
    /// ML-DSA-87 (NIST category 5).
    MlDsa87,
}

impl ParameterSet {
    /// `SampleInBall` SHAKE256 block capacity at the Dovetail maximum batch size.
    #[must_use]
    pub const fn challenge_blocks(self) -> usize {
        match self {
            Self::MlDsa44 => 1,
            Self::MlDsa65 | Self::MlDsa87 => 2,
        }
    }

    /// All parameter sets, in ascending security order.
    pub const ALL: [ParameterSet; 3] = [
        ParameterSet::MlDsa44,
        ParameterSet::MlDsa65,
        ParameterSet::MlDsa87,
    ];

    /// FIPS 204 name of the parameter set.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            ParameterSet::MlDsa44 => "ML-DSA-44",
            ParameterSet::MlDsa65 => "ML-DSA-65",
            ParameterSet::MlDsa87 => "ML-DSA-87",
        }
    }

    /// Constants for the parameter set.
    #[must_use]
    pub const fn params(self) -> &'static Params {
        match self {
            ParameterSet::MlDsa44 => &ML_DSA_44,
            ParameterSet::MlDsa65 => &ML_DSA_65,
            ParameterSet::MlDsa87 => &ML_DSA_87,
        }
    }
}

/// Constants for one ML-DSA parameter set.
#[derive(Debug, PartialEq, Eq)]
pub struct Params {
    set: ParameterSet,
    /// Rows of the public matrix `A`.
    pub(crate) k: usize,
    /// Columns of the public matrix `A`.
    pub(crate) l: usize,
    /// Secret-key coefficient bound.
    pub(crate) eta: u32,
    /// Hamming weight of the sampled challenge `c`.
    pub(crate) tau: u32,
    /// `tau * eta`, the response perturbation bound.
    pub(crate) beta: u32,
    /// Masking range for `z` coefficients.
    pub(crate) gamma1: u32,
    /// Low-order rounding range.
    pub(crate) gamma2: u32,
    /// Maximum total hint weight.
    pub(crate) omega: u32,
    /// Byte length of the challenge seed `c_tilde`.
    pub(crate) c_tilde_bytes: usize,
    /// Canonical public-key byte length.
    pub(crate) public_key_bytes: usize,
    /// Canonical signature byte length.
    pub(crate) signature_bytes: usize,
    /// Byte length of `w1Encode(w1)` for the full vector.
    pub(crate) w1_encode_bytes: usize,
    /// NIST security category.
    pub(crate) nist_category: u8,
}

/// ML-DSA-44 constants.
pub(crate) const ML_DSA_44: Params = Params {
    set: ParameterSet::MlDsa44,
    k: 4,
    l: 4,
    eta: 2,
    tau: 39,
    beta: 78,
    gamma1: 1 << 17,
    gamma2: (Q - 1) / 88,
    omega: 80,
    c_tilde_bytes: 32,
    public_key_bytes: 1312,
    signature_bytes: 2420,
    w1_encode_bytes: 768,
    nist_category: 2,
};

/// ML-DSA-65 constants.
pub(crate) const ML_DSA_65: Params = Params {
    set: ParameterSet::MlDsa65,
    k: 6,
    l: 5,
    eta: 4,
    tau: 49,
    beta: 196,
    gamma1: 1 << 19,
    gamma2: (Q - 1) / 32,
    omega: 55,
    c_tilde_bytes: 48,
    public_key_bytes: 1952,
    signature_bytes: 3309,
    w1_encode_bytes: 768,
    nist_category: 3,
};

/// ML-DSA-87 constants.
pub(crate) const ML_DSA_87: Params = Params {
    set: ParameterSet::MlDsa87,
    k: 8,
    l: 7,
    eta: 2,
    tau: 60,
    beta: 120,
    gamma1: 1 << 19,
    gamma2: (Q - 1) / 32,
    omega: 75,
    c_tilde_bytes: 64,
    public_key_bytes: 2592,
    signature_bytes: 4627,
    w1_encode_bytes: 1024,
    nist_category: 5,
};

impl Params {
    /// Standardized profile owning these immutable parameters.
    #[must_use]
    pub const fn parameter_set(&self) -> ParameterSet {
        self.set
    }

    /// Read the standardized `k` parameter.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }
    /// Read the standardized `l` parameter.
    #[must_use]
    pub const fn l(&self) -> usize {
        self.l
    }
    /// Read the standardized `eta` parameter.
    #[must_use]
    pub const fn eta(&self) -> u32 {
        self.eta
    }
    /// Read the standardized `tau` parameter.
    #[must_use]
    pub const fn tau(&self) -> u32 {
        self.tau
    }
    /// Read the standardized `beta` parameter.
    #[must_use]
    pub const fn beta(&self) -> u32 {
        self.beta
    }
    /// Read the standardized `gamma1` parameter.
    #[must_use]
    pub const fn gamma1(&self) -> u32 {
        self.gamma1
    }
    /// Read the standardized `gamma2` parameter.
    #[must_use]
    pub const fn gamma2(&self) -> u32 {
        self.gamma2
    }
    /// Read the standardized `omega` parameter.
    #[must_use]
    pub const fn omega(&self) -> u32 {
        self.omega
    }
    /// Read the standardized `c_tilde_bytes` parameter.
    #[must_use]
    pub const fn c_tilde_bytes(&self) -> usize {
        self.c_tilde_bytes
    }
    /// Read the standardized `public_key_bytes` parameter.
    #[must_use]
    pub const fn public_key_bytes(&self) -> usize {
        self.public_key_bytes
    }
    /// Read the standardized `signature_bytes` parameter.
    #[must_use]
    pub const fn signature_bytes(&self) -> usize {
        self.signature_bytes
    }
    /// Read the standardized `w1_encode_bytes` parameter.
    #[must_use]
    pub const fn w1_encode_bytes(&self) -> usize {
        self.w1_encode_bytes
    }
    /// Read the standardized `nist_category` parameter.
    #[must_use]
    pub const fn nist_category(&self) -> u8 {
        self.nist_category
    }

    /// Bits per coefficient in the `z` encoding: `1 + bitlen(gamma1 - 1)`.
    #[must_use]
    pub const fn z_bits(&self) -> u32 {
        1 + (self.gamma1 - 1).bit_width()
    }

    /// Number of canonical high-bit values, `(q-1)/(2 gamma2)`.
    #[must_use]
    pub const fn high_bits_modulus(&self) -> u32 {
        high_bits_modulus(self.gamma2)
    }

    /// Bits per coefficient in the `w1` encoding:
    /// `bitlen((q - 1) / (2 * gamma2) - 1)`.
    #[must_use]
    pub const fn w1_bits(&self) -> u32 {
        (self.high_bits_modulus() - 1).bit_width()
    }
}

pub(crate) const fn high_bits_modulus(gamma2: u32) -> u32 {
    (Q - 1) / (2 * gamma2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q_and_gamma2_divisibility() {
        assert_eq!((Q - 1) % 88, 0);
        assert_eq!((Q - 1) % 32, 0);
        // q = 2^23 - 2^13 + 1.
        assert_eq!(Q, (1 << 23) - (1 << 13) + 1);
    }

    #[test]
    fn beta_is_tau_times_eta() {
        for set in ParameterSet::ALL {
            let p = set.params();
            assert_eq!(p.beta, p.tau * p.eta, "{}", set.name());
        }
    }

    #[test]
    fn public_key_bytes_identity() {
        // pk = rho (32) + k * 32 * (bitlen(q - 1) - d) bytes of t1.
        let t1_bits = ((Q - 1).bit_width() - D_DROPPED_BITS) as usize;
        for set in ParameterSet::ALL {
            let p = set.params();
            assert_eq!(
                p.public_key_bytes,
                32 + p.k * RING_DEGREE * t1_bits / 8,
                "{}",
                set.name()
            );
        }
    }

    #[test]
    fn signature_bytes_identity() {
        // sig = c_tilde + l polys of z + (omega + k) hint bytes.
        for set in ParameterSet::ALL {
            let p = set.params();
            let z_bytes = p.l * RING_DEGREE * p.z_bits() as usize / 8;
            let hint_bytes = (p.omega as usize) + p.k;
            assert_eq!(
                p.signature_bytes,
                p.c_tilde_bytes + z_bytes + hint_bytes,
                "{}",
                set.name()
            );
        }
    }

    #[test]
    fn w1_encode_bytes_identity() {
        for set in ParameterSet::ALL {
            let p = set.params();
            assert_eq!(
                p.w1_encode_bytes,
                p.k * RING_DEGREE * p.w1_bits() as usize / 8,
                "{}",
                set.name()
            );
        }
    }

    #[test]
    fn fips_204_table_2_sizes() {
        let expected = [
            (ParameterSet::MlDsa44, 1312, 2420),
            (ParameterSet::MlDsa65, 1952, 3309),
            (ParameterSet::MlDsa87, 2592, 4627),
        ];
        assert_eq!(expected.len(), ParameterSet::ALL.len());
        for (set, public_key_bytes, signature_bytes) in expected {
            let p = set.params();
            assert_eq!(p.public_key_bytes(), public_key_bytes, "{}", set.name());
            assert_eq!(p.signature_bytes(), signature_bytes, "{}", set.name());
        }
    }
}
