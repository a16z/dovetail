//! Stable identities and dimension-checked evaluation claims.

/// The widest sampler read claim has 9 slot, 8 address and 16 record variables.
pub const MAX_VARIABLES: usize = 33;

/// Stable polynomial identity within a protocol-defined group namespace.
/// The caller must bind the namespace and group to its commitment manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PolynomialId {
    namespace: [u8; 16],
    group: u32,
    polynomial: u32,
}

/// Invalid identity or point dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimError {
    /// The polynomial namespace is unspecified (all zero bytes).
    EmptyNamespace,
    /// The point length differs from the declared dimension, or exceeds the format limit.
    Dimension,
}

impl std::fmt::Display for ClaimError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyNamespace => f.write_str("unspecified polynomial namespace"),
            Self::Dimension => f.write_str("invalid evaluation point dimension"),
        }
    }
}

impl std::error::Error for ClaimError {}

impl PolynomialId {
    /// Reject an unspecified namespace; group and polynomial slots are zero based.
    pub fn new(namespace: [u8; 16], group: u32, polynomial: u32) -> Result<Self, ClaimError> {
        if namespace == [0; 16] {
            return Err(ClaimError::EmptyNamespace);
        }
        Ok(Self {
            namespace,
            group,
            polynomial,
        })
    }
    #[must_use]
    pub fn namespace(&self) -> &[u8; 16] {
        &self.namespace
    }
    #[must_use]
    pub fn group(&self) -> u32 {
        self.group
    }
    #[must_use]
    pub fn polynomial(&self) -> u32 {
        self.polynomial
    }
}

/// An unverified claimed evaluation, in the caller's field and point convention.
/// Construction checks dimensions only; it is not a proof verification operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvaluationClaim<F> {
    polynomial: PolynomialId,
    point: Vec<F>,
    value: F,
}

impl<F> EvaluationClaim<F> {
    /// Check the point against the declared polynomial dimension before storing it.
    ///
    /// The caller must obtain `variables` from the commitment manifest or shape for
    /// `polynomial`, never from `point` itself. The resulting record is unauthenticated;
    /// construction does not verify the claimed evaluation or its commitment binding.
    pub fn new(
        polynomial: PolynomialId,
        variables: usize,
        point: Vec<F>,
        value: F,
    ) -> Result<Self, ClaimError> {
        if variables > MAX_VARIABLES || point.len() != variables {
            return Err(ClaimError::Dimension);
        }
        Ok(Self {
            polynomial,
            point,
            value,
        })
    }
    #[must_use]
    pub fn polynomial(&self) -> PolynomialId {
        self.polynomial
    }
    #[must_use]
    pub fn point(&self) -> &[F] {
        &self.point
    }
    #[must_use]
    pub fn value(&self) -> &F {
        &self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dimensions_and_identity() {
        assert_eq!(
            PolynomialId::new([0; 16], 0, 0),
            Err(ClaimError::EmptyNamespace)
        );
        let id = PolynomialId::new(*b"dovetail/test/v1", 2, 3).unwrap();
        assert_eq!(
            (id.namespace(), id.group(), id.polynomial()),
            (b"dovetail/test/v1", 2, 3)
        );
        let c = EvaluationClaim::new(id, 2, vec![0, 1], 7).unwrap();
        assert_eq!(
            (c.polynomial(), c.point(), c.value()),
            (id, &[0, 1][..], &7)
        );
        assert!(EvaluationClaim::new(id, 1, vec![0, 1], 7).is_err());
        assert!(EvaluationClaim::new(id, 33, vec![0; 33], 7).is_ok());
        assert!(EvaluationClaim::new(id, 34, vec![0; 34], 7).is_err());
        assert!(EvaluationClaim::new(id, 0, Vec::<u64>::new(), 7).is_ok());
    }
}
