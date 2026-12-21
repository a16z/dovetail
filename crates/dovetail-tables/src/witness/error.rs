/// Table or relation identified by a typed construction/checking failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Centered response.
    Z,
    /// Approximate commitment.
    WApprox,
    /// Hint coefficients.
    Hints,
    /// Modulus quotient coefficients.
    V,
    /// Decompose low parts.
    R0,
    /// Decompose high parts.
    R1,
    /// Decompose edge selectors.
    E,
    /// Low-part sign selectors.
    S,
    /// `UseHint` wrap corrections.
    U,
    /// Standardized profile.
    ParameterSet,
    /// Agreement with native-verified public values.
    VerifiedPublicValues,
    /// Honest modulus quotient bound.
    ModulusQuotient,
    /// Canonical public-key binding.
    Key,
    /// Collapsed integer-lift identity.
    IntegerLift,
    /// Decompose and `UseHint` equations.
    DecomposeUseHint,
    /// Total hint weight.
    HintWeight,
}

impl std::fmt::Display for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Z => "z",
            Self::WApprox => "w_approx",
            Self::Hints => "hints",
            Self::V => "v",
            Self::R0 => "r0",
            Self::R1 => "r1",
            Self::E => "e",
            Self::S => "s",
            Self::U => "u",
            Self::ParameterSet => "parameter_set",
            Self::VerifiedPublicValues => "verified_public_values",
            Self::ModulusQuotient => "modulus_quotient",
            Self::Key => "key",
            Self::IntegerLift => "integer_lift",
            Self::DecomposeUseHint => "decompose_use_hint",
            Self::HintWeight => "hint_weight",
        })
    }
}

/// Typed failures for row construction and checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Verifier-facing public statement validation failed.
    Statement(crate::relation::Error),
    /// A table has the wrong number of polynomials.
    Shape(Part),
    /// A coefficient is outside its specified window.
    Window(Part),
    /// A reconstruction or polynomial identity failed.
    Relation(Part),
    /// A prepared challenge exceeds its descriptor draw cap.
    SampleInBallCapacity,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Statement(e) => e.fmt(f),
            Self::Shape(name) => write!(f, "invalid {name} shape"),
            Self::Window(name) => write!(f, "{name} outside its window"),
            Self::Relation(name) => write!(f, "{name} relation failed"),
            Self::SampleInBallCapacity => f.write_str("challenge exceeds descriptor cap"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Statement(error) => Some(error),
            _ => None,
        }
    }
}

/// Crate result type.
pub type Result<T> = std::result::Result<T, Error>;

impl From<crate::relation::Error> for Error {
    fn from(error: crate::relation::Error) -> Self {
        Self::Statement(error)
    }
}
