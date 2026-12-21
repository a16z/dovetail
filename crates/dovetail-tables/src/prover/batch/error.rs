use super::{Column, PublicError};

/// Rejected batch construction or sampler attachment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchError {
    /// Unsupported record count, parameter set or module shape.
    Shape,
    /// Coefficient outside an accepted source window. A hint that is not a
    /// bit is reported on the hint step, and a coefficient of the approximate
    /// commitment outside `[0, q)` on the shifted low part.
    Window(Column),
    /// More than omega hint bits in a row.
    HintWeight,
    /// The high part of a coefficient's hint tuple is not the recovered high
    /// part of the public row.
    HighPart,
    /// Invalid public row.
    Public(PublicError),
    /// Sampler tables of another profile or shape, or whose A challenge cells
    /// do not encode this batch's private challenge as `c + 1`.
    Sampler,
}
impl core::fmt::Display for BatchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Shape => f.write_str("batch source shape mismatch"),
            Self::Window(column) => write!(f, "{} outside its source window", column.name()),
            Self::HintWeight => f.write_str("hint weight exceeds omega"),
            Self::HighPart => f.write_str("hint tuple disagrees with the recovered high part"),
            Self::Public(e) => e.fmt(f),
            Self::Sampler => f.write_str("sampler tables disagree with the batch"),
        }
    }
}
impl std::error::Error for BatchError {}
