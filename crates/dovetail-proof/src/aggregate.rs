/// Structural parsing, statement binding and unavailable protocol errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A fixed field or declared payload is incomplete.
    Truncated,
    /// Bytes remain after the complete declared frame.
    TrailingBytes,
    /// The format identifier is not the expected statement/envelope identifier.
    Magic,
    /// Unsupported outer encoding version.
    FormatVersion,
    /// Unsupported aggregate transcript version.
    TranscriptVersion,
    /// The parameter set differs from the one expected by the caller.
    ParameterSet,
    /// Only pure ML-DSA is supported; prehash mode is rejected.
    Mode,
    /// Only the empty context is supported.
    Context,
    /// Reserved header bits must be zero.
    Flags,
    /// A component field element is not canonically encoded.
    Encoding,
    /// A component reduction or native authentication equation failed.
    InvalidProof,
    /// The record count is invalid for this operation or lacks an installed layout.
    RecordCount,
    /// Public-key length differs from the length for the selected ML-DSA parameter set.
    PublicKeyLength,
    /// An individual message exceeds the fixed limit.
    MessageLength,
    /// Sum of message lengths exceeds the fixed limit.
    TotalMessageLength,
    /// Complete statement exceeds the fixed limit.
    StatementLength,
    /// Proof body or complete envelope exceeds its fixed limit.
    ProofLength,
    /// A length cannot be represented on this platform or overflows its sum.
    LengthOverflow,
    /// Envelope count or digest does not match the expected public statement.
    StatementMismatch,
    /// Admission of the adopted namespaces, component occurrences and PCS closure is absent.
    ManifestUnavailable,
    /// Commitment decoding and source-handle enrollment await the PCS interface.
    CommitmentUnavailable,
    /// The adopted staged hash/lookup challenge schedule is not implemented.
    ScheduleUnavailable,
    /// A required sealed component reduction is not implemented.
    ReductionUnavailable,
    /// A phase, physical session, run ordinal or exact binding differs.
    Order,
    /// The complete ordered obligation records differ.
    Manifest,
    /// Expected or supplied obligation records exceed the fixed cap.
    ObligationCount,
    /// A descriptor coordinate or source identity is invalid.
    Descriptor,
    /// Diagnostic transcript events exceed the retained evidence allowance.
    TranscriptEventCount,
    /// The native transcript rejected an operation.
    Transcript,
    /// Grouped opening and complete composition are not implemented.
    OpeningUnavailable,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let message = match self {
            Self::Truncated => "truncated aggregate frame",
            Self::TrailingBytes => "trailing aggregate frame bytes",
            Self::Magic => "unsupported aggregate format identifier",
            Self::FormatVersion => "unsupported aggregate format version",
            Self::TranscriptVersion => "unsupported aggregate transcript version",
            Self::ParameterSet => "aggregate parameter set mismatch",
            Self::Mode => "aggregate requires pure ML-DSA",
            Self::Context => "aggregate requires empty context",
            Self::Flags => "reserved aggregate flags must be zero",
            Self::Encoding => "noncanonical aggregate component field element",
            Self::InvalidProof => "invalid aggregate component proof",
            Self::RecordCount => "aggregate record count is not supported",
            Self::PublicKeyLength => "invalid ML-DSA public key length",
            Self::MessageLength => "aggregate message exceeds its byte limit",
            Self::TotalMessageLength => "aggregate messages exceed their total byte limit",
            Self::StatementLength => "aggregate statement exceeds its byte limit",
            Self::ProofLength => "aggregate proof exceeds its byte limit",
            Self::LengthOverflow => "aggregate length arithmetic overflow",
            Self::StatementMismatch => "aggregate public statement mismatch",
            Self::ManifestUnavailable => "complete admitted aggregate manifest unavailable",
            Self::CommitmentUnavailable => "typed aggregate commitment enrollment unavailable",
            Self::ScheduleUnavailable => "aggregate challenge schedule unavailable",
            Self::ReductionUnavailable => "sealed aggregate component reduction unavailable",
            Self::Order => "aggregate phase, session, run or binding mismatch",
            Self::Manifest => "aggregate obligation manifest mismatch",
            Self::ObligationCount => "aggregate obligation record cap exceeded",
            Self::Descriptor => "invalid aggregate source descriptor or coordinate",
            Self::TranscriptEventCount => "aggregate transcript event cap exceeded",
            Self::Transcript => "aggregate transcript operation failed",
            Self::OpeningUnavailable => {
                "grouped binary opening and aggregate composition unavailable"
            }
        };
        f.write_str(message)
    }
}

impl std::error::Error for Error {}
