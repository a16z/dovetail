use dovetail_types::Error;

/// Stable command failure categories. Failures never carry success fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CliError {
    Usage,
    Encoding,
    /// The proof carries another format identifier than this verifier's.
    FormatIdentifier,
    UnsupportedProfile,
    InvalidInput,
    InvalidProof,
    OpeningUnavailable,
    Io,
    Resource,
    Receipt,
    SummaryLimit,
    /// Research failures retain the compatibility category and typed cause chain.
    ResearchFailure {
        classification: Box<Self>,
        chain: Vec<String>,
    },
}

impl CliError {
    /// Exit zero is reserved for completed command success.
    #[must_use]
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::ResearchFailure { classification, .. } => classification.exit_code(),
            Self::Usage | Self::Encoding | Self::FormatIdentifier => 2,
            Self::UnsupportedProfile | Self::OpeningUnavailable => 3,
            Self::InvalidInput | Self::InvalidProof => 4,
            Self::Io | Self::Resource | Self::Receipt | Self::SummaryLimit => 5,
        }
    }

    /// Stable name for the single stderr failure object.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::ResearchFailure { classification, .. } => classification.name(),
            Self::Usage => "Usage",
            Self::Encoding => "Encoding",
            Self::FormatIdentifier => "FormatIdentifier",
            Self::UnsupportedProfile => "UnsupportedProfile",
            Self::InvalidInput => "InvalidInput",
            Self::InvalidProof => "InvalidProof",
            Self::OpeningUnavailable => "OpeningUnavailable",
            Self::Io => "Io",
            Self::Resource => "Resource",
            Self::Receipt => "Receipt",
            Self::SummaryLimit => "SummaryLimit",
        }
    }

    /// Write one bounded failure object, preserving the command schema.
    pub fn write_json(&self, mut writer: impl std::io::Write) -> Result<(), Self> {
        #[derive(serde::Serialize)]
        struct Failure<'a> {
            error: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            error_chain: Option<&'a [String]>,
        }
        let error_chain = match self {
            Self::ResearchFailure { chain, .. } => Some(chain.as_slice()),
            _ => None,
        };
        crate::report::write_json(
            &Failure {
                error: self.name(),
                error_chain,
            },
            &mut writer,
        )?;
        writeln!(writer).map_err(|_| Self::Io)
    }

    /// The failure of a command that this build does not hold. The category
    /// is `Usage`, with its exit code, and the chain names the command and
    /// the Cargo features that a build needs for it.
    #[must_use]
    pub fn missing_features(command: &str, features: &str) -> Self {
        Self::ResearchFailure {
            classification: Box::new(Self::Usage),
            chain: vec![
                Self::Usage.name().to_owned(),
                format!(
                    "{command} is not in this build: rebuild with the Cargo features {features}"
                ),
            ],
        }
    }

    /// Run one aggregate prover or verifier operation. A failure keeps its
    /// category and exit code and carries its cause: the aggregate's own
    /// error, then every boundary that recorded a failure on this thread.
    pub(crate) fn aggregate<T>(operation: impl FnOnce() -> Result<T, Error>) -> Result<T, Self> {
        // Begin and finish on the execution thread, including inside a Rayon pool.
        let capture = dovetail_proof::diagnostics::FailureCapture::begin();
        let result = operation();
        let context = capture.finish();
        result.map_err(|classification| {
            let cause = context
                .as_deref()
                .map(|context| context as &(dyn std::error::Error + 'static));
            Self::research_chain(classification, cause)
        })
    }

    /// The chain starts with the aggregate's error, which is finer than the
    /// category, and follows the recorded boundaries down to the first error.
    /// Without a recorded boundary it says so beside the error's own text.
    fn research_chain(
        classification: Error,
        mut cause: Option<&(dyn std::error::Error + 'static)>,
    ) -> Self {
        use std::fmt::Write as _;

        // Bound formatting itself, including nested Debug representations.
        struct Message(String);
        impl std::fmt::Write for Message {
            fn write_str(&mut self, text: &str) -> std::fmt::Result {
                if self.0.len() + text.len() > 4096 {
                    return Err(std::fmt::Error);
                }
                self.0.push_str(text);
                Ok(())
            }
        }
        let mut chain = vec![format!("{classification:?}")];
        if cause.is_none() {
            chain.push(format!(
                "{classification}; no boundary recorded a cause on this thread"
            ));
        }
        while let Some(source) = cause {
            if chain.len() == 32 {
                chain.push("error chain exceeds diagnostic limit".to_owned());
                break;
            }
            let mut message = Message(String::new());
            let formatted = if let Some(context) =
                source.downcast_ref::<dovetail_proof::diagnostics::FailureContext>()
            {
                write!(
                    message,
                    "{:?}/{:?} at {}: {:?}",
                    context.phase(),
                    context.component(),
                    context.operation(),
                    context.error(),
                )
            } else {
                write!(message, "{source:?}")
            };
            if formatted.is_err() {
                message.0.push_str(" [diagnostic limit]");
            }
            chain.push(message.0);
            cause = source.source();
        }
        Self::ResearchFailure {
            classification: Box::new(Self::proof(classification)),
            chain,
        }
    }

    pub(crate) const fn public(error: Error) -> Self {
        match error {
            Error::RecordCount | Error::ParameterSet => Self::UnsupportedProfile,
            Error::PublicKeyLength | Error::StatementMismatch => Self::InvalidInput,
            Error::MessageLength
            | Error::TotalMessageLength
            | Error::StatementLength
            | Error::ProofLength
            | Error::LengthOverflow => Self::Resource,
            _ => Self::Encoding,
        }
    }

    /// The category of an error of the aggregate prover or verifier. Only
    /// the working commands and the unit tests call it.
    pub(crate) fn proof(error: Error) -> Self {
        match error {
            Error::OpeningUnavailable
            | Error::ManifestUnavailable
            | Error::CommitmentUnavailable
            | Error::ScheduleUnavailable
            | Error::ReductionUnavailable => Self::OpeningUnavailable,
            Error::RecordCount | Error::ParameterSet => Self::UnsupportedProfile,
            Error::ProofLength | Error::LengthOverflow => Self::Resource,
            Error::Magic => Self::FormatIdentifier,
            Error::Truncated
            | Error::TrailingBytes
            | Error::FormatVersion
            | Error::TranscriptVersion
            | Error::Mode
            | Error::Context
            | Error::Flags => Self::Encoding,
            _ => Self::InvalidProof,
        }
    }
}

impl core::fmt::Display for CliError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for CliError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_loader_message_reaches_stderr_with_exit_three() {
        use dovetail_proof::diagnostics::{map_error, Component, Phase};

        let message = "missing or off-rule artifacts; regenerate with 128 H columns";
        let error = CliError::aggregate(|| {
            Err::<(), _>(std::io::Error::other(message)).map_err(map_error(
                Phase::Preparation,
                Component::Setup,
                "setup artifact load",
                Error::ManifestUnavailable,
            ))
        })
        .unwrap_err();
        assert_eq!(error.name(), "OpeningUnavailable");
        assert_eq!(error.exit_code(), 3);
        let mut stderr = Vec::new();
        error.write_json(&mut stderr).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&stderr).unwrap();
        assert_eq!(value["error"], "OpeningUnavailable");
        assert!(value["error_chain"][1].as_str().unwrap().contains(message));
        assert!(value.get("verified").is_none());
        assert_eq!(CliError::aggregate(|| Ok::<_, Error>(42)), Ok(42));
    }

    fn failure_object(error: &CliError) -> serde_json::Value {
        let mut stderr = Vec::new();
        error.write_json(&mut stderr).unwrap();
        serde_json::from_slice(&stderr).unwrap()
    }

    #[test]
    fn aggregate_failure_reports_its_cause_beside_the_unchanged_category() {
        use dovetail_proof::diagnostics::{map_error, Component, Phase};

        // A library error inside the prover, erased twice on its way out,
        // the second time to the one word: the category and exit code stay,
        // and the chain names both boundaries and the first error.
        let message = "commitment of 7 rows, expected 8";
        let error = CliError::aggregate(|| {
            Err::<(), _>(std::io::Error::other(message))
                .map_err(map_error(
                    Phase::Commitment,
                    Component::Native,
                    "binary commitment",
                    Error::Descriptor,
                ))
                .map_err(map_error(
                    Phase::Enrollment,
                    Component::Session,
                    "live adapter native boundary",
                    Error::InvalidProof,
                ))
        })
        .unwrap_err();
        assert_eq!(error.name(), "InvalidProof");
        assert_eq!(error.exit_code(), 4);
        let value = failure_object(&error);
        assert_eq!(value["error"], "InvalidProof");
        let chain: Vec<&str> = value["error_chain"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry.as_str().unwrap())
            .collect();
        assert_eq!(chain[0], "InvalidProof");
        assert_eq!(
            chain[1],
            "Enrollment/Session at live adapter native boundary: Descriptor"
        );
        assert!(chain[2].starts_with("Commitment/Native at binary commitment: "));
        assert!(chain[2].contains(message));
        assert!(value.get("proof_count").is_none());

        // The aggregate's error is finer than the category.
        let error = CliError::aggregate(|| Err::<(), _>(Error::Order)).unwrap_err();
        let value = failure_object(&error);
        assert_eq!(value["error"], "InvalidProof");
        assert_eq!(value["error_chain"][0], "Order");

        // A failure that no boundary recorded says so and keeps its category.
        for (classification, name, code) in [
            (Error::InvalidProof, "InvalidProof", 4),
            (Error::Magic, "FormatIdentifier", 2),
            (Error::RecordCount, "UnsupportedProfile", 3),
        ] {
            let error = CliError::aggregate(|| Err::<(), _>(classification)).unwrap_err();
            assert_eq!(error.name(), name);
            assert_eq!(error.exit_code(), code);
            let value = failure_object(&error);
            assert_eq!(value["error"], name);
            assert_eq!(value["error_chain"].as_array().unwrap().len(), 2);
            let cause = value["error_chain"][1].as_str().unwrap();
            assert!(cause.starts_with(&classification.to_string()));
            assert!(cause.ends_with("no boundary recorded a cause on this thread"));
        }
    }

    #[test]
    fn a_missing_feature_is_a_usage_failure_that_names_the_feature() {
        let error = CliError::missing_features("verify", "some-feature");
        assert_eq!(error.name(), "Usage");
        assert_eq!(error.exit_code(), 2);
        let mut stderr = Vec::new();
        error.write_json(&mut stderr).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&stderr).unwrap();
        assert_eq!(value["error"], "Usage");
        assert_eq!(value["error_chain"][0], "Usage");
        let cause = value["error_chain"][1].as_str().unwrap();
        assert!(cause.contains("verify") && cause.contains("some-feature"));
    }

    #[test]
    fn another_format_identifier_is_not_reported_as_a_truncation() {
        assert_eq!(CliError::proof(Error::Magic), CliError::FormatIdentifier);
        assert_eq!(CliError::FormatIdentifier.name(), "FormatIdentifier");
        assert_eq!(CliError::FormatIdentifier.exit_code(), 2);
        for error in [Error::Truncated, Error::TrailingBytes, Error::FormatVersion] {
            assert_eq!(CliError::proof(error), CliError::Encoding);
        }
    }

    #[test]
    fn unavailable_components_cannot_be_reclassified_as_success() {
        for error in [
            Error::OpeningUnavailable,
            Error::ManifestUnavailable,
            Error::CommitmentUnavailable,
            Error::ScheduleUnavailable,
            Error::ReductionUnavailable,
        ] {
            assert_eq!(CliError::proof(error), CliError::OpeningUnavailable);
        }
    }
}
