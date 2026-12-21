mod tests {
    use crate::Error;
    use akita_error::AkitaError;
    use dovetail_proof::diagnostics::{self, Component, FailureCapture, FailureContext, Phase};
    use dovetail_prover::diagnostics::{invalid, Step};
    use std::error::Error as _;

    /// A failed research proof, retaining its original component/native error chain.
    /// This is diagnostic data and conveys no proof or verifier authority.
    #[derive(Debug)]
    struct ResearchProveError {
        classification: Error,
        context: Option<Box<FailureContext>>,
    }

    impl ResearchProveError {
        /// Retained classification used by the diagnostic-chain regression.
        #[must_use]
        const fn classification(&self) -> Error {
            self.classification
        }

        #[must_use]
        fn context(&self) -> Option<&FailureContext> {
            self.context.as_deref()
        }
    }

    impl std::fmt::Display for ResearchProveError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "research proving failed: {}", self.classification)
        }
    }

    impl std::error::Error for ResearchProveError {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            match &self.context {
                Some(context) => Some(context.as_ref()),
                None => Some(&self.classification),
            }
        }
    }

    #[test]
    fn compatibility_classification_retains_native_error_and_call_chain() {
        let capture = FailureCapture::begin();
        let native = AkitaError::InvalidSize {
            expected: 8,
            actual: 7,
        };
        let returned = diagnostics::at(
            Phase::Commitment,
            Component::Native,
            "CpuBackend::commit (binary)",
        )(native.clone());
        let classification = invalid(Step::HashSourcePreparation)(returned);
        assert_eq!(classification, Error::InvalidProof);
        let error = ResearchProveError {
            classification,
            context: capture.finish(),
        };
        assert_eq!(error.classification(), Error::InvalidProof);
        let context = error.context().unwrap();
        assert_eq!(context.phase(), Phase::Preparation);
        assert_eq!(context.component(), Component::Input);
        assert_eq!(context.operation(), "hash source preparation");
        let native_context = context
            .source()
            .unwrap()
            .downcast_ref::<FailureContext>()
            .unwrap();
        assert_eq!(native_context.operation(), "CpuBackend::commit (binary)");
        assert_eq!(
            native_context.error().downcast_ref::<AkitaError>(),
            Some(&native)
        );
        assert_eq!(
            native_context
                .source()
                .unwrap()
                .downcast_ref::<AkitaError>(),
            Some(&native)
        );
    }
}
