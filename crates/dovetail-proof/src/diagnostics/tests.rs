use super::*;
use akita_error::AkitaError;

#[test]
fn nested_captures_keep_typed_causes_and_restore_the_outer_failure() {
    let outer = FailureCapture::begin();
    let original = AkitaError::InvalidSize {
        expected: 8,
        actual: 7,
    };
    let returned = at(Phase::Commitment, Component::Native, "import")(original.clone());
    assert_eq!(returned, original);
    let inner = FailureCapture::begin();
    record(
        Phase::HashPrefix,
        Component::Hash,
        "reduce",
        AkitaError::InvalidProof,
    );
    assert_eq!(inner.finish().unwrap().operation(), "reduce");
    record(
        Phase::Commitment,
        Component::Session,
        "commit source",
        AkitaError::InvalidProof,
    );
    let context = outer.finish().unwrap();
    assert_eq!(context.phase(), Phase::Commitment);
    assert_eq!(context.component(), Component::Session);
    let import = context
        .source()
        .unwrap()
        .downcast_ref::<FailureContext>()
        .unwrap();
    assert_eq!(import.operation(), "import");
    assert_eq!(import.error().downcast_ref::<AkitaError>(), Some(&original));
    assert_eq!(
        import.source().unwrap().downcast_ref::<AkitaError>(),
        Some(&original)
    );
    assert!(FailureCapture::begin().finish().is_none());
}

#[test]
fn unwind_restores_capture_and_other_threads_do_not_contaminate_it() {
    let outer = FailureCapture::begin();
    let result = std::panic::catch_unwind(|| {
        let _inner = FailureCapture::begin();
        record(
            Phase::Commitment,
            Component::Native,
            "abandoned opening",
            AkitaError::InvalidProof,
        );
        panic!("unwind diagnostic capture");
    });
    assert!(result.is_err());
    std::thread::spawn(|| {
        record(
            Phase::Preparation,
            Component::Setup,
            "other thread",
            AkitaError::InvalidProof,
        );
        assert!(FailureCapture::begin().finish().is_none());
    })
    .join()
    .unwrap();
    assert!(outer.finish().is_none());
}

#[test]
fn uncaptured_errors_retain_their_exact_variant_and_payload() {
    let error = AkitaError::InvalidSetup("prefix registry".into());
    let returned = at(Phase::Preparation, Component::Native, "setup")(error.clone());
    assert_eq!(returned, error);
    assert!(FailureCapture::begin().finish().is_none());
}
