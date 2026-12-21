#[test]
fn workspace_revision_matches_every_akita_pin_and_lock_source() {
    use crate::mldsa::admission::BACKEND_REVISION as WORKSPACE_BACKEND_REVISION;

    let manifest = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.toml"));
    let mut pins = 0;
    for line in manifest.lines().filter(|line| line.starts_with("akita-")) {
        assert!(line.contains(&format!("rev = \"{WORKSPACE_BACKEND_REVISION}\"")));
        pins += 1;
    }
    assert!(pins > 0);
    let prover_manifest = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../dovetail-proof-prover/Cargo.toml"
    ));
    assert!(manifest
        .lines()
        .any(|line| line.starts_with("akita-prover = ")));
    assert!(prover_manifest
        .lines()
        .any(|line| line.starts_with("akita-prover = ") && line.contains("workspace = true")));
    let expected_source = format!(
        "git+https://github.com/LayerZero-Labs/akita?rev={WORKSPACE_BACKEND_REVISION}\
         #{WORKSPACE_BACKEND_REVISION}"
    );
    let lock = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock"));
    let mut packages = 0;
    for package in lock.split("[[package]]").skip(1) {
        if package
            .lines()
            .find(|line| line.starts_with("name = "))
            .is_some_and(|line| line.starts_with("name = \"akita-"))
        {
            let source = package
                .lines()
                .find(|line| line.starts_with("source = "))
                .unwrap();
            assert_eq!(source, format!("source = {expected_source:?}"));
            packages += 1;
        }
    }
    assert!(packages > 0);
}
