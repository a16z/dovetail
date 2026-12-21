/// Exercise the same offsets on either side of envelope binding. The
/// internal mutation is installed inside the worker pool so the verifier
/// snapshots it on the thread that starts the pass.
#[test]
#[ignore = "full distinct-key proof and refusal grid for the box gate"]
fn key_pass_public_and_post_binding_refusals() {
    use super::reference_tests::on_pool;
    use super::{with_native_mutations, NativeVerifyMutations, RecordKeys};
    use crate::mldsa44::verify;
    use crate::params::MlDsa44;
    use crate::protocol::verifier::last_fail_stage;
    use crate::statement::{PublicRecordFor, StatementFor};
    use crate::Error;
    use dovetail_tables::profile::LaneProfile;
    use std::path::PathBuf;

    let pins = PathBuf::from(std::env::var_os("DOVETAIL_FUSED_PIN_DIR").expect("pin directory"));
    for records in [256, 1024] {
        let dir = pins.join(records.to_string());
        let public = std::fs::read(dir.join("public.bin")).unwrap();
        let proof = std::fs::read(dir.join("proof.bin")).unwrap();
        let statement = StatementFor::<MlDsa44>::decode(&public).unwrap();
        let key_slices: Vec<_> = statement
            .records()
            .iter()
            .map(|row| row.public_key().as_slice())
            .collect();
        let lane = LaneProfile::new(super::PARAMETER_SET, records).unwrap();
        let keys = RecordKeys::for_verifier(lane, &key_slices).unwrap();
        assert!(keys.records().iter().copied().eq(0..records));

        for workers in [1, 14] {
            on_pool(workers, || {
                assert_eq!(rayon::current_num_threads(), workers);
                let honest = verify(&statement, &proof).expect("honest control");
                assert_eq!(honest.records(), records);
                assert_eq!(last_fail_stage(), "");
                eprintln!("key-pass {records} {workers} honest accepted");
                for key in [0, 15, 16, records - 1] {
                    for byte in [0, 32, 191, 1311] {
                        let label = format!("key-pass {records} {workers} {key} {byte}");
                        let mut rows = statement.records().to_vec();
                        let mut pk = *rows[key].public_key();
                        pk[byte] ^= 1;
                        let message = statement.records()[key].message();
                        rows[key] = PublicRecordFor::<MlDsa44>::new(&pk, message).unwrap();
                        let changed = StatementFor::<MlDsa44>::new(rows).unwrap();
                        let error = verify(&changed, &proof).unwrap_err();
                        assert_eq!(error, Error::StatementMismatch, "{label}");
                        assert_eq!(last_fail_stage(), "envelope_bind", "{label}");
                        eprintln!("{label} public {error:?} {}", last_fail_stage());

                        let mutation = NativeVerifyMutations {
                            corrupt_verifier_key: Some((key, byte)),
                            ..NativeVerifyMutations::default()
                        };
                        with_native_mutations(mutation, || {
                            let error = verify(&statement, &proof).unwrap_err();
                            assert_eq!(error, Error::InvalidProof, "{label}");
                            assert_eq!(last_fail_stage(), "verify_native_terminal", "{label}");
                            eprintln!("{label} internal {error:?} {}", last_fail_stage());
                        });
                    }
                }
                verify(&statement, &proof).expect("honest after mutation reset");
                assert_eq!(last_fail_stage(), "");
            });
        }
    }
}
