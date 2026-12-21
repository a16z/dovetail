//! One bounded signed-input preparation and one aggregate prover invocation.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use dovetail_prover::{stored_keys::StoredKeys, Prove};
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::input::MAX_SIGNED_INPUT_BYTES;
use super::key_file::KeyFile;
use crate::bundle::Bundle;
use crate::CliError;

pub use crate::options::ProveArgs;

/// Emitted only after complete proof serialization and atomic bundle publication.
/// A prover receipt makes no claim of independent verification.
///
/// ```compile_fail
/// use dovetail_cli::mldsa44::prove::ProveReport;
/// let report = ProveReport { proof_count: 1 };
/// ```
#[derive(Debug, Serialize)]
pub struct ProveReport {
    proof_count: usize,
    #[cfg(target_os = "linux")]
    #[serde(skip_serializing_if = "Option::is_none")]
    huge_pages: Option<serde_json::Value>,
    format: &'static str,
    research_notice: &'static str,
    production_admitted: bool,
    rayon_threads: usize,
    timer_id: &'static str,
    records: usize,
    parameter_set: &'static str,
    distinct_keys: usize,
    input_sha256: String,
    public_sha256: String,
    proof_sha256: String,
    proof_bytes: usize,
    cold_complete_seconds: f64,
    prove_timer_id: &'static str,
    prove_seconds: f64,
    setup_seconds: f64,
    loading_seconds: f64,
    /// With a key file, the number of key expansions that the prover made
    /// from key bytes all the same, because the entry at the key's place
    /// did not hold the key. Absent without a key file.
    #[serde(skip_serializing_if = "Option::is_none")]
    key_file_expansions: Option<usize>,
}

impl ProveReport {
    /// Encode a summary below 1 MiB, or return a typed summary-limit error.
    pub fn json(&self) -> Result<String, CliError> {
        crate::report::json(self)
    }

    /// Validate the summary size before writing any bytes.
    pub fn write_json(&self, writer: impl std::io::Write) -> Result<(), CliError> {
        crate::report::write_json(self, writer)
    }
}

/// Run the prover with optional Linux allocation diagnostics collected
/// after proving and before publication.
pub fn run_prove_with_receipt(
    args: &ProveArgs,
    #[cfg(target_os = "linux")] receipt: impl FnOnce() -> Result<Option<serde_json::Value>, CliError>,
) -> Result<ProveReport, CliError> {
    eprintln!("Dovetail {} aggregate prover", super::SELECTED_SET.name());
    Bundle::check_destination(&args.out)?;
    let setup_start = Instant::now();
    let pool = crate::thread_pool(args.threads)?;
    let setup_seconds = setup_start.elapsed().as_secs_f64();
    let loading_start = Instant::now();
    let bytes = crate::io::selected::read(
        super::SELECTED_SET,
        &args.input,
        MAX_SIGNED_INPUT_BYTES,
        crate::io::selected::Transport::Signed,
    )?;
    let loading_seconds = loading_start.elapsed().as_secs_f64();
    let complete_span = tracing::info_span!("dovetail.cold_complete").entered();
    let complete_start = Instant::now();
    // A key file is opened and mapped inside the timed proof. Its entries
    // are read by the workers that would expand the keys.
    let key_file = match args.key_file() {
        Some(path) => {
            let _open = tracing::info_span!("dovetail.key_file").entered();
            Some(KeyFile::open(path)?)
        }
        None => None,
    };
    let stored_keys = key_file.as_ref().map(KeyFile::bytes);
    // Hash proving uses Rayon even without the CLI parallel feature. Every
    // prover invocation must therefore run inside the explicitly sized pool.
    let dispatch = tracing::info_span!("dovetail.prove_dispatch").entered();
    let prove_span = tracing::info_span!("dovetail.prove");
    let (completed, rayon_threads) = pool.install(|| {
        // Enter on the executing worker so nested phases share its trace stack.
        let _prove = prove_span.enter();
        let actual = rayon::current_num_threads();
        if actual != args.threads {
            return Err(CliError::Resource);
        }
        #[cfg(feature = "trace")]
        let _execute = tracing::info_span!("dovetail.prove.execute").entered();
        prepare_and_prove(&bytes, args.records, stored_keys).map(|completed| (completed, actual))
    })?;
    let prove_seconds = complete_start.elapsed().as_secs_f64();
    drop(dispatch);
    // Keep the inclusive cold contract comparable with earlier receipts.
    // Projection hashes diagnostics; it does not replay cryptographic checks.
    let cold_complete_seconds = complete_start.elapsed().as_secs_f64();
    drop(complete_span);
    #[cfg(target_os = "linux")]
    let huge_pages = receipt()?;
    let _publication = tracing::info_span!("dovetail.publication").entered();
    // Hash the inputs while staging both binary files. Only the receipt
    // depends on these hashes, so it must be written last.
    let ((input_sha256, public_sha256), staged) = pool.install(|| {
        rayon::join(
            || {
                rayon::join(
                    || {
                        let _digest =
                            tracing::info_span!("dovetail.publication.input_digest").entered();
                        digest(&bytes)
                    },
                    || {
                        let _digest =
                            tracing::info_span!("dovetail.publication.public_digest").entered();
                        digest(completed.public)
                    },
                )
            },
            || stage(&args.out, &completed),
        )
    });
    let bundle = staged?;
    let report = ProveReport {
        proof_count: 1,
        #[cfg(target_os = "linux")]
        huge_pages,
        format: crate::PROOF_FORMAT,
        research_notice: super::verifier::DOVETAIL_NOTICE,
        production_admitted: false,
        rayon_threads,
        timer_id: "cold-complete-v1",
        records: args.records,
        parameter_set: super::SELECTED_SET.name(),
        distinct_keys: completed.distinct_keys,
        input_sha256,
        public_sha256,
        proof_sha256: digest(&completed.proof),
        proof_bytes: completed.proof.len(),
        cold_complete_seconds,
        prove_timer_id: "cold-proof-v1",
        prove_seconds,
        setup_seconds,
        loading_seconds,
        key_file_expansions: completed.key_file_expansions,
    };
    bundle.write_report(&report)?;
    bundle.publish()?;
    Ok(report)
}

/// Stage the proof and public statement. Sync each file before creating the
/// next. A failed write leaves an unpublished directory without a receipt.
fn stage(out: &Path, completed: &Completed<'_>) -> Result<Bundle, CliError> {
    let _files = tracing::info_span!("dovetail.publication.files").entered();
    let bundle = Bundle::reserve(out)?;
    bundle.write("proof.bin", &completed.proof)?;
    bundle.write("public.bin", completed.public)?;
    Ok(bundle)
}

struct Completed<'a> {
    distinct_keys: usize,
    proof: Vec<u8>,
    /// The encoding of the public statement, where it lies in the input.
    public: &'a [u8],
    key_file_expansions: Option<usize>,
}

fn digest(bytes: &[u8]) -> String {
    use std::fmt::Write;

    let mut result = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        write!(result, "{byte:02x}").expect("writing to a String cannot fail");
    }
    result
}

/// Prove the signed batch and publish the bundle only after the proof is complete.
pub fn run_prove(args: &ProveArgs) -> Result<ProveReport, CliError> {
    run_prove_with_receipt(
        args,
        #[cfg(target_os = "linux")]
        || Ok(None),
    )
}

#[cfg(test)]
mod tests {
    use super::{stage, Completed};
    use crate::CliError;

    /// Staging writes both files whole, writes no receipt and publishes
    /// nothing: a staged bundle without its receipt is refused.
    #[test]
    fn staged_files_are_whole_and_stay_unpublished_without_a_receipt() {
        let root = std::env::temp_dir().join(format!(
            "dovetail-stage-test-{}-{}",
            super::super::SELECTED_SET.name(),
            std::process::id()
        ));
        std::fs::create_dir(&root).unwrap();
        let out = root.join("out");
        // Filesystem test payloads only; no proof is constructed.
        let public = vec![2_u8; 70_000];
        let completed = Completed {
            proof: vec![1; 3],
            distinct_keys: 1,
            public: &public,
            key_file_expansions: None,
        };
        let bundle = stage(&out, &completed).unwrap();
        assert!(!out.exists());
        let entries: Vec<_> = std::fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        let [staging] = entries.as_slice() else {
            panic!("one staging directory, found {entries:?}");
        };
        for (name, bytes) in [
            ("proof.bin", completed.proof.as_slice()),
            ("public.bin", completed.public),
        ] {
            assert_eq!(std::fs::read(staging.join(name)).unwrap(), bytes);
        }
        assert_eq!(std::fs::read_dir(staging).unwrap().count(), 2);
        assert!(!staging.join("result.json").exists());
        assert_eq!(bundle.publish(), Err(CliError::Io));
        assert!(!out.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }
}

fn prepare_and_prove<'a>(
    bytes: &'a [u8],
    records: usize,
    key_file: Option<&[u8]>,
) -> Result<Completed<'a>, CliError> {
    let input = super::input::BorrowedSignedInput::decode(bytes)?;
    if input.statement().record_count() != records {
        return Err(CliError::InvalidInput);
    }
    let expanded = AtomicUsize::new(0);
    let stored = key_file
        .map(|file| StoredKeys::new(super::SELECTED_SET, file, &expanded))
        .transpose()
        .map_err(super::key_file::refusal)?;
    let result = CliError::aggregate(|| {
        super::Set::prove_with_stored_keys(input.statement(), &input.signatures(), stored)
    })?;
    Ok(Completed {
        public: input.public(),
        proof: result.proof,
        distinct_keys: result.distinct_keys,
        key_file_expansions: stored.map(|_| expanded.load(Ordering::Relaxed)),
    })
}

#[cfg(test)]
mod proof_vectors {
    //! Each row pins the record count, proof length in bytes and SHA-256 for a
    //! distinct-key input of the selected parameter set. Each proof must also
    //! verify against the statement decoded from that input.

    use super::prepare_and_prove;
    use sha2::{Digest, Sha256};

    use dovetail_mldsa::ParameterSet;
    const PINS: [(usize, usize, &str); 9] = match super::super::SELECTED_SET {
        ParameterSet::MlDsa44 => [
            (
                256,
                106_269,
                "198058b037a650dcd1cfdbd6f60243f037ccdd731604f1b2ca744bf9dc43c97b",
            ),
            (
                512,
                107_840,
                "330e954891e517a6e6318e0333a861e264874ac96170b331df47db1a41546d83",
            ),
            (
                1_024,
                108_085,
                "fbfcccecffbd52235e26f748f6f86c0d04f4886d313cbde528d3f4ce6b224e0f",
            ),
            (
                2_048,
                109_297,
                "1274d63d6c37d6e4a937eaa0917fe7cc7fc04e85d5b74d00753152ff18b24534",
            ),
            (
                4_096,
                110_402,
                "bdfb6851c08673f409cf64533c8119718482ba8939b88230f2b9e4548dca1d12",
            ),
            (
                8_192,
                111_629,
                "da40978bc0dcb6234b48cd79322649d1327cd056a8a81d96a2314f6fab44ea0f",
            ),
            (
                16_384,
                112_763,
                "b4e76718299f98ac7281370717c4fcb135e622deb9c2ea7c960f90b9ff20ded5",
            ),
            (
                32_768,
                113_566,
                "a96fa22da986da43eee9fcbb776753251d033a278ff9ae539bcdb616470248e0",
            ),
            (
                65_536,
                115_754,
                "bc5ba4af33353c02bba59d27a57a133d473fc22a85819c6a32dbebda19472bdc",
            ),
        ],
        ParameterSet::MlDsa65 => [
            (
                256,
                107_461,
                "07df205b492a04416800279cebebf9dd669e2ac77af45970534adf750a9ae81e",
            ),
            (
                512,
                109_035,
                "c431448afb4b019db7606c1729657481fcf28dac8ba6df589c689ac72692831e",
            ),
            (
                1_024,
                109_261,
                "f91934370865a567aed904ca95f3c245cb2ed5b2d50434f0b560f9bdea7fdfa1",
            ),
            (
                2_048,
                110_552,
                "fb4921c49a01a01f98a1d745b344032daf11e44a82c4f87b0c35b447944c60e8",
            ),
            (
                4_096,
                111_580,
                "e0f2c7da8e6226c4874230984d64d8d05278e32eb4f667091b53b517af589680",
            ),
            (
                8_192,
                112_563,
                "0579275bb845661f092f3e8b62ddf0cd3f36d0191476eb0cff719d5e285967af",
            ),
            (
                16_384,
                113_552,
                "aa30cf04663555dde0925bdb05f6b94e1dd902638164ddeb330718b10498eee0",
            ),
            (
                32_768,
                114_558,
                "16be23723bb484306c570e0eff7ff1ac2024f459ba3e2ee7ab33ad15e3052c8e",
            ),
            (
                65_536,
                116_508,
                "ff83a139a20d81a69f4e98de1980ddc98c46388fe8b3b3f2ba36dd7932910608",
            ),
        ],
        ParameterSet::MlDsa87 => [
            (
                256,
                108_176,
                "334b0c9fa65ee4edf3a515a11a6c3deb246471ecdc55f3782a705f30f5d94a5f",
            ),
            (
                512,
                109_724,
                "a6f4d29061d273ed2c76a2768c2c2fc92ac0b7fab0fd82be7c8b3cc3336a85a1",
            ),
            (
                1_024,
                109_586,
                "2340b5c7e2565b09d287ec16477dc3504111a2bacc347ae908468857340b9046",
            ),
            (
                2_048,
                111_177,
                "70280255844b019204902a8d6c2e1b9b3112006af45dfc09a4d91cdcce8187ad",
            ),
            (
                4_096,
                111_933,
                "14a2e7dd6be1b36388d212e042f44f61310c07b655c08c57ac156d79897b317f",
            ),
            (
                8_192,
                113_178,
                "e7c35150bd5ee48b336e990623f0d5a5f87fb44b8a79011dc0911a470251370b",
            ),
            (
                16_384,
                113_895,
                "1b21220e8a33ef46844fdedd6823b37ff11a578c3e39110faf2d9149ab47b798",
            ),
            (
                32_768,
                116_102,
                "36ee685001db48b765fb43986b1393018fc44f96d1a82f485a158a8c6e005858",
            ),
            (
                65_536,
                117_021,
                "73c3a2f72c324b1a5cf096e3256235871aefb4ec0b858d5488e09929c9c15804",
            ),
        ],
    };

    #[allow(
        clippy::format_collect,
        reason = "the digest is 32 bytes and is printed once"
    )]
    fn check_distinct_key_pin(records: usize) {
        let (_, expected_bytes, expected_sha256) = PINS
            .into_iter()
            .find(|(size, _, _)| *size == records)
            .expect("a pinned record count");
        let (input, _) = super::super::figures::generate(u32::try_from(records).unwrap()).unwrap();
        let bytes = input.encode();
        let completed = prepare_and_prove(&bytes, records, None)
            .unwrap_or_else(|err| panic!("prove {records} succeeds: {err:?}"));
        assert_eq!(completed.distinct_keys, records);
        let digest = Sha256::digest(&completed.proof);
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        eprintln!(
            "PROTOCOL_{records}_PIN bytes={} sha256={hex}",
            completed.proof.len()
        );
        let input = super::super::input::BorrowedSignedInput::decode(&bytes).expect("decode input");
        let report = super::super::verifier::verify_admitting(input.statement(), &completed.proof)
            .unwrap_or_else(|err| panic!("verify {records} accepts: {err:?}"));
        assert_eq!(report.records(), records);
        assert_eq!(
            completed.proof.len(),
            expected_bytes,
            "{records} protocol proof byte length drifted"
        );
        assert_eq!(
            hex, expected_sha256,
            "{records} protocol proof sha256 drifted"
        );
    }

    #[test]
    fn distinct_keys_256() {
        check_distinct_key_pin(256);
    }

    #[test]
    #[ignore = "full proof vector suite"]
    fn distinct_keys_512() {
        check_distinct_key_pin(512);
    }

    #[test]
    #[ignore = "full proof vector suite"]
    fn distinct_keys_1024() {
        check_distinct_key_pin(1_024);
    }

    #[test]
    #[ignore = "full proof vector suite"]
    fn distinct_keys_2048() {
        check_distinct_key_pin(2_048);
    }

    #[test]
    #[ignore = "full proof vector suite"]
    fn distinct_keys_4096() {
        check_distinct_key_pin(4_096);
    }

    #[test]
    #[ignore = "full proof vector suite"]
    fn distinct_keys_8192() {
        check_distinct_key_pin(8_192);
    }

    #[test]
    #[ignore = "full proof vector suite"]
    fn distinct_keys_16384() {
        check_distinct_key_pin(16_384);
    }

    #[test]
    #[ignore = "full proof vector suite"]
    fn distinct_keys_32768() {
        check_distinct_key_pin(32_768);
    }

    #[test]
    #[ignore = "full proof vector suite"]
    fn distinct_keys_65536() {
        check_distinct_key_pin(65_536);
    }
}
