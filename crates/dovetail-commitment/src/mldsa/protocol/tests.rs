use super::*;
use crate::mldsa::aggregate::AggregateSize;
use akita_config::{policy_of, ValidatedScheduleCatalog};
use akita_params::ScheduleLookupKey;

#[test]
fn revision_admission_checks_builder_and_both_artifact_fields() {
    let allowed = BACKEND_REVISION;
    let header = [allowed.as_bytes(), allowed.as_bytes()].concat();
    assert!(check_revisions(&header, Some(allowed)).is_ok());
    let mismatch = AkitaError::InvalidSetup("ML-DSA commitment catalog mismatch".into());
    for declared in [None, Some("unreviewed")] {
        assert_eq!(check_revisions(&header, declared), Err(mismatch.clone()));
    }
    for index in [0, REVISION_BYTES] {
        let mut changed = header.clone();
        changed[index] ^= 1;
        assert_eq!(
            check_revisions(&changed, Some(allowed)),
            Err(mismatch.clone())
        );
    }
}

// Expected rank, input width and ring dimension, independent of the loader.
pub(super) fn expected_g_shape(records: usize) -> (usize, usize, usize) {
    match records {
        256 | 512 => (2, 256, 512),
        1_024 | 2_048 => (2, 512, 1_024),
        4_096 => (4, 4_096, 512),
        65_536 if MANIFEST_SET_TAG != 44 => (2, 16_384, 512),
        8_192 | 16_384 | 32_768 | 65_536 => (2, 2_048, 1_024),
        _ => panic!("unexpected installed size {records}"),
    }
}

#[test]
fn proof_domain_and_digest_are_scoped_to_g() {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let main = policy_of::<OpeningConfig>(chunks);
    let extended = policy_of::<Degree1024OpeningCfg>(chunks);
    let standard_digest = [
        82, 216, 37, 236, 247, 81, 60, 179, 29, 46, 174, 132, 171, 142, 88, 132, 19, 197, 28, 34,
        40, 13, 198, 173, 14, 205, 56, 177, 255, 146, 213, 63,
    ];
    let grid = main.ring_dimension_schedule;
    assert_eq!(grid.potential_a_dimensions, &[64, 128, 256, 512]);
    assert_eq!(grid.potential_b_dimensions, &[64]);
    assert_eq!(grid.potential_d_dimensions, &[64, 128, 256]);
    assert_eq!(grid.suffix_dimensions, &[64]);
    assert_eq!(grid.num_search_levels, 2);
    assert_eq!(akita_schedules::policy_digest(&main), standard_digest);
    assert_eq!(NegatedBitProducerCfg::RING_DIMENSION_SCHEDULE, grid);
    assert_eq!(
        extended.ring_dimension_schedule,
        RingDimensionSchedule {
            potential_a_dimensions: &[64, 128, 256, 512, 1024],
            ..grid
        }
    );
    assert_ne!(akita_schedules::policy_digest(&extended), standard_digest);
    for &records in AggregateSize::RECORD_COUNTS {
        let profile = ProofProfile::load(records).unwrap();
        let catalog = profile.opening_catalog().validated();
        let actual = akita_schedules::policy_digest(catalog.policy());
        let g = profile.g_profile();
        let m = g.inner.matrix;
        let shape = (m.output_rank(), m.input_width(), m.ring_dimension());
        assert_eq!(shape, expected_g_shape(records));
        assert_eq!(degree_1024_g(records), shape.2 == 1_024);
        if matches!(records, 256 | 512) || (records == 65_536 && MANIFEST_SET_TAG != 44) {
            assert!(m.commit_modulus().small_prime().is_none());
            assert_eq!(actual, standard_digest);
        } else if records == 4_096 {
            assert_eq!(actual, standard_digest);
        } else {
            assert_eq!(actual, akita_schedules::policy_digest(&extended));
            assert_ne!(actual, standard_digest);
            assert!(validate_digit_source_profile(&g).is_err());
            assert!(
                one_row::<OpeningConfig>(installed_entry(records).unwrap().catalog, chunks,)
                    .is_err()
            );
        }
    }
}

#[test]
#[ignore = "print the admitted catalogs for offline comparison"]
fn print_protocol_schedules() -> Result<(), AkitaError> {
    for &records in AggregateSize::RECORD_COUNTS {
        let profile = ProofProfile::load(records)?;
        let catalog = profile.opening_catalog().validated();
        let policy = catalog.policy();
        let schedule = profile.schedule();
        let key = ScheduleLookupKey {
            root_accumulated_setup_prefix_len: 0,
            final_group: profile.v_profile().group,
            precommitteds: vec![profile.g_profile()],
        };
        let estimate =
            akita_schedules::expanded_schedule_proof_estimate_bytes(&key, schedule, policy)?;
        let bound = akita_schedules::expanded_schedule_proof_bound(&key, schedule, policy)?;
        let order = policy.transcript_grinding_order()?;
        let layout = catalog.rows().next().unwrap().profiles().opening_layout()?;
        let plan = akita_params::derive_transcript_grinding_plan_from_public_shape(
            schedule,
            &layout,
            order,
            policy.claim_ext_degree,
            None,
        )?;
        let mut maxima = std::collections::BTreeMap::new();
        for run in plan.runs() {
            let bits = run.grind_bits();
            let max = maxima.entry(run.site().level()).or_insert(0_u8);
            *max = (*max).max(bits);
        }
        println!(
            "ADMITTED n={records} recursive={} pcs_estimate={estimate} pcs_bound={bound} \
             setup_elements={} verifier_elements={} work_max_by_level={maxima:?}",
            schedule.recursive_folds.len(),
            profile.matrix_capacity().num_field_elements,
            profile.verifier_matrix_capacity()?.num_field_elements,
        );
    }
    Ok(())
}

#[test]
fn root_policy_refuses_rank_four_g_at_degree_1024_sizes() {
    let shape = |g: &GroupCommitPhaseParams| {
        let m = &g.inner.matrix;
        (m.output_rank(), m.input_width(), m.ring_dimension())
    };
    let four = ProofProfile::load(4_096).unwrap();
    let old_g = four.g_profile();
    assert_eq!(shape(&old_g), (4, 4_096, 512));
    check_root_moduli(4_096, &old_g, &four.v_profile()).unwrap();

    for &records in AggregateSize::RECORD_COUNTS {
        let expected = expected_g_shape(records);
        if expected.2 != 1_024 {
            continue;
        }
        let profile = ProofProfile::load(records).unwrap();
        let g = profile.g_profile();
        let v = profile.v_profile();
        assert_eq!(shape(&g), expected);
        check_root_moduli(records, &g, &v).unwrap();
        assert!(matches!(
            check_root_moduli(records, &old_g, &v),
            Err(AkitaError::InvalidSetup(message))
                if message == "protocol root commitment policy mismatch"
        ));
    }
}

#[test]
fn root_policy_refuses_wrong_size_or_role() {
    let full = ProofProfile::load(256).unwrap();
    let small = ProofProfile::load(1_024).unwrap();
    let wide = ProofProfile::load(32_768).unwrap();
    assert!(check_root_moduli(1_024, &wide.g_profile(), &small.v_profile()).is_err());
    assert!(check_root_moduli(32_768, &small.g_profile(), &wide.v_profile()).is_err());
    assert!(check_root_moduli(1_024, &full.g_profile(), &full.v_profile()).is_err());
    assert!(check_root_moduli(256, &small.g_profile(), &small.v_profile()).is_err());
    assert!(check_root_moduli(1_024, &small.g_profile(), &small.g_profile()).is_err());
    assert!(check_root_moduli(4_096, &small.g_profile(), &small.v_profile()).is_err());
}

#[test]
fn extended_opening_is_exclusive_to_packed_four_digit_g() {
    use akita_params::OpeningMethod::{EvaluationTrace, SubringCoefficientPacking};
    let packed = |challenge_subring_dimension| SubringCoefficientPacking {
        challenge_subring_dimension,
    };
    let g = Some((packed(128), 4));
    check_extended_opening(g, 512, 512, [512, 256]).unwrap();
    for wrong in [
        None,
        Some((EvaluationTrace, 4)),
        Some((packed(64), 4)),
        Some((packed(128), 3)),
    ] {
        assert!(check_extended_opening(wrong, 512, 512, [512, 256]).is_err());
    }
    assert!(check_extended_opening(g, 1024, 512, [512]).is_err());
    assert!(check_extended_opening(g, 512, 1024, [512]).is_err());
    assert!(check_extended_opening(g, 512, 512, [512, 1024]).is_err());
}

#[test]
fn prefix_registry_refuses_ordinary_unknown_and_changed_seeds() {
    let tag = PREFIX_PAYLOAD_OFFSET;
    for entry in INSTALLED_ARTIFACTS {
        let load = |bytes: &[u8]| ProofProfile::from_bytes(entry.records, entry.catalog, bytes);
        load(entry.prefixes).unwrap();
        assert_eq!(entry.prefixes[tag], 2);
        for other in [1, 255] {
            let mut bytes = entry.prefixes.to_vec();
            bytes[tag] = other;
            assert!(load(&bytes).is_err());
        }
        let mut bytes = entry.prefixes.to_vec();
        bytes[tag + 1] ^= 1;
        assert!(load(&bytes).is_err());
    }
}

/// The message of the setup refusal of `result`.
fn setup_refusal(result: Result<ProofProfile, AkitaError>) -> String {
    match result {
        Ok(_) => panic!("the loader accepted"),
        Err(AkitaError::InvalidSetup(message)) => message,
        Err(other) => panic!("not a setup refusal: {other}"),
    }
}

/// The installed catalog for 256 records with `change` applied to its
/// text. The loader takes a catalog in its canonical text form only, so
/// a change is a replacement inside that text.
fn changed_catalog(change: impl FnOnce(&mut String)) -> Vec<u8> {
    let mut text = String::from_utf8(INSTALLED_ARTIFACTS[0].catalog.to_vec()).unwrap();
    change(&mut text);
    text.into_bytes()
}

/// Where occurrence `index` of `pattern` starts in `text`.
fn occurrence(text: &str, pattern: &str, index: usize) -> usize {
    text.match_indices(pattern)
        .nth(index)
        .unwrap_or_else(|| panic!("occurrence {index} of {pattern}"))
        .0
}

fn replace_occurrence(text: &mut String, pattern: &str, index: usize, with: &str) {
    let at = occurrence(text, pattern, index);
    text.replace_range(at..at + pattern.len(), with);
}

#[test]
fn from_bytes_refuses_two_rows_before_canonical_admission() {
    let chunks = ChunkedWitnessCfg::default_non_chunked();
    let rows = [256, 4_096].map(|records| {
        let profile = ProofProfile::load(records).unwrap();
        let row = profile.opening_catalog().validated().rows().next().unwrap();
        (row.profiles().clone(), row.schedule().clone())
    });
    let bytes = ValidatedScheduleCatalog::try_new(
        OpeningConfig::schedule_family_name(),
        rows,
        &policy_of::<OpeningConfig>(chunks),
        OpeningConfig::ring_challenge_config,
    )
    .unwrap()
    .to_artifact_bytes()
    .unwrap();
    let prefixes = INSTALLED_ARTIFACTS[0].prefixes;
    assert_eq!(
        setup_refusal(ProofProfile::from_bytes(256, &bytes, prefixes)),
        "expected one protocol catalog row"
    );
}

#[test]
fn from_bytes_enforces_size_budget_and_digit_profile_bounds() {
    const SIZE: &str = "protocol artifact size out of bounds";
    let entry = &INSTALLED_ARTIFACTS[0];
    assert_eq!(entry.records, 256);
    let load = |catalog: &[u8], prefixes: &[u8]| {
        setup_refusal(ProofProfile::from_bytes(256, catalog, prefixes))
    };
    assert_eq!(load(&[], entry.prefixes), SIZE);
    assert_eq!(load(entry.catalog, &[]), SIZE);
    let oversized = vec![0_u8; MAX_ARTIFACT_BYTES + 1];
    assert_eq!(load(&oversized, entry.prefixes), SIZE);
    assert_eq!(load(entry.catalog, &oversized), SIZE);
    assert_eq!(
        setup_refusal(ProofProfile::from_bytes(
            1_usize << 48,
            entry.catalog,
            entry.prefixes
        )),
        if MANIFEST_SET_TAG == 44 {
            "protocol record count exceeds host address width"
        } else {
            "unsupported protocol record count"
        }
    );

    // Zero-length prefix registry section is refused explicitly.
    let mut empty_section = entry.prefixes[..PREFIX_PAYLOAD_OFFSET - 4].to_vec();
    empty_section.extend_from_slice(&0_u32.to_le_bytes());
    assert_eq!(load(entry.catalog, &empty_section), "empty prefix registry");

    // Setup budget refuses an overflowing dimension or an oversized matrix.
    assert!(check_setup_budget(usize::BITS as usize, 1).is_err());
    assert!(check_setup_budget(25, MAX_MATRIX_FIELD_ELEMENTS + 1).is_err());
    assert!(check_setup_budget(25, MAX_MATRIX_FIELD_ELEMENTS).is_ok());

    // Every installed profile satisfies digit-source validation and has no adopted recursive group.
    for &records in installed_sizes() {
        let profile = ProofProfile::load(records).unwrap_or_else(|e| panic!("load {records}: {e}"));
        validate_g(records, &profile.g_profile()).expect("valid G digit profile");
        validate_digit_source_profile(&profile.v_profile()).expect("valid V digit profile");
        refuse_adopted_groups(profile.schedule()).expect("no adopted recursive groups");

        let mut mutated_g = profile.g_profile();
        mutated_g.outer.digits.num_digits += 1;
        let digit_refusal = "ML-DSA source requires a one-digit base-eight Q64 profile";
        let small_prime = format!(
            "ML-DSA small-prime source requires a one-digit base-eight ring-{} profile",
            g_shape(records).2
        );
        let message = |result| match result {
            Err(AkitaError::InvalidSetup(message)) => message,
            other => panic!("not a setup refusal: {other:?}"),
        };
        let refused = message(validate_g(records, &mutated_g));
        assert!(
            refused == digit_refusal || refused == small_prime,
            "{refused}"
        );
        let mut mutated_v = profile.v_profile();
        mutated_v.inner.digits.num_digits += 1;
        let refused = message(validate_digit_source_profile(&mutated_v));
        assert!(
            refused == digit_refusal || refused == small_prime,
            "{refused}"
        );
    }
}

#[test]
fn from_bytes_refuses_changed_catalogs() {
    let prefixes = INSTALLED_ARTIFACTS[0].prefixes;
    // Each changed catalog below is refused by the library's decoder,
    // which runs before the loader's own checks of the digit profile and
    // of adopted groups: the expected message is the decoder's.
    let load = |row: &str, expected: &str, catalog: Vec<u8>| {
        let message = setup_refusal(ProofProfile::from_bytes(256, &catalog, prefixes));
        assert_eq!(message, expected, "{row}");
    };
    // The catalog text names, in this order: the two root groups (G, V)
    // and one group at each recursive fold.
    let (folds, width, changed_width) = match MANIFEST_SET_TAG {
        44 => (4, 24_992, 26_128),
        65 => (5, 33_792, 35_328),
        87 => (4, 44_000, 46_000),
        _ => unreachable!(),
    };
    const NO_SETUP: &str = "\"setup_natural_len\":null";
    // Control: the text without a change is the installed catalog and loads.
    let unchanged = changed_catalog(|_| {});
    assert_eq!(unchanged, INSTALLED_ARTIFACTS[0].catalog);
    assert_eq!(
        std::str::from_utf8(&unchanged)
            .unwrap()
            .matches(NO_SETUP)
            .count(),
        2 + folds
    );
    ProofProfile::from_bytes(256, &unchanged, prefixes)
        .unwrap_or_else(|e| panic!("the unchanged catalog must load: {e}"));

    // The outer digit count of G, alone and with the outer width that 23
    // digits give, and the inner digit count of V.
    let outer = format!(
        r#""outer":{{"digits":{{"log_basis":3,"num_digits":22}},"matrix":{{"output_rank":2,"input_width":{width},"#
    );
    load(
        "outer digits of G",
        "committed-group A/B matrix widths do not match frozen geometry",
        changed_catalog(|text| {
            replace_occurrence(
                text,
                &outer,
                0,
                &outer.replace("\"num_digits\":22", "\"num_digits\":23"),
            );
        }),
    );
    load(
        "outer digits and outer width of G",
        "root precommitted group 0: B log_basis 3 with digit depth 23 is outside the field decomposition",
        changed_catalog(|text| {
            replace_occurrence(
                text,
                &outer,
                0,
                &outer
                    .replace("\"num_digits\":22", "\"num_digits\":23")
                    .replace(&width.to_string(), &changed_width.to_string()),
            );
        }),
    );
    load(
        "inner digits of V",
        "committed-group A/B matrix widths do not match frozen geometry",
        changed_catalog(|text| {
            replace_occurrence(
                text,
                "\"inner\":{\"digits\":{\"log_basis\":3,\"num_digits\":1}",
                1,
                "\"inner\":{\"digits\":{\"log_basis\":3,\"num_digits\":2}",
            );
        }),
    );

    // A second group at the first recursive fold: a copy of its one group.
    load(
        "second group at the first recursive fold",
        "recursive fold 0 cannot consume precommitted groups",
        changed_catalog(|text| {
            let opening =
                "\"recursive_folds\": [\n          {\"params\":{\"groups\":{\"entries\":[";
            let start = text.find(opening).expect("first recursive fold") + opening.len();
            let end = occurrence(text, NO_SETUP, 2) + NO_SETUP.len() + 1;
            let group = text[start..end].to_owned();
            assert!(group.starts_with("{\"profile\":") && group.ends_with("null}"));
            text.insert_str(end, &format!(",{group}"));
        }),
    );

    // A setup group at each recursive fold in turn.
    for fold in 0..folds {
        load(
            &format!("setup group at recursive fold {fold}"),
            "a fold's own group cannot be a setup prefix",
            changed_catalog(|text| {
                replace_occurrence(text, NO_SETUP, 2 + fold, "\"setup_natural_len\":64");
            }),
        );
    }
}

/// A catalog whose stored coefficient bound of G differs from the
/// format's is refused by the library's decoder, which runs before the
/// loader's root policy: the bound is part of the key of the matrix
/// table. The root policy itself is exercised on whole profiles by
/// `root_policy_refuses_wrong_size_or_role` and
/// `root_policy_refuses_rank_four_g_at_degree_1024_sizes`.
#[test]
fn from_bytes_refuses_a_changed_coefficient_bound() {
    const BOUND: &str = "\"coeff_linf_bound\":507780";
    const POLICY: &str = "small-modulus A matrix table key is not canonical";
    let entry = installed_entry(1_024).expect("installed layout for 1,024 records");
    let text = std::str::from_utf8(entry.catalog).unwrap();
    assert_eq!(text.matches(BOUND).count(), 1);
    ProofProfile::from_bytes(1_024, entry.catalog, entry.prefixes)
        .unwrap_or_else(|e| panic!("the unchanged catalog must load: {e}"));
    let changed = text.replace(BOUND, "\"coeff_linf_bound\":507779");
    assert_eq!(
        setup_refusal(ProofProfile::from_bytes(
            1_024,
            changed.as_bytes(),
            entry.prefixes
        )),
        POLICY
    );
}

#[test]
fn load_all_installed_profiles() {
    assert_eq!(installed_sizes(), AggregateSize::RECORD_COUNTS);
    for &records in installed_sizes() {
        let profile = ProofProfile::load(records).unwrap_or_else(|e| panic!("load {records}: {e}"));
        assert_eq!(profile.records(), records);
        assert_eq!(
            profile.g_profile().group.num_vars(),
            17 + records.ilog2() as usize
        );
        assert_eq!(
            profile.v_profile().group.num_vars(),
            9 + records.ilog2() as usize
        );
    }
    for records in [128, 257, 513, 32_769, 65_535, 65_537, 131_072] {
        assert!(ProofProfile::load(records).is_err());
    }
}

#[test]
fn shared_g_shape_still_requires_the_requested_record_count() {
    for entry in INSTALLED_ARTIFACTS {
        for other in INSTALLED_ARTIFACTS {
            if entry.records == other.records
                || expected_g_shape(entry.records) != expected_g_shape(other.records)
            {
                continue;
            }
            // Use the requested count's own prefix to reach the arity check.
            let refusal = setup_refusal(ProofProfile::from_bytes(
                entry.records,
                other.catalog,
                entry.prefixes,
            ));
            assert_eq!(
                refusal, "protocol catalog dimensions mismatch record count",
                "loaded {} records for {}",
                other.records, entry.records
            );
        }
    }
}

fn assert_verifier_setup_matches_full(records: usize) {
    use jolt_field::Zero;

    let profile = ProofProfile::load(records).unwrap_or_else(|e| panic!("load {records}: {e}"));
    let full = profile.verifier_setup().expect("full setup");
    assert_eq!(
        full.expanded().shared_matrix().num_field_elements(),
        profile.matrix_capacity().num_field_elements,
        "records={records}: prover-reachable setup must retain full capacity"
    );

    let prepared = profile.verifier_matrix_job().prepare();
    let trimmed = profile
        .verifier_setup_job_from_matrix(prepared)
        .expect("setup job from matrix")
        .run()
        .expect("run trimmed setup")
        .admit(&profile)
        .expect("admit trimmed setup");
    let trimmed_len = profile
        .verifier_matrix_capacity()
        .expect("verifier matrix capacity")
        .num_field_elements;
    assert_eq!(
        trimmed.expanded().shared_matrix().num_field_elements(),
        trimmed_len
    );
    assert_eq!(
        trimmed.expanded().shared_matrix().as_field_slice(),
        &full.expanded().shared_matrix().as_field_slice()[..trimmed_len]
    );

    let streaming = profile.verifier_setup_streaming().expect("streaming setup");
    assert!(streaming.expanded().is_streaming_shared());
    assert_eq!(streaming.expanded().shared_matrix_capacity(), trimmed_len);
    let prefix_len = streaming.expanded().shared_matrix().num_field_elements();
    assert_eq!(
        streaming.expanded().shared_matrix().as_field_slice(),
        &full.expanded().shared_matrix().as_field_slice()[..prefix_len]
    );

    let streamed_shared = profile
        .verifier_setup_job_from_matrix(profile.verifier_matrix_job().prepare_streaming())
        .expect("setup job from streaming shared matrix")
        .run()
        .expect("run streamed shared setup")
        .admit(&profile)
        .expect("admit streamed shared setup");
    assert!(streamed_shared.expanded().is_streaming_shared());
    assert_eq!(
        streamed_shared.expanded().shared_matrix_capacity(),
        trimmed_len
    );
    assert_eq!(
        streamed_shared.expanded().shared_matrix().as_field_slice(),
        &full.expanded().shared_matrix().as_field_slice()[..prefix_len]
    );

    for key in profile.small_modulus_keys() {
        let full_sm = full
            .expanded()
            .small_modulus_matrix(&key)
            .expect("full small-modulus matrix");
        assert!(
            full_sm.has_centered(),
            "records={records}: full setup keeps centered"
        );
        assert_eq!(
            full_sm.centered().len(),
            key.rows * key.cols * key.ring_dimension
        );

        let trimmed_sm = trimmed
            .expanded()
            .small_modulus_matrix(&key)
            .expect("trimmed small-modulus matrix");
        assert_eq!(trimmed_sm.field().num_field_elements(), 0);
        assert_eq!(trimmed_sm.centered(), full_sm.centered());

        let streamed_shared_sm = streamed_shared
            .expanded()
            .small_modulus_matrix(&key)
            .expect("streamed shared setup keeps materialized centered small-modulus matrix");
        assert_eq!(streamed_shared_sm.field().num_field_elements(), 0);
        assert_eq!(streamed_shared_sm.centered(), full_sm.centered());

        let stream_sm = streaming
            .expanded()
            .small_modulus_matrix(&key)
            .expect("streaming small-modulus matrix");
        assert!(stream_sm.is_streaming());
        let mut streamed_field = vec![PcsPrime::zero(); key.rows * key.cols * key.ring_dimension];
        stream_sm
            .fill_field_pages_into(0, &mut streamed_field)
            .expect("streamed small-modulus pages");
        assert_eq!(streamed_field.as_slice(), full_sm.field().as_field_slice());
    }
}

#[test]
fn verifier_capacity_and_streaming_keep_prover_setup_full() {
    for &records in installed_sizes() {
        let profile = ProofProfile::load(records).unwrap_or_else(|e| panic!("load {records}: {e}"));
        let prover_cap = profile.matrix_capacity().num_field_elements;
        let verifier_cap = profile
            .verifier_matrix_capacity()
            .expect("verifier matrix capacity")
            .num_field_elements;
        assert!(verifier_cap <= prover_cap, "records={records}");
        if degree_1024_g(records) {
            // All producers are direct. D can now dominate both capacities.
            let key = profile.g_profile().small_modulus_matrix_key().unwrap();
            let entries = key.rows * key.cols * key.ring_dimension;
            assert_eq!(prover_cap, verifier_cap.max(entries), "records={records}");
        } else if !profile.small_modulus_keys().is_empty() {
            assert!(verifier_cap < prover_cap, "records={records}");
        }
    }

    for &records in installed_sizes() {
        if records <= 4_096 {
            assert_verifier_setup_matches_full(records);
        }
    }
}

#[test]
#[ignore = "derives full 32,768 protocol setup matrices"]
fn verifier_capacity_and_streaming_match_full_at_32768() {
    assert_verifier_setup_matches_full(32_768);
}

#[test]
#[ignore = "derives full 8,192 and 16,384 protocol setup matrices"]
fn verifier_capacity_and_streaming_match_full_at_intermediate_large_sizes() {
    for records in [8_192, 16_384] {
        assert_verifier_setup_matches_full(records);
    }
}

#[test]
#[ignore = "derives full 65,536 protocol setup matrices"]
fn verifier_capacity_and_streaming_match_full_at_65536() {
    assert_verifier_setup_matches_full(65_536);
}
