use super::*;
use dovetail_mldsa::ParameterSet::{MlDsa44, MlDsa65, MlDsa87};

#[test]
fn event_labels_match_literal_bytes() {
    let mut labels = Vec::new();
    for (set, tag) in [(MlDsa44, "44"), (MlDsa65, "65"), (MlDsa87, "87")] {
        let events = [
            (commit_g_label(set), "commit-g"),
            (commit_v_label(set), "commit-v"),
            (arithmetic_start_label(set), "linear/start"),
            (arithmetic_leaves_label(set), "linear/leaves"),
            (native_draw_label(set), "quotient/challenges"),
            (native_terminal_label(set), "quotient/terminal"),
            (native_pair_label(set), "quotient/mix"),
            (clear_quotients_label(set), "quotient/clear"),
            (bit_test_header_label(set), "bit-test/header"),
            (projection_seed_label(set), "bit-test/projection-seed"),
            (projection_output_label(set), "bit-test/projection-output"),
            (bit_test_scalars_label(set), "bit-test/scalars"),
            (bit_test_terminal_label(set), "bit-test/terminal"),
            (sampler_read_label(set), "sampler/read"),
            (sampler_slot_label(set), "sampler/slot"),
        ];
        for (actual, purpose) in events {
            assert_eq!(
                actual,
                format!("dovetail/mldsa{tag}/{purpose}/v1").as_bytes()
            );
            labels.push(actual);
        }
        labels.extend([
            crate::statement::digest_domain(set),
            crate::wire::proof_domain(set),
        ]);
    }
    labels.sort_unstable();
    for pair in labels.windows(2) {
        assert!(
            !pair[1].starts_with(pair[0]),
            "overlapping domains {pair:?}"
        );
    }
}
