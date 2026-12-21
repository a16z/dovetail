//! End-to-end tests, cross-format refusal tests, whole-block layout checks,
//! negated-bit kernel equivalence checks, and per-binding refusal tests with
//! honest controls and mutation checks at 256 and 1,024 records.
#![allow(
    clippy::duplicate_mod,
    reason = "each suite uses different concrete statement and proof types"
)]

mod support;

use crate::Error;
use dovetail_mldsa::ParameterSet;
use dovetail_protocol::native::{self, ClearQuotients};
use dovetail_types::bit_table::layout::{RING_COEFFICIENTS, V_SLICES};
use dovetail_types::wire::{self, ProofEnvelope};
use dovetail_types::{binding, ParamSet};
use support::*;

// Compile only this suite once per marker. All three suites call the same engine.
macro_rules! protocol_suite {
    ($module:ident, $marker:ident, $extra:ident) => {
        #[path = "tests"]
        mod $module {
            use super::*;
            use crate::$module::{
                protocol::{
                    verifier::DOVETAIL_NOTICE, verify, verify_admitting,
                    verify_admitting_with_setup, verify_with_setup, Refusal, VerifierSetup,
                },
                statement::{BinaryStatement, PublicRecord, Statement, StatementView},
            };
            use dovetail_commitment::mldsa::$module::protocol::{installed_sizes, ProofProfile};
            use dovetail_hash::$module as hash;
            use dovetail_proof::$module::opening::check_whole_block_live_prefix;
            use dovetail_types::$marker as P;

            mod round_trips;
            mod $extra;
            #[cfg(feature = "test-hooks")]
            use round_trips::run_r2_rejection_rows;
            mod fixtures;
            mod format_and_binding;
            mod linear_weights;
            mod refusals;
            #[cfg(feature = "test-hooks")]
            mod rejection_challenges;
            #[cfg(feature = "test-hooks")]
            mod rejection_framing;
            #[cfg(feature = "test-hooks")]
            mod rejection_opening;
            #[cfg(feature = "test-hooks")]
            mod rejection_support;
            mod stage_checks;
            mod statement_checks;

            #[cfg(any(feature = "parallel-verifier", feature = "test-hooks"))]
            use fixtures::flip_native_stream_byte;
            use fixtures::{
                generate_real_batch, real_key_pair, real_signature, sig_slices,
                with_the_body_length_read_here_mended, BODY_MAGIC_AT, MANIFEST_AT, ROOT_AT, WIDE,
            };
            use refusals::{
                absorbed_field_attacks, assert_stage_order, format_refusal_with_kept_setup,
                on_setup_path, run_false_hint_against_sign,
            };
            #[cfg(feature = "parallel-verifier")]
            use refusals::{on_pool, verdict_on_pool};
            #[cfg(feature = "test-hooks")]
            use refusals::{run_refusal_suite, run_refusal_suite_with_kept_setup};
            #[cfg(feature = "test-hooks")]
            use statement_checks::check_statement_digest;
            use statement_checks::{
                check_session_constants, length_split_pair, refuse_changed_rows, statement_root_of,
                with_key_byte_changed, with_message_byte_changed, with_two_keys_swapped,
                with_two_records_swapped,
            };

            #[cfg(feature = "test-hooks")]
            type WorkStep = (usize, u32, bool, Option<[usize; 2]>);

            /// Each group reads the same honest proof and observations, even after other
            /// proofs have replaced the thread's most recent offsets and events.
            #[cfg(feature = "test-hooks")]
            struct RejectionRows<'a> {
                records: usize,
                statement: &'a Statement,
                slices: &'a [&'a [u8]],
                control: &'a [u8],
                hash_stage_offsets: (usize, usize),
                v_start: usize,
                arithmetic_start: usize,
                seed_nonce: usize,
                control_seed: [u8; 32],
                opening_start: usize,
                control_proof_ranges: &'a [akita_transcript::ProofMessageRange],
                control_verify_events: &'a [akita_transcript::TranscriptEvent],
                control_verify_census: &'a [dovetail_proof::work::census::Event],
                control_candidate_traces: &'a [dovetail_proof::work::census::CandidateTrace],
                control_records: usize,
                control_root: [u8; binding::STATEMENT_ROOT_BYTES],
                control_manifest: [u8; 32],
                control_body: &'a wire::ProofBodyFor<'a, P>,
                honest_work_steps: &'a [WorkStep],
            }
        }
    };
}

protocol_suite!(mldsa44, MlDsa44, single_block);
protocol_suite!(mldsa65, MlDsa65, two_blocks);
protocol_suite!(mldsa87, MlDsa87, two_blocks);
