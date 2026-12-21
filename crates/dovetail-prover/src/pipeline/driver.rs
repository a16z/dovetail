use super::{
    commit_v_and_sum, prove_sampler_and_assemble, StageHooks, StageObserver, TRACE_TARGET,
};
use crate::{
    arithmetic::{
        prove_arithmetic_for, ArithmeticProverOutput, ArithmeticWitness, ChallengeProduct,
        HintColumns,
    },
    bit_test::{prove_bit_test_for, BitTestProverOutput},
    input::{RecordRowsFor, RecordSet},
    native::KeyTransforms,
    opening::{hash_input, Group, OpeningSet, Openings},
    preparation::{map_akita, prepare_inputs, PreparedG, PreparedWitness, ProverInputs},
    sampler_memory::PackedWitness,
};
use dovetail_mldsa::ParameterSet;
use dovetail_mldsa_arith::{extension::DEGREE, quotient_bridge::ColumnWeights};
use dovetail_proof::transcript::{new_prover_channel, ProverChannel};
use dovetail_protocol::{
    bit_test::{linear_claims_for, residue_targets_from_sums},
    claims::LinearPoints,
    hash::bridge_shape_for,
    native::{ClearQuotients, NativeRoundOutput},
};
use dovetail_tables::{prover::batch::Batch, public::StoredKeys};
use dovetail_types::{
    binding::session_statement,
    bit_table::layout::RECORD_WORDS,
    wire::{proof_domain, ProofEnvelope, ProofSet},
    Error, MlDsa44, MlDsa65, MlDsa87, ParamSet, StatementViewFor,
};
use std::sync::Arc;

/// Result of proving with admission details for the caller's receipt.
#[derive(Debug)]
pub struct ProverOutput {
    /// Canonical Dovetail proof.
    pub proof: Vec<u8>,
    /// Number of distinct public keys in the statement.
    pub distinct_keys: usize,
}

/// Prove a batch with the dimensions of its statement's parameter set.
pub trait Prove: crate::hash::HashProver + OpeningSet {
    /// Supply one signature per record in statement order. Pass `None` to
    /// prepare keys from the statement instead of using stored expansions.
    fn prove_with_stored_keys(
        statement: StatementViewFor<'_, Self>,
        signatures: &[&[u8]],
        stored: Option<StoredKeys<'_>>,
    ) -> Result<ProverOutput, Error> {
        Self::prove_with_hooks(statement, signatures, stored, crate::NoHooks)
    }

    /// Run the same driver with stage instrumentation for facade tests.
    fn prove_with_hooks(
        statement: StatementViewFor<'_, Self>,
        signatures: &[&[u8]],
        stored: Option<StoredKeys<'_>>,
        hooks: impl StageHooks<Self>,
    ) -> Result<ProverOutput, Error>;
}

// Stable Rust needs a concrete marker in each const argument.
macro_rules! impl_prove {
    ($marker:ty) => {
        impl Prove for $marker {
            fn prove_with_hooks(
                statement: StatementViewFor<'_, Self>,
                signatures: &[&[u8]],
                stored: Option<StoredKeys<'_>>,
                hooks: impl StageHooks<Self>,
            ) -> Result<ProverOutput, Error> {
                prove_batch_for::<
                    Self,
                    { Self::K },
                    { Self::CELLS_PER_RECORD },
                    { Self::GAMMA2_I32 },
                    { Self::FOLDED_COLUMNS },
                    { Self::RECORD_COLUMNS },
                    { Self::HIGH_PLANES },
                    { Self::FILLER_SLICES },
                >(statement, signatures, stored, hooks)
            }
        }
    };
}

impl_prove!(MlDsa44);
impl_prove!(MlDsa65);
impl_prove!(MlDsa87);

// The same backend and committed G table are needed again for V and the joint opening.
struct CommittedPrefix<P: OpeningSet> {
    pcs: P::Backend,
    g: Group,
    g_arc: Arc<Vec<u64>>,
}

// The caller starts the transcript after the early commitment.
struct CommittedG<'a, P: RecordSet + OpeningSet> {
    root: [u8; 32],
    prefix: CommittedPrefix<P>,
    g_commitment_bytes: Vec<u8>,
    sampler_witness: PackedWitness<P>,
    hash_source: P::Source,
    batch: Batch,
    transforms: KeyTransforms<'a>,
    distinct_keys: usize,
}

// Only the concrete marker implementations above select the const arguments.
fn prove_batch_for<
    P: RecordSet + ProofSet + OpeningSet,
    const K: usize,
    const C: usize,
    const G: i32,
    const F: usize,
    const R: usize,
    const H: usize,
    const N: usize,
>(
    statement: StatementViewFor<'_, P>,
    signatures: &[&[u8]],
    stored: Option<StoredKeys<'_>>,
    mut hooks: impl StageHooks<P>,
) -> Result<ProverOutput, Error> {
    let inputs = prepare_inputs(statement, signatures)?;
    let records = inputs.records;
    let profile = &inputs.profile;

    let (overrides, early) = prepare_and_commit_g::<P, _>(&inputs, stored, &mut hooks)?;
    let root = early.root;
    let manifest = P::manifest(profile);
    let distinct_keys = early.distinct_keys;
    let ProvedTranscript {
        channel,
        hash_proof,
        #[cfg(feature = "trace")]
        offsets,
    } = prove_transcript::<P, _, K, C, G, F, R, H, N>(
        &inputs, manifest, early, &overrides, &mut hooks,
    )?;

    let _ser = tracing::info_span!(target: TRACE_TARGET, "dovetail.serialization").entered();
    let proof = ProofEnvelope::encode_for::<P>(
        records,
        &root,
        manifest,
        &hash_proof,
        channel.narg_string(),
    );
    #[cfg(feature = "trace")]
    if let Ok(proof) = &proof {
        trace_proof_bytes(proof, &channel, &offsets);
    }
    Ok(ProverOutput {
        proof: proof?,
        distinct_keys,
    })
}

struct ProvedTranscript<P: ProofSet> {
    channel: ProverChannel,
    hash_proof: P::HashProof,
    #[cfg(feature = "trace")]
    offsets: StageOffsets,
}

fn prove_transcript<
    P: RecordSet + ProofSet + OpeningSet,
    T: StageHooks<P>,
    const K: usize,
    const C: usize,
    const G: i32,
    const F: usize,
    const R: usize,
    const H: usize,
    const N: usize,
>(
    inputs: &ProverInputs<'_, '_, P>,
    manifest: &[u8; 32],
    early: CommittedG<'_, P>,
    overrides: &T::Witness,
    hooks: &mut T,
) -> Result<ProvedTranscript<P>, Error> {
    let records = inputs.records;
    let prefix = early.prefix;
    let StartedHash {
        mut channel,
        hash_stage,
        #[cfg(feature = "trace")]
        g_end,
    } = bind_and_start_hash::<P, _>(
        records,
        manifest,
        &early.root,
        &prefix,
        early.hash_source,
        early.g_commitment_bytes,
        hooks,
    )?;

    #[cfg(feature = "trace")]
    let module_start = channel.narg_string().len();
    let (witness, module) = prove_module_and_commit_v::<P, _, K, C, G>(
        &mut channel,
        inputs,
        &prefix,
        early.transforms,
        &early.batch,
        overrides,
        hooks,
    )?;
    #[cfg(feature = "trace")]
    let module_congruence_and_commit_v = channel.narg_string().len() - module_start;
    hooks.after_clear(&channel);
    let (hash_proof, bridge) =
        hooks.finish_hash(hash_stage, &mut channel, &prefix.g_arc, records)?;

    #[cfg(feature = "trace")]
    let arithmetic_start = channel.narg_string().len();
    let mut arithmetic =
        prove_reduction::<P, C, F, R, H>(&mut channel, records, &witness, &module, hooks)?;
    #[cfg(feature = "trace")]
    let arithmetic_end = channel.narg_string().len();
    drop(module.v_quots);
    drop(module.v_res);

    let sampler_hooks = hooks.sampler(&mut arithmetic.shared.s_c);
    let (arithmetic_out, sam_out, mut bit_table_words) = prove_sampler_and_assemble::<P, H>(
        &mut channel,
        records,
        early.batch,
        early.sampler_witness,
        arithmetic,
        (&prefix.g_arc, &module.v_arc),
        sampler_hooks,
    )?;
    #[cfg(feature = "trace")]
    let sampler_end = channel.narg_string().len();

    hooks.prepare_table(records, &mut bit_table_words);
    let (points, mut targets) = linear_claims_for::<P, H>(arithmetic_out, sam_out, bridge);
    let bit_hooks = hooks.bit_test(&points, &mut targets, records, &prefix.g_arc, &channel);
    let res_targets =
        residue_targets_from_sums(&module.omega_sums, module.native_out.target, module.clear);
    let bit_test = prove_bit_test_for::<P, N>(
        &mut channel,
        records,
        bit_table_words,
        &points,
        &targets,
        &module.native_out.record_weights,
        &res_targets,
        bit_hooks,
    )
    .map_err(map_akita)?;
    #[cfg(feature = "trace")]
    let bit_test_end = channel.narg_string().len();
    open_commitments::<P>(
        &mut channel,
        inputs,
        prefix,
        module.v,
        module.v_arc,
        bit_test,
        hooks,
    )?;

    Ok(ProvedTranscript {
        channel,
        hash_proof,
        #[cfg(feature = "trace")]
        offsets: StageOffsets {
            g_end,
            module_congruence_and_commit_v,
            arithmetic_start,
            arithmetic_end,
            sampler_end,
            bit_test_end,
        },
    })
}

fn prepare_and_commit_g<'a, P: RecordSet + ProofSet + OpeningSet, T: StageHooks<P>>(
    inputs: &ProverInputs<'a, '_, P>,
    stored: Option<StoredKeys<'a>>,
    hooks: &mut T,
) -> Result<(T::Witness, CommittedG<'a, P>), Error> {
    let records = inputs.records;
    let profile = &inputs.profile;
    let PreparedG {
        root,
        pcs,
        transforms,
        distinct_keys,
        witness,
    } = RecordRowsFor::<P>::prepare_with_setup(inputs, stored)?;
    let PreparedWitness {
        batch,
        hash_source,
        mut sampler_witness,
        mut table_words,
    } = witness;
    let overrides = hooks.prepare_witness(&batch, records, &mut sampler_witness, &mut table_words);

    // Commit the early prefix as negated bits {-1, 0}.
    let g_arc = Arc::new(table_words);

    let g_overrides = hooks.g_overrides(&g_arc);
    let g = {
        let _commit =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.stage1_commit_g").entered();
        hooks
            .commit_g(&pcs, profile, Arc::clone(&g_arc), g_overrides)
            .map_err(map_akita)?
    };
    let g_commitment_bytes = hash_input(&g)?;

    Ok((
        overrides,
        CommittedG::<P> {
            root,
            prefix: CommittedPrefix { pcs, g, g_arc },
            g_commitment_bytes,
            sampler_witness,
            hash_source,
            batch,
            transforms,
            distinct_keys,
        },
    ))
}

struct StartedHash<T> {
    channel: ProverChannel,
    hash_stage: T,
    #[cfg(feature = "trace")]
    g_end: usize,
}

// Bind the statement on the calling thread so the channel keeps its census observer.
fn bind_and_start_hash<P: RecordSet + ProofSet + OpeningSet, T: StageHooks<P>>(
    records: usize,
    manifest: &[u8; 32],
    root: &[u8; 32],
    prefix: &CommittedPrefix<P>,
    hash_source: P::Source,
    g_commitment_bytes: Vec<u8>,
    hooks: &T,
) -> Result<StartedHash<T::Hash>, Error> {
    let mut channel = {
        let _stmt_bind =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.bind_statement").entered();
        let session = session_statement(P::SET, records, manifest, root);
        let session = hooks.session(session, records, manifest, root);
        new_prover_channel(proof_domain(P::SET), &session).map_err(map_akita)?
    };
    P::send_g(&mut channel, &prefix.g).map_err(map_akita)?;
    #[cfg(feature = "trace")]
    let g_end = channel.narg_string().len();
    T::Observer::event("prover:commit-g");

    // Section 5, Stages 2 and 3. The hash stage runs directly after `G` is
    // absorbed and before the native sum-check, `V` and the clear quotients.
    let hash_source = hooks.hash_source(hash_source);
    if P::SET != ParameterSet::MlDsa44 {
        let log_records = records.ilog2() as usize;
        let shape = bridge_shape_for::<P>(log_records).map_err(map_akita)?;
        let expected =
            LinearPoints::bridge_shape(&P::LAYOUT, log_records).map_err(|_| Error::InvalidProof)?;
        if shape.widths() != expected.widths() {
            return Err(Error::InvalidProof);
        }
    }
    let hash_stage = hooks.start_hash(
        &mut channel,
        hash_source,
        g_commitment_bytes,
        &prefix.g_arc,
        records,
    )?;
    Ok(StartedHash {
        channel,
        hash_stage,
        #[cfg(feature = "trace")]
        g_end,
    })
}

struct CommittedV<O: StageObserver> {
    v: Group,
    v_arc: Arc<Vec<u64>>,
    v_res: Vec<i32>,
    v_quots: Vec<i64>,
    col_weights: ColumnWeights,
    native_out: NativeRoundOutput<O::Diagnostics>,
    omega_sums: [i128; DEGREE],
    clear: ClearQuotients,
}

// Only the witness borrows the batch and hook overrides. The commitment
// and native output survive the batch release in the sampler.
fn prove_module_and_commit_v<
    'a,
    P: RecordSet + ProofSet + OpeningSet,
    T: StageHooks<P>,
    const K: usize,
    const C: usize,
    const G: i32,
>(
    channel: &mut ProverChannel,
    inputs: &ProverInputs<'_, '_, P>,
    prefix: &CommittedPrefix<P>,
    transforms: KeyTransforms<'_>,
    batch: &'a Batch,
    overrides: &'a T::Witness,
    hooks: &mut T,
) -> Result<(ArithmeticWitness<'a>, CommittedV<T::Observer>), Error> {
    let records = inputs.records;
    let mut arithmetic_witness;
    let (native_out, col_weights, mut v_quots, mut v_res, mut v_words_vec) = {
        let _stage4 =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.stage4_module_congruence")
                .entered();
        let qw = batch.quotient_witness();
        arithmetic_witness = ArithmeticWitness {
            z: qw.response,
            low: qw.low,
            hints: HintColumns {
                sign: qw.sign,
                step: qw.step,
                wrap: qw.wrap,
                high: qw.high,
            },
            challenge: qw.challenge,
        };
        hooks.adjust_witness(overrides, &mut arithmetic_witness);
        let native_hooks = hooks.native();
        T::Observer::event("prover:native-start");
        let (record_keys, packed_keys) = transforms.into_packed_for::<P>().map_err(map_akita)?;
        let native_out = T::Observer::prove_native::<P, K, C>(
            channel,
            packed_keys,
            &record_keys,
            &arithmetic_witness,
            native_hooks,
        )
        .map_err(map_akita)?;
        drop(record_keys);

        if native_out.r_low.len() != P::CELL_VARIABLES || native_out.record_weights.len() != records
        {
            return Err(Error::InvalidProof);
        }
        let col_weights = native_out.column_weights_for::<P>();
        let (v_quots, v_res, v_words_vec) = hooks
            .quotients::<C, G>(&col_weights, records, &arithmetic_witness)
            .map_err(map_akita)?;
        if v_quots.len() != records * DEGREE
            || v_res.len() != records * DEGREE
            || v_words_vec.len() != 2 * records * RECORD_WORDS
        {
            return Err(Error::InvalidProof);
        }
        (native_out, col_weights, v_quots, v_res, v_words_vec)
    };

    hooks.prepare_v(records, &mut v_quots, &mut v_res, &mut v_words_vec)?;

    // Commit the late pair from its own Arc<Vec<u64>>.
    let v_arc = Arc::new(v_words_vec);
    let v_overrides = hooks.v_overrides(&v_arc);

    let (v, sums, omega_sums) = commit_v_and_sum::<P>(
        &prefix.pcs,
        &inputs.profile,
        &prefix.g,
        &v_arc,
        v_overrides,
        &native_out.record_weights,
        &v_res,
    )?;
    hooks.send_v(channel, &v.0).map_err(map_akita)?;
    let clear = hooks.send_clear(channel, &sums, native_out.target, records)?;

    Ok((
        arithmetic_witness,
        CommittedV {
            v,
            v_arc,
            v_res,
            v_quots,
            col_weights,
            native_out,
            omega_sums,
            clear,
        },
    ))
}

fn prove_reduction<
    P: RecordSet + ProofSet + OpeningSet,
    const C: usize,
    const F: usize,
    const R: usize,
    const H: usize,
>(
    channel: &mut ProverChannel,
    records: usize,
    witness: &ArithmeticWitness<'_>,
    module: &CommittedV<impl StageObserver>,
    hooks: &impl StageHooks<P>,
) -> Result<ArithmeticProverOutput<ChallengeProduct, H>, Error> {
    let arithmetic_hooks = hooks.arithmetic();
    {
        let _span = tracing::info_span!(target: TRACE_TARGET, "dovetail.stage5_usehint").entered();
        prove_arithmetic_for::<P, C, F, R, H>(
            channel,
            records,
            &module.col_weights,
            *witness,
            &module.v_quots,
            &module.v_res,
            arithmetic_hooks,
        )
    }
    .map_err(map_akita)
}

fn open_commitments<P: RecordSet + ProofSet + OpeningSet>(
    channel: &mut ProverChannel,
    inputs: &ProverInputs<'_, '_, P>,
    prefix: CommittedPrefix<P>,
    v: Group,
    v_arc: Arc<Vec<u64>>,
    bit_test: BitTestProverOutput,
    hooks: &impl StageHooks<P>,
) -> Result<(), Error> {
    let records = inputs.records;
    let BitTestProverOutput {
        openings,
        retired_cube,
        prefix_storage_kinds,
    } = bit_test;
    hooks.after_bit_test(records, channel);
    tracing::info!(
        target: TRACE_TARGET,
        records,
        ?prefix_storage_kinds,
        "protocol bit_test prefix storage kinds"
    );

    let CommittedPrefix { pcs, g, g_arc } = prefix;
    // Open G and V together against the negated claims.
    let values = hooks.opening_values(&openings);

    let parent = tracing::Span::current();
    let ((), opened) = dovetail_proof::parallel::prepare_while(
        || {
            let _release =
                tracing::info_span!(target: TRACE_TARGET, parent: &parent, "dovetail.release.funnel_words").entered();
            drop(retired_cube);
        },
        || {
            let _opening =
                tracing::info_span!(target: TRACE_TARGET, "dovetail.stage8_opening").entered();
            hooks.open(
                &pcs,
                &inputs.profile,
                Openings {
                    g,
                    v,
                    points: openings,
                    values,
                    channel,
                },
            )
        },
    );
    opened.map_err(map_akita)?;

    // The opening has consumed both private handles. These remaining owners
    // contain no channel state and the envelope only reads the resulting bytes.
    dovetail_proof_prover::parallel::release_detached(move || {
        let _release =
            tracing::info_span!(target: TRACE_TARGET, "dovetail.release.opening_owners").entered();
        drop((g_arc, v_arc, pcs));
    });

    Ok(())
}

#[cfg(feature = "trace")]
struct StageOffsets {
    g_end: usize,
    module_congruence_and_commit_v: usize,
    arithmetic_start: usize,
    arithmetic_end: usize,
    sampler_end: usize,
    bit_test_end: usize,
}

#[cfg(feature = "trace")]
fn trace_proof_bytes(proof: &[u8], channel: &ProverChannel, offsets: &StageOffsets) {
    use dovetail_types::wire::{BODY_FRAMING_BYTES, ENVELOPE_FIXED_BYTES};
    let StageOffsets {
        g_end,
        module_congruence_and_commit_v,
        arithmetic_start,
        arithmetic_end,
        sampler_end,
        bit_test_end,
    } = *offsets;
    let framing = ENVELOPE_FIXED_BYTES + BODY_FRAMING_BYTES;
    let native = channel.narg_string().len();
    let hash = proof.len() - native - framing;
    // The test-only late hash also falls between G and arithmetic.
    let lift = arithmetic_start - g_end - module_congruence_and_commit_v;
    tracing::info!(
        name: "dovetail.proof_bytes",
        target: TRACE_TARGET,
        witness_and_commit_g = g_end + framing,
        keccak_and_lift = hash + lift,
        module_congruence_and_commit_v,
        arithmetic = arithmetic_end - arithmetic_start,
        sampler = sampler_end - arithmetic_end,
        bit_test = bit_test_end - sampler_end,
        akita_opening = native - bit_test_end,
        framing,
        total = proof.len(),
    );
}
