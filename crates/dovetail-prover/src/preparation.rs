//! Prepare statement rows, the opening backend and the witness before committing G.

use crate::{
    input::{RecordRowsFor, RecordSet},
    native::KeyTransforms,
    opening::OpeningSet,
    sampler_memory::PackedWitness,
};
use akita_error::AkitaError;
use dovetail_commitment::mldsa::aggregate::range_bits::{FAMILY_LOW, FAMILY_RESPONSE};
use dovetail_tables::{
    batch_layout::Column,
    profile::LaneProfile,
    prover::batch::Batch,
    public::{PublicTables, StoredKeys},
};
use dovetail_types::{
    bit_table::layout::RECORD_WORDS, statement::digest_from_key_hashes, wire::ProofSet, Error,
    ParamSet, StatementViewFor,
};

mod packing;
use packing::{
    early_regions, fill_hash_slices, fill_range_module_slices, fill_sampler_slices,
    fill_usehint_and_slack_slices,
};

#[cfg(feature = "test-support")]
pub mod test_support {
    pub use super::packing::{
        early_regions, fill_hash_slices, fill_range_module_slices, fill_sampler_slices,
        fill_usehint_and_slack_slices, pack_predicates, RANGE_TILE_RECORDS,
    };
}

// Keep the facade targets for existing tracing filters.
const TRACE_TARGET: &str = "dovetail::protocol::prover::pipeline";

#[must_use]
#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned error"
)]
pub fn map_akita(err: AkitaError) -> Error {
    match err {
        AkitaError::InvalidSetup(_) => Error::ManifestUnavailable,
        _ => Error::InvalidProof,
    }
}

pub struct ProverInputs<'a, 'sig, P: OpeningSet> {
    pub records: usize,
    pub profile: P::Catalog,
    key_slices: Vec<&'a [u8]>,
    messages: Vec<&'a [u8]>,
    signatures: &'sig [&'sig [u8]],
}

pub fn prepare_inputs<'a, 'sig, P: ProofSet + OpeningSet>(
    statement: StatementViewFor<'a, P>,
    signatures: &'sig [&'sig [u8]],
) -> Result<ProverInputs<'a, 'sig, P>, Error> {
    let records = statement.record_count();
    if !P::supports_records(records) {
        return Err(Error::RecordCount);
    }
    if signatures.len() != records {
        return Err(Error::InvalidProof);
    }

    let (key_slices, messages) = statement.row_slices();
    let profile = {
        let _plan = tracing::info_span!(target: TRACE_TARGET, "dovetail.load_profile").entered();
        P::load(records).map_err(map_akita)?
    };
    P::check_prefixes(&profile, records).map_err(map_akita)?;

    Ok(ProverInputs {
        records,
        profile,
        key_slices,
        messages,
        signatures,
    })
}

pub struct PreparedG<'a, P: RecordSet + OpeningSet> {
    pub pcs: P::Backend,
    pub transforms: KeyTransforms<'a>,
    pub distinct_keys: usize,
    pub witness: PreparedWitness<P>,
    /// Digest of the admitted rows, including repeated keys in statement order.
    pub root: [u8; 32],
}

impl<P: RecordSet + OpeningSet> RecordRowsFor<P> {
    pub fn prepare_with_setup<'a>(
        inputs: &ProverInputs<'a, '_, P>,
        stored: Option<StoredKeys<'a>>,
    ) -> Result<PreparedG<'a, P>, Error> {
        let records = inputs.records;
        // Setup depends only on the admitted profile. Give it the record pass
        // as well as the witness window, up to the first use in commit_g.
        let parent_top = tracing::Span::current();
        let (setup_result, admission_result) = dovetail_proof::parallel::prepare_while(
            || {
                let _setup = tracing::info_span!(target: TRACE_TARGET, parent: &parent_top, "dovetail.setup").entered();
                P::setup(&inputs.profile).map_err(map_akita)
            },
            || -> Result<_, Error> {
                // 1. Admit keys and prepare the records.
                let pass = {
                    let _plan = tracing::info_span!(target: TRACE_TARGET, "dovetail.admit_records")
                        .entered();
                    let lane = LaneProfile::new(P::SET, records).map_err(|_| Error::RecordCount)?;
                    Self::write_slices(
                        &inputs.messages,
                        inputs.signatures,
                        lane,
                        &inputs.key_slices,
                        stored,
                    )
                    .map_err(|_| Error::InvalidProof)?
                };
                let public = pass.keys.tables();
                let hashes = public.key_hashes().ok_or(Error::InvalidProof)?;
                if hashes.len() != records || inputs.messages.len() != records {
                    return Err(Error::InvalidProof);
                }
                let (root, witness) = dovetail_proof::parallel::prepare_while(
                    || {
                        let _digest = tracing::info_span!(target: TRACE_TARGET, parent: &parent_top, "dovetail.statement.digest").entered();
                        digest_from_key_hashes::<P>(hashes, &inputs.messages)
                    },
                    || prepare_witness(&parent_top, records, public, pass.rows),
                );
                Ok((
                    pass.keys.bytes().len(),
                    KeyTransforms::new(pass.keys, pass.packed_keys),
                    root,
                    witness,
                ))
            },
        );
        // A key admission error precedes a setup error, which precedes
        // any failure of the witness built from the admitted rows.
        let (distinct_keys, transforms, root, witness_res) = admission_result?;
        let pcs = setup_result?;

        Ok(PreparedG {
            pcs,
            transforms,
            distinct_keys,
            witness: witness_res?,
            root,
        })
    }
}

pub struct PreparedWitness<P: RecordSet> {
    pub batch: Batch,
    pub hash_source: P::Source,
    pub sampler_witness: PackedWitness<P>,
    pub table_words: Vec<u64>,
}

fn prepare_witness<P: RecordSet>(
    parent_top: &tracing::Span,
    records: usize,
    public: &PublicTables,
    pass_rows: Result<RecordRowsFor<P>, Error>,
) -> Result<PreparedWitness<P>, Error> {
    let _witness =
        tracing::info_span!(target: TRACE_TARGET, parent: parent_top, "dovetail.witness").entered();
    let parent = tracing::Span::current();
    let rows = pass_rows?;
    let mut table_words = vec![0_u64; P::LAYOUT.v_slice * records * RECORD_WORDS];

    let [hash_dst, response_dst, low_dst, hint_dst, sam_dst, misc_dst] =
        early_regions::<P>(&mut table_words, records);

    let ((batch, sampler_witness), hash_source) = rows.prepare_protocol_with(
        public,
        |batch, sampler| {
            let _tf = tracing::info_span!(target: TRACE_TARGET, parent: &parent,
                "dovetail.witness.fill_g"
            )
            .entered();
            let (sam_res, int_res) = dovetail_proof::parallel::join(
                || -> Result<PackedWitness<P>, Error> {
                    let _sam = tracing::info_span!(target: TRACE_TARGET, parent: &parent,
                        "dovetail.witness.sample_in_ball"
                    )
                    .entered();
                    let sw = PackedWitness::from_sampler_tables(&sampler, records)?;
                    fill_sampler_slices::<P>(sam_dst, &sw.masks, records);
                    Ok(sw)
                },
                || -> Result<(), Error> {
                    let _rb = tracing::info_span!(target: TRACE_TARGET, parent: &parent,
                        "dovetail.witness.range_bits"
                    )
                    .entered();
                    let [response, low] = batch.words();
                    let [sign, step, wrap, _high] = batch.tuple();
                    let slack = batch.column(Column::Slack);
                    let (z_ok, l_uh_ok) = dovetail_proof::parallel::join(
                        || {
                            fill_range_module_slices::<P, FAMILY_RESPONSE>(
                                response_dst,
                                response,
                                records,
                            )
                        },
                        || -> Result<(), Error> {
                            let (l_ok, uh_ok) = dovetail_proof::parallel::join(
                                || fill_range_module_slices::<P, FAMILY_LOW>(low_dst, low, records),
                                || {
                                    fill_usehint_and_slack_slices::<P>(
                                        hint_dst, misc_dst, sign, step, wrap, slack, records,
                                    )
                                },
                            );
                            l_ok?;
                            uh_ok
                        },
                    );
                    z_ok?;
                    l_uh_ok
                },
            );
            sampler.release();
            int_res?;
            Ok((batch, sam_res?))
        },
        |hash| {
            let words = P::hash_words(&hash);
            if words.len() != records * P::HASH_SOURCE_GF128_WORDS {
                return Err(Error::InvalidProof);
            }
            fill_hash_slices::<P>(hash_dst, words, records);
            Ok(hash)
        },
    )?;

    Ok(PreparedWitness {
        batch,
        hash_source,
        sampler_witness,
        table_words,
    })
}

/// G and V are immutable here. Copy only the live prefix, leaving the
/// zero-initialized upper slices untouched.
#[must_use]
pub fn assemble_bit_table_words<P: ParamSet>(records: usize, g: &[u64], v: &[u64]) -> Vec<u64> {
    let _span =
        tracing::info_span!(target: "dovetail::protocol::prover", "dovetail.assemble_gv_words")
            .entered();
    let mut words = vec![0; P::LAYOUT.total_words(records)];
    let (g_words, rest) = words.split_at_mut(g.len());
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        const CHUNK: usize = 1 << 16; // 512 KiB per task so page faults and copies run in parallel.
        g_words
            .par_chunks_mut(CHUNK)
            .zip(g.par_chunks(CHUNK))
            .for_each(|(dst, src)| dst.copy_from_slice(src));
        rest[..v.len()]
            .par_chunks_mut(CHUNK)
            .zip(v.par_chunks(CHUNK))
            .for_each(|(dst, src)| dst.copy_from_slice(src));
    }
    #[cfg(not(feature = "parallel"))]
    {
        g_words.copy_from_slice(g);
        rest[..v.len()].copy_from_slice(v);
    }
    words
}
