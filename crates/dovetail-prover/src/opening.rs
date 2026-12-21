//! Bind the catalog and prover backend to the same parameter set.

use akita_error::AkitaError;
use akita_pcs::CommitmentHandle;
use akita_serialization::AkitaSerialize;
use akita_types::CommittedGroup;
use dovetail_mldsa::ParameterSet;
use dovetail_proof::{
    field::{Ext2, PcsPrime},
    transcript::{ProverChannel, ProverSession},
};
use dovetail_protocol::bit_test::BitTestOpenings;
use dovetail_types::{
    bit_table::layout::{RING_COEFFICIENTS, V_SLICES},
    codec::parameter_set_byte,
    labels::{commit_g_label, commit_v_label},
    Error, ParamSet,
};
use std::sync::Arc;

/// Each commitment stays paired with its private handle until opening.
pub type Group = (CommittedGroup<PcsPrime>, CommitmentHandle<PcsPrime, Ext2>);

pub fn hash_input(g: &Group) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    g.0.serialize_compressed(&mut bytes)
        .map_err(|_| Error::InvalidProof)?;
    Ok(bytes)
}

pub struct Openings<'a> {
    pub g: Group,
    pub v: Group,
    pub points: BitTestOpenings,
    pub values: (Ext2, Ext2),
    pub channel: &'a mut ProverChannel,
}

pub trait OpeningSet: ParamSet {
    type Catalog: Sync;
    type Backend: Send + Sync + 'static;

    fn load(records: usize) -> Result<Self::Catalog, AkitaError>;
    fn check_prefixes(profile: &Self::Catalog, records: usize) -> Result<(), AkitaError>;
    fn manifest(profile: &Self::Catalog) -> &[u8; 32];
    fn setup(profile: &Self::Catalog) -> Result<Self::Backend, AkitaError>;
    fn commit_g(
        pcs: &Self::Backend,
        profile: &Self::Catalog,
        words: Arc<Vec<u64>>,
    ) -> Result<Group, AkitaError>;
    fn send_g(channel: &mut ProverSession, g: &Group) -> Result<(), AkitaError>;
    fn commit_v(
        pcs: &Self::Backend,
        profile: &Self::Catalog,
        g: &Group,
        words: Arc<Vec<u64>>,
        overrides: Vec<(usize, i8)>,
    ) -> Result<Group, AkitaError>;
    fn send_v(
        channel: &mut ProverSession,
        commitment: &CommittedGroup<PcsPrime>,
    ) -> Result<(), AkitaError>;
    fn open(
        pcs: &Self::Backend,
        profile: &Self::Catalog,
        openings: Openings<'_>,
    ) -> Result<(), AkitaError>;
}

macro_rules! opening_set {
    ($marker:ident, $module:ident) => {
        const _: () = {
            use dovetail_commitment::mldsa::$module::protocol;
            use dovetail_proof::$module::opening::check_whole_block_live_prefix;
            use dovetail_proof_prover::$module::opening;
            use dovetail_types::$marker;

            impl OpeningSet for $marker {
                type Catalog = protocol::ProofProfile;
                type Backend = opening::OpeningProver;

                fn load(records: usize) -> Result<Self::Catalog, AkitaError> {
                    Self::Catalog::load(records)
                }

                fn check_prefixes(
                    profile: &Self::Catalog,
                    records: usize,
                ) -> Result<(), AkitaError> {
                    if Self::SET != ParameterSet::MlDsa44 {
                        let cells = records * RING_COEFFICIENTS;
                        check_whole_block_live_prefix(
                            &profile.g_profile(),
                            Self::LAYOUT.v_slice * cells,
                        )?;
                        check_whole_block_live_prefix(&profile.v_profile(), V_SLICES * cells)?;
                    }
                    Ok(())
                }

                fn manifest(profile: &Self::Catalog) -> &[u8; 32] {
                    profile.manifest_digest()
                }

                fn setup(profile: &Self::Catalog) -> Result<Self::Backend, AkitaError> {
                    Self::Backend::new(profile)
                }

                fn commit_g(
                    pcs: &Self::Backend,
                    profile: &Self::Catalog,
                    words: Arc<Vec<u64>>,
                ) -> Result<Group, AkitaError> {
                    pcs.commit_g(profile, words, Vec::new())
                }

                fn send_g(channel: &mut ProverSession, g: &Group) -> Result<(), AkitaError> {
                    opening::send_commitment(channel, commit_g_label(Self::SET), &g.0)
                }

                fn commit_v(
                    pcs: &Self::Backend,
                    profile: &Self::Catalog,
                    g: &Group,
                    words: Arc<Vec<u64>>,
                    overrides: Vec<(usize, i8)>,
                ) -> Result<Group, AkitaError> {
                    pcs.commit_v(profile, &g.0, words, 0, overrides)
                }

                fn send_v(
                    channel: &mut ProverSession,
                    commitment: &CommittedGroup<PcsPrime>,
                ) -> Result<(), AkitaError> {
                    opening::send_commitment(channel, commit_v_label(Self::SET), commitment)
                }

                fn open(
                    pcs: &Self::Backend,
                    profile: &Self::Catalog,
                    openings: Openings<'_>,
                ) -> Result<(), AkitaError> {
                    let Openings {
                        g,
                        v,
                        points,
                        values,
                        channel,
                    } = openings;
                    pcs.prove_opening(
                        profile,
                        g.0,
                        g.1,
                        points.g_point,
                        values.0,
                        v.0,
                        v.1,
                        points.v_point,
                        values.1,
                        channel,
                    )
                }
            }
            assert!(parameter_set_byte($marker::SET) == protocol::MANIFEST_SET_TAG);
        };
    };
}

opening_set!(MlDsa44, mldsa44);
opening_set!(MlDsa65, mldsa65);
opening_set!(MlDsa87, mldsa87);
