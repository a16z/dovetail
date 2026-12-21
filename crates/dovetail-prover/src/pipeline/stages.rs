//! Static dispatch keeps the ordinary prover free of fault state. Each stage
//! only receives its own operations. The pipeline owns state spanning stages.
use crate::{
    arithmetic::{ArithmeticHooks, ArithmeticWitness, QuotientAndResidueSlices},
    bit_test::BitHooks,
    hash::{prove_hash_and_bridge_for, BoundSession, HashHooks, HashProver, HashSession},
    input::RecordSet,
    native::{prove_native_sumcheck_for, send_clear_for, NativeHooks},
    opening::{Group as Commitment, OpeningSet, Openings},
    preparation::map_akita,
    sampler::SamplerHooks,
    sampler_memory::PackedWitness,
    NoHooks,
};
use akita_error::AkitaError;
use akita_types::CommittedGroup;
use dovetail_mldsa_arith::{
    extension::{Ext6, DEGREE},
    quotient_bridge::{clear_quotients, ColumnWeights},
};
use dovetail_proof::{
    field::{Ext2, PcsPrime},
    transcript::{ProverChannel, ProverSession},
};
use dovetail_protocol::{
    bit_test::BitTestOpenings,
    claims::LinearPoints,
    hash::BridgeResult,
    native::{ClearQuotients, NativeRoundOutput},
};
use dovetail_tables::prover::batch::Batch;
use dovetail_types::{wire::ProofSet, Error};
use std::sync::Arc;

type HashOutput<P> = (<P as ProofSet>::HashProof, BridgeResult);

/// Select the hash session, native folds and observations for an ordinary batch.
/// Both ordinary and fault-injected facade tests use the same scalar folds.
pub trait StageObserver {
    type Session: HashSession;
    type Diagnostics;

    fn event(_name: &'static str) {}

    fn prove_native<P: dovetail_types::ParamSet, const K: usize, const C: usize>(
        channel: &mut ProverSession,
        packed_keys: Vec<u8>,
        record_keys: &[usize],
        witness: &ArithmeticWitness<'_>,
        hooks: impl NativeHooks,
    ) -> Result<NativeRoundOutput<Self::Diagnostics>, AkitaError>;
}

/// Stage operations and observations for one batch. [`NoHooks`] runs the
/// production stages. Facade tests can retain diagnostics across stages.
pub trait StageHooks<P: RecordSet + ProofSet + OpeningSet> {
    type Witness;
    type G;
    type Hash;
    type Native: NativeHooks;
    type Arithmetic: ArithmeticHooks;
    type Sampler: SamplerHooks;
    type Bits: BitHooks<P>;
    type Observer: StageObserver;

    fn prepare_witness(
        &mut self,
        batch: &Batch,
        records: usize,
        sampler: &mut PackedWitness<P>,
        words: &mut [u64],
    ) -> Self::Witness;
    fn g_overrides(&mut self, words: &[u64]) -> Self::G;
    fn commit_g(
        &self,
        pcs: &P::Backend,
        profile: &P::Catalog,
        words: Arc<Vec<u64>>,
        overrides: Self::G,
    ) -> Result<Commitment, AkitaError>;
    fn session(
        &self,
        session: Vec<u8>,
        _records: usize,
        _manifest: &[u8; 32],
        _root: &[u8; 32],
    ) -> Vec<u8> {
        session
    }
    fn hash_source(&self, source: P::Source) -> P::Source {
        source
    }
    fn start_hash(
        &self,
        channel: &mut ProverChannel,
        source: P::Source,
        bytes: Vec<u8>,
        g: &[u64],
        records: usize,
    ) -> Result<Self::Hash, Error>;
    fn finish_hash(
        &self,
        stage: Self::Hash,
        channel: &mut ProverChannel,
        g: &[u64],
        records: usize,
    ) -> Result<HashOutput<P>, Error>;
    fn adjust_witness<'a>(
        &self,
        _overrides: &'a Self::Witness,
        _witness: &mut ArithmeticWitness<'a>,
    ) {
    }
    fn native(&self) -> Self::Native;
    fn quotients<const C: usize, const G: i32>(
        &self,
        weights: &ColumnWeights,
        records: usize,
        witness: &ArithmeticWitness<'_>,
    ) -> Result<QuotientAndResidueSlices, AkitaError> {
        crate::arithmetic::compute_slices_for::<P, C, G>(weights, records, *witness, NoHooks)
    }
    fn prepare_v(
        &mut self,
        _records: usize,
        _quotients: &mut [i64],
        _res: &mut [i32],
        _words: &mut [u64],
    ) -> Result<(), Error> {
        Ok(())
    }
    fn v_overrides(&mut self, _words: &[u64]) -> Vec<(usize, i8)> {
        Vec::new()
    }
    fn send_v(
        &mut self,
        channel: &mut ProverChannel,
        commitment: &CommittedGroup<PcsPrime>,
    ) -> Result<(), AkitaError> {
        P::send_v(channel, commitment)
    }
    fn send_clear(
        &self,
        channel: &mut ProverChannel,
        sums: &[i128; DEGREE],
        target: Ext6,
        _records: usize,
    ) -> Result<ClearQuotients, Error> {
        let clear = ClearQuotients(clear_quotients(sums, target).ok_or(Error::InvalidProof)?);
        send_clear_for::<P>(clear, channel).map_err(map_akita)?;
        Ok(clear)
    }
    fn after_clear(&self, _channel: &ProverChannel) {}
    fn arithmetic(&self) -> Self::Arithmetic;
    fn sampler(&self, claim: &mut Ext2) -> Self::Sampler;
    fn prepare_table(&mut self, _records: usize, _words: &mut [u64]) {}
    fn bit_test(
        &mut self,
        points: &LinearPoints,
        targets: &mut P::Linear<Ext2>,
        records: usize,
        g: &[u64],
        channel: &ProverChannel,
    ) -> Self::Bits;
    fn after_bit_test(&self, _records: usize, _channel: &ProverChannel) {}
    fn opening_values(&self, openings: &BitTestOpenings) -> (Ext2, Ext2) {
        (-openings.g_value, -openings.v_value)
    }
    fn open(
        &self,
        pcs: &P::Backend,
        profile: &P::Catalog,
        openings: Openings<'_>,
    ) -> Result<(), AkitaError> {
        P::open(pcs, profile, openings)
    }
}

impl StageObserver for NoHooks {
    type Session = BoundSession;
    type Diagnostics = ();
    fn prove_native<P: dovetail_types::ParamSet, const K: usize, const C: usize>(
        channel: &mut ProverSession,
        packed_keys: Vec<u8>,
        record_keys: &[usize],
        witness: &ArithmeticWitness<'_>,
        hooks: impl NativeHooks,
    ) -> Result<NativeRoundOutput<Self::Diagnostics>, AkitaError> {
        prove_native_sumcheck_for::<P, K, C>(channel, packed_keys, record_keys, witness, hooks)
    }
}

// Production and observed batches differ only in their stage observers.
// Both commit the original witness and finish the hash before native rounds.
impl<P, O> StageHooks<P> for O
where
    P: HashProver + OpeningSet,
    O: StageObserver + HashHooks + NativeHooks + ArithmeticHooks + SamplerHooks,
{
    type Observer = Self;
    type Witness = ();
    type G = ();
    type Hash = HashOutput<P>;
    type Native = Self;
    type Arithmetic = Self;
    type Sampler = Self;
    type Bits = NoHooks;
    fn prepare_witness(&mut self, _: &Batch, _: usize, _: &mut PackedWitness<P>, _: &mut [u64]) {}
    fn g_overrides(&mut self, _: &[u64]) {}
    fn commit_g(
        &self,
        pcs: &P::Backend,
        profile: &P::Catalog,
        words: Arc<Vec<u64>>,
        (): (),
    ) -> Result<Commitment, AkitaError> {
        P::commit_g(pcs, profile, words)
    }
    fn start_hash(
        &self,
        channel: &mut ProverChannel,
        source: P::Source,
        bytes: Vec<u8>,
        g: &[u64],
        records: usize,
    ) -> Result<HashOutput<P>, Error> {
        prove_hash_and_bridge_for::<P, O::Session>(channel, source, bytes, g, records, *self)
            .map_err(map_akita)
    }
    fn finish_hash(
        &self,
        stage: HashOutput<P>,
        _: &mut ProverChannel,
        _: &[u64],
        _: usize,
    ) -> Result<HashOutput<P>, Error> {
        Ok(stage)
    }
    fn native(&self) -> Self {
        *self
    }
    fn arithmetic(&self) -> Self {
        *self
    }
    fn sampler(&self, _: &mut Ext2) -> Self {
        *self
    }
    fn bit_test(
        &mut self,
        _: &LinearPoints,
        _: &mut P::Linear<Ext2>,
        _: usize,
        _: &[u64],
        _: &ProverChannel,
    ) -> Self::Bits {
        NoHooks
    }
}
