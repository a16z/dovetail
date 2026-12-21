use super::super::arithmetic_stage;
use super::super::test_support::{
    alter_witness, bit_test,
    commitment::Overrides,
    stages::{prove_hash, HashStage},
    AltHashSource, WitnessOverrides,
};
use super::super::{
    binding, bit_test_stage, note_transcript_event, ArithmeticFault, BitTestFault, NativeFault,
    ProverAttack, SamplerFault, LAST_V_AND_CLEAR_OFFSETS,
};
use super::super::{map_akita, ClearQuotients, Error, Ext2, Ext6, DEGREE};
use super::{hash_stage, ArithmeticWitness, HashProver, NoHooks, OpeningSet, StageHooks};
use crate::bit_table::claims::LinearPoints;
use crate::params::{MlDsa44, MlDsa65, MlDsa87};
use crate::protocol::bit_test_stage::BitTestOpenings;
use crate::sampler_memory::witness::PackedWitness;
use akita_error::AkitaError;
use akita_types::CommittedGroup;
use dovetail_mldsa::ParameterSet;
use dovetail_mldsa_arith::quotient_bridge::ColumnWeights;
use dovetail_proof::field::PcsPrime;
use dovetail_proof::transcript::ProverChannel;
use dovetail_prover::opening::Group as Commitment;
use dovetail_prover::{arithmetic::QuotientAndResidueSlices as Slices, opening::Openings};
use dovetail_tables::prover::batch::Batch;
use std::sync::Arc;

// Only concrete backends expose the test operations. Keep each paired with
// its own catalog without extending the production opening interface.
trait TestOpeningSet: OpeningSet {
    fn commit_with_overrides(
        pcs: &Self::Backend,
        profile: &Self::Catalog,
        words: Arc<Vec<u64>>,
        overrides: Overrides,
    ) -> Result<Commitment, AkitaError>;

    #[cfg(feature = "test-hooks")]
    fn open_independent(
        pcs: &Self::Backend,
        profile: &Self::Catalog,
        openings: Openings<'_>,
    ) -> Result<(), AkitaError>;
}

macro_rules! test_opening_set {
    ($marker:ty) => {
        impl TestOpeningSet for $marker {
            fn commit_with_overrides(
                pcs: &Self::Backend,
                profile: &Self::Catalog,
                words: Arc<Vec<u64>>,
                overrides: Overrides,
            ) -> Result<Commitment, AkitaError> {
                #[cfg(feature = "test-hooks")]
                if overrides.relaxed {
                    return pcs.commit_g_relaxed(profile, words, overrides.cells);
                }
                pcs.commit_g(profile, words, overrides.cells)
            }

            #[cfg(feature = "test-hooks")]
            fn open_independent(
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
                pcs.prove_opening_independent_root_row(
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
    };
}

test_opening_set!(MlDsa44);
test_opening_set!(MlDsa65);
test_opening_set!(MlDsa87);

#[derive(Default)]
pub(in crate::protocol::prover) struct TestHooks {
    attack: ProverAttack,
    hint_delta: i64,
    range_delta: i64,
    g_delta: Option<(usize, i64)>,
    v_delta: Option<(usize, i64)>,
    table_flip: Option<(usize, i64)>,
    v_start: usize,
    v_end: usize,
    bit_start: usize,
}
impl TestHooks {
    pub(in crate::protocol::prover) fn new(attack: ProverAttack) -> Self {
        Self {
            attack,
            ..Self::default()
        }
    }
}
impl<P: HashProver + TestOpeningSet + AltHashSource> StageHooks<P> for TestHooks
where
    P::Source: 'static,
{
    type Observer = NoHooks;
    type Witness = WitnessOverrides;
    type G = Overrides;
    type Hash = HashStage<P>;
    type Native = NativeFault;
    type Arithmetic = ArithmeticFault;
    type Sampler = SamplerFault;
    type Bits = BitTestFault;
    fn prepare_witness(
        &mut self,
        batch: &Batch,
        records: usize,
        sampler: &mut PackedWitness<P>,
        words: &mut [u64],
    ) -> WitnessOverrides {
        let overrides = alter_witness::<P>(&self.attack, batch, records, sampler, words);
        self.hint_delta = self.attack.alter_g::<P>(records, words);
        overrides
    }
    fn g_overrides(&mut self, words: &[u64]) -> Overrides {
        let overrides = self.attack.g_overrides(words);
        self.g_delta = overrides.delta;
        overrides
    }
    fn commit_g(
        &self,
        pcs: &P::Backend,
        profile: &P::Catalog,
        words: Arc<Vec<u64>>,
        overrides: Overrides,
    ) -> Result<Commitment, AkitaError> {
        P::commit_with_overrides(pcs, profile, words, overrides)
    }
    fn session(
        &self,
        session: Vec<u8>,
        records: usize,
        manifest: &[u8; 32],
        root: &[u8; 32],
    ) -> Vec<u8> {
        if let ProverAttack::SessionOfAnotherBuild(changed) = &self.attack {
            binding::session_statement_with(*changed, P::SET, records, manifest, root)
        } else {
            session
        }
    }
    fn hash_source(&self, source: P::Source) -> P::Source {
        if matches!(self.attack, ProverAttack::WrongHashStageMu) {
            P::alt_hash_source()
                .with(|slot| slot.borrow_mut().take())
                .expect("WrongHashStageMu requires with_alt_hash_source")
        } else {
            source
        }
    }
    fn start_hash(
        &self,
        channel: &mut ProverChannel,
        source: P::Source,
        bytes: Vec<u8>,
        g: &[u64],
        records: usize,
    ) -> Result<HashStage<P>, Error> {
        if matches!(self.attack, ProverAttack::OldOrderHashAfterNative) {
            return Ok(HashStage::Deferred(source, bytes));
        }
        let (proof, bridge) = prove_hash::<P>(
            channel,
            source,
            bytes,
            g,
            records,
            self.attack.hash_fault::<P>(),
        )?;
        Ok(HashStage::Complete(proof, bridge))
    }
    fn finish_hash(
        &self,
        stage: HashStage<P>,
        channel: &mut ProverChannel,
        g: &[u64],
        records: usize,
    ) -> Result<(P::HashProof, hash_stage::BridgeResult), Error> {
        match stage {
            HashStage::Complete(proof, bridge) => Ok((proof, bridge)),
            HashStage::Deferred(source, bytes) => prove_hash::<P>(
                channel,
                source,
                bytes,
                g,
                records,
                self.attack.hash_fault::<P>(),
            ),
        }
    }
    fn adjust_witness<'a>(
        &self,
        overrides: &'a WitnessOverrides,
        witness: &mut ArithmeticWitness<'a>,
    ) {
        witness.z = overrides.z.as_deref().unwrap_or(witness.z);
        witness.hints.step = overrides.step.as_deref().unwrap_or(witness.hints.step);
        witness.hints.high = overrides.high.as_deref().unwrap_or(witness.hints.high);
    }
    fn native(&self) -> NativeFault {
        self.attack.native_fault()
    }
    fn quotients<const C: usize, const G: i32>(
        &self,
        weights: &ColumnWeights,
        records: usize,
        witness: &ArithmeticWitness<'_>,
    ) -> Result<Slices, AkitaError> {
        match self.attack {
            ProverAttack::FalseUseHintStepAgainstSign
            | ProverAttack::FalseUseHintStepAgainstSignAtRow(_)
                if P::SET != ParameterSet::MlDsa44 =>
            {
                arithmetic_stage::compute_slices_for::<P, C, G>(
                    weights,
                    records,
                    *witness,
                    ArithmeticFault::AllowHintStepAgainstSign,
                )
            }
            _ => {
                arithmetic_stage::compute_slices_for::<P, C, G>(weights, records, *witness, NoHooks)
            }
        }
    }
    fn prepare_v(
        &mut self,
        records: usize,
        quots: &mut [i64],
        res: &mut [i32],
        words: &mut [u64],
    ) -> Result<(), Error> {
        self.range_delta = self.attack.alter_v::<P>(records, quots, res, words)?;
        Ok(())
    }
    fn v_overrides(&mut self, words: &[u64]) -> Vec<(usize, i8)> {
        let overrides = self.attack.v_overrides(words);
        self.v_delta = overrides.delta;
        overrides.cells
    }
    fn send_v(
        &mut self,
        channel: &mut ProverChannel,
        commitment: &CommittedGroup<PcsPrime>,
    ) -> Result<(), AkitaError> {
        self.v_start = channel.narg_string().len();
        <NoHooks as StageHooks<P>>::send_v(&mut NoHooks, channel, commitment)?;
        self.v_end = channel.narg_string().len();
        note_transcript_event("prover:commit-v");
        Ok(())
    }
    fn send_clear(
        &self,
        channel: &mut ProverChannel,
        sums: &[i128; DEGREE],
        target: Ext6,
        records: usize,
    ) -> Result<ClearQuotients, Error> {
        let (clear, negative) = self.attack.prepare_clear(sums, target, records)?;
        crate::protocol::native_sumcheck::send_for::<P>(clear, channel, negative)
            .map_err(map_akita)?;
        Ok(clear)
    }
    fn after_clear(&self, channel: &ProverChannel) {
        LAST_V_AND_CLEAR_OFFSETS
            .with(|slot| slot.set((self.v_start, self.v_end, channel.narg_string().len())));
        note_transcript_event("prover:clear-quotients");
    }
    fn arithmetic(&self) -> ArithmeticFault {
        self.attack.arithmetic_fault()
    }
    fn sampler(&self, claim: &mut Ext2) -> SamplerFault {
        if matches!(self.attack, ProverAttack::ForgedSamplerChallengeClaim) {
            *claim += <Ext2 as jolt_field::One>::one();
        }
        self.attack.sampler_fault::<P>()
    }
    fn prepare_table(&mut self, records: usize, words: &mut [u64]) {
        self.table_flip = self.attack.alter_bit_table_words::<P>(records, words);
    }
    fn bit_test(
        &mut self,
        points: &LinearPoints,
        targets: &mut P::Linear<Ext2>,
        records: usize,
        g: &[u64],
        channel: &ProverChannel,
    ) -> BitTestFault {
        self.attack
            .alter_targets::<P>(points, targets, self.hint_delta, self.range_delta);
        #[cfg(not(feature = "test-hooks"))]
        let _ = g;
        let fault = self.attack.bit_test_fault::<P>(
            records,
            #[cfg(feature = "test-hooks")]
            g,
        );
        self.bit_start = channel.narg_string().len();
        fault
    }
    fn after_bit_test(&self, records: usize, channel: &ProverChannel) {
        bit_test_stage::record_bit_test_offsets(
            self.bit_start,
            channel.narg_string(),
            P::LAYOUT.log_n(records.ilog2() as usize),
        );
    }
    fn opening_values(&self, openings: &BitTestOpenings) -> (Ext2, Ext2) {
        bit_test::opening_values(openings, self.g_delta, self.table_flip, self.v_delta)
    }
    fn open(
        &self,
        pcs: &P::Backend,
        profile: &P::Catalog,
        openings: Openings<'_>,
    ) -> Result<(), AkitaError> {
        #[cfg(feature = "test-hooks")]
        if matches!(self.attack, ProverAttack::IndependentRootRowOpening) {
            return P::open_independent(pcs, profile, openings);
        }
        P::open(pcs, profile, openings)
    }
}
