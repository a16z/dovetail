use super::{BatchedReadCheckKernel, Stage2Challenges};
use akita_error::AkitaError;
use akita_transcript::ProtocolSiteId;
use dovetail_proof::{
    claims::{EvaluationClaim, PolynomialId},
    field::{Ext2, Fp},
    sumcheck::{
        prove_product, BorrowedExt2ProverChannel16, SumcheckKernel, SumcheckProverChannel,
        SumcheckShape, WorkedRounds,
    },
    transcript::{ProverSession, DRAW_KIND_EXTENSION},
    work::WorkClass,
};
use dovetail_protocol::sampler::{draw_site, read_check_id};
use dovetail_types::{labels::sampler_slot_label, ParamSet};

/// Statically dispatched operations for the sampler read and slot checks.
pub trait SamplerHooks: Copy {
    #[cfg(feature = "test-support")]
    fn event(self, _name: &'static str) {}

    fn read_claim(self, v: Ext2) -> Ext2 {
        v
    }
    fn prove_read_rounds<P: ParamSet>(
        self,
        channel: &mut ProverSession,
        batched: &mut BatchedReadCheckKernel<'_, P>,
        shape: SumcheckShape,
    ) -> Result<EvaluationClaim<Ext2>, AkitaError> {
        let mut sc_chan = BorrowedExt2ProverChannel16::new(channel, draw_site(1, 3, 0));
        let mut worked = WorkedRounds::new(&mut sc_chan, WorkClass::SamplerReduceRound);
        self.run_rounds(batched, &mut worked, 0, shape, read_check_id())
    }
    fn run_rounds<K: SumcheckKernel<Ext2>>(
        self,
        kernel: &mut K,
        worked: &mut impl SumcheckProverChannel<Ext2>,
        invocation: u32,
        shape: SumcheckShape,
        id: PolynomialId,
    ) -> Result<EvaluationClaim<Ext2>, AkitaError> {
        prove_product::<Fp, Ext2, _, _>(kernel, worked, invocation, shape, id)
    }
    fn check_final_memory<P: ParamSet>(
        self,
        c: Ext2,
        batched: &BatchedReadCheckKernel<'_, P>,
        a: &[Ext2],
        t: &[Ext2],
    ) {
        debug_assert_eq!(c, batched.read.final_memory_eval(a, t));
    }
    fn read_leaves(self, ra: Ext2, val: Ext2, c: Ext2) -> (Ext2, Ext2, Ext2) {
        (ra, val, c)
    }
    fn slot_label(self, selected: dovetail_mldsa::ParameterSet) -> &'static [u8] {
        sampler_slot_label(selected)
    }
    fn sign_claim(self, s: Ext2) -> Ext2 {
        s
    }
    fn mixer_sites(self) -> impl Iterator<Item = (ProtocolSiteId, u8)> {
        (0..7_u32).map(|round| (draw_site(2, 4, round), DRAW_KIND_EXTENSION))
    }
    fn stage2_leaf(self, _idx: usize, leaf: Ext2) -> Ext2 {
        leaf
    }
    fn check_slot<P: ParamSet>(
        self,
        _leaves: &[Ext2],
        _ch: &Stage2Challenges,
        _tau: &[Ext2],
        _t: &[Ext2],
    ) {
    }
}
