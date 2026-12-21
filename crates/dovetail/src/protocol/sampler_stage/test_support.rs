use super::{draw_site, read_check_id, BatchedReadCheckKernel};
use crate::sampler_memory::slot_check::Stage2Challenges;
use crate::sampler_memory::{fixed_slot_terminal, layout::PieceLayout};
use akita_error::AkitaError;
use akita_transcript::ProtocolSiteId;
use dovetail_mldsa::ParameterSet;
use dovetail_proof::{
    claims::{EvaluationClaim, PolynomialId},
    field::{Ext2, Fp},
    sumcheck::{
        prove_product, replay_product, BorrowedExt2ProverChannel16, BorrowedProverChannel,
        BorrowedVerifierChannel, SumcheckKernel, SumcheckProverChannel, SumcheckShape,
        UnivariatePoly, WorkedRounds,
    },
    transcript::{ProverSession, VerifierSession, DRAW_KIND_EXTENSION},
    work::WorkClass,
};
use dovetail_types::labels::sampler_slot_label;
use jolt_field::{One, Zero};

/// Test-only kernel wrapper that adjusts the linear coefficient when a false
/// witness's round polynomial does not sum to `claim`, allowing the compressed
/// sum-check driver to emit a proof so the verifier's terminal check is tested.
#[cfg(all(test, feature = "prover"))]
struct ForgingKernel<'a, K>(&'a mut K);

#[cfg(all(test, feature = "prover"))]
impl<K: SumcheckKernel<Ext2>> SumcheckKernel<Ext2> for ForgingKernel<'_, K> {
    fn num_rounds(&self) -> usize {
        self.0.num_rounds()
    }

    fn degree_bound(&self) -> usize {
        self.0.degree_bound()
    }

    fn input_claim(&self) -> Ext2 {
        self.0.input_claim()
    }

    fn round_polynomial(
        &mut self,
        round: usize,
        claim: Ext2,
    ) -> Result<UnivariatePoly<Ext2>, AkitaError> {
        let poly = self.0.round_polynomial(round, claim)?;
        let sum = poly.evaluate(Ext2::zero()) + poly.evaluate(Ext2::one());
        if sum == claim {
            return Ok(poly);
        }
        let mut coeffs = poly.coefficients().to_vec();
        if coeffs.len() < 2 {
            coeffs.resize(2, Ext2::zero());
        }
        coeffs[1] += claim - sum;
        Ok(UnivariatePoly::new(coeffs))
    }

    fn bind_challenge(&mut self, round: usize, challenge: Ext2) -> Result<(), AkitaError> {
        self.0.bind_challenge(round, challenge)
    }

    fn finish(&mut self) -> Result<(), AkitaError> {
        self.0.finish()
    }
}

/// Test-only fault injection for sampler Stage 1c & Stage 2 refusal tests.
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(
    not(feature = "test-hooks"),
    expect(
        dead_code,
        reason = "only the cross-crate refusal suite constructs some variants"
    )
)]
pub(crate) enum SamplerFault {
    #[default]
    None,
    AllowFalseWitness,
    PerturbVr,
    PerturbRa,
    PerturbVal,
    PerturbC,
    PerturbSPrime,
    PerturbStage2Leaf(usize),
    /// Permute the Stage 2 7-mixer prebound site list before work.
    WrongSevenMixerList,
    /// Use the legacy 32-byte borrowed sumcheck channel on Stage 1c rounds.
    UseOldBorrowedCodec,
    SecondEvent(ParameterSet),
}

impl super::SamplerHooks for SamplerFault {
    fn event(self, name: &'static str) {
        crate::protocol::prover::event(name);
    }

    fn read_claim(self, v_r: Ext2) -> Ext2 {
        if matches!(self, Self::PerturbVr) {
            v_r + Ext2::one()
        } else {
            v_r
        }
    }

    fn prove_read_rounds<P: super::ParamSet>(
        self,
        channel: &mut ProverSession,
        batched: &mut BatchedReadCheckKernel<'_, P>,
        s1_shape: SumcheckShape,
    ) -> Result<EvaluationClaim<Ext2>, AkitaError> {
        if matches!(self, Self::UseOldBorrowedCodec) {
            let mut sc_chan = BorrowedProverChannel::<Fp, Ext2>::new(channel, draw_site(1, 3, 0));
            let mut worked = WorkedRounds::new(&mut sc_chan, WorkClass::SamplerReduceRound);
            prove_product::<Fp, Ext2, _, _>(batched, &mut worked, 0, s1_shape, read_check_id())
        } else {
            let mut sc_chan = BorrowedExt2ProverChannel16::new(channel, draw_site(1, 3, 0));
            let mut worked = WorkedRounds::new(&mut sc_chan, WorkClass::SamplerReduceRound);
            self.run_rounds(batched, &mut worked, 0, s1_shape, read_check_id())
        }
    }

    fn run_rounds<K: SumcheckKernel<Ext2>>(
        self,
        kernel: &mut K,
        worked: &mut impl SumcheckProverChannel<Ext2>,
        invocation: u32,
        shape: SumcheckShape,
        id: PolynomialId,
    ) -> Result<EvaluationClaim<Ext2>, AkitaError> {
        if matches!(self, Self::AllowFalseWitness) {
            let mut forging = ForgingKernel(kernel);
            prove_product::<Fp, Ext2, _, _>(&mut forging, worked, invocation, shape, id)
        } else {
            prove_product::<Fp, Ext2, _, _>(kernel, worked, invocation, shape, id)
        }
    }

    fn check_final_memory<P: super::ParamSet>(
        self,
        c_eval: Ext2,
        batched: &BatchedReadCheckKernel<'_, P>,
        r_a: &[Ext2],
        r_t: &[Ext2],
    ) {
        if !matches!(self, Self::AllowFalseWitness) {
            debug_assert_eq!(c_eval, batched.read.final_memory_eval(r_a, r_t));
        }
    }

    fn read_leaves(self, ra_eval: Ext2, val_eval: Ext2, c_eval: Ext2) -> (Ext2, Ext2, Ext2) {
        (
            if matches!(self, Self::PerturbRa) {
                ra_eval + Ext2::one()
            } else {
                ra_eval
            },
            if matches!(self, Self::PerturbVal) {
                val_eval + Ext2::one()
            } else {
                val_eval
            },
            if matches!(self, Self::PerturbC) {
                c_eval + Ext2::one()
            } else {
                c_eval
            },
        )
    }

    fn slot_label(self, selected: ParameterSet) -> &'static [u8] {
        sampler_slot_label(match self {
            Self::SecondEvent(set) => set,
            _ => selected,
        })
    }

    fn sign_claim(self, s_prime: Ext2) -> Ext2 {
        if matches!(self, Self::PerturbSPrime) {
            s_prime + Ext2::one()
        } else {
            s_prime
        }
    }

    fn mixer_sites(self) -> impl Iterator<Item = (ProtocolSiteId, u8)> {
        mixer_sites(matches!(self, Self::WrongSevenMixerList))
    }

    fn stage2_leaf(self, idx: usize, leaf: Ext2) -> Ext2 {
        if matches!(self, Self::PerturbStage2Leaf(k) if k == idx) {
            leaf + Ext2::one()
        } else {
            leaf
        }
    }

    // The independent evaluator is only compiled by the ML-DSA-44 package.
    fn check_slot<P: super::ParamSet>(
        self,
        leaves: &[Ext2],
        ch: &Stage2Challenges,
        r_s_tau: &[Ext2],
        r_s_t: &[Ext2],
    ) {
        let direct = crate::sampler_memory::slot_check::evaluate_stage2_summand::<P>(
            &PieceLayout::two_bit(),
            leaves,
            ch,
            r_s_tau,
            r_s_t,
        );
        let fixed = fixed_slot_terminal::<P>(
            leaves.try_into().unwrap(),
            &ch.r_a,
            &ch.r_prime_slot,
            &ch.r_t,
            &ch.r_read_slot,
            &ch.r_read_record,
            &ch.rho,
            &ch.r_e,
            &ch.r_c_slot,
            &ch.r_c_record,
            ch.alpha_addr,
            ch.alpha_c1,
            ch.alpha_c2,
            ch.alpha_sign,
            ch.alpha_read,
            ch.beta_val,
            ch.beta_final,
            ch.gamma_prod.as_slice().try_into().unwrap(),
            r_s_tau,
            r_s_t,
        );
        assert_eq!(fixed, direct);
    }
}

fn mixer_sites(wrong_order: bool) -> impl Iterator<Item = (ProtocolSiteId, u8)> {
    let mixer_order: [u32; 7] = if wrong_order {
        [1, 0, 2, 3, 4, 5, 6]
    } else {
        [0, 1, 2, 3, 4, 5, 6]
    };
    mixer_order
        .into_iter()
        .map(|round| (draw_site(2, 4, round), DRAW_KIND_EXTENSION))
}

#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SamplerCodec {
    #[default]
    Ext2Bytes16,
    BorrowedBytes32,
}

#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SamplerVerifyMutations {
    pub wrong_seven_mixer_list: bool,
    pub codec: SamplerCodec,
}

#[cfg(all(test, feature = "prover"))]
std::thread_local! {
    static SAMPLER_VERIFY_MUTATIONS: std::cell::Cell<SamplerVerifyMutations> =
        const { std::cell::Cell::new(SamplerVerifyMutations {
            wrong_seven_mixer_list: false,
            codec: SamplerCodec::Ext2Bytes16,
        }) };
}

impl SamplerVerifyMutations {
    pub(super) fn current() -> Self {
        SAMPLER_VERIFY_MUTATIONS.with(std::cell::Cell::get)
    }

    pub(super) fn replay_read_rounds(
        self,
        channel: &mut VerifierSession<'_>,
        s1_shape: SumcheckShape,
        s1_input: Ext2,
    ) -> Result<EvaluationClaim<Ext2>, AkitaError> {
        if self.codec == SamplerCodec::BorrowedBytes32 {
            let mut sc_chan = BorrowedVerifierChannel::<Fp, Ext2>::new(channel, draw_site(1, 3, 0));
            let mut worked = WorkedRounds::new(&mut sc_chan, WorkClass::SamplerReduceRound);
            replay_product::<Fp, Ext2, _>(&mut worked, 0, s1_shape, read_check_id(), s1_input)
        } else {
            dovetail_verifier::sampler::replay_read_rounds(channel, s1_shape, s1_input)
        }
    }

    pub(super) fn bind_mixers(self, channel: &mut VerifierSession<'_>) -> Result<(), AkitaError> {
        dovetail_proof::transcript::bind_draw_list(
            channel,
            mixer_sites(self.wrong_seven_mixer_list),
        )
    }
}

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) fn with_sampler_verify_mutations<R>(
    mutations: SamplerVerifyMutations,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(SamplerVerifyMutations);
    impl Drop for Reset {
        fn drop(&mut self) {
            SAMPLER_VERIFY_MUTATIONS.with(|slot| slot.set(self.0));
        }
    }
    let prev = SAMPLER_VERIFY_MUTATIONS.with(|slot| slot.replace(mutations));
    let _guard = Reset(prev);
    f()
}

/// Walk the emitted arithmetic and sampler stream bytes between `arithmetic_start` and
/// `seed_nonce`, returning the byte offsets of Stage 1c round-0 work and Stage 2
/// round-0 work.
#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(in crate::protocol) fn sampler_work_offsets<P: super::ParamSet>(
    stream: &[u8],
    records: usize,
    arithmetic_start: usize,
    seed_nonce: usize,
) -> (usize, usize) {
    use super::{
        ADDRESS_VARIABLES, COUNTER_BITS, NUM_PRODUCTS, STAGE1_DEGREE, STAGE2_DEGREE,
        TOTAL_STAGE2_COLS,
    };
    let next_leb = |mut at: usize| -> usize {
        loop {
            let b = stream[at];
            at += 1;
            if b < 128 {
                return at;
            }
        }
    };
    let skip_nonces = |mut at: usize, count: usize| -> usize {
        for _ in 0..count {
            at = next_leb(at);
        }
        at
    };
    let n = records.ilog2() as usize;
    let arithmetic_rounds = 8 + P::BLOCK_VARIABLES + n;
    let arithmetic_leaves = 5 + P::HIGH_PLANES;

    // Record and row draws, both claims, then UseHint point and scalars.
    let mut at = skip_nonces(arithmetic_start, n + 6);
    at += 32;
    at = skip_nonces(at, arithmetic_rounds + 2);
    for _ in 0..arithmetic_rounds {
        at += 64;
        at = next_leb(at);
    }
    at += arithmetic_leaves * 16;

    // Read points, v_r, then beta_b.
    at = skip_nonces(at, P::SAMPLER_SLOT_BITS + n);
    at += 16;
    at = next_leb(at);
    let s1_rounds = P::SAMPLER_SLOT_BITS + ADDRESS_VARIABLES + n;
    let mut s1_round0_work = 0;
    for round in 0..s1_rounds {
        at += STAGE1_DEGREE * 16;
        if round == 0 {
            s1_round0_work = at;
        }
        at = next_leb(at);
    }
    at += 3 * 16; // ra, val, c

    // Sign point, s_prime, both zero-check points, mixer group and products.
    at = skip_nonces(at, COUNTER_BITS);
    at += 16;
    at = skip_nonces(at, P::SAMPLER_SLOT_BITS + n + 1 + NUM_PRODUCTS);
    let s2_rounds = P::SAMPLER_SLOT_BITS + n;
    let mut s2_round0_work = 0;
    for round in 0..s2_rounds {
        at += STAGE2_DEGREE * 16;
        if round == 0 {
            s2_round0_work = at;
        }
        at = next_leb(at);
    }
    at += TOTAL_STAGE2_COLS * 16;
    assert_eq!(
        at, seed_nonce,
        "sampler stream walk must land on projection seed"
    );
    (s1_round0_work, s2_round0_work)
}
