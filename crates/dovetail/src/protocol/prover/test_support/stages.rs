use super::super::{clear_quotients, hash_stage, ClearQuotients, Error, Ext6, DEGREE};
use super::{ArithmeticFault, HashFault, NativeFault, ProverAttack, SamplerFault};
use crate::params::ParamSet;
use crate::protocol::hash_stage::HashProver;
use dovetail_mldsa::ParameterSet;
use dovetail_proof::transcript::ProverChannel;

#[allow(
    clippy::large_enum_variant,
    reason = "keep the deferred source inline without a test-only allocation"
)]
pub(in super::super) enum HashStage<P: HashProver> {
    Complete(P::HashProof, hash_stage::BridgeResult),
    Deferred(P::Source, Vec<u8>),
}

pub(in super::super) fn prove_hash<P: HashProver>(
    channel: &mut ProverChannel,
    hash_source: P::Source,
    g_commitment_bytes: Vec<u8>,
    g_arc: &[u64],
    records: usize,
    hash_fault: HashFault,
) -> Result<(P::HashProof, hash_stage::BridgeResult), Error> {
    let hash_stage_base_off = channel.narg_string().len();
    let (hp, br) = hash_stage::prove_hash_and_bridge_for::<P, hash_stage::BoundSession>(
        channel,
        hash_source,
        g_commitment_bytes,
        g_arc,
        records,
        hash_fault,
    )
    .map_err(super::super::map_akita)?;
    hash_stage::record_hash_stage_offsets(hash_stage_base_off, channel.narg_string().len());

    Ok((hp, br))
}

impl ProverAttack {
    pub(in super::super) fn hash_fault<P: ParamSet>(&self) -> HashFault {
        match *self {
            ProverAttack::FlipHashSourceBitCommitted
            | ProverAttack::FalseHighPartW1Bit
            | ProverAttack::FalseHighPartW1BitAtRow(_)
            | ProverAttack::FalseSamplerDrawByte
            | ProverAttack::WrongHashStageMu => HashFault::SkipBridgeParityCheck,
            ProverAttack::FalseSamplerDrawByteFromSlot(_) if P::SET != ParameterSet::MlDsa44 => {
                HashFault::SkipBridgeParityCheck
            }
            ProverAttack::FlipFillerBitCommitted { slice, .. } if slice < P::LAYOUT.h_slices => {
                HashFault::SkipBridgeParityCheck
            }
            ProverAttack::Hash(f) => f,
            _ => HashFault::None,
        }
    }

    pub(in super::super) fn native_fault(&self) -> NativeFault {
        match *self {
            ProverAttack::Native(f) => f,
            ProverAttack::FalseZCoefficient
            | ProverAttack::FalseZAtRecord(_)
            | ProverAttack::FalseZAtColumn(_)
            | ProverAttack::FalseUseHintBit
            | ProverAttack::FalseUseHintBitAtRow(_)
            | ProverAttack::FalseUseHintStepAgainstSign
            | ProverAttack::FalseUseHintStepAgainstSignAtRow(_)
            | ProverAttack::FalseHighPartW1Bit
            | ProverAttack::FalseHighPartW1BitAtRow(_) => NativeFault::AllowUnsatisfied,
            _ => NativeFault::None,
        }
    }

    pub(in super::super) fn arithmetic_fault(&self) -> ArithmeticFault {
        match *self {
            ProverAttack::Arithmetic(f) => f,
            // The shifted residue lies outside the centered range, inside its 23 bits.
            ProverAttack::ShiftResidueByQ => ArithmeticFault::AllowUncenteredResidue,
            // At wide sets the prover's record projection checks that a nonzero hint
            // step agrees with its sign bit; let this attack reach the verifier.
            ProverAttack::FalseUseHintStepAgainstSign
            | ProverAttack::FalseUseHintStepAgainstSignAtRow(_) => {
                ArithmeticFault::AllowHintStepAgainstSign
            }
            ProverAttack::ForgedSamplerChallengeClaim => ArithmeticFault::PerturbSc,
            _ => ArithmeticFault::None,
        }
    }

    pub(in super::super) fn sampler_fault<P: ParamSet>(&self) -> SamplerFault {
        match *self {
            ProverAttack::Sampler(f) => f,
            ProverAttack::FalseSamplerColumnCommitted
            | ProverAttack::ForgedSamplerChallengeClaim => SamplerFault::AllowFalseWitness,
            ProverAttack::FalseSamplerColumnCommittedAtSlot(_)
                if P::SET != ParameterSet::MlDsa44 =>
            {
                SamplerFault::AllowFalseWitness
            }
            _ => SamplerFault::None,
        }
    }

    pub(in super::super) fn prepare_clear(
        &self,
        sums: &[i128; DEGREE],
        target: Ext6,
        records: usize,
    ) -> Result<(ClearQuotients, bool), Error> {
        let q_arr = {
            let allow_indivisible_clear = matches!(
                *self,
                ProverAttack::Native(
                    NativeFault::AllowUnsatisfied
                        | NativeFault::PerturbTerminal(_)
                        | NativeFault::PerturbRoundC0(_)
                        | NativeFault::PerturbWideEval(_)
                        | NativeFault::CheatNonVanishingGrid(_)
                        | NativeFault::WrongResidueClassWeight(_)
                        | NativeFault::ShiftTerminalInKernel
                ) | ProverAttack::FlipResidueBitConsistent
                    | ProverAttack::FalseZCoefficient
                    | ProverAttack::FalseZAtRecord(_)
                    | ProverAttack::FalseZAtColumn(_)
                    | ProverAttack::FalseUseHintBit
                    | ProverAttack::FalseUseHintBitAtRow(_)
                    | ProverAttack::FalseUseHintStepAgainstSign
                    | ProverAttack::FalseUseHintStepAgainstSignAtRow(_)
                    | ProverAttack::FalseHighPartW1Bit
                    | ProverAttack::FalseHighPartW1BitAtRow(_)
            );
            match clear_quotients(sums, target) {
                Some(q_arr) => q_arr,
                None if allow_indivisible_clear => {
                    let t_words = target.words();
                    let q_128 = i128::from(dovetail_mldsa::params::Q);
                    core::array::from_fn(|t| ((sums[t] - i128::from(t_words[t])) / q_128) as i64)
                }
                None => return Err(Error::InvalidProof),
            }
        };
        let mut clear = ClearQuotients(q_arr);
        let neg_low_fault = match *self {
            ProverAttack::Native(NativeFault::PerturbClearQuotient { coordinate, delta }) => {
                clear.0[coordinate] += delta;
                false
            }
            ProverAttack::Native(NativeFault::ClearQuotientOverBound) => {
                clear.0[0] = i64::try_from(dovetail_mldsa_arith::quotient_bridge::quotient_bound(
                    records.ilog2(),
                ))
                .expect("fits i64")
                    + 1;
                false
            }
            ProverAttack::Native(NativeFault::NegativeClearLowWord) => true,
            _ => false,
        };
        Ok((clear, neg_low_fault))
    }
}
