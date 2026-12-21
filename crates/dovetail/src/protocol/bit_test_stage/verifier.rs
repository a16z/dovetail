use super::{
    clear_bit_test_substage, test_support, BitTestOpenings, LinearPoints, ParamSet, ResidueTieInput,
};
use akita_error::AkitaError;
use dovetail_bit_test::engine::OUTPUTS;
use dovetail_proof::{
    field::{Ext2, Fp},
    transcript::{invalidate, VerifierSession},
};
use dovetail_protocol::bit_test::draw_batching_weights;
pub(super) use dovetail_verifier::bit_test::{at_least, eval_residue_tie_weight, filler_weight};
use dovetail_verifier::bit_test::{
    BitTest, Projection, ProjectionError, SumcheckError, TRACE_TARGET,
};
use test_support::set_bit_test_substage;

fn receive_outputs<P: ParamSet>(
    projection: &Projection<'_, P>,
    channel: &mut VerifierSession<'_>,
) -> Result<[Fp; OUTPUTS], AkitaError> {
    if let (skip_groups, true) = test_support::skip_norm_caps() {
        // Both mutation controls disable the word cap. Only one also
        // disables the group cap. Ordinary replay uses the production checks.
        use dovetail_bit_test::{engine, field::from_i64};
        use jolt_field::Zero;
        let mut bytes = [0_u8; OUTPUTS * 4];
        let (params, words) = projection.receive_words(channel, &mut bytes)?;
        let mut outputs = [Fp::zero(); OUTPUTS];
        for (slot, word) in outputs.iter_mut().zip(words) {
            *slot = from_i64(i64::from(word));
        }
        if !skip_groups {
            engine::check_outputs(params, &outputs).map_err(|_| {
                set_bit_test_substage("verify_bit_test_caps");
                invalidate(channel);
                AkitaError::InvalidProof
            })?;
        }
        return Ok(outputs);
    }

    projection.receive_outputs(channel).map_err(|error| {
        match error {
            ProjectionError::Receive(e) => return e,
            ProjectionError::WordCap => set_bit_test_substage("verify_bit_test_word_cap"),
            ProjectionError::GroupCap => set_bit_test_substage("verify_bit_test_caps"),
        }
        AkitaError::InvalidProof
    })
}

pub(crate) fn verify_bit_test_for<P: ParamSet, const N: usize>(
    channel: &mut VerifierSession<'_>,
    records: usize,
    points: &LinearPoints,
    targets: &P::Linear<Ext2>,
    residue_tie: &ResidueTieInput<'_>,
) -> Result<BitTestOpenings, AkitaError>
where
    P::Linear<Ext2>: Sync,
{
    let _span = tracing::info_span!(target: TRACE_TARGET, "dovetail.stage7_bit_test").entered();
    clear_bit_test_substage();
    let stage = BitTest::<P>::begin(channel, records, points, targets, residue_tie)?;
    let projection = test_support::draw_verify_seed(stage, channel)?;
    let outputs = receive_outputs(&projection, channel)?;
    let weights =
        draw_batching_weights::<P>(channel, || set_bit_test_substage("verify_bit_test_pow"))?;
    match projection.evaluate_sumcheck::<N>(channel, &outputs, weights) {
        Ok(openings) => Ok(openings),
        Err(SumcheckError::Decode(e)) => {
            set_bit_test_substage("verify_bit_test_decode");
            Err(e)
        }
        Err(SumcheckError::Work(e)) => {
            set_bit_test_substage("verify_bit_test_pow");
            Err(e)
        }
        Err(SumcheckError::Other(e)) => Err(e),
        Err(SumcheckError::Terminal(rejected)) if test_support::skip_terminal_eq() => {
            // Only the existing mutation control reconstructs PCS inputs
            // from a rejected transcript. Binding order is MSB first.
            let mut g_point = rejected.binding_point;
            g_point.reverse();
            let v_len = g_point.len() - P::LAYOUT.slice_bits + 1;
            Ok(BitTestOpenings {
                v_point: g_point[..v_len].to_vec(),
                g_point,
                g_value: rejected.g_g,
                v_value: rejected.g_v,
            })
        }
        Err(SumcheckError::Terminal(_)) => {
            set_bit_test_substage("verify_bit_test_terminal");
            invalidate(channel);
            Err(AkitaError::InvalidProof)
        }
    }
}
