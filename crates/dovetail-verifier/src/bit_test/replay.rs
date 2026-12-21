use super::{
    compute_residue_tie_targets, eval_linear_weight_at_point_h_masked, eval_residue_tie_weight,
    filler_weight,
};
use crate::arithmetic::receive_ext2;
use akita_error::AkitaError;
use dovetail_bit_test::{
    engine::{self, Parameters, OUTPUTS},
    field::from_i64,
};
use dovetail_proof::parallel::{has_parallel_verifier_workers, join_verifier};
use dovetail_proof::{
    field::{Ext2, Fp},
    transcript::{
        absorb_event, bind_draw_list, challenge_extension_prebound, exchange_bytes, invalidate,
        VerifierSession, WorkChannel, DRAW_KIND_EXTENSION,
    },
    work::WorkClass,
};
use dovetail_protocol::{
    bit_test::{
        bind_projection_seed, bit_test_header, bit_test_site, draw_batching_weights,
        draw_seed_after_work, filler_windows, word_in_range, BatchingWeights, BitTestOpenings,
        ResidueTieInput,
    },
    claims::{eq_at_index_lsb, split_binding_point, LinearPoints},
};
use dovetail_types::{
    labels::{
        bit_test_header_label, bit_test_terminal_label, projection_output_label,
        projection_seed_label,
    },
    ParamSet, MAX_RECORDS,
};
use jolt_field::{One, Zero};

pub const TRACE_TARGET: &str = "dovetail::protocol::bit_test_stage";

pub enum ProjectionError {
    Receive(AkitaError),
    WordCap,
    GroupCap,
}

pub enum SumcheckError {
    Decode(AkitaError),
    Work(AkitaError),
    Other(AkitaError),
    Terminal(RejectedTerminal),
}

impl From<AkitaError> for SumcheckError {
    fn from(error: AkitaError) -> Self {
        Self::Other(error)
    }
}

/// Replay the bit test and the batched sum-check over F1..F8,
/// six second-reduction residue ties and 160 projection rows
/// with F8 masked strictly to the live hash slices.
pub fn verify_bit_test_for<P: ParamSet, const N: usize>(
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
    let stage = BitTest::<P>::begin(channel, records, points, targets, residue_tie)?;
    bind_projection_seed(channel)?;
    channel.work(WorkClass::ProjectionSeed.bits())?;
    let projection = stage.draw_after_work(channel)?;
    // 2. Receive 160 projection outputs (640 B) and check word and group squared norm caps.
    let outputs = projection
        .receive_outputs(channel)
        .map_err(|error| match error {
            ProjectionError::Receive(e) => e,
            ProjectionError::WordCap | ProjectionError::GroupCap => AkitaError::InvalidProof,
        })?;

    // 3. Batch the selected linear claims, six residue ties and 160 projection rows.
    let weights = draw_batching_weights::<P>(channel, || {})?;
    projection.replay_sumcheck::<N>(channel, &outputs, weights)
}

/// Admitted dimensions and claims stay paired across projection receipt.
pub struct BitTest<'a, P: ParamSet> {
    params: Parameters,
    log_records: usize,
    points: &'a LinearPoints,
    targets: &'a P::Linear<Ext2>,
    residue_tie: &'a ResidueTieInput<'a>,
}

impl<'a, P: ParamSet> BitTest<'a, P> {
    pub fn begin(
        channel: &mut VerifierSession<'_>,
        records: usize,
        points: &'a LinearPoints,
        targets: &'a P::Linear<Ext2>,
        residue_tie: &'a ResidueTieInput<'a>,
    ) -> Result<Self, AkitaError> {
        let layout = &P::LAYOUT;
        if !records.is_power_of_two()
            || records > MAX_RECORDS
            || residue_tie.record_weights.len() != records
            || points.r_j.len() != P::BLOCK_VARIABLES
            || points.r_s_tau.len() != P::SAMPLER_SLOT_BITS
            || points.r_h.len() != P::HASH_RECORD_VARIABLES + records.ilog2() as usize
        {
            invalidate(channel);
            return Err(AkitaError::InvalidProof);
        }
        let log_records = records.ilog2() as usize;
        let log_n = layout.log_n(log_records);
        let params =
            Parameters::new(log_n).map_err(|_| AkitaError::InvalidSetup("bit_test size".into()))?;

        let header = bit_test_header::<P>(records, &params);
        absorb_event(channel, bit_test_header_label(P::SET), &header)?;

        // 1. Draw BitTest projection seed AFTER G, V, and all upstream claims are bound.
        absorb_event(channel, projection_seed_label(P::SET), &[])?;

        Ok(Self {
            params,
            log_records,
            points,
            targets,
            residue_tie,
        })
    }

    /// Read the prebound coordinates after projection work. Keep the draw
    /// with the admitted claims so receipt and evaluation use the same seed.
    pub fn draw_after_work(
        self,
        channel: &mut VerifierSession<'_>,
    ) -> Result<Projection<'a, P>, AkitaError> {
        Ok(Projection {
            stage: self,
            seed: draw_seed_after_work(channel)?,
        })
    }
}

pub struct Projection<'a, P: ParamSet> {
    stage: BitTest<'a, P>,
    seed: [u8; 32],
}

impl<P: ParamSet> Projection<'_, P> {
    /// Check the seed and receive the words under the same parameters used for the caps.
    pub fn receive_words<'b>(
        &self,
        channel: &mut VerifierSession<'_>,
        bytes: &'b mut [u8; OUTPUTS * 4],
    ) -> Result<(&Parameters, impl Iterator<Item = i32> + 'b), AkitaError> {
        dovetail_bit_test::packed_projection::check_seeded_projection(
            &self.stage.params.config,
            &self.seed,
            engine::SAMPLER,
        )
        .map_err(|_| {
            invalidate(channel);
            AkitaError::InvalidProof
        })?;

        absorb_event(channel, projection_output_label(P::SET), &[])?;
        exchange_bytes(channel, bytes)?;
        Ok((
            &self.stage.params,
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes),
        ))
    }

    /// Enforce both caps before drawing any batching weights. Report which
    /// cap failed even though both failures invalidate the same session.
    pub fn receive_outputs(
        &self,
        channel: &mut VerifierSession<'_>,
    ) -> Result<[Fp; OUTPUTS], ProjectionError> {
        let mut bytes = [0_u8; OUTPUTS * 4];
        let (params, words) = self
            .receive_words(channel, &mut bytes)
            .map_err(ProjectionError::Receive)?;
        let mut outputs = [Fp::zero(); OUTPUTS];
        for (slot, word) in outputs.iter_mut().zip(words) {
            if !word_in_range(word, params.cap) {
                invalidate(channel);
                return Err(ProjectionError::WordCap);
            }
            *slot = from_i64(i64::from(word));
        }
        engine::check_outputs(params, &outputs).map_err(|_| {
            invalidate(channel);
            ProjectionError::GroupCap
        })?;
        Ok(outputs)
    }

    /// Reject a terminal mismatch on this session before releasing either opening.
    pub fn replay_sumcheck<const N: usize>(
        self,
        channel: &mut VerifierSession<'_>,
        outputs: &[Fp; OUTPUTS],
        weights: BatchingWeights<P>,
    ) -> Result<BitTestOpenings, AkitaError>
    where
        P::Linear<Ext2>: Sync,
    {
        self.evaluate_sumcheck::<N>(channel, outputs, weights)
            .map_err(|error| match error {
                SumcheckError::Decode(e) | SumcheckError::Work(e) | SumcheckError::Other(e) => e,
                SumcheckError::Terminal(_) => {
                    invalidate(channel);
                    AkitaError::InvalidProof
                }
            })
    }

    /// Retain the failure stage for diagnostic replay. A terminal mismatch is
    /// an error here too. The caller must invalidate the session on that error.
    pub fn evaluate_sumcheck<const N: usize>(
        self,
        channel: &mut VerifierSession<'_>,
        outputs: &[Fp; OUTPUTS],
        weights: BatchingWeights<P>,
    ) -> Result<BitTestOpenings, SumcheckError>
    where
        P::Linear<Ext2>: Sync,
    {
        let Self { stage, seed } = self;
        let BitTest {
            params,
            log_records,
            points,
            targets,
            residue_tie,
        } = stage;
        let layout = &P::LAYOUT;
        let log_n = params.log_n;
        let windows = &const { filler_windows::<P, N>() };
        let BatchingWeights {
            beta,
            beta_res,
            lambda,
        } = weights;
        let record_weights = residue_tie.record_weights;
        let res_targets =
            compute_residue_tie_targets(record_weights, residue_tie.target, residue_tie.clear);

        let mut running_claim = engine::output_claim(outputs, &lambda).map_err(|_| {
            invalidate(channel);
            AkitaError::InvalidProof
        })?;
        for (&b, &t) in beta.as_ref().iter().zip(targets.as_ref()) {
            running_claim += b * t;
        }
        for (&b, &t) in beta_res.iter().zip(&res_targets) {
            running_claim += b * t;
        }

        // 4. Replay d_U degree-2 sum-check rounds.
        let mut binding_point = Vec::with_capacity(log_n);
        for round in 0..log_n {
            let c0 = receive_ext2(channel).map_err(SumcheckError::Decode)?;
            let c2 = receive_ext2(channel).map_err(SumcheckError::Decode)?;
            let c1 = running_claim - c0 - c0 - c2;
            let site = bit_test_site(3, round as u32);
            bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
            channel
                .work(WorkClass::ArithmeticAndBitTestRound.bits())
                .map_err(SumcheckError::Work)?;
            let r = challenge_extension_prebound(channel, site)?;
            running_claim = c0 + r * (c1 + r * c2);
            binding_point.push(r);
        }

        // 5. Receive terminal (g_G, g_V) and evaluate the terminal equation.
        absorb_event(channel, bit_test_terminal_label(P::SET), &[])?;
        let g_g = receive_ext2(channel).map_err(SumcheckError::Decode)?;
        let g_v = receive_ext2(channel).map_err(SumcheckError::Decode)?;

        let (r_slice, r_t, r_i) = split_binding_point(layout, log_records, &binding_point);
        let eq_sv = eq_at_index_lsb(&r_slice[1..], layout.v_pair_index());
        let u_star = g_g + eq_sv * g_v;

        let projection =
            || engine::projection_weight_seeded(&params, seed, &binding_point, &lambda);
        let linear = || {
            eval_linear_weight_at_point_h_masked(layout, log_records, points, &beta, &binding_point)
        };
        let residue = || {
            eval_residue_tie_weight(
                layout,
                log_records,
                record_weights,
                &beta_res,
                &binding_point,
            )
        };

        let (proj_res, (linear_res, residue_weight)) = if has_parallel_verifier_workers() {
            join_verifier(projection, || join_verifier(linear, residue))
        } else {
            (projection(), (linear(), residue()))
        };
        let proj_weight = proj_res.map_err(|_| {
            invalidate(channel);
            AkitaError::InvalidProof
        })?;
        let linear_weight = linear_res.map_err(|_| {
            invalidate(channel);
            AkitaError::InvalidProof
        })?;
        let filler = filler_weight(windows, &r_slice, &r_i);
        let expected =
            u_star * (u_star - Ext2::one() + proj_weight + linear_weight + residue_weight + filler);

        if expected != running_claim {
            return Err(SumcheckError::Terminal(RejectedTerminal {
                binding_point,
                g_g,
                g_v,
            }));
        }

        // Convert the verified logical evaluations to PCS point order.
        let mut g_point = Vec::with_capacity(log_n);
        g_point.extend_from_slice(&r_i);
        g_point.extend_from_slice(&r_t);
        g_point.extend_from_slice(&r_slice);
        let mut v_point = Vec::with_capacity(r_i.len() + r_t.len() + 1);
        v_point.extend_from_slice(&r_i);
        v_point.extend_from_slice(&r_t);
        v_point.push(r_slice[0]);

        Ok(BitTestOpenings {
            g_point,
            g_value: g_g,
            v_point,
            v_value: g_v,
        })
    }
}

/// Transcript values in binding order for a failed terminal comparison.
pub struct RejectedTerminal {
    pub binding_point: Vec<Ext2>,
    pub g_g: Ext2,
    pub g_v: Ext2,
}
