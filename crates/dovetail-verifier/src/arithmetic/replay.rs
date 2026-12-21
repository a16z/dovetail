use super::{ArithmeticTerminal, PendingArithmeticCheck};
use akita_error::AkitaError;
use dovetail_mldsa_arith::quotient_bridge::ColumnWeights;
use dovetail_proof::{
    field::{decode_ext2, Ext2},
    transcript::{
        absorb_event, bind_draw_list, challenge_extension_prebound, exchange_bytes, invalidate,
        VerifierSession, WorkChannel, DRAW_KIND_EXTENSION,
    },
    work::WorkClass,
};
use dovetail_protocol::arithmetic::{
    arithmetic_site, compute_kappa_for, draw_ext2_vec_worked, draw_quartic,
    quotient_and_residue_offset, validate_columns, ArithmeticStageOutput,
};
use dovetail_types::{
    bit_table::layout::{COEFF_BITS, QUOTIENT_ROWS as LIVE_ROWS},
    labels::{arithmetic_leaves_label, arithmetic_start_label},
    ParamSet,
};
use jolt_field::Zero;

// Keep existing stage filters working after replay moved to dovetail-verifier.
const TRACE_TARGET: &str = "dovetail::protocol::arithmetic_stage";

/// Replay the combined first-reduction + `UseHint` sum-check on the verifier.
///
/// Use the nonzero power-of-two record count admitted by the profile for `P`
/// and the corresponding column weights.
pub fn verify_arithmetic_rounds_for<P: ParamSet, const H: usize>(
    channel: &mut VerifierSession<'_>,
    records: usize,
    col_weights: &ColumnWeights,
) -> Result<PendingArithmeticCheck<H>, AkitaError> {
    const {
        assert!(H == P::HIGH_PLANES);
    }
    let _span = tracing::info_span!(target: TRACE_TARGET, "dovetail.stage5_usehint").entered();
    let (rho, total_rounds) = draw_record_point::<P>(channel, records, col_weights)?;
    let (rho_r, tau_f7) = receive_row_claim(channel)?;
    let s_c = receive_ext2(channel)?;
    let r_uh = draw_usehint_point(channel, total_rounds)?;
    let varsigma = challenge_extension_prebound(channel, arithmetic_site(4, 0))?;
    let mut rounds = QuarticRounds::start::<P>(channel, col_weights, rho, rho_r, tau_f7, s_c)?;
    for round in 0..total_rounds {
        let polynomial = rounds.receive(channel)?;
        let r = draw_quartic(channel, round)?;
        rounds.bind(&polynomial, r);
    }
    let (output, terminal) = rounds.receive_leaves::<P, H>(channel, r_uh, varsigma)?;
    Ok(PendingArithmeticCheck { output, terminal })
}

/// Start the reduction and derive the round count from the record dimension.
///
/// Use the nonzero power-of-two record count admitted by the profile for `P`
/// and the corresponding column weights.
pub fn draw_record_point<P: ParamSet>(
    channel: &mut VerifierSession<'_>,
    records: usize,
    col_weights: &ColumnWeights,
) -> Result<(Vec<Ext2>, usize), AkitaError> {
    validate_columns::<P>(records, col_weights)?;
    let log_records = records.ilog2() as usize;
    let total_rounds = P::CELL_VARIABLES + log_records;

    absorb_event(
        channel,
        arithmetic_start_label(P::SET),
        &(records as u64).to_le_bytes(),
    )?;
    let rho = draw_ext2_vec_worked(channel, 1, log_records, WorkClass::ArithmeticPoint)?;
    Ok((rho, total_rounds))
}

/// The row claim precedes the challenge claim and both precede the `UseHint` draws.
pub fn receive_row_claim(
    channel: &mut VerifierSession<'_>,
) -> Result<([Ext2; LIVE_ROWS], Ext2), AkitaError> {
    let rho_r_vec = draw_ext2_vec_worked(channel, 2, LIVE_ROWS, WorkClass::ArithmeticPoint)?;
    let rho_r: [Ext2; LIVE_ROWS] = rho_r_vec.try_into().expect("6 row weights");
    Ok((rho_r, receive_ext2(channel)?))
}

/// Draw the `UseHint` point and perform the work for the prebound varsigma draw.
pub fn draw_usehint_point(
    channel: &mut VerifierSession<'_>,
    total_rounds: usize,
) -> Result<Vec<Ext2>, AkitaError> {
    let r_uh = draw_ext2_vec_worked(channel, 3, total_rounds, WorkClass::UseHintPoint)?;
    bind_draw_list(channel, [(arithmetic_site(4, 0), DRAW_KIND_EXTENSION)])?;
    channel.work(WorkClass::UseHintScalar.bits())?;
    Ok(r_uh)
}

pub fn receive_ext2(channel: &mut VerifierSession<'_>) -> Result<Ext2, AkitaError> {
    let mut buf = [0_u8; 16];
    exchange_bytes(channel, &mut buf)?;
    decode_ext2(&buf).map_err(|_| {
        invalidate(channel);
        AkitaError::InvalidProof
    })
}

/// The combined reduction starts after the varsigma draw. Each quartic is
/// reconstructed against the claim from the preceding round.
pub struct QuarticRounds {
    rho: Vec<Ext2>,
    rho_r: [Ext2; LIVE_ROWS],
    tau_f7: Ext2,
    s_c: Ext2,
    alpha_uh: Ext2,
    running_claim: Ext2,
    challenges: Vec<Ext2>,
}

impl QuarticRounds {
    pub fn start<P: ParamSet>(
        channel: &mut VerifierSession<'_>,
        col_weights: &ColumnWeights,
        rho: Vec<Ext2>,
        rho_r: [Ext2; LIVE_ROWS],
        tau_f7: Ext2,
        s_c: Ext2,
    ) -> Result<Self, AkitaError> {
        bind_draw_list(channel, [(arithmetic_site(4, 1), DRAW_KIND_EXTENSION)])?;
        channel.work(WorkClass::UseHintScalar.bits())?;
        let alpha_uh = challenge_extension_prebound(channel, arithmetic_site(4, 1))?;
        let kappa = compute_kappa_for::<P>(col_weights, &rho_r);
        let j_rho = tau_f7 - quotient_and_residue_offset(&rho_r);
        let running_claim = j_rho - kappa - s_c;
        let total_rounds = P::CELL_VARIABLES + rho.len();
        Ok(Self {
            rho,
            rho_r,
            tau_f7,
            s_c,
            alpha_uh,
            running_claim,
            challenges: Vec::with_capacity(total_rounds),
        })
    }

    pub fn receive(&self, channel: &mut VerifierSession<'_>) -> Result<Quartic, AkitaError> {
        let c0 = receive_ext2(channel)?;
        let c2 = receive_ext2(channel)?;
        let c3 = receive_ext2(channel)?;
        let c4 = receive_ext2(channel)?;
        let c1 = self.running_claim - c0 - c0 - c2 - c3 - c4;
        Ok(Quartic([c0, c1, c2, c3, c4]))
    }

    pub fn bind(&mut self, polynomial: &Quartic, r: Ext2) {
        let Quartic([c0, c1, c2, c3, c4]) = *polynomial;
        self.running_claim = c0 + r * (c1 + r * (c2 + r * (c3 + r * c4)));
        self.challenges.push(r);
    }

    /// Attach the terminal leaves to the coefficient, block and record points.
    pub fn receive_leaves<P: ParamSet, const H: usize>(
        self,
        channel: &mut VerifierSession<'_>,
        r_uh: Vec<Ext2>,
        varsigma: Ext2,
    ) -> Result<(ArithmeticStageOutput<H>, ArithmeticTerminal), AkitaError> {
        let Self {
            rho,
            rho_r,
            tau_f7,
            s_c,
            running_claim,
            alpha_uh,
            challenges,
        } = self;
        // The loop draws exactly P::CELL_VARIABLES + log_records challenges.
        let mut point = challenges.into_iter();
        let r_i = point.by_ref().take(COEFF_BITS).collect();
        let r_j = point.by_ref().take(P::BLOCK_VARIABLES).collect();
        let r_t = point.collect();

        absorb_event(channel, arithmetic_leaves_label(P::SET), &[])?;
        let mut f1_leaves = [Ext2::zero(); 5];
        let mut f2_leaves = [Ext2::zero(); H];
        for slot in f1_leaves.iter_mut().chain(&mut f2_leaves) {
            *slot = receive_ext2(channel)?;
        }

        Ok((
            ArithmeticStageOutput {
                rho,
                rho_r,
                tau_f7,
                s_c,
                r_i,
                r_j,
                r_t,
                f1_leaves,
                f2_leaves,
            },
            ArithmeticTerminal {
                running_claim,
                r_uh,
                varsigma,
                alpha_uh,
            },
        ))
    }
}

/// Coefficients reconstructed before drawing the round challenge.
pub struct Quartic([Ext2; 5]);
