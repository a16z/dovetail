use super::{rounds::send_arithmetic_round, witness::ArithmeticWitness};
use akita_error::AkitaError;
use dovetail_mldsa::params::Q;
use dovetail_mldsa_arith::quotient_bridge::ColumnWeights;
use dovetail_proof::{
    field::Ext2,
    transcript::{challenge_extension_prebound, ProverSession},
};
use dovetail_protocol::arithmetic::{arithmetic_site, validate_columns};
use dovetail_types::{
    bit_table::layout::{QUOTIENT_ROWS as LIVE_ROWS, V_HALF_SHIFT},
    ParamSet,
};

const HALF_Q: u32 = (Q - 1) / 2;

/// Transcript observations are independent of the selected wire mutations.
pub trait ArithmeticObserver {
    fn event(&self, _name: &'static str) {}

    #[cfg(feature = "test-support")]
    fn check_fold<P: ParamSet>(
        &self,
        _limbs: [&[u32]; 4],
        _response: &[i32],
        _low: &[i32],
        _sums: ([u64; 4], [u64; 4]),
    ) -> Result<(), AkitaError> {
        Ok(())
    }
}

pub trait ArithmeticHooks: ArithmeticObserver + Copy + Sync + Send {
    fn valid_step(self, step: i8, sign: i8) -> bool {
        step == 0 || step == 2 * sign - 1
    }
    fn valid_residue(self, value: i32) -> bool {
        value.unsigned_abs() <= HALF_Q
    }

    fn validate<P: ParamSet>(
        self,
        records: usize,
        col_weights: &ColumnWeights,
        witness: &ArithmeticWitness<'_>,
        v_quots: &[i64],
        v_res: &[i32],
    ) -> Result<(), AkitaError> {
        validate_columns::<P>(records, col_weights)?;
        witness.validate_shape::<P>(records, col_weights.cells())?;
        if v_quots.len() != records * LIVE_ROWS
            || v_res.len() != records * LIVE_ROWS
            || !v_quots
                .iter()
                .all(|v| (-V_HALF_SHIFT..V_HALF_SHIFT).contains(v))
            || !v_res.iter().all(|&v| self.valid_residue(v))
        {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
    fn wire_claims(self, tau: Ext2, s: Ext2) -> (Ext2, Ext2) {
        (tau, s)
    }
    fn draw_varsigma(self, channel: &mut ProverSession) -> Result<Ext2, AkitaError> {
        challenge_extension_prebound(channel, arithmetic_site(4, 0))
    }
    fn send_round(
        self,
        channel: &mut ProverSession,
        round: usize,
        values: [Ext2; 4],
        claim: &mut Ext2,
    ) -> Result<Ext2, AkitaError> {
        send_arithmetic_round(channel, round, values, claim)
    }
    fn wire_leaf(self, _idx: usize, leaf: Ext2) -> Ext2 {
        leaf
    }
}
