use akita_error::AkitaError;
use dovetail_bit_test::{
    engine::{Parameters, OUTPUTS},
    packed_bits::PackedBits,
    packed_projection::PackedProjection,
    projection::Forward,
};
use dovetail_mldsa_arith::extension::Ext6;
use dovetail_proof::{
    field::{Ext2, Fp},
    transcript::ProverSession,
};
use dovetail_protocol::{bit_test::BatchingWeights, claims::LinearPoints};
use dovetail_types::{bit_table::layout::TableLayout, ParamSet};

/// Borrowed results of one projection candidate before the cap checks.
pub struct ProjectionTrial<'a> {
    pub params: &'a Parameters,
    pub projection: &'a PackedProjection,
    pub forward: &'a Forward,
    pub expected_words: usize,
    pub live_words: usize,
}

/// Fixed inputs shared by every round of the batched sum-check.
pub struct RoundInputs<'a, P: ParamSet> {
    pub log_n: usize,
    pub log_records: usize,
    pub bits: &'a PackedBits,
    pub projection: &'a PackedProjection,
    pub points: &'a LinearPoints,
    pub eq_r_rec: &'a [Ext6],
    pub weights: &'a BatchingWeights<P>,
}

/// The ordinary prover borrows forward outputs throughout. Only tests that
/// supply separate wire values need storage across the winning trial.
pub trait BitHooks<P: ParamSet>: Copy {
    type Retries;
    type Wire;
    fn live_words(self, layout: &TableLayout<P>, records: usize) -> usize {
        layout.live_words(records)
    }
    fn alter_header(self, _header: &mut [u8]) {}
    fn begin_trials(self, channel: &mut ProverSession) -> (u32, u32, Self::Retries);
    fn skip_trial(self, _retries: &mut Self::Retries) -> bool {
        false
    }
    fn prepare_outputs(
        self,
        retries: &mut Self::Retries,
        trial: &ProjectionTrial<'_>,
    ) -> Result<Self::Wire, AkitaError>;
    fn outputs<'a>(self, forward: &'a Forward, wire: &'a Self::Wire) -> &'a [Fp];
    fn check_caps(self) -> bool {
        true
    }
    fn centered_overflow(self) -> Result<(), AkitaError> {
        Ok(())
    }
    fn retry_reason(self, _reason: &'static str) {}
    fn record_seeds(self, _trial: [u8; 32], _live: [u8; 32]) {}
    fn overflow_caps(self, _params: &Parameters, _words: &mut [i32; OUTPUTS]) {}
    fn adjust_round(
        self,
        _round: usize,
        _point: &[Ext2],
        _inputs: &RoundInputs<'_, P>,
        _windows: &[(usize, usize)],
        _c0: &mut Ext2,
        _c2: &mut Ext2,
    ) -> Result<(), AkitaError> {
        Ok(())
    }
    fn terminal_g(self, g: Ext2, _log_n: usize, _i: &[Ext2], _t: &[Ext2], _slice: &[Ext2]) -> Ext2 {
        g
    }
}
