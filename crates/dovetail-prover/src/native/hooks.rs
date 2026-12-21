use super::{prover::send_ext6, AkitaError, Ext6, Planes, DEGREE, WIDE_EVALS, WIDE_FOLD};
use dovetail_proof::transcript::ProverSession;
use dovetail_protocol::native::wide_record_weights;

pub trait NativeHooks: Copy {
    fn validate(self) {}
    fn send_wide(
        self,
        channel: &mut ProverSession,
        values: &[Ext6; WIDE_EVALS],
    ) -> Result<[Ext6; WIDE_EVALS], AkitaError> {
        for &value in values {
            send_ext6(channel, value)?;
        }
        Ok(*values)
    }
    fn top_weights(self, weights: [Ext6; WIDE_FOLD]) -> [Ext6; WIDE_FOLD] {
        weights
    }
    fn send_round(
        self,
        channel: &mut ProverSession,
        _round: usize,
        c0: Ext6,
        c2: Ext6,
    ) -> Result<Ext6, AkitaError> {
        send_ext6(channel, c0)?;
        send_ext6(channel, c2)?;
        Ok(c0)
    }
    fn record_weights(
        self,
        _records: usize,
        top: Ext6,
        tail: &[Ext6],
        _weights: &[Ext6; WIDE_FOLD],
    ) -> Vec<Ext6> {
        wide_record_weights(top, tail)
    }
    fn check_terminal(
        self,
        eval: Ext6,
        claim: Ext6,
        _terminal: &mut [Ext6; 3],
        _wy: &Planes,
        _uz: &Planes,
    ) -> Result<(), AkitaError> {
        if eval != claim {
            return Err(AkitaError::InvalidProof);
        }
        Ok(())
    }
    fn send_terminal(
        self,
        channel: &mut ProverSession,
        terminal: [Ext6; 3],
    ) -> Result<(), AkitaError> {
        for value in terminal {
            send_ext6(channel, value)?;
        }
        Ok(())
    }
}

/// The facade observes both ordinary and fault-injected rounds in unit tests.
/// Production uses the unit type and retains no intermediate tables.
pub trait Observer {
    type Diagnostics;

    fn initial_block(_: &mut [u8]) {}
    fn prebound_block(_: u32, _: u32, _: &mut [u8]) {}
    fn pair_block(_: u32, _: &mut [u8]) {}
    fn pair_drawn() {}

    fn transforms(&mut self, _: bool, _: &[u32], _: &[u32], _: &[Ext6]) {}
    fn coefficients(&mut self, _: &[[u32; DEGREE]]) {}
    fn off_grid(&mut self, _: &[Ext6; WIDE_EVALS]) {}
    fn tables(&mut self, _: [&Planes; 6]) {}
    fn finish(self, factors: [&Planes; 3]) -> Self::Diagnostics;

    fn top(&self, r: Ext6) -> Ext6 {
        r
    }
    fn challenge(&self, r: Ext6, _round: usize) -> Ext6 {
        r
    }
    fn pair(&self, pair: [Ext6; 2]) -> [Ext6; 2] {
        pair
    }
}

impl Observer for () {
    type Diagnostics = ();

    fn finish(self, _: [&Planes; 3]) {}
}
