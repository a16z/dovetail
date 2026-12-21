use super::super::{
    equality_table, send_noncanonical_ext6,
    test_support::{alter_initial_block, alter_pair_block, alter_prebound_block},
    wide_record_weights, AkitaError, Ext6, NativeDraws, NativeFault, RoundDiagnostics, DEGREE,
    OFF_GRID_MOD_Q, WIDE_EVALS, WIDE_FOLD,
};
use super::{send_ext6, NativeRoundOutput, NativeWitness, ParamSet, ProverSession};
use dovetail_mldsa_arith::extension::Planes;
use dovetail_prover::native::test_support::{self, Observer};

fn validate_round_fault(fault: NativeFault) {
    match fault {
        NativeFault::PerturbRoundC0(r) => {
            assert!(r >= 1, "round 0 is the wide round; use PerturbWideEval");
        }
        NativeFault::NonCanonicalRoundWord { round, .. } => {
            assert!(
                round >= 1,
                "round 0 is the wide round; use NonCanonicalWideEvalWord"
            );
        }
        _ => {}
    }
}

fn wire_wide_evals(wide_evals: &[Ext6; WIDE_EVALS], fault: NativeFault) -> [Ext6; WIDE_EVALS] {
    core::array::from_fn(|p| match fault {
        NativeFault::PerturbWideEval(at) if at == p => wide_evals[p] + Ext6::ONE,
        NativeFault::CheatNonVanishingGrid(m) => {
            wide_evals[p] + Ext6::from_base(OFF_GRID_MOD_Q[p][m])
        }
        _ => wide_evals[p],
    })
}

fn send_noncanonical_wide(
    channel: &mut ProverSession,
    val: Ext6,
    idx: usize,
    fault: NativeFault,
) -> Result<bool, AkitaError> {
    if let NativeFault::NonCanonicalWideEvalWord {
        idx: at,
        coordinate,
    } = fault
    {
        if at == idx {
            send_noncanonical_ext6(channel, val, coordinate)?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn alter_top_weight(w_top: &mut [Ext6; WIDE_FOLD], fault: NativeFault) {
    if let NativeFault::WrongResidueClassWeight(bad_m) = fault {
        w_top[bad_m] = w_top[bad_m] + Ext6::ONE;
    }
}

fn send_round_coefficients(
    channel: &mut ProverSession,
    round: usize,
    c0: Ext6,
    c2: Ext6,
    fault: NativeFault,
) -> Result<Ext6, AkitaError> {
    let c0_wire = if matches!(fault, NativeFault::PerturbRoundC0(r) if r == round) {
        c0 + Ext6::ONE
    } else {
        c0
    };

    let noncanonical = match fault {
        NativeFault::NonCanonicalRoundWord {
            round: at,
            second,
            coordinate,
        } if at == round => Some((second, coordinate)),
        _ => None,
    };
    match noncanonical {
        Some((false, coordinate)) => send_noncanonical_ext6(channel, c0_wire, coordinate)?,
        _ => send_ext6(channel, c0_wire)?,
    }
    match noncanonical {
        Some((true, coordinate)) => send_noncanonical_ext6(channel, c2, coordinate)?,
        _ => send_ext6(channel, c2)?,
    }
    Ok(c0_wire)
}

fn record_weights(
    records: usize,
    r_top: Ext6,
    r_tail: &[Ext6],
    w_top_used: [Ext6; WIDE_FOLD],
    fault: NativeFault,
) -> Vec<Ext6> {
    if matches!(fault, NativeFault::WrongResidueClassWeight(_)) {
        let eq_r_tail = equality_table(r_tail);
        let mut out = Vec::with_capacity(records);
        for &eq_q in &eq_r_tail {
            for &lm in &w_top_used {
                out.push(eq_q * lm);
            }
        }
        out
    } else {
        wide_record_weights(r_top, r_tail)
    }
}

fn enforce_terminal(fault: NativeFault) -> bool {
    !matches!(
        fault,
        NativeFault::AllowUnsatisfied
            | NativeFault::PerturbWideEval(_)
            | NativeFault::PerturbRoundC0(_)
            | NativeFault::CheatNonVanishingGrid(_)
            | NativeFault::WrongResidueClassWeight(_)
    )
}

fn alter_terminal(terminal: &mut [Ext6; 3], wy_tbl: &Planes, uz: &Planes, fault: NativeFault) {
    if let NativeFault::PerturbTerminal(idx) = fault {
        terminal[idx] = terminal[idx] + Ext6::ONE;
    }
    if matches!(fault, NativeFault::ShiftTerminalInKernel) {
        let (shift_z, shift_y) = (wy_tbl.get(0), uz.get(0));
        assert!(shift_z != Ext6::ZERO && shift_y != Ext6::ZERO);
        terminal[0] = terminal[0] + shift_z;
        terminal[1] = terminal[1] - shift_y;
    }
}

fn send_noncanonical_terminal(
    channel: &mut ProverSession,
    val: Ext6,
    idx: usize,
    fault: NativeFault,
) -> Result<bool, AkitaError> {
    if let NativeFault::NonCanonicalTerminalWord {
        idx: at,
        coordinate,
    } = fault
    {
        if at == idx {
            send_noncanonical_ext6(channel, val, coordinate)?;
            return Ok(true);
        }
    }
    Ok(false)
}

type Draws<'a> = Option<(Ext6, &'a [Ext6], [Ext6; 2])>;

pub(in crate::protocol::native_sumcheck) fn run_native_rounds<
    P: ParamSet,
    const K: usize,
    const CELLS: usize,
>(
    channel: &mut ProverSession,
    record_keys: &[usize],
    witness: &NativeWitness<'_>,
    draws: NativeDraws,
    packed_keys: Vec<u8>,
    hooks: impl super::NativeHooks,
    fixed: Draws<'_>,
) -> Result<NativeRoundOutput, AkitaError> {
    test_support::run_native_rounds::<P, K, CELLS, false, _>(
        channel,
        record_keys,
        &witness.into(),
        draws,
        packed_keys,
        hooks,
        Capture {
            fixed,
            ..Default::default()
        },
    )
}

#[derive(Default)]
pub(super) struct Capture<'a> {
    fixed: Draws<'a>,
    rectangular: bool,
    transformed: (Vec<u32>, Vec<u32>, Vec<Ext6>),
    coefficients: Vec<[u32; DEGREE]>,
    tables: [Vec<Ext6>; 6],
    off_grid: [Ext6; WIDE_EVALS],
}

impl Observer for Capture<'_> {
    type Diagnostics = RoundDiagnostics;

    fn initial_block(block: &mut [u8]) {
        alter_initial_block(block);
    }
    fn prebound_block(stage: u32, round: u32, block: &mut [u8]) {
        alter_prebound_block(stage, round, block);
    }
    fn pair_block(stage: u32, block: &mut [u8]) {
        alter_pair_block(stage, block);
    }
    fn pair_drawn() {
        crate::protocol::prover::event("prover:native-pair");
    }
    fn transforms(&mut self, rectangular: bool, z: &[u32], c: &[u32], l: &[Ext6]) {
        self.rectangular = rectangular;
        if rectangular {
            self.transformed = (z.to_vec(), c.to_vec(), l.to_vec());
        }
    }
    fn coefficients(&mut self, values: &[[u32; DEGREE]]) {
        if self.rectangular {
            self.coefficients = values.to_vec();
        }
    }
    fn off_grid(&mut self, values: &[Ext6; WIDE_EVALS]) {
        self.off_grid = *values;
    }
    fn tables(&mut self, tables: [&Planes; 6]) {
        if !self.rectangular {
            return;
        }
        self.tables = tables.map(|table| (0..table.len()).map(|cell| table.get(cell)).collect());
    }
    fn finish(self, factors: [&Planes; 3]) -> RoundDiagnostics {
        RoundDiagnostics {
            transformed: self.transformed,
            coefficients: self.coefficients,
            tables: self.tables,
            factors: factors.map(|p| p.get(0)),
            off_grid: self.off_grid,
        }
    }
    fn top(&self, top: Ext6) -> Ext6 {
        self.fixed.map_or(top, |(r, _, _)| r)
    }
    fn challenge(&self, r: Ext6, round: usize) -> Ext6 {
        self.fixed.map_or(r, |(_, point, _)| point[round - 1])
    }
    fn pair(&self, pair: [Ext6; 2]) -> [Ext6; 2] {
        self.fixed.map_or(pair, |(_, _, pair)| pair)
    }
}

impl super::NativeHooks for NativeFault {
    fn validate(self) {
        validate_round_fault(self);
    }
    fn send_wide(
        self,
        channel: &mut ProverSession,
        values: &[Ext6; WIDE_EVALS],
    ) -> Result<[Ext6; WIDE_EVALS], AkitaError> {
        let wire = wire_wide_evals(values, self);
        for (idx, &val) in wire.iter().enumerate() {
            if !send_noncanonical_wide(channel, val, idx, self)? {
                send_ext6(channel, val)?;
            }
        }
        Ok(wire)
    }
    fn top_weights(self, mut weights: [Ext6; WIDE_FOLD]) -> [Ext6; WIDE_FOLD] {
        alter_top_weight(&mut weights, self);
        weights
    }
    fn send_round(
        self,
        channel: &mut ProverSession,
        round: usize,
        c0: Ext6,
        c2: Ext6,
    ) -> Result<Ext6, AkitaError> {
        send_round_coefficients(channel, round, c0, c2, self)
    }
    fn record_weights(
        self,
        records: usize,
        top: Ext6,
        tail: &[Ext6],
        weights: &[Ext6; WIDE_FOLD],
    ) -> Vec<Ext6> {
        record_weights(records, top, tail, *weights, self)
    }
    fn check_terminal(
        self,
        eval: Ext6,
        claim: Ext6,
        terminal: &mut [Ext6; 3],
        wy: &Planes,
        uz: &Planes,
    ) -> Result<(), AkitaError> {
        if enforce_terminal(self) && eval != claim {
            return Err(AkitaError::InvalidProof);
        }
        alter_terminal(terminal, wy, uz, self);
        Ok(())
    }
    fn send_terminal(
        self,
        channel: &mut ProverSession,
        terminal: [Ext6; 3],
    ) -> Result<(), AkitaError> {
        for (idx, val) in terminal.into_iter().enumerate() {
            if !send_noncanonical_terminal(channel, val, idx, self)? {
                send_ext6(channel, val)?;
            }
        }
        Ok(())
    }
}
