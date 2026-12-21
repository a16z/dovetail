#[cfg(feature = "prover")]
use super::*;
#[cfg(all(test, feature = "prover"))]
use dovetail_proof::transcript::FieldChannel;

#[cfg(all(test, feature = "prover"))]
fn draw_quartic_prover_with_fault(
    channel: &mut ProverSession,
    round: usize,
    fault: ArithmeticFault,
) -> Result<Ext2, AkitaError> {
    if round != 0 {
        return draw_quartic(channel, round);
    }
    let site = arithmetic_site(5, 0);
    match fault {
        ArithmeticFault::QuarticTwoBitOnly => {
            bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
            let mut hits_3 = Vec::new();
            let _ = channel.try_work_candidates::<()>(3, 512, |trial| {
                hits_3.push(trial.trial_challenge_extension_prebound()?);
                Ok(None)
            });
            channel.try_work_candidates(2, 512, |trial| {
                let candidate = trial.trial_challenge_extension_prebound()?;
                if hits_3.contains(&candidate) {
                    Ok(None)
                } else {
                    Ok(Some(()))
                }
            })?;
            challenge_extension_prebound(channel, site)
        }
        ArithmeticFault::QuarticNonceIn512To1023 => {
            bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
            let mut below_512 = 0_usize;
            let _ = channel.try_work_candidates::<()>(3, 512, |_| {
                below_512 += 1;
                Ok(None)
            });
            let mut skip = below_512;
            channel.try_work_candidates(3, 1024, |_| {
                if skip > 0 {
                    skip -= 1;
                    Ok(None)
                } else {
                    Ok(Some(()))
                }
            })?;
            challenge_extension_prebound(channel, site)
        }
        ArithmeticFault::QuarticOutOfBoundWorkPassing => {
            bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
            let mut below_1024 = 0_usize;
            let _ = channel.try_work_candidates::<()>(4, 1024, |_| {
                below_1024 += 1;
                Ok(None)
            });
            let mut skip = below_1024;
            channel.try_work_candidates(4, 2048, |_| {
                if skip > 0 {
                    skip -= 1;
                    Ok(None)
                } else {
                    Ok(Some(()))
                }
            })?;
            challenge_extension_prebound(channel, site)
        }
        _ => draw_quartic(channel, round),
    }
}

#[cfg(all(test, feature = "prover"))]
pub(super) fn draw_quartic_verify(
    channel: &mut VerifierSession<'_>,
    round: usize,
) -> Result<Ext2, AkitaError> {
    let override_bits = ARITHMETIC_VERIFY_MUTATIONS.with(|m| m.get().quartic_work_bits);
    if let Some((target_round, forced_bits)) = override_bits {
        if target_round == round && forced_bits != WorkClass::ArithmeticAndBitTestRound.bits() {
            let site = arithmetic_site(5, round as u32);
            bind_draw_list(channel, [(site, DRAW_KIND_EXTENSION)])?;
            channel.work(forced_bits).inspect_err(|_| {
                LAST_ARITHMETIC_SUBSTAGE.with(|s| s.set("verify_arithmetic_quartic_work"));
            })?;
            return challenge_extension_prebound(channel, site);
        }
    }
    draw_quartic(channel, round).inspect_err(|_| {
        LAST_ARITHMETIC_SUBSTAGE.with(|s| s.set("verify_arithmetic_quartic_work"));
    })
}

/// Test-only fault injection for arithmetic stage refusal tests.
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(
    not(feature = "test-hooks"),
    expect(
        dead_code,
        reason = "only the cross-crate refusal suite constructs some variants"
    )
)]
pub(crate) enum ArithmeticFault {
    #[default]
    None,
    #[cfg(all(test, feature = "prover"))]
    /// Perturb transmitted `tau_f7` by +1.
    PerturbTauF7,
    #[cfg(all(test, feature = "prover"))]
    /// Perturb transmitted `s_c` by +1.
    PerturbSc,
    #[cfg(all(test, feature = "prover"))]
    /// Perturb transmitted leaf `idx` (five F1 values followed by ascending high bits) by +1.
    PerturbLeaf(usize),
    #[cfg(all(test, feature = "prover"))]
    /// Admit a residue outside `[-(q-1)/2, (q-1)/2]` that still fits its 23 bits, where
    /// the prover checks the centered range before the first message.
    AllowUncenteredResidue,
    #[cfg(all(test, feature = "prover"))]
    /// Admit a hint tuple whose step in `{-1, 0, 1}` disagrees with its sign bit, where
    /// the wide prover checks `step == 0 || step == 2 * sign - 1` during record projection.
    AllowHintStepAgainstSign,
    /// Absorb an extra label between `varsigma` work and its prebound draw.
    InterveningLabelAfterWork,
    /// Draw `varsigma` with the legacy 32-byte `Ext2` challenge codec instead of 16-byte prebound.
    UseOldExt2Codec,
    /// At quartic round 0, pick a nonce in `0..512` that passes 2-bit work and fails 3-bit work.
    QuarticTwoBitOnly,
    /// At quartic round 0, pick a nonce in `512..1024` that passes 3-bit work.
    QuarticNonceIn512To1023,
    /// At quartic round 0, pick a nonce in `1024..2048` that passes 4-bit work.
    QuarticOutOfBoundWorkPassing,
}

#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ArithmeticVerifyMutations {
    pub intervening_label_after_work: bool,
    pub old_ext2_codec: bool,
    pub quartic_work_bits: Option<(usize, u32)>,
}

#[cfg(all(test, feature = "prover"))]
std::thread_local! {
    static ARITHMETIC_VERIFY_MUTATIONS: std::cell::Cell<ArithmeticVerifyMutations> =
        const { std::cell::Cell::new(ArithmeticVerifyMutations {
            intervening_label_after_work: false,
            old_ext2_codec: false,
            quartic_work_bits: None,
        }) };
    static LAST_ARITHMETIC_SUBSTAGE: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
}

#[cfg(all(test, feature = "prover"))]
pub(super) fn reset_arithmetic_substage() {
    LAST_ARITHMETIC_SUBSTAGE.with(|s| s.set(""));
}

#[cfg(all(test, feature = "prover"))]
pub(super) fn arithmetic_verify_mutations() -> ArithmeticVerifyMutations {
    ARITHMETIC_VERIFY_MUTATIONS.with(std::cell::Cell::get)
}

#[cfg(all(test, feature = "prover"))]
pub(super) fn draw_varsigma_verify(
    channel: &mut VerifierSession<'_>,
    mutations: ArithmeticVerifyMutations,
) -> Result<Ext2, AkitaError> {
    if mutations.intervening_label_after_work {
        absorb_event(channel, b"dovetail/test/intervening-label/v1", &[])?;
    }
    if mutations.old_ext2_codec {
        channel.field_challenge::<Ext2>()
    } else {
        challenge_extension_prebound(channel, arithmetic_site(4, 0))
    }
}

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) fn with_arithmetic_verify_mutations<R>(
    mutations: ArithmeticVerifyMutations,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset(ArithmeticVerifyMutations);
    impl Drop for Reset {
        fn drop(&mut self) {
            ARITHMETIC_VERIFY_MUTATIONS.with(|slot| slot.set(self.0));
        }
    }
    let prev = ARITHMETIC_VERIFY_MUTATIONS.with(|slot| slot.replace(mutations));
    let _guard = Reset(prev);
    f()
}

#[cfg(all(test, feature = "prover", feature = "test-hooks"))]
pub(crate) fn last_arithmetic_substage() -> &'static str {
    LAST_ARITHMETIC_SUBSTAGE.with(std::cell::Cell::get)
}

#[cfg(test)]
std::thread_local! {
    static SKIP_ARITHMETIC_TERMINAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(super) fn skip_arithmetic_terminal() -> bool {
    SKIP_ARITHMETIC_TERMINAL.with(std::cell::Cell::get)
}

/// Test-only verifier mutation: skip only the arithmetic sum-check terminal comparison.
#[cfg(test)]
#[cfg_attr(
    not(feature = "prover"),
    allow(dead_code, reason = "used by the tests that run the prover")
)]
pub(crate) fn with_skip_arithmetic_terminal<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            SKIP_ARITHMETIC_TERMINAL.with(|c| c.set(self.0));
        }
    }
    let prev = SKIP_ARITHMETIC_TERMINAL.with(|c| c.replace(true));
    let _guard = Reset(prev);
    f()
}

#[cfg(feature = "prover")]
pub(super) fn try_compute_z_and_y_lin_agg<P: ParamSet, const C: usize>(
    records: usize,
    eq_rho: &[Ext2],
    witness: &ArithmeticWitness<'_>,
) -> Result<[Vec<Ext2>; 2], AkitaError> {
    // This entry bypasses prove_arithmetic and also accepts non-power-of-two batches.
    witness.validate_pitches::<P>(records, C)?;
    witness::aggregate::<P, C>(records, eq_rho, witness, crate::protocol::prover::NoHooks)
}

#[cfg(feature = "prover")]
impl super::ArithmeticHooks for ArithmeticFault {
    fn valid_step(self, step: i8, sign: i8) -> bool {
        if matches!(self, Self::AllowHintStepAgainstSign) {
            (-1..=1).contains(&step)
        } else {
            crate::protocol::prover::NoHooks.valid_step(step, sign)
        }
    }
    fn valid_residue(self, value: i32) -> bool {
        if matches!(self, Self::AllowUncenteredResidue) {
            (-V_RESIDUE_HALF_SHIFT..V_RESIDUE_HALF_SHIFT).contains(&i64::from(value))
        } else {
            crate::protocol::prover::NoHooks.valid_residue(value)
        }
    }
    fn wire_claims(self, tau_f7: Ext2, s_c: Ext2) -> (Ext2, Ext2) {
        let tau_f7_wire = if matches!(self, ArithmeticFault::PerturbTauF7) {
            tau_f7 + Ext2::one()
        } else {
            tau_f7
        };
        let s_c_wire = if matches!(self, ArithmeticFault::PerturbSc) {
            s_c + Ext2::one()
        } else {
            s_c
        };
        (tau_f7_wire, s_c_wire)
    }

    fn draw_varsigma(self, channel: &mut ProverSession) -> Result<Ext2, AkitaError> {
        if matches!(self, ArithmeticFault::InterveningLabelAfterWork) {
            absorb_event(channel, b"dovetail/test/intervening-label/v1", &[])?;
        }
        if matches!(self, ArithmeticFault::UseOldExt2Codec) {
            channel.field_challenge::<Ext2>()
        } else {
            challenge_extension_prebound(channel, arithmetic_site(4, 0))
        }
    }

    fn wire_leaf(self, idx: usize, leaf: Ext2) -> Ext2 {
        if matches!(self, ArithmeticFault::PerturbLeaf(k) if k == idx) {
            leaf + Ext2::one()
        } else {
            leaf
        }
    }

    fn send_round(
        self,
        channel: &mut ProverSession,
        round: usize,
        evals_0234: [Ext2; 4],
        running_claim: &mut Ext2,
    ) -> Result<Ext2, AkitaError> {
        if round == 0
            && matches!(
                self,
                ArithmeticFault::QuarticTwoBitOnly
                    | ArithmeticFault::QuarticNonceIn512To1023
                    | ArithmeticFault::QuarticOutOfBoundWorkPassing
            )
        {
            let [p0, p2, p3, p4] = evals_0234;
            let [c0, c1, c2, c3, c4] = interpolate_deg4([p0, *running_claim - p0, p2, p3, p4]);
            for c in [c0, c2, c3, c4] {
                send_ext2(channel, c)?;
            }
            let r = draw_quartic_prover_with_fault(channel, round, self)?;
            *running_claim = c0 + r * (c1 + r * (c2 + r * (c3 + r * c4)));
            Ok(r)
        } else {
            send_arithmetic_round(channel, round, evals_0234, running_claim)
        }
    }
}

// Both four-plane sets use this physical width, including padding.
#[cfg(feature = "prover")]
pub(super) const CELLS: usize = 2048;

#[cfg(feature = "prover")]
pub(super) fn pinned_radius<P: ParamSet>() -> i32 {
    use dovetail_mldsa::ParameterSet::{MlDsa44, MlDsa65, MlDsa87};
    let radius = match P::SET {
        MlDsa65 => 524_091,
        MlDsa87 => 524_167,
        MlDsa44 => unreachable!(),
    };
    let params = P::SET.params();
    let accepted = params.gamma1() - params.beta() - 1;
    assert_eq!(i64::from(accepted), i64::from(radius));
    assert_eq!(P::Z_SHIFT_I32, radius);
    assert_eq!(crate::integer_bounds::record_bias(P::SET), 524_288);
    assert_eq!(P::GAMMA2_I32, 261_888);
    radius
}

#[cfg(feature = "prover")]
pub(super) fn fill_round_batch<P: ParamSet>(batch: &mut crate::protocol::OwnedWitness) {
    let params = P::SET.params();
    let stride = P::CELLS_PER_RECORD;
    let max_high = i8::try_from(P::TOP_HIGH_PART).expect("high below 44");
    for t in 0..batch.z.len() / stride {
        for i in 0..stride {
            let at = stride * t + i;
            let tag = i + 5 * t + 3 * (i / 256);
            if i < 256 * params.l() {
                batch.z[at] = i32::try_from(tag).expect("response tag below 4096") - 101;
            }
            if i >= 256 * params.k() {
                continue;
            }
            batch.low[at] = i32::try_from(tag % 97).expect("low tag below 97");
            let (sign, step, wrap, high) = match tag % 11 {
                0 => (0, 0, 1, 0),
                1 => (0, -1, -1, max_high),
                2 => (1, 1, 1, 0),
                3 => (1, 1, 0, 7),
                _ => (
                    i8::from(tag.is_multiple_of(3)),
                    0,
                    0,
                    i8::try_from(tag % P::HIGH_PART_MODULUS as usize).expect("high below 44"),
                ),
            };
            (
                batch.sign[at],
                batch.step[at],
                batch.wrap[at],
                batch.high[at],
            ) = (sign, step, wrap, high);
        }
    }
}

#[cfg(feature = "prover")]
#[test]
fn wide_arithmetic_boundary_and_sampler_public_weight() {
    check_boundary_and_sampler_public_weight::<crate::params::MlDsa65>();
    check_boundary_and_sampler_public_weight::<crate::params::MlDsa87>();
}

#[cfg(feature = "prover")]
fn check_boundary_and_sampler_public_weight<P: ParamSet>() {
    use crate::{
        protocol::{
            prover::NoHooks,
            sampler_stage::{prove_sampler, verify_sampler_for, SamplerFault},
        },
        sampler_memory::{read_check::test_support::PreparedRowsFor, witness::PackedWitness},
    };
    use dovetail_mldsa_arith::extension::{equality_table, Ext6};
    use dovetail_proof::{
        transcript::{new_prover_channel, new_verifier_channel},
        work::bind_schedule,
    };

    let radius = pinned_radius::<P>();
    assert_eq!(P::ARITHMETIC_LEAVES, 9);

    let rows = PreparedRowsFor::<P>::new();
    let tables = (rows.a(), rows.b());
    let packed = PackedWitness::<P>::from_sampler_tables(&tables, 2).expect("two rows");
    let mut batch = super::wide_reference::round_batch::<P>(2);
    batch.challenge = rows
        .a()
        .chunks_exact(P::SAMPLER_TABLE_CELLS)
        .flat_map(|row| &row[..256])
        .map(|&cell| i8::try_from(cell - 1).expect("ternary"))
        .collect();
    let point = vec![Ext6::from_base(2); P::CELL_VARIABLES];
    let columns = ColumnWeights::for_params(
        P::SET.params(),
        &equality_table(&point),
        [Ext6::from_base(3), Ext6::from_base(5)],
    );
    let last = CELLS + 256 * P::L - 1;
    batch.z[last] = radius + 1;
    assert!(
        compute_slices_for::<P, CELLS, 261_888>(&columns, 2, &batch.as_ref(), NoHooks).is_err()
    );
    batch.z[last] = radius;
    let witness = batch.as_ref();
    let (q, v, _) =
        compute_slices_for::<P, CELLS, 261_888>(&columns, 2, &witness, NoHooks).expect("at bound");
    let domain = b"test/linear-sampler-public-weight";
    let mut p = new_prover_channel(domain, &[]).expect("prover");
    bind_schedule(&mut *p).expect("schedule");
    let sent = prove_arithmetic_for::<P, CELLS, 6, 8, 4>(
        &mut p,
        2,
        &columns,
        &witness,
        &q,
        &v,
        ArithmeticFault::None,
    )
    .expect("arithmetic prover");
    // Replay the exact arithmetic prefix separately so a probe draw cannot
    // affect the sampler transcript below.
    compare_arithmetic_replay::<P>(domain, p.narg_string(), &columns, &sent.shared);
    let sampler = prove_sampler(
        &mut p,
        packed,
        &sent.shared.rho,
        sent.w_c,
        &batch.challenge,
        sent.shared.s_c,
        SamplerFault::None,
    )
    .expect("sampler prover");
    for substitute in [false, true] {
        let mut verifier = new_verifier_channel(domain, &[], p.narg_string()).expect("verifier");
        bind_schedule(&mut *verifier).expect("schedule");
        let pending = verify_arithmetic_rounds_for::<P, 4>(&mut verifier, 2, &columns)
            .expect("arithmetic replay");
        finish_verify_arithmetic_for::<P, 4>(&pending, &columns).expect("arithmetic terminal");
        let out = &pending.output;
        assert_eq!(out.s_c, sent.shared.s_c);
        let check =
            verify_sampler_for::<P>(&mut verifier, 2, &out.rho, out.s_c).expect("sampler replay");
        verifier.check_eof().expect("all messages consumed");
        let weight = eval_sampler_w_c(
            &columns,
            &out.rho,
            &out.rho_r,
            &check.output.r_a,
            &check.output.r_t,
        );
        if substitute {
            assert!(check.finish(weight + Ext2::one()).is_err());
        } else {
            let result = check.finish(weight).expect("public weight");
            assert_eq!(result.r_a, sampler.r_a);
            assert_eq!(result.r_t, sampler.r_t);
        }
    }
}

#[cfg(feature = "prover")]
fn compare_arithmetic_replay<P: ParamSet>(
    domain: &[u8],
    bytes: &[u8],
    columns: &ColumnWeights,
    sent: &ArithmeticStageOutput<4>,
) {
    use dovetail_proof::{transcript::new_verifier_channel, work::bind_schedule};
    use dovetail_verifier::arithmetic;

    let start = || {
        let mut channel = new_verifier_channel(domain, &[], bytes).expect("verifier");
        bind_schedule(&mut *channel).expect("schedule");
        channel
    };
    let mut production = start();
    let mut instrumented = start();
    let actual = arithmetic::verify_arithmetic_rounds_for::<P, 4>(&mut production, 2, columns)
        .expect("production arithmetic replay");
    let local = verify_arithmetic_rounds_for::<P, 4>(&mut instrumented, 2, columns)
        .expect("instrumented arithmetic replay");
    arithmetic::finish_verify_arithmetic_for::<P, 4>(&actual, columns)
        .expect("production arithmetic terminal");
    finish_verify_arithmetic_for::<P, 4>(&local, columns)
        .expect("instrumented arithmetic terminal");
    for output in [&actual.output, &local.output] {
        assert_eq!(output.rho, sent.rho);
        assert_eq!(output.rho_r, sent.rho_r);
        assert_eq!(output.tau_f7, sent.tau_f7);
        assert_eq!(output.s_c, sent.s_c);
        assert_eq!(output.r_i, sent.r_i);
        assert_eq!(output.r_j, sent.r_j);
        assert_eq!(output.r_t, sent.r_t);
        assert_eq!(output.f1_leaves, sent.f1_leaves);
        assert_eq!(output.f2_leaves, sent.f2_leaves);
    }
    assert_eq!(
        production.challenge_bytes::<32>().expect("production draw"),
        instrumented
            .challenge_bytes::<32>()
            .expect("instrumented draw"),
    );
    production.check_eof().expect("production arithmetic EOF");
    instrumented
        .check_eof()
        .expect("instrumented arithmetic EOF");
}
