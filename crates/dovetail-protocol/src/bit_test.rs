//! Assemble the stage claims and bind the bit-test challenges.

use crate::arithmetic::ArithmeticStageOutput;
use crate::claims::{LinearPoints, F1_OFFSET, F2_OFFSET};
use crate::hash::BridgeResult;
use crate::native::ClearQuotients;
use crate::sampler::SamplerStageOutput;
use akita_error::AkitaError;
use akita_transcript::{ProofChannel, ProtocolSiteId};
use dovetail_bit_test::engine::{Parameters, OUTPUTS};
use dovetail_mldsa_arith::extension::{Ext6, DEGREE};
use dovetail_proof::{
    field::{encode_ext2, Ext2, Fp},
    transcript::{
        absorb_event, bind_draw_list, challenge_extension_prebound, WorkChannel,
        DRAW_KIND_EXTENSION,
    },
    work::WorkClass,
};
use dovetail_types::bit_table::layout::RING_COEFFICIENTS;
use dovetail_types::bit_table::layout::{Q_MODULUS, V_RESIDUE_HALF_SHIFT};
use dovetail_types::labels::bit_test_scalars_label;
use dovetail_types::{MlDsa44, MlDsa65, MlDsa87, ParamSet};
use jolt_field::{ExtField, Ring, Zero};

#[must_use]
pub fn bit_test_site(stage: u32, round: u32) -> ProtocolSiteId {
    ProtocolSiteId {
        family: 0x4346_4E4C, // "CFNL"
        stage,
        round,
        ..ProtocolSiteId::default()
    }
}

pub fn draw_seed_after_work<C: ProofChannel + ?Sized>(
    channel: &mut C,
) -> Result<[u8; 32], AkitaError> {
    let a = challenge_extension_prebound(channel, bit_test_site(0, 0))?;
    let b = challenge_extension_prebound(channel, bit_test_site(0, 1))?;
    Ok(projection_seed(a, b))
}

/// Trial and live challenges share this byte order.
#[must_use]
pub fn projection_seed(a: Ext2, b: Ext2) -> [u8; 32] {
    let mut seed = [0_u8; 32];
    seed[..16].copy_from_slice(&encode_ext2(a));
    seed[16..].copy_from_slice(&encode_ext2(b));
    seed
}

/// Bind both seed coordinates before the channel performs work or takes a trial snapshot.
pub fn bind_projection_seed<C: ProofChannel + ?Sized>(channel: &mut C) -> Result<(), AkitaError> {
    bind_draw_list(
        channel,
        [
            (bit_test_site(0, 0), DRAW_KIND_EXTENSION),
            (bit_test_site(0, 1), DRAW_KIND_EXTENSION),
        ],
    )
}

pub fn draw_seed<C: ProofChannel + WorkChannel + ?Sized>(
    channel: &mut C,
) -> Result<[u8; 32], AkitaError> {
    bind_projection_seed(channel)?;
    channel.work(WorkClass::ProjectionSeed.bits())?;
    draw_seed_after_work(channel)
}

#[must_use]
pub fn bit_test_header<P: ParamSet>(records: usize, params: &Parameters) -> Vec<u8> {
    let encoded = params.encode();
    let mut header = Vec::with_capacity(20 + encoded.len());
    header.extend_from_slice(&(records as u64).to_le_bytes());
    header.extend_from_slice(&(params.log_n as u32).to_le_bytes());
    header.extend_from_slice(&(P::USED_SLICES as u32).to_le_bytes());
    header.extend_from_slice(&(P::TOTAL_CLAIMS as u32).to_le_bytes());
    header.extend_from_slice(&encoded);
    header
}

pub struct BatchingWeights<P: ParamSet> {
    pub beta: P::Linear<Ext2>,
    pub beta_res: [Ext2; DEGREE],
    pub lambda: [Ext2; OUTPUTS],
}

/// Bind the linear claims and residue ties as one group, followed by the projection rows.
pub fn draw_batching_weights<P: ParamSet>(
    channel: &mut (impl WorkChannel + ?Sized),
    on_work_error: impl Fn(),
) -> Result<BatchingWeights<P>, AkitaError> {
    absorb_event(channel, bit_test_scalars_label(P::SET), &[])?;
    let mut beta = P::linear_array(Ext2::zero());
    let mut beta_res = [Ext2::zero(); DEGREE];
    let mut lambda = [Ext2::zero(); OUTPUTS];
    let mut draw =
        |stage: u32, first: &mut [Ext2], second: &mut [Ext2]| -> Result<(), AkitaError> {
            let count = first.len() + second.len();
            bind_draw_list(
                channel,
                (0..count).map(|idx| (bit_test_site(stage, idx as u32), DRAW_KIND_EXTENSION)),
            )?;
            channel
                .work(WorkClass::BitTestWeight.bits())
                .inspect_err(|_| on_work_error())?;
            for (idx, slot) in first.iter_mut().chain(second).enumerate() {
                *slot = challenge_extension_prebound(channel, bit_test_site(stage, idx as u32))?;
            }
            Ok(())
        };
    draw(1, beta.as_mut(), &mut beta_res)?;
    draw(2, &mut lambda, &mut [])?;
    Ok(BatchingWeights {
        beta,
        beta_res,
        lambda,
    })
}

#[must_use]
pub fn word_in_range(word: i32, cap: u128) -> bool {
    let mag = u128::from(word.unsigned_abs());
    mag * mag <= cap
}

/// Assemble the eight families of linear claims in the order used by the
/// bit test. Both sides consume their completed stage outputs here.
#[must_use]
pub fn linear_claims_for<P: ParamSet, const H: usize>(
    arithmetic: ArithmeticStageOutput<H>,
    sampler: SamplerStageOutput,
    bridge: BridgeResult,
) -> (LinearPoints, P::Linear<Ext2>) {
    // F2 occupies exactly one slot per high plane before the sampler leaves.
    const { assert!(H == P::HIGH_PLANES) }
    let mut targets = P::linear_array(Ext2::zero());
    let out = targets.as_mut();
    out[F1_OFFSET..F2_OFFSET].copy_from_slice(&arithmetic.f1_leaves);
    out[F2_OFFSET..P::F3_OFFSET].copy_from_slice(&arithmetic.f2_leaves);
    out[P::F3_OFFSET..P::F4_OFFSET].copy_from_slice(&sampler.f3_leaves);
    out[P::F4_OFFSET..P::F5_INDEX].copy_from_slice(&sampler.f4_leaves);
    out[P::F5_INDEX] = sampler.f5_target;
    out[P::F6_INDEX] = Ext2::lift_base(Fp::from_u64(P::OMEGA));
    out[P::F7_INDEX] = arithmetic.tau_f7;
    out[P::F8_INDEX] = bridge.f8_target;

    let points = LinearPoints {
        r_i: arithmetic.r_i,
        r_j: arithmetic.r_j,
        r_t: arithmetic.r_t,
        r_s_tau: sampler.r_s_tau,
        r_s_t: sampler.r_s_t,
        r_e: sampler.r_e,
        rho: arithmetic.rho,
        rho_r: arithmetic.rho_r,
        r_h: bridge.r_h_table,
        xi: bridge.xi,
    };
    (points, targets)
}

/// `(slice, payload bits per record)` for each short live slice in the roster:
/// cell `i` of such a slice is a filler cell when `i >= payload`. No linear
/// claim, residue tie or hash query reads a filler cell, so the bit test forces
/// each of them to zero through `filler_weight`.
#[must_use]
pub const fn filler_windows<P: ParamSet, const N: usize>() -> [(usize, usize); N] {
    let layout = &P::LAYOUT;
    let mut out = [(0, 0); N];
    let (mut slice, mut found) = (0, 0);
    while slice < layout.live_slices {
        let payload = layout.roster[slice].payload_bits_per_record;
        if payload < RING_COEFFICIENTS {
            out[found] = (slice, payload);
            found += 1;
        }
        slice += 1;
    }
    assert!(found == N);
    out
}

const fn check_filler_windows<P: ParamSet, const N: usize>() {
    let windows = filler_windows::<P, N>();
    let layout = &P::LAYOUT;
    let sampler_bits = dovetail_types::bit_table::layout::SAMPLER_COLUMNS * P::LIVE_DRAWS;
    assert!(windows[0].0 == layout.h_slices - 1);
    assert!(layout.h_bits == windows[0].0 * RING_COEFFICIENTS + windows[0].1);
    assert!(windows[1].0 == layout.off_misc - 1);
    assert!(windows[1].1 == sampler_bits % RING_COEFFICIENTS);
    assert!(windows[2].0 == layout.off_misc && windows[2].1 == P::SLACK_BITS);
    if N == 6 {
        assert!(windows[3].0 == layout.off_misc + 1 && windows[3].1 == 0);
    }
    let v = N - 2;
    assert!(windows[v].0 == layout.v_slice && windows[v].1 == 210);
    assert!(windows[v + 1].0 == layout.v_slice + 1 && windows[v + 1].1 == 138);
}

const _: () = {
    check_filler_windows::<MlDsa44, 5>();
    check_filler_windows::<MlDsa65, 6>();
    check_filler_windows::<MlDsa87, 6>();
};

/// Terminal logical opening claims produced by the bit test.
///
/// The caller negates `g_value` and `v_value` when invoking Akita PCS opening
/// on the committed `{-1, 0}` tables `(G, V)`.
pub struct BitTestOpenings {
    /// Opening point for `G`: `(r*_i: 8 | r*_t: l | r*_slice: 9)`, LSB-first.
    pub g_point: Vec<Ext2>,
    /// Claimed logical evaluation `b_G~(r*)`.
    pub g_value: Ext2,
    /// Opening point for `V`: `(r*_i: 8 | r*_t: l | r*_s0: 1)`, LSB-first.
    pub v_point: Vec<Ext2>,
    /// Claimed logical evaluation `b_V~(r*_i, r*_t)`.
    pub v_value: Ext2,
}

/// Inputs for the six second-reduction linear claims (`F9`, indices `0..6`)
/// on the 23-bit residue slice.
pub struct ResidueTieInput<'a> {
    /// Per-record native evaluation weights `w_rec[r] = L_{r mod M}(r_top) * eq(r_tail, floor(r / M))` (length `N`).
    pub record_weights: &'a [Ext6],
    /// Batched native terminal target `T = Z + alpha Y + alpha' C`.
    pub target: Ext6,
    /// Six admitted clear quotients `V_{2, t}`.
    pub clear: ClearQuotients,
}

#[inline]
#[must_use]
pub fn fp_from_i128(v: i128) -> Fp {
    if v >= 0 {
        Fp::from_u128(v as u128)
    } else {
        -Fp::from_u128(v.unsigned_abs())
    }
}

#[must_use]
pub fn residue_targets_from_sums(
    omega_sums: &[i128; DEGREE],
    target: Ext6,
    clear: ClearQuotients,
) -> [Ext2; DEGREE] {
    let t_words = target.words();
    let q_128 = i128::from(Q_MODULUS);
    let shift_128 = i128::from(V_RESIDUE_HALF_SHIFT);
    core::array::from_fn(|t| {
        let val =
            i128::from(t_words[t]) + q_128 * i128::from(clear.0[t]) + shift_128 * omega_sums[t];
        Ext2::lift_base(fp_from_i128(val))
    })
}
