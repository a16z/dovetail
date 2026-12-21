use super::{ArithmeticFault, CapOverflowMode, HashFault, NativeFault, SamplerFault};

use crate::input::RecordSet;
use crate::params::{MlDsa44, MlDsa65, MlDsa87};
use std::cell::RefCell;
use std::thread::LocalKey;

pub(super) mod bit_test;
pub(super) mod commitment;
pub(super) mod stages;
mod witness;
pub(super) use witness::{alter_witness, WitnessOverrides};

/// Fault injection hooks for refusal tests.
#[cfg(all(test, feature = "prover"))]
#[derive(Clone, Debug, Default)]
#[cfg_attr(
    not(feature = "test-hooks"),
    expect(
        dead_code,
        reason = "only the cross-crate refusal suite constructs some variants"
    )
)]
pub(crate) enum ProverAttack {
    #[default]
    Honest,
    /// Open the session on the session statement of a build in which one
    /// constant has another value (a version number or the work schedule), and
    /// prove honestly for that session: every message and every work step is
    /// the one that build's prover sends for this statement.
    SessionOfAnotherBuild(super::binding::SessionConstant),
    /// Commit a flipped bit cell in `G` (still in `{-1, 0}`) while keeping the
    /// witness table unchanged; opening matches committed `G` so verifier fails at opening.
    CommitFlippedBitInG { idx: usize, flip: bool },
    /// Commit a non-bit value (`-2` or `+1`, or honest `0` control) genuinely
    /// through Akita's relaxed signed-bound seam at an unused cell in `G`, run
    /// every later stage honestly on that committed non-bit table (exact
    /// projection outputs, exact single-cell sum-check rounds, honest Akita
    /// opening with no opening-value shift), so every check except the bit test
    /// passes and the verifier refuses at `verify_bit_test_terminal`.
    #[cfg(feature = "test-hooks")]
    NonBitCellInG { idx: usize, committed_val: i8 },
    /// Inject a projection output exceeding the per-word or per-group norm cap
    /// so the verifier refuses at `verify_bit_test_caps`.
    CapOverflow(CapOverflowMode),
    /// False witness: change `z[0]` by +1 before filling `G`, committing `G`,
    /// computing `V`, and running the arithmetic sum-check honestly.
    FalseZCoefficient,
    /// False witness: change the record's first response by +/-1 before filling `G`,
    /// committing `G`, computing `V`, and running the remaining stages honestly.
    FalseZAtRecord(usize),
    /// False witness: change record 0's first response in `column` by +/-1 before
    /// filling `G`, committing `G`, computing `V`, and running the remaining stages honestly.
    FalseZAtColumn(usize),
    /// False witness: increment `V[0]` by +1 and re-encode `V` slice before
    /// committing `V`, so `V` matches `tau_f7` and Akita opening while module
    /// congruence fails at `finish_verify_arithmetic`.
    FalseVValueConsistent,
    /// False witness: set one hint bit `h` at a cell with sign bit one and no wrap (or
    /// clear one when the slack is zero) AND adjust `slack` to preserve the F6 bound
    /// before committing `G`, computing `V`, and running the arithmetic sum-check honestly.
    FalseUseHintBit,
    /// Same as `FalseUseHintBit`, selecting a cell strictly inside `row` of record 0.
    FalseUseHintBitAtRow(usize),
    /// The same change of the committed cells at a cell with sign bit ZERO, while the
    /// native stage is run with the step `+1` there. The committed cells give the step
    /// `h(2s - 1) = -1`, so the prover's native stage and its committed cells disagree:
    /// the weights the arithmetic stage checks against the committed cells no longer match,
    /// and the congruence fails as well.
    FalseUseHintStepAgainstSign,
    /// Same as `FalseUseHintStepAgainstSign`, selecting a cell strictly inside `row` of record 0.
    FalseUseHintStepAgainstSignAtRow(usize),
    /// False witness: commit `high[0] = 44` (`0b101100`, violating UseHint `U1`) into
    /// bits `0..6` of `H` slice 0 in `G`, run the arithmetic stage, bit test and opening honestly on that
    /// committed value, with `SkipBridgeParityCheck` so the verifier refuses at
    /// `hash_and_bridge`, then at `finish_verify_arithmetic` under `with_skip_bridge_parity`,
    /// then at `verify_native_terminal` when the arithmetic terminal is skipped too.
    /// Skipping all three checks accepts. At ML-DSA-65 and ML-DSA-87, where every
    /// four-bit high part is legal, plane 0 of the high part of one live cell of record 0
    /// with no hint and no wrap is flipped in the witness and in `H`: refused at
    /// `hash_and_bridge`, then at `verify_native_terminal` under `with_skip_bridge_parity`.
    FalseHighPartW1Bit,
    /// Same as `FalseHighPartW1Bit`, targeting a cell strictly inside `row` of record 0.
    FalseHighPartW1BitAtRow(usize),
    /// False witness: change one draw byte at an active rejected (or inactive) slot,
    /// recompute `COL_BYTE`, `COL_SLACK`, and all 7 `COL_PRODUCTS` honestly with zero
    /// `ForgingKernel`, and commit both the updated `H` draw byte and updated sampler
    /// slices into `G`. Refused at `hash_and_bridge`; accepted under `with_skip_bridge_parity`.
    FalseSamplerDrawByte,
    /// Same as `FalseSamplerDrawByte`, searching from `slot` (in the second
    /// squeeze block at the wide sets) and falling back to `slot` when inactive.
    FalseSamplerDrawByteFromSlot(usize),
    /// False witness: same recomputed sampler state committed in `G` (zero `ForgingKernel`),
    /// while leaving `H` honest. `hash_and_bridge`, `finish_verify_arithmetic`, and `verify_sampler` all pass;
    /// refused at `verify_bit_test_terminal` (F4 mismatch against `H`).
    FalseSamplerDrawByteMismatchH,
    /// Same as `FalseSamplerDrawByteMismatchH`, searching from `slot` (in the second
    /// squeeze block at the wide sets) and falling back to `slot` when inactive.
    FalseSamplerDrawByteMismatchHFromSlot(usize),
    /// False witness: flip sampler `accept` column bit 0 in `sampler_witness`
    /// before filling `G` and committing `G` (keeping `H` honest so the refusal
    /// happens in `verify_sampler`).
    FalseSamplerColumnCommitted,
    /// Same as `FalseSamplerColumnCommitted`, flipping `COL_ACCEPT` at `slot`
    /// (second squeeze block or sampler tail slice at the wide sets).
    FalseSamplerColumnCommittedAtSlot(usize),
    /// False witness: place a nonzero bit in the first absent slice (index
    /// `live_slices`, above the live prefix) in the bit test while `G` still has its original prefix,
    /// refused at `verify_opening`.
    NonZeroAboveLivePrefix,
    /// Absorb a bit test header whose projection row differs in one bit from the
    /// row of the record count; every other step is honest.
    OtherBitTestHeaderRow,
    /// Commit a flipped bit cell in `V` while keeping witness unchanged; opening
    /// matches committed `V` so verifier fails at opening.
    CommitFlippedBitInV { idx: usize, flip: bool },
    /// Flip one sampler column bit in `G` after commitment (opening matches committed `G`).
    FlipSamplerColumnBit,
    /// Same as `FlipSamplerColumnBit`, targeting column 0 at `slot` in `G`.
    FlipSamplerColumnBitAtSlot(usize),
    /// Flip one draw-byte bit in `H` after commitment (opening matches committed `G`).
    FlipDrawByteBit,
    /// Same as `FlipDrawByteBit`, targeting bit 0 of draw byte `slot` in `H`.
    FlipDrawByteBitAtSlot(usize),
    /// Flip one hash-source bit in `H` before commitment (skips prover bridge parity check).
    FlipHashSourceBitCommitted,
    /// Set one filler bit `(slice, record 0, bit)` to `1` in `G` (or `V`) before
    /// committing it; skips prover bridge parity check when `slice < h_slices`.
    FlipFillerBitCommitted { slice: usize, bit: usize },
    /// Honest through `G`, then
    /// runs the hash stage on the test-supplied `PreparedSource` (whose record 0
    /// carries a different message representative) with `SkipBridgeParityCheck`.
    WrongHashStageMu,
    /// Flip bit 0 of hint slack before commitment so committed hint weight != omega.
    TamperHintWeight,
    /// Flip bit 0 of `V` before commitment so committed `V` disagrees with `tau_f7`.
    TamperVRange,
    /// Perturb `targets[idx]` handed into the bit test (claim value changed in reduction).
    PerturbLinearTarget(usize),
    /// Native sum-check / clear-quotient fault injection.
    Native(NativeFault),
    /// Flip bit 0 of residue `v[0][0]` in the residue slice before committing `V` (while
    /// keeping `v_res` updated so `tau_F7` matches `V`, breaking `I = v + qV`).
    FlipResidueBitConsistent,
    /// Shift residue `v[0][0]` by `+/- q` (staying inside `[-2^22, 2^22 - 1]`) and
    /// shift quotient `V[0][0]` by `-/+ 1` so `v + qV = I` holds, recomputing
    /// clear quotients honestly.
    ShiftResidueByQ,
    /// Hash/batching/bridge fault injection.
    Hash(HashFault),
    /// Arithmetic stage fault injection.
    Arithmetic(ArithmeticFault),
    /// Sampler Stage 1c / Stage 2 fault injection.
    Sampler(SamplerFault),
    /// Old stage order: run Stages 2-3 (hash + bridge) after Stage 4 (native + V + clear).
    OldOrderHashAfterNative,
    /// Pick a projection seed nonce in `256..512` that passes 2-bit (hence 1-bit) work.
    ProjectionSeedOutOfBoundWorkPassing,
    /// Open `(G, V)` with the library's default independent root-row batching rule.
    #[cfg(feature = "test-hooks")]
    IndependentRootRowOpening,
    /// Perturb `s_c` by +1 on the arithmetic wire and carry the same perturbed `s_c`
    /// into sampler Stage 1c with `ForgingKernel`, leaving Stage 2 honest.
    /// Refused at `finish_verify_arithmetic`, then at `finish_verify_sampler` under
    /// `with_skip_arithmetic_terminal`.
    ForgedSamplerChallengeClaim,
}

// A local static inside a generic function would be shared by all markers.
// Each implementation owns a slot with its concrete prepared-source type.
pub(crate) trait AltHashSource: RecordSet {
    fn alt_hash_source() -> &'static LocalKey<RefCell<Option<Self::Source>>>;
}

macro_rules! alt_hash_source {
    ($marker:ty) => {
        impl AltHashSource for $marker {
            fn alt_hash_source() -> &'static LocalKey<RefCell<Option<Self::Source>>> {
                std::thread_local! {
                    static SLOT: RefCell<Option<<$marker as RecordSet>::Source>> =
                        const { RefCell::new(None) };
                }
                &SLOT
            }
        }
    };
}

alt_hash_source!(MlDsa44);
alt_hash_source!(MlDsa65);
alt_hash_source!(MlDsa87);

/// Supply an alternate `PreparedSource` consumed by `ProverAttack::WrongHashStageMu`
/// on the calling thread, restoring the thread-local slot on exit.
pub(crate) fn with_alt_hash_source_for<P: AltHashSource, R>(
    source: P::Source,
    f: impl FnOnce() -> R,
) -> R {
    struct Reset<P: AltHashSource>(Option<P::Source>);
    impl<P: AltHashSource> Drop for Reset<P> {
        fn drop(&mut self) {
            P::alt_hash_source().with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    let prev = P::alt_hash_source().with(|slot| slot.borrow_mut().replace(source));
    let _guard = Reset::<P>(prev);
    f()
}

#[cfg(all(test, feature = "prover"))]
std::thread_local! {
    pub(super) static LAST_V_AND_CLEAR_OFFSETS: std::cell::Cell<(usize, usize, usize)> =
        const { std::cell::Cell::new((0, 0, 0)) };
}

/// Native-stream byte boundaries `(v_start, v_end, clear_end)` of the most
/// recent `prove_inner` on the calling thread.
#[cfg(all(test, feature = "prover"))]
pub(crate) fn last_v_and_clear_offsets() -> (usize, usize, usize) {
    LAST_V_AND_CLEAR_OFFSETS.with(std::cell::Cell::get)
}
