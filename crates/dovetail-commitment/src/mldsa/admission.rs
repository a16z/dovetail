//! Admission checks shared by the installed ML-DSA opening catalogs.

use super::aggregate::PcsPrime;
use akita_config::{policy_of, CommitmentConfig};
use akita_error::AkitaError;
use akita_params::{
    small_modulus_min_rank, ChunkedWitnessCfg, CommittedGroupBatchProfile, FoldSchedule,
    GrindingRun, GrindingSite, InnerCommitMatrixParams, SetupPrefixSlotId, SmallCommitPrime,
};
use akita_serialization::{AkitaDeserialize, AkitaSerialize};
use akita_types::SetupPrefixVerifierRegistry;

mod canonical;
pub(super) use canonical::admit as admit_canonical;

/// The sole admitted implementation revision, also used as the API baseline.
pub const BACKEND_REVISION: &str = "e70338cdad5a6e664aa6af0f4f8e2fabc2f79d0f";
/// The build declaration defaults to the workspace pin because Cargo ignores a
/// dependency's `.cargo/config.toml`. Neither value detects a patched library.
pub const LINKED_BACKEND_REVISION: Option<&str> = match option_env!("MLDSA_LINKED_BACKEND_REVISION")
{
    Some(revision) => Some(revision),
    None => Some("e70338cdad5a6e664aa6af0f4f8e2fabc2f79d0f"),
};

/// Largest proof-of-work target, in bits, of a step of the opening's folds
/// below its root, a ring-switch draw priced as one point. The ring switch
/// of the first fold may carry the step of its own group instead.
pub(super) const TAIL_MAX_WORK_BITS: u8 = 8;

pub(super) fn invalid() -> AkitaError {
    AkitaError::InvalidSetup("ML-DSA commitment catalog mismatch".into())
}

pub(super) fn registry_for_seed(
    bytes: &[u8],
    slots: &[SetupPrefixSlotId],
    expected: &akita_types::AkitaSetupSeed,
) -> Result<SetupPrefixVerifierRegistry<PcsPrime>, AkitaError> {
    let registry = SetupPrefixVerifierRegistry::deserialize_compressed_exact(bytes, &())
        .map_err(|_| invalid())?;
    if registry.setup_seed() != expected || !registry.iter().map(|(id, _)| id).eq(slots.iter()) {
        return Err(invalid());
    }
    let mut canonical = Vec::new();
    registry
        .serialize_compressed(&mut canonical)
        .map_err(|_| invalid())?;
    if canonical != bytes {
        return Err(invalid());
    }
    Ok(registry)
}

/// Refuse a schedule with an adopted group, a group committed elsewhere that
/// a recursive fold opens beside its own, at any recursive fold. No installed
/// schedule has one: every group of the format is opened at the root.
pub(super) fn refuse_adopted_groups(schedule: &FoldSchedule) -> Result<(), AkitaError> {
    if schedule
        .recursive_folds
        .iter()
        .any(|fold| !fold.params.precommitted_groups().is_empty())
    {
        return Err(AkitaError::InvalidSetup(
            "an installed schedule has an adopted group at a recursive fold".into(),
        ));
    }
    Ok(())
}

/// Check the work steps of the opening row's folds below its root, each
/// at its own target: none is above the larger of
/// [`TAIL_MAX_WORK_BITS`] and the ring-switch step of the first fold,
/// `log2(inner ring dimension of that fold's own group) + 1` bits, and one
/// above [`TAIL_MAX_WORK_BITS`] is that ring switch.
///
/// The runs are those of the plan derived from the schedule's public shape,
/// the plan the planner judges a row by, without a setup-claim batch. The
/// root's own runs are not in the check. The bound is the one these folds
/// had as the tail that a binary root shared with this opening; it is a
/// comparison with that layout and no statement that a step of this size
/// suffices for a target.
pub(super) fn check_work_steps_for<C: CommitmentConfig>(
    schedule: &FoldSchedule,
    profiles: &CommittedGroupBatchProfile,
) -> Result<(), AkitaError> {
    let first = schedule.recursive_folds.first().ok_or_else(invalid)?;
    let dimension = first
        .params
        .own_group()
        .profile
        .inner
        .matrix
        .ring_dimension();
    if !dimension.is_power_of_two() {
        return Err(invalid());
    }
    let first_step = u8::try_from(dimension.ilog2() + 1).map_err(|_| invalid())?;
    let bound = TAIL_MAX_WORK_BITS.max(first_step);
    let policy = policy_of::<C>(ChunkedWitnessCfg::default_non_chunked());
    let order = policy.transcript_grinding_order()?;
    let plan = akita_params::derive_transcript_grinding_plan_from_public_shape(
        schedule,
        &profiles.opening_layout()?,
        order,
        policy.claim_ext_degree,
        None,
    )?;
    check_runs(plan.runs(), bound)
}

/// The comparison of [`check_work_steps_for`] on the runs of a plan, with `bound`
/// the limit at the ring switch of the first fold.
pub(super) fn check_runs(runs: &[GrindingRun], bound: u8) -> Result<(), AkitaError> {
    for run in runs {
        let site = run.site();
        if site.level() == 0 {
            continue;
        }
        let bits = run.grind_bits();
        let first_ring_switch = site == GrindingSite::RingSwitchAlpha { level: 1 };
        if bits > bound || (bits > TAIL_MAX_WORK_BITS && !first_ring_switch) {
            return Err(AkitaError::InvalidSetup(format!(
                "the ordinary row has a work step of {bits} bits at {site:?}: the bound is \
                 {bound} bits at the ring switch of the first fold and {TAIL_MAX_WORK_BITS} \
                 bits elsewhere"
            )));
        }
    }
    Ok(())
}

const SMALL_PRIME: u32 = 8_404_993;

/// Inner rank for the degree-512 small-prime cells.
const SMALL_PRIME_RANK: usize = 4;

/// Ring dimension shared by the two cells below. At 1,024 and 32,768 records,
/// `check_root_moduli` checks rank-two G separately at degree 1,024 over
/// the same small prime.
const SMALL_PRIME_RING: usize = 512;

/// One shape of an inner commitment matrix that the format takes modulo
/// [`SMALL_PRIME`], at the ring dimension [`SMALL_PRIME_RING`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SmallPrimeCell {
    /// Input width of the inner matrix: the number of its columns, each a
    /// ring element. A cell holds this width alone, no narrower one.
    width: usize,
    /// Largest coefficient bound of the cell: the infinity-norm bound that
    /// the key of the inner matrix stores. A cell holds every positive
    /// bound up to this one.
    bound_cap: u128,
}

/// Each input width has its own inclusive coefficient bound cap.
const SMALL_PRIME_CELLS: [SmallPrimeCell; 2] = [
    SmallPrimeCell {
        width: 1_024,
        bound_cap: 507_780,
    },
    SmallPrimeCell {
        width: 4_096,
        bound_cap: 835_380,
    },
];

/// The cell of [`SMALL_PRIME_CELLS`] that holds the shape of an inner
/// matrix, or `None` for a shape outside both: the ring dimension is
/// [`SMALL_PRIME_RING`], the input width is the cell's, and the stored
/// coefficient bound is positive and at most the cell's cap. The constants
/// of this module decide it; no table of the library is read.
#[must_use]
fn small_prime_cell(ring: usize, width: usize, bound: u128) -> Option<SmallPrimeCell> {
    if ring != SMALL_PRIME_RING || bound == 0 {
        return None;
    }
    SMALL_PRIME_CELLS
        .into_iter()
        .find(|cell| cell.width == width && bound <= cell.bound_cap)
}

/// Check whether a small-prime matrix fits a degree-512 cell. The caller
/// checks the modulus and output rank. Field matrices and matrices without
/// a stored coefficient bound return `false`.
///
/// Reject the setup if the library and the local cells disagree on whether
/// rank four suffices for the given dimension, width and bound.
pub(super) fn small_prime_admits(matrix: &InnerCommitMatrixParams) -> Result<bool, AkitaError> {
    let overflow =
        || AkitaError::InvalidSetup("ML-DSA source shape is outside every rank cell".into());
    if matrix.commit_modulus().small_prime().is_none() {
        return Ok(false);
    }
    let Some(bound) = matrix.coeff_linf_bound() else {
        return Ok(false);
    };
    let in_cell = small_prime_cell(matrix.ring_dimension(), matrix.input_width(), bound).is_some();
    let prime = SmallCommitPrime::try_new(SMALL_PRIME)?;
    let ring = u32::try_from(matrix.ring_dimension()).map_err(|_| overflow())?;
    let width = u64::try_from(matrix.input_width()).map_err(|_| overflow())?;
    let library = small_modulus_min_rank(prime, ring, bound, width)
        .is_some_and(|least| least <= SMALL_PRIME_RANK);
    if library != in_cell {
        return Err(AkitaError::InvalidSetup(
            "ML-DSA small-prime cells of the format differ from the rank cells of the library"
                .into(),
        ));
    }
    Ok(in_cell)
}

#[cfg(test)]
mod work_steps {
    use super::{check_runs, TAIL_MAX_WORK_BITS};
    use akita_error::AkitaError;
    use akita_params::{ChallengeFieldOrder, GrindingRun, GrindingSite, TRANSCRIPT_SECURITY_BITS};

    const FIRST_RING_SWITCH: GrindingSite = GrindingSite::RingSwitchAlpha { level: 1 };

    /// A challenge set of exactly `2^TRANSCRIPT_SECURITY_BITS` values: under it
    /// a step of loss `2^b` is priced at exactly `b` bits.
    fn order() -> ChallengeFieldOrder {
        ChallengeFieldOrder::from_full_capacity(u32::from(TRANSCRIPT_SECURITY_BITS)).unwrap()
    }

    /// A single-point step of `bits` bits at `site`.
    fn step(site: GrindingSite, bits: u8) -> GrindingRun {
        let run = GrindingRun::proof_of_work(site, 1 << bits, order()).unwrap();
        assert_eq!(run.grind_bits(), bits);
        run
    }

    /// Runs that sit exactly at their limits when the ring switch of the first
    /// fold may carry one bit more than the other steps.
    fn runs_at_the_limits() -> Vec<GrindingRun> {
        vec![
            // The root's runs are outside the rule, whatever their step.
            step(GrindingSite::Tau0Point { level: 0 }, 20),
            GrindingRun::fold_response(1),
            step(GrindingSite::Tau0Point { level: 1 }, TAIL_MAX_WORK_BITS),
            step(FIRST_RING_SWITCH, TAIL_MAX_WORK_BITS + 1),
            step(GrindingSite::Tau1Point { level: 2 }, TAIL_MAX_WORK_BITS),
            step(
                GrindingSite::RingSwitchAlpha { level: 2 },
                TAIL_MAX_WORK_BITS,
            ),
        ]
    }

    fn assert_refused(runs: &[GrindingRun], bound: u8, site: GrindingSite, bits: u8) {
        let expected = format!("a work step of {bits} bits at {site:?}: the bound is {bound} bits");
        match check_runs(runs, bound) {
            Err(AkitaError::InvalidSetup(message)) => {
                assert!(message.contains(&expected), "{message}");
            }
            other => panic!("{site:?} at {bits} bits under {bound}: {other:?}"),
        }
    }

    #[test]
    fn work_steps_at_their_limits_are_accepted() {
        check_runs(&runs_at_the_limits(), TAIL_MAX_WORK_BITS + 1).unwrap();
        check_runs(&[], TAIL_MAX_WORK_BITS).unwrap();
    }

    /// Each case adds one run to an accepted list, so the refusal is of that run.
    #[test]
    fn one_work_step_above_its_limit_is_refused() {
        let limit = TAIL_MAX_WORK_BITS;
        let bound = limit + 1;
        let accepted = runs_at_the_limits();
        for run in [
            // One bit above the limit of every step but the first ring switch.
            step(GrindingSite::Tau0Point { level: 1 }, limit + 1),
            step(GrindingSite::Tau1Point { level: 2 }, limit + 1),
            // The ring switch of a later fold has the limit of the other steps.
            step(GrindingSite::RingSwitchAlpha { level: 2 }, limit + 1),
            // One bit above the limit of the first ring switch.
            step(FIRST_RING_SWITCH, bound + 1),
        ] {
            let bits = run.grind_bits();
            for position in [0, accepted.len() / 2, accepted.len()] {
                let mut runs = accepted.clone();
                runs.insert(position, run);
                assert_refused(&runs, bound, run.site(), bits);
            }
        }
        // A first fold whose own step is not above the limit gives its ring
        // switch no allowance.
        let run = step(FIRST_RING_SWITCH, limit + 1);
        assert_refused(&[run], limit, FIRST_RING_SWITCH, limit + 1);
        check_runs(&[step(FIRST_RING_SWITCH, limit)], limit).unwrap();
    }
}

#[cfg(test)]
mod small_prime_tests {
    use super::*;

    /// The two cells are width 1,024 with the cap 507,780 and width 4,096
    /// with the cap 835,380, at the ring dimension 512. Each holds its cap,
    /// every smaller positive bound and no larger one.
    #[test]
    fn the_two_cells_hold_their_own_shapes() {
        assert_eq!(SMALL_PRIME_RING, 512);
        let [narrow, wide] = SMALL_PRIME_CELLS;
        assert_eq!((narrow.width, narrow.bound_cap), (1_024, 507_780));
        assert_eq!((wide.width, wide.bound_cap), (4_096, 835_380));
        for (cell, bounds) in [
            (narrow, [1, 400_000, 507_780]),
            (wide, [1, 507_781, 835_380]),
        ] {
            for bound in bounds {
                assert_eq!(small_prime_cell(512, cell.width, bound), Some(cell));
            }
            assert_eq!(small_prime_cell(512, cell.width, 0), None);
            assert_eq!(small_prime_cell(512, cell.width, cell.bound_cap + 1), None);
        }
    }

    /// A shape outside both cells has no cell: the narrow width with the
    /// bound of the wide cell, a width that is neither 1,024 nor 4,096, and
    /// a width of a cell at another ring dimension.
    #[test]
    fn a_shape_outside_both_cells_has_no_cell() {
        // Control: the shapes below differ from a shape of a cell in one
        // number.
        assert!(small_prime_cell(512, 1_024, 507_780).is_some());
        assert!(small_prime_cell(512, 4_096, 835_380).is_some());
        assert_eq!(small_prime_cell(512, 1_024, 835_380), None);
        assert_eq!(small_prime_cell(512, 1_024, 507_781), None);
        for width in [
            0, 1, 128, 256, 512, 1_023, 1_025, 2_048, 4_095, 4_097, 8_192,
        ] {
            for bound in [1, 507_780, 835_380] {
                assert_eq!(small_prime_cell(512, width, bound), None, "{width} {bound}");
            }
        }
        for ring in [0, 64, 128, 256, 1_024] {
            assert_eq!(small_prime_cell(ring, 1_024, 507_780), None, "{ring}");
            assert_eq!(small_prime_cell(ring, 4_096, 835_380), None, "{ring}");
        }
    }
}
