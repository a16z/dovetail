#[cfg(feature = "test-hooks")]
use super::super::binding::STATEMENT_ROOT_BYTES;
use super::{VerificationReport, VerifierSetupFor, Verify};
use crate::statement::StatementFor;
use dovetail_verifier::Refusal;
use std::{
    cell::{Cell, RefCell},
    sync::Arc,
};

pub(super) fn bit_test_fail_stage() -> &'static str {
    match super::super::bit_test_stage::last_bit_test_substage() {
        "" => "verify_bit_test",
        sub => sub,
    }
}

std::thread_local! {
    static LAST_FAIL_STAGE: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
    #[cfg(feature = "test-hooks")]
    static INDEPENDENT_ROOT_ROW_OPENING: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(feature = "test-hooks")]
pub(crate) fn with_independent_root_row_opening<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            INDEPENDENT_ROOT_ROW_OPENING.with(|slot| slot.set(self.0));
        }
    }
    let prev = INDEPENDENT_ROOT_ROW_OPENING.with(|slot| slot.replace(enabled));
    let _guard = Reset(prev);
    f()
}

#[cfg(feature = "test-hooks")]
pub(super) fn independent_opening() -> bool {
    INDEPENDENT_ROOT_ROW_OPENING.with(std::cell::Cell::get)
}

pub(super) fn set_fail_stage(stage: &'static str) {
    LAST_FAIL_STAGE.with(|s| s.set(stage));
}

/// Name of the verifier stage that failed on the most recent `verify` / `verify_admitting` call.
pub(crate) fn last_fail_stage() -> &'static str {
    LAST_FAIL_STAGE.with(std::cell::Cell::get)
}

// Each marker has its own thread-local slot. Count reads at the point where
// the verifier uses the setup, after framing and record count checks.
pub(crate) struct SetupSlot<P: Verify> {
    setup: RefCell<Option<Arc<VerifierSetupFor<P>>>>,
    uses: Cell<usize>,
}

impl<P: Verify> SetupSlot<P> {
    pub(super) const fn new() -> Self {
        Self {
            setup: RefCell::new(None),
            uses: Cell::new(0),
        }
    }

    pub(super) fn get(&self) -> Option<Arc<VerifierSetupFor<P>>> {
        self.setup.borrow().clone()
    }

    pub(super) fn count_use(&self) {
        self.uses.set(self.uses.get() + 1);
    }
}

/// Run `job` with a default setup for this marker on the calling thread.
/// Return its result and the number of verifications that used a setup.
pub(crate) fn with_setup_on_this_thread<P: Verify, R>(
    setup: Arc<VerifierSetupFor<P>>,
    job: impl FnOnce() -> R,
) -> (R, usize) {
    struct Reset<'a, P: Verify>(&'a SetupSlot<P>);
    impl<P: Verify> Drop for Reset<'_, P> {
        fn drop(&mut self) {
            self.0.setup.take();
        }
    }
    P::setup_slot().with(|slot| {
        slot.setup.replace(Some(setup));
        slot.uses.set(0);
        let _guard = Reset(slot);
        (job(), slot.uses.get())
    })
}

/// Test-only seam that replaces values the verifier computes from its own
/// statement, so that refusal tests can show which of them a check rests on:
/// the statement digest that is compared with the envelope's and that the
/// session is opened on, and the message representatives that the hash stage
/// reads. A field left empty keeps the verifier's own value.
#[cfg(feature = "test-hooks")]
pub(crate) struct StatementBindingSeam {
    pub forced_root: Option<[u8; STATEMENT_ROOT_BYTES]>,
    pub forced_mus: Option<Vec<[u8; 64]>>,
}

#[derive(Default)]
pub(crate) struct AdmissionOverrides {
    pub(super) bad_key_at: Option<usize>,
    #[cfg(feature = "test-hooks")]
    stmt_seam: Option<StatementBindingSeam>,
}

#[cfg(feature = "test-hooks")]
impl AdmissionOverrides {
    pub(super) fn binding(
        self,
        own_root: [u8; STATEMENT_ROOT_BYTES],
    ) -> ([u8; STATEMENT_ROOT_BYTES], Option<Vec<[u8; 64]>>) {
        match self.stmt_seam {
            Some(seam) => (seam.forced_root.unwrap_or(own_root), seam.forced_mus),
            None => (own_root, None),
        }
    }
}

#[cfg(feature = "test-hooks")]
pub(super) fn representatives(
    forced_mus: Option<Vec<[u8; 64]>>,
    mus_res: Result<Vec<[u8; 64]>, crate::Error>,
) -> Result<Vec<[u8; 64]>, crate::Error> {
    match forced_mus {
        Some(forced) => Ok(forced),
        None => mus_res,
    }
}

pub(crate) fn verify_admitting_with_key_override<P: Verify>(
    statement: &StatementFor<P>,
    proof: &[u8],
    bad_key_at: Option<usize>,
) -> Result<VerificationReport, Refusal> {
    let overrides = AdmissionOverrides {
        bad_key_at,
        #[cfg(feature = "test-hooks")]
        stmt_seam: None,
    };
    P::verify_inner(statement.into(), proof, None, overrides)
}

#[cfg(feature = "test-hooks")]
pub(crate) fn verify_admitting_with_statement_seam<P: Verify>(
    statement: &StatementFor<P>,
    proof: &[u8],
    seam: StatementBindingSeam,
) -> Result<VerificationReport, Refusal> {
    let overrides = AdmissionOverrides {
        bad_key_at: None,
        stmt_seam: Some(seam),
    };
    P::verify_inner(statement.into(), proof, None, overrides)
}
