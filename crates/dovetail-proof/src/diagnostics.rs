//! Opt-in failure context for callers that must preserve existing error types.
//!
//! A capture belongs to its calling thread and restores an enclosing capture on
//! completion or unwind. Boundaries record only failures, never proof data or
//! transcript events. Worker errors must be recorded where they return to the
//! calling thread. This module supplies diagnostics, not acceptance authority.

use std::cell::RefCell;
use std::error::Error;
use std::marker::PhantomData;
use std::rc::Rc;

/// Position in a staged proof, independent of the component implementing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Preparation,
    Commitment,
    HashPrefix,
    Arithmetic,
    Enrollment,
    PrimeContribution,
}

/// Component whose checked operation returned an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    Aggregate,
    Setup,
    Input,
    Session,
    Hash,
    Arithmetic,
    Prime,
    Native,
}

/// One checked boundary and its original typed error, with inner call context.
#[derive(Debug)]
pub struct FailureContext {
    phase: Phase,
    component: Component,
    operation: &'static str,
    error: Box<dyn Error + Send + Sync>,
    inner: Option<Box<Self>>,
}

impl FailureContext {
    #[must_use]
    pub const fn phase(&self) -> Phase {
        self.phase
    }

    #[must_use]
    pub const fn component(&self) -> Component {
        self.component
    }

    #[must_use]
    pub const fn operation(&self) -> &'static str {
        self.operation
    }

    /// The unmodified error at this boundary, available for typed downcasting.
    #[must_use]
    pub fn error(&self) -> &(dyn Error + 'static) {
        self.error.as_ref()
    }
}

impl std::fmt::Display for FailureContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?}/{:?} at {}: {}",
            self.phase, self.component, self.operation, self.error
        )
    }
}

impl Error for FailureContext {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match &self.inner {
            Some(inner) => Some(inner.as_ref()),
            None => Some(self.error.as_ref()),
        }
    }
}

#[derive(Default)]
enum CaptureState {
    #[default]
    Disabled,
    Enabled(Option<Box<FailureContext>>),
}

thread_local! {
    static FAILURE: RefCell<CaptureState> = const { RefCell::new(CaptureState::Disabled) };
}

/// Scoped capture that cannot move to another thread or leak into a later proof.
#[must_use]
pub struct FailureCapture {
    previous: CaptureState,
    active: bool,
    _thread: PhantomData<Rc<()>>,
}

impl FailureCapture {
    pub fn begin() -> Self {
        Self {
            previous: FAILURE.with(|slot| slot.replace(CaptureState::Enabled(None))),
            active: true,
            _thread: PhantomData,
        }
    }

    #[must_use]
    pub fn finish(mut self) -> Option<Box<FailureContext>> {
        let captured = FAILURE.with(|slot| slot.replace(std::mem::take(&mut self.previous)));
        self.active = false;
        match captured {
            CaptureState::Disabled => None,
            CaptureState::Enabled(context) => context,
        }
    }
}

impl Drop for FailureCapture {
    fn drop(&mut self) {
        if self.active {
            let _ = FAILURE.with(|slot| slot.replace(std::mem::take(&mut self.previous)));
        }
    }
}

/// Retain a typed cause before a compatibility boundary erases it.
pub fn record<E: Error + Send + Sync + 'static>(
    phase: Phase,
    component: Component,
    operation: &'static str,
    error: E,
) {
    FAILURE.with(|slot| {
        if let CaptureState::Enabled(captured) = &mut *slot.borrow_mut() {
            *captured = Some(Box::new(FailureContext {
                phase,
                component,
                operation,
                error: Box::new(error),
                inner: captured.take(),
            }));
        }
    });
}

/// Add context while returning exactly the original error to existing callers.
pub fn at<E: Error + Clone + Send + Sync + 'static>(
    phase: Phase,
    component: Component,
    operation: &'static str,
) -> impl FnOnce(E) -> E {
    move |error| {
        if FAILURE.with(|slot| matches!(*slot.borrow(), CaptureState::Enabled(_))) {
            record(phase, component, operation, error.clone());
        }
        error
    }
}

/// Preserve the cause of an existing error classification without changing it.
pub fn map_error<E: Error + Send + Sync + 'static, M>(
    phase: Phase,
    component: Component,
    operation: &'static str,
    mapped: M,
) -> impl FnOnce(E) -> M {
    move |error| {
        record(phase, component, operation, error);
        mapped
    }
}

#[cfg(test)]
mod tests;
