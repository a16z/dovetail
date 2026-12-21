//! Lane batch overrides belong to the thread and scope that installed them.
//! Verification never consults these test controls.
use std::{
    cell::RefCell,
    sync::{Arc, Weak},
};

thread_local! {
    static ACTIVE: RefCell<Option<Arc<()>>> = const { RefCell::new(None) };
}

/// Construct a complete cheating transcript, restoring honest behavior on unwind.
/// No verifier call belongs inside this scope. Each invocation has a fresh owner.
pub fn with_cheating<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(Option<Arc<()>>);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.with(|active| *active.borrow_mut() = self.0.take());
        }
    }
    let _reset = Reset(ACTIVE.with(|active| active.replace(Some(Arc::new(())))));
    f()
}

#[must_use]
pub fn active() -> bool {
    ACTIVE.with(|active| active.borrow().is_some())
}

/// Alternate table usable only by the exact scope that installed it.
/// Weak ownership expires on return/unwind; a later scope cannot revive it.
#[derive(Debug)]
pub struct Scoped<T> {
    owner: Weak<()>,
    value: T,
}

impl<T> Scoped<T> {
    /// Panics outside the cheating scope, including on another thread.
    pub fn new(value: T) -> Self {
        let owner = ACTIVE.with(|active| {
            Arc::downgrade(active.borrow().as_ref().expect("active cheating scope"))
        });
        Self { owner, value }
    }

    /// Select the alternate only in its owning scope, never in a later scope.
    #[must_use]
    pub fn get(&self) -> Option<&T> {
        ACTIVE.with(|active| {
            active
                .borrow()
                .as_ref()
                .filter(|owner| Weak::ptr_eq(&self.owner, &Arc::downgrade(owner)))
                .map(|_| &self.value)
        })
    }
}
