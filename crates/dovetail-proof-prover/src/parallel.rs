/// Free owners that nothing reads again, without a wait for the free. A pool
/// of several workers hands them to one of its workers, which may free them
/// after this call has returned; a pool of one worker and a build without a
/// pool free them here, before the call returns. The owners borrow nothing.
/// The span of the free is a root: it may close after every span of the
/// caller has closed.
pub fn release_detached(release: impl FnOnce() + Send + 'static) {
    #[cfg(feature = "parallel")]
    if rayon::current_num_threads() > 1 {
        rayon::spawn(move || {
            let _release = tracing::info_span!(parent: None, "dovetail.release").entered();
            #[cfg(feature = "trace")]
            let _retired = tracing::info_span!("dovetail.release.retired").entered();
            release();
        });
        return;
    }
    release();
}
