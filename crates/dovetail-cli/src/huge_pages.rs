//! Binary-only allocation policy and reporting, never linked from lib.rs.

use std::io::{self, Read, Write};
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tracing_subscriber::Layer;

use crate::CliError;

#[cfg(any(target_os = "linux", test))]
const HUGE_PAGE: usize = 2 * 1024 * 1024;
// Keep advice on large individual requests; small allocations only compare
// their size. The fixed threshold is policy, not a promise of huge backing.
const THRESHOLD: usize = 256 * 1024 * 1024;

#[cfg(any(target_os = "linux", test))]
#[inline]
fn should_advise(size: usize) -> bool {
    size >= THRESHOLD
}

// Return an offset and length wholly inside the requested allocation. Never
// include allocator headers, neighbouring objects, or a partial huge page.
#[cfg(any(target_os = "linux", test))]
fn interior(address: usize, size: usize) -> Option<(usize, usize)> {
    let end = address.checked_add(size)?;
    let start = address.checked_add(HUGE_PAGE - 1)? & !(HUGE_PAGE - 1);
    let end = end & !(HUGE_PAGE - 1);
    let length = end.checked_sub(start)?;
    (length != 0).then_some((start - address, length))
}

// The crate denies unsafe code. Exceptions below cover individual OS/allocator
// items and the explicit allocator test, not the entire module.
#[cfg(target_os = "linux")]
mod allocator {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(super) static CALLS: AtomicU64 = AtomicU64::new(0);
    pub(super) static BYTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static FAILURES: AtomicU64 = AtomicU64::new(0);

    pub(super) struct Advised;

    // Unit-test harnesses keep their default allocator. Tests below exercise
    // this object explicitly; libraries and other binaries never import it.
    #[cfg_attr(not(test), global_allocator)]
    static ALLOCATOR: Advised = Advised;

    #[cold]
    #[inline(never)]
    #[allow(unsafe_code)]
    unsafe fn advise(pointer: *mut u8, size: usize) {
        if pointer.is_null() {
            return;
        }
        let Some((offset, length)) = super::interior(pointer.addr(), size) else {
            return;
        };
        CALLS.fetch_add(1, Ordering::Relaxed);
        // Linux may split/merge VMAs; policy can survive free in retained arenas.
        // Later faults/collapse can change RSS, accounting and latency.
        let result =
            // SAFETY: System returned size live bytes to the caller. At lines 26-31
            // interior rounds both ends inward to 2 MiB boundaries and rejects
            // overflow and empty ranges. add keeps the allocation's provenance.
            // MADV_HUGEPAGE changes policy without reading or taking the payload.
            unsafe { libc::madvise(pointer.add(offset).cast(), length, libc::MADV_HUGEPAGE) };
        if result == 0 {
            BYTES.fetch_add(length as u64, Ordering::Relaxed);
        } else {
            FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }

    // SAFETY: every allocation, reallocation and free uses System with exactly
    // the caller's layout. Advice neither changes the returned pointer nor
    // consumes it. The added Rust path does not allocate, log, lock or unwind;
    // System and the syscall can take their own internal locks.
    #[allow(unsafe_code)]
    // SAFETY: advice applies only to successful System allocations, preserves
    // their contents and alignment, and never changes the result on failure.
    unsafe impl GlobalAlloc for Advised {
        #[inline]
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: GlobalAlloc's caller supplies a valid nonzero layout.
            let pointer = unsafe { System.alloc(layout) };
            if super::should_advise(layout.size()) {
                // SAFETY: a nonnull result owns layout.size() bytes; null is skipped.
                unsafe { advise(pointer, layout.size()) };
            }
            pointer
        }

        #[inline]
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: the caller supplies a valid nonzero layout. System owns
            // zeroing, including recycled and over-aligned blocks; it may touch
            // them. This wrapper adds no payload reads or writes.
            let pointer = unsafe { System.alloc_zeroed(layout) };
            if super::should_advise(layout.size()) {
                // SAFETY: the result has the same extent as alloc; advice preserves
                // zeros and does not first-touch the user payload.
                unsafe { advise(pointer, layout.size()) };
            }
            pointer
        }

        #[inline]
        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            // SAFETY: caller supplies a live System block, its original layout,
            // and a nonzero new size satisfying GlobalAlloc's size constraint.
            let new_pointer = unsafe { System.realloc(pointer, layout, size) };
            if super::should_advise(size) {
                // SAFETY: use only the returned block and NEW size. Re-advise its
                // full interior even after a move/shrink; null preserves old block.
                unsafe { advise(new_pointer, size) };
            }
            new_pointer
        }

        #[inline]
        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            // SAFETY: caller transfers the live block with its original layout.
            // Advice never altered either. Do not undo advice on shared VMAs.
            unsafe { System.dealloc(pointer, layout) };
        }
    }

    #[allow(unsafe_code)]
    pub(super) fn process_disabled() -> &'static str {
        let zero: libc::c_ulong = 0;
        // SAFETY: read-only prctl operation, all unused variadic arguments are
        // zero unsigned longs; no pointers or external memory are involved.
        let result = unsafe { libc::prctl(libc::PR_GET_THP_DISABLE, zero, zero, zero, zero) };
        super::parse_process_disabled(result)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        #[allow(unsafe_code)]
        fn zeroed_allocation_and_reallocation_are_usable() {
            let layout = Layout::from_size_align(4096, 8).unwrap();
            // SAFETY: valid nonzero layout; each successful block is inspected
            // only within bounds, then freed once with the matching layout.
            unsafe {
                let pointer = ALLOCATOR.alloc_zeroed(layout);
                assert!(!pointer.is_null());
                assert!(std::slice::from_raw_parts(pointer, layout.size())
                    .iter()
                    .all(|byte| *byte == 0));
                pointer.write(17);
                pointer.add(layout.size() - 1).write(29);
                let size = 2 * layout.size();
                let grown = ALLOCATOR.realloc(pointer, layout, size);
                if grown.is_null() {
                    ALLOCATOR.dealloc(pointer, layout);
                    panic!("test allocation failed");
                }
                assert_eq!(grown.read(), 17);
                assert_eq!(grown.add(layout.size() - 1).read(), 29);
                grown.add(size - 1).write(31);
                ALLOCATOR.dealloc(grown, Layout::from_size_align(size, 8).unwrap());
            }
        }

        // Needs a 256 MiB block, touched throughout; provision at least 512 MiB
        // of free memory for the test process. Backing/advice success is optional.
        #[test]
        #[ignore = "Linux real advice: needs 256 MiB plus test-process headroom"]
        #[allow(unsafe_code)]
        fn large_allocation_exercises_real_advice() {
            let layout = Layout::from_size_align(256 * 1024 * 1024, 8).unwrap();
            assert!(super::super::should_advise(layout.size()));
            let before = CALLS.load(Ordering::Relaxed);
            // SAFETY: nonzero layout, all accesses within the returned block,
            // freed exactly once with its original layout.
            unsafe {
                let pointer = ALLOCATOR.alloc(layout);
                assert!(!pointer.is_null());
                pointer.write_bytes(17, layout.size());
                let first = pointer.read();
                let last = pointer.add(layout.size() - 1).read();
                ALLOCATOR.dealloc(pointer, layout);
                assert_eq!((first, last), (17, 17));
            }
            assert!(CALLS.load(Ordering::Relaxed) > before);
        }
    }
}

#[derive(Clone, Debug, Serialize)]
struct Status {
    allocator: &'static str,
    allocator_thp: &'static str,
    policy: String,
    mode: &'static str,
    // At least one advice call, not a claim that memory was obtained.
    requested: bool,
    host_mode: &'static str,
    host_per_size_read: &'static str,
    host_per_size_errno: Option<i32>,
    defrag: &'static str,
    process_thp_disabled: &'static str,
    // Cumulative lengths of accepted advice calls, not resident/unique memory.
    bytes_advised: u64,
    // Advice calls attempted, not huge-page allocations obtained.
    advice_calls: u64,
    // Advice calls that failed, not failures to obtain huge-page memory.
    advice_failures: u64,
    counter_scope: &'static str,
    // Process AnonHugePages observed at up to two points, not a peak.
    // Largest valid reading; null if every read was skipped or unavailable.
    anon_huge_pages_observed_at_points_kib: Option<u64>,
    anon_huge_pages_scope: &'static str,
    // A valid reading at the live release point, not merely at final snapshot.
    anon_huge_pages_live_observed: bool,
}

pub(super) struct Run {
    observer: Observer,
    status: Option<Status>,
}

// First matching row wins:
// !linux -> unsupported;
// host_mode == never OR process_thp_disabled == yes -> disabled;
// calls == 0 -> not-requested;
// failures >= calls -> unsupported;
// peak > 0 -> huge-pages;
// live observation of zero -> advised-none-observed;
// otherwise -> advised-no-live-observation (no successful live observation).
// Unknown policy/disable values do not establish that THP is disabled. Positive
// process memory establishes observation, not attribution to a particular call.
fn mode(
    linux: bool,
    host_mode: &str,
    process_thp_disabled: &str,
    calls: u64,
    failures: u64,
    peak: Option<u64>,
    live_observed: bool,
) -> &'static str {
    if !linux {
        "unsupported"
    } else if host_mode == "never" || process_thp_disabled == "yes" {
        "disabled"
    } else if calls == 0 {
        "not-requested"
    } else if failures >= calls {
        "unsupported"
    } else if peak.is_some_and(|value| value > 0) {
        "huge-pages"
    } else if live_observed && peak == Some(0) {
        "advised-none-observed"
    } else {
        "advised-no-live-observation"
    }
}

// Observe the first eligible release before its retired owners are dropped.
// On the memory-stack head those tables hold compact CT views, not dense leaves.
// Keep that observation and a final snapshot, only after accepted advice.
// A final-only read would miss live backing; eight phase reads walked page
// tables repeatedly inside the proof. Other transient peaks can be missed.
fn observation_bit(name: &str) -> Option<u16> {
    (name == "dovetail.release").then_some(1)
}

fn advice_accepted() -> bool {
    #[cfg(target_os = "linux")]
    {
        allocator::BYTES.load(std::sync::atomic::Ordering::Relaxed) != 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[derive(Default)]
struct Observations {
    seen: u16,
    peak: Option<u64>,
    live_observed: bool,
    closed: bool,
}

impl Observations {
    fn observe(&mut self, bit: u16, eligible: bool, read: impl FnOnce() -> Option<u64>) {
        if !eligible || self.closed || self.seen & bit != 0 {
            return;
        }
        self.seen |= bit;
        let value = read();
        self.live_observed |= bit == 1 && value.is_some();
        self.peak = self.peak.max(value);
    }
}

#[derive(Clone, Default)]
pub(super) struct Observer {
    observations: Arc<Mutex<Observations>>,
}

impl Observer {
    // A silent, narrowly filtered subscriber when Chrome tracing is absent.
    // Diagnostic setup failure must not change the command's exit code.
    pub(super) fn install(self) {
        use tracing_subscriber::layer::SubscriberExt;
        use tracing_subscriber::util::SubscriberInitExt;

        let filter = tracing_subscriber::filter::filter_fn(|metadata| {
            metadata.is_span() && observation_bit(metadata.name()).is_some()
        });
        let _ = tracing_subscriber::registry()
            .with(self.with_filter(filter))
            .try_init();
    }

    fn finish(&self) -> (Option<u64>, bool) {
        let Ok(mut observations) = self.observations.lock() else {
            return (None, false);
        };
        observations.observe(1 << 1, advice_accepted(), anon_huge_pages_kib);
        observations.closed = true;
        (observations.peak, observations.live_observed)
    }
}

impl<S: tracing::Subscriber> Layer<S> for Observer {
    fn on_new_span(
        &self,
        attrs: &tracing::span::Attributes<'_>,
        _: &tracing::span::Id,
        _: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if let Some(bit) = observation_bit(attrs.metadata().name()) {
            if !advice_accepted() {
                return;
            }
            if let Ok(mut observations) = self.observations.lock() {
                observations.observe(bit, true, anon_huge_pages_kib);
            }
        }
    }
}

fn parse_host_mode(text: &str) -> &'static str {
    let mut selected = None;
    let mut seen = 0_u8;
    for word in text.split_whitespace() {
        let bracketed = word
            .strip_prefix('[')
            .and_then(|word| word.strip_suffix(']'));
        let (bit, mode) = match bracketed.unwrap_or(word) {
            "always" => (1, "always"),
            "madvise" => (2, "madvise"),
            "never" => (4, "never"),
            "inherit" => (8, "inherit"),
            "defer" => (16, "defer"),
            "defer+madvise" => (32, "defer+madvise"),
            _ => return "unknown",
        };
        if seen & bit != 0 {
            return "unknown";
        }
        seen |= bit;
        if bracketed.is_some() && selected.replace(mode).is_some() {
            return "unknown";
        }
    }
    selected.unwrap_or("unknown")
}

fn effective_host_mode(top: &str, per_size: Result<&str, &io::Error>) -> &'static str {
    match per_size.map(parse_host_mode) {
        Ok("inherit") => match parse_host_mode(top) {
            mode @ ("always" | "madvise" | "never") => mode,
            _ => "unknown",
        },
        Ok(mode @ ("always" | "madvise" | "never")) => mode,
        // Even ENOENT can mean a container masked the interface, not an old
        // kernel with inheritance. Preserve that distinction in the status.
        _ => "unknown",
    }
}

fn policy_read_status(result: &io::Result<String>) -> &'static str {
    match result {
        Ok(_) => "ok",
        Err(error) => match error.kind() {
            io::ErrorKind::NotFound => "missing",
            io::ErrorKind::PermissionDenied => "permission-denied",
            io::ErrorKind::InvalidData => "invalid-data",
            _ => "io-error",
        },
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_process_disabled(value: i32) -> &'static str {
    match value {
        0 => "no",
        1 => "yes",
        // The cached libc constants do not establish the meaning of value 3.
        3 => "unknown-3",
        _ => "unknown",
    }
}

// One extra byte detects oversized input; never parse a truncated prefix.
// This bounds user-space bytes, not the kernel's smaps page-table walk time.
const DIAGNOSTIC_BYTE_CAP: usize = 4096;

fn read_bounded(reader: impl Read) -> io::Result<String> {
    let mut text = String::new();
    reader
        .take((DIAGNOSTIC_BYTE_CAP + 1) as u64)
        .read_to_string(&mut text)?;
    if text.len() > DIAGNOSTIC_BYTE_CAP {
        return Err(io::Error::from(io::ErrorKind::InvalidData));
    }
    Ok(text)
}

fn read_diagnostic(path: &str) -> io::Result<String> {
    read_bounded(std::fs::File::open(path)?)
}

fn anon_huge_pages_kib() -> Option<u64> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let text = read_diagnostic("/proc/self/smaps_rollup").ok()?;
    parse_anon_huge_pages_kib(&text)
}

fn parse_anon_huge_pages_kib(text: &str) -> Option<u64> {
    let mut lines = text
        .lines()
        .filter(|line| line.starts_with("AnonHugePages:"));
    let line = lines.next()?;
    if lines.next().is_some() {
        return None;
    }
    let mut fields = line.split_whitespace();
    if fields.next()? != "AnonHugePages:" {
        return None;
    }
    let digits = fields.next()?;
    if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let value = digits.parse().ok()?;
    (fields.next()? == "kB" && fields.next().is_none()).then_some(value)
}

impl Run {
    pub(super) fn new(observer: Observer) -> Self {
        Self {
            observer,
            status: None,
        }
    }

    fn snapshot(&mut self) -> &Status {
        self.status.get_or_insert_with(|| {
            #[cfg(target_os = "linux")]
            let (calls, bytes, failures) = {
                use std::sync::atomic::Ordering;
                (
                    allocator::CALLS.load(Ordering::Relaxed),
                    allocator::BYTES.load(Ordering::Relaxed),
                    allocator::FAILURES.load(Ordering::Relaxed),
                )
            };
            #[cfg(not(target_os = "linux"))]
            let (calls, bytes, failures) = (0, 0, 0);
            let mut host_per_size_read = "not-applicable";
            let mut host_per_size_errno = None;
            let (host_mode, defrag, process_thp_disabled) = if cfg!(target_os = "linux") {
                let top = read_diagnostic("/sys/kernel/mm/transparent_hugepage/enabled")
                    .unwrap_or_default();
                let per_size =
                    read_diagnostic("/sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled");
                host_per_size_read = policy_read_status(&per_size);
                host_per_size_errno = per_size.as_ref().err().and_then(io::Error::raw_os_error);
                let mode = effective_host_mode(&top, per_size.as_deref());
                let defrag = read_diagnostic("/sys/kernel/mm/transparent_hugepage/defrag").map_or(
                    "unknown",
                    |text| match parse_host_mode(&text) {
                        "inherit" => "unknown",
                        mode => mode,
                    },
                );
                #[cfg(target_os = "linux")]
                let disabled = allocator::process_disabled();
                #[cfg(not(target_os = "linux"))]
                let disabled = "unknown";
                (mode, defrag, disabled)
            } else {
                ("not-linux", "not-linux", "unknown")
            };
            let (peak, live_observed) = self.observer.finish();
            Status {
                allocator: "system",
                allocator_thp: "not-applicable",
                policy: if cfg!(target_os = "linux") {
                    format!("madvise-interiors-at-{}MiB", THRESHOLD / (1024 * 1024))
                } else {
                    "unchanged".to_owned()
                },
                mode: mode(
                    cfg!(target_os = "linux"),
                    host_mode,
                    process_thp_disabled,
                    calls,
                    failures,
                    peak,
                    live_observed,
                ),
                requested: calls != 0,
                host_mode,
                host_per_size_read,
                host_per_size_errno,
                defrag,
                process_thp_disabled,
                bytes_advised: bytes,
                advice_calls: calls,
                advice_failures: failures,
                counter_scope: "cli-allocation-interiors",
                anon_huge_pages_observed_at_points_kib: peak,
                anon_huge_pages_scope: "process-up-to-2-points-not-a-peak-lower-bound",
                anon_huge_pages_live_observed: live_observed,
            }
        })
    }

    #[cfg(feature = "prover")]
    pub(super) fn receipt_field(&mut self) -> Result<serde_json::Value, CliError> {
        serde_json::to_value(self.snapshot()).map_err(|_| CliError::Receipt)
    }

    pub(super) fn write_receipt(&mut self, report: &impl Serialize) -> Result<(), CliError> {
        #[derive(Serialize)]
        struct Receipt<'a, T> {
            #[serde(flatten)]
            report: &'a T,
            huge_pages: &'a Status,
        }
        let receipt = Receipt {
            report,
            huge_pages: self.snapshot(),
        };
        // Verification receipts stream without a trailing newline.
        serde_json::to_writer(std::io::stdout().lock(), &receipt).map_err(|_| CliError::Io)
    }

    pub(super) fn finish(&mut self, error: Option<&CliError>) {
        #[derive(Serialize)]
        struct Summary<'a> {
            #[serde(skip_serializing_if = "Option::is_none")]
            error: Option<&'a str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            error_chain: Option<&'a [String]>,
            huge_pages: &'a Status,
        }
        let status = self.snapshot();
        // Exactly one trace field; never emit events from an allocator hook.
        if let Ok(json) = serde_json::to_string(status) {
            tracing::info!(name: "dovetail.huge_pages", huge_pages = %json);
        }
        let error_chain = match error {
            Some(CliError::ResearchFailure { chain, .. }) => Some(chain.as_slice()),
            _ => None,
        };
        let summary = Summary {
            error: error.map(CliError::name),
            error_chain,
            huge_pages: status,
        };
        // A broken stderr must not replace the command's result or exit code.
        let mut output = std::io::stderr().lock();
        let _ = crate::report::write_json(&summary, &mut output);
        let _ = writeln!(output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn advised_range(address: usize, size: usize) -> Option<(usize, usize)> {
        if should_advise(size) {
            interior(address, size)
        } else {
            None
        }
    }

    #[test]
    fn mode_decision_table_and_precedence() {
        for (linux, host, disabled, calls, failures, expected) in [
            (false, "not-linux", "unknown", 0, 0, "unsupported"),
            (true, "never", "no", 0, 0, "disabled"),
            (true, "madvise", "yes", 0, 0, "disabled"),
            (true, "madvise", "no", 0, 0, "not-requested"),
            (true, "madvise", "no", 2, 2, "unsupported"),
            (true, "madvise", "no", 2, 3, "unsupported"),
        ] {
            for peak in [None, Some(0), Some(2048)] {
                for live in [false, true] {
                    assert_eq!(
                        mode(linux, host, disabled, calls, failures, peak, live),
                        expected
                    );
                }
            }
        }
        for (peak, live, expected) in [
            (Some(2048), true, "huge-pages"),
            (Some(2048), false, "huge-pages"),
            (Some(0), true, "advised-none-observed"),
            (Some(0), false, "advised-no-live-observation"),
            (None, false, "advised-no-live-observation"),
        ] {
            for (host, disabled) in [("madvise", "no"), ("unknown", "unknown-3")] {
                assert_eq!(mode(true, host, disabled, 2, 1, peak, live), expected);
            }
        }
    }

    #[test]
    fn measured_status_lines_have_truthful_modes() {
        // The verifier has only a final zero, not a live reading.
        // C2's single small-batch advice is classified by observation, not count.
        for (disabled, calls, peak, live, expected) in [
            ("yes", 66, Some(0), true, "disabled"),
            ("no", 66, Some(10_956_800), true, "huge-pages"),
            ("no", 3, Some(0), false, "advised-no-live-observation"),
            ("no", 1, Some(0), true, "advised-none-observed"),
            ("no", 1, Some(131_072), true, "huge-pages"),
            ("no", 1, None, false, "advised-no-live-observation"),
        ] {
            assert_eq!(
                mode(true, "madvise", disabled, calls, 0, peak, live),
                expected
            );
        }
    }

    #[test]
    fn smaps_rollup_parsing() {
        assert_eq!(
            parse_anon_huge_pages_kib("Rss: 999 kB\nAnonHugePages:    43008 kB\nSwap: 0 kB\n"),
            Some(43_008)
        );
        assert_eq!(parse_anon_huge_pages_kib("AnonHugePages: 0 kB\n"), Some(0));
        for text in [
            "",
            "Rss: 999 kB\n",
            "AnonHugePages:",
            "AnonHugePages: nope kB",
            "AnonHugePages: -1 kB",
            "AnonHugePages: 18446744073709551616 kB",
            "AnonHugePages: 1",
            "AnonHugePages: 1 MB",
            "AnonHugePages: 1 kB extra",
            "AnonHugePages:1 kB",
            "AnonHugePages: +1 kB",
            "AnonHugePages: 1 kB\nAnonHugePages: 0 kB",
        ] {
            assert_eq!(parse_anon_huge_pages_kib(text), None, "{text}");
        }
    }

    #[test]
    fn observations_are_bounded_and_keep_the_maximum() {
        let mut observations = Observations::default();
        let mut reads = 0;
        let bit = observation_bit("dovetail.release").unwrap();
        assert_eq!(bit, 1);
        observations.observe(bit, false, || panic!("no advice must not read"));
        assert_eq!(observations.seen, 0);
        assert_eq!(observations.peak, None);
        observations.observe(bit, true, || {
            reads += 1;
            Some(15 * 1024 * 1024)
        });
        observations.observe(bit, true, || panic!("repeated phase must not read"));
        observations.observe(1 << 1, true, || {
            reads += 1;
            Some(141_312)
        });
        observations.closed = true;
        observations.observe(1 << 2, true, || panic!("closed observer must not read"));
        assert_eq!(reads, 2);
        assert_eq!(observations.peak, Some(15 * 1024 * 1024));
        assert!(observations.live_observed);
        for name in [
            "dovetail.commitments",
            "dovetail.binding",
            "dovetail.hash",
            "dovetail.arithmetic",
            "dovetail.ordinary_closure",
            "dovetail.stage8_opening",
            "dovetail.stage8_opening.h_round",
        ] {
            assert_eq!(observation_bit(name), None);
        }

        let mut unavailable = Observations::default();
        unavailable.observe(1, true, || None);
        assert_eq!(unavailable.peak, None);
        unavailable.observe(2, true, || Some(0));
        unavailable.observe(4, true, || None);
        assert_eq!(unavailable.peak, Some(0));
        assert!(!unavailable.live_observed);

        let mut skipped = Observations::default();
        skipped.observe(1, false, || panic!("no advice must not read"));
        skipped.observe(2, false, || panic!("no advice must not read"));
        assert_eq!(skipped.peak, None);
    }

    #[test]
    fn observation_modes_distinguish_live_from_final_only() {
        for (live, final_value, expected) in [
            (None, Some(0), "advised-no-live-observation"),
            (None, None, "advised-no-live-observation"),
            (Some(0), None, "advised-none-observed"),
            (Some(0), Some(0), "advised-none-observed"),
            (None, Some(2048), "huge-pages"),
            (Some(2048), None, "huge-pages"),
        ] {
            let mut observations = Observations::default();
            observations.observe(1, true, || live);
            observations.observe(2, true, || final_value);
            assert_eq!(
                mode(
                    true,
                    "madvise",
                    "no",
                    1,
                    0,
                    observations.peak,
                    observations.live_observed,
                ),
                expected
            );
        }
        // A verifier never attempts the live point at all.
        let mut verifier = Observations::default();
        verifier.observe(2, true, || Some(0));
        assert_eq!(verifier.peak, Some(0));
        assert!(!verifier.live_observed);
    }

    #[test]
    fn range_rounding_stays_inside_the_allocation() {
        let span = 2 * HUGE_PAGE;
        for size in [0, 1, HUGE_PAGE - 1, HUGE_PAGE] {
            assert_eq!(interior(1, size), None);
        }
        assert_eq!(interior(HUGE_PAGE, 0), None);
        assert_eq!(interior(HUGE_PAGE, HUGE_PAGE), Some((0, HUGE_PAGE)));
        assert_eq!(interior(HUGE_PAGE, span), Some((0, span)));
        assert_eq!(interior(1, span), Some((HUGE_PAGE - 1, HUGE_PAGE)));
        assert_eq!(interior(HUGE_PAGE - 1, span), Some((1, HUGE_PAGE)));
        assert_eq!(interior(usize::MAX - span, span), Some((1, HUGE_PAGE)));
        assert_eq!(interior(usize::MAX - span + 1, span), None);
        assert_eq!(interior(usize::MAX, span), None);
        // Unaligned beginning, with the end exactly on a huge-page boundary.
        assert_eq!(interior(1, span - 1), Some((HUGE_PAGE - 1, HUGE_PAGE)));
        assert_eq!(
            interior(HUGE_PAGE + 4096, span),
            Some((HUGE_PAGE - 4096, HUGE_PAGE))
        );
        assert_eq!(interior(HUGE_PAGE - 1, span + 1), Some((1, span)));
        assert_eq!(interior(usize::MAX - HUGE_PAGE + 2, 0), None);
        // Overflow of the start-rounding addition, without end overflow.
        assert_eq!(interior(usize::MAX, 0), None);
        // Near-maximum sizes, rather than only near-maximum addresses.
        let last_boundary = usize::MAX & !(HUGE_PAGE - 1);
        assert_eq!(interior(0, usize::MAX), Some((0, last_boundary)));
        assert_eq!(
            interior(1, usize::MAX - 1),
            Some((HUGE_PAGE - 1, last_boundary - HUGE_PAGE))
        );
        assert_eq!(interior(1, usize::MAX), None);
    }

    #[test]
    fn threshold_gate_keeps_the_complete_interior() {
        assert_eq!(advised_range(1, THRESHOLD - 1), None);
        assert_eq!(advised_range(HUGE_PAGE, THRESHOLD - 1), None);
        assert_eq!(
            advised_range(HUGE_PAGE, THRESHOLD + 1),
            Some((0, THRESHOLD))
        );
        assert_eq!(advised_range(HUGE_PAGE, HUGE_PAGE), None);
        assert_eq!(advised_range(HUGE_PAGE, THRESHOLD), Some((0, THRESHOLD)));
        assert_eq!(
            advised_range(1, THRESHOLD),
            Some((HUGE_PAGE - 1, THRESHOLD - HUGE_PAGE))
        );
        assert_eq!(
            advised_range(HUGE_PAGE - 1, THRESHOLD + 1),
            Some((1, THRESHOLD))
        );
        assert_eq!(advised_range(usize::MAX - THRESHOLD + 1, THRESHOLD), None);
    }

    #[test]
    fn realloc_threshold_transitions_use_the_new_size() {
        // Synthetic sizes and addresses only. The real realloc hook passes its
        // NEW size to this shared predicate, then uses the returned pointer.
        for (old, new, before, after) in [
            (THRESHOLD - 1, THRESHOLD, false, true),
            (THRESHOLD - 1, THRESHOLD + 1, false, true),
            (THRESHOLD + 1, THRESHOLD, true, true),
            (THRESHOLD, THRESHOLD - 1, true, false),
            (THRESHOLD + 1, THRESHOLD - 1, true, false),
        ] {
            assert_eq!(should_advise(old), before);
            assert_eq!(should_advise(new), after);
            // In-place and moved results use only the new block's interior.
            for address in [HUGE_PAGE, 3 * HUGE_PAGE + 1] {
                assert_eq!(
                    advised_range(address, new),
                    if after { interior(address, new) } else { None }
                );
            }
        }
    }

    #[test]
    fn host_mode_is_diagnostic_only() {
        assert_eq!(parse_host_mode("always [madvise] never\n"), "madvise");
        assert_eq!(parse_host_mode("[always] madvise never"), "always");
        assert_eq!(parse_host_mode("always madvise [never]"), "never");
        assert_eq!(effective_host_mode("[madvise]", Ok("[never]")), "never");
        assert_eq!(effective_host_mode("[never]", Ok("[always]")), "always");
        assert_eq!(effective_host_mode("[madvise]", Ok("[inherit]")), "madvise");
        assert_eq!(effective_host_mode("[madvise]", Ok("")), "unknown");
        assert_eq!(effective_host_mode("", Ok("[inherit]")), "unknown");
        assert_eq!(effective_host_mode("", Ok("[always]")), "always");
        assert_eq!(effective_host_mode("[defer]", Ok("[inherit]")), "unknown");
        assert_eq!(effective_host_mode("[madvise]", Ok("[defer]")), "unknown");
        for text in [
            "",
            "always",
            "[always] [never]",
            "[always] garbage",
            "[always",
            "[never] never",
        ] {
            assert_eq!(parse_host_mode(text), "unknown", "{text}");
        }
        assert_eq!(
            parse_host_mode("always defer [defer+madvise] madvise never"),
            "defer+madvise"
        );
        assert_eq!(
            parse_host_mode("always [defer] defer+madvise madvise never"),
            "defer"
        );
    }

    #[test]
    fn unreadable_per_size_policy_is_not_inheritance() {
        for (kind, expected) in [
            (io::ErrorKind::NotFound, "missing"),
            (io::ErrorKind::PermissionDenied, "permission-denied"),
            (io::ErrorKind::Other, "io-error"),
            (io::ErrorKind::InvalidData, "invalid-data"),
        ] {
            let per_size = Err(io::Error::from(kind));
            assert_eq!(policy_read_status(&per_size), expected);
            for top in ["[never]", "[madvise]", "[always]", ""] {
                let host = effective_host_mode(top, per_size.as_deref());
                assert_eq!(host, "unknown");
                assert_eq!(mode(true, host, "no", 1, 0, Some(2048), true), "huge-pages");
                assert_eq!(
                    mode(true, host, "no", 1, 0, Some(0), true),
                    "advised-none-observed"
                );
                assert_eq!(
                    mode(true, host, "no", 1, 0, None, false),
                    "advised-no-live-observation"
                );
                assert_eq!(mode(true, host, "yes", 1, 0, Some(2048), true), "disabled");
            }
        }
        let per_size: io::Result<String> = Err(io::Error::from_raw_os_error(13));
        assert_eq!(
            per_size.as_ref().err().and_then(io::Error::raw_os_error),
            Some(13)
        );
    }

    #[test]
    fn diagnostic_reads_are_byte_bounded() {
        let exact = [b'x'; DIAGNOSTIC_BYTE_CAP];
        assert_eq!(
            read_bounded(exact.as_slice()).unwrap().len(),
            DIAGNOSTIC_BYTE_CAP
        );
        let oversized = [b'x'; DIAGNOSTIC_BYTE_CAP + 2];
        let mut remaining = oversized.as_slice();
        assert_eq!(
            read_bounded(&mut remaining).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(remaining.len(), 1);
        assert_eq!(
            read_bounded(&b"\xff"[..]).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let oversized_policy = format!("[never]{}", " ".repeat(DIAGNOSTIC_BYTE_CAP));
        let per_size = read_bounded(oversized_policy.as_bytes());
        assert_eq!(policy_read_status(&per_size), "invalid-data");
        assert_eq!(
            effective_host_mode("[never]", per_size.as_deref()),
            "unknown"
        );
        let oversized_rollup = format!(
            "AnonHugePages: 2048 kB\n{}",
            " ".repeat(DIAGNOSTIC_BYTE_CAP)
        );
        assert_eq!(
            read_bounded(oversized_rollup.as_bytes())
                .ok()
                .and_then(|text| parse_anon_huge_pages_kib(&text)),
            None
        );
    }

    #[test]
    fn process_disable_values_are_not_collapsed() {
        assert_eq!(parse_process_disabled(0), "no");
        assert_eq!(parse_process_disabled(1), "yes");
        assert_eq!(parse_process_disabled(3), "unknown-3");
        assert_eq!(parse_process_disabled(-1), "unknown");
        assert_eq!(parse_process_disabled(2), "unknown");
    }
}
