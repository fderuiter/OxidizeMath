use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use crate::allocator::{
    MEMORY_LOCK, has_observed_allocation, lock_allocations, unlock_allocations,
};
use crate::metrics::{
    ComplexityMetrics, disable_verification, enable_verification, get_metrics, reset_metrics,
};

static ALLOCATOR_PROBE: OnceLock<bool> = OnceLock::new();

/// Probes once per process whether [`crate::allocator::VerifiedAllocator`] is installed on the
/// active `#[global_allocator]` path.
pub fn is_verified_allocator_installed() -> bool {
    *ALLOCATOR_PROBE.get_or_init(|| {
        if has_observed_allocation() {
            return true;
        }
        if !MEMORY_LOCK.load(Ordering::SeqCst)
            && let Ok(layout) = std::alloc::Layout::from_size_align(1, 1)
        {
            // SAFETY: `layout` has non-zero size 1 and alignment 1.
            let ptr = unsafe { std::alloc::alloc(layout) };
            if !ptr.is_null() {
                std::hint::black_box(ptr);
                // SAFETY: `ptr` was allocated above with `std::alloc::alloc(layout)`.
                unsafe { std::alloc::dealloc(ptr, layout) };
            }
        }
        has_observed_allocation()
    })
}

fn is_doctest_process() -> bool {
    if std::env::var_os("RUSTDOC_DOCTEST_RUN_NB_TEST").is_some() {
        return true;
    }
    std::env::current_exe().ok().is_some_and(|exe| {
        let path_str = exe.to_string_lossy();
        let stem = exe.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        path_str.contains("rustdoctest") || stem == "rust_out" || stem.starts_with("doctest")
    })
}

pub(crate) fn enforce_allocator_probe(allocator_installed: bool, is_doctest: bool) {
    assert!(
        allocator_installed || is_doctest,
        "VIOLATION: VerifiedEngine::run_verified requires VerifiedAllocator installed via #[global_allocator]."
    );
}

/// Logs an external native C++ library dependency for workspace traceability audits.
pub fn register_cpp_dependency(dep: &str) {
    println!("[Traceability] Tracking external C++ dependency: {}", dep);
}

/// High-integrity runtime execution harness enforcing post-initialization memory locks and
/// collecting thread-local [`ComplexityMetrics`].
///
/// # Invariants
/// - Verifies via a process-wide [`OnceLock`] probe that [`crate::allocator::VerifiedAllocator`]
///   is active on unit and integration test binaries (while permitting `cargo test --doc` snippets
///   without `#[global_allocator]` to collect [`ComplexityMetrics`]).
/// - Enables thread-local verification mode, resets counters, and engages [`lock_allocations`]
///   prior to invoking the target closure (NASA Power of 10 Rule 3).
/// - Unlocks allocations and disables verification mode even if the closure panics, before
///   resuming stack unwinding via [`std::panic::resume_unwind`].
///
/// # Example
/// ```
/// use verified_engine::allocator::MEMORY_LOCK;
/// use verified_engine::engine::VerifiedEngine;
/// use verified_engine::verified;
/// use std::sync::atomic::Ordering;
///
/// #[verified]
/// fn harmonic_potential(k: f64, displacement: f64) -> f64 {
///     0.5 * k * displacement * displacement
/// }
///
/// let (energy, metrics) = VerifiedEngine::run_verified(|| harmonic_potential(4.0, 3.0));
/// assert_eq!(energy, 18.0);
/// assert_eq!(metrics.function_calls, 1);
/// assert!(metrics.arithmetic_ops >= 3);
/// assert_eq!(metrics.heap_allocations, 0);
/// assert!(!MEMORY_LOCK.load(Ordering::SeqCst));
///
/// // Panic unwinding cleanly restores allocation and verification state.
/// let unwind_res = std::panic::catch_unwind(|| {
///     VerifiedEngine::run_verified(|| panic!("divergent step"));
/// });
/// assert!(unwind_res.is_err());
/// assert!(!MEMORY_LOCK.load(Ordering::SeqCst));
/// ```
pub struct VerifiedEngine;

impl VerifiedEngine {
    /// Executes `f` inside a zero-allocation verified region and returns its output paired with
    /// collected [`ComplexityMetrics`].
    pub fn run_verified<F, R>(f: F) -> (R, ComplexityMetrics)
    where
        F: FnOnce() -> R,
    {
        enforce_allocator_probe(is_verified_allocator_installed(), is_doctest_process());
        enable_verification();
        reset_metrics();
        // NASA Power of 10 Rule 3: No dynamic memory allocation after initialization.
        // We assume initialization is done outside of `run_verified`, so we lock here.
        lock_allocations();

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));

        unlock_allocations();
        let metrics = get_metrics();
        disable_verification();

        match result {
            Ok(r) => (r, metrics),
            Err(e) => std::panic::resume_unwind(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{enforce_allocator_probe, is_verified_allocator_installed};

    #[test]
    fn test_allocator_probe_detects_installed_verified_allocator() {
        assert!(is_verified_allocator_installed());
        enforce_allocator_probe(true, false);
        enforce_allocator_probe(false, true);
    }

    #[test]
    #[should_panic(expected = "VerifiedEngine::run_verified requires VerifiedAllocator")]
    fn test_allocator_probe_panics_when_missing_outside_doctests() {
        enforce_allocator_probe(false, false);
    }
}
