use std::sync::OnceLock;

use crate::allocator::{
    THREAD_ALLOC_BYTES, THREAD_ALLOC_COUNT, current_lock_depth, has_observed_allocation,
    lock_allocations, restore_lock_depth, thread_alloc_stats,
};
use crate::metrics::{
    ComplexityMetrics, current_verification_depth, enable_verification, get_metrics, reset_metrics,
    restore_verification_depth,
};

static ALLOCATOR_PROBE: OnceLock<bool> = OnceLock::new();

/// Probes once per process whether [`crate::allocator::VerifiedAllocator`] is installed on the
/// active `#[global_allocator]` path.
pub fn is_verified_allocator_installed() -> bool {
    *ALLOCATOR_PROBE.get_or_init(|| {
        if has_observed_allocation() {
            return true;
        }
        let saved_lock = current_lock_depth();
        let saved_verif = current_verification_depth();
        let (saved_count, saved_bytes) = thread_alloc_stats();
        if saved_lock > 0 {
            restore_lock_depth(0);
        }
        if saved_verif > 0 {
            restore_verification_depth(0);
        }
        if let Ok(layout) = std::alloc::Layout::from_size_align(1, 1) {
            // SAFETY: `layout` has non-zero size 1 and alignment 1.
            let ptr = std::hint::black_box(unsafe { std::alloc::alloc(layout) });
            if !ptr.is_null() {
                // SAFETY: `ptr` was allocated above with `std::alloc::alloc(layout)`.
                unsafe { std::alloc::dealloc(ptr, layout) };
            }
        }
        let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(saved_count));
        let _ = THREAD_ALLOC_BYTES.try_with(|c| c.set(saved_bytes));
        if saved_verif > 0 {
            restore_verification_depth(saved_verif);
        }
        if saved_lock > 0 {
            restore_lock_depth(saved_lock);
        }
        has_observed_allocation()
    })
}

static DOCTEST_PROBE: OnceLock<bool> = OnceLock::new();

fn is_doctest_process() -> bool {
    *DOCTEST_PROBE.get_or_init(|| {
        if std::env::var_os("RUSTDOC_DOCTEST_RUN_NB_TEST").is_some() {
            return true;
        }
        std::env::current_exe().ok().is_some_and(|exe| {
            let path_str = exe.to_string_lossy();
            let stem = exe.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            path_str.contains("rustdoctest") || stem == "rust_out" || stem.starts_with("doctest")
        })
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

struct VerificationScopeGuard {
    prev_lock_depth: u32,
    prev_verif_depth: u32,
}

impl Drop for VerificationScopeGuard {
    fn drop(&mut self) {
        restore_lock_depth(self.prev_lock_depth);
        restore_verification_depth(self.prev_verif_depth);
    }
}

/// High-integrity runtime execution harness enforcing post-initialization memory locks and
/// collecting thread-local [`ComplexityMetrics`] deltas.
///
/// # Invariants
/// - Verifies via a process-wide [`OnceLock`] probe that [`crate::allocator::VerifiedAllocator`]
///   (or a delegating wrapper) intercepts global allocations via `#[global_allocator]` on unit and
///   integration test binaries, panicking immediately before invoking the target closure if
///   unhooked (while permitting standalone `cargo test --doc` snippets without `#[global_allocator]`).
/// - Increments re-entrant verification and thread-lock depths, returning the exact
///   [`ComplexityMetrics`] delta accumulated within `f` while preserving outer locks and counters
///   across nested calls.
/// - Restores thread-local lock and verification depths via an unwind-safe `Drop` guard when `f`
///   returns or unwinds.
///
/// # Example
/// ```
/// use verified_engine::allocator::{VerifiedAllocator, is_allocation_locked};
/// use verified_engine::engine::VerifiedEngine;
/// use verified_engine::verified;
///
/// #[global_allocator]
/// static ALLOC: VerifiedAllocator = VerifiedAllocator;
///
/// #[verified]
/// fn harmonic_potential(k: f64, displacement: f64) -> f64 {
///     0.5 * k * displacement * displacement
/// }
///
/// let (energy, metrics) = VerifiedEngine::run_verified(|| {
///     assert!(is_allocation_locked());
///     harmonic_potential(4.0, 3.0)
/// });
/// assert_eq!(energy, 18.0);
/// assert_eq!(metrics.function_calls, 1);
/// assert!(metrics.arithmetic_ops >= 3);
/// assert_eq!(metrics.heap_allocations, 0);
/// assert!(!is_allocation_locked());
///
/// // Panic unwinding cleanly restores allocation and verification state.
/// let unwind_res = std::panic::catch_unwind(|| {
///     VerifiedEngine::run_verified(|| panic!("divergent step"));
/// });
/// assert!(unwind_res.is_err());
/// assert!(!is_allocation_locked());
/// ```
pub struct VerifiedEngine;

impl VerifiedEngine {
    /// Executes `f` inside a zero-allocation verified region and returns its output paired with
    /// the [`ComplexityMetrics`] delta accumulated during `f`.
    pub fn run_verified<F, R>(f: F) -> (R, ComplexityMetrics)
    where
        F: FnOnce() -> R,
    {
        let allocator_installed = is_verified_allocator_installed();
        enforce_allocator_probe(
            allocator_installed,
            !allocator_installed && is_doctest_process(),
        );

        let prev_verif_depth = current_verification_depth();
        let prev_lock_depth = current_lock_depth();
        if prev_verif_depth == 0 {
            reset_metrics();
        }
        let entry_snapshot = get_metrics();

        enable_verification();
        lock_allocations();
        let _scope_guard = VerificationScopeGuard {
            prev_lock_depth,
            prev_verif_depth,
        };

        let output = f();
        let delta = get_metrics().delta_since(&entry_snapshot);
        (output, delta)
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
