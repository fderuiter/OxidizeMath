use crate::allocator::{
    current_lock_depth, ensure_allocator_hooked_or_panic, lock_allocations, restore_lock_depth,
};
use crate::metrics::{
    ComplexityMetrics, current_verification_depth, enable_verification, get_metrics, reset_metrics,
    restore_verification_depth,
};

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
/// - Verifies before locking that [`crate::allocator::VerifiedAllocator`] (or a delegating
///   wrapper) intercepts global allocations via `#[global_allocator]`, panicking immediately
///   before invoking the target closure if unhooked.
/// - Increments re-entrant verification and thread-lock depths, returning the exact
///   [`ComplexityMetrics`] delta accumulated within `f` while preserving outer locks and counters
///   across nested calls.
/// - Restores thread-local lock and verification depths via an unwind-safe `Drop` guard when `f`
///   returns or unwinds.
///
/// # Example
/// ```
/// use verified_engine::allocator::{MEMORY_LOCK, VerifiedAllocator};
/// use verified_engine::engine::VerifiedEngine;
/// use verified_engine::verified;
/// use std::sync::atomic::Ordering;
///
/// #[global_allocator]
/// static ALLOC: VerifiedAllocator = VerifiedAllocator;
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
    /// the [`ComplexityMetrics`] delta accumulated during `f`.
    pub fn run_verified<F, R>(f: F) -> (R, ComplexityMetrics)
    where
        F: FnOnce() -> R,
    {
        ensure_allocator_hooked_or_panic();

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
