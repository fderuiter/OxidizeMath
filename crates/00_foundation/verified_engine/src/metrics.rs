#[cfg(feature = "std")]
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};

/// Snapshot of runtime execution complexity counters recorded during a verified run.
///
/// # Example
/// ```
/// use verified_engine::metrics::{
///     ComplexityMetrics, disable_verification, enable_verification, get_metrics,
///     increment_arithmetic, increment_calls, increment_memory_loads, increment_memory_stores,
///     reset_metrics,
/// };
///
/// enable_verification();
/// reset_metrics();
/// increment_calls();
/// increment_arithmetic(4);
/// increment_memory_loads(2);
/// increment_memory_stores(3);
///
/// let snapshot: ComplexityMetrics = get_metrics();
/// disable_verification();
///
/// assert_eq!(snapshot.function_calls, 1);
/// assert_eq!(snapshot.arithmetic_ops, 4);
/// assert_eq!(snapshot.memory_loads, 2);
/// assert_eq!(snapshot.memory_stores, 3);
/// ```
#[derive(Debug, Default, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "std", derive(serde::Serialize, serde::Deserialize))]
pub struct ComplexityMetrics {
    /// Total binary arithmetic, bitwise, and compound-assignment operations executed inside `#[verified]` blocks.
    pub arithmetic_ops: u64,
    /// Total slice/array indexing load operations executed inside `#[verified]` blocks.
    pub memory_loads: u64,
    /// Total slice/array indexing store operations executed inside `#[verified]` blocks.
    #[cfg_attr(feature = "std", serde(default))]
    pub memory_stores: u64,
    /// Total invocations of `#[verified]` functions recorded in the active context.
    pub function_calls: u64,
    /// Total heap allocation and reallocation requests recorded on the current thread.
    #[cfg_attr(feature = "std", serde(default))]
    pub heap_allocations: u64,
    /// Total heap bytes requested on the current thread during the verified region.
    #[cfg_attr(feature = "std", serde(default))]
    pub allocated_bytes: u64,
}

impl ComplexityMetrics {
    /// Constructs a zeroed [`ComplexityMetrics`] counter snapshot usable in `const` contexts.
    pub const fn new() -> Self {
        Self {
            arithmetic_ops: 0,
            memory_loads: 0,
            memory_stores: 0,
            function_calls: 0,
            heap_allocations: 0,
            allocated_bytes: 0,
        }
    }

    /// Computes the saturating counter delta accumulated between `earlier` and `self`.
    pub const fn delta_since(&self, earlier: &Self) -> Self {
        Self {
            arithmetic_ops: self.arithmetic_ops.saturating_sub(earlier.arithmetic_ops),
            memory_loads: self.memory_loads.saturating_sub(earlier.memory_loads),
            memory_stores: self.memory_stores.saturating_sub(earlier.memory_stores),
            function_calls: self.function_calls.saturating_sub(earlier.function_calls),
            heap_allocations: self
                .heap_allocations
                .saturating_sub(earlier.heap_allocations),
            allocated_bytes: self.allocated_bytes.saturating_sub(earlier.allocated_bytes),
        }
    }
}

/// Process-wide count of threads (`std`) or nested scopes (`no_std`) executing with verification enabled.
static ACTIVE_VERIFIERS: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "std")]
std::thread_local! {
    /// Thread-local accumulator of binary arithmetic operations in active verification regions.
    pub static ARITHMETIC_OPS: Cell<u64> = const { Cell::new(0) };
    /// Thread-local accumulator of indexing memory loads in active verification regions.
    pub static MEMORY_LOADS: Cell<u64> = const { Cell::new(0) };
    /// Thread-local accumulator of indexing memory stores in active verification regions.
    pub static MEMORY_STORES: Cell<u64> = const { Cell::new(0) };
    /// Thread-local accumulator of `#[verified]` function entries in active verification regions.
    pub static FUNCTION_CALLS: Cell<u64> = const { Cell::new(0) };
    /// Thread-local accumulator of heap allocation requests in active verification regions.
    pub static HEAP_ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
    /// Thread-local accumulator of allocated heap bytes in active verification regions.
    pub static ALLOCATED_BYTES: Cell<u64> = const { Cell::new(0) };
    /// Thread-local re-entrant depth counter tracking nested verification scopes on the calling thread.
    pub static VERIFICATION_DEPTH: Cell<u32> = const { Cell::new(0) };
}

#[cfg(not(feature = "std"))]
mod no_std_counters {
    use core::sync::atomic::Ordering;

    #[cfg(all(target_pointer_width = "64", target_has_atomic = "64"))]
    mod inner {
        use core::sync::atomic::{AtomicU64, Ordering};

        pub(super) static ARITHMETIC_OPS: AtomicU64 = AtomicU64::new(0);
        pub(super) static MEMORY_LOADS: AtomicU64 = AtomicU64::new(0);
        pub(super) static MEMORY_STORES: AtomicU64 = AtomicU64::new(0);
        pub(super) static FUNCTION_CALLS: AtomicU64 = AtomicU64::new(0);

        #[inline(always)]
        pub(super) fn add(slot: &AtomicU64, count: u64) {
            slot.fetch_add(count, Ordering::Relaxed);
        }

        #[inline(always)]
        pub(super) fn load(slot: &AtomicU64) -> u64 {
            slot.load(Ordering::Relaxed)
        }

        #[inline(always)]
        pub(super) fn clear(slot: &AtomicU64) {
            slot.store(0, Ordering::Relaxed);
        }
    }

    #[cfg(not(all(target_pointer_width = "64", target_has_atomic = "64")))]
    mod inner {
        use core::sync::atomic::{AtomicUsize, Ordering};

        pub(super) static ARITHMETIC_OPS: AtomicUsize = AtomicUsize::new(0);
        pub(super) static MEMORY_LOADS: AtomicUsize = AtomicUsize::new(0);
        pub(super) static MEMORY_STORES: AtomicUsize = AtomicUsize::new(0);
        pub(super) static FUNCTION_CALLS: AtomicUsize = AtomicUsize::new(0);

        #[inline(always)]
        pub(super) fn add(slot: &AtomicUsize, count: u64) {
            let capped = count.min(usize::MAX as u64) as usize;
            slot.fetch_add(capped, Ordering::Relaxed);
        }

        #[inline(always)]
        pub(super) fn load(slot: &AtomicUsize) -> u64 {
            slot.load(Ordering::Relaxed) as u64
        }

        #[inline(always)]
        pub(super) fn clear(slot: &AtomicUsize) {
            slot.store(0, Ordering::Relaxed);
        }
    }

    #[inline(always)]
    pub(super) fn reset() {
        let _ = Ordering::Relaxed;
        inner::clear(&inner::ARITHMETIC_OPS);
        inner::clear(&inner::MEMORY_LOADS);
        inner::clear(&inner::MEMORY_STORES);
        inner::clear(&inner::FUNCTION_CALLS);
    }

    #[inline(always)]
    pub(super) fn snapshot() -> super::ComplexityMetrics {
        super::ComplexityMetrics {
            arithmetic_ops: inner::load(&inner::ARITHMETIC_OPS),
            memory_loads: inner::load(&inner::MEMORY_LOADS),
            memory_stores: inner::load(&inner::MEMORY_STORES),
            function_calls: inner::load(&inner::FUNCTION_CALLS),
            heap_allocations: 0,
            allocated_bytes: 0,
        }
    }

    #[inline(always)]
    pub(super) fn add_arithmetic(count: u64) {
        inner::add(&inner::ARITHMETIC_OPS, count);
    }

    #[inline(always)]
    pub(super) fn add_loads(count: u64) {
        inner::add(&inner::MEMORY_LOADS, count);
    }

    #[inline(always)]
    pub(super) fn add_stores(count: u64) {
        inner::add(&inner::MEMORY_STORES, count);
    }

    #[inline(always)]
    pub(super) fn add_call() {
        inner::add(&inner::FUNCTION_CALLS, 1);
    }
}

/// Enables runtime verification mode and increments the re-entrant verification depth.
pub fn enable_verification() {
    #[cfg(feature = "std")]
    {
        let prev = VERIFICATION_DEPTH.with(|d| {
            let p = d.get();
            d.set(p.saturating_add(1));
            p
        });
        if prev == 0 {
            ACTIVE_VERIFIERS.fetch_add(1, Ordering::SeqCst);
        }
    }
    #[cfg(not(feature = "std"))]
    {
        let mut cur = ACTIVE_VERIFIERS.load(Ordering::Relaxed);
        while let Err(actual) = ACTIVE_VERIFIERS.compare_exchange_weak(
            cur,
            cur.saturating_add(1),
            Ordering::SeqCst,
            Ordering::Relaxed,
        ) {
            cur = actual;
        }
    }
}

/// Decrements the re-entrant verification depth, disabling verification when depth reaches zero.
pub fn disable_verification() {
    #[cfg(feature = "std")]
    {
        let prev = VERIFICATION_DEPTH.with(|d| {
            let p = d.get();
            if p > 0 {
                d.set(p - 1);
            }
            p
        });
        if prev == 1 {
            ACTIVE_VERIFIERS.fetch_sub(1, Ordering::SeqCst);
        }
    }
    #[cfg(not(feature = "std"))]
    {
        let mut cur = ACTIVE_VERIFIERS.load(Ordering::Relaxed);
        while let Err(actual) = ACTIVE_VERIFIERS.compare_exchange_weak(
            cur,
            cur.saturating_sub(1),
            Ordering::SeqCst,
            Ordering::Relaxed,
        ) {
            cur = actual;
        }
    }
}

#[cfg(feature = "std")]
pub(crate) fn current_verification_depth() -> u32 {
    VERIFICATION_DEPTH.with(Cell::get)
}

#[cfg(feature = "std")]
pub(crate) fn restore_verification_depth(target: u32) {
    let prev = VERIFICATION_DEPTH.with(|d| d.replace(target));
    if prev == 0 && target > 0 {
        ACTIVE_VERIFIERS.fetch_add(1, Ordering::SeqCst);
    } else if prev > 0 && target == 0 {
        ACTIVE_VERIFIERS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Returns `true` when verification instrumentation is active in the current execution context.
#[inline(always)]
pub fn is_verification_enabled() -> bool {
    #[cfg(feature = "std")]
    {
        ACTIVE_VERIFIERS.load(Ordering::Relaxed) != 0
            && VERIFICATION_DEPTH
                .try_with(|d| d.get() > 0)
                .unwrap_or(false)
    }
    #[cfg(not(feature = "std"))]
    {
        ACTIVE_VERIFIERS.load(Ordering::Relaxed) != 0
    }
}

/// Resets all complexity counters (`ARITHMETIC_OPS`, `MEMORY_LOADS`, `MEMORY_STORES`, `FUNCTION_CALLS`, `HEAP_ALLOCATIONS`, `ALLOCATED_BYTES`) to zero.
pub fn reset_metrics() {
    #[cfg(feature = "std")]
    {
        ARITHMETIC_OPS.set(0);
        MEMORY_LOADS.set(0);
        MEMORY_STORES.set(0);
        FUNCTION_CALLS.set(0);
        HEAP_ALLOCATIONS.set(0);
        ALLOCATED_BYTES.set(0);
    }
    #[cfg(not(feature = "std"))]
    {
        no_std_counters::reset();
    }
}

/// Reads the current complexity counters into a [`ComplexityMetrics`] snapshot.
pub fn get_metrics() -> ComplexityMetrics {
    #[cfg(feature = "std")]
    {
        ComplexityMetrics {
            arithmetic_ops: ARITHMETIC_OPS.get(),
            memory_loads: MEMORY_LOADS.get(),
            memory_stores: MEMORY_STORES.get(),
            function_calls: FUNCTION_CALLS.get(),
            heap_allocations: HEAP_ALLOCATIONS.get(),
            allocated_bytes: ALLOCATED_BYTES.get(),
        }
    }
    #[cfg(not(feature = "std"))]
    {
        no_std_counters::snapshot()
    }
}

/// Records a single heap allocation of `bytes` on the calling thread when verification is enabled.
#[inline(always)]
pub fn increment_allocations(bytes: u64) {
    #[cfg(feature = "std")]
    if is_verification_enabled() {
        let _ = HEAP_ALLOCATIONS.try_with(|c| c.set(c.get().saturating_add(1)));
        let _ = ALLOCATED_BYTES.try_with(|c| c.set(c.get().saturating_add(bytes)));
    }
    #[cfg(not(feature = "std"))]
    let _ = bytes;
}

/// Adds `count` arithmetic operations to the active counter when verification is enabled.
#[inline(always)]
pub fn increment_arithmetic(count: u64) {
    if is_verification_enabled() {
        #[cfg(feature = "std")]
        ARITHMETIC_OPS.set(ARITHMETIC_OPS.get() + count);
        #[cfg(not(feature = "std"))]
        no_std_counters::add_arithmetic(count);
    }
}

/// Adds `count` indexed memory loads to the active counter when verification is enabled.
#[inline(always)]
pub fn increment_memory_loads(count: u64) {
    if is_verification_enabled() {
        #[cfg(feature = "std")]
        MEMORY_LOADS.set(MEMORY_LOADS.get() + count);
        #[cfg(not(feature = "std"))]
        no_std_counters::add_loads(count);
    }
}

/// Adds `count` indexed memory stores to the active counter when verification is enabled.
#[inline(always)]
pub fn increment_memory_stores(count: u64) {
    if is_verification_enabled() {
        #[cfg(feature = "std")]
        MEMORY_STORES.set(MEMORY_STORES.get() + count);
        #[cfg(not(feature = "std"))]
        no_std_counters::add_stores(count);
    }
}

/// Increments the `#[verified]` function call counter by one when verification is enabled.
#[inline(always)]
pub fn increment_calls() {
    if is_verification_enabled() {
        #[cfg(feature = "std")]
        FUNCTION_CALLS.set(FUNCTION_CALLS.get() + 1);
        #[cfg(not(feature = "std"))]
        no_std_counters::add_call();
    }
}

#[cfg(all(test, feature = "std"))]
pub(crate) mod tests {
    use super::*;
    use std::sync::Mutex;

    pub(crate) static TEST_SERIAL_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_reentrant_verification_depth_and_atomic_count() {
        let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        restore_verification_depth(0);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 0);
        assert!(!is_verification_enabled());

        disable_verification();
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 0);

        enable_verification();
        assert_eq!(current_verification_depth(), 1);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 1);
        assert!(is_verification_enabled());

        enable_verification();
        assert_eq!(current_verification_depth(), 2);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 1);

        disable_verification();
        assert_eq!(current_verification_depth(), 1);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 1);
        assert!(is_verification_enabled());

        disable_verification();
        assert_eq!(current_verification_depth(), 0);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 0);
        assert!(!is_verification_enabled());
    }

    #[cfg(all(not(target_arch = "wasm32"), panic = "unwind"))]
    #[test]
    fn test_run_verified_panic_unwind_restores_depths() {
        use crate::engine::VerifiedEngine;
        let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        restore_verification_depth(0);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 0);

        let unwind_enable = std::panic::catch_unwind(|| {
            VerifiedEngine::run_verified(|| {
                enable_verification();
                assert_eq!(current_verification_depth(), 2);
                assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 1);
                panic!("simulated failure after nested enable");
            });
        });
        assert!(unwind_enable.is_err());
        assert_eq!(current_verification_depth(), 0);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 0);
        assert!(!is_verification_enabled());

        let unwind_disable = std::panic::catch_unwind(|| {
            VerifiedEngine::run_verified(|| {
                disable_verification();
                assert_eq!(current_verification_depth(), 0);
                assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 0);
                panic!("simulated failure after manual disable");
            });
        });
        assert!(unwind_disable.is_err());
        assert_eq!(current_verification_depth(), 0);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 0);
        assert!(!is_verification_enabled());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_multithreaded_active_verifiers_isolation() {
        use std::sync::{Arc, Barrier};
        let _guard = TEST_SERIAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        restore_verification_depth(0);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 0);

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let w_entered = Arc::clone(&entered);
        let w_release = Arc::clone(&release);

        let handle = std::thread::spawn(move || {
            enable_verification();
            enable_verification();
            reset_metrics();
            increment_calls();
            increment_arithmetic(5);
            increment_memory_stores(2);
            w_entered.wait();
            w_release.wait();
            let snap = get_metrics();
            disable_verification();
            disable_verification();
            snap
        });

        entered.wait();
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 1);
        assert!(!is_verification_enabled());
        reset_metrics();
        increment_arithmetic(99);
        assert_eq!(get_metrics().arithmetic_ops, 0);

        release.wait();
        let worker_snap = handle.join().expect("worker joined");
        assert_eq!(worker_snap.function_calls, 1);
        assert_eq!(worker_snap.arithmetic_ops, 5);
        assert_eq!(worker_snap.memory_stores, 2);
        assert_eq!(ACTIVE_VERIFIERS.load(Ordering::SeqCst), 0);
    }
}
