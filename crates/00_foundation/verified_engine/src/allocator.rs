use core::cell::Cell;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use verified_engine_macros::runtime_violation;

/// Global allocator wrapper enforcing NASA Power of 10 Rule 3 (no post-initialization heap
/// allocation inside verified execution regions).
///
/// When installed via `#[global_allocator]` and `THREAD_LOCK_DEPTH > 0` on the calling thread, any
/// non-unwinding `alloc`, `alloc_zeroed`, or `realloc` call emits a structured `FATAL` JSON payload
/// and aborts the process.
pub struct VerifiedAllocator;

/// Set by [`VerifiedAllocator`]'s [`GlobalAlloc`] hooks as soon as global allocations route
/// through `VerifiedAllocator` (or a delegating wrapper such as `CountingVerifiedAllocator`).
pub static ALLOCATOR_HOOKED: AtomicBool = AtomicBool::new(false);

/// Process-wide atomic flag mirroring whether at least one thread currently holds an allocation lock
/// (`ACTIVE_LOCKED_THREADS > 0`).
///
/// For concurrency-safe per-thread lock checks across parallel test threads, prefer
/// [`is_allocation_locked`].
pub static MEMORY_LOCK: AtomicBool = AtomicBool::new(false);

/// Process-wide count of threads with `THREAD_LOCK_DEPTH > 0`.
static ACTIVE_LOCKED_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Spin-synchronized latch serializing `0 <-> 1` thread-lock transitions so `MEMORY_LOCK` always
/// mirrors `ACTIVE_LOCKED_THREADS > 0` without heap allocation.
static LOCK_STATE_SYNC: AtomicBool = AtomicBool::new(false);

std::thread_local! {
    /// Per-thread re-entrant lock depth incremented by [`lock_allocations`] and decremented by
    /// [`unlock_allocations`].
    pub static THREAD_LOCK_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Thread-local count of heap allocations observed by [`VerifiedAllocator`].
    pub static THREAD_ALLOC_COUNT: Cell<u64> = const { Cell::new(0) };
    /// Thread-local total bytes requested through [`VerifiedAllocator`].
    pub static THREAD_ALLOC_BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Resets the calling thread's [`THREAD_ALLOC_COUNT`] and [`THREAD_ALLOC_BYTES`] counters to zero.
pub fn reset_thread_alloc_stats() {
    let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(0));
    let _ = THREAD_ALLOC_BYTES.try_with(|c| c.set(0));
}

/// Returns `(allocation_count, allocated_bytes)` recorded by [`VerifiedAllocator`] on the calling thread.
pub fn thread_alloc_stats() -> (u64, u64) {
    let count = THREAD_ALLOC_COUNT.try_with(Cell::get).unwrap_or(0);
    let bytes = THREAD_ALLOC_BYTES.try_with(Cell::get).unwrap_or(0);
    (count, bytes)
}

/// Returns `true` if [`VerifiedAllocator`] has observed at least one global allocation request.
#[inline]
pub fn has_observed_allocation() -> bool {
    ALLOCATOR_HOOKED.load(Ordering::Acquire)
}

fn sync_thread_lock_transition(entering: bool) {
    while LOCK_STATE_SYNC
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
    let active = if entering {
        ACTIVE_LOCKED_THREADS.fetch_add(1, Ordering::SeqCst) + 1
    } else {
        ACTIVE_LOCKED_THREADS.fetch_sub(1, Ordering::SeqCst) - 1
    };
    MEMORY_LOCK.store(active > 0, Ordering::SeqCst);
    LOCK_STATE_SYNC.store(false, Ordering::Release);
}

/// Increments the calling thread's allocation lock depth (`THREAD_LOCK_DEPTH`) and mirrors
/// `ACTIVE_LOCKED_THREADS > 0` into [`MEMORY_LOCK`].
///
/// # Example
/// ```
/// use std::sync::atomic::Ordering;
/// use verified_engine::allocator::{
///     MEMORY_LOCK, is_allocation_locked, lock_allocations, unlock_allocations,
/// };
/// use verified_engine::metrics::is_verification_enabled;
///
/// assert!(!is_verification_enabled());
/// assert!(!is_allocation_locked());
/// lock_allocations();
/// assert!(is_allocation_locked());
/// assert!(MEMORY_LOCK.load(Ordering::SeqCst));
/// unlock_allocations();
/// assert!(!is_allocation_locked());
/// ```
pub fn lock_allocations() {
    let prev = THREAD_LOCK_DEPTH.with(|d| {
        let p = d.get();
        d.set(p.saturating_add(1));
        p
    });
    if prev == 0 {
        sync_thread_lock_transition(true);
    }
}

/// Decrements the calling thread's allocation lock depth (`THREAD_LOCK_DEPTH`), releasing
/// [`MEMORY_LOCK`] when the last locked thread exits its outermost region.
pub fn unlock_allocations() {
    let prev = THREAD_LOCK_DEPTH.with(|d| {
        let p = d.get();
        if p > 0 {
            d.set(p - 1);
        }
        p
    });
    if prev == 1 {
        sync_thread_lock_transition(false);
    }
}

pub(crate) fn current_lock_depth() -> u32 {
    THREAD_LOCK_DEPTH.with(Cell::get)
}

pub(crate) fn restore_lock_depth(target: u32) {
    let prev = THREAD_LOCK_DEPTH.with(|d| d.replace(target));
    if prev == 0 && target > 0 {
        sync_thread_lock_transition(true);
    } else if prev > 0 && target == 0 {
        sync_thread_lock_transition(false);
    }
}

/// Set once a violation starts being reported. Writing the FATAL payload to stderr can itself
/// allocate (lazy stderr/thread-local setup on macOS), so allocations made while reporting are
/// passed straight to `System` instead of re-entering the trap and overflowing the stack.
static REPORTING_VIOLATION: AtomicBool = AtomicBool::new(false);

/// Returns `true` when heap allocations are locked on the calling thread (`THREAD_LOCK_DEPTH > 0`).
///
/// Unlike [`MEMORY_LOCK`], which mirrors whether *any* thread in the process currently holds an
/// allocation lock (`ACTIVE_LOCKED_THREADS > 0`), `is_allocation_locked` queries the calling
/// thread's own re-entrant lock scope and is therefore concurrency-safe across parallel test
/// threads.
#[inline]
#[must_use]
pub fn is_allocation_locked() -> bool {
    ACTIVE_LOCKED_THREADS.load(Ordering::Relaxed) != 0
        && THREAD_LOCK_DEPTH.try_with(|d| d.get() > 0).unwrap_or(false)
}

#[inline]
fn record_allocation(bytes: usize) {
    ALLOCATOR_HOOKED.store(true, Ordering::Release);
    let b = bytes as u64;
    let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
    let _ = THREAD_ALLOC_BYTES.try_with(|c| c.set(c.get().saturating_add(b)));
    crate::metrics::increment_allocations(b);
}

/// Returns `true` when this allocation must trip the Rule 3 trap on the calling thread.
#[inline]
fn should_trap() -> bool {
    is_allocation_locked()
        && !std::thread::panicking()
        && !REPORTING_VIOLATION.swap(true, Ordering::SeqCst)
}

unsafe impl GlobalAlloc for VerifiedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !REPORTING_VIOLATION.load(Ordering::Relaxed) {
            record_allocation(layout.size());
        }
        if should_trap() {
            runtime_violation!("VIOLATION: Dynamic memory allocation after initialization.");
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !REPORTING_VIOLATION.load(Ordering::Relaxed) {
            record_allocation(layout.size());
        }
        if should_trap() {
            runtime_violation!("VIOLATION: Dynamic memory allocation after initialization.");
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !REPORTING_VIOLATION.load(Ordering::Relaxed) {
            record_allocation(new_size);
        }
        if should_trap() {
            runtime_violation!("VIOLATION: Dynamic memory reallocation after initialization.");
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
