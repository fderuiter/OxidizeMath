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
/// use verified_engine::allocator::{MEMORY_LOCK, lock_allocations, unlock_allocations};
/// use verified_engine::metrics::is_verification_enabled;
///
/// assert!(!is_verification_enabled());
/// lock_allocations();
/// assert!(MEMORY_LOCK.load(Ordering::SeqCst));
/// unlock_allocations();
/// assert!(!MEMORY_LOCK.load(Ordering::SeqCst));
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

/// Probes a 1-byte global allocation when [`ALLOCATOR_HOOKED`] is not yet observed and panics
/// immediately if [`VerifiedAllocator`] (or a delegating wrapper) is not installed via
/// `#[global_allocator]`.
pub(crate) fn ensure_allocator_hooked_or_panic() {
    if !ALLOCATOR_HOOKED.load(Ordering::Acquire) {
        let saved_depth = current_lock_depth();
        if saved_depth > 0 {
            restore_lock_depth(0);
        }
        let layout = Layout::from_size_align(1, 1).expect("valid 1-byte layout");
        let ptr = std::hint::black_box(unsafe { std::alloc::alloc(layout) });
        if !ptr.is_null() {
            unsafe { std::alloc::dealloc(ptr, layout) };
        }
        if saved_depth > 0 {
            restore_lock_depth(saved_depth);
        }
        assert!(
            ALLOCATOR_HOOKED.load(Ordering::Acquire),
            "VerifiedEngine::run_verified requires VerifiedAllocator (or a delegating wrapper) \
             to be installed via #[global_allocator] so zero-allocation guarantees are enforced."
        );
    }
}

/// Set once a violation starts being reported. Writing the FATAL payload to stderr can itself
/// allocate (lazy stderr/thread-local setup on macOS), so allocations made while reporting are
/// passed straight to `System` instead of re-entering the trap and overflowing the stack.
static REPORTING_VIOLATION: AtomicBool = AtomicBool::new(false);

/// Returns `true` when this allocation must trip the Rule 3 trap on the calling thread.
#[inline]
fn should_trap() -> bool {
    ACTIVE_LOCKED_THREADS.load(Ordering::Relaxed) != 0
        && THREAD_LOCK_DEPTH.try_with(|d| d.get() > 0).unwrap_or(false)
        && !std::thread::panicking()
        && !REPORTING_VIOLATION.swap(true, Ordering::SeqCst)
}

unsafe impl GlobalAlloc for VerifiedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATOR_HOOKED.store(true, Ordering::Release);
        if should_trap() {
            runtime_violation!("VIOLATION: Dynamic memory allocation after initialization.");
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATOR_HOOKED.store(true, Ordering::Release);
        if should_trap() {
            runtime_violation!("VIOLATION: Dynamic memory allocation after initialization.");
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATOR_HOOKED.store(true, Ordering::Release);
        if should_trap() {
            runtime_violation!("VIOLATION: Dynamic memory reallocation after initialization.");
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}
