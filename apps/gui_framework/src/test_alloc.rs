#![cfg_attr(any(), verified(opt_out = "tests"))]

use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;

thread_local! {
    static ON_MEASURED_THREAD: Cell<bool> = const { Cell::new(false) };
    static PEAK_TRACKING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static LIVE_HEAP_BYTES: Cell<isize> = const { Cell::new(0) };
    static PEAK_LIVE_HEAP_BYTES: Cell<usize> = const { Cell::new(0) };
}

/// Wraps `VerifiedAllocator` in unit tests to delegate thread-local allocation counts and bytes
/// while tracking peak live heap bytes for streaming export tests.
pub struct CountingVerifiedAllocator;

impl CountingVerifiedAllocator {
    #[inline]
    fn record_live_delta(delta: isize) {
        if !PEAK_TRACKING_ACTIVE.try_with(Cell::get).unwrap_or(false)
            || !ON_MEASURED_THREAD.try_with(Cell::get).unwrap_or(false)
        {
            return;
        }
        let _ = LIVE_HEAP_BYTES.try_with(|live| {
            let curr = live.get().saturating_add(delta);
            live.set(curr);
            if curr > 0 {
                let _ = PEAK_LIVE_HEAP_BYTES.try_with(|peak| {
                    let curr_usize = curr as usize;
                    if curr_usize > peak.get() {
                        peak.set(curr_usize);
                    }
                });
            }
        });
    }
}

unsafe impl GlobalAlloc for CountingVerifiedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr =
            unsafe { oxidizemath::verified_engine::allocator::VerifiedAllocator.alloc(layout) };
        if !ptr.is_null() {
            Self::record_live_delta(layout.size() as isize);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        Self::record_live_delta(-(layout.size() as isize));
        unsafe { oxidizemath::verified_engine::allocator::VerifiedAllocator.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe {
            oxidizemath::verified_engine::allocator::VerifiedAllocator.alloc_zeroed(layout)
        };
        if !ptr.is_null() {
            Self::record_live_delta(layout.size() as isize);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let next = unsafe {
            oxidizemath::verified_engine::allocator::VerifiedAllocator
                .realloc(ptr, layout, new_size)
        };
        if !next.is_null() {
            Self::record_live_delta(new_size as isize - layout.size() as isize);
        }
        next
    }
}

struct TrackingResetGuard;

impl Drop for TrackingResetGuard {
    fn drop(&mut self) {
        let _ = PEAK_TRACKING_ACTIVE.try_with(|c| c.set(false));
        let _ = ON_MEASURED_THREAD.try_with(|c| c.set(false));
    }
}

/// Executes `f` and returns `(output, alloc_count, alloc_bytes)` recorded by
/// `VerifiedAllocator` on the calling thread without any size threshold filter.
#[cfg(any(feature = "epidemiology", feature = "pure_math"))]
pub fn measure_coord_series_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    oxidizemath::verified_engine::allocator::reset_thread_alloc_stats();
    let out = f();
    let (count, bytes) = oxidizemath::verified_engine::allocator::thread_alloc_stats();
    (out, count as usize, bytes as usize)
}

/// Executes `f` and returns `(output, peak_live_heap_bytes)` on the calling thread.
pub fn measure_peak_live_heap_bytes<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ON_MEASURED_THREAD.with(|c| c.set(true));
    LIVE_HEAP_BYTES.with(|c| c.set(0));
    PEAK_LIVE_HEAP_BYTES.with(|c| c.set(0));
    PEAK_TRACKING_ACTIVE.with(|c| c.set(true));
    let _reset = TrackingResetGuard;
    let out = f();
    drop(_reset);
    let peak = PEAK_LIVE_HEAP_BYTES.with(Cell::get);
    (out, peak)
}
