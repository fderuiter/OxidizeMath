//! Integration test binary deliberately omitting `#[global_allocator]` to verify that
//! `VerifiedEngine::run_verified` fails closed before executing the user closure.

use std::sync::atomic::Ordering;
use verified_engine::allocator::ALLOCATOR_HOOKED;
use verified_engine::engine::VerifiedEngine;

#[cfg(panic = "unwind")]
#[test]
fn test_run_verified_panics_immediately_when_allocator_is_unhooked() {
    use std::sync::atomic::AtomicBool;

    assert!(
        !ALLOCATOR_HOOKED.load(Ordering::Acquire),
        "this binary must not install VerifiedAllocator"
    );

    let closure_invoked = AtomicBool::new(false);
    let outcome = std::panic::catch_unwind(|| {
        VerifiedEngine::run_verified(|| {
            closure_invoked.store(true, Ordering::SeqCst);
            42_u64
        })
    });

    assert!(
        outcome.is_err(),
        "run_verified must panic when #[global_allocator] is not VerifiedAllocator"
    );
    assert!(
        !closure_invoked.load(Ordering::SeqCst),
        "run_verified must panic before invoking the target closure"
    );
}

#[cfg(not(panic = "unwind"))]
#[test]
#[should_panic(expected = "VerifiedEngine::run_verified requires VerifiedAllocator")]
fn test_run_verified_panics_immediately_when_allocator_is_unhooked_abort_mode() {
    assert!(!ALLOCATOR_HOOKED.load(Ordering::Acquire));
    let _ = VerifiedEngine::run_verified(|| 42_u64);
}
