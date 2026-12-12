//! Tier 5 memory arena overflow, zero-capacity, and zero-allocation security suite for `math_memory`.

use math_memory::{ArenaLayout, ByteArena, OwnedByteArena, padded_slice_bytes};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_arena_layout_overflow_and_capacity_rejected() {
    let mut layout = ArenaLayout::new();
    assert!(layout.reserve::<u64>(usize::MAX).is_err());
    assert_eq!(padded_slice_bytes::<f64>(usize::MAX), None);
    assert_eq!(padded_slice_bytes::<f64>(0), Some(0));

    let mut tiny = [0_u8; 8];
    let mut arena = ByteArena::new(&mut tiny);
    assert!(arena.alloc_slice::<f64>(usize::MAX).is_err());
    assert!(arena.alloc_slice::<f64>(4).is_err());
}

#[test]
#[verified_engine::verified]
fn security_arena_zero_alloc_subnormal_roundtrip() {
    let mut layout = ArenaLayout::new();
    let region = layout.reserve::<f64>(4).expect("valid 4-element layout");
    let mut owned = OwnedByteArena::from_layout(&layout);
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let (sum, _) = VerifiedEngine::run_verified(|| {
        let slice = owned.region_slice_mut(region);
        slice.copy_from_slice(&[sub, -sub, 1.0, sub]);
        let mut acc = 0.0_f64;
        for &v in slice.iter() {
            acc += v;
        }
        acc
    });

    assert!(sum.is_finite());
    assert!((sum - (1.0 + sub)).abs() <= f64::EPSILON);
}
