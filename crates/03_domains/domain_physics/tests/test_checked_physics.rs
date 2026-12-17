//! Integration tests for checked constructors and typed error enums across `domain_physics`.

use domain_physics::error::FluidError;
use domain_physics::physics::fluid_dynamics::lattice_boltzmann::state::LatticeState;
use verified_engine::allocator::VerifiedAllocator;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn fluid_checked_apis_reject_invalid_configurations() {
    assert!(matches!(
        LatticeState::<9>::try_new(usize::MAX, 2),
        Err(FluidError::GridDimensionsOverflow {
            width: usize::MAX,
            height: 2,
        })
    ));
    assert!(LatticeState::<9>::try_new(4, 4).is_ok());
}
