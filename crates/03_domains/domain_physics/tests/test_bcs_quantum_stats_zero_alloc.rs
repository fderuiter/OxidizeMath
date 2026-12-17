//! VerifiedAllocator lock tests confirming zero dynamic heap allocations across
//! CODATA SI `ElectronVolts`/`Kelvin` quantum occupancy and canonical ensembles.

use domain_physics::physics::stat_mech::ensembles::canonical_thermodynamics_ev;
use domain_physics::physics::stat_mech::quantum_stats::{
    BoseEinstein, FermiDirac, MaxwellBoltzmann, calculate_occupancy_ev,
};
use math_commons::units::{ElectronVolts, Kelvin};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn test_quantum_stats_zero_heap_allocations_under_verified_allocator() {
    let mut spectrum = [ElectronVolts::new(0.0); 16];
    for (idx, slot) in spectrum.iter_mut().enumerate() {
        *slot = ElectronVolts::new(0.05 + (idx as f64) * 0.015);
    }

    let ((fd_sum, be_sum, mb_sum, z_canon), _metrics) = VerifiedEngine::run_verified(|| {
        let temp = Kelvin::new(300.0);
        let mu_fermi = ElectronVolts::new(0.20);
        let mu_bose = ElectronVolts::new(-0.02);
        let (mut fd_acc, mut be_acc, mut mb_acc) = (0.0, 0.0, 0.0);
        for step in 0..64 {
            let e = ElectronVolts::new(0.01 + (step as f64) * 0.01);
            fd_acc += calculate_occupancy_ev(FermiDirac, e, mu_fermi, temp).unwrap();
            be_acc += calculate_occupancy_ev(BoseEinstein, e, mu_bose, temp).unwrap();
            mb_acc += calculate_occupancy_ev(MaxwellBoltzmann, e, mu_fermi, temp).unwrap();
        }

        let canon = canonical_thermodynamics_ev(&spectrum, temp).unwrap();
        (fd_acc, be_acc, mb_acc, canon.partition_function)
    });

    assert!(fd_sum > 0.0 && be_sum > 0.0 && mb_sum > 0.0 && z_canon > 0.0);
}
