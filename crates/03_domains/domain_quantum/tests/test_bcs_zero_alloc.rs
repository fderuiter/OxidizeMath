//! VerifiedAllocator lock tests confirming zero dynamic heap allocations across
//! finite-temperature BCS gap solving, Bogoliubov coherence, and Dynes NIS conductance.

use domain_quantum::quantum::solid_state::bcs::{
    BcsGapSolver, IsotropicBCSModel, coherence_factors_normal_limit, dynes_dos_ratio,
    nis_tunneling_conductance, quasiparticle_energy,
};
use domain_quantum::quantum::solid_state::types::{ElectronVolts, Kelvin};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn test_bcs_zero_heap_allocations_under_verified_allocator() {
    let n_levels = 160usize;
    let hw_d = 0.04_f64;
    let d_xi = (2.0 * hw_d) / (n_levels as f64);
    let energies: Vec<f64> = (0..n_levels)
        .map(|i| -hw_d + ((i as f64) + 0.5) * d_xi)
        .collect();
    let base_model = IsotropicBCSModel::new(energies, 0.30 * d_xi, hw_d)
        .unwrap()
        .with_temperature(Kelvin::new(4.2));
    let solver = BcsGapSolver::new()
        .with_max_iterations(400)
        .with_tolerance(1e-11)
        .with_mixing_param(0.8);

    let ((gap_ev, nis_peak), _metrics) = VerifiedEngine::run_verified(|| {
        let tc = base_model.critical_temperature().unwrap();
        let k_zero = base_model.pairing_kernel(ElectronVolts::new(0.0)).unwrap();
        assert!(tc.as_f64() > 1.0 && k_zero > 1.0);

        let gap = solver.solve(&base_model, ElectronVolts::new(0.0)).unwrap();
        let qp = quasiparticle_energy(ElectronVolts::new(0.002), gap);
        let (u, v) = coherence_factors_normal_limit(ElectronVolts::new(0.0), gap).unwrap();
        assert!(qp.as_f64() >= gap.as_f64() && (u * u + v * v - 1.0).abs() < 1e-12);

        let gamma = ElectronVolts::new(0.0002);
        let dos = dynes_dos_ratio(gap, gap, gamma).unwrap();
        let g_nis =
            nis_tunneling_conductance(gap, gap, gamma, Kelvin::new(0.25 * tc.as_f64())).unwrap();
        assert!(dos > 1.0 && g_nis > 1.0);

        (gap.as_f64(), g_nis)
    });

    assert!(gap_ev > 0.0 && nis_peak > 1.0);
}
