use super::*;
use crate::physics::stat_mech::KB;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use pure_math::pure_math::analysis::evolutionary::ReplicatorDynamics;
use verified_engine::engine::VerifiedEngine;

fn seeded_droplet(r: i32, seed: u64) -> SpinLattice {
    let mut lat = SpinLattice::new(30, 30, Some(seed));
    for y in 0..30 {
        for x in 0..30 {
            let (dx, dy) = (x as i32 - 15, y as i32 - 15);
            lat.set(x, y, if dx * dx + dy * dy <= r * r { 1 } else { -1 });
        }
    }
    lat
}

#[test]
#[verified_engine::verified]
fn test_ising_disordered() {
    let j_val = 1.0;
    let h_val = 0.0;
    let t_high = 100.0 * j_val / KB;

    let width = 20;
    let height = 20;
    let mut lattice = SpinLattice::new(width, height, None);

    let steps = 10_000;
    for _ in 0..steps {
        lattice.metropolis_step(t_high, j_val, h_val);
    }

    let m = lattice.magnetization();
    let max_m = (width * height) as f64;
    let avg_m_per_spin = m as f64 / max_m;

    assert!(
        avg_m_per_spin.abs() < 0.3,
        "High T Ising should be disordered (M ~ 0). Got {}",
        avg_m_per_spin
    );
}

#[test]
#[verified_engine::verified]
fn test_ising_pinned_spins_stay_fixed_with_zero_allocations() {
    let j_val = 1.0;
    let h_val = -2.0;
    let t_high = 50.0 * j_val / KB;
    let payoff = MatrixPayoff::new(DMatrix::from_row_slice(2, 2, &[1.5, 0.5, 0.5, 0.0])).unwrap();
    let mut lattice = SpinLattice::new(10, 10, Some(7));
    for x in 0..10 {
        lattice.set(x, 0, 1);
        lattice.set_pinned(x, 0, true);
        lattice.set(x, 9, -1);
        lattice.set_pinned(x, 9, true);
    }

    let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (_, metrics) = VerifiedEngine::run_verified(|| {
        lattice.evolve(20_000, t_high, j_val, h_val);
        lattice.evolve_fermi_game_with_mutation(5_000, 0.1, &payoff, 0.05);
        for _ in 0..500 {
            lattice.metropolis_step(t_high, j_val, h_val);
        }
    });
    drop(_guard);
    assert!(metrics.function_calls > 0);
    for x in 0..10 {
        assert_eq!(lattice.get(x, 0), 1);
        assert!(lattice.is_pinned(x, 0));
        assert_eq!(lattice.get(x, 9), -1);
        assert!(lattice.is_pinned(x, 9));
    }

    lattice.clear_pinned();
    assert!(lattice.pinned().iter().all(|&p| !p));
}

#[test]
#[verified_engine::verified]
fn test_fermi_game_zero_allocations_under_verified_allocator() {
    let mut lattice = SpinLattice::new(100, 100, Some(7));
    let payoff = MatrixPayoff::new(DMatrix::from_row_slice(2, 2, &[1.0, -0.1, 1.35, 0.0])).unwrap();

    let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ((m_unif, m_stag), metrics) = VerifiedEngine::run_verified(|| {
        lattice.evolve_fermi_game(5_000, 0.0, &payoff);
        lattice.evolve_fermi_game_with_mutation(5_000, 0.08, &payoff, 0.02);
        (lattice.magnetization(), lattice.staggered_magnetization())
    });
    drop(_guard);
    assert!(metrics.function_calls >= 4);
    assert!(m_unif.abs() <= 10_000);
    assert!(m_stag.abs() <= 10_000);
}

#[test]
#[verified_engine::verified]
fn test_prisoners_dilemma_droplet_survival_vs_replicator_collapse() {
    let pd_mat = DMatrix::from_row_slice(2, 2, &[1.0, -0.1, 1.25, 0.0]);
    let payoff = MatrixPayoff::new(pd_mat.clone()).unwrap();

    let mut isolated_lat = seeded_droplet(0, 1234);
    isolated_lat.evolve_fermi_game(30 * 30 * 20, 0.08, &payoff);
    assert_eq!(isolated_lat.magnetization(), -900);

    let mut droplet_lat = seeded_droplet(5, 1234);
    let init_coop = (droplet_lat.magnetization() as f64 / 900.0 + 1.0) * 0.5;
    droplet_lat.evolve_fermi_game(30 * 30 * 50, 0.08, &payoff);
    let final_coop = (droplet_lat.magnetization() as f64 / 900.0 + 1.0) * 0.5;
    assert!(
        final_coop > 0.7,
        "Droplet must expand ({init_coop:.3} -> {final_coop:.3})"
    );

    let ode = ReplicatorDynamics::new(pd_mat).unwrap();
    let traj = ode.simulate(
        DVector::from_vec(vec![init_coop, 1.0 - init_coop]),
        40.0,
        0.1,
    );
    assert!(traj.last().unwrap().1[0] < 1e-2);
}

#[test]
#[verified_engine::verified]
fn test_fermi_game_temperature_phase_transition() {
    let payoff = MatrixPayoff::new(DMatrix::from_row_slice(2, 2, &[1.0, -0.1, 1.25, 0.0])).unwrap();
    let mut cold = seeded_droplet(5, 99);
    cold.evolve_fermi_game(30 * 30 * 60, 0.08, &payoff);
    let cold_coop = (cold.magnetization() as f64 / 900.0 + 1.0) * 0.5;

    let mut hot = seeded_droplet(5, 99);
    hot.evolve_fermi_game(30 * 30 * 60, 0.9, &payoff);
    let hot_coop = (hot.magnetization() as f64 / 900.0 + 1.0) * 0.5;
    assert!(
        cold_coop > hot_coop + 0.3,
        "Expected phase transition: {cold_coop:.3} vs {hot_coop:.3}"
    );
}
#[test]
#[verified_engine::verified]
fn test_fermi_mutation_unfreezes_all_defector_lattice() {
    let harmony = MatrixPayoff::new(DMatrix::from_row_slice(2, 2, &[1.5, 0.5, 0.5, 0.0])).unwrap();
    let mut absorbed = SpinLattice::new(24, 24, Some(77));
    for y in 0..24 {
        for x in 0..24 {
            absorbed.set(x, y, -1);
        }
    }
    assert_eq!(absorbed.magnetization(), -576);

    absorbed.evolve_fermi_game(5_000, 0.1, &harmony);
    assert_eq!(absorbed.magnetization(), -576);

    absorbed.evolve_fermi_game_with_mutation(24 * 24 * 25, 0.1, &harmony, 0.02);
    let coop_frac = (absorbed.magnetization() as f64 / 576.0 + 1.0) * 0.5;
    assert!(
        coop_frac > 0.85,
        "Mutation must unfreeze absorbed -1 lattice in Harmony game, got {coop_frac:.3}"
    );
}

#[test]
#[verified_engine::verified]
fn test_antiferromagnetic_staggered_magnetization() {
    let mut lattice = SpinLattice::new(16, 16, Some(314));
    for y in 0..16 {
        for x in 0..16 {
            lattice.set(x, y, if (x + y) % 2 == 0 { 1 } else { -1 });
        }
    }
    assert_eq!(lattice.magnetization(), 0);
    assert_eq!(lattice.staggered_magnetization(), 256);

    let mut random_af = SpinLattice::new(12, 12, Some(2026));
    random_af.evolve(250_000, 0.8 / KB, -1.0, 0.0);
    let stag_ratio = (random_af.staggered_magnetization() as f64).abs() / 144.0;
    assert!(
        stag_ratio > 0.7,
        "Antiferromagnetic J = -1 lattice must develop checkerboard order, got {stag_ratio:.3}"
    );
}

#[test]
#[verified_engine::verified]
fn test_1x8_ring_canonical_energy_and_zero_temp_quench_agreement() {
    let j = 1.0;
    let temp = 1.5 * j / KB;
    let exact_ring_mean = -8.0 * j
        - 8.0 * j * ((j / 1.5).tanh() + (j / 1.5).tanh().powi(7))
            / (1.0 + (j / 1.5).tanh().powi(8));
    assert!((exact_ring_mean - (-12.780_46)).abs() < 1e-3);

    let mut lat_evolve = SpinLattice::new(1, 8, Some(101));
    lat_evolve.evolve(10_000, temp, j, 0.0);
    let mut sum_evolve = 0.0;
    let samples = 4_000usize;
    for _ in 0..samples {
        lat_evolve.evolve(16, temp, j, 0.0);
        sum_evolve += lat_evolve.hamiltonian(j, 0.0);
    }
    let mean_evolve = sum_evolve / (samples as f64);
    assert!(
        (mean_evolve - exact_ring_mean).abs() < 0.25,
        "1x8 evolve mean {mean_evolve:.3} vs exact {exact_ring_mean:.3}"
    );

    let mut lat_step = SpinLattice::new(1, 8, Some(202));
    for _ in 0..10_000 {
        lat_step.metropolis_step(temp, j, 0.0);
    }
    let mut sum_step = 0.0;
    for _ in 0..samples {
        for _ in 0..16 {
            lat_step.metropolis_step(temp, j, 0.0);
        }
        sum_step += lat_step.hamiltonian(j, 0.0);
    }
    let mean_step = sum_step / (samples as f64);
    assert!(
        (mean_step - exact_ring_mean).abs() < 0.25,
        "1x8 metropolis_step mean {mean_step:.3} vs exact {exact_ring_mean:.3}"
    );

    // Zero-temperature quench agreement on 1x8 ring with identical initial state & seed
    let mut q_evolve = SpinLattice::new(1, 8, Some(77));
    let mut q_step = SpinLattice::new(1, 8, Some(77));
    q_evolve.evolve(400, 0.0, j, 0.0);
    for _ in 0..400 {
        q_step.metropolis_step(0.0, j, 0.0);
    }
    assert_eq!(q_evolve.spins(), q_step.spins());

    // Empty and 1x1 lattices must never panic
    let mut empty = SpinLattice::new(0, 0, Some(1));
    empty.metropolis_step(temp, j, 0.0);
    empty.evolve(10, temp, j, 0.0);
    assert_eq!(empty.hamiltonian(j, 0.0), 0.0);

    let mut single = SpinLattice::new(1, 1, Some(1));
    single.set(0, 0, -1);
    single.evolve(20, 0.0, j, 1.0);
    assert_eq!(single.get(0, 0), 1);
}

#[test]
#[verified_engine::verified]
fn test_pinned_site_invariance_across_even_and_odd_grids() {
    let j = 1.0;
    let h = -1.5;
    let t_high = 25.0 * j / KB;
    for &(w, h_dim) in &[(10, 10), (16, 12), (9, 9), (11, 7)] {
        let mut lattice = SpinLattice::new(w, h_dim, Some((w * 31 + h_dim) as u64));
        let coords = [(0, 0), (w - 1, 0), (0, h_dim - 1), (w / 2, h_dim / 2)];
        for (k, &(x, y)) in coords.iter().enumerate() {
            let spin = if k % 2 == 0 { 1 } else { -1 };
            lattice.set(x, y, spin);
            lattice.set_pinned(x, y, true);
        }
        lattice.evolve(w * h_dim * 25 + 17, t_high, j, h);
        for _ in 0..200 {
            lattice.metropolis_step(t_high, j, h);
        }
        for (k, &(x, y)) in coords.iter().enumerate() {
            let expected = if k % 2 == 0 { 1 } else { -1 };
            assert_eq!(lattice.get(x, y), expected);
            assert!(lattice.is_pinned(x, y));
        }
    }
}

#[test]
#[verified_engine::verified]
fn test_spin_lattice_rectangular_addressing_exact_row_major() {
    let (w, h) = (11, 4);
    let mut lattice = SpinLattice::new(w, h, Some(77));
    lattice.reset_uniform_with_seed(1, 77);

    // Sites with x >= h distinguish (x, y) from swapped (y, x).
    let targets = [(10, 3), (8, 1), (5, 0)];
    for &(x, y) in &targets {
        lattice.set(x, y, -1);
        lattice.set_pinned(x, y, true);
    }

    for &(x, y) in &targets {
        let flat = math_scalars::flatten_2d_index(x, y, w);
        assert_eq!(lattice.get(x, y), -1);
        assert_eq!(lattice.spins()[flat], -1);
        assert!(lattice.is_pinned(x, y));
        assert!(lattice.pinned()[flat]);
    }
    assert_eq!(lattice.get(1, 3), 1);
    assert!(!lattice.is_pinned(1, 3));
}

#[test]
#[verified_engine::verified]
fn test_width_divisor_exact_and_edge_cases() {
    assert_eq!(WidthDivisor::new(0).decode_xy(0, 0), (0, 0));
    assert_eq!(WidthDivisor::new(1).decode_xy(7, 8), (0, 7));

    for &w in &[2_usize, 3, 7, 16, 100, 101] {
        let div = WidthDivisor::new(w);
        let count = w * 13;
        for idx in 0..count {
            assert_eq!(div.decode_xy(idx, count), (idx % w, idx / w));
        }
    }

    #[cfg(target_pointer_width = "64")]
    {
        let w = 101_usize;
        let div = WidthDivisor::new(w);
        let big_count = (u32::MAX as usize) + 1_000;
        let big_idx = (u32::MAX as usize) + 37;
        assert_eq!(
            div.decode_xy(big_idx, big_count),
            (big_idx % w, big_idx / w)
        );
    }
}

#[test]
#[verified_engine::verified]
fn test_unpinned_ising_evolve_and_metropolis_step_zero_allocations() {
    let j = 1.0;
    let temp = 2.0 * j / KB;
    let mut lattice = SpinLattice::new(66, 10, Some(2026));

    let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (mag, metrics) = VerifiedEngine::run_verified(|| {
        lattice.evolve(66 * 10 * 4 + 19, temp, j, 0.0);
        for _ in 0..256 {
            lattice.metropolis_step(temp, j, 0.0);
        }
        lattice.magnetization()
    });
    drop(_guard);

    assert!(metrics.function_calls > 0);
    assert!(mag.abs() <= 660);
}

#[test]
#[verified_engine::verified]
fn test_ising_canonical_magnetization_even_odd_and_sweep_boundaries() {
    let j = 1.0;
    let t_cold = 1.0 * j / KB;
    for &(w, h) in &[(12_usize, 12_usize), (11, 11)] {
        let mut lat = SpinLattice::new(w, h, Some((w * 17 + h) as u64));
        lat.evolve(w * h * 4_000, t_cold, j, 0.0);
        let mag_ratio = (lat.magnetization() as f64).abs() / ((w * h) as f64);
        assert!(
            mag_ratio > 0.8,
            "{w}x{h} grid did not magnetize: ratio={mag_ratio:.3}"
        );
    }

    // Exercise thresh == 0 (never flip) and thresh == u32::MAX (always flip) across even & odd widths.
    for &(w, h) in &[(2_usize, 2_usize), (3, 3), (5, 4), (66, 4)] {
        let mut lat = SpinLattice::new(w, h, Some(99));
        lat.reset_uniform_with_seed(1, 99);
        let zero_lut = [[0_u32; 5]; 2];
        lat.sweep_red_black_unpinned(0, &zero_lut);
        lat.sweep_red_black_unpinned(1, &zero_lut);
        assert!(lat.spins().iter().all(|&s| s == 1));

        let max_lut = [[u32::MAX; 5]; 2];
        lat.sweep_red_black_unpinned(0, &max_lut);
        lat.sweep_red_black_unpinned(1, &max_lut);
        assert!(lat.spins().iter().all(|&s| s == -1));
    }

    // Degenerate dimensions must be no-ops in sweep_red_black_unpinned and evolve safely.
    for &(w, h) in &[(0_usize, 0_usize), (1, 1), (1, 8), (8, 1)] {
        let mut lat = SpinLattice::new(w, h, Some(5));
        let max_lut = [[u32::MAX; 5]; 2];
        lat.sweep_red_black_unpinned(0, &max_lut);
        lat.evolve(32, t_cold, j, 0.0);
        lat.metropolis_step(t_cold, j, 0.0);
    }
}
