use super::*;
use engine_linalg::DenseMatrix as DMatrix;
use pure_math::pure_math::analysis::evolutionary::MatrixPayoff;
use verified_engine::engine::VerifiedEngine;

#[verified_engine::verified]
fn sample_wheel_csr() -> (usize, Vec<usize>, Vec<usize>, Vec<f64>) {
    let adj: [&[usize]; 5] = [
        &[1, 2, 3, 4],
        &[0, 2, 4],
        &[0, 1, 3],
        &[0, 2, 4],
        &[0, 1, 3],
    ];
    let mut row_ptr = Vec::with_capacity(6);
    let mut col_idx = Vec::new();
    row_ptr.push(0);
    for nbrs in adj {
        col_idx.extend_from_slice(nbrs);
        row_ptr.push(col_idx.len());
    }
    assert_eq!(row_ptr.len(), 6);
    let weights = vec![1.0; col_idx.len()];
    (5, row_ptr, col_idx, weights)
}

#[test]
fn test_graph_spin_system_csr_validation_and_ferromagnetic_alignment() {
    let (n, row_ptr, col_idx, weights) = sample_wheel_csr();
    let mut sys = GraphSpinSystem::try_from_csr(n, row_ptr, col_idx, weights, Some(123)).unwrap();
    assert_eq!(sys.num_edges(), 8);
    sys.evolve(10_000, 0.25 / KB, 1.0, 0.25);
    assert!(sys.normalized_magnetization() > 0.6);
    assert!(sys.total_energy(1.0, 0.25).is_finite());

    assert!(GraphSpinSystem::try_from_csr(2, vec![0, 1], vec![0], vec![1.0], Some(1)).is_err());
    assert!(GraphSpinSystem::try_from_csr(2, vec![0, 1, 1], vec![5], vec![1.0], Some(1)).is_err());
}

#[test]
fn test_graph_spin_system_zero_alloc_1000_steps_under_verified_engine() {
    let (n, row_ptr, col_idx, weights) = sample_wheel_csr();
    let mut sys = GraphSpinSystem::try_from_csr(n, row_ptr, col_idx, weights, Some(42)).unwrap();
    let payoff = MatrixPayoff::new(DMatrix::from_row_slice(2, 2, &[1.0, -0.15, 1.2, 0.0])).unwrap();

    let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ((mag, coop), metrics) = VerifiedEngine::run_verified(|| {
        sys.evolve(1_000, 1.2 / KB, 1.0, 0.0);
        sys.evolve_fermi_game(1_000, 0.1, &payoff);
        (sys.magnetization(), sys.cooperator_fraction())
    });
    assert!(mag.abs() <= 5);
    assert!((0.0..=1.0).contains(&coop));
    assert!(metrics.function_calls > 0);
}

fn reference_csr_evolve(
    spins: &mut [i8],
    csr: (&[usize], &[usize], &[f64]),
    rng: &mut oxidize_core::rng::OxidizeRng,
    steps: usize,
    params: (f64, f64, f64),
) {
    use math_rng::{sample_bounded_usize, sample_closed_open};
    let (row_ptr, col_idx, weights) = csr;
    let (temperature, j_coupling, h_field) = params;
    let n = spins.len();
    let inv_kbt = 1.0 / (KB * temperature);
    for _ in 0..steps {
        let idx = sample_bounded_usize(rng, n);
        let s_i = spins[idx];
        let mut nbr_sum = 0.0_f64;
        for k in row_ptr[idx]..row_ptr[idx + 1] {
            nbr_sum += weights[k] * f64::from(spins[col_idx[k]]);
        }
        let delta_e = 2.0 * f64::from(s_i) * (j_coupling * nbr_sum + h_field);
        let accept = if delta_e <= 0.0 {
            true
        } else {
            let exponent = (-inv_kbt * delta_e).clamp(-500.0, 0.0);
            sample_closed_open::<f64, _>(rng) < exponent.exp()
        };
        if accept {
            spins[idx] = -s_i;
        }
    }
}

#[test]
fn test_graph_spin_system_bit_exact_equivalence_ferromagnetic_and_frustrated() {
    let ferro_edges: Vec<(usize, usize, f64)> = vec![
        (0, 1, 1.0),
        (1, 2, 0.5),
        (2, 3, 1.5),
        (3, 4, 1.0),
        (4, 0, 0.25),
        (0, 2, 0.75),
        (1, 3, 1.25),
    ];
    let frustrated_edges: Vec<(usize, usize, f64)> = vec![
        (0, 1, -1.0),
        (1, 2, -1.0),
        (2, 0, -1.0),
        (2, 3, 0.5),
        (3, 4, -0.5),
        (4, 0, 1.0),
        (1, 4, -0.25),
    ];
    for (seed, edges, j, h, temp) in [
        (77_u64, &ferro_edges, 1.0, 0.15, 0.8 / KB),
        (99_u64, &frustrated_edges, 1.0, -0.1, 0.4 / KB),
    ] {
        let init_spins = vec![1, -1, 1, -1, 1];
        let mut sys = GraphSpinSystem::new_with_spins(init_spins.clone(), edges, Some(seed));
        let mut ref_spins = init_spins;
        let mut ref_rng = oxidize_core::rng::OxidizeRng::new(seed);
        let row_ptr = sys.row_ptr().to_vec();
        let col_idx = sys.col_idx().to_vec();
        let weights = sys.weights().to_vec();

        sys.evolve(5_000, temp, j, h);
        reference_csr_evolve(
            &mut ref_spins,
            (&row_ptr, &col_idx, &weights),
            &mut ref_rng,
            5_000,
            (temp, j, h),
        );
        assert_eq!(sys.spins(), ref_spins.as_slice());
        for i in 0..sys.n_nodes() {
            assert!((sys.local_fields[i] - sys.weighted_neighbor_sum(i)).abs() < 1e-12);
        }
    }
}
