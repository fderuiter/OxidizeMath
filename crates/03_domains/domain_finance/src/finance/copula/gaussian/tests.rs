use super::*;
use approx::assert_relative_eq;
use math_commons::registry::TOLERANCE_HIGH;
use pure_math::pure_math::analysis::integration::{ClenshawCurtis, Integrator};
use pure_math::pure_math::statistics::monte_carlo::{normal_cdf_fast, normal_inv_cdf_fast};

/// Exact 1D factor integral for equicorrelated Gaussian copula ($\rho \in [0, 1)$):
/// $\Phi_\Sigma(b) = \int_{-\infty}^\infty \phi(z) \prod_{i=1}^d \Phi((b_i - \sqrt{\rho} z)/\sqrt{1 - \rho}) dz$.
fn exact_equicorrelated_copula_cdf(u: &[f64], rho: f64) -> f64 {
    let zs: Vec<f64> = u.iter().map(|&ui| normal_inv_cdf_fast(ui)).collect();
    let s_rho = rho.sqrt();
    let s_rem = (1.0 - rho).sqrt();
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let quad = ClenshawCurtis;
    quad.integrate(
        |z| {
            let phi = inv_sqrt_2pi * (-0.5 * z * z).exp();
            let mut prod = 1.0;
            for &b in &zs {
                prod *= normal_cdf_fast((b - s_rho * z) / s_rem);
            }
            phi * prod
        },
        -9.0,
        9.0,
        1e-11,
    )
    .value
}

fn equicorrelated_matrix(dim: usize, rho: f64) -> CorrelationMatrix {
    let mat = DenseMatrix::from_fn(dim, dim, |i, j| if i == j { 1.0 } else { rho });
    CorrelationMatrix::new(mat).expect("valid equicorrelated matrix")
}

#[test]
#[verified_engine::verified]
fn test_gaussian_copula_creation() {
    let rho = Correlation::new(0.5).unwrap();
    let copula = GaussianCopula::bivariate(rho).unwrap();
    assert_eq!(copula.correlation().dimension(), 2);
}

#[test]
#[verified_engine::verified]
fn test_gaussian_copula_independence() {
    let rho = Correlation::new(0.0).unwrap();
    let copula = GaussianCopula::bivariate(rho).unwrap();

    let u1 = Probability::new(0.7).unwrap();
    let u2 = Probability::new(0.8).unwrap();
    let joint = copula.cdf(&[u1, u2]).unwrap();

    let expected = u1.value() * u2.value();
    assert_relative_eq!(joint.value(), expected, epsilon = TOLERANCE_HIGH);
}

#[test]
#[verified_engine::verified]
fn test_gaussian_copula_positive_and_negative_correlation() {
    let copula_indep = GaussianCopula::bivariate(Correlation::new(0.0).unwrap()).unwrap();
    let copula_pos = GaussianCopula::bivariate(Correlation::new(0.7).unwrap()).unwrap();
    let copula_neg = GaussianCopula::bivariate(Correlation::new(-0.5).unwrap()).unwrap();

    let u1 = Probability::new(0.8).unwrap();
    let u2 = Probability::new(0.8).unwrap();
    let joint_indep = copula_indep.cdf(&[u1, u2]).unwrap().value();
    assert!(copula_pos.cdf(&[u1, u2]).unwrap().value() > joint_indep);
    assert!(copula_neg.cdf(&[u1, u2]).unwrap().value() < joint_indep);
}

#[test]
#[verified_engine::verified]
fn test_boundary_axioms_and_single_leg_identity() {
    let one_d = GaussianCopula::new(CorrelationMatrix::new(DenseMatrix::identity(1, 1)).unwrap());
    let u = Probability::new(0.37).unwrap();
    assert_eq!(one_d.cdf(&[u]).unwrap().value(), 0.37);

    let copula = GaussianCopula::bivariate(Correlation::new(-0.42).unwrap()).unwrap();
    let p0 = Probability::new(0.0).unwrap();
    let p1 = Probability::new(1.0).unwrap();
    assert_eq!(copula.cdf(&[p0, p0]).unwrap().value(), 0.0);
    assert_eq!(copula.cdf(&[p0, u]).unwrap().value(), 0.0);
    assert_eq!(copula.cdf(&[u, p0]).unwrap().value(), 0.0);
    assert_eq!(copula.cdf(&[p1, u]).unwrap().value(), 0.37);
    assert_eq!(copula.cdf(&[u, p1]).unwrap().value(), 0.37);
    assert_eq!(copula.cdf(&[p1, p1]).unwrap().value(), 1.0);
}

#[test]
#[verified_engine::verified]
fn test_comonotonic_and_countermonotonic_frechet_bounds() {
    let pos = GaussianCopula::bivariate(Correlation::new(1.0).unwrap()).unwrap();
    let neg = GaussianCopula::bivariate(Correlation::new(-1.0).unwrap()).unwrap();
    let u1 = Probability::new(0.35).unwrap();
    let u2 = Probability::new(0.80).unwrap();

    assert_relative_eq!(pos.cdf(&[u1, u2]).unwrap().value(), 0.35, epsilon = 1e-15);
    assert_relative_eq!(neg.cdf(&[u1, u2]).unwrap().value(), 0.15, epsilon = 1e-15);
    assert_relative_eq!(
        pos.multivariate_cdf(&[u1, u2]).unwrap().value(),
        0.35,
        epsilon = 1e-15
    );
    assert_relative_eq!(
        neg.multivariate_cdf(&[u1, u2]).unwrap().value(),
        0.15,
        epsilon = 1e-15
    );
}

#[test]
#[verified_engine::verified]
fn test_sgp_joint_probability_and_multileg_reduction() {
    let p_a = Probability::new(0.01).unwrap();
    let p_b = Probability::new(0.60).unwrap();
    let corr2 = CorrelationMatrix::bivariate(Correlation::new(-0.15).unwrap()).unwrap();
    let joint2 = sgp_joint_probability(&[p_a, p_b], &corr2).unwrap();
    assert!(joint2.value() < p_a.value() * p_b.value());

    let corr3 = CorrelationMatrix::new(DenseMatrix::from_row_slice(
        3,
        3,
        &[1.0, -0.15, 0.25, -0.15, 1.0, 0.30, 0.25, 0.30, 1.0],
    ))
    .unwrap();
    let reduced =
        sgp_joint_probability(&[p_a, p_b, Probability::new(1.0).unwrap()], &corr3).unwrap();
    assert_relative_eq!(reduced.value(), joint2.value(), epsilon = 1e-15);
}

#[test]
#[verified_engine::verified]
fn test_multivariate_cholesky_validation() {
    let mat = DenseMatrix::from_row_slice(3, 3, &[1.0, 0.2, 0.1, 0.2, 1.0, 0.3, 0.1, 0.3, 1.0]);
    let corr = CorrelationMatrix::new(mat).unwrap();
    let copula = GaussianCopula::new(corr);
    let u = [
        Probability::new(0.4).unwrap(),
        Probability::new(0.5).unwrap(),
        Probability::new(0.6).unwrap(),
    ];
    let joint = copula.cdf(&u).unwrap().value();
    assert!(joint > 0.4 * 0.5 * 0.6 && joint <= 0.4);

    let invalid =
        DenseMatrix::from_row_slice(3, 3, &[1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0]);
    assert!(matches!(
        CorrelationMatrix::new(invalid),
        Err(CopulaError::NotPositiveDefinite)
    ));
}

#[test]
#[verified_engine::verified]
fn test_multivariate_gaussian_copula_3d_5d_10d_accuracy() {
    // 3D equicorrelated (rho = 0.4)
    let u3_raw = [0.65, 0.75, 0.55];
    let u3: Vec<Probability> = u3_raw
        .iter()
        .map(|&v| Probability::new(v).unwrap())
        .collect();
    let cop3 = GaussianCopula::new(equicorrelated_matrix(3, 0.4));
    let (p3, se3) = cop3.multivariate_cdf_with_error(&u3, 2048, 42).unwrap();
    let exact3 = exact_equicorrelated_copula_cdf(&u3_raw, 0.4);
    assert!(
        (p3.value() - exact3).abs() < 1.5e-3,
        "3D got {} vs {}",
        p3.value(),
        exact3
    );
    assert!((0.0..2e-3).contains(&se3));

    // 5D equicorrelated (rho = 0.35) via both multivariate_cdf and sgp_joint_probability
    let u5_raw = [0.7, 0.6, 0.8, 0.65, 0.75];
    let u5: Vec<Probability> = u5_raw
        .iter()
        .map(|&v| Probability::new(v).unwrap())
        .collect();
    let mat5 = equicorrelated_matrix(5, 0.35);
    let p5_qmc = GaussianCopula::new(mat5.clone())
        .multivariate_cdf(&u5)
        .unwrap();
    let p5 = sgp_joint_probability(&u5, &mat5).unwrap();
    let exact5 = exact_equicorrelated_copula_cdf(&u5_raw, 0.35);
    assert!((p5_qmc.value() - exact5).abs() < 2.5e-3);
    assert!((p5.value() - exact5).abs() < 2.5e-3);

    // 10D equicorrelated (rho = 0.3)
    let u10_raw = [0.75; 10];
    let u10: Vec<Probability> = u10_raw
        .iter()
        .map(|&v| Probability::new(v).unwrap())
        .collect();
    let cop10 = GaussianCopula::new(equicorrelated_matrix(10, 0.3));
    let p10_qmc = cop10.multivariate_cdf(&u10).unwrap();
    let p10 = cop10.cdf(&u10).unwrap();
    let exact10 = exact_equicorrelated_copula_cdf(&u10_raw, 0.3);
    assert!((p10_qmc.value() - exact10).abs() < 5e-3);
    assert!((p10.value() - exact10).abs() < 5e-3);

    // Non-positive-definite 3x3 matrix (all off-diagonals -0.8 -> eigenvalue -0.6 < 0)
    let non_spd = DenseMatrix::from_fn(3, 3, |i, j| if i == j { 1.0 } else { -0.8 });
    assert_eq!(
        CorrelationMatrix::new(non_spd),
        Err(CopulaError::NotPositiveDefinite)
    );
}

#[test]
#[verified_engine::verified]
fn test_three_leg_parlay_and_tail_crash_benchmarks() {
    let corr = CorrelationMatrix::equicorrelated(3, Correlation::new(0.60).unwrap()).unwrap();
    let copula = GaussianCopula::new(corr.clone());

    let u_parlay = [Probability::new(0.55).unwrap(); 3];
    let exact_parlay = exact_equicorrelated_copula_cdf(&[0.55; 3], 0.60);
    let qmc_parlay = copula.cdf(&u_parlay).unwrap().value();
    assert!((exact_parlay - 0.3272).abs() < 2e-4);
    assert!((qmc_parlay - exact_parlay).abs() <= 0.005);
    let sgp = sgp_joint_probability(&u_parlay, &corr).unwrap().value();
    assert!((sgp - qmc_parlay).abs() < 1e-12);

    let u_crash = [Probability::new(0.05).unwrap(); 3];
    let exact_crash = exact_equicorrelated_copula_cdf(&[0.05; 3], 0.60);
    let qmc_crash = copula.cdf(&u_crash).unwrap().value();
    let naive_crash = 0.05_f64.powi(3);
    assert!((exact_crash - 0.007_668).abs() < 2e-5);
    assert!((qmc_crash - exact_crash).abs() <= 0.001);
    let multiplier = qmc_crash / naive_crash;
    assert!((multiplier - 61.35).abs() < 2.0);
}

#[test]
#[verified_engine::verified]
fn test_cdf_with_seed_and_workspace_zero_allocation_3_to_12_legs() {
    use super::super::DEFAULT_COPULA_QMC_PAIRS;
    use verified_engine::engine::VerifiedEngine;

    for &legs in &[3_usize, 4, 6, 8, 10, 12] {
        let corr =
            CorrelationMatrix::equicorrelated(legs, Correlation::new(0.50).unwrap()).unwrap();
        let copula = GaussianCopula::new(corr);
        let marginals = vec![Probability::new(0.60).unwrap(); legs];
        let raw = vec![0.60_f64; legs];
        let exact = exact_equicorrelated_copula_cdf(&raw, 0.50);
        let (res_seed, _) = VerifiedEngine::run_verified(|| {
            copula.cdf_with_seed(
                &marginals,
                oxidize_core::rng::BASE_SEED,
                DEFAULT_COPULA_QMC_PAIRS,
            )
        });
        let val_seed = res_seed.unwrap().value();
        assert!((val_seed - exact).abs() <= 0.005);

        let mut workspace = CopulaQmcWorkspace::with_capacity(16);
        let (res_ws, _) = VerifiedEngine::run_verified(|| {
            copula.cdf_with_workspace(
                &marginals,
                oxidize_core::rng::BASE_SEED,
                DEFAULT_COPULA_QMC_PAIRS,
                &mut workspace,
            )
        });
        assert!((res_ws.unwrap().value() - val_seed).abs() < 1e-12);
    }
}

fn legacy_unscrambled_genz_step(
    chol_l: &DenseMatrix<f64>,
    zs: &[f64],
    shifts: &[f64],
    y: &mut [f64],
    m: usize,
    anti: bool,
    e0: f64,
) -> f64 {
    let dim = zs.len();
    let mut prod = e0;
    for i in 0..(dim - 1) {
        let base = pure_math::pure_math::statistics::qmc::FIRST_64_PRIMES[i];
        let mut u_q = (pure_math::pure_math::statistics::qmc::radical_inverse(m as u64, base)
            + shifts[i])
            .fract();
        if anti {
            u_q = 1.0 - u_q;
        }
        let ei = if i == 0 {
            e0
        } else {
            let dot: f64 = (0..i).map(|j| chol_l[(i, j)] * y[j]).sum();
            let v = normal_cdf_fast((zs[i] - dot) / chol_l[(i, i)]);
            prod *= v;
            v
        };
        y[i] = normal_inv_cdf_fast((u_q * ei).clamp(1e-15, 1.0 - 1e-15));
    }
    let last = dim - 1;
    let dot: f64 = (0..last).map(|j| chol_l[(last, j)] * y[j]).sum();
    prod * normal_cdf_fast((zs[last] - dot) / chol_l[(last, last)])
}

fn legacy_unscrambled_64d_genz_copula(
    corr: &CorrelationMatrix,
    u: &[Probability],
    seed: u64,
    n_pairs: usize,
) -> f64 {
    let zs: Vec<f64> = u.iter().map(|p| normal_inv_cdf_fast(p.value())).collect();
    let mut rng = oxidize_core::rng::OxidizeRng::new(seed);
    let mut shifts = vec![0.0_f64; u.len() - 1];
    math_rng::fill_cranley_patterson_shifts(&mut shifts, &mut rng);
    let chol_l = corr.cholesky_factor();
    let e0 = normal_cdf_fast(zs[0] / chol_l[(0, 0)]);
    let mut y = vec![0.0_f64; u.len()];
    let mut total = 0.0;
    for m in 1..=n_pairs {
        total += legacy_unscrambled_genz_step(chol_l, &zs, &shifts, &mut y, m, false, e0);
        total += legacy_unscrambled_genz_step(chol_l, &zs, &shifts, &mut y, m, true, e0);
    }
    total / (2.0 * n_pairs as f64)
}

#[test]
#[verified_engine::verified]
fn test_64_leg_copula_scrambled_halton_reduces_rmse_over_5x_and_zero_alloc_ws() {
    use verified_engine::engine::VerifiedEngine;

    let legs = 64_usize;
    let corr = CorrelationMatrix::equicorrelated(legs, Correlation::new(-0.0155).unwrap()).unwrap();
    let copula = GaussianCopula::new(corr.clone());
    let marginals = vec![Probability::new(0.98).unwrap(); legs];
    let exact = copula
        .multivariate_cdf_with_error(&marginals, 16_384, 777)
        .unwrap()
        .0
        .value();
    let mut ws = CopulaQmcWorkspace::with_capacity(68);

    for &pairs in &[256_usize, 1_024] {
        let mut scr_sq = 0.0_f64;
        let mut raw_sq = 0.0_f64;
        for t in 0..16_u64 {
            let seed = oxidize_core::rng::BASE_SEED.wrapping_add(t * 0x9E37_79B9);
            let p_seed = copula
                .cdf_with_seed(&marginals, seed, pairs)
                .unwrap()
                .value();
            let (res_ws, _) = VerifiedEngine::run_verified(|| {
                copula.cdf_with_workspace(&marginals, seed, pairs, &mut ws)
            });
            assert_eq!(res_ws.unwrap().value().to_bits(), p_seed.to_bits());
            let p_raw = legacy_unscrambled_64d_genz_copula(&corr, &marginals, seed, pairs);
            scr_sq += (p_seed - exact).powi(2);
            raw_sq += (p_raw - exact).powi(2);
        }
        let scr_rmse = (scr_sq / 16.0).sqrt();
        let raw_rmse = (raw_sq / 16.0).sqrt();
        assert!(
            raw_rmse > 5.0 * scr_rmse,
            "64D pairs={pairs}: scrambled RMSE {scr_rmse} did not beat raw {raw_rmse} by >5x"
        );
    }

    let corr68 = CorrelationMatrix::equicorrelated(68, Correlation::new(0.35).unwrap()).unwrap();
    let cop68 = GaussianCopula::new(corr68);
    let marg68 = vec![Probability::new(0.85).unwrap(); 68];
    let (res68, _) = VerifiedEngine::run_verified(|| {
        cop68.cdf_with_workspace(&marg68, oxidize_core::rng::BASE_SEED, 256, &mut ws)
    });
    let exact68 = exact_equicorrelated_copula_cdf(&vec![0.85_f64; 68], 0.35);
    assert!((res68.unwrap().value() - exact68).abs() < 5e-3);
}

// [cite:clinical_trials_statistics]
