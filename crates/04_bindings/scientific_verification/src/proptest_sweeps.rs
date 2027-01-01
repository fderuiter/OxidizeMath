#[cfg(not(target_arch = "wasm32"))]
mod host_sweeps {
    use domain_engineering::engineering::battery_degradation::{
        Cycles, DepthOfDischarge, PowerLawModel,
    };
    use domain_engineering::engineering::radar::FmcwConfig;
    use domain_engineering::engineering::{
        CuttingSpeed, MaterialConstant, ToolExponent, calculate_taylor_tool_life,
    };
    use domain_finance::finance::copula::{Correlation, GaussianCopula, Probability};
    use domain_medicine::medicine::clinical_trials::survival_analysis::{
        Observation, kaplan_meier, log_rank_test,
    };
    use domain_medicine::medicine::clinical_trials::types::SurvivalTime;
    use domain_physics::physics::fluid_dynamics::lattice_boltzmann::{
        BgkCollision, CollisionModel, D2Q9, Lattice2D, LatticeBoltzmannD2Q9,
    };
    use domain_quantum::quantum::quantum::schrodinger::{
        evolve_state, state_norm_squared, time_evolution_operator,
    };
    use domain_quantum::quantum::quantum::types::{QuantumOperator, QuantumState};
    use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
    use num_complex::Complex;
    use proptest::collection::vec;
    use proptest::prelude::*;
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
    use pure_math::pure_math::special_functions::bessel::{bessel_j, bessel_y, spherical_bessel_j};
    use std::collections::BTreeMap;
    use std::f64::consts::PI;

    fn seeded_runner(cases: u32) -> TestRunner {
        let cfg = Config {
            cases,
            failure_persistence: None,
            ..Config::default()
        };
        TestRunner::new_with_rng(cfg, TestRng::deterministic_rng(RngAlgorithm::ChaCha))
    }

    pub fn sweep_copula_and_special_functions(
        counts: &mut BTreeMap<String, usize>,
    ) -> Result<(), String> {
        let mut runner = seeded_runner(48);
        runner
            .run(
                &(-0.92f64..0.92f64, 0.03f64..0.95f64, 0.03f64..0.95f64),
                |(rho, u, v)| {
                    let cop = GaussianCopula::bivariate(Correlation::new(rho).unwrap()).unwrap();
                    let pu = Probability::new(u).unwrap();
                    let pv = Probability::new(v).unwrap();
                    let c = cop.cdf(&[pu, pv]).unwrap().value();
                    prop_assert!(c + 1e-9 >= (u + v - 1.0).max(0.0) && c <= u.min(v) + 1e-9);
                    Ok(())
                },
            )
            .map_err(|e| format!("Copula proptest failed: {e}"))?;
        *counts.entry("domain_finance".to_string()).or_insert(0) += 1;

        let mut runner_bessel = seeded_runner(48);
        runner_bessel
            .run(&(0.2f64..4.5f64, 0.3f64..75.0f64), |(nu, x)| {
                let w = bessel_j(nu, x) * bessel_y(nu + 1.0, x)
                    - bessel_j(nu + 1.0, x) * bessel_y(nu, x);
                let exact = -2.0 / (PI * x);
                prop_assert!((w - exact).abs() < 1e-11 * exact.abs().max(1.0));
                Ok(())
            })
            .map_err(|e| format!("Bessel proptest failed: {e}"))?;
        sweep_bessel_edge_regimes()?;
        *counts.entry("pure_math".to_string()).or_insert(0) += 1;

        Ok(())
    }

    fn sweep_bessel_edge_regimes() -> Result<(), String> {
        let mut runner = seeded_runner(24);
        runner
            .run(&(1.0e-12f64..9.0e-9f64, 1u64..6u64), |(x, l)| {
                let pos = spherical_bessel_j(l, x);
                let neg = spherical_bessel_j(l, -x);
                let sign = if l % 2 == 1 { -1.0 } else { 1.0 };
                prop_assert!(pos.is_finite() && pos > 0.0);
                prop_assert_eq!(neg, sign * pos);
                Ok(())
            })
            .map_err(|e| format!("Spherical Bessel small-x proptest failed: {e}"))?;
        if bessel_j(300.0, 0.1) != 0.0 || bessel_y(100.0, 0.01) != f64::NEG_INFINITY {
            return Err("Bessel overflow regime failed".to_string());
        }
        if bessel_j(5_000_000.0, 1.0) != 0.0 || bessel_y(5_000_000.0, 1.0) != f64::NEG_INFINITY {
            return Err("Bessel huge-order Debye regime failed".to_string());
        }
        if !bessel_y(2.0, 2.197_141_326_031_017).is_finite() {
            return Err("Bessel Neumann zero returned non-finite value".to_string());
        }
        Ok(())
    }

    fn sweep_quantum_and_lbm(counts: &mut BTreeMap<String, usize>) -> Result<(), String> {
        let mut q_runner = seeded_runner(48);
        q_runner
            .run(
                &(
                    -2.5f64..2.5f64,
                    -2.5f64..2.5f64,
                    -1.5f64..1.5f64,
                    0.02f64..1.2f64,
                ),
                |(e0, e1, v, t)| {
                    let h = QuantumOperator::new(DMatrix::from_row_slice(
                        2,
                        2,
                        &[
                            Complex::new(e0, 0.0),
                            Complex::new(v, 0.25),
                            Complex::new(v, -0.25),
                            Complex::new(e1, 0.0),
                        ],
                    ));
                    let u = time_evolution_operator(&h, t, 1.0);
                    let id = DMatrix::<Complex<f64>>::identity(2, 2);
                    prop_assert!((u.matrix.adjoint() * &u.matrix - id).norm() < 1e-11);
                    let psi = QuantumState::new(DVector::from_vec(vec![
                        Complex::new(0.8, 0.0),
                        Complex::new(0.0, 0.6),
                    ]));
                    prop_assert!(
                        (state_norm_squared(&evolve_state(&psi, &h, t, 1.0)) - 1.0).abs() < 1e-11
                    );
                    Ok(())
                },
            )
            .map_err(|e| format!("Quantum proptest failed: {e}"))?;
        *counts.entry("domain_quantum".to_string()).or_insert(0) += 1;

        let mut lbm_runner = seeded_runner(36);
        lbm_runner
            .run(
                &(0.6f64..1.5f64, 0.8f64..1.3f64, -0.06f64..0.06f64),
                |(tau, rho, ux)| {
                    let mut f = D2Q9::equilibrium(rho, ux, -0.02);
                    let bgk = BgkCollision { tau };
                    <BgkCollision as CollisionModel<9, D2Q9>>::apply(&bgk, &mut f, rho, ux, -0.02);
                    prop_assert!((f.iter().sum::<f64>() - rho).abs() < 1e-12);
                    let mut grid = LatticeBoltzmannD2Q9::new(8, 6, tau);
                    grid.set_inlet(3, 2, 1, 1, ux, 0.0);
                    grid.step();
                    let m0: f64 = grid.state.density().iter().sum();
                    grid.step();
                    let m1: f64 = grid.state.density().iter().sum();
                    prop_assert!((m1 - m0).abs() < 1e-11);
                    Ok(())
                },
            )
            .map_err(|e| format!("LBM proptest failed: {e}"))?;
        *counts.entry("domain_physics".to_string()).or_insert(0) += 1;
        Ok(())
    }

    fn sweep_survival(counts: &mut BTreeMap<String, usize>) -> Result<(), String> {
        let mut km_runner = seeded_runner(48);
        let arm = vec((0.2f64..40.0f64, any::<bool>()), 4..18);
        km_runner
            .run(&(arm.clone(), arm), |(a1, a2)| {
                let g1: Vec<Observation> = a1
                    .iter()
                    .map(|&(t, ev)| Observation {
                        time: SurvivalTime::new(t).unwrap(),
                        event_occurred: ev,
                    })
                    .collect();
                let g2: Vec<Observation> = a2
                    .iter()
                    .map(|&(t, ev)| Observation {
                        time: SurvivalTime::new(t).unwrap(),
                        event_occurred: ev,
                    })
                    .collect();
                let mut prev = 1.0;
                for pt in kaplan_meier(&g1) {
                    prop_assert!(
                        pt.survival_probability >= 0.0 && pt.survival_probability <= prev + 1e-12
                    );
                    prev = pt.survival_probability;
                }
                if let (Ok(r1), Ok(r2)) = (log_rank_test(&g1, &g2), log_rank_test(&g2, &g1)) {
                    prop_assert!((r1.statistic - r2.statistic).abs() < 1e-10);
                }
                Ok(())
            })
            .map_err(|e| format!("Survival proptest failed: {e}"))?;
        *counts.entry("domain_medicine".to_string()).or_insert(0) += 1;
        Ok(())
    }

    fn sweep_engineering(counts: &mut BTreeMap<String, usize>) -> Result<(), String> {
        let mut eng_runner = seeded_runner(48);
        eng_runner
            .run(
                &(0.25f64..3.5f64, 20.0f64..95.0f64, 25.0f64..90.0f64),
                |(range_m, dod_pct, speed_v)| {
                    let cfg = FmcwConfig::iwr6843_default();
                    let fb = FmcwConfig::beat_frequency(cfg.bandwidth / cfg.chirp_time, range_m);
                    prop_assert!((cfg.range_from_beat_frequency(fb) - range_m).abs() < 1e-11);

                    let battery = PowerLawModel::standard();
                    let dod = DepthOfDischarge::new_clamped(dod_pct);
                    let c10 = f64::from(battery.capacity(Cycles::new_clamped(10.0), dod));
                    let c200 = f64::from(battery.capacity(Cycles::new_clamped(200.0), dod));
                    prop_assert!(c200 <= c10 + 1e-12 && c200 >= 0.0 && c10 <= 1.0);

                    let c_mat = MaterialConstant::new(120.0).unwrap();
                    let n_exp = ToolExponent::new(0.25).unwrap();
                    let v = CuttingSpeed::new(speed_v).unwrap();
                    let t = calculate_taylor_tool_life(v, c_mat, n_exp).value();
                    prop_assert!((v.value() * t.powf(n_exp.value()) - c_mat.value()).abs() < 1e-9);
                    Ok(())
                },
            )
            .map_err(|e| format!("Engineering proptest failed: {e}"))?;
        *counts.entry("domain_engineering".to_string()).or_insert(0) += 1;
        Ok(())
    }

    pub fn sweep_quantum_lbm_and_survival(
        counts: &mut BTreeMap<String, usize>,
    ) -> Result<(), String> {
        sweep_quantum_and_lbm(counts)?;
        sweep_survival(counts)?;
        sweep_engineering(counts)
    }
}

/// Executes all 6 seeded deterministic Tier 2 property suites on host targets, returning
/// deterministic per-crate check counts.
pub(crate) fn verify_property_sweeps_by_crate()
-> Result<std::collections::BTreeMap<String, usize>, String> {
    #[cfg(target_arch = "wasm32")]
    {
        Ok(std::collections::BTreeMap::new())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut counts = std::collections::BTreeMap::new();
        host_sweeps::sweep_copula_and_special_functions(&mut counts)?;
        host_sweeps::sweep_quantum_lbm_and_survival(&mut counts)?;
        Ok(counts)
    }
}

/// Executes all 6 seeded deterministic Tier 2 property suites on host targets, returning `6`.
pub fn verify_property_sweeps() -> Result<usize, String> {
    Ok(verify_property_sweeps_by_crate()?.values().sum())
}
