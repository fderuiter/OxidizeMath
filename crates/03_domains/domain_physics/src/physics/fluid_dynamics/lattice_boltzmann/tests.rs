#[cfg(test)]
#[allow(clippy::module_inception)]
mod tests {

    use crate::physics::fluid_dynamics::lattice_boltzmann::model::*;

    const Q: usize = 9;

    #[test]
    #[verified_engine::verified]
    fn test_bgk_collision() {
        let tau = 1.0;
        let strategy = BgkCollision { tau };
        let mut f = [0.0; Q];
        let rho = 1.0;
        let ux = 0.0;
        let uy = 0.0;

        let eq = D2Q9::equilibrium(rho, ux, uy);
        for k in 0..Q {
            f[k] = eq[k] + 0.1;
        }

        <BgkCollision as CollisionModel<9, D2Q9>>::apply(&strategy, &mut f, rho, ux, uy);

        for k in 0..Q {
            assert!((f[k] - eq[k]).abs() < math_commons::registry::TOLERANCE_STANDARD);
        }
    }

    #[test]
    #[verified_engine::verified]
    fn test_solver_initialization() {
        let solver = LatticeBoltzmannD2Q9::new(10, 10, 1.0);
        assert_eq!(solver.state.rho.len(), 100);
        for i in 0..100 {
            assert!((solver.state.rho[i] - 1.0).abs() < math_commons::registry::TOLERANCE_STANDARD);
            assert!(solver.state.ux[i].abs() < math_commons::registry::TOLERANCE_STANDARD);
        }
    }

    #[test]
    #[verified_engine::verified]
    fn test_gui_compliance_dynamic_inputs() {
        let width = 20;
        let height = 10;
        let tau = 1.0;

        let mut solver: LatticeBoltzmannD2Q9<BgkCollision> =
            LatticeBoltzmannD2Q9::new(width, height, tau);

        solver.set_inlet(0, 4, 1, 2, 0.1, 0.0);
        solver.step();
        let inlet_u = solver.get_velocity_magnitude(0, 4);
        assert!(inlet_u > 0.0);

        solver.collision_model.tau = 2.0;
        solver.step();
        assert!(solver.state.rho[0].is_finite());

        let obs_x = 10;
        let obs_y = 5;
        solver.set_obstacle(obs_x, obs_y, true);
        solver.step();

        assert!(solver.is_obstacle(obs_x, obs_y));
        let (ux, uy) = solver.get_velocity(obs_x, obs_y);
        assert_eq!(ux, 0.0);
        assert_eq!(uy, 0.0);

        solver.clear_obstacles();
        assert!(!solver.is_obstacle(obs_x, obs_y));

        solver = LatticeBoltzmannD2Q9::new(width, height, 0.6);
        assert!(
            (solver.collision_model.tau - 0.6).abs() < math_commons::registry::TOLERANCE_STANDARD
        );
    }

    #[test]
    fn test_row_major_velocity_and_obstacle_projection_zero_alloc() {
        use crate::physics::fluid_dynamics::lattice_boltzmann::{
            advance_wind_tunnel_step, project_obstacles_row_major_into,
            project_velocity_row_major_into, sync_obstacles_row_major,
        };
        use math_commons::math_kernel::types::flatten_2d_index;

        let (width, height) = (12, 7);
        let mut solver = LatticeBoltzmannD2Q9::new(width, height, 0.65);
        let mut row_obs = vec![false; width * height];
        row_obs[flatten_2d_index(5, 3, width)] = true;

        let mut out_ux = vec![0.0; width * height];
        let mut out_uy = vec![0.0; width * height];
        let mut out_obs = vec![false; width * height];

        let ((), _metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
            sync_obstacles_row_major(&mut solver, &row_obs);
            for _ in 0..8 {
                advance_wind_tunnel_step(&mut solver, 0.1);
            }
            project_velocity_row_major_into(&solver, &mut out_ux, &mut out_uy);
            project_obstacles_row_major_into(&solver, &mut out_obs);
        });

        assert!(solver.is_obstacle(5, 3));
        assert_eq!(out_obs, row_obs);
        assert_eq!(out_ux[flatten_2d_index(5, 3, width)], 0.0);
        assert_eq!(out_uy[flatten_2d_index(5, 3, width)], 0.0);

        for y in 0..height {
            for x in 0..width {
                let idx = flatten_2d_index(x, y, width);
                let (vx, vy) = solver.get_velocity(x, y);
                assert!((out_ux[idx] - vx).abs() < 1e-12);
                assert!((out_uy[idx] - vy).abs() < 1e-12);
            }
        }

        // Erasing obstacle restores rest equilibrium safely
        row_obs[flatten_2d_index(5, 3, width)] = false;
        sync_obstacles_row_major(&mut solver, &row_obs);
        assert!(!solver.is_obstacle(5, 3));
        assert!((solver.get_density(5, 3) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_branchless_macroscopic_non_positive_and_non_finite_detection() {
        let zero_pop = [0.0; Q];
        let (r0, ux0, uy0) = engine_pde::lbm::d2q9_macroscopic_branchless(&zero_pop);
        assert_eq!((r0, ux0, uy0), (0.0, 0.0, 0.0));
        assert!(r0.is_finite() && ux0.is_finite() && uy0.is_finite());

        let neg_pop = [-0.5, 0.1, -0.2, -0.3, 0.0, 0.05, -0.05, 0.0, 0.0];
        let (rn, uxn, uyn) = engine_pde::lbm::d2q9_macroscopic_branchless(&neg_pop);
        assert_eq!((rn, uxn, uyn), (0.0, 0.0, 0.0));
        assert!(rn.is_finite() && uxn.is_finite() && uyn.is_finite());

        let mut solver = LatticeBoltzmannD2Q9::new(6, 6, 0.8);
        let idx = solver.state.cell_index(3, 3);
        let mut bad = D2Q9::equilibrium(1.0, 0.0, 0.0);
        bad[0] = f64::NAN;
        solver.state.set_f(idx, bad);
        solver.step();
        assert!(!solver.state.is_finite);

        let mut solver_inf = LatticeBoltzmannD2Q9::new(6, 6, 0.8);
        let mut inf_pop = D2Q9::equilibrium(1.0, 0.0, 0.0);
        inf_pop[0] = f64::NEG_INFINITY;
        solver_inf.state.set_f(idx, inf_pop);
        solver_inf.step();
        assert!(!solver_inf.state.is_finite);
    }

    #[test]
    fn test_custom_collision_model_fallback_matches_bgk() {
        struct CustomBgk {
            tau: f64,
        }
        impl CollisionModel<9, D2Q9> for CustomBgk {
            fn apply(&self, f: &mut [f64; 9], rho: f64, ux: f64, uy: f64) {
                let eq = D2Q9::equilibrium(rho, ux, uy);
                engine_pde::lbm::bgk_relax(f, &eq, self.tau);
            }
        }

        let mut bgk_solver = LatticeBoltzmannD2Q9::new(8, 8, 0.75);
        let mut custom_solver = LatticeBoltzmannD2Q9::new_with_model(8, 8, CustomBgk { tau: 0.75 });
        bgk_solver.set_inlet(0, 2, 1, 4, 0.08, 0.01);
        custom_solver.set_inlet(0, 2, 1, 4, 0.08, 0.01);
        for _ in 0..5 {
            bgk_solver.step();
            custom_solver.step();
        }
        for (a, b) in bgk_solver
            .state
            .density()
            .iter()
            .zip(custom_solver.state.density())
        {
            assert!((a - b).abs() < 1e-13);
        }
    }

    struct ReferenceBgk {
        tau: f64,
    }

    impl CollisionModel<9, D2Q9> for ReferenceBgk {
        fn apply(&self, f: &mut [f64; 9], rho: f64, ux: f64, uy: f64) {
            let eq = D2Q9::equilibrium(rho, ux, uy);
            engine_pde::lbm::bgk_relax(f, &eq, self.tau);
        }
    }

    #[test]
    fn test_d2q9_clean_row_inner_remainders_0_to_3_and_small_grids() {
        for &(width, height) in &[(2, 2), (2, 5), (6, 2), (6, 6), (7, 6), (8, 6), (9, 6)] {
            let mut bgk = LatticeBoltzmannD2Q9::new(width, height, 0.72);
            let mut custom =
                LatticeBoltzmannD2Q9::new_with_model(width, height, ReferenceBgk { tau: 0.72 });
            bgk.set_inlet(0, 0, 1, height, 0.06, -0.02);
            custom.set_inlet(0, 0, 1, height, 0.06, -0.02);
            for _ in 0..5 {
                bgk.step();
                custom.step();
            }
            assert!(bgk.state.is_finite);
            assert!(custom.state.is_finite);
            for i in 0..width * height {
                assert!((bgk.state.rho[i] - custom.state.rho[i]).abs() < 1e-12);
                assert!((bgk.state.ux[i] - custom.state.ux[i]).abs() < 1e-12);
                assert!((bgk.state.uy[i] - custom.state.uy[i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_d2q9_clean_row_nan_and_inf_in_vector_and_tail_lanes() {
        for &(x, y) in &[(2_usize, 3_usize), (7, 3)] {
            for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut solver = LatticeBoltzmannD2Q9::new(9, 6, 0.8);
                let idx = solver.state.cell_index(x, y);
                let mut pop = D2Q9::equilibrium(1.0, 0.0, 0.0);
                pop[0] = bad_val;
                solver.state.set_f(idx, pop);
                solver.step();
                assert!(!solver.state.is_finite);
                assert!(solver.state.last_drag_force.is_nan());
                assert!(solver.state.last_lift_force.is_nan());
            }
        }
    }

    #[test]
    fn test_d2q9_mixed_clean_and_obstacle_adjacent_rows_parity() {
        let (width, height) = (11, 9);
        let mut bgk = LatticeBoltzmannD2Q9::new(width, height, 0.7);
        let mut custom =
            LatticeBoltzmannD2Q9::new_with_model(width, height, ReferenceBgk { tau: 0.7 });
        bgk.set_obstacle(5, 4, true);
        custom.set_obstacle(5, 4, true);
        bgk.set_inlet(0, 1, 1, height - 2, 0.07, 0.01);
        custom.set_inlet(0, 1, 1, height - 2, 0.07, 0.01);

        let ((), metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
            for _ in 0..6 {
                bgk.step();
            }
        });
        assert_eq!(metrics.heap_allocations, 0);
        for _ in 0..6 {
            custom.step();
        }
        assert!(bgk.state.is_finite);
        assert!((bgk.state.last_drag_force - custom.state.last_drag_force).abs() < 1e-12);
        assert!((bgk.state.last_lift_force - custom.state.last_lift_force).abs() < 1e-12);
        for i in 0..width * height {
            assert!((bgk.state.rho[i] - custom.state.rho[i]).abs() < 1e-12);
            assert!((bgk.state.ux[i] - custom.state.ux[i]).abs() < 1e-12);
            assert!((bgk.state.uy[i] - custom.state.uy[i]).abs() < 1e-12);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod proptest_suite {
    use crate::physics::fluid_dynamics::lattice_boltzmann::model::*;
    use proptest::prelude::*;
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

    #[verified_engine::verified]
    fn total_fluid_mass(s: &LatticeBoltzmannD2Q9<BgkCollision>) -> f64 {
        let mut sum = 0.0;
        for (idx, &obs) in s.state.obstacles.iter().enumerate() {
            if !obs {
                for k in 0..9 {
                    sum += s.state.f[s.state.f_index(k, idx)];
                }
            }
        }
        sum
    }

    #[test]
    #[verified_engine::verified]
    fn proptest_lbm_bgk_and_streaming_mass_momentum_conservation() {
        let mut runner = TestRunner::new_with_rng(
            Config::with_cases(48),
            TestRng::deterministic_rng(RngAlgorithm::ChaCha),
        );
        let strategy = (
            0.6f64..1.6f64,
            0.7f64..1.4f64,
            -0.08f64..0.08f64,
            -0.08f64..0.08f64,
        );
        runner
            .run(&strategy, |(tau, rho0, ux0, uy0)| {
                let (cx, cy) = (D2Q9::directions_x(), D2Q9::directions_y());
                let mut f = D2Q9::equilibrium(rho0, ux0, uy0);
                let bgk = BgkCollision { tau };
                <BgkCollision as CollisionModel<9, D2Q9>>::apply(&bgk, &mut f, rho0, ux0, uy0);
                let m: f64 = f.iter().sum();
                let jx: f64 = f.iter().enumerate().map(|(k, &v)| v * cx[k] as f64).sum();
                let jy: f64 = f.iter().enumerate().map(|(k, &v)| v * cy[k] as f64).sum();
                prop_assert!((m - rho0).abs() < 1e-12);
                prop_assert!((jx - rho0 * ux0).abs() < 1e-12);
                prop_assert!((jy - rho0 * uy0).abs() < 1e-12);

                let mut lbm = LatticeBoltzmannD2Q9::new(8, 6, tau);
                lbm.set_obstacle(3, 2, true);
                let idx = lbm.state.cell_index(2, 2);
                lbm.state.set_f(idx, D2Q9::equilibrium(rho0, ux0, uy0));
                let initial_mass = total_fluid_mass(&lbm);
                for _ in 0..8 {
                    lbm.step();
                }
                prop_assert!((total_fluid_mass(&lbm) - initial_mass).abs() < 1e-11);
                Ok(())
            })
            .unwrap();
    }
}
