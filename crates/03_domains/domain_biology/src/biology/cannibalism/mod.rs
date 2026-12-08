//! Age-structured McKendrick-von Foerster PDE, Diekmann mortality kernels,
//! van den Bosch juvenile-adult delay dynamics, and 2D ODE cannibalism models.

pub mod death_rate;
pub mod juvenile_adult_dynamics;
pub mod mckendrick_von_foerster;
pub mod two_dimensional_ode;

pub use death_rate::*;
pub use juvenile_adult_dynamics::*;
pub use mckendrick_von_foerster::*;
pub use two_dimensional_ode::*;

use pure_math::theory_verification;

theory_verification!(
    module = "cannibalism",
    constants = {
        BETA_N = 1.0;
        BETA_C = 0.5;
        K_N = 0.1;
        PHI = 0.05;
        MU_N = 0.2;
        MU_C = 0.3;
    },
    test = {
        let eps = math_commons::registry::TOLERANCE_FAST;
        let model = CannibalismModel::new(BETA_N, BETA_C, K_N, PHI, MU_N, MU_C);
        assert!((model.beta_n - BETA_N).abs() <= eps);
        assert!((model.beta_c - BETA_C).abs() <= eps);
        assert!((model.k_n - K_N).abs() <= eps);
        assert!((model.phi_n_c - PHI).abs() <= eps);
        assert!((model.mu_n - MU_N).abs() <= eps);
        assert!((model.mu_c - MU_C).abs() <= eps);

        let kernel = CannibalismKernel::new(0.0, 0.0, 0.0, 2.0, 0.1, 4.0, 0.0, 50.0);
        assert!((kernel.ricker_saturation(0.0) - 1.0).abs() <= eps);
        let mut mvf = McKendrickSolver::new(33, 8.0, kernel);
        mvf.set_initial_density(|a| if (1.0..=3.0).contains(&a) { 10.0 } else { 0.0 });
        let m0 = mvf.total_population();
        mvf.step_upwind_with_boundary(mvf.da(), 0.0);
        assert!((mvf.total_population() - m0).abs() <= eps);

        let mut ja = JuvenileAdultSolver::new(33, 12.0, JuvenileAdultParams::default());
        ja.set_initial_state(12.0, |a| (-0.5 * a).exp() * 8.0);
        ja.step_upwind(0.25);
        assert!(ja.adults().is_finite() && ja.adults() >= 0.0);
        assert!(ja.total_juveniles().is_finite() && ja.total_juveniles() >= 0.0);
    }
);
// [cite:cannibalism]
