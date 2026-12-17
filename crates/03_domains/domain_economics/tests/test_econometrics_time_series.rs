//! Acceptance tests for econometrics (OLS/HC3/HAC, 2SLS, GMM, DiD, ZIP)
//! and time series (VAR, SVAR Cholesky IRF, FEVD, ARCH, GARCH(1,1)).

use domain_economics::economics::econometrics::{
    CovarianceType, fit_2sls, fit_gmm, fit_ols, fit_ols_with_workspace, fit_twfe_did,
    fit_zip_count_mle,
};
use domain_economics::economics::time_series::{
    fevd, fit_arch, fit_garch11, fit_var, svar_cholesky_irf,
};
use engine_linalg::OwnedByteArena;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};

struct TestRng(u64);

impl TestRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-12);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }
    fn poisson(&mut self, lambda: f64) -> u32 {
        let l = (-lambda).exp();
        let mut k = 0_u32;
        let mut p = 1.0;
        loop {
            k += 1;
            p *= self.uniform();
            if p <= l {
                return k - 1;
            }
        }
    }
}

#[test]
fn test_2sls_eliminates_simultaneous_equations_endogeneity_bias() {
    let mut rng = TestRng::new(42);
    let n = 4000;
    let mut x = DMatrix::zeros(n, 2);
    let mut z = DMatrix::zeros(n, 2);
    let mut y = DVector::zeros(n);

    // Structural equation: y = 1.0 + 2.0 * x_endog + eps
    // First stage: x_endog = 0.8 * z_inst + 0.9 * eps + 0.4 * v (strong endogeneity!)
    for i in 0..n {
        let z_val = rng.normal();
        let eps = rng.normal();
        let v = rng.normal();
        let x_endog = 0.8 * z_val + 0.9 * eps + 0.4 * v;
        x[(i, 0)] = 1.0;
        x[(i, 1)] = x_endog;
        z[(i, 0)] = 1.0;
        z[(i, 1)] = z_val;
        y[i] = 1.0 + 2.0 * x_endog + eps;
    }

    let ols = fit_ols(&x, &y, CovarianceType::Hc3).expect("ols");
    let iv = fit_2sls(&x, &z, &y, CovarianceType::Hc3).expect("2sls");

    assert!(
        (ols.coefficients[1] - 2.0).abs() > 0.30,
        "OLS should exhibit endogeneity bias: {}",
        ols.coefficients[1]
    );
    assert!(
        (iv.coefficients[1] - 2.0).abs() < 0.08,
        "2SLS should recover true slope 2.0, got {}",
        iv.coefficients[1]
    );
}

#[test]
fn test_hc3_and_newey_west_hac_nominal_size_under_ar1_heteroskedasticity() {
    let mut rng = TestRng::new(1337);
    let n = 180;
    let reps = 250;
    let mut rej_hc3 = 0usize;
    let mut rej_hac = 0usize;
    let mut rej_classical = 0usize;

    for _ in 0..reps {
        let mut x = DMatrix::zeros(n, 2);
        let mut y = DVector::zeros(n);
        let mut x_prev = 0.0;
        let mut e_prev = 0.0;
        for t in 0..n {
            let xt = 0.6 * x_prev + rng.normal();
            let sigma = (0.5 + 1.5 * xt.abs()).min(4.0);
            let et = 0.6 * e_prev + sigma * rng.normal();
            x_prev = xt;
            e_prev = et;
            x[(t, 0)] = 1.0;
            x[(t, 1)] = xt;
            y[t] = 1.0 + et; // True slope = 0.0
        }
        let res_cls = fit_ols(&x, &y, CovarianceType::Classical).expect("classical");
        let res_hc3 = fit_ols(&x, &y, CovarianceType::Hc3).expect("hc3");
        let res_hac = fit_ols(&x, &y, CovarianceType::NeweyWest { max_lag: 4 }).expect("hac");
        if res_cls.p_values[1] < 0.05 {
            rej_classical += 1;
        }
        if res_hc3.p_values[1] < 0.05 {
            rej_hc3 += 1;
        }
        if res_hac.p_values[1] < 0.05 {
            rej_hac += 1;
        }
    }

    let rate_cls = (rej_classical as f64) / (reps as f64);
    let rate_hc3 = (rej_hc3 as f64) / (reps as f64);
    let rate_hac = (rej_hac as f64) / (reps as f64);
    assert!(
        rate_hac < rate_cls,
        "HAC ({rate_hac}) should beat classical ({rate_cls}) under AR(1) heteroskedasticity"
    );
    assert!(
        (0.02..=0.11).contains(&rate_hac),
        "HAC rejection rate should be near nominal 5%, got {rate_hac}"
    );
    assert!(
        rate_hc3 < rate_cls,
        "HC3 ({rate_hc3}) should reduce over-rejection vs classical ({rate_cls})"
    );
}

#[test]
fn test_gmm_hansen_j_did_twfe_and_ols_workspace() {
    let mut rng = TestRng::new(99);
    let n = 1200;
    let mut x = DMatrix::zeros(n, 2);
    let mut z = DMatrix::zeros(n, 3);
    let mut y = DVector::zeros(n);
    for i in 0..n {
        let z1 = rng.normal();
        let z2 = rng.normal();
        let eps = rng.normal();
        let x1 = 0.7 * z1 + 0.5 * z2 + 0.6 * eps + 0.3 * rng.normal();
        x[(i, 0)] = 1.0;
        x[(i, 1)] = x1;
        z[(i, 0)] = 1.0;
        z[(i, 1)] = z1;
        z[(i, 2)] = z2;
        y[i] = 0.5 + 1.5 * x1 + eps;
    }

    let gmm = fit_gmm(&x, &z, &y).expect("gmm");
    assert!((gmm.coefficients[1] - 1.5).abs() < 0.08);
    assert_eq!(gmm.j_df, 1);
    assert!(gmm.j_p_value > 0.05, "valid instruments should pass J-test");

    let mut ws = OwnedByteArena::with_capacity(256 * 1024);
    let ols_ws = fit_ols_with_workspace(&x, &y, CovarianceType::Hc1, &mut ws).expect("ols ws");
    let ols_ref = fit_ols(&x, &y, CovarianceType::Hc1).expect("ols ref");
    assert!((ols_ws.coefficients - ols_ref.coefficients).norm() < 1e-12);

    // TWFE DiD synthetic panel: 10 units x 4 periods, treatment effect = 3.25.
    let mut treated = Vec::new();
    let mut y_did = Vec::new();
    for u in 0..10 {
        for t in 0..4 {
            let d = if u >= 5 && t >= 2 { 1.0 } else { 0.0 };
            treated.push(d);
            y_did.push(1.0 + 0.4 * (u as f64) + 0.7 * (t as f64) + 3.25 * d);
        }
    }
    let did = fit_twfe_did(10, 4, &y_did, &treated, None, CovarianceType::Hc1).expect("did");
    assert!((did.treatment_effect - 3.25).abs() < 1e-8);
}

#[test]
fn test_zip_count_inference_recovers_parameters() {
    let mut rng = TestRng::new(777);
    let n = 6000;
    let mut x = DMatrix::zeros(n, 2);
    let mut z = DMatrix::zeros(n, 2);
    let mut y = Vec::with_capacity(n);

    for i in 0..n {
        let xi = rng.normal().clamp(-2.0, 2.0);
        let zi = rng.normal().clamp(-2.0, 2.0);
        x[(i, 0)] = 1.0;
        x[(i, 1)] = xi;
        z[(i, 0)] = 1.0;
        z[(i, 1)] = zi;
        let eta_z = -0.8 + 0.5 * zi;
        let pi = 1.0 / (1.0 + (-eta_z).exp());
        let cnt = if rng.uniform() < pi {
            0
        } else {
            let lam = (1.1 + 0.4 * xi).exp();
            rng.poisson(lam)
        };
        y.push(pure_math::pure_math::statistics::zip_regression::Count::new(cnt));
    }

    let zip = fit_zip_count_mle(y, x, z, 200, 1e-7).expect("zip");
    assert!((zip.fit.beta[0] - 1.1).abs() < 0.08);
    assert!((zip.fit.beta[1] - 0.4).abs() < 0.08);
    assert!((zip.fit.alpha[0] + 0.8).abs() < 0.15);
    assert!(zip.beta_z_stats[1].abs() > 10.0);
}

#[test]
fn test_var_svar_fevd_arch_and_garch_11() {
    let mut rng = TestRng::new(2026);
    let t_len = 800;
    let mut data = DMatrix::zeros(t_len, 2);
    for t in 1..t_len {
        let e0 = 0.5 * rng.normal();
        let e1 = 0.3 * e0 + 0.4 * rng.normal();
        data[(t, 0)] = 0.2 + 0.6 * data[(t - 1, 0)] + 0.1 * data[(t - 1, 1)] + e0;
        data[(t, 1)] = -0.1 + 0.2 * data[(t - 1, 0)] + 0.5 * data[(t - 1, 1)] + e1;
    }

    let var = fit_var(&data, 1).expect("var(1)");
    assert!((var.lag_matrices[0][(0, 0)] - 0.6).abs() < 0.08);
    assert!((var.lag_matrices[0][(1, 1)] - 0.5).abs() < 0.08);

    let irfs = svar_cholesky_irf(&var, 8).expect("svar irf");
    assert_eq!(irfs.len(), 9);
    assert!(irfs[0][(0, 1)].abs() < 1e-12);

    let dec = fevd(&var, 8).expect("fevd");
    for h_mat in &dec {
        for i in 0..2 {
            let row_sum = h_mat[(i, 0)] + h_mat[(i, 1)];
            assert!((row_sum - 1.0).abs() < 1e-10);
        }
    }

    let n_g = 2500;
    let mut returns = vec![0.0; n_g];
    let mut h: f64 = 0.05 / (1.0 - 0.92);
    for r in &mut returns {
        let z = rng.normal();
        *r = h.sqrt() * z;
        h = 0.05 + 0.12 * (*r) * (*r) + 0.80 * h;
    }
    let arch = fit_arch(&returns, 2).expect("arch(2)");
    assert!(arch.omega > 0.0);

    let garch = fit_garch11(&returns).expect("garch(1,1)");
    assert!(garch.alpha > 0.02 && garch.beta > 0.5);
    assert!(garch.alpha + garch.beta < 0.999);
}
