// [cite:engine_prob]
//! Comprehensive accuracy, roundtrip, conjugate, MCMC/ADVI/OT, and `VerifiedAllocator`
//! zero-heap-allocation verification tests for `engine_prob`.

use engine_prob::*;
use math_rng::OxidizeRng;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static TEST_ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

struct StandardGaussianTarget {
    mean: [f64; 2],
    inv_var: [f64; 2],
}

impl LogDensityGrad for StandardGaussianTarget {
    fn log_density_and_grad(&self, q: &[f64], grad_out: &mut [f64]) -> Result<f64, ProbError> {
        let mut lp = 0.0;
        for i in 0..q.len() {
            let d = q[i] - self.mean[i];
            lp -= 0.5 * d * d * self.inv_var[i];
            grad_out[i] = -d * self.inv_var[i];
        }
        Ok(lp)
    }
}

#[test]
fn test_continuous_distributions_moments_and_roundtrips() {
    let n = Normal::new(2.5, 1.5).unwrap();
    assert!((n.mean().unwrap() - 2.5).abs() < 1e-12);
    assert!((n.variance().unwrap() - 2.25).abs() < 1e-12);
    for p in [0.05, 0.25, 0.5, 0.75, 0.95] {
        assert!((n.cdf(n.quantile(p).unwrap()) - p).abs() < 1e-10);
    }

    let t = StudentT::new(5.0).unwrap();
    assert!((t.mean().unwrap() - 0.0).abs() < 1e-12);
    assert!((t.variance().unwrap() - 5.0 / 3.0).abs() < 1e-12);
    assert!((t.cdf(t.quantile(0.9).unwrap()) - 0.9).abs() < 1e-9);

    let chi = ChiSquared::new(4.0).unwrap();
    assert!((chi.mean().unwrap() - 4.0).abs() < 1e-12);
    assert!((chi.variance().unwrap() - 8.0).abs() < 1e-12);
    assert!((chi.cdf(chi.quantile(0.8).unwrap()) - 0.8).abs() < 1e-9);

    let beta = Beta::new(2.0, 5.0).unwrap();
    assert!((beta.mean().unwrap() - 2.0 / 7.0).abs() < 1e-12);
    assert!((beta.cdf(beta.quantile(0.6).unwrap()) - 0.6).abs() < 1e-9);

    let gamma = Gamma::new(3.0, 2.0).unwrap();
    assert!((gamma.mean().unwrap() - 1.5).abs() < 1e-12);
    assert!((gamma.variance().unwrap() - 0.75).abs() < 1e-12);
    assert!((gamma.cdf(gamma.quantile(0.7).unwrap()) - 0.7).abs() < 1e-9);
}

#[test]
fn test_more_continuous_and_evt_distributions() {
    let exp = Exponential::new(2.0).unwrap();
    assert!((exp.mean().unwrap() - 0.5).abs() < 1e-12);
    assert!((exp.cdf(exp.quantile(0.8).unwrap()) - 0.8).abs() < 1e-12);

    let uni = Uniform::new(-2.0, 4.0).unwrap();
    assert!((uni.mean().unwrap() - 1.0).abs() < 1e-12);
    assert!((uni.variance().unwrap() - 3.0).abs() < 1e-12);
    assert!((uni.cdf(uni.quantile(0.3).unwrap()) - 0.3).abs() < 1e-12);

    let ln = LogNormal::new(0.5, 0.4).unwrap();
    assert!((ln.cdf(ln.quantile(0.85).unwrap()) - 0.85).abs() < 1e-10);

    let weib = Weibull::new(2.0, 3.0).unwrap();
    assert!((weib.cdf(weib.quantile(0.65).unwrap()) - 0.65).abs() < 1e-12);

    let gpd = Gpd::new(8.0, 0.4).unwrap();
    assert!((gpd.cdf(gpd.quantile(0.9).unwrap()) - 0.9).abs() < 1e-12);
    assert!((gpd.pot_var(10.0, 0.2, 0.995).unwrap() - 77.47).abs() < 0.10);

    let gev = Gev::new(1.0, 2.0, 0.15).unwrap();
    assert!((gev.cdf(gev.quantile(0.95).unwrap()) - 0.95).abs() < 1e-12);
}

#[test]
fn test_discrete_distributions_moments_and_quantiles() {
    let bern = Bernoulli::new(0.3).unwrap();
    assert!((bern.mean().unwrap() - 0.3).abs() < 1e-12);
    assert!((bern.variance().unwrap() - 0.21).abs() < 1e-12);

    let bin = Binomial::new(10, 0.4).unwrap();
    assert!((bin.mean().unwrap() - 4.0).abs() < 1e-12);
    assert!((bin.variance().unwrap() - 2.4).abs() < 1e-12);
    let q = bin.quantile(0.5).unwrap();
    assert!(bin.cdf(q) >= 0.5 && (q == 0 || bin.cdf(q - 1) < 0.5));

    let pois = Poisson::new(4.5).unwrap();
    assert!((pois.mean().unwrap() - 4.5).abs() < 1e-12);
    let qp = pois.quantile(0.75).unwrap();
    assert!(pois.cdf(qp) >= 0.75 && (qp == 0 || pois.cdf(qp - 1) < 0.75));

    let geom = Geometric::new(0.25).unwrap();
    assert!((geom.mean().unwrap() - 3.0).abs() < 1e-12);
    assert!((geom.variance().unwrap() - 12.0).abs() < 1e-12);

    let nb = NegativeBinomial::new(4.0, 0.5).unwrap();
    assert!((nb.mean().unwrap() - 4.0).abs() < 1e-12);
    assert!((nb.variance().unwrap() - 8.0).abs() < 1e-12);

    let weights = [1.0, 2.0, 1.0];
    let cat = Categorical::new(&weights).unwrap();
    assert!((cat.mean().unwrap() - 1.0).abs() < 1e-12);
    assert!((cat.variance().unwrap() - 0.5).abs() < 1e-12);

    let zip = Zip::new(0.2, 3.0).unwrap();
    assert!((zip.mean().unwrap() - 2.4).abs() < 1e-12);
    assert!(zip.variance().unwrap() > zip.mean().unwrap());
}

#[test]
fn test_conjugate_bayesian_models() {
    let bb_prior = BetaBinomial::new(1.0, 1.0).unwrap();
    let bb_post = bb_prior.update(8, 10).unwrap();
    let ci = bb_post.credible_interval(0.95).unwrap();
    assert!(ci.lower < bb_post.posterior_mean() && bb_post.posterior_mean() < ci.upper);
    assert!(
        bb_prior
            .log_bayes_factor_vs_point(0.5, 8, 10)
            .unwrap()
            .is_finite()
    );

    let gp_prior = GammaPoisson::new(2.0, 1.0).unwrap();
    let gp_post = gp_prior.update(15, 3.0).unwrap();
    assert!((gp_post.posterior_mean() - 17.0 / 4.0).abs() < 1e-12);
    assert!(gp_post.posterior_predictive().variance.unwrap() > gp_post.posterior_mean());

    let nn_prior = NormalNormal::new(0.0, 4.0, 1.0).unwrap();
    let data = [2.0, 2.2, 1.8, 2.1, 1.9];
    let nn_post = nn_prior.update(&data).unwrap();
    assert!((nn_post.posterior_mean() - 2.0 * (5.0 / 5.25)).abs() < 1e-10);

    let nig_prior = NormalInverseGamma::new(0.0, 1.0, 2.0, 1.0).unwrap();
    let nig_post = nig_prior.update(&data).unwrap();
    let nig_ci = nig_post.mean_credible_interval(0.95).unwrap();
    assert!(nig_ci.lower < nig_post.posterior_mean() && nig_post.posterior_mean() < nig_ci.upper);

    let dm_prior = DirichletMultinomial::new([1.0, 1.0, 1.0]).unwrap();
    let dm_post = dm_prior.update(&[10, 5, 5]).unwrap();
    let mean = dm_post.posterior_mean();
    assert!((mean[0] - 11.0 / 23.0).abs() < 1e-12);
    assert!(dm_prior.log_marginal_likelihood(&[10, 5, 5]).is_finite());
}

fn run_verified_mcmc_samplers(
    target: &StandardGaussianTarget,
    mh_out: &mut [f64],
    mh_scratch: &mut [f64],
    hmc_out: &mut [f64],
    hmc_scratch: &mut [f64],
    nuts_out: &mut [f64],
    nuts_scratch: &mut [f64],
) {
    let mut rng = OxidizeRng::new(77);
    let n = Normal::new(1.0, 2.0).unwrap();
    let _ = n.log_pdf(1.5) + n.cdf(1.5) + n.sample_with_rng(&mut rng);

    let mh = RandomWalkMh::new(MhConfig {
        step_size: 0.6,
        burn_in: 100,
        thin: 1,
        seed: 101,
    })
    .unwrap();
    let mh_rep = mh
        .sample_into(
            |q| -0.5 * ((q[0] - 1.5).powi(2) + 4.0 * (q[1] + 0.5).powi(2)),
            &[0.0, 0.0],
            200,
            mh_out,
            mh_scratch,
        )
        .unwrap();
    assert_eq!(mh_rep.samples_recorded, 200);

    let hmc_cfg = HmcConfig {
        step_size: 0.2,
        leapfrog_steps: 6,
        burn_in: 50,
        seed: 202,
    };
    let hmc_rep = hmc_sample_into(target, hmc_cfg, &[0.0, 0.0], 200, hmc_out, hmc_scratch).unwrap();
    assert!(hmc_rep.acceptance_rate > 0.5);

    let nuts_cfg = NutsConfig {
        step_size: 0.2,
        max_tree_depth: 4,
        max_delta_energy: 1000.0,
        burn_in: 30,
        seed: 303,
    };
    let nuts_rep =
        nuts_sample_into(target, nuts_cfg, &[0.0, 0.0], 100, nuts_out, nuts_scratch).unwrap();
    assert_eq!(nuts_rep.samples_recorded, 100);
}

#[test]
fn test_zero_allocation_mcmc_and_diagnostics() {
    let target = StandardGaussianTarget {
        mean: [1.5, -0.5],
        inv_var: [1.0, 4.0],
    };
    let mut mh_out = [0.0_f64; 400];
    let mut mh_scratch = [0.0_f64; 4];
    let mut hmc_out = [0.0_f64; 400];
    let mut hmc_scratch = [0.0_f64; 10];
    let mut nuts_out = [0.0_f64; 200];
    let mut nuts_scratch = [0.0_f64; nuts_scratch_len(2)];

    VerifiedEngine::run_verified(|| {
        run_verified_mcmc_samplers(
            &target,
            &mut mh_out,
            &mut mh_scratch,
            &mut hmc_out,
            &mut hmc_scratch,
            &mut nuts_out,
            &mut nuts_scratch,
        );
    });

    let mut c0 = [0.0_f64; 100];
    let mut c1 = [0.0_f64; 100];
    for i in 0..100 {
        c0[i] = hmc_out[2 * i];
        c1[i] = hmc_out[2 * (100 + i)];
    }
    let diag = summarize_chains(&[&c0, &c1]).unwrap();
    assert!(diag.split_r_hat < 1.25 && diag.ess > 10.0);
}

#[test]
fn test_zero_allocation_advi_and_ot() {
    let target = StandardGaussianTarget {
        mean: [1.5, -0.5],
        inv_var: [1.0, 4.0],
    };
    let mut advi_mu = [0.0_f64; 2];
    let mut advi_log_std = [0.0_f64; 2];
    let mut advi_scratch = [0.0_f64; 14];
    let mut ot_plan = [0.0_f64; 4];
    let mut ot_scratch = [0.0_f64; 8];
    let mut w_a = [3.0_f64, 1.0, 2.0];
    let mut w_b = [4.0_f64, 2.0, 3.0];

    VerifiedEngine::run_verified(|| {
        let advi_cfg = AdviConfig {
            learning_rate: 0.05,
            iterations: 300,
            mc_samples: 4,
            seed: 404,
        };
        let advi_rep = mean_field_advi_into(
            &target,
            advi_cfg,
            &mut advi_mu,
            &mut advi_log_std,
            &mut advi_scratch,
        )
        .unwrap();
        assert!(advi_rep.final_elbo.is_finite());

        let ot_res = sinkhorn_ot_into(
            &[0.5, 0.5],
            &[0.5, 0.5],
            &[0.0, 2.0, 2.0, 0.0],
            SinkhornConfig::default(),
            &mut ot_plan,
            &mut ot_scratch,
        )
        .unwrap();
        assert!(ot_res.converged && ot_res.transport_cost < 0.05);

        let w1 =
            wasserstein_1d_into(&[1.0, 2.0, 3.0], &[2.0, 3.0, 4.0], &mut w_a, &mut w_b).unwrap();
        assert!((w1 - 1.0).abs() < 1e-12);
    });

    assert!((advi_mu[0] - 1.5).abs() < 0.35);
    assert!((advi_mu[1] + 0.5).abs() < 0.35);
}

#[cfg(feature = "symbolic")]
#[test]
fn test_symbolic_wengert_tape_hmc_gradient() {
    let cap = engine_symbolic::TapeCapacity {
        vars: 32,
        ops: 32,
        meta_indices: 16,
        meta_scalars: 16,
    };
    let mut arena_bytes = [0_u8; 4096];
    let target = TapeLogDensity::new(&mut arena_bytes, cap, |tape, vars| {
        // -0.5 * (x - 2.0)^2
        let two = tape.push_input(2.0)?;
        let half = tape.push_input(-0.5)?;
        let diff = tape.sub(vars[0], two)?;
        let sq = tape.mul(diff, diff)?;
        tape.mul(half, sq)
    });
    let mut grad = [0.0_f64; 1];
    let lp = target.log_density_and_grad(&[5.0], &mut grad).unwrap();
    assert!((lp + 4.5).abs() < 1e-12);
    assert!((grad[0] + 3.0).abs() < 1e-12);
}

struct StandardNormal1D;

impl LogDensityGrad for StandardNormal1D {
    fn log_density_and_grad(&self, q: &[f64], grad_out: &mut [f64]) -> Result<f64, ProbError> {
        grad_out[0] = -q[0];
        Ok(-0.5 * q[0] * q[0])
    }
}

fn sample_mean_var(xs: &[f64], stride: usize, offset: usize) -> (f64, f64) {
    let n = xs.len() / stride;
    let mut sum = 0.0;
    for chunk in xs.chunks_exact(stride) {
        sum += chunk[offset];
    }
    let mean = sum / (n as f64);
    let mut ss = 0.0;
    for chunk in xs.chunks_exact(stride) {
        let d = chunk[offset] - mean;
        ss += d * d;
    }
    (mean, ss / ((n - 1) as f64))
}

#[test]
fn test_nuts_detailed_balance_1d_gaussian_and_validation() {
    const N: usize = 4000;
    let mut out = [0.0_f64; N];
    let mut scratch = [0.0_f64; nuts_scratch_len(1)];
    let cfg = NutsConfig {
        step_size: 0.25,
        max_tree_depth: 6,
        max_delta_energy: 1000.0,
        burn_in: 200,
        seed: 1234,
    };
    let (rep, _) = VerifiedEngine::run_verified(|| {
        let r =
            nuts_sample_into(&StandardNormal1D, cfg, &[0.0], N, &mut out, &mut scratch).unwrap();
        let bad = NutsConfig {
            max_delta_energy: 0.0,
            ..cfg
        };
        assert!(matches!(
            nuts_sample_into(&StandardNormal1D, bad, &[0.0], 4, &mut out, &mut scratch),
            Err(ProbError::InvalidParameter {
                name: "max_delta_energy",
                ..
            })
        ));
        assert!(matches!(
            nuts_sample_into(
                &StandardNormal1D,
                cfg,
                &[0.0],
                4,
                &mut out,
                &mut scratch[..10]
            ),
            Err(ProbError::InsufficientScratch { .. })
        ));
        r
    });
    assert_eq!(rep.divergences, 0);
    let (m1, v1) = sample_mean_var(&out, 1, 0);
    assert!(m1.abs() < 0.12, "1D NUTS mean drifted: {m1}");
    assert!((0.85..=1.18).contains(&v1), "1D NUTS variance biased: {v1}");
}

#[test]
fn test_nuts_detailed_balance_2d_anisotropic_gaussian() {
    const N: usize = 4000;
    let target = StandardGaussianTarget {
        mean: [1.5, -0.5],
        inv_var: [1.0, 4.0],
    };
    let mut out = [0.0_f64; 2 * N];
    let mut scratch = [0.0_f64; nuts_scratch_len(2)];
    let cfg = NutsConfig {
        step_size: 0.15,
        max_tree_depth: 6,
        max_delta_energy: 1000.0,
        burn_in: 200,
        seed: 5678,
    };
    let (rep, _) = VerifiedEngine::run_verified(|| {
        nuts_sample_into(&target, cfg, &[0.0, 0.0], N, &mut out, &mut scratch).unwrap()
    });
    assert_eq!(rep.divergences, 0);
    let (m0, v0) = sample_mean_var(&out, 2, 0);
    let (m1, v1) = sample_mean_var(&out, 2, 1);
    assert!((m0 - 1.5).abs() < 0.12, "2D dim0 mean: {m0}");
    assert!((m1 + 0.5).abs() < 0.08, "2D dim1 mean: {m1}");
    assert!((0.85..=1.18).contains(&v0), "2D dim0 var: {v0}");
    assert!((0.20..=0.31).contains(&v1), "2D dim1 var: {v1}");
}

#[test]
fn test_vehtari_diagnostics_edge_cases_and_unmixed_modes() {
    let stuck_a = [-10.0_f64; 20];
    let stuck_b = [10.0_f64; 20];
    let small_a = [-1e-12, -0.9e-12, -1.1e-12, -1.0e-12, -0.95e-12, -1.05e-12];
    let small_b = [1e-12, 0.9e-12, 1.1e-12, 1.0e-12, 0.95e-12, 1.05e-12];
    let with_nan = [0.0, 1.0, f64::NAN, 2.0, 3.0, 4.0];
    let with_inf = [0.0, 1.0, f64::INFINITY, 2.0, 3.0, 4.0];
    let short4 = [0.0, 0.0, 1.0, 1.0];
    let short5 = [0.0, 0.0, 1.0, 1.0, 1.0];

    let mut mode_a = [0.0_f64; 200];
    let mut mode_b = [0.0_f64; 200];
    for i in 0..200 {
        let jitter = if i % 2 == 0 { 0.5 } else { -0.5 };
        mode_a[i] = -10.0 + jitter;
        mode_b[i] = 10.0 + jitter;
    }

    VerifiedEngine::run_verified(|| {
        assert_eq!(split_r_hat(&[&stuck_a, &stuck_b]).unwrap(), f64::INFINITY);
        assert!(matches!(
            split_r_hat(&[&stuck_a, &stuck_a]),
            Err(ProbError::NumericalInstability { .. })
        ));
        let r_small = split_r_hat(&[&small_a, &small_b]).unwrap();
        assert!(
            r_small.is_finite() && r_small > 5.0,
            "small-scale Rhat: {r_small}"
        );
        assert!(matches!(
            split_r_hat(&[&with_nan, &small_a]),
            Err(ProbError::NumericalInstability { .. })
        ));
        assert!(matches!(
            split_r_hat(&[&with_inf, &small_a]),
            Err(ProbError::NumericalInstability { .. })
        ));

        let ess4 = effective_sample_size(&short4).unwrap();
        assert!(
            ess4 < 3.5,
            "n=4 ESS should reflect lag-1 correlation: {ess4}"
        );
        let ess5 = effective_sample_size(&short5).unwrap();
        assert!(
            ess5 < 4.5,
            "n=5 ESS should reflect lag-1 correlation: {ess5}"
        );
        assert!(matches!(
            effective_sample_size(&stuck_a),
            Err(ProbError::NumericalInstability { .. })
        ));
        assert!(matches!(
            effective_sample_size(&with_nan),
            Err(ProbError::NumericalInstability { .. })
        ));

        let unmixed = summarize_chains(&[&mode_a, &mode_b]).unwrap();
        assert!(unmixed.split_r_hat > 5.0 && unmixed.ess < 10.0);
        let stuck_diag = summarize_chains(&[&stuck_a, &stuck_b]).unwrap();
        assert_eq!(stuck_diag.split_r_hat, f64::INFINITY);
        assert!(stuck_diag.ess < 5.0);
    });
}

#[test]
fn test_tail_quantiles_and_evt_weibull_variance_stability() {
    VerifiedEngine::run_verified(|| {
        let pois = Poisson::new(100.0).unwrap();
        let q = pois.quantile(1e-20).unwrap();
        assert!(q > 0 && pois.cdf(q) >= 1e-20 && pois.cdf(q - 1) < 1e-20);

        let gev = Gev::new(0.0, 1.0, 1.5e-8).unwrap();
        let gv = gev.variance().unwrap();
        assert!(gv > 1.64 && gv < 1.65 && gev.std_dev().unwrap().is_finite());
        let g_lo = Gev::new(0.0, 1.0, 9.99e-5).unwrap().variance().unwrap();
        let g_hi = Gev::new(0.0, 1.0, 1.01e-4).unwrap().variance().unwrap();
        assert!((g_hi - g_lo).abs() < 1e-4);

        let weib = Weibull::new(2.5e8, 1.0).unwrap();
        let wv = weib.variance().unwrap();
        let expected = (core::f64::consts::PI * core::f64::consts::PI / 6.0) / (2.5e8_f64).powi(2);
        assert!(wv > 0.0 && (wv - expected).abs() / expected < 1e-6);
        assert!(weib.std_dev().unwrap().is_finite());
    });
}
