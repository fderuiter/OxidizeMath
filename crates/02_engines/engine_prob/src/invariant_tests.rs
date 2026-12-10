// [cite:engine_prob]
//! Mathematical invariant tests for `engine_prob` distributions, conjugate models, MCMC, and OT.

use crate::{
    Bernoulli, Beta, BetaBinomial, Binomial, Categorical, ChiSquared, ContinuousDistribution,
    DirichletMultinomial, DiscreteDistribution, Exponential, Gamma, GammaPoisson, Geometric, Gev,
    Gpd, LogNormal, NegativeBinomial, Normal, NormalInverseGamma, NormalNormal, Poisson, Quantile,
    SeededSampler, SinkhornConfig, StudentT, Uniform, Weibull, Zip, sinkhorn_ot_into,
    sinkhorn_scratch_len, wasserstein_1d_sorted,
};
use math_rng::OxidizeRng;

#[test]
fn continuous_distribution_invariants() {
    let mut rng = OxidizeRng::new(42);
    let n = Normal::standard();
    assert!((n.mean().unwrap() - 0.0).abs() < 1e-12);
    assert!((n.variance().unwrap() - 1.0).abs() < 1e-12);
    assert!((n.std_dev().unwrap() - 1.0).abs() < 1e-12);
    assert!((n.cdf(0.0) - 0.5).abs() < 1e-12);
    assert!((n.sf(0.0) - 0.5).abs() < 1e-12);
    assert!((n.cdf(1.5) + n.sf(1.5) - 1.0).abs() < 1e-12);
    assert!((n.cdf(n.quantile(0.9).unwrap()) - 0.9).abs() < 1e-9);
    assert!(n.pdf(0.0) > 0.39 && n.pdf(0.0) < 0.40);
    assert!(n.sample_with_rng(&mut rng).is_finite());

    let u = Uniform::new(2.0, 6.0).unwrap();
    assert!((u.mean().unwrap() - 4.0).abs() < 1e-12);
    assert!((u.variance().unwrap() - 16.0 / 12.0).abs() < 1e-12);
    assert!((u.cdf(4.0) - 0.5).abs() < 1e-12);
    assert!((u.quantile(0.25).unwrap() - 3.0).abs() < 1e-12);
    assert!((u.pdf(3.0) - 0.25).abs() < 1e-12);
    assert_eq!(u.pdf(1.0), 0.0);

    let e = Exponential::new(2.0).unwrap();
    assert!((e.mean().unwrap() - 0.5).abs() < 1e-12);
    assert!((e.variance().unwrap() - 0.25).abs() < 1e-12);
    assert!((e.cdf(0.0) - 0.0).abs() < 1e-12);
    assert!((e.cdf(e.quantile(0.75).unwrap()) - 0.75).abs() < 1e-10);
    assert!(e.sample_with_rng(&mut rng) >= 0.0);
}

#[test]
fn gamma_and_beta_invariants() {
    let mut rng = OxidizeRng::new(43);
    let g = Gamma::new(3.0, 2.0).unwrap();
    assert!((g.mean().unwrap() - 1.5).abs() < 1e-12);
    assert!((g.variance().unwrap() - 0.75).abs() < 1e-12);
    assert!(g.cdf(1.5) > 0.0 && g.cdf(1.5) < 1.0);
    assert!(g.sample_with_rng(&mut rng) > 0.0);

    let b = Beta::new(2.0, 5.0).unwrap();
    assert!((b.mean().unwrap() - 2.0 / 7.0).abs() < 1e-12);
    assert!(b.variance().unwrap() > 0.0);
    assert!((b.cdf(0.0) - 0.0).abs() < 1e-12);
    assert!((b.cdf(1.0) - 1.0).abs() < 1e-12);
    assert!((b.cdf(b.quantile(0.6).unwrap()) - 0.6).abs() < 1e-8);
}

#[test]
fn heavy_tail_and_evt_invariants() {
    let mut rng = OxidizeRng::new(99);
    let t = StudentT::new(5.0).unwrap();
    assert!((t.mean().unwrap() - 0.0).abs() < 1e-12);
    assert!((t.variance().unwrap() - 5.0 / 3.0).abs() < 1e-12);
    assert!((t.cdf(0.0) - 0.5).abs() < 1e-12);
    assert!((t.cdf(t.quantile(0.8).unwrap()) - 0.8).abs() < 1e-8);
    assert!(t.sample_with_rng(&mut rng).is_finite());

    let chi = ChiSquared::new(4.0).unwrap();
    assert!((chi.mean().unwrap() - 4.0).abs() < 1e-12);
    assert!((chi.variance().unwrap() - 8.0).abs() < 1e-12);
    assert!(chi.cdf(4.0) > 0.5 && chi.cdf(4.0) < 0.7);
    assert!(chi.sample_with_rng(&mut rng) >= 0.0);

    let ln = LogNormal::new(0.0, 1.0).unwrap();
    assert!(ln.mean().unwrap() > 1.6);
    assert!(ln.variance().unwrap() > 4.0);
    assert!((ln.cdf(1.0) - 0.5).abs() < 1e-12);
    assert!(ln.sample_with_rng(&mut rng) > 0.0);

    let w = Weibull::new(2.0, 3.0).unwrap();
    assert!(w.mean().unwrap() > 2.5);
    assert!(w.variance().unwrap() > 0.0);
    assert!((w.cdf(w.quantile(0.5).unwrap()) - 0.5).abs() < 1e-10);
    assert!(w.sample_with_rng(&mut rng) >= 0.0);

    let gpd = Gpd::new(2.0, 0.1).unwrap();
    assert!(gpd.cdf(1.0) > 0.0 && gpd.cdf(1.0) < 1.0);
    assert!((gpd.cdf(gpd.quantile(0.7).unwrap()) - 0.7).abs() < 1e-10);
    assert!(gpd.sample_with_rng(&mut rng) >= 0.0);

    let gev = Gev::new(0.0, 1.0, 0.0).unwrap();
    assert!(gev.cdf(0.0) > 0.36 && gev.cdf(0.0) < 0.37);
    assert!((gev.cdf(gev.quantile(0.6).unwrap()) - 0.6).abs() < 1e-10);
    assert!(gev.sample_with_rng(&mut rng).is_finite());
}

#[test]
fn discrete_distribution_invariants() {
    let mut rng = OxidizeRng::new(123);
    let bern = Bernoulli::new(0.3).unwrap();
    assert!((bern.pmf(0) - 0.7).abs() < 1e-12);
    assert!((bern.pmf(1) - 0.3).abs() < 1e-12);
    assert_eq!(bern.pmf(2), 0.0);
    assert!((bern.mean().unwrap() - 0.3).abs() < 1e-12);
    assert!((bern.variance().unwrap() - 0.21).abs() < 1e-12);
    assert!(bern.sample_with_rng(&mut rng) <= 1);

    let bin = Binomial::new(10, 0.4).unwrap();
    assert!((bin.mean().unwrap() - 4.0).abs() < 1e-12);
    assert!((bin.variance().unwrap() - 2.4).abs() < 1e-12);
    let sum_pmf: f64 = (0..=10).map(|k| bin.pmf(k)).sum();
    assert!((sum_pmf - 1.0).abs() < 1e-10);
    assert!((bin.cdf(10) - 1.0).abs() < 1e-12);

    let pois = Poisson::new(2.5).unwrap();
    assert!((pois.mean().unwrap() - 2.5).abs() < 1e-12);
    assert!((pois.variance().unwrap() - 2.5).abs() < 1e-12);
    assert!(pois.cdf(2) > 0.5 && pois.cdf(2) < 0.6);
    assert!(pois.log_pmf(2).is_finite());
}

#[test]
fn count_and_categorical_invariants() {
    let mut rng = OxidizeRng::new(124);
    let geom = Geometric::new(0.25).unwrap();
    assert!((geom.mean().unwrap() - 3.0).abs() < 1e-12);
    assert!((geom.variance().unwrap() - 12.0).abs() < 1e-12);
    assert!((geom.pmf(0) - 0.25).abs() < 1e-12);

    let nb = NegativeBinomial::new(4.0, 0.5).unwrap();
    assert!((nb.mean().unwrap() - 4.0).abs() < 1e-12);
    assert!((nb.variance().unwrap() - 8.0).abs() < 1e-12);
    assert!(nb.cdf(4) > 0.5);

    let cat = Categorical::new(&[1.0, 2.0, 7.0]).unwrap();
    assert!((cat.pmf(0) - 0.1).abs() < 1e-12);
    assert!((cat.pmf(1) - 0.2).abs() < 1e-12);
    assert!((cat.pmf(2) - 0.7).abs() < 1e-12);
    assert!((cat.cdf(2) - 1.0).abs() < 1e-12);
    assert!(cat.sample_with_rng(&mut rng) < 3);

    let zip = Zip::new(0.2, 3.0).unwrap();
    assert!(zip.pmf(0) > 0.2);
    assert!((zip.mean().unwrap() - 2.4).abs() < 1e-12);
    assert!(zip.cdf(0) >= 0.2);
}

#[test]
fn conjugate_and_ot_invariants() {
    let bb = BetaBinomial::new(2.0, 3.0).unwrap().update(4, 10).unwrap();
    assert!((bb.posterior_mean() - 6.0 / 15.0).abs() < 1e-12);
    assert!(bb.posterior().unwrap().variance().unwrap() > 0.0);
    assert!(bb.credible_interval(0.95).unwrap().lower < bb.posterior_mean());

    let gp = GammaPoisson::new(2.0, 1.0)
        .unwrap()
        .update(10, 4.0)
        .unwrap();
    assert!((gp.posterior_mean() - 12.0 / 5.0).abs() < 1e-12);
    assert!(gp.posterior().unwrap().variance().unwrap() > 0.0);

    let nn = NormalNormal::new(0.0, 1.0, 1.0)
        .unwrap()
        .update(&[2.0, 4.0])
        .unwrap();
    assert!((nn.posterior_mean() - 2.0).abs() < 1e-12);
    assert!((nn.posterior_var() - 1.0 / 3.0).abs() < 1e-12);

    let nig = NormalInverseGamma::new(0.0, 1.0, 2.0, 1.0)
        .unwrap()
        .update(&[1.0, 2.0, 3.0])
        .unwrap();
    assert!(nig.posterior_mean() > 1.0 && nig.posterior_mean() < 2.0);
    assert!(nig.posterior_predictive().variance.unwrap() > 0.0);

    let dm = DirichletMultinomial::new([1.0, 1.0, 1.0])
        .unwrap()
        .update(&[2, 3, 5])
        .unwrap();
    let post = dm.posterior_mean();
    assert!((post.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((post[2] - 6.0 / 13.0).abs() < 1e-12);

    let w1 = wasserstein_1d_sorted(&[0.0, 1.0], &[1.0, 2.0]).unwrap();
    assert!((w1 - 1.0).abs() < 1e-12);

    let a = [0.4, 0.6];
    let b = [0.5, 0.5];
    let cost = [0.0, 1.0, 1.0, 0.0];
    let mut plan = [0.0; 4];
    let mut scratch = [0.0; 8];
    assert_eq!(sinkhorn_scratch_len(2, 2), 8);
    let res = sinkhorn_ot_into(
        &a,
        &b,
        &cost,
        SinkhornConfig::default(),
        &mut plan,
        &mut scratch,
    )
    .unwrap();
    assert!(res.converged);
    assert!(res.transport_cost > 0.0 && res.transport_cost < 1.0);
    assert!((plan[0] + plan[1] - a[0]).abs() < 1e-5);
    assert!((plan[2] + plan[3] - a[1]).abs() < 1e-5);
    assert!((plan[0] + plan[2] - b[0]).abs() < 1e-5);
    assert!((plan[1] + plan[3] - b[1]).abs() < 1e-5);
}
