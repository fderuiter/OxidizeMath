//! Acceptance tests for Myerson (1981) lower-tail reserve prices, convex-hull ironing,
//! and multi-item VCG Clarke pivot DSIC/IR properties.

use domain_economics::economics::game_theory::mechanism_design::distribution::{
    Beta, ContinuousCDF,
};
use domain_economics::economics::game_theory::mechanism_design::quadrature::{
    AuctionDistEval, AuctionDistributionKind,
};
use domain_economics::economics::game_theory::mechanism_design::{
    BimodalMixture, IronedVirtualValuation, ValuationDistribution, ironed_optimal_reserve,
    optimal_reserve_price,
};
#[cfg(not(target_arch = "wasm32"))]
use domain_economics::economics::game_theory::vcg::solve_vcg_combinatorial;
use domain_economics::economics::game_theory::vcg::solve_vcg_unit_demand;
#[cfg(not(target_arch = "wasm32"))]
use proptest::prelude::*;

fn exact_interior_myerson_root(dist: &Beta) -> f64 {
    let mut lo = 0.05;
    let mut hi = 0.9999;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if dist.virtual_valuation(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn test_beta_4_through_8_exact_interior_myerson_roots() {
    for k in 4..=8 {
        let alpha = f64::from(k);
        let dist = Beta::new(alpha, alpha).expect("valid beta");
        assert_eq!(
            dist.virtual_valuation(0.0),
            f64::NEG_INFINITY,
            "lower tail with f(0)=0, F(0)=0 must return -inf"
        );
        let exact = exact_interior_myerson_root(&dist);
        let r_star = optimal_reserve_price(&dist, 0.0, 1.0);
        assert!(
            (r_star - exact).abs() < 1e-6,
            "Beta({alpha},{alpha}): r_star={r_star}, exact={exact}"
        );

        let eval = AuctionDistEval::try_from_params(
            AuctionDistributionKind::Beta,
            0.0,
            1.0,
            1.0,
            alpha,
            alpha,
        )
        .expect("valid eval");
        let r_eval = eval.optimal_reserve();
        assert!(
            (r_eval - exact).abs() < 1e-6,
            "AuctionDistEval Beta({alpha},{alpha}): r_eval={r_eval}, exact={exact}"
        );
    }
}

#[test]
fn test_bimodal_mixture_convex_hull_ironing_recovers_optimal_revenue() {
    // Two separated Beta peaks where raw virtual valuation J(v) is non-monotone.
    let low = Beta::new(6.0, 20.0).expect("valid beta 1");
    let high = Beta::new(20.0, 6.0).expect("valid beta 2");
    let mix = BimodalMixture::new(0.5, low, high).expect("valid mixture");
    let ironed = IronedVirtualValuation::build(&mix, 0.0, 1.0, 4096);

    // Verify monotonicity of ironed virtual valuation on interior grid.
    let mut prev = ironed.evaluate(&mix, 0.05);
    for i in 1..95 {
        let v = 0.05 + (i as f64) * 0.01;
        let cur = ironed.evaluate(&mix, v);
        assert!(cur + 1e-9 >= prev, "ironed J must be non-decreasing");
        prev = cur;
    }

    let (r_ironed, rev_ironed) = ironed_optimal_reserve(&mix, 0.0, 1.0, 4096);
    assert!((rev_ironed - r_ironed * (1.0 - mix.cdf(r_ironed))).abs() < 1e-12);

    // Direct fine-grid maximization of single-bidder revenue R(p) = p * (1 - F(p)).
    let mut best_rev = 0.0_f64;
    for i in 0..=20_000 {
        let p = (i as f64) / 20_000.0;
        let rev = p * (1.0 - mix.cdf(p));
        if rev > best_rev {
            best_rev = rev;
        }
    }
    assert!(
        (rev_ironed - best_rev).abs() < 1e-6,
        "ironed revenue {rev_ironed} should match optimal single-bidder revenue {best_rev}"
    );
}

#[test]
fn test_vcg_unit_demand_clarke_pivot_example() {
    // 2 bidders, 2 items: bidder 0 values (10, 4), bidder 1 values (8, 5).
    // Optimal assignment: bidder 0 -> item 0 (10), bidder 1 -> item 1 (5), total = 15.
    // Without bidder 0: bidder 1 -> item 0 (8). Payment_0 = 8 - 5 = 3.
    // Without bidder 1: bidder 0 -> item 0 (10). Payment_1 = 10 - 10 = 0.
    let vals = vec![vec![10.0, 4.0], vec![8.0, 5.0]];
    let out = solve_vcg_unit_demand(&vals).expect("vcg unit demand");
    assert!((out.total_welfare - 15.0).abs() < 1e-12);
    assert_eq!(out.allocation[0], 0b01);
    assert_eq!(out.allocation[1], 0b10);
    assert!((out.payments[0] - 3.0).abs() < 1e-12);
    assert!((out.payments[1] - 0.0).abs() < 1e-12);
}

#[cfg(not(target_arch = "wasm32"))]
proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_vcg_combinatorial_dsic_and_ir(
        v0 in prop::collection::vec(0.0_f64..20.0, 7),
        v1 in prop::collection::vec(0.0_f64..20.0, 7),
        v2 in prop::collection::vec(0.0_f64..20.0, 7),
        misreport in prop::collection::vec(0.0_f64..20.0, 7),
    ) {
        let mut b0 = vec![0.0];
        b0.extend(v0);
        let mut b1 = vec![0.0];
        b1.extend(v1);
        let mut b2 = vec![0.0];
        b2.extend(v2);
        let mut b0_mis = vec![0.0];
        b0_mis.extend(misreport);

        let truth = solve_vcg_combinatorial(3, &[b0.clone(), b1.clone(), b2.clone()])
            .expect("truthful vcg");
        // Individual rationality & non-negative payments.
        for i in 0..3 {
            prop_assert!(truth.payments[i] >= -1e-9);
            prop_assert!(truth.utilities[i] >= -1e-9);
        }
        // Dominant-strategy incentive compatibility for bidder 0.
        let deviated = solve_vcg_combinatorial(3, &[b0_mis, b1, b2]).expect("misreported vcg");
        let true_val_after_dev = b0[deviated.allocation[0]];
        let dev_utility = true_val_after_dev - deviated.payments[0];
        prop_assert!(
            dev_utility <= truth.utilities[0] + 1e-8,
            "DSIC violated: dev_u={dev_utility} > truth_u={}",
            truth.utilities[0]
        );
    }

    #[test]
    fn prop_vcg_unit_demand_dsic_and_ir(
        v0 in prop::collection::vec(0.0_f64..20.0, 3),
        v1 in prop::collection::vec(0.0_f64..20.0, 3),
        v2 in prop::collection::vec(0.0_f64..20.0, 3),
        mis0 in prop::collection::vec(0.0_f64..20.0, 3),
    ) {
        let truth = solve_vcg_unit_demand(&[v0.clone(), v1.clone(), v2.clone()]).expect("truth");
        for i in 0..3 {
            prop_assert!(truth.payments[i] >= -1e-9);
            prop_assert!(truth.utilities[i] >= -1e-9);
        }
        let dev = solve_vcg_unit_demand(&[mis0, v1, v2]).expect("dev");
        let mask = dev.allocation[0];
        let true_val = if mask == 0 { 0.0 } else { v0[mask.trailing_zeros() as usize] };
        let dev_u = true_val - dev.payments[0];
        prop_assert!(dev_u <= truth.utilities[0] + 1e-8);
    }
}
