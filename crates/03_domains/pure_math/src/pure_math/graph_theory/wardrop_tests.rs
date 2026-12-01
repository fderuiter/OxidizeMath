use super::*;
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_wardrop_frank_wolfe_braess_paradox_and_zero_alloc() {
    let edges = [
        (0, 1, 0.0),
        (1, 3, 1.0),
        (0, 2, 1.0),
        (2, 3, 0.0),
        (1, 2, 0.0),
    ];
    let latencies = [
        AffineLatency::clamped(1.0, 0.0),
        AffineLatency::clamped(0.0, 1.0),
        AffineLatency::clamped(0.0, 1.0),
        AffineLatency::clamped(1.0, 0.0),
        AffineLatency::clamped(0.0, 0.0),
    ];
    let mut scratch = FrankWolfeScratch::new();
    scratch.prepare_topology([3, 1, 0, 2], &edges, &latencies);
    let mut flows = [0.0; 5];
    let mut lats = [0.0; 5];

    let closed = solve_wardrop_in_place(&mut scratch, 0, 3, 1.0, Some(4), &mut flows, &mut lats)
        .expect("closed network solvable");
    assert!((closed.commuter_latency - 1.50).abs() < 1e-6);
    assert!((closed.beckmann_potential - 1.25).abs() < 1e-6);

    let (opened_res, _) = VerifiedEngine::run_verified(|| {
        solve_wardrop_in_place(&mut scratch, 0, 3, 1.0, None, &mut flows, &mut lats)
    });
    let opened = opened_res.expect("opened network solvable");
    assert!((opened.commuter_latency - 2.00).abs() < 1e-6);
    assert!((opened.beckmann_potential - 1.00).abs() < 1e-6);
}

#[test]
#[verified_engine::verified]
fn test_wardrop_zero_demand_arbitrary_source_and_sink_ids() {
    // Node 5 is dense_nodes[0], source=10 is dense_nodes[1], mid=20 is dense_nodes[2], sink=40 is dense_nodes[3].
    // Previously scratch.dist.first() read dense_nodes[0] (INFINITY!) instead of scratch.dist[t_idx].
    let edges = [(10, 20, 2.5), (20, 40, 3.25), (10, 40, 9.0)];
    let latencies = [
        AffineLatency::clamped(1.0, 2.5),
        AffineLatency::clamped(2.0, 3.25),
        AffineLatency::clamped(0.5, 9.0),
    ];
    let mut scratch = FrankWolfeScratch::new();
    scratch.prepare_topology([5, 10, 20, 40], &edges, &latencies);
    let mut flows = [0.0; 3];
    let mut lats = [0.0; 3];

    let (res, _) = VerifiedEngine::run_verified(|| {
        solve_wardrop_in_place(&mut scratch, 10, 40, 0.0, None, &mut flows, &mut lats)
    });
    let summary = res.expect("zero-demand shortest path must succeed");
    assert!(summary.commuter_latency.is_finite());
    assert!((summary.commuter_latency - 5.75).abs() < 1e-12);
    assert_eq!(summary.beckmann_potential, 0.0);
    assert_eq!(flows, [0.0, 0.0, 0.0]);
}

#[test]
#[verified_engine::verified]
fn test_wardrop_small_demand_relative_gap_convergence() {
    // Two identical parallel links l(f) = f; equilibrium splits demand 50/50 even when demand = 1e-8.
    let edges = [(0, 1, 0.0), (0, 1, 0.0)];
    let latencies = [
        AffineLatency::clamped(1.0, 0.0),
        AffineLatency::clamped(1.0, 0.0),
    ];
    let mut scratch = FrankWolfeScratch::new();
    scratch.prepare_topology([0, 1], &edges, &latencies);
    let mut flows = [0.0; 2];
    let mut lats = [0.0; 2];

    let demand = 1e-8;
    let summary = solve_wardrop_in_place(&mut scratch, 0, 1, demand, None, &mut flows, &mut lats)
        .expect("small demand solvable");
    assert!((flows[0] - 0.5 * demand).abs() <= 1e-18);
    assert!((flows[1] - 0.5 * demand).abs() <= 1e-18);
    assert!((summary.commuter_latency - 0.5 * demand).abs() <= 1e-18);
}

#[test]
#[verified_engine::verified]
fn test_wardrop_rejects_invalid_demand_and_undersized_slices() {
    let edges = [(0, 1, 1.0), (1, 2, 1.0)];
    let latencies = [
        AffineLatency::clamped(1.0, 1.0),
        AffineLatency::clamped(1.0, 1.0),
    ];
    let mut scratch = FrankWolfeScratch::new();
    scratch.prepare_topology([0, 1, 2], &edges, &latencies);
    let mut flows = [0.0; 2];
    let mut lats = [0.0; 2];

    assert_eq!(
        solve_wardrop_in_place(&mut scratch, 0, 2, -0.5, None, &mut flows, &mut lats),
        Err(WardropError::InvalidDemand)
    );
    assert_eq!(
        solve_wardrop_in_place(&mut scratch, 0, 2, f64::NAN, None, &mut flows, &mut lats),
        Err(WardropError::InvalidDemand)
    );
    assert_eq!(
        solve_wardrop_in_place(
            &mut scratch,
            0,
            2,
            f64::INFINITY,
            None,
            &mut flows,
            &mut lats
        ),
        Err(WardropError::InvalidDemand)
    );

    let mut short_flows = [0.0; 1];
    assert_eq!(
        solve_wardrop_in_place(&mut scratch, 0, 2, 1.0, None, &mut short_flows, &mut lats),
        Err(WardropError::OutputSliceTooSmall)
    );
    let mut short_lats = [0.0; 1];
    assert_eq!(
        solve_wardrop_in_place(&mut scratch, 0, 2, 1.0, None, &mut flows, &mut short_lats),
        Err(WardropError::OutputSliceTooSmall)
    );
    assert_eq!(
        solve_wardrop_in_place(&mut scratch, 99, 2, 1.0, None, &mut flows, &mut lats),
        Err(WardropError::MissingTerminal)
    );
}
