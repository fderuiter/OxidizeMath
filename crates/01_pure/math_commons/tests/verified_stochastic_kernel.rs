//! Zero-allocation and numerical accuracy verification for `math_commons::stochastic`.
#![cfg(feature = "std")]

use math_commons::math_kernel::types::ByteArena;
use math_commons::stochastic::{
    StochasticWorkspace, calibrate_ou, ctmc_steady_state, dtmc_stationary_distribution,
    solve_ctmc_steady_state_with_workspace, solve_dtmc_stationary_with_workspace,
};
use std::hint::black_box;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

fn deterministic_normal_pair(seed: &mut u64) -> (f64, f64) {
    fn next_u01(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (*state >> 11) | 1;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }
    let u1 = next_u01(seed).max(1e-15);
    let u2 = next_u01(seed);
    let r = (-2.0 * u1.ln()).sqrt();
    let angle = core::f64::consts::TAU * u2;
    (r * angle.cos(), r * angle.sin())
}

fn simulate_exact_ou(
    mu: f64,
    theta: f64,
    sigma: f64,
    x0: f64,
    dt: f64,
    steps: usize,
    seed: u64,
) -> Vec<f64> {
    let mut state = seed;
    let phi = (-theta * dt).exp();
    let step_std = (sigma * sigma * (-libm::expm1(-2.0 * theta * dt)) / (2.0 * theta)).sqrt();
    let mut path = Vec::with_capacity(steps + 1);
    let mut x = x0;
    path.push(x);
    for idx in 0..steps {
        let (z0, z1) = deterministic_normal_pair(&mut state);
        let z = if idx % 2 == 0 { z0 } else { z1 };
        x = mu + phi * (x - mu) + step_std * z;
        path.push(x);
    }
    path
}

#[test]
fn periodic_three_state_dtmc_and_multi_sink_rejection_are_zero_alloc() {
    let periodic = [0.0, 0.5, 0.5, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let multi_absorbing = [
        1.0, 0.0, 0.0, 0.0, //
        0.5, 0.0, 0.5, 0.0, //
        0.0, 0.5, 0.0, 0.5, //
        0.0, 0.0, 0.0, 1.0, //
    ];
    let transient_to_sink = [
        0.2, 0.4, 0.4, //
        0.0, 0.0, 1.0, //
        0.0, 1.0, 0.0, //
    ];

    let mut ws = StochasticWorkspace::new(4, 0);
    let mut stack_buf = [0_u8; 2048];
    let mut stack_arena = ByteArena::new(&mut stack_buf);
    let mut pi3 = [0.0_f64; 3];
    let mut pi4 = [0.0_f64; 4];

    VerifiedEngine::run_verified(|| {
        let ok_periodic = ws.solve_dtmc_stationary(black_box(&periodic), 3, &mut pi3);
        assert!(ok_periodic);
        assert!((pi3[0] - 0.5).abs() < 1e-12);
        assert!((pi3[1] - 0.25).abs() < 1e-12);
        assert!((pi3[2] - 0.25).abs() < 1e-12);

        let mut stack_pi = [0.0_f64; 3];
        assert!(
            solve_dtmc_stationary_with_workspace(
                black_box(&periodic),
                3,
                &mut stack_pi,
                &mut stack_arena
            )
            .expect("stack ByteArena DTMC solve")
        );
        assert_eq!(pi3, stack_pi);

        ws.operator_staging_mut(3).copy_from_slice(&periodic);
        let mut staged_pi = [0.0_f64; 3];
        assert!(ws.solve_staged_dtmc_stationary(3, &mut staged_pi));
        assert_eq!(pi3, staged_pi);

        let ok_multi = ws.solve_dtmc_stationary(black_box(&multi_absorbing), 4, &mut pi4);
        assert!(!ok_multi);

        let ok_transient_sink =
            ws.solve_dtmc_stationary(black_box(&transient_to_sink), 3, &mut pi3);
        assert!(ok_transient_sink);
        assert!(pi3[0].abs() < 1e-14);
        assert!((pi3[1] - 0.5).abs() < 1e-12);
        assert!((pi3[2] - 0.5).abs() < 1e-12);
    });

    assert!(dtmc_stationary_distribution(&multi_absorbing, 4).is_none());
}

#[test]
fn slow_ctmc_rates_solve_accurately_with_zero_allocations() {
    let g_slow = [-1e-7, 1e-7, 3e-7, -3e-7];
    let mut ws = StochasticWorkspace::new(4, 0);
    let mut stack_buf = [0_u8; 1024];
    let mut stack_arena = ByteArena::new(&mut stack_buf);
    let mut pi = [0.0_f64; 2];

    VerifiedEngine::run_verified(|| {
        let solved = ws.solve_ctmc_steady_state(black_box(&g_slow), 2, &mut pi);
        assert!(solved);
        assert!((pi[0] - 0.75).abs() < 1e-12);
        assert!((pi[1] - 0.25).abs() < 1e-12);

        let mut stack_pi = [0.0_f64; 2];
        assert!(
            solve_ctmc_steady_state_with_workspace(
                black_box(&g_slow),
                2,
                &mut stack_pi,
                &mut stack_arena
            )
            .expect("stack ByteArena CTMC solve")
        );
        assert_eq!(pi, stack_pi);

        ws.operator_staging_mut(2).copy_from_slice(&g_slow);
        let mut staged_pi = [0.0_f64; 2];
        assert!(ws.solve_staged_ctmc_steady_state(2, &mut staged_pi));
        assert_eq!(pi, staged_pi);
    });

    let r0 = pi[0] * g_slow[0] + pi[1] * g_slow[2];
    let r1 = pi[0] * g_slow[1] + pi[1] * g_slow[3];
    let scale_rel_res = (r0 * r0 + r1 * r1).sqrt() / 3e-7;
    assert!(
        scale_rel_res < 1e-12,
        "expected scale-relative residual < 1e-12, got {scale_rel_res:e}"
    );

    let vec_pi = ctmc_steady_state(&g_slow, 2).expect("unique slow CTMC steady state");
    assert!((vec_pi[0] - 0.75).abs() < 1e-12);
    assert!((vec_pi[1] - 0.25).abs() < 1e-12);
}

#[test]
fn ou_calibration_and_quantile_summary_are_zero_alloc_and_accurate() {
    let slow_obs = simulate_exact_ou(2.0, 0.08, 0.35, 2.0, 0.02, 4_000, 0xCAFE_BABE_1234_5678);
    let fast_obs = simulate_exact_ou(-1.2, 6.0, 0.45, -1.2, 0.05, 4_000, 0xDEAD_BEEF_8765_4321);

    let mut ws = StochasticWorkspace::new(0, 4_096);

    VerifiedEngine::run_verified(|| {
        let slow_cal = ws
            .calibrate_ou(black_box(&slow_obs), 0.02)
            .expect("slow OU calibration");
        assert!((slow_cal.sigma - 0.35).abs() / 0.35 < 0.08);

        let fast_cal = ws
            .calibrate_ou(black_box(&fast_obs), 0.05)
            .expect("fast OU calibration");
        assert!((fast_cal.mu - (-1.2)).abs() < 0.08);
        assert!((fast_cal.theta - 6.0).abs() / 6.0 < 0.12);
        assert!((fast_cal.sigma - 0.45).abs() / 0.45 < 0.08);
        assert_eq!(calibrate_ou(&fast_obs, 0.05), Some(fast_cal));

        let summary = ws
            .summarize_samples(black_box(&fast_obs), Some(-1.2))
            .expect("sample summary");
        assert!((summary.mean - (-1.2)).abs() < 0.08);
        assert!(summary.percentile_05 < summary.median);
        assert!(summary.median < summary.percentile_95);
        assert!((summary.prob_above_threshold - 0.5).abs() < 0.08);
    });
}

#[test]
fn ou_calibration_handles_micro_1e_16_and_shifted_1e8_1e16_scales_zero_alloc() {
    let micro_obs = simulate_exact_ou(
        2.0e-16,
        1.5,
        0.35e-16,
        2.0e-16,
        0.02,
        2_000,
        0x1234_5678_9ABC_DEF0,
    );
    let shift8_obs: Vec<f64> = simulate_exact_ou(0.0, 1.5, 0.35, 0.0, 0.02, 2_000, 0x1357_2468)
        .into_iter()
        .map(|x| 1.0e8 + x)
        .collect();
    let shift16_obs: Vec<f64> = simulate_exact_ou(0.0, 1.5, 200.0, 0.0, 0.02, 2_000, 0x2468_1357)
        .into_iter()
        .map(|x| 1.0e16 + x)
        .collect();

    VerifiedEngine::run_verified(|| {
        let cal_micro = calibrate_ou(black_box(&micro_obs), 0.02).expect("1e-16 OU");
        assert!(cal_micro.sigma > 0.0);
        assert!((cal_micro.mu - 2.0e-16).abs() < 0.2e-16);
        assert!((cal_micro.sigma - 0.35e-16).abs() / 0.35e-16 < 0.12);

        let cal_8 = calibrate_ou(black_box(&shift8_obs), 0.02).expect("1e8 shifted OU");
        assert!((cal_8.mu - 1.0e8).abs() < 0.15);
        assert!((cal_8.sigma - 0.35).abs() / 0.35 < 0.12);

        let cal_16 = calibrate_ou(black_box(&shift16_obs), 0.02).expect("1e16 shifted OU");
        assert!((cal_16.mu - 1.0e16).abs() < 120.0);
        assert!((cal_16.sigma - 200.0).abs() / 200.0 < 0.15);
    });
}

#[test]
fn tarjan_scc_with_workspace_is_zero_alloc_and_classifies_sinks() {
    use math_commons::stochastic::{
        TarjanSccOutput, tarjan_scc_with_workspace, tarjan_scc_workspace_bytes,
    };
    use math_memory::{AlignedBytes, ByteArena};

    // 5-node graph: {0, 1} transient cycle -> {2, 3} closed sink, and {4} isolated closed sink.
    let edges = [(0usize, 1usize), (1, 0), (1, 2), (2, 3), (3, 2)];
    let n = 5;
    assert!(tarjan_scc_workspace_bytes(n) <= 1024);
    let mut backing = AlignedBytes::<1024>::zeroed();
    let mut component_id = [0usize; 5];
    let mut members = [0usize; 5];
    let mut member_spans = [[0usize; 2]; 5];
    let mut is_closed = [false; 5];

    VerifiedEngine::run_verified(|| {
        let mut arena = ByteArena::new(backing.as_mut_slice());
        let mut out = TarjanSccOutput {
            component_id: &mut component_id,
            members: &mut members,
            member_spans: &mut member_spans,
            is_closed: &mut is_closed,
        };
        let summary =
            tarjan_scc_with_workspace(n, |u, v| edges.contains(&(u, v)), &mut out, &mut arena)
                .expect("tarjan SCC with stack ByteArena");
        assert_eq!(summary.num_components, 3);
        assert_eq!(summary.num_sink_components, 2);
        assert_eq!(summary.unique_sink_size, 0);
    });

    assert_eq!(component_id[0], component_id[1]);
    assert_eq!(component_id[2], component_id[3]);
    assert_ne!(component_id[0], component_id[2]);
    assert_ne!(component_id[2], component_id[4]);
    assert!(!is_closed[component_id[0]]);
    assert!(is_closed[component_id[2]]);
    assert!(is_closed[component_id[4]]);
    let [s2, e2] = member_spans[component_id[2]];
    assert_eq!(&members[s2..e2], &[2, 3]);
}
