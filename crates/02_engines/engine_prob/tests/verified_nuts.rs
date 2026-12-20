// [cite:engine_prob]
//! Regression tests verifying NUTS accepts valid subtrees before terminating on
//! combined-trajectory U-turns under moderate step sizes and zero heap allocations.

use engine_prob::{
    LogDensityGrad, NutsConfig, ProbError, effective_sample_size, nuts_sample_into,
    nuts_scratch_len, split_r_hat, summarize_chains,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static TEST_ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

struct ScaledNormal1D {
    sigma: f64,
}

impl LogDensityGrad for ScaledNormal1D {
    fn log_density_and_grad(&self, q: &[f64], grad_out: &mut [f64]) -> Result<f64, ProbError> {
        let inv_var = 1.0 / (self.sigma * self.sigma);
        let x = q[0];
        grad_out[0] = -x * inv_var;
        Ok(-0.5 * x * x * inv_var)
    }
}

fn chain_movement_and_moments(samples: &[f64]) -> (usize, f64, f64) {
    let moved = samples
        .windows(2)
        .filter(|w| (w[1] - w[0]).abs() > 0.0)
        .count();
    let n = samples.len() as f64;
    let mean = samples.iter().copied().sum::<f64>() / n;
    let ss = samples
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>();
    (moved, mean, ss / ((samples.len() - 1) as f64))
}

fn assert_chain_moments(label: &str, samples: &[f64], sigma: f64, step_size: f64) {
    let expected_var = sigma * sigma;
    let (moved, mean, var) = chain_movement_and_moments(samples);
    assert!(
        moved > samples.len() / 4,
        "{label} froze at step_size={step_size}, sigma={sigma}: moved={moved}/{}",
        samples.len() - 1
    );
    assert!(
        mean.abs() < 0.15 * sigma,
        "{label} mean drifted at step_size={step_size}, sigma={sigma}: mean={mean}"
    );
    assert!(
        (0.80 * expected_var..=1.25 * expected_var).contains(&var),
        "{label} variance biased at step_size={step_size}, sigma={sigma}: var={var} (expected {expected_var})"
    );
}

fn assert_moderate_step_nuts_converges(sigma: f64, step_size: f64, seeds: [u64; 2]) {
    const N: usize = 2000;
    let model = ScaledNormal1D { sigma };
    let mut chain_a = [0.0_f64; N];
    let mut chain_b = [0.0_f64; N];
    let mut scratch = [0.0_f64; nuts_scratch_len(1)];
    let cfg_a = NutsConfig {
        step_size,
        max_tree_depth: 6,
        max_delta_energy: 1000.0,
        burn_in: 200,
        seed: seeds[0],
    };
    let cfg_b = NutsConfig {
        seed: seeds[1],
        ..cfg_a
    };

    let ((rep_a, rep_b, r_hat, ess_a, ess_b, summary), _) = VerifiedEngine::run_verified(|| {
        let ra =
            nuts_sample_into(&model, cfg_a, &[0.5 * sigma], N, &mut chain_a, &mut scratch).unwrap();
        let rb = nuts_sample_into(
            &model,
            cfg_b,
            &[-0.5 * sigma],
            N,
            &mut chain_b,
            &mut scratch,
        )
        .unwrap();
        let r_hat = split_r_hat(&[&chain_a, &chain_b]).unwrap();
        let ess_a = effective_sample_size(&chain_a).unwrap();
        let ess_b = effective_sample_size(&chain_b).unwrap();
        let summary = summarize_chains(&[&chain_a, &chain_b]).unwrap();
        (ra, rb, r_hat, ess_a, ess_b, summary)
    });

    assert_eq!(rep_a.divergences, 0);
    assert_eq!(rep_b.divergences, 0);
    assert_chain_moments("chain_a", &chain_a, sigma, step_size);
    assert_chain_moments("chain_b", &chain_b, sigma, step_size);
    assert!(
        r_hat.is_finite() && r_hat < 1.05,
        "split_r_hat did not converge: {r_hat}"
    );
    assert!(
        ess_a.is_finite() && ess_a > 200.0 && ess_b.is_finite() && ess_b > 200.0,
        "effective_sample_size too low: ess_a={ess_a}, ess_b={ess_b}"
    );
    assert!(
        summary.split_r_hat.is_finite() && summary.split_r_hat < 1.05 && summary.ess > 400.0,
        "summarize_chains invalid: r_hat={}, ess={}",
        summary.split_r_hat,
        summary.ess
    );
}

#[test]
fn test_nuts_moderate_step_standard_normal_does_not_freeze() {
    assert_moderate_step_nuts_converges(1.0, 1.5, [101, 202]);
}

#[test]
fn test_nuts_moderate_step_narrow_normal_does_not_freeze() {
    assert_moderate_step_nuts_converges(0.25, 0.4, [303, 404]);
}
