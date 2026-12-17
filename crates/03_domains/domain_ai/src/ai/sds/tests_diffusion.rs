use crate::ai::sds::diffusion::{
    NoiseSchedule, inject_noise, sample_timestep_with_rng, try_sample_timestep_with_rng,
};
use approx::assert_relative_eq;
use engine_linalg::DenseMatrix as DMatrix;
use oxidize_core::rng::OxidizeRng;

#[test]
#[verified_engine::verified]
fn test_noise_schedule() {
    let steps = 100;
    let schedule = NoiseSchedule::new(steps);

    assert_eq!(schedule.betas.len(), steps);
    assert_eq!(schedule.alphas.len(), steps);
    assert_eq!(schedule.alpha_bars.len(), steps);

    let (sig, noise) = schedule.get_scales(0);
    // alpha_bar_0 = alpha_0 = 1 - beta_0
    // sig = sqrt(alpha_bar)
    // noise = sqrt(1-alpha_bar)
    assert_relative_eq!(
        sig.powi(2) + noise.powi(2),
        1.0,
        epsilon = math_commons::registry::TOLERANCE_FAST
    );
}

#[test]
#[verified_engine::verified]
fn test_inject_noise() {
    let rows = 4;
    let cols = 4;
    let image = DMatrix::from_element(rows, cols, 1.0);
    let noise = DMatrix::from_element(rows, cols, 0.5);
    let sig = 0.8;
    let noise_scale = 0.6;

    let noisy = inject_noise(&image, &noise, sig, noise_scale);

    // 1.0 * 0.8 + 0.5 * 0.6 = 0.8 + 0.3 = 1.1
    assert_relative_eq!(noisy[(0, 0)], 1.1);
}

#[test]
#[verified_engine::verified]
fn test_schedule_and_timestep_guards_for_zero_and_one() {
    let mut rng = OxidizeRng::new(7);
    assert_eq!(sample_timestep_with_rng(0, &mut rng), 0);
    assert!(try_sample_timestep_with_rng(0, &mut rng).is_err());
    assert_eq!(try_sample_timestep_with_rng(1, &mut rng).unwrap(), 1);

    assert!(NoiseSchedule::try_new(0).is_err());
    let empty = NoiseSchedule::new(0);
    assert!(empty.try_get_scales(1).is_err());
    assert_eq!(empty.get_scales(0), (1.0, 0.0));

    let single = NoiseSchedule::try_new(1).expect("timesteps == 1 succeeds");
    assert!(single.betas[0].is_finite());
    assert!(single.alpha_bars[0].is_finite());
    let (sig, noise) = single.try_get_scales(1).expect("scales at t=1");
    assert!(sig.is_finite() && noise.is_finite());
    assert_relative_eq!(sig * sig + noise * noise, 1.0, epsilon = 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_ddpm_and_ddim_reverse_sampling_recovers_clean_latent() {
    let schedule = NoiseSchedule::try_new(20).expect("valid schedule");
    let x0 = DMatrix::from_row_slice(2, 2, &[0.5, -0.4, 0.8, 0.2]);
    let eps = DMatrix::from_row_slice(2, 2, &[0.1, 0.3, -0.2, 0.4]);
    let (sig_t, noise_t) = schedule.try_get_scales(10).unwrap();
    let x_t = inject_noise(&x0, &eps, sig_t, noise_t);

    // Exact noise prediction with deterministic DDIM (eta = 0) jumping to t_prev = 0 recovers x0.
    let x0_ddim = schedule
        .try_ddim_reverse_step(&x_t, &eps, 10, 0)
        .expect("deterministic DDIM to 0");
    for (a, b) in x0_ddim.iter().zip(x0.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-10);
    }

    // Stochastic DDPM step at t > 1 and noiseless step at t == 1 remain finite.
    let mut rng = OxidizeRng::new(99);
    let x_prev = schedule
        .try_ddpm_reverse_step_with_rng(&x_t, &eps, 10, &mut rng)
        .expect("DDPM step at t=10");
    assert_eq!(x_prev.shape(), x0.shape());
    assert!(x_prev.iter().all(|v| v.is_finite()));

    let (sig_1, noise_1) = schedule.try_get_scales(1).unwrap();
    let x_1 = inject_noise(&x0, &eps, sig_1, noise_1);
    let x0_ddpm = schedule
        .try_ddpm_reverse_step_with_rng(&x_1, &eps, 1, &mut rng)
        .expect("DDPM final step at t=1");
    for (a, b) in x0_ddpm.iter().zip(x0.iter()) {
        assert_relative_eq!(a, b, epsilon = 1e-10);
    }

    // Invalid timestep / shape rejected.
    assert!(schedule.try_ddim_reverse_step(&x_t, &eps, 5, 5).is_err());
    assert!(
        schedule
            .try_ddpm_reverse_step_with_rng(&x_t, &DMatrix::zeros(1, 1), 5, &mut rng)
            .is_err()
    );
}
