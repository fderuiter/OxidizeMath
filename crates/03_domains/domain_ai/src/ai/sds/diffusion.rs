use engine_diffeq::{EulerMaruyamaSolver, SdeSystem, StochasticCalculus};
use engine_linalg::DenseMatrix as DMatrix;
use math_commons::math_kernel::types::{ScalarWorkspace, fill_standard_normal};
use math_rng::RngCore as Rng;

struct VariancePreservingPixelSde {
    beta: f64,
}

impl SdeSystem<f64> for VariancePreservingPixelSde {
    fn state_dim(&self) -> usize {
        1
    }
    fn wiener_dim(&self) -> usize {
        1
    }
    fn drift(&self, _t: f64, x: &[f64], out_drift: &mut [f64]) {
        out_drift[0] = -0.5 * self.beta * x[0];
    }
    fn diffusion(&self, _t: f64, _x: &[f64], out_diffusion: &mut [f64]) {
        out_diffusion[0] = self.beta.max(0.0).sqrt();
    }
}

const DEFAULT_BETA_START: f64 = 0.0001;
const DEFAULT_BETA_END: f64 = 0.02;

/// Module 2.1: Time Sampling
/// Input: None.
/// Operation: Select a random integer timestep t.
/// Output: Timestep scalar t (returns `0` if `max_timesteps == 0`).
#[verified_engine::verified]
pub fn sample_timestep(max_timesteps: usize) -> usize {
    let mut rng = oxidize_core::rng::OxidizeRng::default();
    sample_timestep_with_rng(max_timesteps, &mut rng)
}

/// Fallible time sampling in `1..=max_timesteps` using an injected RNG.
#[verified_engine::verified]
pub fn try_sample_timestep_with_rng<R: Rng + ?Sized>(
    max_timesteps: usize,
    rng: &mut R,
) -> Result<usize, crate::error::AIError> {
    if max_timesteps == 0 {
        return Err(crate::error::AIError::InvalidParameter {
            name: "max_timesteps".to_string(),
            value: 0.0,
        });
    }
    Ok(1 + math_rng::sample_bounded_usize(rng, max_timesteps))
}

/// Module 2.1: Time Sampling using an injected RNG.
///
/// Returns `0` without panicking when `max_timesteps == 0`.
#[verified_engine::verified]
pub fn sample_timestep_with_rng<R: Rng + ?Sized>(max_timesteps: usize, rng: &mut R) -> usize {
    if max_timesteps == 0 {
        return 0;
    }
    1 + math_rng::sample_bounded_usize(rng, max_timesteps)
}

/// Module 2.2: Noise Schedule Lookup
/// Input: Timestep t.
/// Operation: Retrieve pre-defined noise variance coefficients beta_t and calculate cumulative product alpha_bar_t.
/// Output: Signal scale sqrt(alpha_bar_t) and Noise scale sqrt(1 - alpha_bar_t).
pub struct NoiseSchedule {
    /// Per-step forward diffusion variance schedule $\beta_t \in (0, 1)$.
    pub betas: Vec<f64>,
    /// Per-step signal retention factors $\alpha_t = 1 - \beta_t$.
    pub alphas: Vec<f64>,
    /// Cumulative signal products $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$.
    pub alpha_bars: Vec<f64>,
}

impl NoiseSchedule {
    /// Fallibly builds a linear variance schedule over `timesteps >= 1` forward diffusion steps.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn try_new(timesteps: usize) -> Result<Self, crate::error::AIError> {
        if timesteps == 0 {
            return Err(crate::error::AIError::InvalidParameter {
                name: "timesteps".to_string(),
                value: 0.0,
            });
        }
        let beta_start = DEFAULT_BETA_START;
        let beta_end = DEFAULT_BETA_END;
        let mut betas = Vec::with_capacity(timesteps);
        let mut alphas = Vec::with_capacity(timesteps);
        let mut alpha_bars = Vec::with_capacity(timesteps);
        let mut alpha_bar_acc = 1.0;

        for i in 0..timesteps {
            let t_ratio = if timesteps == 1 {
                0.0
            } else {
                i as f64 / (timesteps - 1) as f64
            };
            let beta = beta_start + t_ratio * (beta_end - beta_start);
            let alpha = 1.0 - beta;
            alpha_bar_acc *= alpha;

            betas.push(beta);
            alphas.push(alpha);
            alpha_bars.push(alpha_bar_acc);
        }

        Ok(Self {
            betas,
            alphas,
            alpha_bars,
        })
    }

    /// Builds a linear variance schedule over `timesteps` forward diffusion steps.
    ///
    /// Returns an empty schedule without panicking when `timesteps == 0`, and avoids `0.0 / 0.0`
    /// `NaN` division when `timesteps == 1`.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(timesteps: usize) -> Self {
        if timesteps == 0 {
            return Self {
                betas: Vec::new(),
                alphas: Vec::new(),
                alpha_bars: Vec::new(),
            };
        }
        Self::try_new(timesteps).expect("timesteps >= 1 produces a valid linear NoiseSchedule")
    }

    /// Fallibly returns the `(signal_scale, noise_scale)` pair $(\sqrt{\bar{\alpha}_t}, \sqrt{1 - \bar{\alpha}_t})$ at step `t`.
    #[verified_engine::verified]
    pub fn try_get_scales(&self, t: usize) -> Result<(f64, f64), crate::error::AIError> {
        if self.alpha_bars.is_empty() {
            return Err(crate::error::AIError::UninitializedState {
                name: "alpha_bars".to_string(),
            });
        }
        let idx = t.saturating_sub(1).min(self.alpha_bars.len() - 1);
        let alpha_bar = self.alpha_bars[idx];
        let signal_scale = alpha_bar.max(0.0).sqrt();
        let noise_scale = (1.0 - alpha_bar).max(0.0).sqrt();
        Ok((signal_scale, noise_scale))
    }

    /// Returns the `(signal_scale, noise_scale)` pair $(\sqrt{\bar{\alpha}_t}, \sqrt{1 - \bar{\alpha}_t})$ at step `t`.
    ///
    /// Returns `(1.0, 0.0)` without panicking if the schedule is empty.
    #[verified_engine::verified]
    pub fn get_scales(&self, t: usize) -> (f64, f64) {
        self.try_get_scales(t).unwrap_or((1.0, 0.0))
    }

    /// Performs one stochastic DDPM reverse denoising step $x_t \to x_{t-1}$ (Ho et al., 2020)
    /// for 1-indexed timestep `t` in `1..=T`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn try_ddpm_reverse_step_with_rng<R: Rng + ?Sized>(
        &self,
        x_t: &DMatrix<f64>,
        eps_pred: &DMatrix<f64>,
        t: usize,
        rng: &mut R,
    ) -> Result<DMatrix<f64>, crate::error::AIError> {
        validate_reverse_inputs(x_t, eps_pred, t, self.betas.len())?;
        let idx = t - 1;
        let beta_t = self.betas[idx];
        let alpha_t = self.alphas[idx];
        let alpha_bar_t = self.alpha_bars[idx];
        let one_minus_ab = (1.0 - alpha_bar_t).max(1e-12);
        let mean = (x_t - &(eps_pred * (beta_t / one_minus_ab.sqrt()))) / alpha_t.sqrt();

        if t == 1 {
            return Ok(mean);
        }
        let alpha_bar_prev = self.alpha_bars[idx - 1];
        let posterior_var = ((1.0 - alpha_bar_prev) / one_minus_ab * beta_t).max(0.0);
        let noise = generate_noise_with_rng(x_t.nrows(), x_t.ncols(), rng)?;
        Ok(mean + noise * posterior_var.sqrt())
    }

    /// Performs one DDIM reverse denoising step $x_t \to x_{t_{\mathrm{prev}}}$ (Song et al., 2020)
    /// for $0 \le t_{\mathrm{prev}} < t \le T$ and stochasticity $\eta \in [0, 1]$.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn try_ddim_reverse_step_with_rng<R: Rng + ?Sized>(
        &self,
        x_t: &DMatrix<f64>,
        eps_pred: &DMatrix<f64>,
        t: usize,
        t_prev: usize,
        eta: f64,
        rng: &mut R,
    ) -> Result<DMatrix<f64>, crate::error::AIError> {
        validate_reverse_inputs(x_t, eps_pred, t, self.betas.len())?;
        if t_prev >= t {
            return Err(crate::error::AIError::InvalidParameter {
                name: "t_prev".to_string(),
                value: t_prev as f64,
            });
        }
        if !(eta.is_finite() && (0.0..=1.0).contains(&eta)) {
            return Err(crate::error::AIError::InvalidParameter {
                name: "eta".to_string(),
                value: eta,
            });
        }
        let ab_t = self.alpha_bars[t - 1];
        let ab_prev = if t_prev == 0 {
            1.0
        } else {
            self.alpha_bars[t_prev - 1]
        };
        let x0_pred = (x_t - &(eps_pred * (1.0 - ab_t).max(0.0).sqrt())) / ab_t.sqrt();
        let sigma_sq = if eta == 0.0 || t_prev == 0 {
            0.0
        } else {
            let ratio = ((1.0 - ab_prev) / (1.0 - ab_t).max(1e-12)) * (1.0 - ab_t / ab_prev);
            (eta * eta * ratio).max(0.0)
        };
        let dir_scale = (1.0 - ab_prev - sigma_sq).max(0.0).sqrt();
        let mut x_prev = x0_pred * ab_prev.sqrt() + eps_pred * dir_scale;
        if sigma_sq > 0.0 {
            let noise = generate_noise_with_rng(x_t.nrows(), x_t.ncols(), rng)?;
            x_prev += noise * sigma_sq.sqrt();
        }
        Ok(x_prev)
    }

    /// Performs one deterministic DDIM reverse step ($\eta = 0$) from `t` to `t_prev`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn try_ddim_reverse_step(
        &self,
        x_t: &DMatrix<f64>,
        eps_pred: &DMatrix<f64>,
        t: usize,
        t_prev: usize,
    ) -> Result<DMatrix<f64>, crate::error::AIError> {
        let mut rng = oxidize_core::rng::OxidizeRng::default();
        self.try_ddim_reverse_step_with_rng(x_t, eps_pred, t, t_prev, 0.0, &mut rng)
    }
}

fn validate_reverse_inputs(
    x_t: &DMatrix<f64>,
    eps_pred: &DMatrix<f64>,
    t: usize,
    max_t: usize,
) -> Result<(), crate::error::AIError> {
    if max_t == 0 || t == 0 || t > max_t {
        return Err(crate::error::AIError::InvalidParameter {
            name: "t".to_string(),
            value: t as f64,
        });
    }
    if x_t.shape() != eps_pred.shape() {
        return Err(math_commons::error::MathError::DimensionMismatch {
            expected: math_commons::math_kernel::types::Dimension(x_t.len()),
            actual: math_commons::math_kernel::types::Dimension(eps_pred.len()),
        }
        .into());
    }
    Ok(())
}

/// Module 2.3: Noise Injection
/// Input: Rendered Image x_render, Random Gaussian Noise epsilon ~ N(0, I).
/// Operation: Linear combination (interpolation).
/// Output: Noisy Latent Image z_t (scaled to diffusion model resolution).
#[verified_engine::verified]
pub fn inject_noise(
    image: &DMatrix<f64>,
    noise: &DMatrix<f64>,
    signal_scale: f64,
    noise_scale: f64,
) -> DMatrix<f64> {
    image * signal_scale + noise * noise_scale
}

/// Helper to generate Gaussian noise matching image dimensions
#[verified_engine::verified]
pub fn generate_noise(rows: usize, cols: usize) -> Result<DMatrix<f64>, crate::error::AIError> {
    let mut rng = oxidize_core::rng::OxidizeRng::default();
    generate_noise_with_rng(rows, cols, &mut rng)
}

/// Helper to generate Gaussian noise matching image dimensions using Tier 0 Box-Muller over `RngCore`.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn generate_noise_with_rng<R: Rng + ?Sized>(
    rows: usize,
    cols: usize,
    rng: &mut R,
) -> Result<DMatrix<f64>, crate::error::AIError> {
    let mut mat = DMatrix::zeros(rows, cols);
    fill_standard_normal(mat.as_mut_slice(), rng);
    debug_assert_eq!(mat.nrows(), rows);
    Ok(mat)
}

/// Fallibly advances latent pixels in-place by one variance-preserving SDE step
/// $dx = -\frac{1}{2}\beta x\,dt + \sqrt{\beta}\,dW_t$ via [`engine_diffeq::EulerMaruyamaSolver`].
#[verified_engine::verified]
pub fn try_step_vp_sde_in_place<R: Rng + ?Sized>(
    latent: &mut DMatrix<f64>,
    beta: f64,
    dt: f64,
    rng: &mut R,
) -> Result<(), crate::error::AIError> {
    if !(beta >= 0.0 && beta.is_finite()) {
        return Err(crate::error::AIError::InvalidParameter {
            name: "beta".to_string(),
            value: beta,
        });
    }
    if !(dt >= 0.0 && dt.is_finite()) {
        return Err(crate::error::AIError::InvalidParameter {
            name: "dt".to_string(),
            value: dt,
        });
    }
    let sde = VariancePreservingPixelSde { beta };
    let solver = EulerMaruyamaSolver::new(StochasticCalculus::Ito);
    let mut scratch = [0.0_f64; 4];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    for px in latent.as_mut_slice() {
        let mut state = [*px];
        solver.try_step(&sde, 0.0, dt, &mut state, &mut ws, rng)?;
        *px = state[0];
    }
    debug_assert!(beta >= 0.0 && dt >= 0.0);
    Ok(())
}

/// Advances latent pixels in-place by one variance-preserving SDE step
/// $dx = -\frac{1}{2}\beta x\,dt + \sqrt{\beta}\,dW_t$; prefer [`try_step_vp_sde_in_place`].
#[verified_engine::verified]
pub fn step_vp_sde_in_place<R: Rng + ?Sized>(
    latent: &mut DMatrix<f64>,
    beta: f64,
    dt: f64,
    rng: &mut R,
) {
    try_step_vp_sde_in_place(latent, beta, dt, rng).expect("step_vp_sde_in_place failed");
}

#[cfg(test)]
#[path = "tests_diffusion.rs"]
mod tests;
