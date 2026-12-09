use super::surface::MriVolume;
use std::f64::consts::TAU;

/// Maximum number of simultaneous tissue classes supported in stack-allocated MRF segmentation.
pub const MAX_TISSUE_CLASSES: usize = 16;

/// Gaussian intensity likelihood and spatial prior parameters for an anatomical tissue class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TissueClass {
    /// Expected MRI intensity $\mu_k$ for class $k$.
    pub mean: f64,
    /// Intensity standard deviation $\sigma_k > 0$ for class $k$.
    pub std_dev: f64,
    /// Baseline spatial atlas prior probability $P(L_k) \ge 0$.
    pub prior: f64,
}

impl TissueClass {
    /// Constructs a [`TissueClass`] descriptor with Gaussian intensity parameters and prior weight.
    #[must_use]
    pub const fn new(mean: f64, std_dev: f64, prior: f64) -> Self {
        Self {
            mean,
            std_dev,
            prior,
        }
    }

    /// Evaluates Gaussian intensity likelihood $P(I \mid L_k)$ at `intensity`.
    #[must_use]
    #[verified_engine::verified]
    pub fn gaussian_likelihood(&self, intensity: f64) -> f64 {
        if !intensity.is_finite() || !self.mean.is_finite() || !self.std_dev.is_finite() {
            return 0.0;
        }
        let sigma = self.std_dev.max(1e-6);
        engine_prob::Normal::new(self.mean, sigma)
            .map(|n| engine_prob::ContinuousDistribution::pdf(&n, intensity))
            .unwrap_or(0.0)
    }
}

/// Calculates the unnormalized posterior weight $P(I \mid L) \cdot P(L)$ for a single voxel label.
///
/// # Arguments
/// * `likelihood` - $P(I \mid L)$: probability density of intensity given the label.
/// * `prior` - $P(L)$: prior probability of the label at this location.
#[verified_engine::verified]
pub fn bayesian_classification(likelihood: f64, prior: f64) -> f64 {
    likelihood * prior
}

/// Writes normalized multi-label Bayes posteriors $P(L_k \mid I)$ into `posteriors_out` without
/// heap allocation, falling back to uniform $1/K$ probabilities when total posterior mass is zero.
#[verified_engine::verified]
pub fn normalized_posteriors_into(
    likelihoods: &[f64],
    priors: &[f64],
    posteriors_out: &mut [f64],
) -> usize {
    let k_len = likelihoods
        .len()
        .min(priors.len())
        .min(posteriors_out.len());
    if k_len == 0 {
        return 0;
    }
    let mut sum = 0.0;
    for k in 0..k_len {
        let lk = if likelihoods[k].is_finite() {
            likelihoods[k].max(0.0)
        } else {
            0.0
        };
        let pr = if priors[k].is_finite() {
            priors[k].max(0.0)
        } else {
            0.0
        };
        let unnorm = bayesian_classification(lk, pr);
        posteriors_out[k] = unnorm;
        sum += unnorm;
    }
    if !sum.is_finite() || sum <= 0.0 {
        let uniform = 1.0 / (k_len as f64);
        for out in posteriors_out.iter_mut().take(k_len) {
            *out = uniform;
        }
    } else {
        let inv_sum = 1.0 / sum;
        for out in posteriors_out.iter_mut().take(k_len) {
            *out *= inv_sum;
        }
    }
    k_len
}

/// Computes normalized posterior probabilities across all candidate labels.
///
/// Returns uniform probabilities when the unnormalized sum is zero or non-finite.
#[must_use]
pub fn normalized_posteriors(likelihoods: &[f64], priors: &[f64]) -> Vec<f64> {
    let k_len = likelihoods.len().min(priors.len());
    let mut out = vec![0.0; k_len];
    let _ = normalized_posteriors_into(likelihoods, priors, &mut out);
    out
}

#[verified_engine::verified]
fn count_six_connected_neighbors(
    dims: [usize; 3],
    labels: &[u8],
    coord: [usize; 3],
    k_len: usize,
    counts: &mut [u8; MAX_TISSUE_CLASSES],
) {
    *counts = [0; MAX_TISSUE_CLASSES];
    let [nx, ny, nz] = dims;
    let [ix, iy, iz] = coord;
    let mut push_label = |x: usize, y: usize, z: usize| {
        let idx = (z * ny + y) * nx + x;
        if let Some(&lbl) = labels.get(idx) {
            let c = usize::from(lbl);
            if c < k_len {
                counts[c] += 1;
            }
        }
    };
    if ix > 0 {
        push_label(ix - 1, iy, iz);
    }
    if ix + 1 < nx {
        push_label(ix + 1, iy, iz);
    }
    if iy > 0 {
        push_label(ix, iy - 1, iz);
    }
    if iy + 1 < ny {
        push_label(ix, iy + 1, iz);
    }
    if iz > 0 {
        push_label(ix, iy, iz - 1);
    }
    if iz + 1 < nz {
        push_label(ix, iy, iz + 1);
    }
}

#[derive(Clone, Copy)]
struct ClassLogParams {
    means: [f64; MAX_TISSUE_CLASSES],
    inv_two_var: [f64; MAX_TISSUE_CLASSES],
    log_norm_prior: [f64; MAX_TISSUE_CLASSES],
    k_len: usize,
}

impl ClassLogParams {
    #[verified_engine::verified]
    fn from_classes(classes: &[TissueClass], k_len: usize) -> Self {
        let mut means = [0.0_f64; MAX_TISSUE_CLASSES];
        let mut inv_two_var = [0.0_f64; MAX_TISSUE_CLASSES];
        let mut log_norm_prior = [f64::NEG_INFINITY; MAX_TISSUE_CLASSES];
        let sqrt_tau = TAU.sqrt();
        for k in 0..k_len {
            let cls = classes[k];
            if cls.mean.is_finite()
                && cls.std_dev.is_finite()
                && cls.prior.is_finite()
                && cls.prior > 0.0
            {
                let sigma = cls.std_dev.max(1e-6);
                means[k] = cls.mean;
                inv_two_var[k] = 0.5 / (sigma * sigma);
                log_norm_prior[k] = (cls.prior / (sqrt_tau * sigma)).ln();
            }
        }
        Self {
            means,
            inv_two_var,
            log_norm_prior,
            k_len,
        }
    }
}

/// Evaluates normalized Potts MRF voxel posteriors
/// $P(L_v = k \mid I_v, L_{\mathcal{N}_6}) \propto P(I_v \mid L_k)\,P(L_k)\,\exp(\beta n_k(v))$
/// into `posteriors_out` without dynamic heap allocation.
#[verified_engine::verified]
pub fn mrf_voxel_posteriors(
    intensity: f64,
    classes: &[TissueClass],
    neighbor_counts: &[u8],
    potts_beta: f64,
    posteriors_out: &mut [f64],
) -> usize {
    let k_len = classes
        .len()
        .min(neighbor_counts.len())
        .min(posteriors_out.len())
        .min(MAX_TISSUE_CLASSES);
    if k_len == 0 {
        return 0;
    }
    let beta = if potts_beta.is_finite() {
        potts_beta.clamp(0.0, 20.0)
    } else {
        0.0
    };
    let params = ClassLogParams::from_classes(classes, k_len);
    let mut log_weights = [f64::NEG_INFINITY; MAX_TISSUE_CLASSES];
    let mut max_log = f64::NEG_INFINITY;
    if intensity.is_finite() {
        for k in 0..k_len {
            let base = params.log_norm_prior[k];
            if base.is_finite() {
                let d = intensity - params.means[k];
                let lw =
                    base - d * d * params.inv_two_var[k] + beta * f64::from(neighbor_counts[k]);
                log_weights[k] = lw;
                if lw > max_log {
                    max_log = lw;
                }
            }
        }
    }
    if !max_log.is_finite() {
        let uniform = 1.0 / (k_len as f64);
        for out in posteriors_out.iter_mut().take(k_len) {
            *out = uniform;
        }
        return k_len;
    }
    let mut sum = 0.0_f64;
    for k in 0..k_len {
        let w = if log_weights[k].is_finite() {
            (log_weights[k] - max_log).exp()
        } else {
            0.0
        };
        posteriors_out[k] = w;
        sum += w;
    }
    if !sum.is_finite() || sum <= 0.0 {
        let uniform = 1.0 / (k_len as f64);
        for out in posteriors_out.iter_mut().take(k_len) {
            *out = uniform;
        }
    } else {
        let inv_sum = 1.0 / sum;
        for out in posteriors_out.iter_mut().take(k_len) {
            *out *= inv_sum;
        }
    }
    k_len
}

#[verified_engine::verified]
fn initialize_ml_labels(volume: &MriVolume, params: &ClassLogParams, labels: &mut [u8]) {
    let k_len = params.k_len;
    let total = volume.intensities.len().min(labels.len());
    for (lbl_out, &val) in labels.iter_mut().zip(&volume.intensities).take(total) {
        if !val.is_finite() {
            *lbl_out = 0;
            continue;
        }
        let mut best_k = 0_usize;
        let mut best_log = f64::NEG_INFINITY;
        for k in 0..k_len {
            let base = params.log_norm_prior[k];
            if base.is_finite() {
                let d = val - params.means[k];
                let log_p = base - d * d * params.inv_two_var[k];
                if log_p > best_log {
                    best_log = log_p;
                    best_k = k;
                }
            }
        }
        *lbl_out = best_k as u8;
    }
}

#[verified_engine::verified]
fn sweep_checkerboard_parity(
    volume: &MriVolume,
    params: &ClassLogParams,
    beta_lut: &[f64; 7],
    parity: usize,
    labels: &mut [u8],
) -> usize {
    let [nx, ny, nz] = volume.dims;
    let k_len = params.k_len;
    let mut counts = [0_u8; MAX_TISSUE_CLASSES];
    let mut changed = 0_usize;

    for iz in 0..nz {
        let z_off = iz * ny;
        for iy in 0..ny {
            let row_off = (z_off + iy) * nx;
            let start_x = (iy + iz + parity) & 1;
            for ix in (start_x..nx).step_by(2) {
                let idx = row_off + ix;
                let val = volume.intensities[idx];
                if !val.is_finite() {
                    continue;
                }
                count_six_connected_neighbors(
                    volume.dims,
                    labels,
                    [ix, iy, iz],
                    k_len,
                    &mut counts,
                );
                let cur_k = usize::from(labels[idx]).min(k_len - 1);
                let cur_base = params.log_norm_prior[cur_k];
                let mut best_k = cur_k;
                let mut best_log = if cur_base.is_finite() {
                    let d = val - params.means[cur_k];
                    cur_base - d * d * params.inv_two_var[cur_k]
                        + beta_lut[usize::from(counts[cur_k]).min(6)]
                } else {
                    f64::NEG_INFINITY
                };
                for k in 0..k_len {
                    let base = params.log_norm_prior[k];
                    if base.is_finite() {
                        let d = val - params.means[k];
                        let log_p = base - d * d * params.inv_two_var[k]
                            + beta_lut[usize::from(counts[k]).min(6)];
                        if log_p > best_log + 1e-15 {
                            best_log = log_p;
                            best_k = k;
                        }
                    }
                }
                if labels[idx] != best_k as u8 {
                    labels[idx] = best_k as u8;
                    changed += 1;
                }
            }
        }
    }
    changed
}

/// Segments `volume` into tissue labels `0..classes.len()` in-place using zero-allocation
/// red-black Iterated Conditional Modes (ICM) with 6-connected Potts Markov Random Field priors.
///
/// Returns the number of ICM sweeps executed prior to convergence or `max_iters`.
#[verified_engine::verified]
pub fn mrf_segment_volume(
    volume: &MriVolume,
    classes: &[TissueClass],
    potts_beta: f64,
    max_iters: usize,
    labels: &mut [u8],
) -> usize {
    let k_len = classes.len().min(MAX_TISSUE_CLASSES);
    let total = volume.dims[0]
        .saturating_mul(volume.dims[1])
        .saturating_mul(volume.dims[2]);
    if k_len == 0 || total == 0 || labels.len() < total || volume.intensities.len() < total {
        return 0;
    }

    let params = ClassLogParams::from_classes(classes, k_len);
    let beta = if potts_beta.is_finite() {
        potts_beta.clamp(0.0, 20.0)
    } else {
        0.0
    };
    let beta_lut = [
        0.0,
        beta,
        2.0 * beta,
        3.0 * beta,
        4.0 * beta,
        5.0 * beta,
        6.0 * beta,
    ];
    initialize_ml_labels(volume, &params, labels);
    let bounded_iters = max_iters.min(256);
    let mut executed = 0_usize;
    while executed < bounded_iters {
        let even_changes = sweep_checkerboard_parity(volume, &params, &beta_lut, 0, labels);
        let odd_changes = sweep_checkerboard_parity(volume, &params, &beta_lut, 1, labels);
        executed += 1;
        if even_changes + odd_changes == 0 {
            break;
        }
    }
    executed
}
