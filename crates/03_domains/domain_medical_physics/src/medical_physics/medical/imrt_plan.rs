//! 4-beam coplanar IMRT dose evaluation, projected-gradient weight hint, and 4D respiratory accumulation.
//!
//! All spatial loops operate on preallocated slice buffers with zero heap allocations.
// [cite:medical]

use super::dose::kernel::{DoseKernel, ExponentialKernel};
use super::optimization::calculate_cost;
use engine_linalg::DenseVector as DVector;
use math_commons::math_kernel::types::flatten_2d_index;

/// IMRT phantom grid dimension (`64 x 64 = 4,096` voxels).
pub const IMRT_GRID_DIM: usize = 64;
/// Total IMRT phantom voxel count.
pub const IMRT_VOXEL_COUNT: usize = IMRT_GRID_DIM * IMRT_GRID_DIM;
/// Physical width and height of the phantom (`[-10, 10] x [-10, 10]` cm).
pub const IMRT_PHANTOM_SIZE_CM: f64 = 20.0;
/// Number of coplanar IMRT photon beams.
pub const IMRT_BEAM_COUNT: usize = 4;
/// Organ-at-risk (`OAR`) default center `(4.5, 0.0)` cm.
pub const IMRT_OAR_CENTER: [f64; 2] = [4.5, 0.0];
/// Quadratic tumor weight $\alpha$ in `calculate_cost`.
pub const IMRT_COST_ALPHA: f64 = 1.0;
/// Quadratic OAR overdose weight $\beta$ in `calculate_cost`.
pub const IMRT_COST_BETA_OAR: f64 = 3.0;

const IMRT_SAD_CM: f64 = 14.0;
const IMRT_BEAM_SIGMA_CM: f64 = 1.85;
const IMRT_ISOCENTER_GY_PER_WEIGHT: f64 = 10.0;

/// Beam geometry, weights, and clinical dose targets for 4-beam IMRT evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImrtPlanParams {
    /// Gantry angles (degrees) for each coplanar beam.
    pub angles_deg: [f64; IMRT_BEAM_COUNT],
    /// Non-negative beam fluence weights.
    pub weights: [f64; IMRT_BEAM_COUNT],
    /// Linear attenuation coefficient $\beta$ ($\text{cm}^{-1}$).
    pub beta: f64,
    /// Target prescription dose $D_{\mathrm{Rx}}$ (Gy).
    pub prescription_gy: f64,
    /// Organ-at-risk dose limit $D_{\mathrm{lim}}$ (Gy).
    pub oar_limit_gy: f64,
}

/// Summary dosimetric metrics extracted from a 2D phantom dose grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImrtDoseMetrics {
    /// Mean dose inside the planning target volume (Gy).
    pub tumor_mean_gy: f64,
    /// Minimum dose inside the planning target volume (Gy).
    pub tumor_min_gy: f64,
    /// Maximum dose inside the planning target volume (Gy).
    pub tumor_max_gy: f64,
    /// Peak OAR dose (Gy) and its `(x, y)` cm coordinate.
    pub oar_max_gy: (f64, [f64; 2]),
    /// Global phantom peak dose (Gy) and its `(x, y)` cm coordinate.
    pub global_max_gy: (f64, [f64; 2]),
}

/// Parameters controlling one 4D respiratory tissue-shifted dose accumulation step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Imrt4dStepParams {
    /// Internal lateral tissue shift $\Delta x$ (cm) relative to planning exhale.
    pub shift_cm: f64,
    /// LINAC fluence scaling factor from beam loading energy.
    pub fluence_scale: f64,
    /// Whether the radiation beam is actively gated on during this step.
    pub beam_on: bool,
    /// Reciprocal gated step count $1 / N_{\mathrm{gated}}$ (0 when `!beam_on`).
    pub inv_g: f64,
    /// Reciprocal ungated step count $1 / N_{\mathrm{ungated}}$.
    pub inv_u: f64,
}

/// Converts a `0..64` IMRT grid index to physical phantom coordinates in `[-10.0, 10.0]` cm.
///
/// # Mathematical Formulation
/// Maps integer voxel index $i \in [0, N-1]$ to cell-centered coordinate
/// $c(i) = (i + \tfrac{1}{2}) \frac{L}{N} - \frac{L}{2}$ where $L = 20\text{ cm}$ and $N = 64$.
///
/// # Arguments
/// * `index` - Grid coordinate index along either phantom axis.
///
/// # Returns
/// Cell-centered coordinate in centimeters.
///
/// # Edge Cases & Diagnostics
/// Pure arithmetic without panics; indices outside `0..64` extrapolate linearly.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn voxel_coord_cm(index: usize) -> f64 {
    let step = IMRT_PHANTOM_SIZE_CM / IMRT_GRID_DIM as f64;
    (index as f64 + 0.5) * step - 0.5 * IMRT_PHANTOM_SIZE_CM
}

/// Populates unit-weight directional `ExponentialKernel` beam columns, sums weighted voxel
/// doses, and evaluates the quadratic inverse-planning objective cost in place.
///
/// # Mathematical Formulation
/// For each beam $b \in \{0,\dots,3\}$ at gantry angle $\theta_b$, computes
/// $K_{b,i} = A \frac{e^{-\beta r_{b,i}}}{r_{b,i}^2} \exp\!\left(-\frac{d_{\perp,b,i}^2}{2\sigma^2}\right)$,
/// forms $D_i = \sum_b \max(w_b, 0) K_{b,i}$, and evaluates `calculate_cost`.
///
/// # Arguments
/// * `params` - Beam angles, weights, attenuation $\beta$, and dose targets.
/// * `tumor_indices` - Flattened voxel indices belonging to the PTV.
/// * `organ_indices` - Flattened voxel indices belonging to the OAR.
/// * `unit_beams` - Preallocated `4 x 4096` unit-beam dose matrix populated in place.
/// * `dose_vec` - Preallocated `4096`-element total dose vector populated in place.
///
/// # Returns
/// Quadratic IMRT objective cost $J(D)$.
///
/// # Edge Cases & Diagnostics
/// Clamps $\beta \in [0.01, 5.0]$ and source distance $r \ge 2.0\text{ cm}$; performs zero heap
/// allocations when `dose_vec` already has length `IMRT_VOXEL_COUNT`.
#[verified_engine::verified]
pub fn populate_imrt_beams_and_cost(
    params: &ImrtPlanParams,
    tumor_indices: &[usize],
    organ_indices: &[usize],
    unit_beams: &mut [[f64; IMRT_VOXEL_COUNT]; IMRT_BEAM_COUNT],
    dose_vec: &mut DVector<f64>,
) -> f64 {
    let clean_beta = params.beta.clamp(0.01, 5.0);
    let amp =
        IMRT_ISOCENTER_GY_PER_WEIGHT * IMRT_SAD_CM * IMRT_SAD_CM * (clean_beta * IMRT_SAD_CM).exp();
    let kernel = ExponentialKernel::new(amp, clean_beta);
    dose_vec.fill(0.0);
    for (b, beam_col) in unit_beams.iter_mut().enumerate() {
        let (sin_t, cos_t) = params.angles_deg[b].to_radians().sin_cos();
        let (src_x, src_y, w_b) = (
            IMRT_SAD_CM * cos_t,
            IMRT_SAD_CM * sin_t,
            params.weights[b].max(0.0),
        );
        for y in 0..IMRT_GRID_DIM {
            let py = voxel_coord_cm(y);
            for x in 0..IMRT_GRID_DIM {
                let px = voxel_coord_cm(x);
                let r_src = ((px - src_x).hypot(py - src_y)).max(2.0);
                let depth_term = kernel.value_at(r_src).unwrap_or(0.0);
                let d_perp = -px * sin_t + py * cos_t;
                let lat_term = (-0.5 * (d_perp / IMRT_BEAM_SIGMA_CM).powi(2)).exp();
                let unit_val = depth_term * lat_term;
                let idx = flatten_2d_index(x, y, IMRT_GRID_DIM);
                beam_col[idx] = unit_val;
                dose_vec[idx] += w_b * unit_val;
            }
        }
    }
    calculate_cost(
        dose_vec,
        tumor_indices,
        organ_indices,
        params.prescription_gy,
        params.oar_limit_gy,
        IMRT_COST_ALPHA,
        IMRT_COST_BETA_OAR,
    )
}

/// Summarizes PTV mean/min/max dose, peak OAR dose + location, and global peak dose + location.
///
/// # Mathematical Formulation
/// Evaluates $\bar{D}_{\text{PTV}} = \frac{1}{|T|}\sum_{i\in T} D_i$,
/// $\min_{i\in T} D_i$, $\max_{i\in T} D_i$, $\max_{i\in O} D_i$, and $\max_i D_i$
/// with cell-centered `(x, y)` coordinates in centimeters.
///
/// # Arguments
/// * `dose` - Flattened `64 x 64` voxel dose slice (Gy).
/// * `tumor_indices` - Flattened PTV voxel indices.
/// * `organ_indices` - Flattened OAR voxel indices.
///
/// # Returns
/// [`ImrtDoseMetrics`] summary structure.
///
/// # Edge Cases & Diagnostics
/// Returns zero PTV mean/min/max when `tumor_indices` is empty; zero heap allocations.
#[must_use]
#[verified_engine::verified]
pub fn summarize_imrt_dose(
    dose: &[f64],
    tumor_indices: &[usize],
    organ_indices: &[usize],
) -> ImrtDoseMetrics {
    let mut tumor_sum = 0.0;
    let mut tumor_min = f64::INFINITY;
    let mut tumor_max = 0.0_f64;
    for &idx in tumor_indices {
        let d = dose[idx];
        tumor_sum += d;
        tumor_min = tumor_min.min(d);
        tumor_max = tumor_max.max(d);
    }
    let tumor_mean_gy = if tumor_indices.is_empty() {
        tumor_min = 0.0;
        0.0
    } else {
        tumor_sum / tumor_indices.len() as f64
    };
    let mut oar_max = (0.0_f64, IMRT_OAR_CENTER);
    for &idx in organ_indices {
        let d = dose[idx];
        if d > oar_max.0 {
            oar_max = (
                d,
                [
                    voxel_coord_cm(idx % IMRT_GRID_DIM),
                    voxel_coord_cm(idx / IMRT_GRID_DIM),
                ],
            );
        }
    }
    let mut global_max = (0.0_f64, [0.0_f64, 0.0_f64]);
    for y in 0..IMRT_GRID_DIM {
        for x in 0..IMRT_GRID_DIM {
            let d = dose[flatten_2d_index(x, y, IMRT_GRID_DIM)];
            if d > global_max.0 {
                global_max = (d, [voxel_coord_cm(x), voxel_coord_cm(y)]);
            }
        }
    }
    ImrtDoseMetrics {
        tumor_mean_gy,
        tumor_min_gy: tumor_min,
        tumor_max_gy: tumor_max,
        oar_max_gy: oar_max,
        global_max_gy: global_max,
    }
}

/// Computes one projected gradient-descent weight update for the 4-beam IMRT objective.
///
/// # Mathematical Formulation
/// Computes exact gradient $g_b = \partial J / \partial w_b$ and diagonal curvature bound
/// $h_{\max} = \max_b \sum_{i} 2 c_i K_{b,i}^2$, then applies `optimization::update_weights`
/// with step size $\eta = 0.65 / h_{\max}$ and clamps weights into `[0, 10]`.
///
/// # Arguments
/// * `unit_beams` - Precomputed `4 x 4096` unit-weight beam dose columns.
/// * `dose` - Current `4096`-element planned dose slice.
/// * `tumor_indices` - PTV voxel indices.
/// * `organ_indices` - OAR voxel indices.
/// * `params` - Current beam weights and clinical dose targets.
///
/// # Returns
/// Updated clamped 4-beam weight array.
///
/// # Edge Cases & Diagnostics
/// Guards diagonal curvature with a `1e-6` floor to prevent division by zero.
#[must_use]
#[verified_engine::verified]
pub fn one_step_imrt_weight_hint(
    unit_beams: &[[f64; IMRT_VOXEL_COUNT]; IMRT_BEAM_COUNT],
    dose: &[f64],
    tumor_indices: &[usize],
    organ_indices: &[usize],
    params: &ImrtPlanParams,
) -> [f64; IMRT_BEAM_COUNT] {
    let mut grad = [0.0_f64; IMRT_BEAM_COUNT];
    let mut diag_hess = 1e-6_f64;
    for (b, grad_slot) in grad.iter_mut().enumerate() {
        let beam_k = &unit_beams[b];
        let (mut g_b, mut h_b) = (0.0, 0.0);
        for &idx in tumor_indices {
            let k_bi = beam_k[idx];
            g_b += 2.0 * IMRT_COST_ALPHA * (dose[idx] - params.prescription_gy) * k_bi;
            h_b += 2.0 * IMRT_COST_ALPHA * k_bi * k_bi;
        }
        for &idx in organ_indices {
            let (d_i, k_bi) = (dose[idx], beam_k[idx]);
            if d_i > params.oar_limit_gy {
                g_b += 2.0 * IMRT_COST_BETA_OAR * (d_i - params.oar_limit_gy) * k_bi;
            }
            h_b += 2.0 * IMRT_COST_BETA_OAR * k_bi * k_bi;
        }
        *grad_slot = g_b;
        diag_hess = diag_hess.max(h_b);
    }
    let lr = 0.65 / diag_hess;
    core::array::from_fn(|b| (params.weights[b] - lr * grad[b]).clamp(0.0, 10.0))
}

/// Bilinearly samples a `64 x 64` room-fixed IMRT dose grid at `(x_cm, y_cm)`.
///
/// # Mathematical Formulation
/// Converts physical coordinates `(x_cm, y_cm)` to continuous grid coordinates `(f_x, f_y)`
/// clamped to `[0, N-1]^2` and evaluates standard tensor-product bilinear interpolation across
/// the four enclosing voxel centers.
///
/// # Arguments
/// * `static_dose` - Flattened `64 x 64` room-fixed dose array.
/// * `x_cm` - Horizontal query coordinate in centimeters.
/// * `y_cm` - Vertical query coordinate in centimeters.
///
/// # Returns
/// Interpolated dose value in Gray (Gy).
///
/// # Edge Cases & Diagnostics
/// Coordinates outside `[-10, 10]` cm clamp to boundary voxel centers; zero heap allocations.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn sample_static_dose_bilinear(static_dose: &[f64], x_cm: f64, y_cm: f64) -> f64 {
    let step = IMRT_PHANTOM_SIZE_CM / IMRT_GRID_DIM as f64;
    let max_f = (IMRT_GRID_DIM - 1) as f64;
    let fx = (((x_cm + 0.5 * IMRT_PHANTOM_SIZE_CM) / step) - 0.5).clamp(0.0, max_f);
    let fy = (((y_cm + 0.5 * IMRT_PHANTOM_SIZE_CM) / step) - 0.5).clamp(0.0, max_f);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(IMRT_GRID_DIM - 1);
    let y1 = (y0 + 1).min(IMRT_GRID_DIM - 1);
    let tx = fx - (x0 as f64);
    let ty = fy - (y0 as f64);

    let d00 = static_dose[flatten_2d_index(x0, y0, IMRT_GRID_DIM)];
    let d10 = static_dose[flatten_2d_index(x1, y0, IMRT_GRID_DIM)];
    let d01 = static_dose[flatten_2d_index(x0, y1, IMRT_GRID_DIM)];
    let d11 = static_dose[flatten_2d_index(x1, y1, IMRT_GRID_DIM)];
    let bottom = d00 + tx * (d10 - d00);
    let top = d01 + tx * (d11 - d01);
    bottom + ty * (top - bottom)
}

/// Accumulates one 4D respiratory tissue-shifted dose step into `gated` and `ungated` grids.
///
/// # Mathematical Formulation
/// For each tissue-fixed voxel `(x, y)`, samples the room-fixed dose at `(x - \Delta x, y)`,
/// scales by LINAC fluence factor $s$, and updates running averages
/// $\bar{D}_k = \bar{D}_{k-1} + (s D_{\text{inst}} - \bar{D}_{k-1}) / k$.
///
/// # Arguments
/// * `static_dose` - Flattened `64 x 64` room-fixed planned dose slice.
/// * `gated` - Mutable `64 x 64` gated cumulative dose slice.
/// * `ungated` - Mutable `64 x 64` ungated cumulative dose slice.
/// * `params` - Shift, fluence scale, gating flag, and reciprocal step counts.
///
/// # Returns
/// Updates `ungated` (and `gated` when `params.beam_on`) in place.
///
/// # Edge Cases & Diagnostics
/// Zero heap allocations; all coordinates clamp smoothly inside `sample_static_dose_bilinear`.
#[verified_engine::verified]
pub fn step_shifted_imrt_voxels(
    static_dose: &[f64],
    gated: &mut [f64],
    ungated: &mut [f64],
    params: Imrt4dStepParams,
) {
    for y in 0..IMRT_GRID_DIM {
        let y_room = voxel_coord_cm(y);
        for x in 0..IMRT_GRID_DIM {
            let x_room = voxel_coord_cm(x) - params.shift_cm;
            let inst =
                params.fluence_scale * sample_static_dose_bilinear(static_dose, x_room, y_room);
            let idx = flatten_2d_index(x, y, IMRT_GRID_DIM);
            ungated[idx] += (inst - ungated[idx]) * params.inv_u;
            if params.beam_on {
                gated[idx] += (inst - gated[idx]) * params.inv_g;
            }
        }
    }
}
