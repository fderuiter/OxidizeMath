//! Synthetic T1 cortical MRI phantom generation, Potts MRF gray-matter posterior sampling,
//! and multi-subject general linear model (GLM) cohort contrast evaluation.
// [cite:freesurfer]

use super::{GlmDesignQr, MriVolume, Surface, TissueClass, mrf_voxel_posteriors};
use engine_linalg::nalgebra::{DMatrix, DVector, Vector3};
use oxidize_core::rng::{BASE_SEED, OxidizeRng, sample_closed_open};
use std::f64::consts::TAU;

/// Synthetic T1 MRI volume dimensions (`16 x 16 x 16` voxels).
pub const CORTICAL_MRI_DIMS: [usize; 3] = [16, 16, 16];
/// Physical origin `(x, y, z)` in millimeters of the synthetic cortical MRI volume.
pub const CORTICAL_MRI_ORIGIN_MM: [f64; 3] = [-45.0, -45.0, -45.0];
/// Isotropic voxel spacing in millimeters for the synthetic cortical MRI volume.
pub const CORTICAL_MRI_VOXEL_MM: f64 = 6.0;
/// Ellipsoidal hemisphere semi-axes `(a, b, c)` in millimeters.
pub const CORTICAL_SEMI_AXES_MM: [f64; 3] = [21.0, 27.0, 19.5];

/// Evaluates the synthetic gyral folding height and localized cortical atrophy focus at `(u, v)`.
///
/// # Mathematical Formulation
/// Computes latitude envelope $\sin^2 v$, multi-harmonic gyral modulation, and Gaussian
/// atrophy focus $\exp(-2.6(\sin^2(u - 2.15) + (v - 1.55)^2))\sin^2 v$.
///
/// # Arguments
/// * `u` - Azimuthal angle in radians.
/// * `v` - Polar angle in radians.
///
/// # Returns
/// Tuple `(gyral_fold, atrophy_focus)`.
///
/// # Edge Cases & Diagnostics
/// Smooth, finite, and zero-allocation for all finite `(u, v)`.
#[must_use]
#[verified_engine::verified]
pub fn gyral_and_atrophy_pattern(u: f64, v: f64) -> (f64, f64) {
    let lat = v.sin().powi(2);
    let gyral = 0.48 * (3.0 * u + 1.35 * v.cos()).cos()
        + 0.32 * (5.0 * u - 2.15 * v).sin()
        + 0.20 * (2.0 * u + 3.4 * v).cos();
    let du = (u - 2.15).sin();
    let dv = v - 1.55;
    let atrophy_focus = (-2.6 * (du * du + dv * dv)).exp() * lat;
    (lat * gyral, atrophy_focus)
}

/// Returns the canonical 3-class T1-weighted MRI tissue model `[CSF, GM, WM]`.
///
/// # Mathematical Formulation
/// Defines Gaussian intensity priors $(\mu_k, \sigma_k, \pi_k)$ for CSF `(30, 11, 0.45)`,
/// Gray Matter `(75, 11, 0.25)`, and White Matter `(110, 11, 0.30)`.
///
/// # Arguments
/// None.
///
/// # Returns
/// Three-element array of [`TissueClass`] descriptors.
///
/// # Edge Cases & Diagnostics
/// Prior weights sum to `1.0` and all standard deviations are strictly positive.
#[must_use]
#[verified_engine::verified]
pub fn default_t1_tissue_classes() -> [TissueClass; 3] {
    [
        TissueClass::new(30.0, 11.0, 0.45),
        TissueClass::new(75.0, 11.0, 0.25),
        TissueClass::new(110.0, 11.0, 0.30),
    ]
}

fn sample_voxel_noise(rng: &mut OxidizeRng) -> f64 {
    let sum3 = sample_closed_open::<f64, _>(rng)
        + sample_closed_open::<f64, _>(rng)
        + sample_closed_open::<f64, _>(rng);
    (sum3 - 1.5) * 2.0
}

/// Synthesizes a deterministic `16 x 16 x 16` T1-weighted cortical MRI volume and ground-truth labels.
///
/// # Mathematical Formulation
/// Evaluates the signed distance from a folded ellipsoidal white-matter boundary, assigns
/// labels `{0: CSF, 1: GM, 2: WM}` with clean T1 intensities `{30, 75, 110}`, and adds
/// deterministic triangular-approx Gaussian noise scaled by `noise_level`.
///
/// # Arguments
/// * `sulcal_amp_mm` - Sulcal folding amplitude (mm).
/// * `base_thick_mm` - Baseline cortical thickness (mm).
/// * `noise_level` - Additive voxel intensity noise amplitude.
///
/// # Returns
/// Tuple `(volume, ground_truth_labels)`.
///
/// # Edge Cases & Diagnostics
/// Clamps noisy voxel intensities to `[2.0, 160.0]` and uses deterministic `BASE_SEED` stream 7.
#[must_use]
#[verified_engine::verified(
    alloc_ok = "returns newly synthesized 16^3 MRI volume and label buffer"
)]
pub fn synthesize_cortical_mri_and_truth(
    sulcal_amp_mm: f64,
    base_thick_mm: f64,
    noise_level: f64,
) -> (MriVolume, Vec<u8>) {
    let total = CORTICAL_MRI_DIMS[0] * CORTICAL_MRI_DIMS[1] * CORTICAL_MRI_DIMS[2];
    let mut voxels = Vec::with_capacity(total);
    let mut truth = Vec::with_capacity(total);
    let mut rng = OxidizeRng::new(BASE_SEED).with_stream(7);

    for iz in 0..CORTICAL_MRI_DIMS[2] {
        for iy in 0..CORTICAL_MRI_DIMS[1] {
            for ix in 0..CORTICAL_MRI_DIMS[0] {
                let pos = Vector3::new(
                    CORTICAL_MRI_ORIGIN_MM[0] + ix as f64 * CORTICAL_MRI_VOXEL_MM,
                    CORTICAL_MRI_ORIGIN_MM[1] + iy as f64 * CORTICAL_MRI_VOXEL_MM,
                    CORTICAL_MRI_ORIGIN_MM[2] + iz as f64 * CORTICAL_MRI_VOXEL_MM,
                );
                let norm_ellip = Vector3::new(
                    pos.x / CORTICAL_SEMI_AXES_MM[0],
                    pos.y / CORTICAL_SEMI_AXES_MM[1],
                    pos.z / CORTICAL_SEMI_AXES_MM[2],
                );
                let r_norm = norm_ellip.norm();
                let v = if r_norm > 1e-9 {
                    (norm_ellip.z / r_norm).clamp(-1.0, 1.0).acos()
                } else {
                    0.0
                };
                let u = norm_ellip.y.atan2(norm_ellip.x).rem_euclid(TAU);
                let (fold, _) = gyral_and_atrophy_pattern(u, v);
                let signed_dist_mm = (r_norm - 1.0) * 22.5 - sulcal_amp_mm * fold;
                let ribbon_mm = (base_thick_mm * 4.2).max(9.5);
                let (label, clean_t1) = if signed_dist_mm < 0.0 {
                    (2_u8, 110.0)
                } else if signed_dist_mm <= ribbon_mm {
                    (1_u8, 75.0)
                } else {
                    (0_u8, 30.0)
                };
                truth.push(label);
                let noisy =
                    (clean_t1 + noise_level * sample_voxel_noise(&mut rng)).clamp(2.0, 160.0);
                voxels.push(noisy);
            }
        }
    }
    let vol = MriVolume {
        dims: CORTICAL_MRI_DIMS,
        origin: CORTICAL_MRI_ORIGIN_MM,
        voxel_size: CORTICAL_MRI_VOXEL_MM,
        intensities: voxels,
    };
    (vol, truth)
}

/// Counts 6-connected neighbor tissue labels `{0, 1, 2}` around voxel `ijk`.
///
/// # Mathematical Formulation
/// Tallies $n_k = \sum_{j \in \mathcal{N}_6(i)} \mathbb{I}(L_j = k)$ for $k \in \{0, 1, 2\}$.
///
/// # Arguments
/// * `dims` - Volume dimensions `[nx, ny, nz]`.
/// * `labels` - Flattened 3D label slice in row-major `(z, y, x)` order.
/// * `ijk` - Query voxel coordinates `[ix, iy, iz]`.
///
/// # Returns
/// Three-element array of neighbor counts per tissue class.
///
/// # Edge Cases & Diagnostics
/// Respects volume boundaries without wrapping; ignores any label $\ge 3$.
#[must_use]
#[verified_engine::verified]
pub fn neighbor_label_counts(dims: [usize; 3], labels: &[u8], ijk: [usize; 3]) -> [u8; 3] {
    let [nx, ny, nz] = dims;
    let [ix, iy, iz] = ijk;
    let mut counts = [0_u8; 3];
    let mut add = |x: usize, y: usize, z: usize| {
        let k = usize::from(labels[(z * ny + y) * nx + x]);
        if k < 3 {
            counts[k] = counts[k].saturating_add(1);
        }
    };
    if ix > 0 {
        add(ix - 1, iy, iz);
    }
    if ix + 1 < nx {
        add(ix + 1, iy, iz);
    }
    if iy > 0 {
        add(ix, iy - 1, iz);
    }
    if iy + 1 < ny {
        add(ix, iy + 1, iz);
    }
    if iz > 0 {
        add(ix, iy, iz - 1);
    }
    if iz + 1 < nz {
        add(ix, iy, iz + 1);
    }
    counts
}

/// Samples Potts MRF gray-matter posterior probabilities at mid-cortical ribbon vertices.
///
/// # Mathematical Formulation
/// For each paired vertex `(w, p)`, evaluates midpoint $m = \tfrac{1}{2}(w + p)$, trilinearly
/// samples intensity $I(m)$ from `volume`, counts 6-connected neighbor labels, and invokes
/// `mrf_voxel_posteriors` to extract class-1 (gray matter) posterior probability.
///
/// # Arguments
/// * `white` - Inner white-matter cortical surface mesh.
/// * `pial` - Outer pial cortical surface mesh.
/// * `volume` - Structural T1 MRI volume.
/// * `labels` - Segmented 3D voxel labels.
/// * `potts_beta` - Spatial smoothness coupling parameter $\beta \ge 0$.
///
/// # Returns
/// Vector of per-vertex gray-matter posterior probabilities in `[0, 1]`.
///
/// # Edge Cases & Diagnostics
/// Clamps nearest-voxel indices to volume bounds; pairs up to `min(white.len(), pial.len())`.
#[must_use]
#[verified_engine::verified]
pub fn sample_gm_posteriors_on_cortex(
    white: &Surface,
    pial: &Surface,
    volume: &MriVolume,
    labels: &[u8],
    potts_beta: f64,
) -> Vec<f64> {
    let classes = default_t1_tissue_classes();
    let [nx, ny, nz] = volume.dims;
    let mut post = [0.0_f64; 3];
    white
        .vertices
        .iter()
        .zip(&pial.vertices)
        .map(|(w, p)| {
            let mid = [
                0.5 * (w[0] + p[0]),
                0.5 * (w[1] + p[1]),
                0.5 * (w[2] + p[2]),
            ];
            let to_idx = |coord: f64, orig: f64, dim: usize| -> usize {
                (((coord - orig) / volume.voxel_size).round() as isize).clamp(0, dim as isize - 1)
                    as usize
            };
            let ix = to_idx(mid[0], volume.origin[0], nx);
            let iy = to_idx(mid[1], volume.origin[1], ny);
            let iz = to_idx(mid[2], volume.origin[2], nz);
            let counts = neighbor_label_counts(volume.dims, labels, [ix, iy, iz]);
            let intensity = volume.sample_trilinear(&mid);
            let _ = mrf_voxel_posteriors(intensity, &classes, &counts, potts_beta, &mut post);
            post[1]
        })
        .collect()
}

fn build_cohort_design_matrix(ages: &[f64], collinear_design: bool) -> DMatrix<f64> {
    let mut x_rows = Vec::with_capacity(ages.len() * 3);
    for (s, &age) in ages.iter().enumerate() {
        let is_patient = if s >= 4 { 1.0 } else { 0.0 };
        let third_col = if collinear_design {
            2.0 * is_patient
        } else {
            age
        };
        x_rows.extend_from_slice(&[1.0, is_patient, third_col]);
    }
    DMatrix::from_row_slice(ages.len(), 3, &x_rows)
}

/// Evaluates a vertex-wise 8-subject GLM atrophy contrast $t$-map using `GlmDesignQr`.
///
/// # Mathematical Formulation
/// Solves ordinary least squares $\hat{\beta} = (X^\top X)^{-1} X^\top y$ via QR factorization
/// for 4 controls and 4 patients with age covariate, then computes the contrast $t$-statistic
/// $t = c^\top \hat{\beta} / \sqrt{\hat{\sigma}^2 c^\top (X^\top X)^{-1} c}$ for $c = [0, -1, 0]^\top$.
///
/// # Arguments
/// * `thickness_mm` - Baseline per-vertex cortical thickness (mm).
/// * `atrophy_weights` - Per-vertex spatial atrophy focus weights.
/// * `atrophy_effect_mm` - Patient group cortical thinning magnitude (mm).
/// * `collinear_design` - When `true`, injects a rank-deficient collinear third predictor.
///
/// # Returns
/// Tuple `(t_map, peak_abs_t, singular_warning)`.
///
/// # Edge Cases & Diagnostics
/// Returns a zero `t_map` and diagnostic warning string when $X^\top X$ is singular.
#[must_use]
#[verified_engine::verified(alloc_ok = "returns per-vertex GLM t-statistic map")]
pub fn evaluate_cohort_glm(
    thickness_mm: &[f64],
    atrophy_weights: &[f64],
    atrophy_effect_mm: f64,
    collinear_design: bool,
) -> (Vec<f64>, f64, Option<String>) {
    let ages = [-1.2, -0.4, 0.3, 1.1, -0.9, -0.2, 0.5, 1.0];
    let n_subj = ages.len();
    let x = build_cohort_design_matrix(&ages, collinear_design);
    let singular_msg = "GLM design matrix XᵀX is singular (collinear predictors): t-statistic contrast cannot be estimated.";
    let Ok(design_qr) = GlmDesignQr::try_new(&x) else {
        return (
            vec![0.0; thickness_mm.len()],
            0.0,
            Some(singular_msg.to_string()),
        );
    };
    let contrast = DVector::from_vec(vec![0.0, -1.0, 0.0]);
    let subj_jitter = [-0.09, 0.06, -0.04, 0.07, -0.08, 0.05, 0.09, -0.06];
    let dof = (n_subj - 3) as f64;

    let mut t_map = Vec::with_capacity(thickness_mm.len());
    let mut peak_abs = 0.0_f64;
    for (idx, (&base_t, &w)) in thickness_mm.iter().zip(atrophy_weights).enumerate() {
        let phase = ((idx % 7) as f64 - 3.0) * 0.012;
        let y = DVector::from_fn(n_subj, |s, _| {
            let group_loss = if s >= 4 { atrophy_effect_mm * w } else { 0.0 };
            (base_t - group_loss - 0.06 * ages[s] + subj_jitter[s] + phase * (s as f64 - 3.5))
                .max(0.5)
        });
        let Ok(beta) = design_qr.estimate_beta(&y) else {
            return (
                vec![0.0; thickness_mm.len()],
                0.0,
                Some(singular_msg.to_string()),
            );
        };
        let resid = &y - &x * &beta;
        let sigma2 = (resid.norm_squared() / dof).max(1e-12);
        let Ok(t_val) = design_qr.t_statistic(&contrast, &beta, sigma2) else {
            return (
                vec![0.0; thickness_mm.len()],
                0.0,
                Some(singular_msg.to_string()),
            );
        };
        peak_abs = peak_abs.max(t_val.abs());
        t_map.push(t_val);
    }
    (t_map, peak_abs, None)
}
