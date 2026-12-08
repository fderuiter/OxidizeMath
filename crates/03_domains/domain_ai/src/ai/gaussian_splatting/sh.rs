// [cite:gaussian_splatting]
use super::projection::{
    SplatCameraProjection, ewa_low_pass_covariance, project_single_gaussian, push_bounded_closest,
    sanitize_scale_multiplier,
};
use super::structs::{Gaussian2D, Scene};
use engine_linalg::nalgebra::Vector3;

/// Number of real Spherical Harmonics coefficients for degrees 0 through 3 ($(3 + 1)^2 = 16$).
pub const SH_NUM_COEFFS: usize = 16;

/// Degree-0 real SH normalization constant $C_0 = \frac{1}{2\sqrt{\pi}}$.
pub const SH_C0: f64 = 0.282_094_791_773_878_14;

/// Degree-1 real SH normalization constant $C_1 = \sqrt{\frac{3}{4\pi}}$.
pub const SH_C1: f64 = 0.488_602_511_902_919_9;

/// Degree-2 real SH normalization constants.
pub const SH_C2: [f64; 5] = [
    1.092_548_430_592_079_2,
    -1.092_548_430_592_079_2,
    0.315_391_565_252_520_05,
    -1.092_548_430_592_079_2,
    0.546_274_215_296_039_6,
];

/// Degree-3 real SH normalization constants.
pub const SH_C3: [f64; 7] = [
    -0.590_043_589_926_643_5,
    2.890_611_442_640_554,
    -0.457_045_799_464_465_8,
    0.373_176_332_590_115_4,
    -0.457_045_799_464_465_8,
    1.445_305_721_320_277,
    -0.590_043_589_926_643_5,
];

/// Real Spherical Harmonics RGB radiance coefficients up to degree 3 (16 bands $\times$ 3 channels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphericalHarmonics {
    /// RGB coefficients `[band][channel]` ordered by standard $(l, m)$ indexing for $l \in \{0, 1, 2, 3\}$.
    pub coeffs: [[f64; 3]; SH_NUM_COEFFS],
}

impl Default for SphericalHarmonics {
    fn default() -> Self {
        Self {
            coeffs: [[0.0; 3]; SH_NUM_COEFFS],
        }
    }
}

#[verified_engine::verified]
fn normalize_view_dir(dir: &Vector3<f64>) -> Option<(Vector3<f64>, f64)> {
    if !dir.iter().all(|v| v.is_finite()) {
        return None;
    }
    let norm = dir.norm();
    if !norm.is_finite() || norm <= 1e-12 {
        return None;
    }
    Some((dir / norm, norm))
}

#[verified_engine::verified]
fn fill_basis_deg2_deg3(u: &Vector3<f64>, degree: usize, basis: &mut [f64; SH_NUM_COEFFS]) {
    let (x, y, z) = (u.x, u.y, u.z);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    if degree >= 2 {
        basis[4] = SH_C2[0] * x * y;
        basis[5] = SH_C2[1] * y * z;
        basis[6] = SH_C2[2] * (2.0 * zz - xx - yy);
        basis[7] = SH_C2[3] * x * z;
        basis[8] = SH_C2[4] * (xx - yy);
    }
    if degree >= 3 {
        basis[9] = SH_C3[0] * y * (3.0 * xx - yy);
        basis[10] = SH_C3[1] * x * y * z;
        basis[11] = SH_C3[2] * y * (4.0 * zz - xx - yy);
        basis[12] = SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
        basis[13] = SH_C3[4] * x * (4.0 * zz - xx - yy);
        basis[14] = SH_C3[5] * z * (xx - yy);
        basis[15] = SH_C3[6] * x * (xx - 3.0 * yy);
    }
}

#[verified_engine::verified]
fn eval_basis_partials_deg1_deg2(
    u: &Vector3<f64>,
    degree: usize,
    d_basis: &mut [Vector3<f64>; SH_NUM_COEFFS],
) {
    let (x, y, z) = (u.x, u.y, u.z);
    if degree >= 1 {
        d_basis[1] = Vector3::new(0.0, -SH_C1, 0.0);
        d_basis[2] = Vector3::new(0.0, 0.0, SH_C1);
        d_basis[3] = Vector3::new(-SH_C1, 0.0, 0.0);
    }
    if degree >= 2 {
        d_basis[4] = Vector3::new(SH_C2[0] * y, SH_C2[0] * x, 0.0);
        d_basis[5] = Vector3::new(0.0, SH_C2[1] * z, SH_C2[1] * y);
        d_basis[6] = Vector3::new(-2.0 * SH_C2[2] * x, -2.0 * SH_C2[2] * y, 4.0 * SH_C2[2] * z);
        d_basis[7] = Vector3::new(SH_C2[3] * z, 0.0, SH_C2[3] * x);
        d_basis[8] = Vector3::new(2.0 * SH_C2[4] * x, -2.0 * SH_C2[4] * y, 0.0);
    }
}

#[verified_engine::verified]
fn eval_basis_partials_deg3(u: &Vector3<f64>, d_basis: &mut [Vector3<f64>; SH_NUM_COEFFS]) {
    let (x, y, z) = (u.x, u.y, u.z);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    d_basis[9] = Vector3::new(SH_C3[0] * 6.0 * x * y, SH_C3[0] * 3.0 * (xx - yy), 0.0);
    d_basis[10] = Vector3::new(SH_C3[1] * y * z, SH_C3[1] * x * z, SH_C3[1] * x * y);
    d_basis[11] = Vector3::new(
        SH_C3[2] * (-2.0 * x * y),
        SH_C3[2] * (4.0 * zz - xx - 3.0 * yy),
        SH_C3[2] * (8.0 * y * z),
    );
    d_basis[12] = Vector3::new(
        SH_C3[3] * (-6.0 * x * z),
        SH_C3[3] * (-6.0 * y * z),
        SH_C3[3] * (6.0 * zz - 3.0 * xx - 3.0 * yy),
    );
    d_basis[13] = Vector3::new(
        SH_C3[4] * (4.0 * zz - 3.0 * xx - yy),
        SH_C3[4] * (-2.0 * x * y),
        SH_C3[4] * (8.0 * x * z),
    );
    d_basis[14] = Vector3::new(
        SH_C3[5] * (2.0 * x * z),
        SH_C3[5] * (-2.0 * y * z),
        SH_C3[5] * (xx - yy),
    );
    d_basis[15] = Vector3::new(SH_C3[6] * 3.0 * (xx - yy), SH_C3[6] * (-6.0 * x * y), 0.0);
}

impl SphericalHarmonics {
    /// Constructs a degree-0 (DC-only) [`SphericalHarmonics`] matching constant `rgb` radiance.
    #[verified_engine::verified]
    pub fn from_rgb(rgb: Vector3<f64>) -> Self {
        let mut sh = Self::default();
        sh.coeffs[0] = [
            (rgb.x - 0.5) / SH_C0,
            (rgb.y - 0.5) / SH_C0,
            (rgb.z - 0.5) / SH_C0,
        ];
        sh
    }

    /// Returns the number of active SH basis functions for `degree` (clamped to `0..=3`).
    #[verified_engine::verified]
    pub const fn active_coeff_count(degree: usize) -> usize {
        let d = if degree > 3 { 3 } else { degree };
        (d + 1) * (d + 1)
    }

    /// Evaluates real SH basis functions up to `degree` (clamped to `0..=3`) for `view_dir`.
    ///
    /// Returns zeros for degree $\ge 1$ if `view_dir` is non-finite or near-zero.
    #[verified_engine::verified]
    pub fn eval_basis(view_dir: &Vector3<f64>, degree: usize) -> [f64; SH_NUM_COEFFS] {
        let deg = degree.min(3);
        let mut basis = [0.0; SH_NUM_COEFFS];
        basis[0] = SH_C0;
        if deg == 0 {
            return basis;
        }
        let Some((u, _)) = normalize_view_dir(view_dir) else {
            return basis;
        };
        basis[1] = -SH_C1 * u.y;
        basis[2] = SH_C1 * u.z;
        basis[3] = -SH_C1 * u.x;
        if deg >= 2 {
            fill_basis_deg2_deg3(&u, deg, &mut basis);
        }
        basis
    }

    /// Evaluates view-dependent RGB radiance clamped to non-negative values:
    /// $\mathbf{c}(\mathbf{d}) = \max\bigl(\mathbf{0},\, 0.5 + \sum_{k=0}^{(L+1)^2-1} \mathbf{c}_k B_k(\hat{\mathbf{d}})\bigr)$.
    #[verified_engine::verified]
    pub fn evaluate(&self, view_dir: &Vector3<f64>, degree: usize) -> Vector3<f64> {
        let count = Self::active_coeff_count(degree);
        let basis = Self::eval_basis(view_dir, degree);
        let mut rgb = [0.5_f64; 3];
        for (coeff, &b) in self.coeffs[..count].iter().zip(basis[..count].iter()) {
            rgb[0] += coeff[0] * b;
            rgb[1] += coeff[1] * b;
            rgb[2] += coeff[2] * b;
        }
        Vector3::new(rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0))
    }

    /// Computes analytical backward gradients `(dL/d_coeffs, dL/d_view_dir)` for
    /// [`SphericalHarmonics::evaluate`] given upstream `d_loss_d_color`.
    #[verified_engine::verified]
    pub fn evaluate_backward(
        &self,
        view_dir: &Vector3<f64>,
        degree: usize,
        d_loss_d_color: &Vector3<f64>,
    ) -> (Self, Vector3<f64>) {
        if !d_loss_d_color.iter().all(|v| v.is_finite()) {
            return (Self::default(), Vector3::zeros());
        }
        let deg = degree.min(3);
        let count = Self::active_coeff_count(deg);
        let basis = Self::eval_basis(view_dir, deg);
        let mut raw = [0.5_f64; 3];
        for (coeff, &b) in self.coeffs[..count].iter().zip(basis[..count].iter()) {
            raw[0] += coeff[0] * b;
            raw[1] += coeff[1] * b;
            raw[2] += coeff[2] * b;
        }
        let d_raw = [
            if raw[0] > 0.0 { d_loss_d_color.x } else { 0.0 },
            if raw[1] > 0.0 { d_loss_d_color.y } else { 0.0 },
            if raw[2] > 0.0 { d_loss_d_color.z } else { 0.0 },
        ];
        let mut d_sh = Self::default();
        for (dst, &b) in d_sh.coeffs[..count].iter_mut().zip(basis[..count].iter()) {
            dst[0] = d_raw[0] * b;
            dst[1] = d_raw[1] * b;
            dst[2] = d_raw[2] * b;
        }
        if deg == 0 {
            return (d_sh, Vector3::zeros());
        }
        let Some((u, norm)) = normalize_view_dir(view_dir) else {
            return (d_sh, Vector3::zeros());
        };
        let mut d_basis = [Vector3::zeros(); SH_NUM_COEFFS];
        eval_basis_partials_deg1_deg2(&u, deg, &mut d_basis);
        if deg >= 3 {
            eval_basis_partials_deg3(&u, &mut d_basis);
        }
        let mut d_u = Vector3::zeros();
        for (coeff, db) in self.coeffs[1..count].iter().zip(d_basis[1..count].iter()) {
            let weight = d_raw[0] * coeff[0] + d_raw[1] * coeff[1] + d_raw[2] * coeff[2];
            d_u += db * weight;
        }
        let d_dir = (d_u - u * u.dot(&d_u)) / norm;
        (d_sh, d_dir)
    }
}

/// Projects `scene` with view-dependent [`SphericalHarmonics`] colors and custom `pixel_spacing`
/// into `out_splats` in-place, sorting front-to-back by depth with zero heap allocations when
/// `out_splats.capacity() > 0`.
#[verified_engine::verified]
pub fn project_scene_sh_with_pixel_spacing_into(
    scene: &Scene,
    sh_coeffs: &[SphericalHarmonics],
    sh_degree: usize,
    cam: &SplatCameraProjection,
    pixel_spacing: (f64, f64),
    out_splats: &mut Vec<Gaussian2D>,
) {
    out_splats.clear();
    let rot = cam.view_matrix.fixed_view::<3, 3>(0, 0);
    let trans = cam.view_matrix.fixed_view::<3, 1>(0, 3);
    let cam_pos = -(rot.transpose() * trans);
    let scale_factor = sanitize_scale_multiplier(cam.scale_multiplier);
    let ewa_filter = ewa_low_pass_covariance(pixel_spacing.0, pixel_spacing.1);
    let cap = out_splats.capacity();
    let mut heapified = false;
    for (idx, g) in scene.gaussians.iter().enumerate() {
        let color = if let Some(sh) = sh_coeffs.get(idx) {
            let view_dir = g.mean.coords - cam_pos;
            sh.evaluate(&view_dir, sh_degree)
        } else {
            g.color
        };
        if let Some(splat) = project_single_gaussian(g, color, cam, scale_factor, &ewa_filter) {
            push_bounded_closest(out_splats, cap, &mut heapified, splat);
        }
    }
    out_splats.sort_unstable_by(|a, b| a.depth.total_cmp(&b.depth));
}

/// Projects `scene` with view-dependent [`SphericalHarmonics`] colors into `out_splats` in-place
/// using canonical pixel-space `0.3` EWA dilation.
#[verified_engine::verified]
pub fn project_scene_sh_into(
    scene: &Scene,
    sh_coeffs: &[SphericalHarmonics],
    sh_degree: usize,
    cam: &SplatCameraProjection,
    out_splats: &mut Vec<Gaussian2D>,
) {
    project_scene_sh_with_pixel_spacing_into(
        scene,
        sh_coeffs,
        sh_degree,
        cam,
        (1.0, 1.0),
        out_splats,
    );
}
