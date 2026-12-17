// [cite:gaussian_splatting]
use super::projection::{
    NEAR_PLANE_Z, SplatCameraProjection, compute_jacobian, ewa_low_pass_covariance,
    invert_covariance_2d, project_covariance, sanitize_scale_multiplier,
};
use super::rendering::{MAX_SPLAT_ALPHA, TRANSMITTANCE_CUTOFF};
use super::structs::{Gaussian2D, Gaussian3D};
use engine_linalg::{
    Mat2 as Matrix2, Mat3 as Matrix3, Point2, Quat as Quaternion, Vec2 as Vector2, Vec3 as Vector3,
};

/// Analytical pixel-loss gradients with respect to a projected 2D Gaussian splat.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Gaussian2DGradient {
    /// Gradient $\partial \mathcal{L} / \partial \boldsymbol{\mu}_{\text{2D}}$.
    pub d_mean: Vector2<f64>,
    /// Symmetric gradient $\partial \mathcal{L} / \partial \text{conic}$.
    pub d_conic: Matrix2<f64>,
    /// Gradient $\partial \mathcal{L} / \partial \mathbf{c}$.
    pub d_color: Vector3<f64>,
    /// Gradient $\partial \mathcal{L} / \partial o$.
    pub d_opacity: f64,
}

/// Analytical gradients with respect to a 3D Gaussian's geometry parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Gaussian3DGradient {
    /// Gradient $\partial \mathcal{L} / \partial \boldsymbol{\mu}_{\text{3D}}$.
    pub d_mean: Vector3<f64>,
    /// Gradient $\partial \mathcal{L} / \partial \mathbf{s}$.
    pub d_scale: Vector3<f64>,
    /// Tangent-space gradient $\partial \mathcal{L} / \partial \mathbf{q}$ for unit quaternion `q`.
    pub d_quat: Quaternion<f64>,
}

#[verified_engine::verified]
fn eval_splat_terms(g: &Gaussian2D, point: &Point2<f64>) -> (f64, f64, f64, f64, f64) {
    if !point.x.is_finite()
        || !point.y.is_finite()
        || !g.mean.x.is_finite()
        || !g.mean.y.is_finite()
        || !g.opacity.is_finite()
        || g.opacity <= 0.0
    {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let a = g.conic[(0, 0)];
    let b = g.conic[(0, 1)];
    let c = g.conic[(1, 1)];
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let dx = point.x - g.mean.x;
    let dy = point.y - g.mean.y;
    let power = a * dx * dx + 2.0 * b * dx * dy + c * dy * dy;
    if !power.is_finite() || !(-16.0..=0.0).contains(&power) {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let exp_val = power.exp();
    let raw_alpha = g.opacity * exp_val;
    let alpha = raw_alpha.clamp(0.0, MAX_SPLAT_ALPHA);
    (dx, dy, exp_val, raw_alpha, alpha)
}

/// Computes analytical backward gradients for front-to-back alpha blending in reverse order
/// with zero heap allocations, writing into `out_grads`.
///
/// Saturated splats (`raw_alpha >= 0.99`) zero local opacity, mean, and conic gradients to avoid
/// singular division by `1.0 - alpha`.
#[verified_engine::verified]
pub fn blend_gaussians_backward_into(
    sorted_gaussians: &[Gaussian2D],
    pixel_coord: &Point2<f64>,
    d_loss_d_color: &Vector3<f64>,
    d_loss_d_alpha: f64,
    out_grads: &mut [Gaussian2DGradient],
) {
    for grad in out_grads.iter_mut() {
        *grad = Gaussian2DGradient::default();
    }
    if !d_loss_d_color.iter().all(|v| v.is_finite()) || !d_loss_d_alpha.is_finite() {
        return;
    }

    let mut t_final = 1.0;
    let mut active = 0usize;
    for (idx, g) in sorted_gaussians.iter().enumerate() {
        let (_, _, _, _, alpha) = eval_splat_terms(g, pixel_coord);
        if alpha <= 0.0 || !g.color.iter().all(|v| v.is_finite()) {
            continue;
        }
        t_final = (t_final * (1.0 - alpha)).clamp(0.0, 1.0);
        active = idx + 1;
        if t_final < TRANSMITTANCE_CUTOFF {
            break;
        }
    }

    let mut t_after = t_final;
    let mut tail_dot = 0.0;
    for idx in (0..active).rev() {
        let g = &sorted_gaussians[idx];
        let (dx, dy, exp_val, raw_alpha, alpha) = eval_splat_terms(g, pixel_coord);
        if alpha <= 0.0 || !g.color.iter().all(|v| v.is_finite()) {
            continue;
        }
        let one_minus_alpha = (1.0 - alpha).max(1e-6);
        let t_i = (t_after / one_minus_alpha).clamp(0.0, 1.0);
        let color_dot = d_loss_d_color.dot(&g.color);
        let d_alpha = t_i * color_dot - tail_dot / one_minus_alpha
            + d_loss_d_alpha * t_final / one_minus_alpha;

        if let Some(slot) = out_grads.get_mut(idx) {
            slot.d_color = d_loss_d_color * (alpha * t_i);
            if raw_alpha > 0.0 && raw_alpha < MAX_SPLAT_ALPHA {
                slot.d_opacity = d_alpha * exp_val;
                let d_power = d_alpha * alpha;
                let a = g.conic[(0, 0)];
                let b = g.conic[(0, 1)];
                let c = g.conic[(1, 1)];
                slot.d_mean = Vector2::new(
                    -2.0 * d_power * (a * dx + b * dy),
                    -2.0 * d_power * (b * dx + c * dy),
                );
                slot.d_conic = Matrix2::new(
                    d_power * dx * dx,
                    d_power * dx * dy,
                    d_power * dx * dy,
                    d_power * dy * dy,
                );
            }
        }
        tail_dot += color_dot * alpha * t_i;
        t_after = t_i;
    }
}

/// Computes analytical backward gradients for front-to-back alpha blending, returning a `Vec`
/// of per-splat [`Gaussian2DGradient`] entries aligned with `sorted_gaussians`.
#[verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn blend_gaussians_backward(
    sorted_gaussians: &[Gaussian2D],
    pixel_coord: &Point2<f64>,
    d_loss_d_color: &Vector3<f64>,
    d_loss_d_alpha: f64,
) -> Vec<Gaussian2DGradient> {
    let mut out = vec![Gaussian2DGradient::default(); sorted_gaussians.len()];
    blend_gaussians_backward_into(
        sorted_gaussians,
        pixel_coord,
        d_loss_d_color,
        d_loss_d_alpha,
        &mut out,
    );
    out
}

#[verified_engine::verified]
fn jacobian_and_mean_backward(
    p_cam: &Vector3<f64>,
    focal: (f64, f64),
    d_mean2d: &Vector2<f64>,
    d_j: &[[f64; 3]; 2],
) -> Vector3<f64> {
    let (fx, fy) = focal;
    let (x, y, z) = (p_cam.x, p_cam.y, p_cam.z);
    let inv_z = 1.0 / z;
    let inv_z2 = inv_z * inv_z;
    let inv_z3 = inv_z2 * inv_z;

    let d_x = d_mean2d.x * fx * inv_z - d_j[0][2] * fx * inv_z2;
    let d_y = d_mean2d.y * fy * inv_z - d_j[1][2] * fy * inv_z2;
    let d_z = -(d_mean2d.x * fx * x + d_mean2d.y * fy * y) * inv_z2
        - d_j[0][0] * fx * inv_z2
        - d_j[1][1] * fy * inv_z2
        + 2.0 * d_j[0][2] * fx * x * inv_z3
        + 2.0 * d_j[1][2] * fy * y * inv_z3;
    Vector3::new(d_x, d_y, d_z)
}

#[verified_engine::verified]
fn quat_rotation_backward(q: &Quaternion<f64>, d_r: &Matrix3<f64>) -> Quaternion<f64> {
    let (w, x, y, z) = (q.w, q.x, q.y, q.z);
    let dw = 2.0
        * (-d_r[(0, 1)] * z + d_r[(0, 2)] * y + d_r[(1, 0)] * z
            - d_r[(1, 2)] * x
            - d_r[(2, 0)] * y
            + d_r[(2, 1)] * x);
    let dx = 2.0
        * (d_r[(0, 1)] * y + d_r[(0, 2)] * z + d_r[(1, 0)] * y
            - 2.0 * d_r[(1, 1)] * x
            - d_r[(1, 2)] * w
            + d_r[(2, 0)] * z
            + d_r[(2, 1)] * w
            - 2.0 * d_r[(2, 2)] * x);
    let dy = 2.0
        * (-2.0 * d_r[(0, 0)] * y
            + d_r[(0, 1)] * x
            + d_r[(0, 2)] * w
            + d_r[(1, 0)] * x
            + d_r[(1, 2)] * z
            - d_r[(2, 0)] * w
            + d_r[(2, 1)] * z
            - 2.0 * d_r[(2, 2)] * y);
    let dz = 2.0
        * (-2.0 * d_r[(0, 0)] * z - d_r[(0, 1)] * w + d_r[(0, 2)] * x + d_r[(1, 0)] * w
            - 2.0 * d_r[(1, 1)] * z
            + d_r[(1, 2)] * y
            + d_r[(2, 0)] * x
            + d_r[(2, 1)] * y);

    let raw = Quaternion::new(dw, dx, dy, dz);
    let dot = raw.w * w + raw.x * x + raw.y * y + raw.z * z;
    Quaternion::new(
        raw.w - dot * w,
        raw.x - dot * x,
        raw.y - dot * y,
        raw.z - dot * z,
    )
}

/// Propagates 2D splat gradients `(d_mean2d, d_conic)` backward through conic inversion,
/// EWA covariance projection (with custom `pixel_spacing`), and `compute_jacobian` into
/// `(d_mean, d_scale, d_quat)`.
#[verified_engine::verified]
pub fn project_splat_backward_with_pixel_spacing(
    g: &Gaussian3D,
    cam: &SplatCameraProjection,
    pixel_spacing: (f64, f64),
    d_mean2d: &Vector2<f64>,
    d_conic: &Matrix2<f64>,
) -> Gaussian3DGradient {
    if !cam.focal.0.is_finite()
        || !cam.focal.1.is_finite()
        || cam.focal.0 <= 0.0
        || cam.focal.1 <= 0.0
        || !d_mean2d.iter().all(|v| v.is_finite())
        || !d_conic.iter().all(|v| v.is_finite())
    {
        return Gaussian3DGradient::default();
    }
    let (w_rot, trans) = super::projection::view_rotation_translation(&cam.view_matrix);
    let p_cam = w_rot * g.mean.coords + trans;
    if !p_cam.iter().all(|v| v.is_finite()) || p_cam.z <= NEAR_PLANE_Z {
        return Gaussian3DGradient::default();
    }

    let scale_factor = sanitize_scale_multiplier(cam.scale_multiplier);
    let scaled_s = g.scale * scale_factor;
    let r_mat = g.rotation.to_rotation_matrix();
    let m_mat = r_mat * Matrix3::from_diagonal(&scaled_s);
    let cov3d = m_mat * m_mat.transpose();
    let j_mat = compute_jacobian(&p_cam, cam.focal.0, cam.focal.1);
    let ewa = ewa_low_pass_covariance(pixel_spacing.0, pixel_spacing.1);
    let cov2d = project_covariance(&cov3d, &cam.view_matrix, &j_mat) + ewa;
    let Some(inv_cov) = invert_covariance_2d(&cov2d) else {
        return Gaussian3DGradient::default();
    };

    let d_conic_sym = (*d_conic + d_conic.transpose()) * 0.5;
    let d_inv_cov = d_conic_sym * -0.5;
    let d_cov2d_raw = (inv_cov * -1.0) * d_inv_cov * inv_cov;
    let d_cov2d = (d_cov2d_raw + d_cov2d_raw.transpose()) * 0.5;

    let cov_cam = w_rot * cov3d * w_rot.transpose();
    let j_cov_cam = super::projection::mat2x3_mul_mat3(&j_mat, &cov_cam);
    let two_d_cov2d = d_cov2d * 2.0;
    let mut d_j = [[0.0; 3]; 2];
    for r in 0..2 {
        for c in 0..3 {
            d_j[r][c] =
                two_d_cov2d[(r, 0)] * j_cov_cam[0][c] + two_d_cov2d[(r, 1)] * j_cov_cam[1][c];
        }
    }
    let d_p_cam = jacobian_and_mean_backward(&p_cam, cam.focal, d_mean2d, &d_j);
    let d_mean = w_rot.transpose() * d_p_cam;

    let jw = super::projection::mat2x3_mul_mat3(&j_mat, &w_rot);
    let mut d_cov2d_jw = [[0.0; 3]; 2];
    for r in 0..2 {
        for c in 0..3 {
            d_cov2d_jw[r][c] = d_cov2d[(r, 0)] * jw[0][c] + d_cov2d[(r, 1)] * jw[1][c];
        }
    }
    let mut d_cov3d_arr = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            d_cov3d_arr[r][c] = jw[0][r] * d_cov2d_jw[0][c] + jw[1][r] * d_cov2d_jw[1][c];
        }
    }
    let d_cov3d = Matrix3::new(
        d_cov3d_arr[0][0],
        d_cov3d_arr[0][1],
        d_cov3d_arr[0][2],
        d_cov3d_arr[1][0],
        d_cov3d_arr[1][1],
        d_cov3d_arr[1][2],
        d_cov3d_arr[2][0],
        d_cov3d_arr[2][1],
        d_cov3d_arr[2][2],
    );
    let d_m = (d_cov3d * 2.0) * m_mat;
    let col_dot = |c: usize| {
        r_mat[(0, c)] * d_m[(0, c)] + r_mat[(1, c)] * d_m[(1, c)] + r_mat[(2, c)] * d_m[(2, c)]
    };
    let d_scale = Vector3::new(
        col_dot(0) * scale_factor,
        col_dot(1) * scale_factor,
        col_dot(2) * scale_factor,
    );
    let d_r = d_m * Matrix3::from_diagonal(&scaled_s);
    let d_quat = quat_rotation_backward(&g.rotation, &d_r);

    Gaussian3DGradient {
        d_mean,
        d_scale,
        d_quat,
    }
}

/// Propagates 2D splat gradients `(d_mean2d, d_conic)` backward through canonical pixel-space
/// `0.3` EWA projection into `(d_mean, d_scale, d_quat)`.
#[verified_engine::verified]
pub fn project_splat_backward(
    g: &Gaussian3D,
    cam: &SplatCameraProjection,
    d_mean2d: &Vector2<f64>,
    d_conic: &Matrix2<f64>,
) -> Gaussian3DGradient {
    project_splat_backward_with_pixel_spacing(g, cam, (1.0, 1.0), d_mean2d, d_conic)
}
