// [cite:gaussian_splatting]
use super::structs::{Gaussian2D, Gaussian3D, Scene};
use engine_linalg::{Mat2 as Matrix2, Mat3 as Matrix3, Mat4 as Matrix4, Point2, Vec3 as Vector3};

/// Near-plane camera-space depth threshold ($z_{\text{cam}} > 0.2$) per Kerbl et al. (2023).
pub const NEAR_PLANE_Z: f64 = 0.2;

/// Canonical EWA low-pass diagonal covariance variance ($0.3\text{ px}^2$) per Kerbl et al. (2023).
pub const EWA_LOW_PASS_VARIANCE: f64 = 0.3;

/// Minimum determinant accepted before analytically inverting a $2 \times 2$ screen-space covariance.
pub const MIN_COVARIANCE_DET: f64 = 1e-12;

/// Single lensed 2D Gaussian image specification emitted by a thin-lens operator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensedSplatImageSpec {
    /// Deflected 2D image-plane center $\boldsymbol{\theta}_{\pm}$.
    pub mean: Point2<f64>,
    /// Image-plane $2 \times 2$ magnification/shear Jacobian $J_{\text{lens}} = \partial\boldsymbol{\theta}/\partial\boldsymbol{\beta}$.
    pub lens_jacobian: Matrix2<f64>,
    /// Multiplicative relativistic radiance boost (e.g., gravitational redshift, Doppler, synchrotron).
    pub radiance_weight: f64,
    /// Multiplicative opacity weight (e.g., lens magnification or shadow horizon attenuation).
    pub opacity_weight: f64,
}

/// Dual-image thin-lens evaluation result for a single projected 3D Gaussian splat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensedProjectionOutcome {
    /// Primary lensed image (`None` when occluded inside a shadow horizon).
    pub primary: Option<LensedSplatImageSpec>,
    /// Optional secondary parity-inverted counterpart image (e.g., inner Einstein-ring arc).
    pub secondary: Option<LensedSplatImageSpec>,
}

/// Computes the Jacobian of the affine approximation of the projective transformation.
///
/// Returns the zero matrix for non-finite inputs, `t.z <= 1e-6`, or non-positive focal lengths.
///
/// J = [
///   f_x/z, 0, -(f_x * x) / z^2
///   0, f_y/z, -(f_y * y) / z^2
/// ]
#[verified_engine::verified]
pub fn compute_jacobian(t: &Vector3<f64>, focal_x: f64, focal_y: f64) -> [[f64; 3]; 2] {
    if !t.iter().all(|v| v.is_finite())
        || !focal_x.is_finite()
        || !focal_y.is_finite()
        || t.z <= 1e-6
        || focal_x <= 0.0
        || focal_y <= 0.0
    {
        return [[0.0; 3]; 2];
    }

    let x = t.x;
    let y = t.y;
    let z = t.z;
    let z2 = z * z;

    let mut j = [[0.0; 3]; 2];
    j[0][0] = focal_x / z;
    j[0][2] = -(focal_x * x) / z2;
    j[1][1] = focal_y / z;
    j[1][2] = -(focal_y * y) / z2;
    j
}

/// Computes the EWA low-pass diagonal covariance matrix scaled to viewport pixel spacing.
///
/// For pixel-space projections (`pixel_size_x = 1.0`, `pixel_size_y = 1.0`), this returns
/// $0.3\,I_2$. For normalized viewports with pixel spacing $(\Delta x, \Delta y)$, it returns
/// $\operatorname{diag}(0.3\,\Delta x^2, 0.3\,\Delta y^2)$.
#[verified_engine::verified]
pub fn ewa_low_pass_covariance(pixel_size_x: f64, pixel_size_y: f64) -> Matrix2<f64> {
    let sx = if pixel_size_x.is_finite() && pixel_size_x > 0.0 {
        pixel_size_x
    } else {
        1.0
    };
    let sy = if pixel_size_y.is_finite() && pixel_size_y > 0.0 {
        pixel_size_y
    } else {
        1.0
    };
    Matrix2::new(
        EWA_LOW_PASS_VARIANCE * sx * sx,
        0.0,
        0.0,
        EWA_LOW_PASS_VARIANCE * sy * sy,
    )
}

/// Symmetrizes and analytically inverts a positive-definite $2 \times 2$ covariance matrix.
///
/// Returns `None` if any entry is non-finite, diagonal/trace is non-positive, or
/// $\det(\Sigma) \le 10^{-12}$.
#[verified_engine::verified]
pub fn invert_covariance_2d(cov2d: &Matrix2<f64>) -> Option<Matrix2<f64>> {
    let a = cov2d[(0, 0)];
    let b = 0.5 * (cov2d[(0, 1)] + cov2d[(1, 0)]);
    let c = cov2d[(1, 1)];
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return None;
    }
    if a <= 0.0 || c <= 0.0 || (a + c) <= 0.0 {
        return None;
    }
    let det = a * c - b * b;
    if !det.is_finite() || det <= MIN_COVARIANCE_DET {
        return None;
    }
    let inv_det = 1.0 / det;
    let inv = Matrix2::new(c * inv_det, -b * inv_det, -b * inv_det, a * inv_det);
    if inv.iter().all(|v| v.is_finite()) {
        Some(inv)
    } else {
        None
    }
}

#[inline]
pub(crate) fn view_rotation_translation(view: &Matrix4<f64>) -> (Matrix3<f64>, Vector3<f64>) {
    let rot = Matrix3::new(
        view[(0, 0)],
        view[(0, 1)],
        view[(0, 2)],
        view[(1, 0)],
        view[(1, 1)],
        view[(1, 2)],
        view[(2, 0)],
        view[(2, 1)],
        view[(2, 2)],
    );
    let trans = Vector3::new(view[(0, 3)], view[(1, 3)], view[(2, 3)]);
    (rot, trans)
}

#[inline]
pub(crate) fn mat2x3_mul_mat3(a: &[[f64; 3]; 2], b: &Matrix3<f64>) -> [[f64; 3]; 2] {
    let mut out = [[0.0; 3]; 2];
    for r in 0..2 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[(0, c)] + a[r][1] * b[(1, c)] + a[r][2] * b[(2, c)];
        }
    }
    out
}

/// Projects a 3D Covariance matrix to 2D using the viewing transformation and Jacobian.
///
/// Sigma' = J * W * Sigma * W^T * J^T
#[verified_engine::verified]
pub fn project_covariance(
    cov3d: &Matrix3<f64>,
    view_matrix: &Matrix4<f64>,
    jacobian: &[[f64; 3]; 2],
) -> Matrix2<f64> {
    let (w, _) = view_rotation_translation(view_matrix);
    let t = w * *cov3d * w.transpose();
    let jt = mat2x3_mul_mat3(jacobian, &t);
    let mut m = [[0.0; 2]; 2];
    for r in 0..2 {
        for c in 0..2 {
            m[r][c] =
                jt[r][0] * jacobian[c][0] + jt[r][1] * jacobian[c][1] + jt[r][2] * jacobian[c][2];
        }
    }
    Matrix2::new(m[0][0], m[0][1], m[1][0], m[1][1])
}

/// Camera pose and projection parameters for zero-allocation 3D Gaussian splat projection.
#[derive(Clone, Copy, Debug)]
pub struct SplatCameraProjection {
    /// World-to-camera rigid view matrix $W$ (upper-left $3 \times 3$ rotation, translation in column 3).
    pub view_matrix: Matrix4<f64>,
    /// Focal length $(f_x, f_y)$ in plot/viewport coordinates.
    pub focal: (f64, f64),
    /// Uniform scale multiplier applied to each 3D Gaussian's principal semi-axes.
    pub scale_multiplier: f64,
}

#[verified_engine::verified]
pub(crate) fn sanitize_scale_multiplier(scale_multiplier: f64) -> f64 {
    if scale_multiplier.is_finite() {
        scale_multiplier.clamp(0.05, 20.0)
    } else {
        1.0
    }
}

#[verified_engine::verified]
fn sift_down_max_depth(heap: &mut [Gaussian2D], mut idx: usize) {
    let len = heap.len();
    loop {
        let left = 2 * idx + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let largest = if right < len && heap[right].depth > heap[left].depth {
            right
        } else {
            left
        };
        if heap[largest].depth > heap[idx].depth {
            heap.swap(idx, largest);
            idx = largest;
        } else {
            break;
        }
    }
}

#[verified_engine::verified]
fn build_max_depth_heap(heap: &mut [Gaussian2D]) {
    if heap.len() <= 1 {
        return;
    }
    for idx in (0..heap.len() / 2).rev() {
        sift_down_max_depth(heap, idx);
    }
}

#[verified_engine::verified]
pub(crate) fn push_bounded_closest(
    out_splats: &mut Vec<Gaussian2D>,
    cap: usize,
    heapified: &mut bool,
    splat: Gaussian2D,
) {
    if cap == 0 || out_splats.len() < cap {
        out_splats.push(splat);
        return;
    }
    if !*heapified {
        build_max_depth_heap(out_splats);
        *heapified = true;
    }
    if splat.depth < out_splats[0].depth {
        out_splats[0] = splat;
        sift_down_max_depth(out_splats, 0);
    }
}

#[verified_engine::verified]
pub(crate) fn project_single_gaussian(
    g: &Gaussian3D,
    color: Vector3<f64>,
    cam: &SplatCameraProjection,
    scale_factor: f64,
    ewa_filter: &Matrix2<f64>,
) -> Option<Gaussian2D> {
    if !cam.focal.0.is_finite()
        || !cam.focal.1.is_finite()
        || cam.focal.0 <= 0.0
        || cam.focal.1 <= 0.0
        || !g.mean.coords.iter().all(|v| v.is_finite())
        || !g.scale.iter().all(|v| v.is_finite())
        || !g.opacity.is_finite()
        || !color.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let (rot, trans) = view_rotation_translation(&cam.view_matrix);
    let p_cam = rot * g.mean.coords + trans;
    if !p_cam.iter().all(|v| v.is_finite()) || p_cam.z <= NEAR_PLANE_Z {
        return None;
    }
    let scaled = Gaussian3D {
        mean: g.mean,
        scale: g.scale * scale_factor,
        rotation: g.rotation,
        opacity: g.opacity,
        color,
    };
    let jacobian = compute_jacobian(&p_cam, cam.focal.0, cam.focal.1);
    let cov3d = scaled.compute_covariance();
    let cov2d = project_covariance(&cov3d, &cam.view_matrix, &jacobian) + *ewa_filter;
    let inv_cov = invert_covariance_2d(&cov2d)?;
    Some(Gaussian2D {
        mean: Point2::new(
            cam.focal.0 * p_cam.x / p_cam.z,
            cam.focal.1 * p_cam.y / p_cam.z,
        ),
        conic: inv_cov * -0.5,
        opacity: scaled.opacity,
        color,
        depth: p_cam.z,
    })
}

/// Projects `scene` into `out_splats` in-place with custom viewport `pixel_spacing` for EWA
/// low-pass dilation, culling `p_cam.z <= 0.2`, retaining the closest splats when at capacity,
/// and sorting front-to-back by depth.
///
/// Performs zero heap allocations when `out_splats.capacity() > 0`.
#[verified_engine::verified]
pub fn project_scene_with_pixel_spacing_into(
    scene: &Scene,
    cam: &SplatCameraProjection,
    pixel_spacing: (f64, f64),
    out_splats: &mut Vec<Gaussian2D>,
) {
    out_splats.clear();
    let scale_factor = sanitize_scale_multiplier(cam.scale_multiplier);
    let ewa_filter = ewa_low_pass_covariance(pixel_spacing.0, pixel_spacing.1);
    let cap = out_splats.capacity();
    let mut heapified = false;
    for g in &scene.gaussians {
        if let Some(splat) = project_single_gaussian(g, g.color, cam, scale_factor, &ewa_filter) {
            push_bounded_closest(out_splats, cap, &mut heapified, splat);
        }
    }
    out_splats.sort_unstable_by(|a, b| a.depth.total_cmp(&b.depth));
}

/// Projects `scene` into `out_splats` in-place (clearing first) and sorts front-to-back by depth.
///
/// Applies canonical `0.3` pixel-space EWA low-pass dilation, culls splats with `p_cam.z <= 0.2`,
/// and retains the closest splats when `out_splats` is capacity-bounded.
///
/// Performs zero heap allocations when `out_splats.capacity() >= scene.gaussians.len()`.
#[verified_engine::verified]
pub fn project_scene_into(
    scene: &Scene,
    cam: &SplatCameraProjection,
    out_splats: &mut Vec<Gaussian2D>,
) {
    project_scene_with_pixel_spacing_into(scene, cam, (1.0, 1.0), out_splats);
}

/// Composes a source-plane 2D Gaussian covariance with a thin-lens $2 \times 2$ Jacobian.
///
/// Evaluates $\Sigma_{\text{lensed}} = J_{\text{lens}} \Sigma_{\text{src}} J_{\text{lens}}^T$
/// using symmetric stabilization so downstream conic inversion remains negative-definite.
#[verified_engine::verified]
pub fn project_lensed_covariance(
    cov2d: &Matrix2<f64>,
    lens_jacobian: &Matrix2<f64>,
) -> Matrix2<f64> {
    let raw = *lens_jacobian * *cov2d * lens_jacobian.transpose();
    (raw + raw.transpose()) * 0.5
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn push_lensed_splat_image(
    base_cov2d: &Matrix2<f64>,
    ewa_filter: &Matrix2<f64>,
    base_opacity: f64,
    base_color: &Vector3<f64>,
    depth: f64,
    spec: &LensedSplatImageSpec,
    cap: usize,
    heapified: &mut bool,
    out_splats: &mut Vec<Gaussian2D>,
) {
    if !spec.mean.x.is_finite()
        || !spec.mean.y.is_finite()
        || !spec.lens_jacobian.iter().all(|v| v.is_finite())
    {
        return;
    }
    let opacity_w = if spec.opacity_weight.is_finite() {
        spec.opacity_weight.max(0.0)
    } else {
        0.0
    };
    let opacity = (base_opacity * opacity_w).clamp(0.0, 1.0);
    if opacity <= 1e-6 {
        return;
    }
    let radiance_w = if spec.radiance_weight.is_finite() {
        spec.radiance_weight.clamp(0.0, 16.0)
    } else {
        0.0
    };
    let cov_lensed = project_lensed_covariance(base_cov2d, &spec.lens_jacobian) + *ewa_filter;
    let Some(inv_cov) = invert_covariance_2d(&cov_lensed) else {
        return;
    };
    let color = Vector3::new(
        (base_color.x * radiance_w).clamp(0.0, 8.0),
        (base_color.y * radiance_w).clamp(0.0, 8.0),
        (base_color.z * radiance_w).clamp(0.0, 8.0),
    );
    push_bounded_closest(
        out_splats,
        cap,
        heapified,
        Gaussian2D {
            mean: spec.mean,
            conic: inv_cov * -0.5,
            opacity,
            color,
            depth,
        },
    );
}

/// Projects `scene` through `cam` with custom viewport `pixel_spacing` and composes generic
/// thin-lens $2 \times 2$ Jacobians and relativistic radiance weights into up to two
/// [`Gaussian2D`] images per 3D Gaussian.
#[verified_engine::verified]
pub fn project_scene_lensed_with_pixel_spacing_into<F>(
    scene: &Scene,
    cam: &SplatCameraProjection,
    pixel_spacing: (f64, f64),
    mut lens_eval: F,
    out_splats: &mut Vec<Gaussian2D>,
) where
    F: FnMut(usize, &Gaussian3D, &Vector3<f64>, Point2<f64>) -> LensedProjectionOutcome,
{
    out_splats.clear();
    if !cam.focal.0.is_finite()
        || !cam.focal.1.is_finite()
        || cam.focal.0 <= 0.0
        || cam.focal.1 <= 0.0
    {
        return;
    }
    let (rot, trans) = view_rotation_translation(&cam.view_matrix);
    let scale_factor = sanitize_scale_multiplier(cam.scale_multiplier);
    let ewa_filter = ewa_low_pass_covariance(pixel_spacing.0, pixel_spacing.1);
    let cap = out_splats.capacity();
    let mut heapified = false;
    for (idx, g) in scene.gaussians.iter().enumerate() {
        let p_cam = rot * g.mean.coords + trans;
        if !p_cam.iter().all(|v| v.is_finite()) || p_cam.z <= NEAR_PLANE_Z {
            continue;
        }
        let scaled = Gaussian3D {
            mean: g.mean,
            scale: g.scale * scale_factor,
            rotation: g.rotation,
            opacity: g.opacity,
            color: g.color,
        };
        let jacobian = compute_jacobian(&p_cam, cam.focal.0, cam.focal.1);
        let cov3d = scaled.compute_covariance();
        let base_cov2d = project_covariance(&cov3d, &cam.view_matrix, &jacobian);
        let unlensed_mean = Point2::new(
            cam.focal.0 * p_cam.x / p_cam.z,
            cam.focal.1 * p_cam.y / p_cam.z,
        );
        let outcome = lens_eval(idx, &scaled, &p_cam, unlensed_mean);
        if let Some(primary) = &outcome.primary {
            push_lensed_splat_image(
                &base_cov2d,
                &ewa_filter,
                scaled.opacity,
                &scaled.color,
                p_cam.z,
                primary,
                cap,
                &mut heapified,
                out_splats,
            );
        }
        if let Some(secondary) = &outcome.secondary {
            push_lensed_splat_image(
                &base_cov2d,
                &ewa_filter,
                scaled.opacity,
                &scaled.color,
                p_cam.z + 1e-6,
                secondary,
                cap,
                &mut heapified,
                out_splats,
            );
        }
    }
    out_splats.sort_unstable_by(|a, b| a.depth.total_cmp(&b.depth));
}

/// Projects `scene` through `cam` and composes generic thin-lens $2 \times 2$ Jacobians and
/// relativistic radiance weights into up to two [`Gaussian2D`] images per 3D Gaussian.
///
/// Performs zero heap allocations when `out_splats.capacity() >= 2 * scene.gaussians.len()`.
#[verified_engine::verified]
pub fn project_scene_lensed_into<F>(
    scene: &Scene,
    cam: &SplatCameraProjection,
    lens_eval: F,
    out_splats: &mut Vec<Gaussian2D>,
) where
    F: FnMut(usize, &Gaussian3D, &Vector3<f64>, Point2<f64>) -> LensedProjectionOutcome,
{
    project_scene_lensed_with_pixel_spacing_into(scene, cam, (1.0, 1.0), lens_eval, out_splats);
}

#[cfg(test)]
#[path = "projection_tests.rs"]
mod tests;
