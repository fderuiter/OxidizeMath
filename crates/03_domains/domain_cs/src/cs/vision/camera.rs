// [cite:cs]
//! Pinhole camera model with Brown-Conrady distortion and DLT camera calibration.

use super::registration::{det3, transpose3};
use crate::error::VisionError;
use engine_linalg::{SolverWorkspace, svd_jacobi};

/// Pinhole camera intrinsics $(f_x, f_y, c_x, c_y)$ with optional Brown-Conrady radial/tangential distortion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinholeCamera {
    /// Horizontal focal length in pixels.
    pub fx: f64,
    /// Vertical focal length in pixels.
    pub fy: f64,
    /// Principal point x-coordinate in pixels.
    pub cx: f64,
    /// Principal point y-coordinate in pixels.
    pub cy: f64,
    /// Radial distortion coefficients $(k_1, k_2)$.
    pub radial: [f64; 2],
    /// Tangential distortion coefficients $(p_1, p_2)$.
    pub tangential: [f64; 2],
}

/// Calibrated pinhole projection matrix $P = K [R \mid \mathbf{t}]$ and factored parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraCalibration {
    /// Row-major $3 \times 4$ projection matrix $P$.
    pub projection: [f64; 12],
    /// Extracted upper-triangular intrinsics $K$.
    pub camera: PinholeCamera,
    /// Row-major $3 \times 3$ extrinsic rotation matrix $R \in SO(3)$.
    pub rotation: [f64; 9],
    /// Extrinsic translation vector $\mathbf{t} \in \mathbb{R}^3$.
    pub translation: [f64; 3],
    /// Root-mean-square pixel reprojection error.
    pub reprojection_rmse: f64,
}

impl PinholeCamera {
    /// Creates an undistorted pinhole camera model.
    #[verified_engine::verified]
    pub fn new(fx: f64, fy: f64, cx: f64, cy: f64) -> Result<Self, VisionError> {
        if !fx.is_finite() || fx <= 0.0 || !fy.is_finite() || fy <= 0.0 {
            return Err(VisionError::InvalidParameter {
                name: "focal_length",
                value: if fx <= 0.0 { fx } else { fy },
            });
        }
        if !cx.is_finite() || !cy.is_finite() {
            return Err(VisionError::InvalidParameter {
                name: "principal_point",
                value: if cx.is_finite() { cy } else { cx },
            });
        }
        Ok(Self {
            fx,
            fy,
            cx,
            cy,
            radial: [0.0; 2],
            tangential: [0.0; 2],
        })
    }

    /// Returns the row-major $3 \times 3$ intrinsic calibration matrix $K$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn intrinsic_matrix(&self) -> [f64; 9] {
        [self.fx, 0.0, self.cx, 0.0, self.fy, self.cy, 0.0, 0.0, 1.0]
    }

    /// Projects a 3D point in camera coordinates ($Z > 0$) to distorted pixel coordinates $(u, v)$.
    #[verified_engine::verified]
    pub fn project(&self, p_cam: &[f64; 3]) -> Result<[f64; 2], VisionError> {
        if !p_cam[2].is_finite() || p_cam[2] <= 1e-12 {
            return Err(VisionError::DegenerateGeometry {
                reason: "camera-frame point lies on or behind principal plane (Z <= 0)",
            });
        }
        let x = p_cam[0] / p_cam[2];
        let y = p_cam[1] / p_cam[2];
        let r2 = x * x + y * y;
        let rad = 1.0 + self.radial[0] * r2 + self.radial[1] * r2 * r2;
        let [p1, p2] = self.tangential;
        let xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        let yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
        Ok([self.fx * xd + self.cx, self.fy * yd + self.cy])
    }

    /// Unprojects an undistorted pixel coordinate $(u, v)$ to a unit-depth normalized camera ray.
    #[must_use]
    #[verified_engine::verified]
    pub fn unproject(&self, pixel: &[f64; 2]) -> [f64; 3] {
        [
            (pixel[0] - self.cx) / self.fx,
            (pixel[1] - self.cy) / self.fy,
            1.0,
        ]
    }
}

#[verified_engine::verified]
fn rq_decompose_3x3(m: &[f64; 9]) -> ([f64; 9], [f64; 9]) {
    let mut r = *m;
    let mut q = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    // Givens rotations to zero r[2,1], r[2,0], r[1,0]
    let pairs = [(2, 1, 2), (2, 0, 2), (1, 0, 1)];
    for (row, col_zero, col_piv) in pairs {
        let a = r[row * 3 + col_piv];
        let b = r[row * 3 + col_zero];
        let hyp = a.hypot(b);
        if hyp <= 1e-15 {
            continue;
        }
        let c = a / hyp;
        let s = -b / hyp;
        for rr in 0..3 {
            let v_piv = r[rr * 3 + col_piv];
            let v_zero = r[rr * 3 + col_zero];
            r[rr * 3 + col_piv] = c * v_piv - s * v_zero;
            r[rr * 3 + col_zero] = s * v_piv + c * v_zero;
        }
        for cc in 0..3 {
            let q_piv = q[col_piv * 3 + cc];
            let q_zero = q[col_zero * 3 + cc];
            q[col_piv * 3 + cc] = c * q_piv - s * q_zero;
            q[col_zero * 3 + cc] = s * q_piv + c * q_zero;
        }
    }
    for d in 0..3 {
        if r[d * 3 + d] < 0.0 {
            for rr in 0..3 {
                r[rr * 3 + d] = -r[rr * 3 + d];
            }
            for cc in 0..3 {
                q[d * 3 + cc] = -q[d * 3 + cc];
            }
        }
    }
    (r, q)
}

/// Calibrates a pinhole camera projection matrix $P = K[R \mid \mathbf{t}]$ from at least 6
/// non-coplanar 3D–2D correspondences via Direct Linear Transform (DLT) and RQ factorization
/// with **zero heap allocations**.
///
/// ## Mathematical Formulation
/// Solves the homogeneous DLT system $A \mathbf{p} = \mathbf{0}$ ($A \in \mathbb{R}^{2N \times 12}$)
/// via normal-equation SVD $A^T A = V \Sigma^2 V^T$, extracts $P \in \mathbb{R}^{3 \times 4}$ from
/// the minimal right singular vector, and factors $M = P_{:, 0..3} = K R$ via Givens RQ decomposition.
///
/// Reference: Hartley & Zisserman (2004), *Multiple View Geometry in Computer Vision*, Ch. 7;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Forms the symmetric $12 \times 12$ normal matrix $A^T A$ in fixed stack storage and normalizes
/// $K_{2,2} = 1$ with positive focal diagonals and $\det(R) = +1$.
///
/// # Domain of Validity
/// Requires `world_points.len() == image_points.len() >= 6` in general non-coplanar 3D position.
#[verified_engine::verified]
pub fn calibrate_pinhole_dlt_into(
    world_points: &[[f64; 3]],
    image_points: &[[f64; 2]],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<CameraCalibration, VisionError> {
    let n = world_points.len();
    if n != image_points.len() || n < 6 {
        return Err(VisionError::DimensionMismatch {
            expected: n.max(6),
            actual: image_points.len(),
        });
    }
    let mut ata = [0.0_f64; 144];
    for (pw, pi) in world_points.iter().zip(image_points.iter()) {
        let [x, y, z] = *pw;
        let [u, v] = *pi;
        let r1 = [x, y, z, 1.0, 0.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u * z, -u];
        let r2 = [0.0, 0.0, 0.0, 0.0, x, y, z, 1.0, -v * x, -v * y, -v * z, -v];
        for r in [r1, r2] {
            for i in 0..12 {
                for j in 0..12 {
                    ata[i * 12 + j] += r[i] * r[j];
                }
            }
        }
    }
    let mut u_mat = [0.0_f64; 144];
    let mut s_vec = [0.0_f64; 12];
    let mut vt_mat = [0.0_f64; 144];
    svd_jacobi(&ata, (12, 12), &mut u_mat, &mut s_vec, &mut vt_mat, 64, ws)?;
    let mut p = [0.0_f64; 12];
    p.copy_from_slice(&vt_mat[11 * 12..12 * 12]);
    let mut m = [p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10]];
    if det3(&m) < 0.0 {
        for v in &mut p {
            *v = -*v;
        }
        for v in &mut m {
            *v = -*v;
        }
    }
    let (mut k, rot) = rq_decompose_3x3(&m);
    let k22 = k[8];
    if k22.abs() <= 1e-12 {
        return Err(VisionError::DegenerateGeometry {
            reason: "singular intrinsic scale K[2,2] in DLT calibration",
        });
    }
    for v in &mut k {
        *v /= k22;
    }
    let p4 = [p[3] / k22, p[7] / k22, p[11] / k22];
    let tz = p4[2];
    let ty = (p4[1] - k[5] * tz) / k[4];
    let tx = (p4[0] - k[1] * ty - k[2] * tz) / k[0];
    let _rt = transpose3(&rot);
    let mut err_sq = 0.0;
    for (pw, pi) in world_points.iter().zip(image_points.iter()) {
        let px = p[0] * pw[0] + p[1] * pw[1] + p[2] * pw[2] + p[3];
        let py = p[4] * pw[0] + p[5] * pw[1] + p[6] * pw[2] + p[7];
        let pz = p[8] * pw[0] + p[9] * pw[1] + p[10] * pw[2] + p[11];
        err_sq += (px / pz - pi[0]).powi(2) + (py / pz - pi[1]).powi(2);
    }
    Ok(CameraCalibration {
        projection: p,
        camera: PinholeCamera::new(k[0], k[4], k[2], k[5])?,
        rotation: rot,
        translation: [tx, ty, tz],
        reprojection_rmse: (err_sq / n as f64).sqrt(),
    })
}
