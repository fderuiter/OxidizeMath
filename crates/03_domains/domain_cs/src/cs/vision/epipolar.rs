// [cite:cs]
//! Multi-view epipolar geometry: normalized DLT & RANSAC homographies, 8-point fundamental
//! and essential matrices, and linear DLT 3D triangulation.

use super::registration::{det3, mul3, transpose3};
use crate::error::VisionError;
use engine_linalg::{SolverWorkspace, svd_jacobi};
use math_rng::{OxidizeRng, RngCore};

/// Configuration for deterministic RANSAC homography estimation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HomographyRansacConfig {
    /// Number of random 4-point hypotheses to evaluate.
    pub iterations: usize,
    /// Pixel reprojection inlier threshold $\tau > 0$.
    pub inlier_threshold: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for HomographyRansacConfig {
    fn default() -> Self {
        Self {
            iterations: 200,
            inlier_threshold: 2.0,
            seed: 42,
        }
    }
}

/// Estimated planar homography $H \in \mathbb{R}^{3 \times 3}$ and inlier summary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HomographyResult {
    /// Row-major $3 \times 3$ homography matrix normalized with $H_{2,2} = 1$ (when non-zero).
    pub matrix: [f64; 9],
    /// Number of correspondences within the inlier threshold.
    pub inliers: usize,
    /// Root-mean-square reprojection error over inliers.
    pub inlier_rmse: f64,
}

#[verified_engine::verified]
fn apply_homography(h: &[f64; 9], p: &[f64; 2]) -> Option<[f64; 2]> {
    let w = h[6] * p[0] + h[7] * p[1] + h[8];
    if w.abs() <= 1e-15 {
        return None;
    }
    Some([
        (h[0] * p[0] + h[1] * p[1] + h[2]) / w,
        (h[3] * p[0] + h[4] * p[1] + h[5]) / w,
    ])
}

#[verified_engine::verified]
fn hartley_norm_2d(pts: &[[f64; 2]]) -> ([f64; 9], [f64; 9]) {
    let n = pts.len() as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for p in pts {
        cx += p[0];
        cy += p[1];
    }
    cx /= n;
    cy /= n;
    let mut mean_d = 0.0;
    for p in pts {
        mean_d += (p[0] - cx).hypot(p[1] - cy);
    }
    mean_d /= n;
    let s = if mean_d > 1e-12 {
        core::f64::consts::SQRT_2 / mean_d
    } else {
        1.0
    };
    let t = [s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0];
    let t_inv = [1.0 / s, 0.0, cx, 0.0, 1.0 / s, cy, 0.0, 0.0, 1.0];
    (t, t_inv)
}

/// Estimates a planar homography $H$ mapping `src` to `dst` via Hartley-normalized Direct Linear
/// Transform (DLT) with **zero heap allocations**.
///
/// ## Mathematical Formulation
/// Normalizes points by similarity transforms $T_1, T_2$, solves $A^T A \mathbf{h} = \mathbf{0}$
/// ($A \in \mathbb{R}^{2N \times 9}$) via Jacobi SVD, and denormalizes $H = T_2^{-1} \tilde{H} T_1$.
///
/// Reference: Hartley & Zisserman (2004), *Multiple View Geometry*, Alg. 4.2;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Isotropic Hartley normalization improves the condition number of $A^T A$ by orders of magnitude.
///
/// # Domain of Validity
/// Requires `src.len() == dst.len() >= 4` with at least four non-collinear correspondences.
#[verified_engine::verified]
pub fn estimate_homography_dlt_into(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<[f64; 9], VisionError> {
    if src.len() != dst.len() || src.len() < 4 {
        return Err(VisionError::DimensionMismatch {
            expected: src.len().max(4),
            actual: dst.len(),
        });
    }
    let (t1, _) = hartley_norm_2d(src);
    let (t2, t2_inv) = hartley_norm_2d(dst);
    let mut ata = [0.0_f64; 81];
    for (p, q) in src.iter().zip(dst.iter()) {
        let x = t1[0] * p[0] + t1[2];
        let y = t1[4] * p[1] + t1[5];
        let u = t2[0] * q[0] + t2[2];
        let v = t2[4] * q[1] + t2[5];
        let r1 = [-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u];
        let r2 = [0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v];
        for row in [r1, r2] {
            for i in 0..9 {
                for j in 0..9 {
                    ata[i * 9 + j] += row[i] * row[j];
                }
            }
        }
    }
    let mut u_m = [0.0; 81];
    let mut s_v = [0.0; 9];
    let mut vt = [0.0; 81];
    svd_jacobi(&ata, (9, 9), &mut u_m, &mut s_v, &mut vt, 64, ws)?;
    let mut h_norm = [0.0; 9];
    h_norm.copy_from_slice(&vt[8 * 9..9 * 9]);
    let mut h = mul3(&t2_inv, &mul3(&h_norm, &t1));
    if h[8].abs() > 1e-12 {
        let inv = 1.0 / h[8];
        for v in &mut h {
            *v *= inv;
        }
    }
    Ok(h)
}

/// Robustly estimates a planar homography via deterministic 4-point RANSAC with **zero heap allocations**.
///
/// Reference: Fischler & Bolles (1981), DOI: `10.1145/358669.358692`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Uses deterministic `OxidizeRng` sampling and rejects degenerate 4-point subsets cleanly.
///
/// # Domain of Validity
/// Requires `src.len() == dst.len() >= 4` and positive `config.inlier_threshold`.
#[verified_engine::verified]
pub fn estimate_homography_ransac_into(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    config: HomographyRansacConfig,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<HomographyResult, VisionError> {
    let n = src.len();
    if n != dst.len() || n < 4 {
        return Err(VisionError::DimensionMismatch {
            expected: n.max(4),
            actual: dst.len(),
        });
    }
    let mut rng = OxidizeRng::new(config.seed);
    let thresh_sq = config.inlier_threshold * config.inlier_threshold;
    let mut best_h = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut best_inliers = 0usize;
    let mut best_err_sq = f64::INFINITY;
    for _ in 0..config.iterations.max(1) {
        let mut idx = [0usize; 4];
        let mut k = 0usize;
        while k < 4 {
            let c = (rng.next_u32() as usize) % n;
            if !idx[..k].contains(&c) {
                idx[k] = c;
                k += 1;
            }
        }
        let s4 = [src[idx[0]], src[idx[1]], src[idx[2]], src[idx[3]]];
        let d4 = [dst[idx[0]], dst[idx[1]], dst[idx[2]], dst[idx[3]]];
        let Ok(h) = estimate_homography_dlt_into(&s4, &d4, ws) else {
            continue;
        };
        let mut cnt = 0usize;
        let mut sum_sq = 0.0;
        for (p, q) in src.iter().zip(dst.iter()) {
            if let Some(proj) = apply_homography(&h, p) {
                let d2 = (proj[0] - q[0]).powi(2) + (proj[1] - q[1]).powi(2);
                if d2 <= thresh_sq {
                    cnt += 1;
                    sum_sq += d2;
                }
            }
        }
        if cnt > best_inliers || (cnt == best_inliers && sum_sq < best_err_sq) {
            best_inliers = cnt;
            best_err_sq = sum_sq;
            best_h = h;
        }
    }
    if best_inliers < 4 {
        return Err(VisionError::DegenerateGeometry {
            reason: "RANSAC found fewer than 4 homography inliers",
        });
    }
    Ok(HomographyResult {
        matrix: best_h,
        inliers: best_inliers,
        inlier_rmse: (best_err_sq / best_inliers as f64).sqrt(),
    })
}

/// Estimates the rank-2 Fundamental matrix $F$ ($\mathbf{x}_2^T F \mathbf{x}_1 = 0$) via
/// Hartley's normalized 8-point algorithm with **zero heap allocations**.
///
/// Reference: Hartley (1997), DOI: `10.1109/34.601246`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Enforces $\operatorname{rank}(F) = 2$ by zeroing the smallest singular value $\sigma_3$ before
/// denormalization $F = T_2^T \tilde{F} T_1$.
///
/// # Domain of Validity
/// Requires `pts1.len() == pts2.len() >= 8` non-degenerate stereo correspondences.
#[verified_engine::verified]
pub fn estimate_fundamental_8pt_into(
    pts1: &[[f64; 2]],
    pts2: &[[f64; 2]],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<[f64; 9], VisionError> {
    if pts1.len() != pts2.len() || pts1.len() < 8 {
        return Err(VisionError::DimensionMismatch {
            expected: pts1.len().max(8),
            actual: pts2.len(),
        });
    }
    let (t1, _) = hartley_norm_2d(pts1);
    let (t2, _) = hartley_norm_2d(pts2);
    let mut ata = [0.0_f64; 81];
    for (p1, p2) in pts1.iter().zip(pts2.iter()) {
        let x1 = t1[0] * p1[0] + t1[2];
        let y1 = t1[4] * p1[1] + t1[5];
        let x2 = t2[0] * p2[0] + t2[2];
        let y2 = t2[4] * p2[1] + t2[5];
        let row = [x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1.0];
        for i in 0..9 {
            for j in 0..9 {
                ata[i * 9 + j] += row[i] * row[j];
            }
        }
    }
    let mut u9 = [0.0; 81];
    let mut s9 = [0.0; 9];
    let mut vt9 = [0.0; 81];
    svd_jacobi(&ata, (9, 9), &mut u9, &mut s9, &mut vt9, 64, ws)?;
    let mut f_raw = [0.0; 9];
    f_raw.copy_from_slice(&vt9[8 * 9..9 * 9]);
    let mut u3 = [0.0; 9];
    let mut s3 = [0.0; 3];
    let mut vt3 = [0.0; 9];
    svd_jacobi(&f_raw, (3, 3), &mut u3, &mut s3, &mut vt3, 64, ws)?;
    let diag = [s3[0], 0.0, 0.0, 0.0, s3[1], 0.0, 0.0, 0.0, 0.0];
    let f_rank2 = mul3(&u3, &mul3(&diag, &vt3));
    let f = mul3(&transpose3(&t2), &mul3(&f_rank2, &t1));
    let norm = f.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= 1e-15 {
        return Err(VisionError::DegenerateGeometry {
            reason: "zero fundamental matrix",
        });
    }
    let mut out = [0.0; 9];
    for i in 0..9 {
        out[i] = f[i] / norm;
    }
    Ok(out)
}

/// Computes the Essential matrix $E = K_2^T F K_1$ from fundamental matrix $F$ and intrinsics $K_1, K_2$.
#[must_use]
#[verified_engine::verified]
pub fn essential_from_fundamental(f: &[f64; 9], k1: &[f64; 9], k2: &[f64; 9]) -> [f64; 9] {
    mul3(&transpose3(k2), &mul3(f, k1))
}

/// Candidate rotation matrices `(R1, R2)` and unit translation direction `t` from Essential matrix decomposition.
pub type EssentialDecomposition = ([f64; 9], [f64; 9], [f64; 3]);

/// Decomposes an Essential matrix $E$ into its two candidate rotations $(R_1, R_2)$ and unit
/// translation direction $\pm \mathbf{t}$ with **zero heap allocations**.
#[verified_engine::verified]
pub fn decompose_essential_into(
    e: &[f64; 9],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<EssentialDecomposition, VisionError> {
    let mut u = [0.0; 9];
    let mut s = [0.0; 3];
    let mut vt = [0.0; 9];
    svd_jacobi(e, (3, 3), &mut u, &mut s, &mut vt, 64, ws)?;
    if det3(&u) < 0.0 {
        for r in 0..3 {
            u[r * 3 + 2] = -u[r * 3 + 2];
        }
    }
    if det3(&vt) < 0.0 {
        for c in 0..3 {
            vt[2 * 3 + c] = -vt[2 * 3 + c];
        }
    }
    let w = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let wt = transpose3(&w);
    let r1 = mul3(&u, &mul3(&w, &vt));
    let r2 = mul3(&u, &mul3(&wt, &vt));
    let t = [u[2], u[5], u[8]];
    Ok((r1, r2, t))
}

/// Triangulates a single 3D point $\mathbf{X} \in \mathbb{R}^3$ from two calibrated projection
/// matrices $P_1, P_2 \in \mathbb{R}^{3 \times 4}$ and pixel observations $\mathbf{x}_1, \mathbf{x}_2$
/// via linear DLT with **zero heap allocations**.
///
/// Reference: Hartley & Zisserman (2004), *Multiple View Geometry*, §12.2;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Solves the $4 \times 4$ linear system via Jacobi SVD and rejects points at infinity ($|X_w| \le 10^{-12}$).
///
/// # Domain of Validity
/// Requires two non-coincident camera centers with finite projection matrices and image coordinates.
#[verified_engine::verified]
pub fn triangulate_point_dlt_into(
    p1: &[f64; 12],
    p2: &[f64; 12],
    x1: &[f64; 2],
    x2: &[f64; 2],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<[f64; 3], VisionError> {
    let mut a = [0.0_f64; 16];
    for c in 0..4 {
        a[c] = x1[0] * p1[8 + c] - p1[c];
        a[4 + c] = x1[1] * p1[8 + c] - p1[4 + c];
        a[8 + c] = x2[0] * p2[8 + c] - p2[c];
        a[12 + c] = x2[1] * p2[8 + c] - p2[4 + c];
    }
    let mut u = [0.0; 16];
    let mut s = [0.0; 4];
    let mut vt = [0.0; 16];
    svd_jacobi(&a, (4, 4), &mut u, &mut s, &mut vt, 64, ws)?;
    let w = vt[15];
    if w.abs() <= 1e-12 {
        return Err(VisionError::DegenerateGeometry {
            reason: "triangulated homogeneous point at infinity",
        });
    }
    Ok([vt[12] / w, vt[13] / w, vt[14] / w])
}

/// Triangulates a batch of 3D points into `out` with **zero heap allocations**.
#[verified_engine::verified]
pub fn triangulate_points_into(
    p1: &[f64; 12],
    p2: &[f64; 12],
    pts1: &[[f64; 2]],
    pts2: &[[f64; 2]],
    out: &mut [[f64; 3]],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, VisionError> {
    if pts1.len() != pts2.len() || out.len() < pts1.len() {
        return Err(VisionError::DimensionMismatch {
            expected: pts1.len(),
            actual: pts2.len().min(out.len()),
        });
    }
    for i in 0..pts1.len() {
        out[i] = triangulate_point_dlt_into(p1, p2, &pts1[i], &pts2[i], ws)?;
    }
    Ok(pts1.len())
}
