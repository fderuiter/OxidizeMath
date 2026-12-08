// [cite:cs]
//! `FlatBvh`-backed zero-allocation point-to-plane Iterative Closest Point (`ICP`).

use super::registration::{RigidTransform3D, mul3};
use crate::error::VisionError;
use engine_linalg::{SolverWorkspace, lu_solve};
use oxidize_core::mesh::FlatBvh;

/// Configuration parameters for point-to-plane [`icp_point_to_plane_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IcpConfig {
    /// Maximum Gauss-Newton ICP iterations.
    pub max_iterations: usize,
    /// Convergence tolerance on incremental pose step norm $\|\Delta \boldsymbol{\xi}\|_2$.
    pub tolerance: f64,
    /// Maximum correspondence Euclidean distance (`f64::INFINITY` accepts all pairs).
    pub max_correspondence_dist: f64,
    /// Levenberg-Marquardt diagonal damping $\lambda \ge 0$ for the $6 \times 6$ normal matrix.
    pub damping: f64,
}

impl Default for IcpConfig {
    fn default() -> Self {
        Self {
            max_iterations: 40,
            tolerance: 1e-8,
            max_correspondence_dist: f64::INFINITY,
            damping: 1e-9,
        }
    }
}

/// Convergence report returned by [`icp_point_to_plane_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IcpResult {
    /// Estimated rigid transform aligning source points to the target surface.
    pub transform: RigidTransform3D,
    /// Number of iterations executed.
    pub iterations: usize,
    /// Number of inlier correspondences used in the final iteration.
    pub inliers: usize,
    /// Whether the pose update norm dropped below `config.tolerance`.
    pub converged: bool,
}

#[verified_engine::verified]
fn rodrigues_so3(w: &[f64; 3]) -> [f64; 9] {
    let theta = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
    if theta < 1e-12 {
        return [1.0, -w[2], w[1], w[2], 1.0, -w[0], -w[1], w[0], 1.0];
    }
    let ux = w[0] / theta;
    let uy = w[1] / theta;
    let uz = w[2] / theta;
    let c = theta.cos();
    let s = theta.sin();
    let omc = 1.0 - c;
    [
        c + ux * ux * omc,
        ux * uy * omc - uz * s,
        ux * uz * omc + uy * s,
        uy * ux * omc + uz * s,
        c + uy * uy * omc,
        uy * uz * omc - ux * s,
        uz * ux * omc - uy * s,
        uz * uy * omc + ux * s,
        c + uz * uz * omc,
    ]
}

#[verified_engine::verified]
fn accumulate_point_to_plane(
    source: &[[f64; 3]],
    target_bvh: &FlatBvh,
    target_normals: &[[f64; 3]],
    tf: &RigidTransform3D,
    max_dist: f64,
) -> ([f64; 36], [f64; 6], usize, f64) {
    let mut ata = [0.0_f64; 36];
    let mut atb = [0.0_f64; 6];
    let mut inliers = 0usize;
    let mut err_sq = 0.0_f64;
    for p in source {
        let tp = tf.transform_point(p);
        let Some((idx, q, dist)) = target_bvh.nearest_point(&tp) else {
            continue;
        };
        if dist > max_dist {
            continue;
        }
        let n = target_normals[idx];
        let r = (tp[0] - q[0]) * n[0] + (tp[1] - q[1]) * n[1] + (tp[2] - q[2]) * n[2];
        let j = [
            tp[1] * n[2] - tp[2] * n[1],
            tp[2] * n[0] - tp[0] * n[2],
            tp[0] * n[1] - tp[1] * n[0],
            n[0],
            n[1],
            n[2],
        ];
        for row in 0..6 {
            atb[row] -= j[row] * r;
            for col in 0..6 {
                ata[row * 6 + col] += j[row] * j[col];
            }
        }
        err_sq += r * r;
        inliers += 1;
    }
    (ata, atb, inliers, err_sq)
}

/// Refines a rigid 3D alignment of `source` onto a `FlatBvh`-indexed target surface with
/// per-point unit normals `target_normals` via linearized point-to-plane Gauss-Newton ICP
/// with **zero heap allocations**.
///
/// ## Mathematical Formulation
/// Iteratively queries nearest target points $(\mathbf{q}_i, \mathbf{n}_i)$ using [`FlatBvh`]
/// and minimizes $\sum_i \bigl((\Delta R\,\mathbf{p}'_i + \Delta \mathbf{t} - \mathbf{q}_i)\cdot \mathbf{n}_i\bigr)^2$
/// via the $6 \times 6$ linearized normal system $(J^T J + \lambda I)\Delta\boldsymbol{\xi} = -J^T \mathbf{r}$,
/// updating $R \leftarrow \exp([\Delta\boldsymbol{\omega}]_\times) R$ and
/// $\mathbf{t} \leftarrow \exp([\Delta\boldsymbol{\omega}]_\times)\mathbf{t} + \Delta\mathbf{t}$.
///
/// Reference: Chen & Medioni (1992), DOI: `10.1016/0262-8856(92)90066-C`; Low (2004);
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Exact Rodrigues exponential map updates preserve $R \in SO(3)$ across all iterations, while
/// Levenberg-Marquardt damping $\lambda \ge 0$ prevents singular normal matrices on planar scenes.
///
/// # Domain of Validity
/// Requires `source.len() >= 6`, `target_bvh.len() == target_normals.len() >= 6`, and finite inputs.
#[verified_engine::verified]
pub fn icp_point_to_plane_into(
    source: &[[f64; 3]],
    target_bvh: &FlatBvh,
    target_normals: &[[f64; 3]],
    initial: RigidTransform3D,
    config: IcpConfig,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<IcpResult, VisionError> {
    if source.len() < 6 || target_bvh.len() != target_normals.len() || target_bvh.is_empty() {
        return Err(VisionError::DimensionMismatch {
            expected: target_bvh.len().max(6),
            actual: target_normals.len().min(source.len()),
        });
    }
    let mut tf = RigidTransform3D {
        scale: 1.0,
        ..initial
    };
    let mut pivots = [0usize; 6];
    let mut delta = [0.0_f64; 6];
    let mut iterations = 0usize;
    let mut inliers = 0usize;
    let mut converged = false;

    for iter in 0..config.max_iterations {
        iterations = iter + 1;
        let (mut ata, atb, cnt, err_sq) = accumulate_point_to_plane(
            source,
            target_bvh,
            target_normals,
            &tf,
            config.max_correspondence_dist,
        );
        inliers = cnt;
        if cnt < 6 {
            return Err(VisionError::DegenerateGeometry {
                reason: "fewer than 6 ICP point-to-plane inliers",
            });
        }
        tf.rmse = (err_sq / cnt as f64).sqrt();
        for d in 0..6 {
            ata[d * 6 + d] += config.damping;
        }
        lu_solve(&ata, &atb, &mut delta, 6, &mut pivots, ws)?;
        let dr = rodrigues_so3(&[delta[0], delta[1], delta[2]]);
        tf.rotation = mul3(&dr, &tf.rotation);
        let old_t = tf.translation;
        tf.translation = [
            dr[0] * old_t[0] + dr[1] * old_t[1] + dr[2] * old_t[2] + delta[3],
            dr[3] * old_t[0] + dr[4] * old_t[1] + dr[5] * old_t[2] + delta[4],
            dr[6] * old_t[0] + dr[7] * old_t[1] + dr[8] * old_t[2] + delta[5],
        ];
        let step = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
        if step < config.tolerance {
            converged = true;
            break;
        }
    }
    Ok(IcpResult {
        transform: tf,
        iterations,
        inliers,
        converged,
    })
}
