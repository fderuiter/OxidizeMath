// [cite:cs]
//! Kabsch-Umeyama rigid and similarity 3D point-cloud registration over `engine_linalg::svd_jacobi`.

use crate::error::VisionError;
use engine_linalg::{SolverWorkspace, svd_jacobi};

/// 3D similarity/rigid transform $\mathbf{y} = s R \mathbf{x} + \mathbf{t}$ with $R \in SO(3)$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidTransform3D {
    /// Row-major $3 \times 3$ proper rotation matrix $R$ ($\det R = +1$).
    pub rotation: [f64; 9],
    /// Translation vector $\mathbf{t} \in \mathbb{R}^3$.
    pub translation: [f64; 3],
    /// Positive isotropic scale factor $s > 0$ (`1.0` for rigid Euclidean motions).
    pub scale: f64,
    /// Root-mean-square alignment residual over the source-target pairs.
    pub rmse: f64,
}

impl RigidTransform3D {
    /// Identity rigid transform ($R = I_3$, $\mathbf{t} = \mathbf{0}$, $s = 1$).
    #[must_use]
    #[verified_engine::verified]
    pub const fn identity() -> Self {
        Self {
            rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            translation: [0.0; 3],
            scale: 1.0,
            rmse: 0.0,
        }
    }

    /// Applies $\mathbf{y} = s R \mathbf{x} + \mathbf{t}$ to a 3D point.
    #[must_use]
    #[verified_engine::verified]
    pub fn transform_point(&self, p: &[f64; 3]) -> [f64; 3] {
        let r = &self.rotation;
        let s = self.scale;
        [
            s * (r[0] * p[0] + r[1] * p[1] + r[2] * p[2]) + self.translation[0],
            s * (r[3] * p[0] + r[4] * p[1] + r[5] * p[2]) + self.translation[1],
            s * (r[6] * p[0] + r[7] * p[1] + r[8] * p[2]) + self.translation[2],
        ]
    }
}

#[inline]
#[verified_engine::verified]
pub(crate) fn det3(m: &[f64; 9]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

#[inline]
#[verified_engine::verified]
pub(crate) fn mul3(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0; 9];
    for r in 0..3 {
        for c in 0..3 {
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
        }
    }
    out
}

#[inline]
#[verified_engine::verified]
pub(crate) fn transpose3(a: &[f64; 9]) -> [f64; 9] {
    [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]
}

#[verified_engine::verified]
fn compute_centroids(
    src: &[[f64; 3]],
    dst: &[[f64; 3]],
) -> Result<([f64; 3], [f64; 3]), VisionError> {
    let mut cs = [0.0; 3];
    let mut cd = [0.0; 3];
    for (p, q) in src.iter().zip(dst.iter()) {
        for a in 0..3 {
            if !p[a].is_finite() || !q[a].is_finite() {
                return Err(VisionError::InvalidParameter {
                    name: "point_coord",
                    value: if p[a].is_finite() { q[a] } else { p[a] },
                });
            }
            cs[a] += p[a];
            cd[a] += q[a];
        }
    }
    let inv_n = 1.0 / (src.len() as f64);
    for a in 0..3 {
        cs[a] *= inv_n;
        cd[a] *= inv_n;
    }
    Ok((cs, cd))
}

/// Computes the optimal Kabsch-Umeyama rigid (`estimate_scale = false`) or similarity
/// (`estimate_scale = true`) alignment mapping `source` onto `target` with **zero heap allocations**.
///
/// ## Mathematical Formulation
/// Minimizes $\frac{1}{N}\sum_{i=1}^N \|s R \mathbf{p}_i + \mathbf{t} - \mathbf{q}_i\|_2^2$
/// over $R \in SO(3)$, $\mathbf{t} \in \mathbb{R}^3$, and $s > 0$ via the SVD
/// $\Sigma = \frac{1}{N}\sum_i (\mathbf{q}_i - \bar{\mathbf{q}})(\mathbf{p}_i - \bar{\mathbf{p}})^T = U D V^T$,
/// setting $S = \operatorname{diag}(1, 1, \operatorname{sign}(\det(U)\det(V)))$ and $R = U S V^T$.
///
/// Reference: Umeyama (1991), DOI: `10.1109/34.88573`; Kabsch (1976), DOI: `10.1107/S0567739476001873`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Enforces $\det(R) = +1$ via the reflection sign matrix $S$, guaranteeing proper rotations in $SO(3)$
/// even under noisy or nearly planar configurations.
///
/// # Domain of Validity
/// Requires `source.len() == target.len() >= 3`, finite coordinates, and non-degenerate source
/// variance when `estimate_scale` is `true`.
#[verified_engine::verified]
pub fn kabsch_umeyama_into(
    source: &[[f64; 3]],
    target: &[[f64; 3]],
    estimate_scale: bool,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<RigidTransform3D, VisionError> {
    if source.len() != target.len() || source.len() < 3 {
        return Err(VisionError::DimensionMismatch {
            expected: source.len().max(3),
            actual: target.len(),
        });
    }
    let (cs, cd) = compute_centroids(source, target)?;
    let n = source.len() as f64;
    let mut cov = [0.0_f64; 9];
    let mut var_src = 0.0_f64;
    for (p, q) in source.iter().zip(target.iter()) {
        let dp = [p[0] - cs[0], p[1] - cs[1], p[2] - cs[2]];
        let dq = [q[0] - cd[0], q[1] - cd[1], q[2] - cd[2]];
        var_src += dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2];
        for r in 0..3 {
            for c in 0..3 {
                cov[r * 3 + c] += dq[r] * dp[c];
            }
        }
    }
    var_src /= n;
    for v in &mut cov {
        *v /= n;
    }
    let mut u = [0.0; 9];
    let mut s = [0.0; 3];
    let mut vt = [0.0; 9];
    svd_jacobi(&cov, (3, 3), &mut u, &mut s, &mut vt, 64, ws)?;
    let sign = if det3(&u) * det3(&vt) < 0.0 {
        -1.0
    } else {
        1.0
    };
    let mut u_signed = u;
    u_signed[2] *= sign;
    u_signed[5] *= sign;
    u_signed[8] *= sign;
    let rot = mul3(&u_signed, &vt);
    debug_assert!((det3(&rot) - 1.0).abs() < 1e-6);
    let scale = if estimate_scale {
        if var_src <= 1e-15 {
            return Err(VisionError::DegenerateGeometry {
                reason: "zero source point variance for similarity scale",
            });
        }
        (s[0] + s[1] + sign * s[2]) / var_src
    } else {
        1.0
    };
    debug_assert!(scale.is_finite());
    let mut t = [0.0; 3];
    for r in 0..3 {
        t[r] =
            cd[r] - scale * (rot[r * 3] * cs[0] + rot[r * 3 + 1] * cs[1] + rot[r * 3 + 2] * cs[2]);
    }
    let mut tf = RigidTransform3D {
        rotation: rot,
        translation: t,
        scale,
        rmse: 0.0,
    };
    let mut err_sq = 0.0;
    for (p, q) in source.iter().zip(target.iter()) {
        let tp = tf.transform_point(p);
        err_sq += (tp[0] - q[0]).powi(2) + (tp[1] - q[1]).powi(2) + (tp[2] - q[2]).powi(2);
    }
    tf.rmse = (err_sq / n).sqrt();
    debug_assert!(tf.rmse.is_finite() && tf.rmse >= 0.0);
    Ok(tf)
}
