// [cite:pure_math]
use super::HyperbolicError;
use num_complex::Complex64;
use std::f64::consts::{PI, TAU};

/// Maps `target` into the tangent frame at `curr` via $\frac{p - v}{(1 - |v|^2) - \bar{v}(p - v)}$.
#[verified_engine::verified]
fn mobius_from_curr(curr: Complex64, r_curr: f64, target: Complex64) -> Option<Complex64> {
    let r_t = target.re.hypot(target.im);
    let p = if r_t > 1.0 { target / r_t } else { target };
    let dp = p - curr;
    let den = Complex64::new((1.0 - r_curr) * (1.0 + r_curr), 0.0) - curr.conj() * dp;
    if den.norm_sqr() <= 1.0e-60 {
        return None;
    }
    let u = dp / den;
    if u.re.hypot(u.im) <= 1.0e-14 {
        None
    } else {
        Some(u)
    }
}

/// Detects CCW (`Some(true)`) vs CW (`Some(false)`) winding using vertex-anchored relative shoelace area.
#[verified_engine::verified]
fn detect_polygon_ccw(vertices: &[Complex64]) -> Option<bool> {
    assert!(vertices.len() >= 3);
    let v0 = vertices[0];
    if !v0.re.is_finite() || !v0.im.is_finite() {
        return None;
    }
    let mut twice_area = 0.0;
    let mut max_chord_sq = 0.0_f64;
    for i in 1..(vertices.len() - 1) {
        let a = vertices[i] - v0;
        let b = vertices[i + 1] - v0;
        max_chord_sq = max_chord_sq.max(a.norm_sqr()).max(b.norm_sqr());
        twice_area += a.re * b.im - a.im * b.re;
    }
    if !twice_area.is_finite()
        || !max_chord_sq.is_finite()
        || max_chord_sq <= 1.0e-30
        || twice_area.abs() <= 1.0e-12 * max_chord_sq
    {
        None
    } else {
        Some(twice_area > 0.0)
    }
}

/// Computes the interior hyperbolic angle $\alpha_i \in [0, 2\pi)$ at vertex `curr`.
#[verified_engine::verified]
fn single_vertex_interior_angle(
    prev: Complex64,
    curr: Complex64,
    next: Complex64,
    is_ccw: bool,
) -> Result<f64, HyperbolicError> {
    if !curr.re.is_finite() || !curr.im.is_finite() || curr.norm_sqr() > 1.0 + 1.0e-9 {
        return Err(HyperbolicError::InvalidPolygon {
            reason: "polygon vertex lies outside the closed unit disk",
        });
    }
    if (curr - prev).norm_sqr() <= 1.0e-30 || (next - curr).norm_sqr() <= 1.0e-30 {
        return Err(HyperbolicError::InvalidPolygon {
            reason: "polygon has coincident adjacent vertices",
        });
    }
    let r_curr = curr.re.hypot(curr.im);
    if r_curr >= 1.0 - 1.0e-14 {
        return Ok(0.0);
    }
    let (Some(u_prev), Some(u_next)) = (
        mobius_from_curr(curr, r_curr, prev),
        mobius_from_curr(curr, r_curr, next),
    ) else {
        return Err(HyperbolicError::InvalidPolygon {
            reason: "polygon has coincident adjacent vertices",
        });
    };
    let (v_from, v_to) = if is_ccw {
        (u_next, u_prev)
    } else {
        (u_prev, u_next)
    };
    let cross = v_from.re * v_to.im - v_from.im * v_to.re;
    let dot = v_from.re * v_to.re + v_from.im * v_to.im;
    let mut raw = cross.atan2(dot);
    if raw < 0.0 {
        raw += TAU;
    }
    if raw >= TAU || raw == 0.0 {
        raw = 0.0;
    }
    debug_assert!(raw.is_finite() && (0.0..TAU).contains(&raw));
    Ok(raw)
}

/// Computes the exact interior hyperbolic angles $\alpha_0, \dots, \alpha_{n-1}$ of a geodesic $n$-gon in $\overline{\mathbb{D}}$.
#[verified_engine::verified]
pub fn hyperbolic_polygon_angles(
    vertices: &[Complex64],
    out_angles: &mut [f64],
) -> Result<usize, HyperbolicError> {
    let n = vertices.len();
    if n < 3 {
        return Err(HyperbolicError::InvalidPolygon {
            reason: "polygon requires at least 3 vertices",
        });
    }
    if out_angles.len() < n {
        return Err(HyperbolicError::InvalidPolygon {
            reason: "output angle slice is smaller than vertex count",
        });
    }
    let Some(is_ccw) = detect_polygon_ccw(vertices) else {
        return Err(HyperbolicError::InvalidPolygon {
            reason: "polygon vertices are collinear or degenerate",
        });
    };
    for i in 0..n {
        let prev = vertices[(i + n - 1) % n];
        let curr = vertices[i];
        let next = vertices[(i + 1) % n];
        out_angles[i] = single_vertex_interior_angle(prev, curr, next, is_ccw)?;
    }
    assert!(n >= 3);
    Ok(n)
}

/// Computes the exact Gauss-Bonnet hyperbolic area $(n - 2)\pi - \sum_{i=0}^{n-1} \alpha_i$ ($K = -1$) of a simple geodesic $n$-gon.
#[verified_engine::verified]
pub fn gauss_bonnet_polygon_area(vertices: &[Complex64]) -> Result<f64, HyperbolicError> {
    let n = vertices.len();
    if n < 3 {
        return Err(HyperbolicError::InvalidPolygon {
            reason: "polygon requires at least 3 vertices",
        });
    }
    let Some(is_ccw) = detect_polygon_ccw(vertices) else {
        return Err(HyperbolicError::InvalidPolygon {
            reason: "polygon vertices are collinear or degenerate",
        });
    };
    let mut angle_sum = 0.0;
    for i in 0..n {
        let prev = vertices[(i + n - 1) % n];
        let curr = vertices[i];
        let next = vertices[(i + 1) % n];
        angle_sum += single_vertex_interior_angle(prev, curr, next, is_ccw)?;
    }
    let gb_area = ((n - 2) as f64) * PI - angle_sum;
    if !gb_area.is_finite() || gb_area <= 0.0 {
        return Err(HyperbolicError::InvalidPolygon {
            reason: "polygon does not enclose positive hyperbolic area",
        });
    }
    assert!(gb_area > 0.0);
    Ok(gb_area)
}
