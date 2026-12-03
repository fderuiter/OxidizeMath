//! Intrinsic Poincaré/Klein metrics, geodesic arcs, conformal angles, and Gauss-Bonnet defects.

use super::{
    HYPERBOLIC_CURVATURE, HyperbolicModel, Su11HyperbolicError, clamp_to_disk,
    is_hyperbolic_schlafli, klein_to_poincare, poincare_to_klein,
};
use num_complex::Complex64;
use std::f64::consts::PI;

/// Returns the conformal metric factor $\lambda(z) = \frac{2}{1 - |z|^2}$ for $ds = \lambda(z)|dz|$.
#[must_use]
#[verified_engine::verified]
pub fn conformal_metric_factor(z: Complex64) -> f64 {
    let zc = clamp_to_disk(z);
    2.0 / (1.0 - zc.norm_sqr()).max(1e-18)
}

/// Returns the exact constant Gaussian curvature $K = -1.0$ of the unit hyperbolic disk.
#[must_use]
#[verified_engine::verified]
pub fn gaussian_curvature() -> f64 {
    HYPERBOLIC_CURVATURE
}

/// Evaluates Liouville's intrinsic curvature formula $K(z) = -\frac{\Delta \ln \lambda(z)}{\lambda(z)^2}$
/// analytically on unclipped interior points of $\mathbb{D}$ ($K = -1.0$).
#[must_use]
#[verified_engine::verified]
pub fn intrinsic_gaussian_curvature(z: Complex64) -> f64 {
    let z_in = if !z.re.is_finite() || !z.im.is_finite() {
        Complex64::new(0.0, 0.0)
    } else {
        let r = z.re.hypot(z.im);
        if r < 1.0 { z } else { clamp_to_disk(z) }
    };
    let r = z_in.re.hypot(z_in.im).min(1.0_f64.next_down());
    let one_minus_r2 = ((1.0 - r) * (1.0 + r)).max(f64::MIN_POSITIVE);
    // Analytical Liouville identity: ln lambda(z) = ln 2 - ln(1 - |z|^2),
    // so Delta(ln lambda) = 4 / (1 - |z|^2)^2 and lambda(z)^2 = 4 / (1 - |z|^2)^2.
    let inv_omr2 = 1.0 / one_minus_r2;
    let laplacian_ln_lambda = 4.0 * inv_omr2 * inv_omr2;
    let lambda = 2.0 * inv_omr2;
    -laplacian_ln_lambda / (lambda * lambda)
}

/// Computes the intrinsic hyperbolic distance $d_{\mathbb{D}}(z_1, z_2) = 2 \operatorname{artanh}\!\left|\frac{z_1 - z_2}{1 - \bar{z}_1 z_2}\right|$.
#[must_use]
#[verified_engine::verified]
pub fn poincare_distance(z1: Complex64, z2: Complex64) -> f64 {
    let a = clamp_to_disk(z1);
    let b = clamp_to_disk(z2);
    let den = Complex64::new(1.0, 0.0) - a.conj() * b;
    if den.norm_sqr() <= 1e-30 {
        return 0.0;
    }
    let pseudo_dist = ((a - b) / den).norm().min(1.0 - 1e-12);
    2.0 * pseudo_dist.atanh()
}

/// Computes the intrinsic hyperbolic distance between two Beltrami-Klein coordinates $w_1, w_2 \in \mathbb{K}$.
#[must_use]
#[verified_engine::verified]
pub fn klein_distance(w1: Complex64, w2: Complex64) -> f64 {
    poincare_distance(klein_to_poincare(w1), klein_to_poincare(w2))
}

/// Unique Poincaré geodesic segment connecting `start` and `end`, represented either as a
/// Euclidean circle orthogonal to $|z| = 1$ or a diameter chord through the origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeodesicArc {
    /// Start point in Poincaré disk coordinates.
    pub start: Complex64,
    /// End point in Poincaré disk coordinates.
    pub end: Complex64,
    /// Orthogonal Euclidean circle center $C$ ($|C|^2 - R^2 = 1$) when `!is_diameter`.
    pub circle_center: Complex64,
    /// Orthogonal Euclidean circle radius $R$ when `!is_diameter`.
    pub circle_radius: f64,
    /// True when `start`, `end`, and `0` are collinear.
    pub is_diameter: bool,
}

impl GeodesicArc {
    /// Solves the unique orthogonal circle or diameter through `start` and `end` in $\mathbb{D}$.
    #[must_use]
    #[verified_engine::verified]
    pub fn through_points(start: Complex64, end: Complex64) -> Self {
        let p1 = clamp_to_disk(start);
        let p2 = clamp_to_disk(end);
        let cross = p1.re * p2.im - p1.im * p2.re;
        if cross.abs() <= 1e-11 {
            return Self {
                start: p1,
                end: p2,
                circle_center: Complex64::new(0.0, 0.0),
                circle_radius: 0.0,
                is_diameter: true,
            };
        }
        let r1 = 0.5 * (p1.norm_sqr() + 1.0);
        let r2 = 0.5 * (p2.norm_sqr() + 1.0);
        let cx = (r1 * p2.im - r2 * p1.im) / cross;
        let cy = (p1.re * r2 - p2.re * r1) / cross;
        let center = Complex64::new(cx, cy);
        let radius = (center.norm_sqr() - 1.0).max(0.0).sqrt();
        Self {
            start: p1,
            end: p2,
            circle_center: center,
            circle_radius: radius,
            is_diameter: radius <= 1e-12,
        }
    }

    /// Samples `out.len()` points along the geodesic in `model` coordinates without heap allocation.
    #[verified_engine::verified]
    pub fn sample_into(&self, model: HyperbolicModel, out: &mut [Complex64]) -> usize {
        let n = out.len();
        if n == 0 {
            return 0;
        }
        if n == 1 {
            out[0] = match model {
                HyperbolicModel::Poincare => self.start,
                HyperbolicModel::Klein => poincare_to_klein(self.start),
            };
            return 1;
        }
        if matches!(model, HyperbolicModel::Klein) {
            let k1 = poincare_to_klein(self.start);
            let k2 = poincare_to_klein(self.end);
            let denom = (n - 1) as f64;
            for (idx, slot) in out.iter_mut().enumerate() {
                let t = (idx as f64) / denom;
                *slot = clamp_to_disk(k1 * (1.0 - t) + k2 * t);
            }
            return n;
        }
        self.sample_poincare_into(out)
    }

    #[verified_engine::verified]
    fn sample_poincare_into(&self, out: &mut [Complex64]) -> usize {
        let n = out.len();
        let denom = (n - 1) as f64;
        if self.is_diameter {
            for (idx, slot) in out.iter_mut().enumerate() {
                let t = (idx as f64) / denom;
                *slot = clamp_to_disk(self.start * (1.0 - t) + self.end * t);
            }
            return n;
        }
        let d1 = self.start - self.circle_center;
        let d2 = self.end - self.circle_center;
        let theta1 = d1.im.atan2(d1.re);
        let theta2 = d2.im.atan2(d2.re);
        let mut delta = theta2 - theta1;
        if delta > PI {
            delta -= 2.0 * PI;
        } else if delta < -PI {
            delta += 2.0 * PI;
        }
        for (idx, slot) in out.iter_mut().enumerate() {
            let t = (idx as f64) / denom;
            let ang = theta1 + t * delta;
            let pt = self.circle_center
                + Complex64::new(
                    self.circle_radius * ang.cos(),
                    self.circle_radius * ang.sin(),
                );
            *slot = clamp_to_disk(pt);
        }
        n
    }
}

/// Maps `target` into the tangent frame centered at `vertex` via $\frac{p - v}{(1 - |v|^2) - \bar{v}(p - v)}$.
#[verified_engine::verified]
fn mobius_tangent_from_vertex(vertex: Complex64, target: Complex64) -> Option<Complex64> {
    if !vertex.re.is_finite()
        || !vertex.im.is_finite()
        || !target.re.is_finite()
        || !target.im.is_finite()
    {
        return None;
    }
    let r_v = vertex.re.hypot(vertex.im);
    if r_v >= 1.0 - 1.0e-15 {
        return None;
    }
    let r_t = target.re.hypot(target.im);
    let p = if r_t > 1.0 { target / r_t } else { target };
    let dp = p - vertex;
    let one_minus_rv2 = (1.0 - r_v) * (1.0 + r_v);
    let den = Complex64::new(one_minus_rv2, 0.0) - vertex.conj() * dp;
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

/// Computes the counterclockwise conformal angle in $[0, 2\pi)$ at `vertex` from geodesic ray `p1` to `p2`.
#[must_use]
#[verified_engine::verified]
pub fn geodesic_interior_angle(vertex: Complex64, p1: Complex64, p2: Complex64) -> f64 {
    let (Some(u1), Some(u2)) = (
        mobius_tangent_from_vertex(vertex, p1),
        mobius_tangent_from_vertex(vertex, p2),
    ) else {
        return 0.0;
    };
    let cross = u1.re * u2.im - u1.im * u2.re;
    let dot = u1.re * u2.re + u1.im * u2.im;
    let raw = cross.atan2(dot);
    let tau = 2.0 * PI;
    let wrapped = if raw < 0.0 { raw + tau } else { raw };
    if wrapped >= tau { 0.0 } else { wrapped }
}

/// Intrinsic Gauss-Bonnet invariants of a geodesic triangle $\triangle ABC \subset \mathbb{H}^2$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussBonnetSummary {
    /// Interior conformal angles $[\alpha, \beta, \gamma]$ in radians.
    pub angles: [f64; 3],
    /// Sum of interior angles $\alpha + \beta + \gamma < \pi$.
    pub angle_sum: f64,
    /// Angular defect $\pi - (\alpha + \beta + \gamma) \ge 0$.
    pub angular_defect: f64,
    /// Intrinsic hyperbolic area $\iint_{\triangle} dA = \frac{\pi - (\alpha + \beta + \gamma)}{-K}$.
    pub area: f64,
    /// Hyperbolic side lengths $[d(A, B), d(B, C), d(C, A)]$.
    pub side_lengths: [f64; 3],
}

/// Evaluates the side lengths, interior angles, angular defect, and Gauss-Bonnet area of $\triangle ABC$.
#[must_use]
#[verified_engine::verified]
pub fn gauss_bonnet_triangle(a: Complex64, b: Complex64, c: Complex64) -> GaussBonnetSummary {
    let side_lengths = [
        poincare_distance(a, b),
        poincare_distance(b, c),
        poincare_distance(c, a),
    ];
    let orient = match (
        mobius_tangent_from_vertex(a, b),
        mobius_tangent_from_vertex(a, c),
    ) {
        (Some(ub), Some(uc)) => {
            let n = (ub.re.hypot(ub.im) * uc.re.hypot(uc.im)).max(1.0e-30);
            (ub.re * uc.im - ub.im * uc.re) / n
        }
        _ => 0.0,
    };
    if !orient.is_finite()
        || orient.abs() <= 1.0e-13
        || side_lengths.iter().any(|&s| !s.is_finite() || s <= 1.0e-13)
    {
        return GaussBonnetSummary {
            angles: [0.0, 0.0, 0.0],
            angle_sum: 0.0,
            angular_defect: 0.0,
            area: 0.0,
            side_lengths,
        };
    }
    let (alpha, beta, gamma) = if orient > 0.0 {
        (
            geodesic_interior_angle(a, b, c),
            geodesic_interior_angle(b, c, a),
            geodesic_interior_angle(c, a, b),
        )
    } else {
        (
            geodesic_interior_angle(a, c, b),
            geodesic_interior_angle(b, a, c),
            geodesic_interior_angle(c, b, a),
        )
    };
    let angle_sum = alpha + beta + gamma;
    let defect = (PI - angle_sum).max(0.0);
    let area = defect / (-HYPERBOLIC_CURVATURE);
    GaussBonnetSummary {
        angles: [alpha, beta, gamma],
        angle_sum,
        angular_defect: defect,
        area,
        side_lengths,
    }
}

/// Returns the exact Gauss-Bonnet area $(p - 2)\pi - \frac{2\pi p}{q}$ of a regular $\{p, q\}$ tile.
#[verified_engine::verified]
pub fn regular_polygon_gauss_bonnet_area(p: usize, q: usize) -> Result<f64, Su11HyperbolicError> {
    if !is_hyperbolic_schlafli(p, q) {
        return Err(Su11HyperbolicError::NonHyperbolicSchlafli { p, q });
    }
    let pf = p as f64;
    let qf = q as f64;
    let angle_defect = (pf - 2.0) * PI - (2.0 * PI * pf) / qf;
    Ok(angle_defect / (-HYPERBOLIC_CURVATURE))
}

// [cite:modular_polynomials_review]
