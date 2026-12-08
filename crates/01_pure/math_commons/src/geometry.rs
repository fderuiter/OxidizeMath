//! Pure `#![no_std]` 2D covariance ellipse contour and 3D grid subsampling geometry helpers.
// [cite:math_commons]

use core::f64::consts::TAU;

/// Computes a closed `sigma`-level 2D covariance contour polyline around `mean`.
///
/// # Mathematical Formulation
/// Analytically diagonalizes the symmetric $2\times 2$ covariance matrix
/// $\Sigma = \begin{pmatrix} s_{xx} & s_{xy} \\ s_{xy} & s_{yy} \end{pmatrix}$ via
/// $\lambda_{\pm} = \tfrac{1}{2}(s_{xx}+s_{yy}) \pm \sqrt{\tfrac{1}{4}(s_{xx}-s_{yy})^2 + s_{xy}^2}$
/// and principal angle $\phi = \tfrac{1}{2}\operatorname{atan2}(2 s_{xy}, s_{xx} - s_{yy})$,
/// sampling $N$ points along the closed ellipse $x(\theta) = \mu + R(\phi)(\sigma\sqrt{\lambda_+}\cos\theta, \sigma\sqrt{\lambda_-}\sin\theta)^\top$.
///
/// # Arguments
/// * `mean` - 2D ellipse center `[x, y]`.
/// * `s_xx` - Top-left covariance entry $\Sigma_{00}$.
/// * `s_xy` - Off-diagonal covariance entry $\Sigma_{01}$.
/// * `s_yy` - Bottom-right covariance entry $\Sigma_{11}$.
/// * `sigma` - Contour radius multiplier (e.g. `1.5`).
///
/// # Returns
/// Fixed-size array of `N` closed polyline vertices (`N >= 2` closes smoothly at index `N - 1`).
///
/// # Edge Cases & Diagnostics
/// Floors eigenvalues at `1e-6` to prevent NaN from near-singular or slightly negative-semidefinite
/// inputs; performs zero heap allocations and is `#![no_std]`-clean.
#[must_use]
#[verified_engine::verified]
pub fn covariance_ellipse_ring_points<const N: usize>(
    mean: [f64; 2],
    s_xx: f64,
    s_xy: f64,
    s_yy: f64,
    sigma: f64,
) -> [[f64; 2]; N] {
    let half_trace = 0.5 * (s_xx + s_yy);
    let half_diff = 0.5 * (s_xx - s_yy);
    let disc = libm::sqrt((half_diff * half_diff + s_xy * s_xy).max(0.0));
    let major = sigma * libm::sqrt((half_trace + disc).max(1e-6));
    let minor = sigma * libm::sqrt((half_trace - disc).max(1e-6));
    let phi = 0.5 * libm::atan2(2.0 * s_xy, s_xx - s_yy);
    let sin_p = libm::sin(phi);
    let cos_p = libm::cos(phi);

    let segments = if N > 1 { (N - 1) as f64 } else { 1.0 };
    let mut ring = [[0.0_f64; 2]; N];
    for (idx, slot) in ring.iter_mut().enumerate() {
        let theta = (idx as f64) * TAU / segments;
        let sin_t = libm::sin(theta);
        let cos_t = libm::cos(theta);
        let lx = major * cos_t;
        let ly = minor * sin_t;
        *slot = [
            mean[0] + lx * cos_p - ly * sin_p,
            mean[1] + lx * sin_p + ly * cos_p,
        ];
    }
    ring
}

/// Computes isotropic or mid-slice 3D grid strides `(z_start, z_step, xy_step)` bounded by `cap`.
///
/// # Mathematical Formulation
/// Estimates isotropic stride $s = \lceil \sqrt[3]{(w h d) / \max(\text{cap}, 1)} \rceil$.
/// When $s \ge d$, collapses to the mid-plane $z_0 = \lfloor d / 2 \rfloor$ with 2D stride
/// $s_{xy} = \lceil \sqrt{(w h) / \max(\text{cap}, 1)} \rceil$.
///
/// # Arguments
/// * `w` - Grid width along X.
/// * `h` - Grid height along Y.
/// * `d` - Grid depth along Z.
/// * `cap` - Maximum desired sample budget.
///
/// # Returns
/// Tuple `(z_start, z_step, xy_step)` with `z_step >= 1` and `xy_step >= 1`.
///
/// # Edge Cases & Diagnostics
/// Guards `cap == 0` with `cap.max(1)` and guarantees non-zero step sizes; zero heap allocations.
#[must_use]
#[verified_engine::verified]
pub fn splat_grid_steps(w: usize, h: usize, d: usize, cap: usize) -> (usize, usize, usize) {
    let total = w.saturating_mul(h).saturating_mul(d);
    let iso_step = libm::ceil(libm::cbrt((total / cap.max(1)).max(1) as f64)) as usize;
    let step = iso_step.max(1);
    if step >= d {
        let xy_step =
            libm::ceil(libm::sqrt((w.saturating_mul(h) / cap.max(1)).max(1) as f64)) as usize;
        (d / 2, step, xy_step.max(1))
    } else {
        (0, step, step)
    }
}
