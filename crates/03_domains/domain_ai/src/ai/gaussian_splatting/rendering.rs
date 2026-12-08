// [cite:gaussian_splatting]
use super::structs::Gaussian2D;
use engine_linalg::nalgebra::Vector3;

/// Maximum per-splat compositing alpha ($\alpha_{\max} = 0.99$) per Kerbl et al. (2023).
pub const MAX_SPLAT_ALPHA: f64 = 0.99;

/// Early-ray termination transmittance threshold for front-to-back compositing.
pub const TRANSMITTANCE_CUTOFF: f64 = 0.0001;

/// Computes the accumulated premultiplied RGB color and total accumulated alpha for a pixel
/// using front-to-back alpha compositing.
///
/// Returns `(rgb, 1.0 - transmittance)` with transmittance clamped to `[0.0, 1.0]`.
#[verified_engine::verified]
pub fn blend_gaussians_rgba(
    sorted_gaussians: &[Gaussian2D],
    pixel_coord: &engine_linalg::nalgebra::Point2<f64>,
) -> (Vector3<f64>, f64) {
    let mut c = Vector3::zeros();
    let mut transmittance = 1.0;

    for g in sorted_gaussians {
        let alpha = evaluate_gaussian_opacity(g, pixel_coord);
        if alpha <= 0.0 || !g.color.iter().all(|v| v.is_finite()) {
            continue;
        }
        let contribution = alpha * transmittance;
        c += g.color * contribution;
        transmittance = (transmittance * (1.0 - alpha)).clamp(0.0, 1.0);

        if transmittance < TRANSMITTANCE_CUTOFF {
            break;
        }
    }

    (c, (1.0 - transmittance).clamp(0.0, 1.0))
}

/// Computes the accumulated color for a pixel using alpha blending.
///
/// C = sum(c_i * alpha_i * T_i)
/// where T_i = prod(1 - alpha_j) for j < i
#[verified_engine::verified]
pub fn blend_gaussians(
    sorted_gaussians: &[Gaussian2D],
    pixel_coord: &engine_linalg::nalgebra::Point2<f64>,
) -> Vector3<f64> {
    blend_gaussians_rgba(sorted_gaussians, pixel_coord).0
}

/// Evaluates the opacity of a 2D Gaussian at a specific point, clamped to `[0.0, 0.99]`.
///
/// Returns `0.0` on non-finite inputs, non-positive opacity, or invalid quadratic form power.
#[inline]
#[verified_engine::verified]
pub fn evaluate_gaussian_opacity(
    gaussian: &Gaussian2D,
    point: &engine_linalg::nalgebra::Point2<f64>,
) -> f64 {
    if !point.x.is_finite()
        || !point.y.is_finite()
        || !gaussian.mean.x.is_finite()
        || !gaussian.mean.y.is_finite()
        || !gaussian.opacity.is_finite()
        || gaussian.opacity <= 0.0
    {
        return 0.0;
    }

    let a = gaussian.conic[(0, 0)];
    let b = gaussian.conic[(0, 1)];
    let c = gaussian.conic[(1, 1)];
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return 0.0;
    }

    let dx = point.x - gaussian.mean.x;
    let dy = point.y - gaussian.mean.y;
    let power = a * dx * dx + 2.0 * b * dx * dy + c * dy * dy;

    if !power.is_finite() || !(-16.0..=0.0).contains(&power) {
        return 0.0;
    }

    (gaussian.opacity * power.exp()).clamp(0.0, MAX_SPLAT_ALPHA)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_linalg::nalgebra::{Matrix2, Point2};

    #[test]
    #[verified_engine::verified]
    fn test_evaluate_gaussian() {
        let g = Gaussian2D {
            mean: Point2::new(0.0, 0.0),
            conic: Matrix2::from_diagonal_element(-0.5),
            opacity: 1.0,
            color: Vector3::new(1.0, 0.0, 0.0),
            depth: 1.0,
        };

        // At mean, exp(0) = 1, clamped to MAX_SPLAT_ALPHA = 0.99
        let opacity = evaluate_gaussian_opacity(&g, &Point2::new(0.0, 0.0));
        assert!((opacity - MAX_SPLAT_ALPHA).abs() < math_commons::registry::TOLERANCE_FAST);

        // At 1 sigma away (x=1), exp(-0.5) = 0.6065
        let opacity_sigma = evaluate_gaussian_opacity(&g, &Point2::new(1.0, 0.0));
        assert!((opacity_sigma - (-0.5f64).exp()).abs() < math_commons::registry::TOLERANCE_FAST);

        // Far away point (power < -16.0), early exit returns 0.0
        let opacity_far = evaluate_gaussian_opacity(&g, &Point2::new(10.0, 0.0));
        assert_eq!(opacity_far, 0.0);

        // Positive power (invalid conic), early exit returns 0.0
        let g_pos = Gaussian2D {
            conic: Matrix2::from_diagonal_element(0.5),
            ..g.clone()
        };
        assert_eq!(
            evaluate_gaussian_opacity(&g_pos, &Point2::new(1.0, 0.0)),
            0.0
        );

        // Invalid / out-of-range inputs return 0.0 or clamp to [0.0, 0.99]
        let g_over = Gaussian2D {
            opacity: 2.5,
            ..g.clone()
        };
        assert_eq!(
            evaluate_gaussian_opacity(&g_over, &Point2::new(0.0, 0.0)),
            MAX_SPLAT_ALPHA
        );
        let g_neg = Gaussian2D {
            opacity: -0.5,
            ..g.clone()
        };
        assert_eq!(
            evaluate_gaussian_opacity(&g_neg, &Point2::new(0.0, 0.0)),
            0.0
        );
        assert_eq!(
            evaluate_gaussian_opacity(&g, &Point2::new(f64::NAN, 0.0)),
            0.0
        );
    }

    #[test]
    #[verified_engine::verified]
    fn test_blend_gaussians_and_rgba() {
        let g1 = Gaussian2D {
            mean: Point2::new(0.0, 0.0),
            conic: Matrix2::from_diagonal_element(-0.5),
            opacity: 0.5,
            color: Vector3::new(1.0, 0.0, 0.0),
            depth: 1.0,
        };
        let g2 = Gaussian2D {
            mean: Point2::new(0.0, 0.0),
            conic: Matrix2::from_diagonal_element(-0.5),
            opacity: 0.5,
            color: Vector3::new(0.0, 1.0, 0.0),
            depth: 2.0,
        };

        let gaussians = vec![g1, g2];
        let (color, alpha) = blend_gaussians_rgba(&gaussians, &Point2::new(0.0, 0.0));
        assert!((color.x - 0.5).abs() < math_commons::registry::TOLERANCE_FAST);
        assert!((color.y - 0.25).abs() < math_commons::registry::TOLERANCE_FAST);
        assert!((color.z - 0.0).abs() < math_commons::registry::TOLERANCE_FAST);
        assert!((alpha - 0.75).abs() < math_commons::registry::TOLERANCE_FAST);
        assert_eq!(blend_gaussians(&gaussians, &Point2::new(0.0, 0.0)), color);
    }
}
