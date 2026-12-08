/// Represents the 2D Laplace Equation.
/// $\nabla^2 u = 0$
pub struct LaplaceEquation2D;

impl LaplaceEquation2D {
    /// Computes a single separated variable mode in Cartesian coordinates.
    /// $u(x, y) = (A \cos \lambda x + B \sin \lambda x)(C \cosh \lambda y + D \sinh \lambda y)$
    #[verified_engine::verified]
    pub fn separated_mode_cartesian(
        lambda: f64,
        x_params: (f64, f64), // A, B
        y_params: (f64, f64), // C, D
        x: f64,
        y: f64,
    ) -> f64 {
        let (a, b) = x_params;
        let (c, d) = y_params;

        let x_part = a * (lambda * x).cos() + b * (lambda * x).sin();
        let y_part = c * (lambda * y).cosh() + d * (lambda * y).sinh();

        x_part * y_part
    }

    /// Poisson's equation source term check.
    /// Returns $\rho(r)$ given $\nabla^2 u = \rho$.
    /// This is just a placeholder for the concept.
    #[verified_engine::verified]
    pub fn poisson_source(laplacian_u: f64) -> f64 {
        laplacian_u
    }
}

/// Analytical Fourier sine-series solver for the 2D Laplace equation $\Delta u = \partial_{xx} u + \partial_{yy} u = 0$ on $(0, a) \times (0, b)$.
///
/// Reference: Evans (2010), *Partial Differential Equations*, DOI: 10.1090/gsm/019; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Evaluates normalized $\sinh(n\pi y / a) / \sinh(n\pi b / a)$ ratios in log/attenuated form to avoid hyperbolic overflow at high harmonic indices $n$.
///
/// # Domain of Validity
/// Valid on finite rectangles with $a > 0$, $b > 0$ and piecewise-smooth Dirichlet boundary profiles.
pub struct RectangularLaplaceSolver {
    /// Value for `width` (width).
    pub width: f64, // a
    /// Value for `height` (height).
    pub height: f64, // b
    /// Value for `coefficients` (coefficients).
    pub coefficients: Vec<f64>, // A_n coefficients
}

impl RectangularLaplaceSolver {
    /// Evaluates the 2D Fourier-hyperbolic harmonic expansion at `(x, y)` using the
    /// log-attenuated ratio $\sinh(\lambda y)/\sinh(\lambda b) = e^{\lambda(y - b)}(1 - e^{-2\lambda y})/(1 - e^{-2\lambda b})$.
    #[verified_engine::verified]
    pub fn evaluate(&self, x: f64, y: f64) -> f64 {
        let a = self.width;
        let b = self.height;
        if !(a > 0.0 && a.is_finite() && b > 0.0 && b.is_finite() && x.is_finite() && y.is_finite())
        {
            return 0.0;
        }
        let mut u = 0.0;
        for (n_idx, &an) in self.coefficients.iter().enumerate() {
            if an == 0.0 || !an.is_finite() {
                continue;
            }
            let n = (n_idx + 1) as f64;
            let lambda = n * std::f64::consts::PI / a;
            let sin_x = (lambda * x).sin();
            if sin_x == 0.0 || y == 0.0 {
                continue;
            }
            let sign = if y < 0.0 { -1.0 } else { 1.0 };
            let ay = y.abs();
            let num = -(-2.0 * lambda * ay).exp_m1();
            let den = -(-2.0 * lambda * b).exp_m1();
            let atten = (lambda * (ay - b)).exp();
            if den > 0.0 && atten.is_finite() {
                u += an * sin_x * sign * atten * (num / den);
            }
        }
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rectangular_laplace_high_harmonic_no_nan_at_x_zero() {
        let mut coeffs = vec![0.0; 227];
        coeffs[226] = 1.0;
        let solver = RectangularLaplaceSolver {
            width: 1.0,
            height: 1.0,
            coefficients: coeffs,
        };
        let at_zero = solver.evaluate(0.0, 1.0);
        assert_eq!(at_zero, 0.0, "harmonic 227 at x=0 must be 0.0, not NaN");
        let at_mid = solver.evaluate(0.5, 1.0);
        assert!(at_mid.is_finite() && (at_mid.abs() - 1.0).abs() < 1e-12);
    }
}
