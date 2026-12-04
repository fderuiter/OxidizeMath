//! Derivative-free 1D Brent minimization combining golden-section search and inverse
//! parabolic interpolation on a bounded interval $[a, b]$.

use super::AnalysisError;

/// Result of a 1D bracketed scalar minimization on $[a, b]$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinimizationResult1D {
    /// Estimated minimizer $x^* \in [a, b]$.
    pub x_min: f64,
    /// Objective value $f(x^*)$.
    pub f_min: f64,
    /// Number of objective evaluations after initialization.
    pub iterations: usize,
    /// Whether the bracket converged within tolerance before `max_iterations`.
    pub converged: bool,
}

/// Strategy trait for derivative-free 1D scalar minimization on $[a, b]$.
pub trait Minimizer1D {
    /// Minimizes a scalar function $f(x)$ over the closed interval $[\min(a,b), \max(a,b)]$.
    #[verified_engine::verified]
    fn minimize<F>(&self, f: F, min: f64, max: f64) -> Result<MinimizationResult1D, AnalysisError>
    where
        F: FnMut(f64) -> f64;
}

/// Safeguarded 1D Brent minimizer combining golden-section contraction and parabolic interpolation:
///
/// $$
/// u = x - \frac{(x - v)^2\bigl(f(x) - f(w)\bigr) - (x - w)^2\bigl(f(x) - f(v)\bigr)}{2\Bigl[(x - v)\bigl(f(x) - f(w)\bigr) - (x - w)\bigl(f(x) - f(v)\bigr)\Bigr]}, \qquad \gamma = \frac{3 - \sqrt{5}}{2}
/// $$
///
/// Reference: Brent (1973), *Algorithms for Minimization without Derivatives*, Ch. 5;
/// Forsythe, Malcolm & Moler (1977), DOI: 10.2307/2005414;
/// [`docs/math_specs/pure_math.md`](../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Rejects collinear or out-of-bracket parabolic steps and enforces at least a half-step reduction
/// every two iterations, falling back unconditionally to golden-section contraction $\gamma \approx 0.381966$
/// with zero heap allocations.
///
/// # Domain of Validity
/// Requires finite distinct bounds $a \neq b$, strictly positive tolerance $\tau > 0$, and finite
/// scalar evaluations $f(x)$ along $[a, b]$; guaranteed to converge to the global minimum on
/// unimodal functions and a local minimum on continuous functions.
///
/// # Examples
///
/// ```
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::analysis::roots::{BrentMinimizer, Minimizer1D};
///
/// let solver = BrentMinimizer::default();
/// let res = solver.minimize(|x| (x - 1.75) * (x - 1.75) + 0.5, -2.0, 5.0).unwrap();
/// assert!((res.x_min - 1.75).abs() < 1e-7);
/// assert!((res.f_min - 0.5).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrentMinimizer {
    /// Maximum number of iterations before returning the best iterate with `converged = false`.
    pub max_iterations: usize,
    /// Relative/absolute bracket tolerance $\tau > 0$.
    pub tolerance: f64,
}

const GOLDEN_SECTION_RATIO: f64 = 0.381_966_011_250_105_1;
const SQRT_EPSILON: f64 = 1.490_116_119_384_765_6e-8;

impl BrentMinimizer {
    /// Creates a new [`BrentMinimizer`] with explicit iteration limit and tolerance.
    #[verified_engine::verified]
    pub const fn new(max_iterations: usize, tolerance: f64) -> Self {
        Self {
            max_iterations,
            tolerance,
        }
    }
}

impl Default for BrentMinimizer {
    #[verified_engine::verified]
    fn default() -> Self {
        Self {
            max_iterations: 200,
            tolerance: 1e-8,
        }
    }
}

#[derive(Clone, Copy)]
struct BrentMinState {
    a: f64,
    b: f64,
    x: f64,
    w: f64,
    v: f64,
    fx: f64,
    fw: f64,
    fv: f64,
    d: f64,
    e: f64,
}

#[verified_engine::verified]
fn propose_brent_min_step(st: &BrentMinState, tol1: f64) -> (f64, f64) {
    if st.e.abs() > tol1 {
        let r = (st.x - st.w) * (st.fx - st.fv);
        let mut q = (st.x - st.v) * (st.fx - st.fw);
        let mut p = (st.x - st.v) * q - (st.x - st.w) * r;
        q = 2.0 * (q - r);
        if q > 0.0 {
            p = -p;
        }
        q = q.abs();
        let prev_e = st.e;
        if q > 0.0
            && p.abs() < (0.5 * q * prev_e).abs()
            && p > q * (st.a - st.x)
            && p < q * (st.b - st.x)
        {
            let d = p / q;
            let u = st.x + d;
            if (u - st.a) < 2.0 * tol1 || (st.b - u) < 2.0 * tol1 {
                let xm = 0.5 * (st.a + st.b);
                return (tol1.copysign(xm - st.x), st.d);
            }
            return (d, st.d);
        }
    }
    let next_e = if st.x >= 0.5 * (st.a + st.b) {
        st.a - st.x
    } else {
        st.b - st.x
    };
    (GOLDEN_SECTION_RATIO * next_e, next_e)
}

#[verified_engine::verified]
fn update_brent_min_state(st: &mut BrentMinState, u: f64, fu: f64) {
    if fu <= st.fx {
        if u >= st.x {
            st.a = st.x;
        } else {
            st.b = st.x;
        }
        st.v = st.w;
        st.fv = st.fw;
        st.w = st.x;
        st.fw = st.fx;
        st.x = u;
        st.fx = fu;
    } else {
        if u < st.x {
            st.a = u;
        } else {
            st.b = u;
        }
        if fu <= st.fw || st.w == st.x {
            st.v = st.w;
            st.fv = st.fw;
            st.w = u;
            st.fw = fu;
        } else if fu <= st.fv || st.v == st.x || st.v == st.w {
            st.v = u;
            st.fv = fu;
        }
    }
}

impl Minimizer1D for BrentMinimizer {
    #[verified_engine::verified]
    fn minimize<F>(
        &self,
        mut f: F,
        min: f64,
        max: f64,
    ) -> Result<MinimizationResult1D, AnalysisError>
    where
        F: FnMut(f64) -> f64,
    {
        if !min.is_finite()
            || !max.is_finite()
            || !self.tolerance.is_finite()
            || self.tolerance <= 0.0
            || (max - min).abs() == 0.0
        {
            return Err(AnalysisError::InvalidBracket { min, max });
        }
        let (a0, b0) = if min <= max { (min, max) } else { (max, min) };
        let x0 = a0 + GOLDEN_SECTION_RATIO * (b0 - a0);
        let fx0 = f(x0);
        if !fx0.is_finite() {
            return Err(AnalysisError::ConvergenceError(x0));
        }
        let mut st = BrentMinState {
            a: a0,
            b: b0,
            x: x0,
            w: x0,
            v: x0,
            fx: fx0,
            fw: fx0,
            fv: fx0,
            d: 0.0,
            e: 0.0,
        };

        for iter in 0..self.max_iterations {
            let xm = 0.5 * (st.a + st.b);
            let tol1 = SQRT_EPSILON * st.x.abs() + self.tolerance;
            let tol2 = 2.0 * tol1;
            if (st.x - xm).abs() <= tol2 - 0.5 * (st.b - st.a) {
                return Ok(MinimizationResult1D {
                    x_min: st.x,
                    f_min: st.fx,
                    iterations: iter,
                    converged: true,
                });
            }
            let (d, e) = propose_brent_min_step(&st, tol1);
            st.d = d;
            st.e = e;
            let u = if st.d.abs() >= tol1 {
                st.x + st.d
            } else {
                st.x + tol1.copysign(st.d)
            };
            let fu = f(u);
            if !fu.is_finite() {
                return Err(AnalysisError::ConvergenceError(st.x));
            }
            update_brent_min_state(&mut st, u, fu);
        }

        Ok(MinimizationResult1D {
            x_min: st.x,
            f_min: st.fx,
            iterations: self.max_iterations,
            converged: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_brent_minimizer_quadratic_and_quartic() {
        let solver = BrentMinimizer::default();
        let quad = solver
            .minimize(|x| 3.0 * (x + 1.25).powi(2) - 4.5, -5.0, 3.0)
            .expect("quadratic minimize");
        assert!(quad.converged);
        assert_relative_eq!(quad.x_min, -1.25, epsilon = 1e-7);
        assert_relative_eq!(quad.f_min, -4.5, epsilon = 1e-12);

        let quartic = solver
            .minimize(|x| (x - 2.0).powi(4) + 0.25 * (x - 2.0).powi(2), 0.0, 5.0)
            .expect("quartic minimize");
        assert!(quartic.converged);
        assert_relative_eq!(quartic.x_min, 2.0, epsilon = 1e-6);
    }

    #[test]
    fn test_brent_minimizer_rejects_invalid_brackets_and_nan() {
        let solver = BrentMinimizer::default();
        assert!(matches!(
            solver.minimize(|x| x * x, 2.0, 2.0),
            Err(AnalysisError::InvalidBracket { .. })
        ));
        assert!(matches!(
            solver.minimize(|x| x * x, f64::NAN, 2.0),
            Err(AnalysisError::InvalidBracket { .. })
        ));
        assert!(matches!(
            solver.minimize(|_| f64::NAN, -1.0, 1.0),
            Err(AnalysisError::ConvergenceError(_))
        ));
    }
}

// [cite:pure_math]
