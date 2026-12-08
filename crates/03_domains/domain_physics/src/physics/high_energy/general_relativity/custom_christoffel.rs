//! Symbolic radial-lapse $f(r)$ and wormhole throat $b(l)$ Levi-Civita connection evaluators.
//!
//! Differentiates user-authored [`Expr`] metric functions analytically through [`engine_symbolic`]
//! so custom curved spacetimes supply exact zero-allocation Christoffel symbols alongside
//! numerical finite-difference cross-validation.

// [cite:general_relativity_geodesics]
// [cite:engine_symbolic]

use engine_symbolic::{SymbolicError, compile_derivative_with_vars};
use math_commons::ast::{CompiledExpr, EvalError, Expr};
use nalgebra::{SMatrix, SVector};
use pure_math::pure_math::tensor::{StaticMetric, TensorError};

use super::custom_metric::{MIN_REGULAR_LAPSE, MIN_REGULAR_THROAT};

fn map_eval_error(err: EvalError) -> SymbolicError {
    match err {
        EvalError::InstructionLimitExceeded(max) | EvalError::OutputLimitExceeded(max) => {
            SymbolicError::CapacityExceeded {
                required: max.saturating_add(1),
                capacity: max,
            }
        }
        EvalError::RecursionLimitExceeded(limit) => SymbolicError::DepthLimitExceeded { limit },
        EvalError::WrongArgumentCount {
            expected, found, ..
        } => SymbolicError::DimensionMismatch {
            expected,
            actual: found,
        },
        EvalError::UnknownVariable(_) => SymbolicError::UnknownVariable { var_id: u16::MAX },
        EvalError::DomainError(_) => SymbolicError::UnsupportedOperation { op: "eval_domain" },
    }
}

/// Compiled symbolic 4D static spherically symmetric radial-lapse connection $(ct, r, \theta, \varphi)$.
///
/// # Mathematical Formulation
/// Models the static line element
/// $$ds^2 = -f(r)\,d(ct)^2 + f(r)^{-1}\,dr^2 + r^2\,d\theta^2 + r^2\sin^2\theta\,d\varphi^2$$
/// where both $f(r; R_s, \theta_p)$ and its exact radial derivative $f'(r) = \partial_r f(r; R_s, \theta_p)$
/// are simplified and compiled via [`engine_symbolic`]. Non-vanishing Christoffel symbols of the second kind are:
/// - $\Gamma^0_{01} = \Gamma^0_{10} = \frac{f'(r)}{2 f(r)}$
/// - $\Gamma^1_{00} = \frac{1}{2} f(r) f'(r)$, $\Gamma^1_{11} = -\frac{f'(r)}{2 f(r)}$, $\Gamma^1_{22} = -r f(r)$, $\Gamma^1_{33} = -r f(r)\sin^2\theta$
/// - $\Gamma^2_{12} = \Gamma^2_{21} = \frac{1}{r}$, $\Gamma^2_{33} = -\sin\theta\cos\theta$
/// - $\Gamma^3_{13} = \Gamma^3_{31} = \frac{1}{r}$, $\Gamma^3_{23} = \Gamma^3_{32} = \cot\theta$
///
/// # Domain & Constraints
/// Requires $r > 0.05$, $|\sin\theta| > 10^{-4}$, $f(r) > \text{MIN\_REGULAR\_LAPSE}$, and finite $f'(r)$.
///
/// # Complexity & Numerical Stability
/// Compilation runs once in $O(|E|)$; per-point `christoffel_at` executes in $O(|I|)$ stack instructions with zero heap allocations.
///
/// # References
/// - Misner, C. W., Thorne, K. S., & Wheeler, J. A. (1973). *Gravitation*, Ch. 23.
#[derive(Clone, Debug)]
pub struct SymbolicLapseConnection4D {
    f_compiled: CompiledExpr,
    df_dr_compiled: CompiledExpr,
}

impl SymbolicLapseConnection4D {
    /// Compiles $f(r; R_s, \text{params})$ and its exact symbolic derivative $\partial_r f$ with shared parameter slot ordering.
    ///
    /// # Errors
    /// Returns [`SymbolicError`] if the expression or its simplified derivative exceeds AST/bytecode bounds.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn compile(expr: &Expr) -> Result<Self, SymbolicError> {
        let raw = CompiledExpr::compile_with_vars(expr, &["r", "Rs"]).map_err(map_eval_error)?;
        let param_refs: Vec<&str> = raw.param_names().iter().map(String::as_str).collect();
        let f_compiled = compile_derivative_with_vars(expr, "r", 0, &["r", "Rs"], &param_refs)?;
        let df_dr_compiled = compile_derivative_with_vars(expr, "r", 1, &["r", "Rs"], &param_refs)?;
        Ok(Self {
            f_compiled,
            df_dr_compiled,
        })
    }

    /// Ordered free parameter names shared by $f(r)$ and $f'(r)$ after `["r", "Rs"]`.
    #[must_use]
    #[verified_engine::verified]
    pub fn param_names(&self) -> &[String] {
        self.f_compiled.param_names()
    }

    /// Binds $(R_s, \text{params})$ to form a zero-allocation [`StaticMetric<4>`] with exact symbolic `christoffel_at`.
    #[must_use]
    #[verified_engine::verified]
    pub const fn bind<'a>(&'a self, rs: f64, params: &'a [f64]) -> BoundSymbolicLapseMetric4D<'a> {
        BoundSymbolicLapseMetric4D {
            conn: self,
            rs,
            params,
        }
    }

    /// Evaluates exact symbolic Christoffel symbols $\Gamma^\mu_{\alpha\beta}(x)$ at `point = [ct, r, theta, phi]`.
    ///
    /// # Errors
    /// Returns [`TensorError::SingularMetric`] on horizon, coordinate-axis, or non-finite singularities.
    #[verified_engine::verified]
    pub fn christoffel_at(
        &self,
        rs: f64,
        params: &[f64],
        point: &SVector<f64, 4>,
    ) -> Result<[SMatrix<f64, 4, 4>; 4], TensorError> {
        if !point.iter().all(|v| v.is_finite()) || !rs.is_finite() {
            return Err(TensorError::SingularMetric);
        }
        let r = point[1];
        let (sin_t, cos_t) = point[2].sin_cos();
        if r <= 0.05 || sin_t.abs() <= 1e-4 {
            return Err(TensorError::SingularMetric);
        }
        let f = self.f_compiled.eval_2d(r, rs, params);
        let df = self.df_dr_compiled.eval_2d(r, rs, params);
        if !f.is_finite() || f <= MIN_REGULAR_LAPSE || !df.is_finite() {
            return Err(TensorError::SingularMetric);
        }

        let mut g = [SMatrix::<f64, 4, 4>::zeros(); 4];
        let gamma_t_tr = df / (2.0 * f);
        g[0][(0, 1)] = gamma_t_tr;
        g[0][(1, 0)] = gamma_t_tr;

        g[1][(0, 0)] = 0.5 * f * df;
        g[1][(1, 1)] = -gamma_t_tr;
        g[1][(2, 2)] = -r * f;
        g[1][(3, 3)] = -r * f * sin_t * sin_t;

        let inv_r = 1.0 / r;
        g[2][(1, 2)] = inv_r;
        g[2][(2, 1)] = inv_r;
        g[2][(3, 3)] = -sin_t * cos_t;

        let cot_t = cos_t / sin_t;
        g[3][(1, 3)] = inv_r;
        g[3][(3, 1)] = inv_r;
        g[3][(2, 3)] = cot_t;
        g[3][(3, 2)] = cot_t;
        Ok(g)
    }
}

/// Zero-allocation [`StaticMetric<4>`] view binding $(R_s, \text{params})$ to a [`SymbolicLapseConnection4D`].
#[derive(Clone, Copy, Debug)]
pub struct BoundSymbolicLapseMetric4D<'a> {
    conn: &'a SymbolicLapseConnection4D,
    rs: f64,
    params: &'a [f64],
}

impl StaticMetric<4> for BoundSymbolicLapseMetric4D<'_> {
    #[verified_engine::verified]
    fn metric_at(&self, point: &SVector<f64, 4>) -> Result<SMatrix<f64, 4, 4>, TensorError> {
        if !point.iter().all(|v| v.is_finite()) || !self.rs.is_finite() {
            return Err(TensorError::SingularMetric);
        }
        let r = point[1];
        let sin_t = point[2].sin();
        if r <= 0.05 || sin_t.abs() <= 1e-4 {
            return Err(TensorError::SingularMetric);
        }
        let f = self.conn.f_compiled.eval_2d(r, self.rs, self.params);
        if !f.is_finite() || f <= MIN_REGULAR_LAPSE {
            return Err(TensorError::SingularMetric);
        }
        let mut g = SMatrix::<f64, 4, 4>::zeros();
        g[(0, 0)] = -f;
        g[(1, 1)] = 1.0 / f;
        g[(2, 2)] = r * r;
        g[(3, 3)] = r * r * sin_t * sin_t;
        Ok(g)
    }

    #[verified_engine::verified]
    fn inverse_metric_at(
        &self,
        point: &SVector<f64, 4>,
    ) -> Result<SMatrix<f64, 4, 4>, TensorError> {
        let g = self.metric_at(point)?;
        let mut inv = SMatrix::<f64, 4, 4>::zeros();
        inv[(0, 0)] = 1.0 / g[(0, 0)];
        inv[(1, 1)] = 1.0 / g[(1, 1)];
        inv[(2, 2)] = 1.0 / g[(2, 2)];
        inv[(3, 3)] = 1.0 / g[(3, 3)];
        Ok(inv)
    }

    #[verified_engine::verified]
    fn christoffel_at(
        &self,
        point: &SVector<f64, 4>,
    ) -> Result<[SMatrix<f64, 4, 4>; 4], TensorError> {
        self.conn.christoffel_at(self.rs, self.params, point)
    }
}

/// Compiled symbolic 3D traversable wormhole throat connection $(ct, l, \varphi)$.
///
/// # Mathematical Formulation
/// Models the equatorial wormhole line element
/// $$ds^2 = -d(ct)^2 + dl^2 + b(l)^2\,d\varphi^2$$
/// where $b(l; b_0, \theta_p)$ and $b'(l) = \partial_l b(l; b_0, \theta_p)$ are differentiated via
/// [`engine_symbolic`]. Non-vanishing Christoffel components are:
/// - $\Gamma^1_{22} = -b(l)\,b'(l)$
/// - $\Gamma^2_{12} = \Gamma^2_{21} = \frac{b'(l)}{b(l)}$
///
/// # Domain & Constraints
/// Requires finite coordinates, finite $b_0$, $b(l) > \text{MIN\_REGULAR\_THROAT}$, and finite $b'(l)$.
///
/// # Complexity & Numerical Stability
/// Compilation runs once in $O(|E|)$; per-point `christoffel_at` executes with zero heap allocations.
///
/// # References
/// - Morris, M. S., & Thorne, K. S. (1988). Wormholes in spacetime and their use for interstellar travel. *Am. J. Phys.*, 56(5), 395–412.
#[derive(Clone, Debug)]
pub struct SymbolicWormholeConnection3D {
    b_compiled: CompiledExpr,
    db_dl_compiled: CompiledExpr,
}

impl SymbolicWormholeConnection3D {
    /// Compiles $b(l; b_0, \text{params})$ and its exact symbolic derivative $\partial_l b$ with shared parameter ordering.
    ///
    /// # Errors
    /// Returns [`SymbolicError`] if the expression or its simplified derivative exceeds AST/bytecode bounds.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn compile(expr: &Expr) -> Result<Self, SymbolicError> {
        let raw = CompiledExpr::compile_with_vars(expr, &["l", "b0"]).map_err(map_eval_error)?;
        let param_refs: Vec<&str> = raw.param_names().iter().map(String::as_str).collect();
        let b_compiled = compile_derivative_with_vars(expr, "l", 0, &["l", "b0"], &param_refs)?;
        let db_dl_compiled = compile_derivative_with_vars(expr, "l", 1, &["l", "b0"], &param_refs)?;
        Ok(Self {
            b_compiled,
            db_dl_compiled,
        })
    }

    /// Ordered free parameter names shared by $b(l)$ and $b'(l)$ after `["l", "b0"]`.
    #[must_use]
    #[verified_engine::verified]
    pub fn param_names(&self) -> &[String] {
        self.b_compiled.param_names()
    }

    /// Binds $(b_0, \text{params})$ to form a zero-allocation [`StaticMetric<3>`] with exact symbolic `christoffel_at`.
    #[must_use]
    #[verified_engine::verified]
    pub const fn bind<'a>(
        &'a self,
        b0: f64,
        params: &'a [f64],
    ) -> BoundSymbolicWormholeMetric3D<'a> {
        BoundSymbolicWormholeMetric3D {
            conn: self,
            b0,
            params,
        }
    }

    /// Evaluates exact symbolic Christoffel symbols $\Gamma^\mu_{\alpha\beta}(x)$ at `point = [ct, l, phi]`.
    ///
    /// # Errors
    /// Returns [`TensorError::SingularMetric`] if $b(l) \le \text{MIN\_REGULAR\_THROAT}$ or outputs are non-finite.
    #[verified_engine::verified]
    pub fn christoffel_at(
        &self,
        b0: f64,
        params: &[f64],
        point: &SVector<f64, 3>,
    ) -> Result<[SMatrix<f64, 3, 3>; 3], TensorError> {
        if !point.iter().all(|v| v.is_finite()) || !b0.is_finite() {
            return Err(TensorError::SingularMetric);
        }
        let l = point[1];
        let b_val = self.b_compiled.eval_2d(l, b0, params);
        let db_dl = self.db_dl_compiled.eval_2d(l, b0, params);
        if !b_val.is_finite() || b_val <= MIN_REGULAR_THROAT || !db_dl.is_finite() {
            return Err(TensorError::SingularMetric);
        }
        let mut g = [SMatrix::<f64, 3, 3>::zeros(); 3];
        g[1][(2, 2)] = -b_val * db_dl;
        let ratio = db_dl / b_val;
        g[2][(1, 2)] = ratio;
        g[2][(2, 1)] = ratio;
        Ok(g)
    }
}

/// Zero-allocation [`StaticMetric<3>`] view binding $(b_0, \text{params})$ to a [`SymbolicWormholeConnection3D`].
#[derive(Clone, Copy, Debug)]
pub struct BoundSymbolicWormholeMetric3D<'a> {
    conn: &'a SymbolicWormholeConnection3D,
    b0: f64,
    params: &'a [f64],
}

impl StaticMetric<3> for BoundSymbolicWormholeMetric3D<'_> {
    #[verified_engine::verified]
    fn metric_at(&self, point: &SVector<f64, 3>) -> Result<SMatrix<f64, 3, 3>, TensorError> {
        if !point.iter().all(|v| v.is_finite()) || !self.b0.is_finite() {
            return Err(TensorError::SingularMetric);
        }
        let b_val = self.conn.b_compiled.eval_2d(point[1], self.b0, self.params);
        if !b_val.is_finite() || b_val <= MIN_REGULAR_THROAT {
            return Err(TensorError::SingularMetric);
        }
        let r2 = b_val * b_val;
        if !r2.is_finite() {
            return Err(TensorError::SingularMetric);
        }
        Ok(SMatrix::<f64, 3, 3>::new(
            -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, r2,
        ))
    }

    #[verified_engine::verified]
    fn inverse_metric_at(
        &self,
        point: &SVector<f64, 3>,
    ) -> Result<SMatrix<f64, 3, 3>, TensorError> {
        let g = self.metric_at(point)?;
        Ok(SMatrix::<f64, 3, 3>::new(
            -1.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            1.0 / g[(2, 2)],
        ))
    }

    #[verified_engine::verified]
    fn christoffel_at(
        &self,
        point: &SVector<f64, 3>,
    ) -> Result<[SMatrix<f64, 3, 3>; 3], TensorError> {
        self.conn.christoffel_at(self.b0, self.params, point)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pure_math::pure_math::tensor::static_christoffel_symbols;
    use verified_engine::engine::VerifiedEngine;

    #[test]
    fn reissner_nordstrom_symbolic_christoffel_matches_numerical_and_zero_alloc() {
        let ast = math_commons::ast::parse("1 - Rs / r + q^2 / r^2").expect("parse RN");
        let conn = SymbolicLapseConnection4D::compile(&ast).expect("compile RN");
        assert_eq!(conn.param_names(), &["q"]);
        let params = [0.65_f64];
        let pt = SVector::<f64, 4>::new(0.0, 4.5, std::f64::consts::FRAC_PI_3, 0.4);

        let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ((exact, approx), _) = VerifiedEngine::run_verified(|| {
            let bound = conn.bind(2.0, &params);
            let ex = bound.christoffel_at(&pt).expect("exact christoffel");
            let num = static_christoffel_symbols(&bound, &pt).expect("numerical christoffel");
            (ex, num)
        });

        let mut max_diff = 0.0_f64;
        for mu in 0..4 {
            for a in 0..4 {
                for b in 0..4 {
                    max_diff = max_diff.max((exact[mu][(a, b)] - approx[mu][(a, b)]).abs());
                }
            }
        }
        assert!(
            max_diff < 1e-9,
            "expected max_diff < 1e-9, got {max_diff:e}"
        );
    }

    #[test]
    fn quartic_wormhole_symbolic_christoffel_matches_numerical_and_zero_alloc() {
        let ast = math_commons::ast::parse("sqrt(b0^2 + l^2 + a * l^4)").expect("parse wormhole");
        let conn = SymbolicWormholeConnection3D::compile(&ast).expect("compile wormhole");
        let params = [0.05_f64];
        let pt = SVector::<f64, 3>::new(0.0, 2.25, 0.4);

        let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ((exact, approx), _) = VerifiedEngine::run_verified(|| {
            let bound = conn.bind(1.5, &params);
            let ex = bound.christoffel_at(&pt).expect("exact christoffel");
            let num = static_christoffel_symbols(&bound, &pt).expect("numerical christoffel");
            (ex, num)
        });

        let mut max_diff = 0.0_f64;
        for mu in 0..3 {
            for a in 0..3 {
                for b in 0..3 {
                    max_diff = max_diff.max((exact[mu][(a, b)] - approx[mu][(a, b)]).abs());
                }
            }
        }
        assert!(
            max_diff < 1e-9,
            "expected max_diff < 1e-9, got {max_diff:e}"
        );
    }
}
