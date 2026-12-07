// [cite:math_commons]
//! Zero-allocation `#![no_std]` adaptive 1D numerical quadrature (Clenshaw-Curtis and Gauss-Kronrod).
//!
//! ## Mathematical Formulation
//! Approximates proper definite integrals over $[a, b] \subset \mathbb{R}$,
//! $$I(f; a, b) = \int_a^b f(x)\,dx \approx \sum_{m=1}^{M} \frac{b_m - a_m}{2} \sum_{j} w_j f\!\left(\frac{a_m + b_m}{2} + \frac{b_m - a_m}{2} x_j\right),$$
//! using either:
//! - **Gauss-Kronrod ($G_7\text{-}K_{15}$)**: 15-point Kronrod rule of degree $23$ paired with an
//!   embedded 7-point Gauss-Legendre rule of degree $13$ for a posteriori error control.
//! - **Clenshaw-Curtis ($N = 8 / N = 16$)**: 17-point Chebyshev-extrema rule $x_j = \cos(j\pi/16)$
//!   of degree $16$ paired with the nested 9-point ($N = 8$) rule at even indices $x_{2k}$.
//!
//! ## Complexity
//! - **Time**: $\mathcal{O}(K \cdot P)$ function evaluations for $K \le 64$ adaptive bisections and
//!   panel order $P \in \{15, 17\}$.
//! - **Space**: $\mathcal{O}(1)$ stack memory (`MAX_STACK_SUBINTERVALS = 64`), zero heap allocations,
//!   and zero recursion.
//!
//! ## Error Bounds & Conditioning
//! Adaptive max-error bisection terminates when the global error estimate satisfies
//! $\sum_{m} \hat{e}_m \le \max(\varepsilon_{\text{abs}}, \varepsilon_{\text{rel}} |\hat{I}|)$.

#[path = "quadrature_tables.rs"]
mod tables;

use crate::error::MathError;
use math_scalars::RealField;
use tables::{eval_cc16_panel, eval_gk15_panel};

/// Maximum active subintervals maintained in the fixed-size stack priority buffer.
pub const MAX_STACK_SUBINTERVALS: usize = 64;

/// Default maximum subinterval splits (`256` bisections) before reporting non-convergence.
pub const DEFAULT_MAX_BISECTIONS: usize = 256;

/// Configuration tolerances and subdivision limits for `#![no_std]` adaptive 1D quadrature.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuadratureOptions<T> {
    /// Target absolute integration error bound $\varepsilon_{\text{abs}} \ge 0$.
    pub abs_tol: T,
    /// Target relative integration error bound $\varepsilon_{\text{rel}} \ge 0$.
    pub rel_tol: T,
    /// Maximum adaptive bisections allowed before failing closed.
    pub max_bisections: usize,
}

impl<T: RealField> QuadratureOptions<T> {
    /// Builds [`QuadratureOptions`] using `tolerance` for both absolute and relative stopping thresholds.
    #[inline]
    pub fn with_tolerance(tolerance: T) -> Self {
        Self {
            abs_tol: tolerance,
            rel_tol: tolerance,
            max_bisections: DEFAULT_MAX_BISECTIONS,
        }
    }
}

impl<T: RealField> Default for QuadratureOptions<T> {
    #[inline]
    fn default() -> Self {
        let default_tol = T::EPSILON.sqrt() * T::from_f64(1.0e-2);
        Self::with_tolerance(default_tol)
    }
}

/// Summary returned by an adaptive 1D quadrature routine.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuadratureResult<T> {
    /// Approximated definite integral $\hat{I} \approx \int_a^b f(x)\,dx$.
    pub integral: T,
    /// Estimated global absolute quadrature error $\hat{E} \ge 0$.
    pub error_estimate: T,
    /// Total number of integrand evaluations performed.
    pub num_evaluations: usize,
    /// Number of subintervals produced during adaptive refinement.
    pub subintervals: usize,
}

#[derive(Clone, Copy)]
struct Subinterval<T> {
    a: T,
    b: T,
    integral: T,
    error: T,
}

impl<T: RealField> Subinterval<T> {
    #[inline]
    fn zero() -> Self {
        Self {
            a: T::ZERO,
            b: T::ZERO,
            integral: T::ZERO,
            error: T::ZERO,
        }
    }
}

#[verified_engine::verified]
fn validate_inputs<T: RealField>(a: T, b: T, opts: QuadratureOptions<T>) -> Result<(), MathError> {
    if !a.is_finite() || !b.is_finite() {
        return Err(MathError::NumericalError {
            reason: "Quadrature integration bounds [a, b] must be finite",
        });
    }
    if !opts.abs_tol.is_finite()
        || !opts.rel_tol.is_finite()
        || opts.abs_tol < T::ZERO
        || opts.rel_tol < T::ZERO
        || (opts.abs_tol == T::ZERO && opts.rel_tol == T::ZERO)
    {
        return Err(MathError::NumericalError {
            reason: "Quadrature tolerances must be finite, non-negative, and not both zero",
        });
    }
    if opts.max_bisections == 0 {
        return Err(MathError::NumericalError {
            reason: "Quadrature max_bisections must be at least 1",
        });
    }
    debug_assert!(a.is_finite() && b.is_finite() && opts.max_bisections >= 1);
    Ok(())
}

#[verified_engine::verified]
fn select_worst_index<T: RealField>(pool: &[Subinterval<T>]) -> usize {
    debug_assert!(!pool.is_empty());
    let mut worst_idx = 0_usize;
    let mut worst_err = pool[0].error;
    for (idx, item) in pool.iter().enumerate().skip(1) {
        if item.error > worst_err {
            worst_err = item.error;
            worst_idx = idx;
        }
    }
    debug_assert!(worst_idx < pool.len());
    worst_idx
}

#[verified_engine::verified]
fn select_best_index<T: RealField>(pool: &[Subinterval<T>]) -> usize {
    debug_assert!(!pool.is_empty());
    let mut best_idx = 0_usize;
    let mut best_err = pool[0].error;
    for (idx, item) in pool.iter().enumerate().skip(1) {
        if item.error < best_err {
            best_err = item.error;
            best_idx = idx;
        }
    }
    debug_assert!(best_idx < pool.len());
    best_idx
}

#[verified_engine::verified]
fn insert_or_retire_subinterval<T: RealField>(
    pool: &mut [Subinterval<T>; MAX_STACK_SUBINTERVALS],
    active: &mut usize,
    retired_integral: &mut T,
    retired_error: &mut T,
    right: Subinterval<T>,
) -> (T, T) {
    debug_assert!(*active >= 1 && *active <= MAX_STACK_SUBINTERVALS);
    if *active < MAX_STACK_SUBINTERVALS {
        pool[*active] = right;
        *active += 1;
    } else {
        let best = select_best_index(&pool[..*active]);
        if right.error < pool[best].error {
            *retired_integral += right.integral;
            *retired_error += right.error;
        } else {
            *retired_integral += pool[best].integral;
            *retired_error += pool[best].error;
            pool[best] = right;
        }
    }
    let mut total_integral = *retired_integral;
    let mut total_error = *retired_error;
    for item in &pool[..*active] {
        total_integral += item.integral;
        total_error += item.error;
    }
    debug_assert!(*active <= MAX_STACK_SUBINTERVALS);
    (total_integral, total_error)
}

#[verified_engine::verified]
#[allow(clippy::too_many_arguments)]
fn adaptive_integrate_core<T, F, P>(
    a: T,
    b: T,
    mut f: F,
    opts: QuadratureOptions<T>,
    panel_evals: usize,
    best_effort: bool,
    panel: P,
) -> Result<QuadratureResult<T>, MathError>
where
    T: RealField,
    F: FnMut(T) -> T,
    P: Fn(T, T, &mut F) -> (T, T),
{
    validate_inputs(a, b, opts)?;
    if a == b {
        return Ok(QuadratureResult {
            integral: T::ZERO,
            error_estimate: T::ZERO,
            num_evaluations: 0,
            subintervals: 0,
        });
    }
    let (lo, hi, sign) = if a < b {
        (a, b, T::ONE)
    } else {
        (b, a, -T::ONE)
    };
    let (i0, e0) = panel(lo, hi, &mut f);
    if !i0.is_finite() || !e0.is_finite() {
        return Err(MathError::NumericalError {
            reason: "Integrand returned non-finite value during quadrature",
        });
    }
    let mut pool = [Subinterval::<T>::zero(); MAX_STACK_SUBINTERVALS];
    pool[0] = Subinterval {
        a: lo,
        b: hi,
        integral: i0,
        error: e0,
    };
    let (mut active, mut subintervals, mut evals) = (1_usize, 1_usize, panel_evals);
    let (mut retired_integral, mut retired_error) = (T::ZERO, T::ZERO);
    let (mut total_integral, mut total_error) = (i0, e0);

    for _ in 0..opts.max_bisections {
        if total_error <= opts.abs_tol.max(opts.rel_tol * total_integral.abs()) {
            break;
        }
        let idx = select_worst_index(&pool[..active]);
        let cur = pool[idx];
        let mid = T::HALF * (cur.a + cur.b);
        if mid <= cur.a || mid >= cur.b {
            break;
        }
        let ((il, el), (ir, er)) = (panel(cur.a, mid, &mut f), panel(mid, cur.b, &mut f));
        if !il.is_finite() || !el.is_finite() || !ir.is_finite() || !er.is_finite() {
            return Err(MathError::NumericalError {
                reason: "Integrand returned non-finite value during adaptive refinement",
            });
        }
        evals += 2 * panel_evals;
        subintervals += 1;
        pool[idx] = Subinterval {
            a: cur.a,
            b: mid,
            integral: il,
            error: el,
        };
        let right = Subinterval {
            a: mid,
            b: cur.b,
            integral: ir,
            error: er,
        };
        (total_integral, total_error) = insert_or_retire_subinterval(
            &mut pool,
            &mut active,
            &mut retired_integral,
            &mut retired_error,
            right,
        );
    }

    if best_effort || total_error <= opts.abs_tol.max(opts.rel_tol * total_integral.abs()) {
        debug_assert!(evals >= panel_evals && subintervals >= 1);
        Ok(QuadratureResult {
            integral: sign * total_integral,
            error_estimate: total_error,
            num_evaluations: evals,
            subintervals,
        })
    } else {
        Err(MathError::NumericalError {
            reason: "Adaptive quadrature failed to reach requested tolerance within bisection cap",
        })
    }
}

/// Adaptive 1D Clenshaw-Curtis quadrature over $[a, b]$ with uniform absolute/relative `tolerance`.
///
/// ## Mathematical Formulation
/// Evaluates nested 9-point ($N = 8$) and 17-point ($N = 16$) Chebyshev-extrema panels
/// $x_j = \cos(j\pi / 16)$ and bisects the subinterval of maximum error $|I_{16} - I_8|$.
///
/// ## Complexity
/// - **Time**: $17 + 34 B$ evaluations for $B$ adaptive bisections.
/// - **Space**: $\mathcal{O}(1)$ stack space, zero heap allocations.
///
/// ## Domain & Invariants
/// Requires finite endpoints $a, b \in \mathbb{R}$ and finite `tolerance > 0`.
///
/// # Examples
/// ```rust
/// use math_commons::quadrature::try_clenshaw_curtis;
///
/// let res = try_clenshaw_curtis(|x: f64| x.sin(), 0.0, core::f64::consts::PI, 1.0e-12).unwrap();
/// assert!((res.integral - 2.0).abs() < 1.0e-12);
/// ```
#[verified_engine::verified]
pub fn try_clenshaw_curtis<T: RealField, F: FnMut(T) -> T>(
    f: F,
    a: T,
    b: T,
    tolerance: T,
) -> Result<QuadratureResult<T>, MathError> {
    try_clenshaw_curtis_with_options(f, a, b, QuadratureOptions::with_tolerance(tolerance))
}

/// Adaptive 1D Clenshaw-Curtis quadrature over $[a, b]$ with explicit [`QuadratureOptions`].
#[verified_engine::verified]
pub fn try_clenshaw_curtis_with_options<T: RealField, F: FnMut(T) -> T>(
    f: F,
    a: T,
    b: T,
    options: QuadratureOptions<T>,
) -> Result<QuadratureResult<T>, MathError> {
    adaptive_integrate_core(a, b, f, options, 17, false, eval_cc16_panel::<T, F>)
}

/// Best-effort adaptive 1D Clenshaw-Curtis quadrature returning the refined estimate and error
/// bound even when discontinuous integrands exhaust the bisection budget before reaching `tolerance`.
#[verified_engine::verified]
pub fn clenshaw_curtis_integrate<T: RealField, F: FnMut(T) -> T>(
    f: F,
    a: T,
    b: T,
    tolerance: T,
) -> QuadratureResult<T> {
    let safe_tol = if tolerance.is_finite() && tolerance > T::ZERO {
        tolerance
    } else {
        T::EPSILON.sqrt()
    };
    let opts = QuadratureOptions::with_tolerance(safe_tol);
    debug_assert!(opts.abs_tol > T::ZERO && opts.rel_tol > T::ZERO);
    match adaptive_integrate_core(a, b, f, opts, 17, true, eval_cc16_panel::<T, F>) {
        Ok(res) => res,
        Err(_) => QuadratureResult {
            integral: T::NAN,
            error_estimate: T::INFINITY,
            num_evaluations: 0,
            subintervals: 0,
        },
    }
}

/// Adaptive 1D Gauss-Kronrod ($G_7\text{-}K_{15}$) quadrature over $[a, b]$ with uniform `tolerance`.
///
/// ## Mathematical Formulation
/// Evaluates the 15-point Kronrod rule alongside its embedded 7-point Gauss-Legendre rule on
/// subintervals $[a_m, b_m]$, iteratively bisecting the largest-error subinterval.
///
/// ## Complexity
/// - **Time**: $15 + 30 B$ evaluations for $B$ adaptive bisections.
/// - **Space**: $\mathcal{O}(1)$ stack space, zero heap allocations.
///
/// ## Domain & Invariants
/// Exact on single panels for polynomials up to degree $23$; requires finite $a, b$ and `tolerance > 0`.
///
/// # Examples
/// ```rust
/// use math_commons::quadrature::try_gauss_kronrod_15;
///
/// let res = try_gauss_kronrod_15(|x: f64| (-x * x).exp(), 0.0, 1.0, 1.0e-12).unwrap();
/// assert!((res.integral - 0.7468241328124271).abs() < 1.0e-12);
/// ```
#[verified_engine::verified]
pub fn try_gauss_kronrod_15<T: RealField, F: FnMut(T) -> T>(
    f: F,
    a: T,
    b: T,
    tolerance: T,
) -> Result<QuadratureResult<T>, MathError> {
    try_gauss_kronrod_15_with_options(f, a, b, QuadratureOptions::with_tolerance(tolerance))
}

/// Adaptive 1D Gauss-Kronrod ($G_7\text{-}K_{15}$) quadrature over $[a, b]$ with explicit [`QuadratureOptions`].
#[verified_engine::verified]
pub fn try_gauss_kronrod_15_with_options<T: RealField, F: FnMut(T) -> T>(
    f: F,
    a: T,
    b: T,
    options: QuadratureOptions<T>,
) -> Result<QuadratureResult<T>, MathError> {
    adaptive_integrate_core(a, b, f, options, 15, false, eval_gk15_panel::<T, F>)
}

/// Best-effort adaptive 1D Gauss-Kronrod ($G_7\text{-}K_{15}$) quadrature returning the refined
/// integral and error estimate even if discontinuous integrands exhaust the bisection budget.
#[verified_engine::verified]
pub fn gauss_kronrod_integrate<T: RealField, F: FnMut(T) -> T>(
    f: F,
    a: T,
    b: T,
    tolerance: T,
) -> QuadratureResult<T> {
    let safe_tol = if tolerance.is_finite() && tolerance > T::ZERO {
        tolerance
    } else {
        T::EPSILON.sqrt()
    };
    let opts = QuadratureOptions::with_tolerance(safe_tol);
    debug_assert!(opts.abs_tol > T::ZERO && opts.rel_tol > T::ZERO);
    match adaptive_integrate_core(a, b, f, opts, 15, true, eval_gk15_panel::<T, F>) {
        Ok(res) => res,
        Err(_) => QuadratureResult {
            integral: T::NAN,
            error_estimate: T::INFINITY,
            num_evaluations: 0,
            subintervals: 0,
        },
    }
}

#[cfg(test)]
#[path = "quadrature_tests.rs"]
mod tests;
