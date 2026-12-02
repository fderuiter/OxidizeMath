//! Stack-allocated centered polynomial ordinary least-squares regression (degrees 1–4).
// [cite:engine_opt]

use super::{CurveFit, FitModel};
use crate::error::FitError;
use math_scalars::series::PointSeries;
use math_scalars::{CompensatedSum, ComplexField, RealField, WeightedMoments};

/// Fits a polynomial of `degree` (`1..=4`) in linear coordinates with zero heap allocations.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn fit_polynomial<P: PointSeries + ?Sized>(
    points: &P,
    degree: usize,
) -> Result<CurveFit, FitError> {
    fit_polynomial_scaled(points, degree, false, false)
}

/// Fits a polynomial of `degree` (`1..=4`) with optional $\log_{10}$ axis transforms.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn fit_polynomial_scaled<P: PointSeries + ?Sized>(
    points: &P,
    degree: usize,
    log_x: bool,
    log_y: bool,
) -> Result<CurveFit, FitError> {
    let fit_model = FitModel::from_degree(degree)?;
    let required = degree + 1;
    let domain = scan_poly_domain(points, log_x, log_y);

    if domain.finite_count < required {
        return Err(FitError::InsufficientPoints {
            required,
            actual: domain.finite_count,
        });
    }
    let valid_count = domain.moments.count();
    if valid_count < required {
        return Err(FitError::InvalidDomain {
            reason: "insufficient positive coordinates for logarithmic polynomial fit",
        });
    }

    let u_mean = domain.moments.mean_x();
    let x_mag = u_mean
        .abs()
        .max(domain.min_tx.abs())
        .max(domain.max_tx.abs());
    let u_scale = (u_mean - domain.min_tx)
        .abs()
        .max((domain.max_tx - u_mean).abs());
    if !u_mean.is_finite()
        || !u_scale.is_finite()
        || u_scale <= 0.0
        || u_scale <= 0.5 * f64::EPSILON * x_mag
    {
        return Err(FitError::SingularMatrix);
    }

    let centered = solve_centered_poly_system(points, degree, (log_x, log_y), (u_mean, u_scale))?;
    let coeffs = uncenter_polynomial_coeffs(u_mean, u_scale, &centered, required);
    let (r_squared, rmse) = compute_poly_metrics(
        points,
        &centered[..required],
        (u_mean, u_scale),
        (log_x, log_y),
        domain.moments.sum_sq_y(),
        domain.max_abs_ty,
        valid_count,
    );

    Ok(CurveFit::new(
        fit_model,
        coeffs,
        required,
        r_squared,
        rmse,
        degree,
        valid_count,
        log_x,
        log_y,
        log_x || log_y,
    )
    .with_centered_poly(u_mean, u_scale, centered))
}

struct PolyDomainScan {
    finite_count: usize,
    moments: WeightedMoments<f64>,
    min_tx: f64,
    max_tx: f64,
    max_abs_ty: f64,
}

fn scan_poly_domain<P: PointSeries + ?Sized>(
    points: &P,
    log_x: bool,
    log_y: bool,
) -> PolyDomainScan {
    let mut finite_count = 0usize;
    let mut moments = WeightedMoments::<f64>::new();
    let mut min_tx = f64::INFINITY;
    let mut max_tx = f64::NEG_INFINITY;
    let mut max_abs_ty = 0.0_f64;

    for idx in 0..points.len() {
        let p = points.point_at(idx);
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        finite_count += 1;
        if (log_x && p[0] <= 0.0) || (log_y && p[1] <= 0.0) {
            continue;
        }
        let tx = if log_x {
            ComplexField::log10(p[0])
        } else {
            p[0]
        };
        let ty = if log_y {
            ComplexField::log10(p[1])
        } else {
            p[1]
        };
        moments.push_unweighted(tx, ty);
        min_tx = min_tx.min(tx);
        max_tx = max_tx.max(tx);
        max_abs_ty = max_abs_ty.max(ty.abs());
    }
    PolyDomainScan {
        finite_count,
        moments,
        min_tx,
        max_tx,
        max_abs_ty,
    }
}

fn solve_centered_poly_system<P: PointSeries + ?Sized>(
    points: &P,
    deg: usize,
    axes: (bool, bool),
    center_scale: (f64, f64),
) -> Result<[f64; 5], FitError> {
    let required = deg + 1;
    let (log_x, log_y) = axes;
    let (u_mean, u_scale) = center_scale;
    let mut qr = engine_linalg::StreamingQr::<f64, 5>::new(required)?;

    for idx in 0..points.len() {
        let p = points.point_at(idx);
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if (log_x && p[0] <= 0.0) || (log_y && p[1] <= 0.0) {
            continue;
        }
        let tx = if log_x {
            ComplexField::log10(p[0])
        } else {
            p[0]
        };
        let ty = if log_y {
            ComplexField::log10(p[1])
        } else {
            p[1]
        };
        let z = (tx - u_mean) / u_scale;
        let mut row = [0.0_f64; 5];
        let mut zp = 1.0_f64;
        for slot in row.iter_mut().take(required) {
            *slot = zp;
            zp *= z;
        }
        qr.push_row(&row[..required], ty)?;
    }

    Ok(qr.solve(1e-13)?)
}

#[inline]
fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let (s, e) = a.0.two_sum(b.0);
    s.fast_two_sum(e + a.1 + b.1)
}

#[inline]
fn dd_mul_f64(a: (f64, f64), b: f64) -> (f64, f64) {
    let (p, e) = a.0.two_prod(b);
    p.fast_two_sum(e + a.1 * b)
}

#[inline]
fn dd_div_f64(a: (f64, f64), b: f64) -> (f64, f64) {
    let q1 = a.0 / b;
    if !q1.is_finite() {
        return (q1, 0.0);
    }
    let (p, e) = q1.two_prod(b);
    let (rem_hi, rem_lo) = a.0.two_sum(-p);
    let q2 = (rem_hi + (rem_lo + a.1 - e)) / b;
    q1.fast_two_sum(q2)
}

fn uncenter_polynomial_coeffs(
    u_mean: f64,
    u_scale: f64,
    centered: &[f64; 5],
    count: usize,
) -> [f64; 5] {
    let mut hi = [0.0_f64; 5];
    let mut lo = [0.0_f64; 5];
    if count == 0 {
        return hi;
    }
    let deg = count - 1;
    let mut k = count;
    while k > 0 {
        k -= 1;
        let b_k = (centered[k], 0.0);
        let mut j = deg;
        while j >= 1 {
            let shifted = dd_mul_f64((hi[j], lo[j]), -u_mean);
            let numer = dd_add((hi[j - 1], lo[j - 1]), shifted);
            let (nh, nl) = dd_div_f64(numer, u_scale);
            hi[j] = nh;
            lo[j] = nl;
            j -= 1;
        }
        let c0_shift = dd_div_f64(dd_mul_f64((hi[0], lo[0]), -u_mean), u_scale);
        let (c0_h, c0_l) = dd_add(c0_shift, b_k);
        hi[0] = c0_h;
        lo[0] = c0_l;
    }
    let mut out = [0.0_f64; 5];
    for idx in 0..count {
        out[idx] = hi[idx] + lo[idx];
    }
    out
}

fn compute_poly_metrics<P: PointSeries + ?Sized>(
    points: &P,
    centered_coeffs: &[f64],
    center_scale: (f64, f64),
    axes: (bool, bool),
    ss_tot: f64,
    max_abs_ty: f64,
    valid_count: usize,
) -> (f64, f64) {
    let (u_mean, u_scale) = center_scale;
    let (log_x, log_y) = axes;
    let mut ss_res_acc = CompensatedSum::<f64>::new();
    for idx in 0..points.len() {
        let p = points.point_at(idx);
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if (log_x && p[0] <= 0.0) || (log_y && p[1] <= 0.0) {
            continue;
        }
        let tx = if log_x {
            ComplexField::log10(p[0])
        } else {
            p[0]
        };
        let ty = if log_y {
            ComplexField::log10(p[1])
        } else {
            p[1]
        };
        let z = (tx - u_mean) / u_scale;
        let pred = eval_polynomial_horner_raw(centered_coeffs, z);
        let diff = ty - pred;
        ss_res_acc.push(diff * diff);
    }
    let ss_res = ss_res_acc.total().max(0.0);
    let y_tol = max_abs_ty.rel_tol();
    let ss_floor = (valid_count as f64) * y_tol * y_tol;
    let r_squared = if ss_tot > ss_floor {
        (1.0 - ss_res / ss_tot).clamp(-10.0, 1.0)
    } else if ss_res <= ss_floor {
        1.0
    } else {
        0.0
    };
    let rmse = ComplexField::sqrt(ss_res / (valid_count as f64));
    (r_squared, rmse)
}

/// Evaluates polynomial $c_0 + c_1 x + \dots + c_d x^d$ via Horner's method.
#[inline]
#[must_use]
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn eval_polynomial_horner<T: RealField>(coeffs: &[T], x: T) -> T {
    eval_polynomial_horner_raw(coeffs, x)
}

#[inline(always)]
pub(super) fn eval_polynomial_horner_raw<T: RealField>(coeffs: &[T], x: T) -> T {
    let mut acc = T::ZERO;
    let mut k = coeffs.len();
    while k > 0 {
        k -= 1;
        acc = acc * x + coeffs[k];
    }
    acc
}

/// Solves an $n \times n$ ($1 \le n \le 5$) dense linear system $A x = b$ on the stack via Gaussian elimination with partial pivoting.
///
/// Reference: Golub & Van Loan (2013), DOI: 10.56021/9781421407944; [math_commons specification](../../../../../docs/math_specs/math_commons.md).
///
/// # Stability
/// Partial column pivoting bounds element growth for $n \le 5$; pivots with $|p| < 10^{-12}$ fail closed with [`FitError::SingularMatrix`].
///
/// # Domain of Validity
/// Requires $1 \le n \le 5$, finite entries in the leading $n \times n$ block of `mat` and `rhs`, and $\det(A) \neq 0$.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn solve_dense_small(
    mat: &mut [[f64; 5]; 5],
    rhs: &[f64; 5],
    n: usize,
) -> Result<[f64; 5], FitError> {
    solve_dense_n_with_tol(mat, rhs, n, 1e-12)
}

pub(super) fn solve_dense_small_raw(
    mat: &mut [[f64; 5]; 5],
    rhs: &[f64; 5],
    n: usize,
) -> Result<[f64; 5], FitError> {
    solve_dense_n_with_tol(mat, rhs, n, 0.0)
}

fn solve_dense_n_with_tol<const N: usize>(
    mat: &mut [[f64; N]; N],
    rhs: &[f64; N],
    n: usize,
    pivot_floor: f64,
) -> Result<[f64; N], FitError> {
    if n == 0 || n > N || n > 16 {
        return Err(FitError::SingularMatrix);
    }
    let mut flat = [0.0_f64; 256];
    for (r, row) in mat.iter().enumerate().take(n) {
        let dst_start = engine_linalg::mat_idx(r, 0, n);
        flat[dst_start..(dst_start + n)].copy_from_slice(&row[..n]);
    }
    let mut pivots = [0_usize; 16];
    engine_linalg::lu_factor_in_place(&mut flat[..(n * n)], n, &mut pivots[..n], pivot_floor)?;
    let mut x = [0.0_f64; N];
    engine_linalg::lu_solve_factored(&flat[..(n * n)], n, &pivots[..n], &rhs[..n], &mut x[..n])?;
    Ok(x)
}

pub(crate) fn symmetrize_upper<const N: usize>(mat: &mut [[f64; N]; N], n: usize) {
    for row in 0..n {
        let (head, tail) = mat[..n].split_at_mut(row + 1);
        let src = &head[row][row + 1..n];
        for (dst_row, &val) in tail.iter_mut().zip(src.iter()) {
            dst_row[row] = val;
        }
    }
}

#[cfg(feature = "alloc")]
pub use super::format::format_polynomial_formula;
