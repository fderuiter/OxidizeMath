// [cite:engine_symbolic]
//! Core `#![no_std]` univariate polynomial primitives in ascending-degree basis
//! $p(x) = \sum_{k=0}^{d} c_k x^k$.

use crate::error::SymbolicError;
use math_scalars::RealField;

/// Computes the effective coefficient length after stripping trailing coefficients with $|c_k| \le \text{tol}$.
#[inline]
#[must_use]
pub fn poly_effective_len<T: RealField>(coeffs: &[T], tol: T) -> usize {
    let mut len = coeffs.len();
    while len > 0 && coeffs[len - 1].abs() <= tol {
        len -= 1;
    }
    len
}

/// Returns `Some(d)` for a non-zero polynomial of degree $d$, or `None` for the zero polynomial.
#[inline]
#[must_use]
pub fn poly_degree<T: RealField>(coeffs: &[T], tol: T) -> Option<usize> {
    let len = poly_effective_len(coeffs, tol);
    if len == 0 { None } else { Some(len - 1) }
}

/// Computes the $\ell_\infty$ coefficient norm $\max_k |c_k|$ over `coeffs`.
#[inline]
#[must_use]
pub fn poly_max_norm<T: RealField>(coeffs: &[T]) -> T {
    let mut m = T::ZERO;
    for &c in coeffs {
        m = m.max(c.abs());
    }
    m
}

/// Evaluates $p(x) = \sum_{k=0}^{d} c_k x^k$ using Horner's nested recurrence.
#[inline]
#[must_use]
pub fn poly_eval_horner<T: RealField>(coeffs: &[T], x: T) -> T {
    let mut acc = T::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

/// Computes the formal derivative $p'(x) = \sum_{k=1}^{d} k c_k x^{k-1}$ into `out`,
/// returning the written coefficient length.
pub fn poly_derivative_into<T: RealField>(
    coeffs: &[T],
    out: &mut [T],
    tol: T,
) -> Result<usize, SymbolicError> {
    let len = poly_effective_len(coeffs, tol);
    if len <= 1 {
        return Ok(0);
    }
    let needed = len - 1;
    if out.len() < needed {
        return Err(SymbolicError::DimensionMismatch {
            expected: needed,
            actual: out.len(),
        });
    }
    for k in 1..len {
        out[k - 1] = coeffs[k] * T::from_usize(k);
    }
    Ok(poly_effective_len(&out[..needed], tol))
}

/// Normalizes `coeffs[..len]` in place so its leading coefficient equals `1`, returning effective length.
pub fn poly_make_monic<T: RealField>(
    coeffs: &mut [T],
    len: usize,
    tol: T,
) -> Result<usize, SymbolicError> {
    let eff = poly_effective_len(&coeffs[..len], tol);
    if eff == 0 {
        return Ok(0);
    }
    let lead = coeffs[eff - 1];
    if lead.abs() <= tol {
        return Ok(0);
    }
    for c in &mut coeffs[..eff - 1] {
        *c /= lead;
    }
    coeffs[eff - 1] = T::ONE;
    Ok(eff)
}

/// Euclidean univariate polynomial division with remainder:
/// $$A(x) = Q(x)\,B(x) + R(x), \quad \deg(R) < \deg(B) \;\text{or}\; R = 0.$$
///
/// Reference: `docs/math_specs/engine_symbolic.md`.
///
/// # Stability
/// Scale-aware trailing-zero trimming avoids spurious degree inflation from IEEE-754 rounding.
///
/// # Domain of Validity
/// Requires non-zero `divisor` (`poly_effective_len(divisor, tol) > 0`), `quotient_out` of length
/// at least `deg(A) - deg(B) + 1` (when $\deg(A) \ge \deg(B)$), and `remainder_out` of length at least `eff_len(A)`.
pub fn poly_div_rem_into<T: RealField>(
    dividend: &[T],
    divisor: &[T],
    quotient_out: &mut [T],
    remainder_out: &mut [T],
    tol: T,
) -> Result<(usize, usize), SymbolicError> {
    let b_len = poly_effective_len(divisor, tol);
    if b_len == 0 {
        return Err(SymbolicError::DivisionByZero);
    }
    let a_len = poly_effective_len(dividend, tol);
    if remainder_out.len() < a_len {
        return Err(SymbolicError::DimensionMismatch {
            expected: a_len,
            actual: remainder_out.len(),
        });
    }
    remainder_out[..a_len].copy_from_slice(&dividend[..a_len]);
    if a_len < b_len {
        return Ok((0, a_len));
    }

    let q_cap = a_len - b_len + 1;
    if quotient_out.len() < q_cap {
        return Err(SymbolicError::DimensionMismatch {
            expected: q_cap,
            actual: quotient_out.len(),
        });
    }
    quotient_out[..q_cap].fill(T::ZERO);

    let scale = poly_max_norm(&dividend[..a_len]).max(poly_max_norm(&divisor[..b_len]));
    let eff_tol = tol.max(T::EPSILON * T::from_usize(a_len.max(4)) * scale);
    let lead_b = divisor[b_len - 1];
    let deg_b = b_len - 1;

    for k in (0..q_cap).rev() {
        let top = remainder_out[k + deg_b];
        if top.abs() <= eff_tol {
            remainder_out[k + deg_b] = T::ZERO;
            continue;
        }
        let q_k = top / lead_b;
        quotient_out[k] = q_k;
        remainder_out[k + deg_b] = T::ZERO;
        for j in 0..deg_b {
            remainder_out[k + j] -= q_k * divisor[j];
        }
    }

    let q_len = poly_effective_len(&quotient_out[..q_cap], eff_tol);
    let r_len = poly_effective_len(&remainder_out[..deg_b], eff_tol);
    Ok((q_len, r_len))
}
