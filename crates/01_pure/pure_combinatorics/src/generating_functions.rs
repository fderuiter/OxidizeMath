// [cite:pure_combinatorics]
//! Truncated Ordinary Generating Functions (OGF) and Exponential Generating Functions (EGF) mod $x^N$.

use crate::enumerative::binomial;
use crate::error::{CombResult, CombinatoricsError};

fn check_series_len(a: &[f64], b: &[f64], out: &[f64]) -> CombResult<usize> {
    let n = a.len();
    if b.len() != n || out.len() < n {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: n,
            actual: if b.len() != n { b.len() } else { out.len() },
        });
    }
    Ok(n)
}

/// Truncated OGF addition $(A + B)(x) \bmod x^N$.
pub fn ogf_add(a: &[f64], b: &[f64], out: &mut [f64]) -> CombResult<()> {
    let n = check_series_len(a, b, out)?;
    for i in 0..n {
        out[i] = a[i] + b[i];
    }
    Ok(())
}

/// Truncated OGF subtraction $(A - B)(x) \bmod x^N$.
pub fn ogf_sub(a: &[f64], b: &[f64], out: &mut [f64]) -> CombResult<()> {
    let n = check_series_len(a, b, out)?;
    for i in 0..n {
        out[i] = a[i] - b[i];
    }
    Ok(())
}

/// Truncated OGF Cauchy product $(A \cdot B)_n = \sum_{k=0}^n a_k b_{n - k}$ for $0 \le n < N$.
pub fn ogf_mul(a: &[f64], b: &[f64], out: &mut [f64]) -> CombResult<()> {
    let len = check_series_len(a, b, out)?;
    for n in 0..len {
        let mut acc = 0.0;
        for k in 0..=n {
            acc += a[k] * b[n - k];
        }
        out[n] = acc;
    }
    Ok(())
}

/// Truncated OGF multiplicative inverse $B(x) = A(x)^{-1} \bmod x^N$ ($a_0 \ne 0$):
/// $b_0 = 1/a_0$ and $b_n = -\frac{1}{a_0} \sum_{k=1}^n a_k b_{n - k}$.
pub fn ogf_inv(a: &[f64], out: &mut [f64]) -> CombResult<()> {
    let len = a.len();
    if out.len() < len {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: len,
            actual: out.len(),
        });
    }
    if len == 0 {
        return Ok(());
    }
    if a[0].abs() <= f64::EPSILON {
        return Err(CombinatoricsError::ZeroConstantTerm);
    }
    let inv_a0 = 1.0 / a[0];
    out[0] = inv_a0;
    for n in 1..len {
        let mut sum = 0.0;
        for k in 1..=n {
            sum += a[k] * out[n - k];
        }
        out[n] = -inv_a0 * sum;
    }
    Ok(())
}

/// Formal derivative $(D A)_n = (n + 1) a_{n + 1}$ with highest truncated slot set to `0.0`.
pub fn ogf_formal_deriv(a: &[f64], out: &mut [f64]) -> CombResult<()> {
    let len = a.len();
    if out.len() < len {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: len,
            actual: out.len(),
        });
    }
    if len == 0 {
        return Ok(());
    }
    for n in 0..(len - 1) {
        out[n] = ((n + 1) as f64) * a[n + 1];
    }
    out[len - 1] = 0.0;
    Ok(())
}

/// Formal integral $(\int A)_0 = 0$, $(\int A)_n = a_{n - 1} / n$ for $1 \le n < N$.
pub fn ogf_formal_integ(a: &[f64], out: &mut [f64]) -> CombResult<()> {
    let len = a.len();
    if out.len() < len {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: len,
            actual: out.len(),
        });
    }
    if len == 0 {
        return Ok(());
    }
    out[0] = 0.0;
    for n in 1..len {
        out[n] = a[n - 1] / (n as f64);
    }
    Ok(())
}

/// Truncated EGF binomial convolution: for $\hat{A}(x) = \sum_{n \ge 0} a_n \frac{x^n}{n!}$ and
/// $\hat{B}(x) = \sum_{n \ge 0} b_n \frac{x^n}{n!}$, computes $c_n = \sum_{k=0}^n \binom{n}{k} a_k b_{n - k}$.
pub fn egf_mul(a: &[f64], b: &[f64], out: &mut [f64]) -> CombResult<()> {
    let len = check_series_len(a, b, out)?;
    for n in 0..len {
        let mut acc = 0.0;
        for k in 0..=n {
            let bin = binomial(n as u64, k as u64)? as f64;
            acc += bin * a[k] * b[n - k];
        }
        out[n] = acc;
    }
    Ok(())
}

/// Truncated EGF exponential transform $\hat{B}(x) = \exp(\hat{A}(x)) \bmod x^N$ for $a_0 = 0$:
/// $b_0 = 1$ and $b_n = \sum_{k=1}^n \binom{n - 1}{k - 1} a_k b_{n - k}$ (generating connected-to-labelled structures).
pub fn egf_exp_zero_const(a: &[f64], out: &mut [f64]) -> CombResult<()> {
    let len = a.len();
    if out.len() < len {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: len,
            actual: out.len(),
        });
    }
    if len == 0 {
        return Ok(());
    }
    if a[0].abs() > 1e-12 {
        return Err(CombinatoricsError::ArithmeticOverflow);
    }
    out[0] = 1.0;
    for n in 1..len {
        let mut sum = 0.0;
        for k in 1..=n {
            let bin = binomial((n - 1) as u64, (k - 1) as u64)? as f64;
            sum += bin * a[k] * out[n - k];
        }
        out[n] = sum;
    }
    Ok(())
}
