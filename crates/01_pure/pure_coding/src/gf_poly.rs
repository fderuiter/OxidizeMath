// [cite:pure_coding]
//! Slice-backed univariate polynomial arithmetic over any [`FiniteField`] (ascending coefficients $c_0 + c_1 x + \dots$).

use crate::error::{CodingError, CodingResult};
use crate::gf_prime::FiniteField;

/// Returns the degree $\deg(p)$ of polynomial `coeffs`, or `None` if all entries are zero.
#[must_use]
pub fn poly_degree<F: FiniteField>(coeffs: &[F]) -> Option<usize> {
    coeffs.iter().rposition(|c| !c.is_zero())
}

/// Canonical length (`deg + 1`, or `0` for the zero polynomial).
#[must_use]
pub fn poly_trim_len<F: FiniteField>(coeffs: &[F]) -> usize {
    poly_degree(coeffs).map_or(0, |d| d + 1)
}

/// Evaluates $p(x) = \sum_{i=0}^d c_i x^i$ via Horner's rule.
#[must_use]
pub fn poly_eval<F: FiniteField>(coeffs: &[F], x: F) -> F {
    let len = poly_trim_len(coeffs);
    let mut acc = F::ZERO;
    for &c in coeffs[..len].iter().rev() {
        acc = acc.gf_mul(x).gf_add(c);
    }
    acc
}

/// Computes $out = a + b$, returning the trimmed length of `out`.
pub fn poly_add<F: FiniteField>(a: &[F], b: &[F], out: &mut [F]) -> CodingResult<usize> {
    let alen = poly_trim_len(a);
    let blen = poly_trim_len(b);
    let req = alen.max(blen);
    if out.len() < req {
        return Err(CodingError::ScratchCapacityExceeded {
            required: req,
            available: out.len(),
        });
    }
    for (i, slot) in out.iter_mut().enumerate().take(req) {
        let va = if i < alen { a[i] } else { F::ZERO };
        let vb = if i < blen { b[i] } else { F::ZERO };
        *slot = va.gf_add(vb);
    }
    Ok(poly_trim_len(&out[..req]))
}

/// Computes $out = a - b$, returning the trimmed length of `out`.
pub fn poly_sub<F: FiniteField>(a: &[F], b: &[F], out: &mut [F]) -> CodingResult<usize> {
    let alen = poly_trim_len(a);
    let blen = poly_trim_len(b);
    let req = alen.max(blen);
    if out.len() < req {
        return Err(CodingError::ScratchCapacityExceeded {
            required: req,
            available: out.len(),
        });
    }
    for (i, slot) in out.iter_mut().enumerate().take(req) {
        let va = if i < alen { a[i] } else { F::ZERO };
        let vb = if i < blen { b[i] } else { F::ZERO };
        *slot = va.gf_sub(vb);
    }
    Ok(poly_trim_len(&out[..req]))
}

/// Computes Cauchy product $out = a \cdot b$, returning the trimmed length of `out`.
pub fn poly_mul<F: FiniteField>(a: &[F], b: &[F], out: &mut [F]) -> CodingResult<usize> {
    let alen = poly_trim_len(a);
    let blen = poly_trim_len(b);
    if alen == 0 || blen == 0 {
        return Ok(0);
    }
    let req = alen + blen - 1;
    if out.len() < req {
        return Err(CodingError::ScratchCapacityExceeded {
            required: req,
            available: out.len(),
        });
    }
    out[..req].fill(F::ZERO);
    for (i, &ca) in a[..alen].iter().enumerate() {
        if !ca.is_zero() {
            for (j, &cb) in b[..blen].iter().enumerate() {
                out[i + j] = out[i + j].gf_add(ca.gf_mul(cb));
            }
        }
    }
    Ok(poly_trim_len(&out[..req]))
}

/// Euclidean polynomial division: writes `quot_out` and `rem_out` satisfying
/// `dividend = quot * divisor + rem` with $\deg(rem) < \deg(divisor)$, returning `(q_len, r_len)`.
pub fn poly_div_rem<F: FiniteField>(
    dividend: &[F],
    divisor: &[F],
    quot_out: &mut [F],
    rem_out: &mut [F],
) -> CodingResult<(usize, usize)> {
    let d_deg = poly_degree(divisor).ok_or(CodingError::DivisionByZero)?;
    let n_len = poly_trim_len(dividend);
    if rem_out.len() < n_len {
        return Err(CodingError::ScratchCapacityExceeded {
            required: n_len,
            available: rem_out.len(),
        });
    }
    rem_out[..n_len].copy_from_slice(&dividend[..n_len]);
    if n_len <= d_deg {
        return Ok((0, n_len));
    }
    let q_req = n_len - d_deg;
    if quot_out.len() < q_req {
        return Err(CodingError::ScratchCapacityExceeded {
            required: q_req,
            available: quot_out.len(),
        });
    }
    quot_out[..q_req].fill(F::ZERO);
    let inv_lead = divisor[d_deg].gf_inv()?;
    for shift in (0..q_req).rev() {
        let coeff = rem_out[shift + d_deg].gf_mul(inv_lead);
        quot_out[shift] = coeff;
        if !coeff.is_zero() {
            for (j, &dc) in divisor[..=d_deg].iter().enumerate() {
                rem_out[shift + j] = rem_out[shift + j].gf_sub(coeff.gf_mul(dc));
            }
        }
    }
    Ok((
        poly_trim_len(&quot_out[..q_req]),
        poly_trim_len(&rem_out[..n_len]),
    ))
}

/// Monic polynomial greatest common divisor $\gcd(a, b)$ using fixed stack capacity `CAP`.
pub fn poly_gcd<F: FiniteField, const CAP: usize>(
    a: &[F],
    b: &[F],
    out: &mut [F],
) -> CodingResult<usize> {
    let alen = poly_trim_len(a);
    let blen = poly_trim_len(b);
    if alen > CAP || blen > CAP {
        return Err(CodingError::ScratchCapacityExceeded {
            required: alen.max(blen),
            available: CAP,
        });
    }
    let mut r0 = [F::ZERO; CAP];
    let mut r1 = [F::ZERO; CAP];
    let mut q_buf = [F::ZERO; CAP];
    let mut rem_buf = [F::ZERO; CAP];
    r0[..alen].copy_from_slice(&a[..alen]);
    r1[..blen].copy_from_slice(&b[..blen]);
    let (mut l0, mut l1) = (alen, blen);
    while l1 > 0 {
        let (_, rlen) = poly_div_rem(&r0[..l0], &r1[..l1], &mut q_buf, &mut rem_buf)?;
        r0[..l1].copy_from_slice(&r1[..l1]);
        l0 = l1;
        r1[..rlen].copy_from_slice(&rem_buf[..rlen]);
        l1 = rlen;
    }
    if l0 == 0 {
        return Ok(0);
    }
    if out.len() < l0 {
        return Err(CodingError::ScratchCapacityExceeded {
            required: l0,
            available: out.len(),
        });
    }
    let inv_lead = r0[l0 - 1].gf_inv()?;
    for (i, slot) in out.iter_mut().enumerate().take(l0) {
        *slot = r0[i].gf_mul(inv_lead);
    }
    Ok(l0)
}

/// Formal derivative $p'(x) = \sum_{i=1}^d (i \bmod \operatorname{char}(F)) c_i x^{i - 1}$.
pub fn poly_formal_deriv<F: FiniteField>(coeffs: &[F], out: &mut [F]) -> CodingResult<usize> {
    let len = poly_trim_len(coeffs);
    if len <= 1 {
        return Ok(0);
    }
    let req = len - 1;
    if out.len() < req {
        return Err(CodingError::ScratchCapacityExceeded {
            required: req,
            available: out.len(),
        });
    }
    let p = F::CHARACTERISTIC;
    for (deg, slot) in out.iter_mut().enumerate().take(req) {
        let mult = if p > 0 { (deg + 1) % p } else { deg + 1 };
        let mut factor = F::ZERO;
        for _ in 0..mult {
            factor = factor.gf_add(F::ONE);
        }
        *slot = factor.gf_mul(coeffs[deg + 1]);
    }
    Ok(poly_trim_len(&out[..req]))
}
