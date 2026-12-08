//! Overflow-free subresultant polynomial remainder sequence (PRS) over [`dashu::integer::IBig`].
//!
//! Reference: von zur Gathen & Gerhard (2013), *Modern Computer Algebra* (3rd ed.), Ch. 6.

// [cite:advanced_linear_algebra]

use crate::pure_math::algebra::polynomial::Polynomial;
use crate::pure_math::algebra::traits::{EuclideanDomain, Ring};
use dashu::integer::IBig;

#[verified_engine::verified]
pub(super) fn ibig_abs(x: IBig) -> IBig {
    if x < IBig::ZERO { -x } else { x }
}

#[verified_engine::verified]
pub(super) fn ibig_gcd(mut a: IBig, mut b: IBig) -> IBig {
    a = ibig_abs(a);
    b = ibig_abs(b);
    while !b.is_zero() {
        let r = a % b.clone();
        a = b;
        b = r;
    }
    a
}

#[verified_engine::verified]
fn ibig_pow(base: &IBig, mut exp: usize) -> IBig {
    let mut acc = IBig::ONE;
    let mut cur = base.clone();
    while exp > 0 {
        if exp & 1 == 1 {
            acc *= cur.clone();
        }
        exp >>= 1;
        if exp > 0 {
            cur = cur.clone() * cur;
        }
    }
    acc
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn div_poly_exact_scalar(poly: &Polynomial<IBig>, scalar: &IBig) -> Polynomial<IBig> {
    let coeffs = poly
        .coeffs
        .iter()
        .map(|c| c.clone() / scalar.clone())
        .collect();
    Polynomial::new(coeffs)
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn ibig_content(poly: &Polynomial<IBig>) -> IBig {
    let mut g = IBig::ZERO;
    for c in &poly.coeffs {
        if !c.is_zero() {
            g = if g.is_zero() {
                ibig_abs(c.clone())
            } else {
                ibig_gcd(g, c.clone())
            };
        }
    }
    g
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn ibig_primitive_positive(poly: &Polynomial<IBig>) -> Polynomial<IBig> {
    let cont = ibig_content(poly);
    if cont.is_zero() {
        return Polynomial::zero();
    }
    let mut pp = div_poly_exact_scalar(poly, &cont);
    if let Some(lc) = pp.leading_coeff()
        && *lc < IBig::ZERO
    {
        pp = Polynomial::new(pp.coeffs.into_iter().map(|c| -c).collect());
    }
    pp
}

/// Computes the exact integer polynomial GCD via Collins-Brown subresultant PRS over [`IBig`].
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub(super) fn subresultant_prs_gcd_ibig(
    lhs: &Polynomial<IBig>,
    rhs: &Polynomial<IBig>,
) -> Polynomial<IBig> {
    if lhs.is_zero() {
        return ibig_primitive_positive(rhs).scale(&ibig_content(rhs));
    }
    if rhs.is_zero() {
        return ibig_primitive_positive(lhs).scale(&ibig_content(lhs));
    }
    let c_gcd = ibig_gcd(ibig_content(lhs), ibig_content(rhs));
    let mut a = ibig_primitive_positive(lhs);
    let mut b = ibig_primitive_positive(rhs);
    if a.coeffs.len() < b.coeffs.len() {
        std::mem::swap(&mut a, &mut b);
    }
    let mut g = IBig::ONE;
    let mut h = IBig::ONE;
    while b.coeffs.len() > 1 {
        let delta = a.coeffs.len() - b.coeffs.len();
        let Ok((_, r, _)) = a.pseudo_div_rem(&b) else {
            break;
        };
        if r.is_zero() {
            return ibig_primitive_positive(&b).scale(&c_gcd);
        }
        let denom = &g * ibig_pow(&h, delta);
        let next_b = div_poly_exact_scalar(&r, &denom);
        g = b.leading_coeff().cloned().unwrap_or(IBig::ONE);
        h = if delta == 0 {
            h
        } else if delta == 1 {
            g.clone()
        } else {
            ibig_pow(&g, delta) / ibig_pow(&h, delta - 1)
        };
        a = b;
        b = next_b;
    }
    if b.is_zero() {
        ibig_primitive_positive(&a).scale(&c_gcd)
    } else {
        Polynomial::new(vec![c_gcd])
    }
}

/// Attempts to compute `ring_gcd` via exact [`IBig`] lifting and subresultant PRS.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub(super) fn try_ring_gcd_via_ibig<T: EuclideanDomain>(
    lhs: &Polynomial<T>,
    rhs: &Polynomial<T>,
) -> Option<Polynomial<T>> {
    let a_coeffs: Option<Vec<IBig>> = lhs.coeffs.iter().map(EuclideanDomain::to_ibig).collect();
    let b_coeffs: Option<Vec<IBig>> = rhs.coeffs.iter().map(EuclideanDomain::to_ibig).collect();
    let g_big = subresultant_prs_gcd_ibig(&Polynomial::new(a_coeffs?), &Polynomial::new(b_coeffs?));
    let out: Option<Vec<T>> = g_big.coeffs.iter().map(T::from_ibig).collect();
    Some(Polynomial::new(out?))
}
