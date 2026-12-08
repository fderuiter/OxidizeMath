// [cite:engine_symbolic]
//! Monic Euclidean and Extended Euclidean univariate polynomial GCD over [`SolverWorkspace`].

use super::univariate::{
    poly_div_rem_into, poly_effective_len, poly_make_monic, poly_max_norm, poly_root_scale_exp,
    poly_scale_coords_in_place,
};
use crate::error::SymbolicError;
use math_memory::{SolverWorkspace, padded_slice_bytes};
use math_scalars::RealField;

/// Computes a conservative workspace byte budget for [`poly_gcd_into`] and [`poly_extended_gcd_into`].
#[inline]
#[must_use]
pub const fn poly_gcd_workspace_bytes<T: RealField>(max_len: usize) -> usize {
    let n = max_len.saturating_mul(2).saturating_add(4);
    let Some(one_buf) = padded_slice_bytes::<T>(n) else {
        return usize::MAX;
    };
    one_buf.saturating_mul(9).saturating_add(128)
}

/// Computes the monic greatest common divisor $\gcd(A, B)$ in ascending-degree form inside `workspace`.
///
/// Mathematical form:
/// $$\gcd(A, B) = \gcd(B, A \bmod B), \quad \operatorname{lc}(\gcd(A, B)) = 1.$$
///
/// Reference: `docs/math_specs/engine_symbolic.md`.
///
/// # Stability
/// Normalizes intermediate remainders by their $\ell_\infty$ norm at every step and balances
/// coordinates via exact [`RealField::ldexp`] shifts to prevent exponent overflow or underflow.
///
/// # Domain of Validity
/// Valid for real-coefficient polynomials up to the capacity of `gcd_out` and `workspace`.
/// If both inputs are zero within `tol`, writes nothing and returns `Ok(0)`.
pub fn poly_gcd_into<T: RealField, W: SolverWorkspace + ?Sized>(
    a: &[T],
    b: &[T],
    gcd_out: &mut [T],
    tol: T,
    workspace: &mut W,
) -> Result<usize, SymbolicError> {
    let len_a = poly_effective_len(a, tol);
    let len_b = poly_effective_len(b, tol);
    if len_a == 0 && len_b == 0 {
        return Ok(0);
    }
    let max_n = len_a.max(len_b).max(1);
    let mut cursor = workspace.cursor();
    let r0 = cursor.alloc_slice::<T>(max_n)?;
    let r1 = cursor.alloc_slice::<T>(max_n)?;
    let q_buf = cursor.alloc_slice::<T>(max_n)?;
    let rem_buf = cursor.alloc_slice::<T>(max_n)?;

    let shift = choose_pair_scale_exp(&a[..len_a], &b[..len_b]);
    r0[..len_a].copy_from_slice(&a[..len_a]);
    r1[..len_b].copy_from_slice(&b[..len_b]);
    poly_scale_coords_in_place(&mut r0[..len_a], shift);
    poly_scale_coords_in_place(&mut r1[..len_b], shift);
    let (mut n0, _) = normalize_linf(r0, len_a, T::ZERO);
    let (mut n1, _) = normalize_linf(r1, len_b, T::ZERO);

    if n0 == 0 {
        poly_scale_coords_in_place(&mut r1[..n1], -shift);
        return copy_monic(&r1[..n1], gcd_out, T::ZERO);
    }

    while n1 > 0 {
        let (_, nr) = poly_div_rem_into(&r0[..n0], &r1[..n1], q_buf, rem_buf, tol)?;
        let (nr_clean, _) = normalize_linf(rem_buf, nr, tol);
        r0[..n1].copy_from_slice(&r1[..n1]);
        n0 = n1;
        r1[..nr_clean].copy_from_slice(&rem_buf[..nr_clean]);
        n1 = nr_clean;
    }

    poly_scale_coords_in_place(&mut r0[..n0], -shift);
    copy_monic(&r0[..n0], gcd_out, T::ZERO)
}

/// Extended Euclidean polynomial GCD computing monic $G(x)$ and Bézout cofactors $(S(x), T(x))$
/// satisfying $S(x) A(x) + T(x) B(x) = G(x)$.
#[allow(clippy::too_many_arguments)]
pub fn poly_extended_gcd_into<T: RealField, W: SolverWorkspace + ?Sized>(
    a: &[T],
    b: &[T],
    gcd_out: &mut [T],
    bezout_s: &mut [T],
    bezout_t: &mut [T],
    tol: T,
    workspace: &mut W,
) -> Result<(usize, usize, usize), SymbolicError> {
    let len_a = poly_effective_len(a, tol);
    let len_b = poly_effective_len(b, tol);
    if len_a == 0 && len_b == 0 {
        return Ok((0, 0, 0));
    }
    let cap = (len_a + len_b + 2).max(4);
    let mut cursor = workspace.cursor();
    let r0 = cursor.alloc_slice::<T>(cap)?;
    let r1 = cursor.alloc_slice::<T>(cap)?;
    let s0 = cursor.alloc_slice::<T>(cap)?;
    let s1 = cursor.alloc_slice::<T>(cap)?;
    let t0 = cursor.alloc_slice::<T>(cap)?;
    let t1 = cursor.alloc_slice::<T>(cap)?;
    let q_buf = cursor.alloc_slice::<T>(cap)?;
    let rem_buf = cursor.alloc_slice::<T>(cap)?;
    let next_buf = cursor.alloc_slice::<T>(cap)?;

    r0[..len_a].copy_from_slice(&a[..len_a]);
    r1[..len_b].copy_from_slice(&b[..len_b]);
    let (mut n_r0, norm_a) = normalize_linf(r0, len_a, tol);
    let (mut n_r1, norm_b) = normalize_linf(r1, len_b, tol);
    let (mut n_s0, mut n_s1) = (0usize, 0usize);
    let (mut n_t0, mut n_t1) = (0usize, 0usize);
    if n_r0 > 0 {
        s0[0] = T::ONE / norm_a;
        n_s0 = 1;
    }
    if n_r1 > 0 {
        t1[0] = T::ONE / norm_b;
        n_t1 = 1;
    }

    while n_r1 > 0 {
        let (nq, nr) = poly_div_rem_into(&r0[..n_r0], &r1[..n_r1], q_buf, rem_buf, tol)?;
        n_s0 = step_bezout(s0, n_s0, s1, n_s1, &q_buf[..nq], next_buf, tol);
        n_t0 = step_bezout(t0, n_t0, t1, n_t1, &q_buf[..nq], next_buf, tol);
        let (nr_eff, r_norm) = normalize_linf(rem_buf, nr, tol);
        if nr_eff > 0 {
            scale_slice(&mut s0[..n_s0], T::ONE / r_norm);
            scale_slice(&mut t0[..n_t0], T::ONE / r_norm);
        }
        core::mem::swap(&mut n_s0, &mut n_s1);
        s0[..cap].swap_with_slice(&mut s1[..cap]);
        core::mem::swap(&mut n_t0, &mut n_t1);
        t0[..cap].swap_with_slice(&mut t1[..cap]);
        r0[..n_r1].copy_from_slice(&r1[..n_r1]);
        n_r0 = n_r1;
        r1[..nr_eff].copy_from_slice(&rem_buf[..nr_eff]);
        n_r1 = nr_eff;
    }

    finalize_extended_gcd(
        &r0[..n_r0],
        &s0[..n_s0],
        &t0[..n_t0],
        gcd_out,
        bezout_s,
        bezout_t,
        tol,
    )
}

fn choose_pair_scale_exp<T: RealField>(a: &[T], b: &[T]) -> i32 {
    let ea = poly_root_scale_exp(a);
    let eb = poly_root_scale_exp(b);
    if a.len() <= 1 {
        eb
    } else if b.len() <= 1 {
        ea
    } else {
        (ea + eb) / 2
    }
}

#[inline]
fn scale_slice<T: RealField>(slice: &mut [T], factor: T) {
    for c in slice {
        *c *= factor;
    }
}

fn step_bezout<T: RealField>(
    u0: &mut [T],
    n_u0: usize,
    u1: &[T],
    n_u1: usize,
    q: &[T],
    scratch: &mut [T],
    tol: T,
) -> usize {
    let prod_len = if n_u1 == 0 || q.is_empty() {
        0
    } else {
        n_u1 + q.len() - 1
    };
    let out_len = n_u0.max(prod_len);
    scratch[..out_len].fill(T::ZERO);
    scratch[..n_u0].copy_from_slice(&u0[..n_u0]);
    for i in 0..q.len() {
        for j in 0..n_u1 {
            scratch[i + j] -= q[i] * u1[j];
        }
    }
    let contrib_scale =
        poly_max_norm(&u0[..n_u0]).max(poly_max_norm(q) * poly_max_norm(&u1[..n_u1]));
    let step_tol = tol.max(T::EPSILON * T::from_usize(out_len.max(4))) * contrib_scale;
    let eff = poly_effective_len(&scratch[..out_len], step_tol);
    u0[..eff].copy_from_slice(&scratch[..eff]);
    eff
}

fn finalize_extended_gcd<T: RealField>(
    r: &[T],
    s: &[T],
    t: &[T],
    gcd_out: &mut [T],
    s_out: &mut [T],
    t_out: &mut [T],
    tol: T,
) -> Result<(usize, usize, usize), SymbolicError> {
    let nr = poly_effective_len(r, tol);
    if nr == 0 {
        return Ok((0, 0, 0));
    }
    if gcd_out.len() < nr || s_out.len() < s.len() || t_out.len() < t.len() {
        return Err(SymbolicError::DimensionMismatch {
            expected: nr.max(s.len()).max(t.len()),
            actual: gcd_out.len().min(s_out.len()).min(t_out.len()),
        });
    }
    let lead = r[nr - 1];
    for i in 0..nr {
        gcd_out[i] = r[i] / lead;
    }
    gcd_out[nr - 1] = T::ONE;
    for i in 0..s.len() {
        s_out[i] = s[i] / lead;
    }
    for i in 0..t.len() {
        t_out[i] = t[i] / lead;
    }
    let s_tol = tol * poly_max_norm(&s_out[..s.len()]);
    let t_tol = tol * poly_max_norm(&t_out[..t.len()]);
    let ns = poly_effective_len(&s_out[..s.len()], s_tol);
    let nt = poly_effective_len(&t_out[..t.len()], t_tol);
    Ok((nr, ns, nt))
}

pub(crate) fn normalize_linf<T: RealField>(buf: &mut [T], len: usize, tol: T) -> (usize, T) {
    let norm = poly_max_norm(&buf[..len]);
    if norm <= tol {
        return (0, T::ZERO);
    }
    let inv = T::ONE / norm;
    for c in &mut buf[..len] {
        *c *= inv;
    }
    let scaled_tol = tol * inv;
    (poly_effective_len(&buf[..len], scaled_tol), norm)
}

fn copy_monic<T: RealField>(src: &[T], dst: &mut [T], tol: T) -> Result<usize, SymbolicError> {
    let eff = poly_effective_len(src, tol);
    if eff == 0 {
        return Ok(0);
    }
    if dst.len() < eff {
        return Err(SymbolicError::DimensionMismatch {
            expected: eff,
            actual: dst.len(),
        });
    }
    dst[..eff].copy_from_slice(&src[..eff]);
    poly_make_monic(dst, eff, tol)
}
