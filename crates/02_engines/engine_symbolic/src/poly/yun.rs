// [cite:engine_symbolic]
//! Yun's characteristic-0 square-free univariate polynomial decomposition over [`SolverWorkspace`].

use super::gcd::{poly_gcd_into, poly_gcd_workspace_bytes};
use super::univariate::{
    poly_derivative_into, poly_div_rem_into, poly_effective_len, poly_make_monic,
    poly_root_scale_exp, poly_scale_coords_in_place,
};
use crate::error::SymbolicError;
use math_memory::{SolverWorkspace, padded_slice_bytes};
use math_scalars::RealField;

/// Descriptor indexing a monic square-free factor $g_m(x)^m$ inside a flat coefficient pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SquareFreeFactor {
    /// Starting index inside the caller's `coeff_pool` slice.
    pub offset: usize,
    /// Ascending coefficient count (`degree + 1`) of this monic square-free factor.
    pub len: usize,
    /// Positive integer multiplicity $m \ge 1$ in $f(x) = c \prod_m g_m(x)^m$.
    pub multiplicity: usize,
}

/// Computes a conservative workspace byte budget for [`yun_square_free_into`].
#[inline]
#[must_use]
pub const fn yun_workspace_bytes<T: RealField>(max_len: usize) -> usize {
    let n = if max_len < 4 { 4 } else { max_len + 1 };
    let Some(buf) = padded_slice_bytes::<T>(n) else {
        return usize::MAX;
    };
    buf.saturating_mul(10)
        .saturating_add(poly_gcd_workspace_bytes::<T>(n))
        .saturating_add(256)
}

/// Decomposes $f(x) = \text{lead} \cdot \prod_k g_k(x)^{m_k}$ into monic pairwise-coprime
/// square-free factors using Yun's algorithm (1976).
///
/// Mathematical form:
/// $$c_0 = \gcd(f, f'), \quad w_1 = f / c_0, \quad y_1 = f' / c_0, \quad z_1 = y_1 - w_1', \quad g_i = \gcd(w_i, z_i)$$
///
/// Reference: D. Y. Y. Yun, Proc. ACM SYMSAC '76, pp. 26–35 (1976), <https://doi.org/10.1145/800205.806320>.
///
/// # Stability
/// Operates on normalized monic quotients and max-norm scaled Euclidean GCDs.
///
/// # Domain of Validity
/// Requires characteristic-0 real scalar fields (`f32`, `f64`) and non-constant polynomials
/// ($\deg(f) \ge 1$ returns positive-degree factors; constant/zero polynomials return `0` factors).
pub fn yun_square_free_into<T: RealField, W: SolverWorkspace + ?Sized>(
    coeffs: &[T],
    coeff_pool: &mut [T],
    factors_out: &mut [SquareFreeFactor],
    tol: T,
    workspace: &mut W,
) -> Result<(T, usize), SymbolicError> {
    let eff = poly_effective_len(coeffs, tol);
    if eff == 0 {
        return Ok((T::ZERO, 0));
    }
    ensure_finite(&coeffs[..eff])?;
    let lead = coeffs[eff - 1];
    if eff == 1 {
        return Ok((lead, 0));
    }

    let mut cursor = workspace.cursor();
    let f_monic = cursor.alloc_slice::<T>(eff)?;
    let df = cursor.alloc_slice::<T>(eff)?;
    let c0 = cursor.alloc_slice::<T>(eff)?;
    let w = cursor.alloc_slice::<T>(eff)?;
    let y = cursor.alloc_slice::<T>(eff)?;
    let z = cursor.alloc_slice::<T>(eff)?;
    let g = cursor.alloc_slice::<T>(eff)?;
    let tmp_q = cursor.alloc_slice::<T>(eff)?;
    let tmp_r = cursor.alloc_slice::<T>(eff)?;
    let mut sub_ws = cursor.into_arena();

    let shift = poly_root_scale_exp(&coeffs[..eff]);
    f_monic[..eff].copy_from_slice(&coeffs[..eff]);
    poly_scale_coords_in_place(&mut f_monic[..eff], shift);
    let nf = poly_make_monic(f_monic, eff, T::ZERO)?;
    let ndf = poly_derivative_into(&f_monic[..nf], df, T::ZERO)?;
    let nc0 = poly_gcd_into(&f_monic[..nf], &df[..ndf], c0, tol, &mut sub_ws)?;

    if nc0 <= 1 {
        let count =
            push_unscaled_factor(&mut f_monic[..nf], shift, 1, coeff_pool, 0, factors_out, 0)?;
        return Ok((lead, count.1));
    }

    let (mut nw, _) = poly_div_rem_into(&f_monic[..nf], &c0[..nc0], w, tmp_r, tol)?;
    nw = poly_make_monic(w, nw, T::ZERO)?;
    let (ny, _) = poly_div_rem_into(&df[..ndf], &c0[..nc0], y, tmp_r, tol)?;
    let nz = subtract_deriv(&y[..ny], &w[..nw], z, tmp_q, tol)?;
    let fac_count = yun_extract_factors(
        w,
        nw,
        y,
        z,
        nz,
        g,
        tmp_q,
        tmp_r,
        shift,
        tol,
        nf - 1,
        &mut sub_ws,
        coeff_pool,
        factors_out,
    )?;
    Ok((lead, fac_count))
}

#[allow(clippy::too_many_arguments)]
fn yun_extract_factors<T: RealField>(
    w: &mut [T],
    mut nw: usize,
    y: &mut [T],
    z: &mut [T],
    mut nz: usize,
    g: &mut [T],
    tmp_q: &mut [T],
    tmp_r: &mut [T],
    shift: i32,
    tol: T,
    max_mult: usize,
    sub_ws: &mut math_memory::ByteArena<'_>,
    coeff_pool: &mut [T],
    factors_out: &mut [SquareFreeFactor],
) -> Result<usize, SymbolicError> {
    let (mut pool_pos, mut fac_count, mut mult) = (0usize, 0usize, 1usize);
    while nz > 0 && nw > 1 {
        if mult >= max_mult {
            return Err(SymbolicError::DepthLimitExceeded { limit: max_mult });
        }
        ensure_finite(&w[..nw])?;
        ensure_finite(&z[..nz])?;
        let ng = poly_gcd_into(&w[..nw], &z[..nz], g, tol, sub_ws)?;
        if ng > 1 {
            (pool_pos, fac_count) = push_unscaled_factor(
                &mut g[..ng],
                shift,
                mult,
                coeff_pool,
                pool_pos,
                factors_out,
                fac_count,
            )?;
            poly_scale_coords_in_place(&mut g[..ng], shift);
            let _ = poly_make_monic(g, ng, T::ZERO)?;
        }
        let (next_nw, _) = poly_div_rem_into(&w[..nw], &g[..ng.max(1)], tmp_q, tmp_r, tol)?;
        w[..next_nw].copy_from_slice(&tmp_q[..next_nw]);
        nw = poly_make_monic(w, next_nw, T::ZERO)?;
        if nw <= 1 {
            break;
        }
        let (next_ny, _) = poly_div_rem_into(&z[..nz], &g[..ng.max(1)], y, tmp_r, tol)?;
        nz = subtract_deriv(&y[..next_ny], &w[..nw], z, tmp_q, tol)?;
        mult += 1;
    }

    if nw > 1 {
        (_, fac_count) = push_unscaled_factor(
            &mut w[..nw],
            shift,
            mult,
            coeff_pool,
            pool_pos,
            factors_out,
            fac_count,
        )?;
    }
    Ok(fac_count)
}

#[allow(clippy::too_many_arguments)]
fn push_unscaled_factor<T: RealField>(
    poly: &mut [T],
    shift: i32,
    multiplicity: usize,
    pool: &mut [T],
    pool_pos: usize,
    factors: &mut [SquareFreeFactor],
    fac_count: usize,
) -> Result<(usize, usize), SymbolicError> {
    poly_scale_coords_in_place(poly, -shift);
    let len = poly.len();
    let eff = poly_make_monic(poly, len, T::ZERO)?;
    push_factor(
        &poly[..eff],
        multiplicity,
        pool,
        pool_pos,
        factors,
        fac_count,
    )
}

fn subtract_deriv<T: RealField>(
    y: &[T],
    w: &[T],
    z_out: &mut [T],
    dw_scratch: &mut [T],
    tol: T,
) -> Result<usize, SymbolicError> {
    let ndw = poly_derivative_into(w, dw_scratch, tol)?;
    let n = y.len().max(ndw);
    z_out[..n].fill(T::ZERO);
    z_out[..y.len()].copy_from_slice(y);
    for i in 0..ndw {
        z_out[i] -= dw_scratch[i];
    }
    Ok(poly_effective_len(&z_out[..n], tol))
}

fn push_factor<T: RealField>(
    poly: &[T],
    multiplicity: usize,
    pool: &mut [T],
    pool_pos: usize,
    factors: &mut [SquareFreeFactor],
    fac_count: usize,
) -> Result<(usize, usize), SymbolicError> {
    if fac_count >= factors.len() {
        return Err(SymbolicError::CapacityExceeded {
            required: fac_count + 1,
            capacity: factors.len(),
        });
    }
    let end = pool_pos + poly.len();
    if end > pool.len() {
        return Err(SymbolicError::CapacityExceeded {
            required: end,
            capacity: pool.len(),
        });
    }
    pool[pool_pos..end].copy_from_slice(poly);
    factors[fac_count] = SquareFreeFactor {
        offset: pool_pos,
        len: poly.len(),
        multiplicity,
    };
    Ok((end, fac_count + 1))
}

#[inline]
fn ensure_finite<T: RealField>(coeffs: &[T]) -> Result<(), SymbolicError> {
    if coeffs.iter().all(T::is_finite) {
        Ok(())
    } else {
        Err(SymbolicError::NonFiniteValue)
    }
}
