// [cite:engine_symbolic]
//! Sturm sequence real-root counting and iterative root-interval isolation over [`SolverWorkspace`].

use super::gcd::{poly_gcd_into, poly_gcd_workspace_bytes};
use super::univariate::{
    poly_derivative_into, poly_div_rem_into, poly_effective_len, poly_eval_horner, poly_make_monic,
    poly_max_norm, poly_root_scale_exp, poly_scale_coords_in_place,
};
use crate::error::SymbolicError;
use math_memory::{SolverWorkspace, padded_slice_bytes};
use math_scalars::RealField;

const MAX_STURM_STACK: usize = 256;

/// Half-open or closed real interval $[a, b]$ isolating a single distinct real root of $p(x)$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RootInterval<T> {
    /// Lower interval endpoint.
    pub low: T,
    /// Upper interval endpoint.
    pub high: T,
}

/// Computes a conservative workspace byte budget for [`sturm_root_count`] and [`isolate_real_roots_into`].
#[inline]
#[must_use]
pub const fn sturm_workspace_bytes<T: RealField>(max_len: usize) -> usize {
    let n = if max_len < 4 { 4 } else { max_len + 1 };
    let chain_scalars = n * n + 9 * n;
    let Some(s_bytes) = padded_slice_bytes::<T>(chain_scalars) else {
        return usize::MAX;
    };
    let Some(i_bytes) = padded_slice_bytes::<usize>(2 * n + 4) else {
        return usize::MAX;
    };
    s_bytes
        .saturating_add(i_bytes)
        .saturating_add(poly_gcd_workspace_bytes::<T>(n))
        .saturating_add(512)
}

/// Counts the number of **distinct** real roots of `coeffs` in the half-open interval $(a, b]$
/// using Sturm's theorem on the square-free part $p_{\text{sf}} = p / \gcd(p, p')$.
///
/// Mathematical form:
/// $$\#\{\xi \in (a, b] : p(\xi) = 0\} = V(a) - V(b)$$
///
/// Reference: `docs/math_specs/engine_symbolic.md`.
///
/// # Stability
/// Square-free pre-reduction ensures simple roots of $p_{\text{sf}}$, while exact
/// [`RealField::ldexp`] coordinate scaling and max-norm normalization prevent overflow.
///
/// # Domain of Validity
/// Requires $a \le b$ and non-zero polynomial `coeffs` (`poly_effective_len(coeffs, tol) > 0`).
pub fn sturm_root_count<T: RealField, W: SolverWorkspace + ?Sized>(
    coeffs: &[T],
    a: T,
    b: T,
    tol: T,
    workspace: &mut W,
) -> Result<usize, SymbolicError> {
    let eff = poly_effective_len(coeffs, tol);
    if eff == 0 {
        return Err(SymbolicError::DivisionByZero);
    }
    if eff == 1 || b <= a {
        return Ok(0);
    }
    let shift = poly_root_scale_exp(&coeffs[..eff]);
    let mut cursor = workspace.cursor();
    let scaled = cursor.alloc_slice::<T>(eff)?;
    let table = cursor.alloc_slice::<T>(eff * eff)?;
    let offsets = cursor.alloc_slice::<usize>(eff + 1)?;
    let lengths = cursor.alloc_slice::<usize>(eff + 1)?;
    let mut sub_ws = cursor.into_arena();
    scaled.copy_from_slice(&coeffs[..eff]);
    poly_scale_coords_in_place(scaled, shift);
    let chain_len = build_sturm_chain(scaled, table, offsets, lengths, tol, &mut sub_ws)?;
    let va = sign_variations_at(table, offsets, lengths, chain_len, a.ldexp(-shift));
    let vb = sign_variations_at(table, offsets, lengths, chain_len, b.ldexp(-shift));
    Ok(va.saturating_sub(vb))
}

/// Isolates all distinct real roots of `coeffs` into disjoint sorted intervals of width at most
/// `target_width` inside `out_intervals`, returning the number of isolated roots.
pub fn isolate_real_roots_into<T: RealField, W: SolverWorkspace + ?Sized>(
    coeffs: &[T],
    out_intervals: &mut [RootInterval<T>],
    target_width: T,
    tol: T,
    workspace: &mut W,
) -> Result<usize, SymbolicError> {
    let eff = poly_effective_len(coeffs, tol);
    if eff == 0 {
        return Err(SymbolicError::DivisionByZero);
    }
    if eff == 1 {
        return Ok(0);
    }
    let shift = poly_root_scale_exp(&coeffs[..eff]);
    let mut cursor = workspace.cursor();
    let scaled = cursor.alloc_slice::<T>(eff)?;
    let table = cursor.alloc_slice::<T>(eff * eff)?;
    let offsets = cursor.alloc_slice::<usize>(eff + 1)?;
    let lengths = cursor.alloc_slice::<usize>(eff + 1)?;
    let mut sub_ws = cursor.into_arena();
    scaled.copy_from_slice(&coeffs[..eff]);
    poly_scale_coords_in_place(scaled, shift);
    let chain_len = build_sturm_chain(scaled, table, offsets, lengths, tol, &mut sub_ws)?;

    let p_sf = &table[offsets[0]..offsets[0] + lengths[0]];
    let bound = cauchy_root_bound(p_sf);
    let low0 = -bound;
    let high0 = bound;
    let v_low0 = sign_variations_at(table, offsets, lengths, chain_len, low0);
    let v_high0 = sign_variations_at(table, offsets, lengths, chain_len, high0);
    let total_roots = v_low0.saturating_sub(v_high0);
    if total_roots == 0 {
        return Ok(0);
    }
    if out_intervals.len() < total_roots {
        return Err(SymbolicError::CapacityExceeded {
            required: total_roots,
            capacity: out_intervals.len(),
        });
    }

    let scaled_width = target_width.max(T::ZERO).ldexp(-shift);
    let found = bisect_sturm_intervals(
        table,
        offsets,
        lengths,
        chain_len,
        (low0, high0, v_low0, v_high0),
        out_intervals,
        scaled_width,
    )?;
    for iv in &mut out_intervals[..found] {
        iv.low = iv.low.ldexp(shift);
        iv.high = iv.high.ldexp(shift);
    }
    sort_intervals(&mut out_intervals[..found]);
    Ok(found)
}

#[allow(clippy::too_many_arguments)]
fn bisect_sturm_intervals<T: RealField>(
    table: &[T],
    offsets: &[usize],
    lengths: &[usize],
    chain_len: usize,
    initial: (T, T, usize, usize),
    out: &mut [RootInterval<T>],
    min_width: T,
) -> Result<usize, SymbolicError> {
    let mut stack = [(T::ZERO, T::ZERO, 0usize, 0usize); MAX_STURM_STACK];
    stack[0] = initial;
    let mut sp = 1usize;
    let mut found = 0usize;
    let asym = <T as math_scalars::ComplexField>::from_f64(0.500_000_119_209_289_6);

    while sp > 0 {
        sp -= 1;
        let (lo, hi, vlo, vhi) = stack[sp];
        let count = vlo.saturating_sub(vhi);
        if count == 0 {
            continue;
        }
        let width = hi - lo;
        if count == 1 && width <= min_width {
            out[found] = RootInterval { low: lo, high: hi };
            found += 1;
            continue;
        }
        let ulp_floor = T::EPSILON * lo.abs().max(hi.abs()) * T::from_usize(16);
        let mut mid = lo + width * T::HALF;
        if width <= ulp_floor || mid <= lo || mid >= hi {
            let emit = count.min(out.len().saturating_sub(found));
            for _ in 0..emit {
                out[found] = RootInterval { low: lo, high: hi };
                found += 1;
            }
            continue;
        }
        let p0 = &table[offsets[0]..offsets[0] + lengths[0]];
        if poly_eval_horner(p0, mid) == T::ZERO {
            let shifted = lo + width * asym;
            if shifted > lo && shifted < hi {
                mid = shifted;
            }
        }
        let vmid = sign_variations_at(table, offsets, lengths, chain_len, mid);
        if sp + 2 > MAX_STURM_STACK {
            return Err(SymbolicError::DepthLimitExceeded {
                limit: MAX_STURM_STACK,
            });
        }
        if vmid > vhi {
            stack[sp] = (mid, hi, vmid, vhi);
            sp += 1;
        }
        if vlo > vmid {
            stack[sp] = (lo, mid, vlo, vmid);
            sp += 1;
        }
    }
    Ok(found)
}

fn build_sturm_chain<T: RealField, W: SolverWorkspace + ?Sized>(
    coeffs: &[T],
    table: &mut [T],
    offsets: &mut [usize],
    lengths: &mut [usize],
    tol: T,
    workspace: &mut W,
) -> Result<usize, SymbolicError> {
    let n = coeffs.len();
    let mut cursor = workspace.cursor();
    let monic = cursor.alloc_slice::<T>(n)?;
    let deriv = cursor.alloc_slice::<T>(n)?;
    let g_buf = cursor.alloc_slice::<T>(n)?;
    let q_buf = cursor.alloc_slice::<T>(n)?;
    let r_buf = cursor.alloc_slice::<T>(n)?;
    let mut gcd_ws = cursor.into_arena();

    monic.copy_from_slice(coeffs);
    let nm = poly_make_monic(monic, n, T::ZERO)?;
    let nd = poly_derivative_into(&monic[..nm], deriv, T::ZERO)?;
    let ng = poly_gcd_into(&monic[..nm], &deriv[..nd], g_buf, tol, &mut gcd_ws)?;
    let mut len0 = if ng > 1 {
        let (nq, _) = poly_div_rem_into(&monic[..nm], &g_buf[..ng], q_buf, r_buf, tol)?;
        table[..nq].copy_from_slice(&q_buf[..nq]);
        nq
    } else {
        table[..nm].copy_from_slice(&monic[..nm]);
        nm
    };
    len0 = poly_make_monic(table, len0, T::ZERO)?;
    offsets[0] = 0;
    lengths[0] = len0;
    if len0 <= 1 {
        return Ok(1);
    }

    let off1 = len0;
    let (p0_slice, rest_table) = table.split_at_mut(off1);
    let len1 = poly_derivative_into(&p0_slice[..len0], &mut rest_table[..len0], T::ZERO)?;
    offsets[1] = off1;
    lengths[1] = len1;
    let mut k = 2usize;
    let mut write_pos = off1 + len1;

    while lengths[k - 1] > 1 {
        let prev2 = &table[offsets[k - 2]..offsets[k - 2] + lengths[k - 2]];
        let prev1 = &table[offsets[k - 1]..offsets[k - 1] + lengths[k - 1]];
        let (_, nr) = poly_div_rem_into(prev2, prev1, q_buf, r_buf, tol)?;
        let norm = poly_max_norm(&r_buf[..nr]);
        if norm <= tol {
            break;
        }
        let inv = T::ONE / norm;
        for i in 0..nr {
            table[write_pos + i] = -r_buf[i] * inv;
        }
        let scaled_tol = tol * inv;
        let clean = poly_effective_len(&table[write_pos..write_pos + nr], scaled_tol);
        if clean == 0 {
            break;
        }
        offsets[k] = write_pos;
        lengths[k] = clean;
        write_pos += clean;
        k += 1;
    }
    Ok(k)
}

fn sign_variations_at<T: RealField>(
    table: &[T],
    offsets: &[usize],
    lengths: &[usize],
    chain_len: usize,
    x: T,
) -> usize {
    let mut prev_sign = 0i8;
    let mut changes = 0usize;
    for i in 0..chain_len {
        let p = &table[offsets[i]..offsets[i] + lengths[i]];
        let v = poly_eval_horner(p, x);
        let s = if v > T::ZERO {
            1i8
        } else if v < T::ZERO {
            -1i8
        } else {
            0i8
        };
        if s != 0 {
            if prev_sign != 0 && s != prev_sign {
                changes += 1;
            }
            prev_sign = s;
        }
    }
    changes
}

fn cauchy_root_bound<T: RealField>(monic_coeffs: &[T]) -> T {
    let n = monic_coeffs.len();
    if n <= 1 {
        return T::ONE;
    }
    let lead = monic_coeffs[n - 1].abs().max(T::MIN_POSITIVE);
    let mut max_ratio = T::ZERO;
    for &c in &monic_coeffs[..n - 1] {
        max_ratio = max_ratio.max(c.abs() / lead);
    }
    T::ONE + max_ratio
}

fn sort_intervals<T: RealField>(slice: &mut [RootInterval<T>]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1].low > key.low {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}
