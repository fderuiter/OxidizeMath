// [cite:engine_pde]
//! `#![no_std]` zero-allocation 1D unitary complex Cayley Crank-Nicolson tridiagonal kernels.
//!
//! Solves $(I + i\alpha \hat{H})\psi^{n+1} = (I - i\alpha \hat{H})\psi^n$ for a real symmetric
//! tridiagonal operator $\hat{H}$ with main diagonal $d_j$ and off-diagonal $e_j$.

use math_scalars::Complex;

#[inline]
fn is_complex_finite(z: Complex<f64>) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// Pre-factors the complex Cayley Crank-Nicolson operator $(I + i\alpha \hat{H})$ and RHS bands
/// $(I - i\alpha \hat{H})$ in $O(N)$ time with zero heap allocations.
///
/// Returns `false` if slice lengths are inconsistent, any input is non-finite, or a pivot degenerates.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn factor_cayley_tridiagonal_1d(
    diag: &[f64],
    off: &[f64],
    alpha: f64,
    lhs_off: &mut [Complex<f64>],
    lhs_main: &mut [Complex<f64>],
    rhs_off: &mut [Complex<f64>],
    rhs_main: &mut [Complex<f64>],
    c_prime: &mut [Complex<f64>],
    inv_denom: &mut [Complex<f64>],
) -> bool {
    let n = diag.len();
    if n == 0 {
        return true;
    }
    let n_off = n - 1;
    if off.len() != n_off
        || lhs_off.len() != n_off
        || lhs_main.len() != n
        || rhs_off.len() != n_off
        || rhs_main.len() != n
        || c_prime.len() != n_off
        || inv_denom.len() != n
        || !alpha.is_finite()
    {
        return false;
    }
    for i in 0..n {
        if !diag[i].is_finite() {
            return false;
        }
        lhs_main[i] = Complex::new(1.0, alpha * diag[i]);
        rhs_main[i] = Complex::new(1.0, -alpha * diag[i]);
    }
    for i in 0..n_off {
        if !off[i].is_finite() {
            return false;
        }
        lhs_off[i] = Complex::new(0.0, alpha * off[i]);
        rhs_off[i] = Complex::new(0.0, -alpha * off[i]);
    }
    thomas_factor_complex(lhs_off, lhs_main, c_prime, inv_denom)
}

#[verified_engine::verified]
fn thomas_factor_complex(
    off: &[Complex<f64>],
    main: &[Complex<f64>],
    c_prime: &mut [Complex<f64>],
    inv_denom: &mut [Complex<f64>],
) -> bool {
    let n = main.len();
    let one = Complex::new(1.0, 0.0);
    if !is_complex_finite(main[0]) || main[0].norm_sqr() == 0.0 {
        return false;
    }
    inv_denom[0] = one / main[0];
    if !is_complex_finite(inv_denom[0]) {
        return false;
    }
    if n == 1 {
        return true;
    }
    c_prime[0] = off[0] * inv_denom[0];
    if !is_complex_finite(c_prime[0]) {
        return false;
    }
    for i in 1..n {
        let denom = main[i] - off[i - 1] * c_prime[i - 1];
        if !is_complex_finite(denom) || denom.norm_sqr() == 0.0 {
            return false;
        }
        inv_denom[i] = one / denom;
        if !is_complex_finite(inv_denom[i]) {
            return false;
        }
        if i + 1 < n {
            c_prime[i] = off[i] * inv_denom[i];
            if !is_complex_finite(c_prime[i]) {
                return false;
            }
        }
    }
    true
}

/// Applies one unitary 1D Cayley Crank-Nicolson step $\psi^{n+1} = (I + i\alpha \hat{H})^{-1}(I - i\alpha \hat{H})\psi^n$
/// in place using factors precomputed by [`factor_cayley_tridiagonal_1d`].
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn sweep_cayley_tridiagonal_1d(
    lhs_off: &[Complex<f64>],
    rhs_off: &[Complex<f64>],
    rhs_main: &[Complex<f64>],
    c_prime: &[Complex<f64>],
    inv_denom: &[Complex<f64>],
    rhs_vec: &mut [Complex<f64>],
    psi: &mut [Complex<f64>],
) -> bool {
    let n = psi.len();
    if n == 0 {
        return true;
    }
    let n_off = n - 1;
    if lhs_off.len() != n_off
        || rhs_off.len() != n_off
        || rhs_main.len() != n
        || c_prime.len() != n_off
        || inv_denom.len() != n
        || rhs_vec.len() != n
    {
        return false;
    }
    if n == 1 {
        let next = (rhs_main[0] * psi[0]) * inv_denom[0];
        if !is_complex_finite(next) {
            return false;
        }
        psi[0] = next;
        return true;
    }
    // Forward RHS matrix-vector product: rhs_vec = (I - i alpha H) * psi
    rhs_vec[0] = rhs_main[0] * psi[0] + rhs_off[0] * psi[1];
    for i in 1..n_off {
        rhs_vec[i] = rhs_off[i - 1] * psi[i - 1] + rhs_main[i] * psi[i] + rhs_off[i] * psi[i + 1];
    }
    rhs_vec[n - 1] = rhs_off[n - 2] * psi[n - 2] + rhs_main[n - 1] * psi[n - 1];

    // Forward Thomas elimination in place on rhs_vec
    rhs_vec[0] *= inv_denom[0];
    if !is_complex_finite(rhs_vec[0]) {
        return false;
    }
    for i in 1..n {
        rhs_vec[i] = (rhs_vec[i] - lhs_off[i - 1] * rhs_vec[i - 1]) * inv_denom[i];
        if !is_complex_finite(rhs_vec[i]) {
            return false;
        }
    }
    // Back substitution directly into psi
    psi[n - 1] = rhs_vec[n - 1];
    for i in (0..n_off).rev() {
        psi[i] = rhs_vec[i] - c_prime[i] * psi[i + 1];
        if !is_complex_finite(psi[i]) {
            return false;
        }
    }
    true
}
