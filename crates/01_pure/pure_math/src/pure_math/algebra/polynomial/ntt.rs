//! Slice-backed Number Theoretic Transform (NTT) and cyclotomic ring reduction.
//!
//! Executes iterative Cooley-Tukey forward NTT, Gentleman-Sande inverse NTT, and
//! negacyclic polynomial multiplication in $\mathbb{Z}_q\[X\]/(X^n + 1)$ over caller-supplied
//! slices with zero dynamic heap allocations.

use crate::error::NumberTheoryError;
use crate::pure_math::algebra::fields::{ct_mod_inv_u64, ct_mod_pow_u64};
use crate::pure_math::number_theory::primes::is_prime;

/// Maximum NTT length supported by bounded iterative butterflies.
pub const MAX_NTT_LEN: usize = 1 << 16;

/// Bit-reverses `x` across the lowest `bits` positions.
#[inline]
#[must_use]
#[verified_engine::verified]
const fn bit_reverse(mut x: usize, bits: u32) -> usize {
    let mut rev = 0_usize;
    let mut i = 0_u32;
    while i < bits {
        rev = (rev << 1) | (x & 1);
        x >>= 1;
        i += 1;
    }
    rev
}

/// Validates power-of-two NTT length `n`, prime modulus `q`, and primitive `n`-th root `omega`.
#[verified_engine::verified]
fn validate_ntt_params(n: usize, q: u64, omega: u64) -> Result<u32, NumberTheoryError> {
    if n == 0 || !n.is_power_of_two() || n > MAX_NTT_LEN {
        return Err(NumberTheoryError::ModuloError);
    }
    if q <= 2 || !is_prime(q) {
        return Err(NumberTheoryError::InvalidPrimeModulus {
            modulus: i64::try_from(q).unwrap_or(i64::MAX),
        });
    }
    if !(q - 1).is_multiple_of(n as u64) {
        return Err(NumberTheoryError::ModuloError);
    }
    if ct_mod_pow_u64(omega % q, n as u64, q) != 1 {
        return Err(NumberTheoryError::ModuloError);
    }
    if n >= 2 && ct_mod_pow_u64(omega % q, (n / 2) as u64, q) == 1 {
        return Err(NumberTheoryError::ModuloError);
    }
    let log2_n = n.trailing_zeros();
    assert!(1_usize << log2_n == n, "n must equal 2^log2_n");
    assert!(q > 2, "NTT modulus must be an odd prime");
    Ok(log2_n)
}

/// Applies bit-reversal permutation in place on `coeffs`.
#[verified_engine::verified]
fn bit_reverse_permute(coeffs: &mut [u64], log2_n: u32) {
    let n = coeffs.len();
    assert!(n == (1_usize << log2_n), "slice length must match 2^log2_n");
    for i in 0..n {
        let j = bit_reverse(i, log2_n);
        if i < j {
            coeffs.swap(i, j);
        }
    }
    assert!(coeffs.len() == n, "permutation preserves slice length");
}

/// Performs iterative Cooley-Tukey radix-2 forward NTT in place over $\mathbb{F}_q$.
///
/// Requires `coeffs.len() == n` to be a power of two (`<= MAX_NTT_LEN`), `q` prime with
/// `n | (q - 1)`, and `omega` a primitive `n`-th root of unity modulo `q`.
///
/// # Errors
/// Returns [`NumberTheoryError`] if `coeffs.len()`, `q`, or `omega` is invalid.
#[verified_engine::verified]
pub fn ntt_forward_in_place(
    coeffs: &mut [u64],
    q: u64,
    omega: u64,
) -> Result<(), NumberTheoryError> {
    let n = coeffs.len();
    let log2_n = validate_ntt_params(n, q, omega)?;
    let q128 = u128::from(q);
    for c in coeffs.iter_mut() {
        *c %= q;
    }
    bit_reverse_permute(coeffs, log2_n);

    let mut len = 2_usize;
    while len <= n {
        let half = len / 2;
        let step_root = ct_mod_pow_u64(omega % q, (n / len) as u64, q);
        let mut start = 0_usize;
        while start < n {
            let mut w = 1_u64;
            for j in 0..half {
                let u = u128::from(coeffs[start + j]);
                let v = (u128::from(coeffs[start + j + half]) * u128::from(w)) % q128;
                let sum = u + v;
                coeffs[start + j] = if sum >= q128 { sum - q128 } else { sum } as u64;
                coeffs[start + j + half] = if u >= v { u - v } else { u + q128 - v } as u64;
                w = ((u128::from(w) * u128::from(step_root)) % q128) as u64;
            }
            start += len;
        }
        len <<= 1;
    }
    assert!(len == n * 2, "NTT must complete all log2(n) stages");
    assert!(coeffs.len() == n, "output slice length unchanged");
    Ok(())
}

/// Performs iterative inverse NTT in place over $\mathbb{F}_q$ using $\omega^{-1}$ and $n^{-1}$.
///
/// # Errors
/// Returns [`NumberTheoryError`] if `coeffs.len()`, `q`, or `omega` is invalid.
#[verified_engine::verified]
pub fn ntt_inverse_in_place(
    coeffs: &mut [u64],
    q: u64,
    omega: u64,
) -> Result<(), NumberTheoryError> {
    let n = coeffs.len();
    let _ = validate_ntt_params(n, q, omega)?;
    let omega_inv = ct_mod_inv_u64(omega % q, q)?;
    let n_inv = ct_mod_inv_u64(n as u64, q)?;
    ntt_forward_in_place(coeffs, q, omega_inv)?;
    let q128 = u128::from(q);
    let n_inv128 = u128::from(n_inv);
    for c in coeffs.iter_mut() {
        *c = ((u128::from(*c) * n_inv128) % q128) as u64;
    }
    assert!(
        (u128::from(n as u64) * n_inv128) % q128 == 1,
        "n * n^-1 must equal 1 mod q"
    );
    assert!(coeffs.len() == n, "inverse NTT preserves slice length");
    Ok(())
}

/// Reduces a polynomial `poly` modulo the cyclotomic polynomial $X^n + 1$ over $\mathbb{F}_q$
/// into `out` (`out.len() == n`) without heap allocation.
///
/// # Errors
/// Returns [`NumberTheoryError`] if `out` is empty or `q < 2`.
#[verified_engine::verified]
pub fn cyclotomic_reduce_in_place(
    poly: &[u64],
    q: u64,
    out: &mut [u64],
) -> Result<(), NumberTheoryError> {
    let n = out.len();
    if n == 0 || q < 2 {
        return Err(NumberTheoryError::ModuloError);
    }
    out.fill(0);
    let q128 = u128::from(q);
    for (idx, &coeff) in poly.iter().enumerate() {
        let slot = idx % n;
        let flip = (idx / n) & 1 == 1;
        let c = u128::from(coeff % q);
        let cur = u128::from(out[slot]);
        out[slot] = if flip {
            if cur >= c { cur - c } else { cur + q128 - c }
        } else {
            let s = cur + c;
            if s >= q128 { s - q128 } else { s }
        } as u64;
    }
    assert!(out.len() == n, "output length must match degree n");
    assert!(out.iter().all(|&v| v < q), "reduced residues must be < q");
    Ok(())
}

/// Multiplies `a` and `b` in the negacyclic ring $\mathbb{F}_q\[X\]/(X^n + 1)$ using NTT
/// with primitive $2n$-th root of unity `psi` ($\psi^n \equiv -1 \pmod q$).
///
/// Writes the result into `out`, using caller-supplied `scratch_a` and `scratch_b` (each length `n`).
///
/// # Errors
/// Returns [`NumberTheoryError`] on mismatched lengths, non-prime `q`, or invalid `psi`.
#[verified_engine::verified]
pub fn ntt_mul_negacyclic_in_place(
    a: &[u64],
    b: &[u64],
    q: u64,
    psi: u64,
    scratch_a: &mut [u64],
    scratch_b: &mut [u64],
    out: &mut [u64],
) -> Result<(), NumberTheoryError> {
    let n = out.len();
    if a.len() != n || b.len() != n || scratch_a.len() != n || scratch_b.len() != n {
        return Err(NumberTheoryError::ModuloError);
    }
    if n == 0 || !n.is_power_of_two() || n > MAX_NTT_LEN {
        return Err(NumberTheoryError::ModuloError);
    }
    if q <= 2 {
        return Err(NumberTheoryError::InvalidPrimeModulus {
            modulus: i64::try_from(q).unwrap_or(i64::MAX),
        });
    }
    let omega = ((u128::from(psi % q) * u128::from(psi % q)) % u128::from(q)) as u64;
    let _ = validate_ntt_params(n, q, omega)?;
    if ct_mod_pow_u64(psi % q, n as u64, q) != q - 1 {
        return Err(NumberTheoryError::ModuloError);
    }
    let q128 = u128::from(q);
    let psi128 = u128::from(psi % q);
    let mut twist = 1_u128;
    for i in 0..n {
        scratch_a[i] = ((u128::from(a[i] % q) * twist) % q128) as u64;
        scratch_b[i] = ((u128::from(b[i] % q) * twist) % q128) as u64;
        twist = (twist * psi128) % q128;
    }
    ntt_forward_in_place(scratch_a, q, omega)?;
    ntt_forward_in_place(scratch_b, q, omega)?;
    for i in 0..n {
        out[i] = ((u128::from(scratch_a[i]) * u128::from(scratch_b[i])) % q128) as u64;
    }
    ntt_inverse_in_place(out, q, omega)?;
    let psi_inv = u128::from(ct_mod_inv_u64(psi % q, q)?);
    let mut untwist = 1_u128;
    for slot in out.iter_mut() {
        *slot = ((u128::from(*slot) * untwist) % q128) as u64;
        untwist = (untwist * psi_inv) % q128;
    }
    assert!(out.len() == n, "negacyclic product length must match n");
    assert!(out.iter().all(|&v| v < q), "product residues must be < q");
    Ok(())
}
