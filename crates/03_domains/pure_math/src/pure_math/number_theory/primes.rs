//! # Prime Numbers
//!
//! Deterministic 64-bit primality testing via the 7-base Sinclair Miller-Rabin witness set
//! over `u128` modular arithmetic, and bounded Sieve of Eratosthenes prime generation.

use crate::error::NumberTheoryError;

/// Maximum upper bound accepted by [`try_primes_up_to`] and [`primes_up_to`] to prevent
/// arithmetic wraparound, `wasm32` `usize` truncation, and unbounded sieve allocations.
pub const MAX_SIEVE_LIMIT: u64 = 100_000_000;

/// Small prime wheel checked before Miller-Rabin modular exponentiation.
const SMALL_PRIMES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

/// Jim Sinclair's 7 deterministic Miller-Rabin bases exact for all `n < 2^64`.
const SINCLAIR_BASES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1795265022];

/// Fallibly generates all primes `<= limit` via the Sieve of Eratosthenes.
///
/// # Errors
///
/// Returns [`NumberTheoryError::SieveLimitExceeded`] if `limit > MAX_SIEVE_LIMIT` or
/// [`NumberTheoryError::ConversionError`] if index conversion to `usize` fails.
#[verified_engine::verified]
pub fn try_primes_up_to(limit: u64) -> Result<Vec<u64>, NumberTheoryError> {
    if limit > MAX_SIEVE_LIMIT {
        return Err(NumberTheoryError::SieveLimitExceeded {
            limit,
            max: MAX_SIEVE_LIMIT,
        });
    }
    if limit < 2 {
        return Ok(Vec::new());
    }
    let len = limit
        .checked_add(1)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(NumberTheoryError::ConversionError)?;
    let limit_usize = usize::try_from(limit).map_err(|_| NumberTheoryError::ConversionError)?;
    let sqrt_limit =
        usize::try_from(limit.isqrt()).map_err(|_| NumberTheoryError::ConversionError)?;

    let mut sieve = vec![true; len];
    sieve[0] = false;
    sieve[1] = false;

    for i in 2..=sqrt_limit {
        if sieve[i] {
            for multiple in (i * i..=limit_usize).step_by(i) {
                sieve[multiple] = false;
            }
        }
    }

    Ok(sieve
        .iter()
        .enumerate()
        .filter_map(|(num, &flag)| if flag { Some(num as u64) } else { None })
        .collect())
}

/// Generates prime numbers up to `limit` using the Sieve of Eratosthenes.
///
/// # Panics
///
/// Panics if `limit > MAX_SIEVE_LIMIT`. Prefer [`try_primes_up_to`] for untrusted bounds.
#[verified_engine::verified]
pub fn primes_up_to(limit: u64) -> Vec<u64> {
    try_primes_up_to(limit).expect("primes_up_to limit exceeds MAX_SIEVE_LIMIT")
}

#[inline]
#[verified_engine::verified]
const fn mod_mul_u64(a: u64, b: u64, m: u64) -> u64 {
    (((a as u128) * (b as u128)) % (m as u128)) as u64
}

#[verified_engine::verified]
const fn mod_pow_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1_u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mod_mul_u64(acc, base, m);
        }
        base = mod_mul_u64(base, base, m);
        exp >>= 1;
    }
    acc
}

#[verified_engine::verified]
const fn passes_miller_rabin_base(n: u64, base: u64, d: u64, r: u32) -> bool {
    let a = base % n;
    if a == 0 {
        return true;
    }
    let mut x = mod_pow_u64(a, d, n);
    if x == 1 || x == n - 1 {
        return true;
    }
    let mut step = 1_u32;
    while step < r {
        x = mod_mul_u64(x, x, n);
        if x == n - 1 {
            return true;
        }
        if x == 1 {
            return false;
        }
        step += 1;
    }
    false
}

/// Exact zero-allocation deterministic primality test across all `u64` integers (`0..=u64::MAX`)
/// using small-prime filtering and Sinclair's 7-base Miller-Rabin test over `u128`.
#[must_use]
#[verified_engine::verified]
pub const fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    let mut idx = 0;
    while idx < SMALL_PRIMES.len() {
        let p = SMALL_PRIMES[idx];
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
        idx += 1;
    }
    if n < 41 * 41 {
        return true;
    }

    let mut d = n - 1;
    let r = d.trailing_zeros();
    d >>= r;

    let mut b_idx = 0;
    while b_idx < SINCLAIR_BASES.len() {
        if !passes_miller_rabin_base(n, SINCLAIR_BASES[b_idx], d, r) {
            return false;
        }
        b_idx += 1;
    }
    true
}
