//! # Prime Numbers & 64-Bit Factorization Kernels
//!
//! Provides guarded Sieve of Eratosthenes prime generation, deterministic 64-bit
//! `const fn` Miller-Rabin primality testing (Sinclair's 7-witness base set over `u128`),
//! and zero-allocation iterative Brent-Pollard rho factorization across `0..=u64::MAX`.

use crate::error::NumberTheoryError;

/// Maximum upper bound accepted by the dense [`primes_up_to`] Eratosthenes sieve (`16,777,216`).
pub const MAX_SIEVE_LIMIT: u64 = 16_777_216;

/// Jim Sinclair's 7 deterministic Miller-Rabin bases valid for all 64-bit unsigned integers (`< 2^64`).
const SINCLAIR_BASES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1_795_265_022];

/// Small odd primes stripped before entering Brent-Pollard rho splitting.
const SMALL_ODD_PRIMES: [u64; 15] = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];

#[inline]
#[verified_engine::verified]
pub(crate) const fn mod_mul_u64(a: u64, b: u64, m: u64) -> u64 {
    (((a as u128) * (b as u128)) % (m as u128)) as u64
}

#[inline]
#[verified_engine::verified]
pub(crate) const fn mod_pow_u64(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    if modulus == 1 {
        return 0;
    }
    let mut acc = 1_u64;
    base %= modulus;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mod_mul_u64(acc, base, modulus);
        }
        base = mod_mul_u64(base, base, modulus);
        exp >>= 1;
    }
    acc
}

#[inline]
#[verified_engine::verified]
const fn miller_rabin_witness(a: u64, d: u64, s: u32, n: u64) -> bool {
    let a_mod = a % n;
    if a_mod == 0 {
        return true;
    }
    let mut x = mod_pow_u64(a_mod, d, n);
    if x == 1 || x == n - 1 {
        return true;
    }
    let mut r = 1_u32;
    while r < s {
        x = mod_mul_u64(x, x, n);
        if x == n - 1 {
            return true;
        }
        r += 1;
    }
    false
}

/// Deterministic 64-bit primality test across all `0..=u64::MAX` using Jim Sinclair's
/// 7-base Miller-Rabin witness set over `u128` modular arithmetic (`0` heap allocations).
#[must_use]
#[verified_engine::verified]
pub const fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 || n == 5 || n == 7 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) || n.is_multiple_of(5) || n.is_multiple_of(7) {
        return false;
    }
    let s = (n - 1).trailing_zeros();
    let d = (n - 1) >> s;
    let mut idx = 0_usize;
    while idx < SINCLAIR_BASES.len() {
        if !miller_rabin_witness(SINCLAIR_BASES[idx], d, s, n) {
            return false;
        }
        idx += 1;
    }
    true
}

/// Generates prime numbers up to `limit` (`<= MAX_SIEVE_LIMIT`) using the Sieve of Eratosthenes.
///
/// # Errors
///
/// Returns [`NumberTheoryError::ConversionError`] when `limit > MAX_SIEVE_LIMIT` or `limit + 1`
/// overflows `usize`.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn try_primes_up_to(limit: u64) -> Result<Vec<u64>, NumberTheoryError> {
    if limit < 2 {
        return Ok(Vec::new());
    }
    if limit > MAX_SIEVE_LIMIT {
        return Err(NumberTheoryError::ConversionError);
    }
    let len = limit
        .checked_add(1)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(NumberTheoryError::ConversionError)?;
    let limit_usize = len - 1;
    let mut sieve = vec![true; len];
    sieve[0] = false;
    sieve[1] = false;

    let sqrt_limit = limit.isqrt() as usize;
    for i in 2..=sqrt_limit {
        if sieve[i] {
            let mut multiple = i * i;
            while multiple <= limit_usize {
                sieve[multiple] = false;
                match multiple.checked_add(i) {
                    Some(next) => multiple = next,
                    None => break,
                }
            }
        }
    }

    Ok(sieve
        .iter()
        .enumerate()
        .filter_map(|(num, &is_p)| if is_p { Some(num as u64) } else { None })
        .collect())
}

/// Generates prime numbers up to `limit` using the Sieve of Eratosthenes.
///
/// # Panics
///
/// Panics if `limit > MAX_SIEVE_LIMIT` (`16,777,216`). Prefer [`try_primes_up_to`] for untrusted bounds.
#[verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn primes_up_to(limit: u64) -> Vec<u64> {
    try_primes_up_to(limit).expect("primes_up_to limit exceeds MAX_SIEVE_LIMIT")
}

#[inline]
#[verified_engine::verified]
const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline]
#[verified_engine::verified]
const fn pollard_step(x: u64, c: u64, n: u64) -> u64 {
    (((x as u128) * (x as u128) + (c as u128)) % (n as u128)) as u64
}

#[verified_engine::verified]
fn brent_attempt(n: u64, c: u64) -> u64 {
    let batch_cap = 128_u64;
    let mut y = 2_u64 % n;
    let mut r = 1_u64;
    let mut q = 1_u64;
    let mut g = 1_u64;
    let mut ys = 0_u64;
    let mut x = 0_u64;

    while g == 1 {
        x = y;
        for _ in 0..r {
            y = pollard_step(y, c, n);
        }
        let mut k = 0_u64;
        while k < r && g == 1 {
            ys = y;
            let span = batch_cap.min(r - k);
            for _ in 0..span {
                y = pollard_step(y, c, n);
                q = mod_mul_u64(q, x.abs_diff(y), n);
            }
            g = gcd_u64(q, n);
            k += span;
        }
        r = r.saturating_mul(2);
    }

    if g == n {
        loop {
            ys = pollard_step(ys, c, n);
            g = gcd_u64(x.abs_diff(ys), n);
            if g > 1 {
                break;
            }
        }
    }
    g
}

#[verified_engine::verified]
fn brent_pollard_factor(n: u64) -> u64 {
    if n.is_multiple_of(2) {
        return 2;
    }
    let root = n.isqrt();
    if root * root == n {
        return root;
    }
    let mut c = 1_u64;
    while c < n {
        if c != n - 2 {
            let d = brent_attempt(n, c);
            if d > 1 && d < n {
                return d;
            }
        }
        c += 1;
    }
    let mut d = 3_u64;
    while d <= root {
        if n.is_multiple_of(d) {
            return d;
        }
        d += 2;
    }
    n
}

#[verified_engine::verified]
fn encode_sorted_prime_runs(raw: &[u64], out: &mut [(u64, u32); 64]) -> usize {
    if raw.is_empty() {
        return 0;
    }
    let mut out_len = 0_usize;
    let mut cur = raw[0];
    let mut count = 1_u32;
    for &p in &raw[1..] {
        if p == cur {
            count += 1;
        } else {
            out[out_len] = (cur, count);
            out_len += 1;
            cur = p;
            count = 1;
        }
    }
    out[out_len] = (cur, count);
    out_len + 1
}

/// Factors `n` into sorted `(prime, multiplicity)` pairs in `out` with zero heap allocations,
/// returning the number of distinct prime factors (`0` when `n < 2`).
#[verified_engine::verified]
pub(crate) fn factor_u64_into(mut n: u64, out: &mut [(u64, u32); 64]) -> usize {
    if n < 2 {
        return 0;
    }
    let mut raw = [0_u64; 64];
    let mut raw_len = 0_usize;

    let twos = n.trailing_zeros() as usize;
    for _ in 0..twos {
        raw[raw_len] = 2;
        raw_len += 1;
    }
    n >>= twos;

    for p in SMALL_ODD_PRIMES {
        while n.is_multiple_of(p) {
            raw[raw_len] = p;
            raw_len += 1;
            n /= p;
        }
    }

    let mut stack = [0_u64; 64];
    let mut sp = 0_usize;
    if n > 1 {
        stack[0] = n;
        sp = 1;
    }
    while sp > 0 {
        sp -= 1;
        let curr = stack[sp];
        if curr <= 1 {
            continue;
        }
        if is_prime(curr) {
            raw[raw_len] = curr;
            raw_len += 1;
        } else {
            let d = brent_pollard_factor(curr);
            stack[sp] = d;
            stack[sp + 1] = curr / d;
            sp += 2;
        }
    }

    raw[..raw_len].sort_unstable();
    encode_sorted_prime_runs(&raw[..raw_len], out)
}
