//! Stack-only 64-bit Brent-Pollard $\rho$ factorization and `u128`-widened divisor sums.

use crate::pure_math::number_theory::primes::is_prime;

/// Maximum number of distinct prime factors any `u64` can possess ($2 \cdot 3 \cdots 47 < 2^{64} < 2 \cdots 53$, so $\le 15$).
pub(crate) const MAX_DISTINCT_U64_FACTORS: usize = 16;

/// Small odd primes stripped via fast trial division prior to Brent-Pollard $\rho$.
const SMALL_ODD_PRIMES: [u64; 15] = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53];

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
fn brent_attempt(n: u64, c: u64, y0: u64) -> u64 {
    const BATCH: u64 = 128;
    let mut y = y0 % n;
    let mut r = 1_u64;
    let mut q = 1_u64;
    let mut g = 1_u64;
    let mut x = 0_u64;
    let mut ys = 0_u64;

    while g == 1 {
        x = y;
        for _ in 0..r {
            y = pollard_step(y, c, n);
        }
        let mut k = 0_u64;
        while k < r && g == 1 {
            ys = y;
            let bound = BATCH.min(r - k);
            for _ in 0..bound {
                y = pollard_step(y, c, n);
                let diff = x.abs_diff(y);
                q = (((q as u128) * (diff as u128)) % (n as u128)) as u64;
            }
            g = gcd_u64(q, n);
            k += BATCH;
        }
        r = r.saturating_mul(2);
    }

    if g == n {
        for _ in 0..BATCH {
            ys = pollard_step(ys, c, n);
            g = gcd_u64(x.abs_diff(ys), n);
            if g > 1 {
                break;
            }
        }
    }
    g
}

/// Finds a non-trivial divisor of composite `n > 1` using Brent's cycle-finding variant
/// of Pollard's $\rho$ over `u128`, incrementing polynomial constant `c` on trivial cycles.
#[verified_engine::verified]
pub(crate) fn brent_pollard_rho(n: u64) -> u64 {
    if n <= 1 || is_prime(n) {
        return n;
    }
    if n.is_multiple_of(2) {
        return 2;
    }
    let mut c = 1_u64;
    let mut y0 = 2_u64;
    loop {
        let d = brent_attempt(n, c, y0);
        if d > 1 && d < n {
            return d;
        }
        c = c.wrapping_add(1);
        if c == 0 || c >= n {
            c = 1;
        }
        y0 = y0.wrapping_add(1);
        if y0 >= n {
            y0 = 1;
        }
    }
}

#[verified_engine::verified]
fn strip_small_primes(
    mut n: u64,
    pairs: &mut [(u64, u32); MAX_DISTINCT_U64_FACTORS],
) -> (u64, usize) {
    let mut len = 0_usize;
    let twos = n.trailing_zeros();
    if twos > 0 {
        pairs[len] = (2, twos);
        len += 1;
        n >>= twos;
    }
    for p in SMALL_ODD_PRIMES {
        if n < p * p {
            break;
        }
        if n.is_multiple_of(p) {
            let mut count = 0_u32;
            while n.is_multiple_of(p) {
                count += 1;
                n /= p;
            }
            pairs[len] = (p, count);
            len += 1;
        }
    }
    (n, len)
}

#[verified_engine::verified]
fn append_sorted_raw_primes(
    raw: &mut [u64; 64],
    raw_len: usize,
    pairs: &mut [(u64, u32); MAX_DISTINCT_U64_FACTORS],
    mut pair_len: usize,
) -> usize {
    for i in 1..raw_len {
        let key = raw[i];
        let mut j = i;
        while j > 0 && raw[j - 1] > key {
            raw[j] = raw[j - 1];
            j -= 1;
        }
        raw[j] = key;
    }
    let mut idx = 0_usize;
    while idx < raw_len {
        let p = raw[idx];
        let mut exp = 1_u32;
        while idx + 1 < raw_len && raw[idx + 1] == p {
            exp += 1;
            idx += 1;
        }
        pairs[pair_len] = (p, exp);
        pair_len += 1;
        idx += 1;
    }
    pair_len
}

/// Factors any `u64` into sorted `(prime, exponent)` pairs entirely on the stack with zero heap allocations.
#[verified_engine::verified]
pub(crate) fn factorize_u64_stack(n: u64) -> ([(u64, u32); MAX_DISTINCT_U64_FACTORS], usize) {
    let mut pairs = [(0_u64, 0_u32); MAX_DISTINCT_U64_FACTORS];
    if n < 2 {
        return (pairs, 0);
    }
    let (rem, pair_len) = strip_small_primes(n, &mut pairs);
    if rem <= 1 {
        return (pairs, pair_len);
    }
    if rem < 59 * 59 || is_prime(rem) {
        pairs[pair_len] = (rem, 1);
        return (pairs, pair_len + 1);
    }

    let mut work = [0_u64; 64];
    work[0] = rem;
    let mut work_len = 1_usize;
    let mut raw = [0_u64; 64];
    let mut raw_len = 0_usize;

    while work_len > 0 {
        work_len -= 1;
        let cur = work[work_len];
        if cur <= 1 {
            continue;
        }
        if is_prime(cur) {
            raw[raw_len] = cur;
            raw_len += 1;
        } else {
            let d = brent_pollard_rho(cur);
            work[work_len] = d;
            work[work_len + 1] = cur / d;
            work_len += 2;
        }
    }

    let total_len = append_sorted_raw_primes(&mut raw, raw_len, &mut pairs, pair_len);
    (pairs, total_len)
}

/// Computes $\sigma(n) = \sum_{d \mid n} d$ via multiplicative prime-power sums in `u128`,
/// saturating to `u64::MAX` on abundant 64-bit inputs.
#[verified_engine::verified]
pub(crate) fn sigma_u64(n: u64) -> u64 {
    if n <= 1 {
        return n;
    }
    let (pairs, len) = factorize_u64_stack(n);
    let mut total = 1_u128;
    for &(p, exp) in pairs.iter().take(len) {
        let p_u128 = u128::from(p);
        let mut term = 1_u128;
        for _ in 0..exp {
            term = term * p_u128 + 1;
        }
        total = total.saturating_mul(term);
    }
    u64::try_from(total).unwrap_or(u64::MAX)
}
