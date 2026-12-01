// [cite:pure_combinatorics]
//! Exact checked integer sequences: binomial, Catalan, Stirling (1st & 2nd kind), Bell, and derangements.

use crate::error::{CombResult, CombinatoricsError};

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Exact checked binomial coefficient $\binom{n}{k}$ in `u128`.
pub fn binomial(n: u64, k: u64) -> CombResult<u128> {
    if k > n {
        return Ok(0);
    }
    let k = k.min(n - k);
    let mut acc = 1u128;
    for i in 1..=k {
        let num = u128::from(n - k + i);
        let den = u128::from(i);
        let g = gcd_u128(num, den);
        let reduced_den = den / g;
        let reduced_num = num / g;
        acc = (acc / reduced_den)
            .checked_mul(reduced_num)
            .ok_or(CombinatoricsError::ArithmeticOverflow)?;
    }
    Ok(acc)
}

/// Exact checked Catalan number $C_n = \frac{1}{n + 1} \binom{2n}{n}$.
pub fn catalan(n: u64) -> CombResult<u128> {
    let two_n = n
        .checked_mul(2)
        .ok_or(CombinatoricsError::ArithmeticOverflow)?;
    let bin = binomial(two_n, n)?;
    Ok(bin / u128::from(n + 1))
}

/// Fills `row_out[0..=n]` with unsigned Stirling numbers of the first kind $\genfrac{[}{]}{0pt}{}{n}{k}$
/// satisfying $\genfrac{[}{]}{0pt}{}{n}{k} = (n - 1)\genfrac{[}{]}{0pt}{}{n - 1}{k} + \genfrac{[}{]}{0pt}{}{n - 1}{k - 1}$.
pub fn stirling_first_unsigned_row(n: usize, row_out: &mut [u128]) -> CombResult<()> {
    if row_out.len() <= n {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: n + 1,
            available: row_out.len(),
        });
    }
    row_out[..=n].fill(0);
    row_out[0] = 1;
    for i in 1..=n {
        let factor = (i - 1) as u128;
        for k in (1..=i).rev() {
            let scaled = factor
                .checked_mul(row_out[k])
                .ok_or(CombinatoricsError::ArithmeticOverflow)?;
            row_out[k] = scaled
                .checked_add(row_out[k - 1])
                .ok_or(CombinatoricsError::ArithmeticOverflow)?;
        }
        row_out[0] = if i == 0 { 1 } else { 0 };
    }
    Ok(())
}

/// Computes the unsigned Stirling number of the first kind $\genfrac{[}{]}{0pt}{}{n}{k}$ ($n \le 34$).
pub fn stirling_first_unsigned(n: usize, k: usize) -> CombResult<u128> {
    if k > n {
        return Ok(0);
    }
    if n > 64 {
        return Err(CombinatoricsError::ArithmeticOverflow);
    }
    let mut row = [0u128; 65];
    stirling_first_unsigned_row(n, &mut row)?;
    Ok(row[k])
}

/// Computes the signed Stirling number of the first kind $s(n, k) = (-1)^{n - k} \genfrac{[}{]}{0pt}{}{n}{k}$.
pub fn stirling_first_signed(n: usize, k: usize) -> CombResult<i128> {
    let mag = stirling_first_unsigned(n, k)?;
    let signed = i128::try_from(mag).map_err(|_| CombinatoricsError::ArithmeticOverflow)?;
    if (n - k) % 2 == 1 {
        signed
            .checked_neg()
            .ok_or(CombinatoricsError::ArithmeticOverflow)
    } else {
        Ok(signed)
    }
}

/// Fills `row_out[0..=n]` with Stirling numbers of the second kind $\genfrac{\{}{\}}{0pt}{}{n}{k}$
/// satisfying $\genfrac{\{}{\}}{0pt}{}{n}{k} = k \genfrac{\{}{\}}{0pt}{}{n - 1}{k} + \genfrac{\{}{\}}{0pt}{}{n - 1}{k - 1}$.
pub fn stirling_second_row(n: usize, row_out: &mut [u128]) -> CombResult<()> {
    if row_out.len() <= n {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: n + 1,
            available: row_out.len(),
        });
    }
    row_out[..=n].fill(0);
    row_out[0] = 1;
    for i in 1..=n {
        for k in (1..=i).rev() {
            let scaled = (k as u128)
                .checked_mul(row_out[k])
                .ok_or(CombinatoricsError::ArithmeticOverflow)?;
            row_out[k] = scaled
                .checked_add(row_out[k - 1])
                .ok_or(CombinatoricsError::ArithmeticOverflow)?;
        }
        row_out[0] = 0;
    }
    Ok(())
}

/// Computes the Stirling number of the second kind $\genfrac{\{}{\}}{0pt}{}{n}{k}$.
pub fn stirling_second(n: usize, k: usize) -> CombResult<u128> {
    if k > n {
        return Ok(0);
    }
    if n > 64 {
        return Err(CombinatoricsError::ArithmeticOverflow);
    }
    let mut row = [0u128; 65];
    stirling_second_row(n, &mut row)?;
    Ok(row[k])
}

/// Computes the $n$-th Bell number $B_n = \sum_{k=0}^n \genfrac{\{}{\}}{0pt}{}{n}{k}$.
pub fn bell_number(n: usize) -> CombResult<u128> {
    if n == 0 {
        return Ok(1);
    }
    if n > 64 {
        return Err(CombinatoricsError::ArithmeticOverflow);
    }
    let mut row = [0u128; 65];
    stirling_second_row(n, &mut row)?;
    let mut sum = 0u128;
    for &v in &row[..=n] {
        sum = sum
            .checked_add(v)
            .ok_or(CombinatoricsError::ArithmeticOverflow)?;
    }
    Ok(sum)
}

/// Computes the exact subfactorial (derangement count) $!n = n! \sum_{k=0}^n \frac{(-1)^k}{k!}$.
pub fn derangement(n: u64) -> CombResult<u128> {
    match n {
        0 => Ok(1),
        1 => Ok(0),
        _ => {
            let mut prev2 = 1u128;
            let mut prev1 = 0u128;
            for i in 2..=n {
                let sum = prev1
                    .checked_add(prev2)
                    .ok_or(CombinatoricsError::ArithmeticOverflow)?;
                let cur = u128::from(i - 1)
                    .checked_mul(sum)
                    .ok_or(CombinatoricsError::ArithmeticOverflow)?;
                prev2 = prev1;
                prev1 = cur;
            }
            Ok(prev1)
        }
    }
}
