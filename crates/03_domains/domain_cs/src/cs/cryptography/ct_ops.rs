// [cite:cs]
//! Private constant-time arithmetic and canonical decoding helpers for `domain_cs` cryptography.

/// ML-KEM prime modulus $q = 3329$.
const ML_KEM_Q_U32: u32 = 3329;
/// Barrett reduction multiplier $\lfloor 2^{32} / 3329 \rfloor = 1{,}290{,}167$.
const BARRETT_MU_3329: u64 = 1_290_167;
/// Exact Barrett division multiplier $\lceil 2^{36} / 3329 \rceil = 20{,}642{,}679$
/// (exact for all dividends $< 2^{25}$).
const BARRETT_DIV_MU_3329: u64 = 20_642_679;

/// Constant-time Barrett reduction $x \bmod 3329$ for any $x \in [0, 2^{32})$.
#[inline]
#[verified_engine::verified]
pub(super) fn ct_barrett_reduce_3329(x: u32) -> u16 {
    let q_hat = ((u64::from(x) * BARRETT_MU_3329) >> 32) as u32;
    let r = x.wrapping_sub(q_hat.wrapping_mul(ML_KEM_Q_U32));
    let diff = r.wrapping_sub(ML_KEM_Q_U32);
    let borrow_mask = (diff >> 31).wrapping_neg();
    let res = diff.wrapping_add(ML_KEM_Q_U32 & borrow_mask) as u16;
    debug_assert!(u32::from(res) < ML_KEM_Q_U32, "Barrett residue < 3329");
    res
}

/// Constant-time exact floor division $\lfloor \text{num} / 3329 \rfloor$ for $\text{num} < 2^{25}$.
#[inline]
#[verified_engine::verified]
pub(super) fn ct_div_3329(num: u64) -> u64 {
    debug_assert!(num < (1_u64 << 25), "Barrett division domain bound");
    let q = (num * BARRETT_DIV_MU_3329) >> 36;
    debug_assert!(q * u64::from(ML_KEM_Q_U32) <= num, "quotient lower bound");
    q
}

/// Branchless modular addition $(a + b) \bmod q$ for $a, b < q < 2^{15}$.
#[inline]
#[verified_engine::verified]
pub(super) fn ct_add_mod_u16(a: u16, b: u16, q: u16) -> u16 {
    let sum = u32::from(a) + u32::from(b);
    let q32 = u32::from(q);
    let diff = sum.wrapping_sub(q32);
    let mask = (diff >> 31).wrapping_neg();
    let res = diff.wrapping_add(q32 & mask) as u16;
    debug_assert!(res < q, "ct_add_mod_u16 reduced");
    res
}

/// Branchless modular subtraction $(a - b) \bmod q$ for $a, b < q < 2^{15}$.
#[inline]
#[verified_engine::verified]
pub(super) fn ct_sub_mod_u16(a: u16, b: u16, q: u16) -> u16 {
    let diff = u32::from(a).wrapping_sub(u32::from(b));
    let mask = (diff >> 31).wrapping_neg();
    let res = diff.wrapping_add(u32::from(q) & mask) as u16;
    debug_assert!(res < q, "ct_sub_mod_u16 reduced");
    res
}

/// Branchless modular addition $(a + b) \bmod q$ for $a, b < q < 2^{62}$.
#[inline]
#[verified_engine::verified]
pub(super) fn ct_add_mod_u64(a: u64, b: u64, q: u64) -> u64 {
    let sum = a.wrapping_add(b);
    let diff = sum.wrapping_sub(q);
    let mask = (diff >> 63).wrapping_neg();
    let res = diff.wrapping_add(q & mask);
    debug_assert!(res < q, "ct_add_mod_u64 reduced");
    res
}

/// Branchless modular subtraction $(a - b) \bmod q$ for $a, b < q < 2^{62}$.
#[inline]
#[verified_engine::verified]
pub(super) fn ct_sub_mod_u64(a: u64, b: u64, q: u64) -> u64 {
    let diff = a.wrapping_sub(b);
    let mask = (diff >> 63).wrapping_neg();
    let res = diff.wrapping_add(q & mask);
    debug_assert!(res < q, "ct_sub_mod_u64 reduced");
    res
}

/// Branchless centered infinity norm $\min(v, q - v)$ for $v < q < 2^{62}$.
#[inline]
#[verified_engine::verified]
pub(super) fn ct_centered_inf_norm_u64(val: u64, q: u64) -> i64 {
    let half = q >> 1;
    let diff = half.wrapping_sub(val);
    let mask = (diff >> 63).wrapping_neg();
    let norm = (val & !mask) | (q.wrapping_sub(val) & mask);
    debug_assert!(norm <= half, "centered infinity norm bounded by q/2");
    norm as i64
}

/// Branchless absolute value $|x|$ for bounded signed integers $|x| < 2^{62}$.
#[inline]
#[verified_engine::verified]
pub(super) fn ct_abs_i64(x: i64) -> i64 {
    let mask = x >> 63;
    let res = (x ^ mask).wrapping_sub(mask);
    debug_assert!(res >= 0, "absolute value non-negative");
    res
}

/// Branchless comparison returning `1` if $a \ge b$ and `0` otherwise for bounded $a, b$.
#[inline]
#[verified_engine::verified]
pub(super) fn ct_ge_i64(a: i64, b: i64) -> u64 {
    let diff = a.wrapping_sub(b);
    let ge = ((diff as u64) >> 63) ^ 1;
    debug_assert!(ge <= 1, "boolean comparison bit");
    ge
}

/// Decodes a canonical 32-bit little-endian integer strictly below `modulus`.
#[inline]
#[verified_engine::verified]
pub(super) fn decode_canonical_u32_le(bytes: &[u8], modulus: u64) -> Option<u64> {
    if bytes.len() < 4 {
        return None;
    }
    let word = u64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    debug_assert!(modulus > 0, "modulus must be positive");
    if word < modulus { Some(word) } else { None }
}

/// Decodes a pair of canonical 12-bit integers from 3 bytes, rejecting any value $\ge \text{modulus}$.
#[inline]
#[verified_engine::verified]
pub(super) fn decode_canonical_12bit_pair(
    b0: u8,
    b1: u8,
    b2: u8,
    modulus: u16,
) -> Option<(u16, u16)> {
    let c0 = u16::from(b0) | ((u16::from(b1) & 0x0F) << 8);
    let c1 = (u16::from(b1) >> 4) | (u16::from(b2) << 4);
    debug_assert!(modulus > 0, "12-bit modulus positive");
    if c0 < modulus && c1 < modulus {
        Some((c0, c1))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cs::cryptography::ml_dsa::ML_DSA_Q;
    use crate::cs::cryptography::ml_dsa_poly::sample_bounded_eta;
    use crate::cs::cryptography::ml_kem_poly::{ML_KEM_Q, compress_d};

    #[test]
    fn test_ct_barrett_reduce_3329_exact() {
        let q = u32::from(ML_KEM_Q);
        for x in 0..25_000_u32 {
            assert_eq!(u32::from(ct_barrett_reduce_3329(x)), x % q);
        }
        let max_prod = q * q;
        for x in (max_prod - 100)..=(2 * max_prod + 100) {
            if x % 997 == 0 || x <= max_prod + 100 || x >= 2 * max_prod - 100 {
                assert_eq!(u32::from(ct_barrett_reduce_3329(x)), x % q);
            }
        }
        for x in (u32::MAX - 20)..=u32::MAX {
            assert_eq!(u32::from(ct_barrett_reduce_3329(x)), x % q);
        }
    }

    #[test]
    fn test_compress_d_exhaustive_matches_exact_division() {
        let q = u64::from(ML_KEM_Q);
        for d in 1..=11_u32 {
            let mask = (1_u64 << d) - 1;
            for x in 0..ML_KEM_Q {
                let expected = ((((u64::from(x) << d) + (q / 2)) / q) & mask) as u16;
                assert_eq!(compress_d(x, d), expected);
            }
        }
    }

    #[test]
    fn test_sample_bounded_eta_unbiased_and_in_range() {
        let seed = [0x3C_u8; 32];
        let mut poly = [0_u64; 256];
        for (eta, bins) in [(2_i64, 5_usize), (4_i64, 9_usize)] {
            let mut counts = [0_usize; 9];
            for nonce in 0..64_u16 {
                sample_bounded_eta(&seed, nonce, eta, &mut poly);
                for &v in &poly {
                    let signed = if v <= ML_DSA_Q / 2 {
                        v as i64
                    } else {
                        v as i64 - ML_DSA_Q as i64
                    };
                    assert!((-eta..=eta).contains(&signed));
                    counts[(signed + eta) as usize] += 1;
                }
            }
            let total = 64 * 256;
            let expected = total / bins;
            for &c in &counts[..bins] {
                let diff = c.abs_diff(expected);
                assert!(diff * 10 < expected, "bucket {c} deviates from {expected}");
            }
        }
    }
}
