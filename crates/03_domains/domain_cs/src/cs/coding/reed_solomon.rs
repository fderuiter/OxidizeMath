// [cite:cs]
//! Systematic `GF(2^8)` Reed-Solomon encoder and Berlekamp-Massey/Chien/Forney decoder.
//!
//! Uses primitive polynomial $p(x) = x^8 + x^4 + x^3 + x^2 + 1$ (`0x11D`), generator $\alpha = 2$,
//! and `CsScratch` for zero dynamic heap allocations.

use crate::cs::CsScratch;
use crate::error::CodingError;

/// Primitive polynomial $x^8 + x^4 + x^3 + x^2 + 1$ for $\mathbb{F}_{2^8}$.
const GF256_POLY: u16 = 0x11D;

/// Diagnostic report returned by [`reed_solomon_decode_in_place`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RsDecodeReport {
    /// Number of symbol errors located and corrected (`<= nsym / 2`).
    pub errors_corrected: usize,
    /// `true` when all received syndromes were initially zero.
    pub syndrome_zero_initially: bool,
}

/// Multiplies two elements in $\mathbb{F}_{2^8}$ modulo $x^8 + x^4 + x^3 + x^2 + 1$.
#[must_use]
#[verified_engine::verified]
pub fn gf256_mul(mut a: u8, mut b: u8) -> u8 {
    let mut prod = 0_u8;
    for _ in 0..8 {
        let mask = 0_u8.wrapping_sub(b & 1);
        prod ^= a & mask;
        let hi = a & 0x80;
        a <<= 1;
        let red_mask = 0_u8.wrapping_sub(u8::from(hi != 0));
        a ^= (GF256_POLY as u8) & red_mask;
        b >>= 1;
    }
    debug_assert!(b == 0, "all 8 multiplier bits processed");
    debug_assert!(u16::from(prod) < 256, "GF(256) product in field");
    prod
}

/// Raises `base` to `exp` in $\mathbb{F}_{2^8}$.
#[must_use]
#[verified_engine::verified]
fn gf256_pow(mut base: u8, mut exp: u32) -> u8 {
    let mut acc = 1_u8;
    for _ in 0..16 {
        if (exp & 1) == 1 {
            acc = gf256_mul(acc, base);
        }
        base = gf256_mul(base, base);
        exp >>= 1;
    }
    debug_assert!(exp == 0, "exponent consumed");
    debug_assert!(u16::from(acc) < 256, "GF(256) power in field");
    acc
}

/// Computes the multiplicative inverse $a^{-1} = a^{254}$ in $\mathbb{F}_{2^8}$, returning `None` for `0`.
#[must_use]
#[verified_engine::verified]
pub fn gf256_inv(a: u8) -> Option<u8> {
    if a == 0 {
        return None;
    }
    let inv = gf256_pow(a, 254);
    debug_assert!(gf256_mul(a, inv) == 1, "a * a^-1 == 1 in GF(256)");
    debug_assert!(inv != 0, "inverse of nonzero element is nonzero");
    Some(inv)
}

#[verified_engine::verified]
fn build_generator(nsym: usize, gen_poly: &mut [u8]) {
    debug_assert!(gen_poly.len() == nsym + 1 && nsym > 0, "generator length");
    gen_poly.fill(0);
    gen_poly[0] = 1;
    for i in 0..nsym {
        let root = gf256_pow(2, i as u32);
        let mut j = i + 1;
        while j > 0 {
            gen_poly[j] ^= gf256_mul(gen_poly[j - 1], root);
            j -= 1;
        }
    }
    debug_assert!(gen_poly[0] == 1, "generator polynomial is monic");
}

/// Encodes `data` into a systematic Reed-Solomon codeword `out` of length `data.len() + nsym`.
///
/// # Errors
/// Returns [`CodingError`] if `nsym == 0`, `data.len() + nsym > 255`, or `out.len()` mismatches.
#[verified_engine::verified]
pub fn reed_solomon_encode_in_place(
    data: &[u8],
    nsym: usize,
    out: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<(), CodingError> {
    if nsym == 0 || data.is_empty() || data.len() + nsym > 255 {
        return Err(CodingError::InvalidParameter {
            name: "nsym",
            reason: "RS(n, k) requires k >= 1, nsym >= 1, and k + nsym <= 255",
        });
    }
    let n = data.len() + nsym;
    if out.len() != n {
        return Err(CodingError::InvalidLength {
            expected: n,
            actual: out.len(),
        });
    }
    let mut cur = scratch.cursor();
    let gen_poly = cur.alloc_slice::<u8>(nsym + 1)?;
    let rem = cur.alloc_slice::<u8>(nsym)?;
    build_generator(nsym, gen_poly);
    rem.fill(0);

    for &byte in data {
        let feedback = byte ^ rem[0];
        for j in 0..(nsym - 1) {
            rem[j] = rem[j + 1] ^ gf256_mul(gen_poly[j + 1], feedback);
        }
        rem[nsym - 1] = gf256_mul(gen_poly[nsym], feedback);
    }
    out[..data.len()].copy_from_slice(data);
    out[data.len()..].copy_from_slice(rem);
    debug_assert!(out.len() == n, "systematic codeword length exact");
    Ok(())
}

#[verified_engine::verified]
fn eval_syndromes(codeword: &[u8], syndromes: &mut [u8]) -> bool {
    debug_assert!(
        !codeword.is_empty() && !syndromes.is_empty(),
        "valid slices"
    );
    let mut all_zero = true;
    for (j, slot) in syndromes.iter_mut().enumerate() {
        let alpha_j = gf256_pow(2, j as u32);
        let mut acc = 0_u8;
        for &c in codeword {
            acc = gf256_mul(acc, alpha_j) ^ c;
        }
        *slot = acc;
        if acc != 0 {
            all_zero = false;
        }
    }
    debug_assert!(
        all_zero == syndromes.iter().all(|&s| s == 0),
        "syndrome check"
    );
    all_zero
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn berlekamp_massey(
    syndromes: &[u8],
    lambda: &mut [u8],
    prev_b: &mut [u8],
    temp_t: &mut [u8],
) -> Result<usize, CodingError> {
    let nsym = syndromes.len();
    debug_assert!(
        lambda.len() == nsym + 1 && prev_b.len() == nsym + 1,
        "bm buffers"
    );
    lambda.fill(0);
    prev_b.fill(0);
    lambda[0] = 1;
    prev_b[0] = 1;
    let mut l_deg = 0_usize;
    let mut m_shift = 1_usize;
    let mut b_val = 1_u8;

    for r in 0..nsym {
        let mut delta = syndromes[r];
        for i in 1..=l_deg {
            delta ^= gf256_mul(lambda[i], syndromes[r - i]);
        }
        if delta == 0 {
            m_shift += 1;
        } else {
            temp_t.copy_from_slice(lambda);
            let scale = gf256_mul(
                delta,
                gf256_inv(b_val).ok_or(CodingError::Uncorrectable {
                    reason: "BM pivot zero",
                })?,
            );
            for i in m_shift..=nsym {
                lambda[i] ^= gf256_mul(scale, prev_b[i - m_shift]);
            }
            if 2 * l_deg <= r {
                l_deg = r + 1 - l_deg;
                prev_b.copy_from_slice(temp_t);
                b_val = delta;
                m_shift = 1;
            } else {
                m_shift += 1;
            }
        }
    }
    if l_deg > nsym / 2 {
        return Err(CodingError::Uncorrectable {
            reason: "error locator degree exceeds t = floor(nsym / 2)",
        });
    }
    Ok(l_deg)
}

#[verified_engine::verified]
fn chien_and_forney(
    codeword: &mut [u8],
    syndromes: &[u8],
    lambda: &[u8],
    l_deg: usize,
    omega: &mut [u8],
) -> Result<usize, CodingError> {
    let n = codeword.len();
    let nsym = syndromes.len();
    debug_assert!(omega.len() >= nsym && l_deg <= nsym / 2, "forney bounds");
    omega.fill(0);
    for i in 0..nsym {
        let mut acc = 0_u8;
        let max_j = i.min(l_deg);
        for j in 0..=max_j {
            acc ^= gf256_mul(lambda[j], syndromes[i - j]);
        }
        omega[i] = acc;
    }
    let mut found = 0_usize;
    for (pos, cw_byte) in codeword.iter_mut().enumerate().take(n) {
        let power = (n - 1 - pos) as u32;
        let x_inv = gf256_pow(2, (255 - (power % 255)) % 255);
        let mut eval = 0_u8;
        let mut xp = 1_u8;
        for &coeff in lambda.iter().take(l_deg + 1) {
            eval ^= gf256_mul(coeff, xp);
            xp = gf256_mul(xp, x_inv);
        }
        if eval == 0 {
            let mut num = 0_u8;
            let mut xp_n = 1_u8;
            for &coeff in omega.iter().take(nsym) {
                num ^= gf256_mul(coeff, xp_n);
                xp_n = gf256_mul(xp_n, x_inv);
            }
            let mut den = 0_u8;
            let mut xp_d = 1_u8;
            let x_inv2 = gf256_mul(x_inv, x_inv);
            let mut idx = 1_usize;
            while idx <= l_deg {
                den ^= gf256_mul(lambda[idx], xp_d);
                xp_d = gf256_mul(xp_d, x_inv2);
                idx += 2;
            }
            let den_inv = gf256_inv(den).ok_or(CodingError::Uncorrectable {
                reason: "Forney derivative vanished",
            })?;
            let x_loc = gf256_pow(2, power % 255);
            let mag = gf256_mul(gf256_mul(x_loc, num), den_inv);
            *cw_byte ^= mag;
            found += 1;
        }
    }
    if found != l_deg {
        return Err(CodingError::Uncorrectable {
            reason: "Chien search root count mismatch",
        });
    }
    Ok(found)
}

/// Decodes and repairs a `GF(2^8)` Reed-Solomon `codeword` in place up to $\lfloor \text{nsym}/2 \rfloor$
/// symbol errors with zero dynamic heap allocations.
///
/// # Errors
/// Returns [`CodingError`] if parameters are invalid or errors exceed correction capacity.
#[verified_engine::verified]
pub fn reed_solomon_decode_in_place(
    codeword: &mut [u8],
    nsym: usize,
    scratch: &mut CsScratch,
) -> Result<RsDecodeReport, CodingError> {
    if nsym < 2 || codeword.len() <= nsym || codeword.len() > 255 {
        return Err(CodingError::InvalidParameter {
            name: "nsym",
            reason: "RS decode requires 2 <= nsym < codeword.len() <= 255",
        });
    }
    let mut cur = scratch.cursor();
    let syndromes = cur.alloc_slice::<u8>(nsym)?;
    let lambda = cur.alloc_slice::<u8>(nsym + 1)?;
    let prev_b = cur.alloc_slice::<u8>(nsym + 1)?;
    let temp_t = cur.alloc_slice::<u8>(nsym + 1)?;
    let omega = cur.alloc_slice::<u8>(nsym)?;

    if eval_syndromes(codeword, syndromes) {
        return Ok(RsDecodeReport {
            errors_corrected: 0,
            syndrome_zero_initially: true,
        });
    }
    let l_deg = berlekamp_massey(syndromes, lambda, prev_b, temp_t)?;
    let corrected = chien_and_forney(codeword, syndromes, lambda, l_deg, omega)?;
    if !eval_syndromes(codeword, syndromes) {
        return Err(CodingError::Uncorrectable {
            reason: "residual non-zero syndrome after repair",
        });
    }
    debug_assert!(corrected <= nsym / 2, "corrected count within RS bound");
    Ok(RsDecodeReport {
        errors_corrected: corrected,
        syndrome_zero_initially: false,
    })
}
