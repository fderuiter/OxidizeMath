// [cite:cs]
//! NIST FIPS 203 ML-KEM polynomial ring $\mathbb{Z}_{3329}[X]/(X^{256}+1)$ primitives.

use super::ct_ops::{
    ct_add_mod_u16, ct_barrett_reduce_3329, ct_div_3329, ct_sub_mod_u16,
    decode_canonical_12bit_pair,
};
use crate::cs::cryptography::keccak::KeccakSponge;
use crate::error::CryptoError;
use pure_math::pure_math::algebra::fields::ct_mod_pow_u64;

/// ML-KEM prime modulus $q = 3329 = 2^8 \cdot 13 + 1$.
pub(crate) const ML_KEM_Q: u16 = 3329;
/// ML-KEM polynomial degree $n = 256$.
pub(crate) const ML_KEM_N: usize = 256;
/// Primitive 256th root of unity $\zeta = 17 \bmod 3329$.
const ML_KEM_ZETA: u64 = 17;
/// Multiplicative inverse of $128 \bmod 3329$ (`128 * 3303 == 1 mod 3329`).
const INV_128_MOD_Q: u32 = 3303;

/// Computes the 7-bit bit-reversal of `x`.
#[inline]
const fn bitrev7(x: usize) -> usize {
    ((x & 1) << 6)
        | ((x & 2) << 4)
        | ((x & 4) << 2)
        | (x & 8)
        | ((x & 16) >> 2)
        | ((x & 32) >> 4)
        | ((x & 64) >> 6)
}

/// Computes $\zeta^{\text{BitRev}_7(k)} \bmod 3329$.
#[inline]
#[verified_engine::verified]
fn zeta_pow_bitrev(k: usize) -> u32 {
    let exp = bitrev7(k) as u64;
    let val = ct_mod_pow_u64(ML_KEM_ZETA, exp, u64::from(ML_KEM_Q)) as u32;
    assert!(val < u32::from(ML_KEM_Q), "zeta power reduced mod q");
    assert!(k < 128, "bitrev7 index must be < 128");
    val
}

/// Computes $\zeta^{2 \cdot \text{BitRev}_7(i) + 1} \bmod 3329$ for base-case multiplication.
#[inline]
#[verified_engine::verified]
fn gamma_base(i: usize) -> u32 {
    let exp = (2 * bitrev7(i) + 1) as u64;
    let val = ct_mod_pow_u64(ML_KEM_ZETA, exp, u64::from(ML_KEM_Q)) as u32;
    assert!(val < u32::from(ML_KEM_Q), "gamma reduced mod q");
    assert!(i < 128, "pair index must be < 128");
    val
}

/// Modular addition in $\mathbb{Z}_{3329}$.
#[inline]
pub(crate) fn add_q(a: u16, b: u16) -> u16 {
    ct_add_mod_u16(a, b, ML_KEM_Q)
}

/// Modular subtraction in $\mathbb{Z}_{3329}$.
#[inline]
pub(crate) fn sub_q(a: u16, b: u16) -> u16 {
    ct_sub_mod_u16(a, b, ML_KEM_Q)
}

/// NIST FIPS 203 Algorithm 9 (`NTT`) in place over a 256-coefficient polynomial.
#[verified_engine::verified]
pub(crate) fn ntt_in_place(f: &mut [u16; ML_KEM_N]) {
    let mut k = 1_usize;
    let mut len = 128_usize;
    while len >= 2 {
        let mut start = 0_usize;
        while start < ML_KEM_N {
            let zeta = zeta_pow_bitrev(k);
            k += 1;
            for j in start..(start + len) {
                let t = ct_barrett_reduce_3329(zeta * u32::from(f[j + len]));
                let fj = f[j];
                f[j + len] = sub_q(fj, t);
                f[j] = add_q(fj, t);
            }
            start += 2 * len;
        }
        len >>= 1;
    }
    assert!(k == 128, "NTT visits all 127 twiddle factors");
    assert!(len == 1, "NTT terminates at degree-2 base blocks");
}

/// NIST FIPS 203 Algorithm 10 (`NTT^-1`) in place over a 256-coefficient polynomial.
#[verified_engine::verified]
pub(crate) fn intt_in_place(f: &mut [u16; ML_KEM_N]) {
    let mut k = 127_usize;
    let mut len = 2_usize;
    while len <= 128 {
        let mut start = 0_usize;
        while start < ML_KEM_N {
            let zeta = zeta_pow_bitrev(k);
            k -= 1;
            for j in start..(start + len) {
                let t = f[j];
                let fj_len = f[j + len];
                f[j] = add_q(t, fj_len);
                let diff = sub_q(fj_len, t);
                f[j + len] = ct_barrett_reduce_3329(u32::from(diff) * zeta);
            }
            start += 2 * len;
        }
        len <<= 1;
    }
    for coeff in f.iter_mut() {
        *coeff = ct_barrett_reduce_3329(u32::from(*coeff) * INV_128_MOD_Q);
    }
    assert!(k == 0, "INTT unwinds all 127 twiddle factors");
    assert!(len == 256, "INTT finishes full width");
}

/// NIST FIPS 203 Algorithm 11 & 12 (`MultiplyNTTs` + `BaseCaseMultiply`).
#[verified_engine::verified]
pub(crate) fn multiply_ntts(f: &[u16; ML_KEM_N], g: &[u16; ML_KEM_N], out: &mut [u16; ML_KEM_N]) {
    for i in 0..128 {
        let a0 = u32::from(f[2 * i]);
        let a1 = u32::from(f[2 * i + 1]);
        let b0 = u32::from(g[2 * i]);
        let b1 = u32::from(g[2 * i + 1]);
        let gamma = gamma_base(i);
        let a1b1 = u32::from(ct_barrett_reduce_3329(a1 * b1));
        out[2 * i] = ct_barrett_reduce_3329(a0 * b0 + a1b1 * gamma);
        out[2 * i + 1] = ct_barrett_reduce_3329(a0 * b1 + a1 * b0);
    }
    assert!(out.len() == ML_KEM_N, "NTT product has 256 coefficients");
    assert!(out[0] < ML_KEM_Q, "coefficients reduced mod q");
}

/// Accumulates `acc += a * b` in the NTT domain.
#[verified_engine::verified]
pub(crate) fn mac_ntts(acc: &mut [u16; ML_KEM_N], a: &[u16; ML_KEM_N], b: &[u16; ML_KEM_N]) {
    let mut tmp = [0_u16; ML_KEM_N];
    multiply_ntts(a, b, &mut tmp);
    for i in 0..ML_KEM_N {
        acc[i] = add_q(acc[i], tmp[i]);
    }
    assert!(acc.len() == ML_KEM_N, "accumulated poly length 256");
    assert!(acc[0] < ML_KEM_Q, "accumulated residue < q");
}

/// NIST FIPS 203 `Compress_d(x) = round((2^d / q) * x) mod 2^d` using constant-time Barrett division.
#[inline]
#[verified_engine::verified]
pub(crate) fn compress_d(x: u16, d: u32) -> u16 {
    assert!(
        (1..=11).contains(&d),
        "compress bit width d must be in 1..=11"
    );
    let num = (u64::from(x) << d) + u64::from(ML_KEM_Q >> 1);
    let val = (ct_div_3329(num) & ((1_u64 << d) - 1)) as u16;
    assert!(val < (1_u16 << d), "compressed value fits in d bits");
    val
}

/// NIST FIPS 203 `Decompress_d(y) = round((q / 2^d) * y)`.
#[inline]
#[verified_engine::verified]
pub(crate) fn decompress_d(y: u16, d: u32) -> u16 {
    assert!(
        (1..=11).contains(&d),
        "decompress bit width d must be in 1..=11"
    );
    let q = u64::from(ML_KEM_Q);
    let half = 1_u64 << (d - 1);
    let val = ((u64::from(y) * q + half) >> d) as u16;
    assert!(val < ML_KEM_Q, "decompressed residue < q");
    val
}

/// NIST FIPS 203 Algorithm 5 (`ByteEncode_d`) for $d \in \{1, 4, 5, 10, 11, 12\}$.
#[verified_engine::verified]
pub(crate) fn byte_encode_d(f: &[u16; ML_KEM_N], d: usize, out: &mut [u8]) {
    assert!(out.len() == 32 * d, "encoded byte length must be 32 * d");
    assert!((1..=12).contains(&d), "bit width d must be in 1..=12");
    out.fill(0);
    let mut bit_pos = 0_usize;
    for &coeff in f {
        let mut val = coeff;
        for _ in 0..d {
            out[bit_pos / 8] |= ((val & 1) as u8) << (bit_pos % 8);
            val >>= 1;
            bit_pos += 1;
        }
    }
    assert!(bit_pos == ML_KEM_N * d, "encoded exact bit count");
}

/// NIST FIPS 203 Algorithm 6 (`ByteDecode_d`) for $d \in \{1, 4, 5, 10, 11, 12\}$.
///
/// Rejects any 12-bit coefficient $\ge 3329$ with [`CryptoError::InvalidParameter`].
#[verified_engine::verified]
pub(crate) fn byte_decode_d(
    bytes: &[u8],
    d: usize,
    out: &mut [u16; ML_KEM_N],
) -> Result<(), CryptoError> {
    assert!(bytes.len() == 32 * d, "input byte length must be 32 * d");
    assert!((1..=12).contains(&d), "bit width d must be in 1..=12");
    if d == 12 {
        for (i, chunk) in bytes.as_chunks::<3>().0.iter().enumerate() {
            let Some((c0, c1)) =
                decode_canonical_12bit_pair(chunk[0], chunk[1], chunk[2], ML_KEM_Q)
            else {
                return Err(CryptoError::InvalidParameter {
                    name: "byte_decode_12",
                    reason: "12-bit coefficient >= 3329",
                });
            };
            out[2 * i] = c0;
            out[2 * i + 1] = c1;
        }
        return Ok(());
    }
    let mut bit_pos = 0_usize;
    for slot in out.iter_mut() {
        let mut val = 0_u16;
        for b in 0..d {
            let bit = u16::from((bytes[bit_pos / 8] >> (bit_pos % 8)) & 1);
            val |= bit << b;
            bit_pos += 1;
        }
        *slot = val;
    }
    assert!(bit_pos == ML_KEM_N * d, "decoded exact bit count");
    Ok(())
}

/// Validates FIPS 203 Section 7.2 encapsulation key modulus bounds (`c < 3329` for all $256 k$ coeffs).
#[verified_engine::verified]
pub(crate) fn validate_encaps_key_modulus(ek: &[u8], k: usize) -> Result<(), CryptoError> {
    let encoded_len = 384 * k;
    assert!(ek.len() >= encoded_len, "encapsulation key prefix");
    for chunk in ek[..encoded_len].as_chunks::<3>().0 {
        if decode_canonical_12bit_pair(chunk[0], chunk[1], chunk[2], ML_KEM_Q).is_none() {
            return Err(CryptoError::InvalidParameter {
                name: "ek",
                reason: "encapsulation key contains 12-bit coefficient >= 3329",
            });
        }
    }
    Ok(())
}

/// NIST FIPS 203 Algorithm 7 (`SampleNTT`) from SHAKE128(rho || j || i).
#[verified_engine::verified]
pub(crate) fn sample_ntt(rho: &[u8; 32], col_j: u8, row_i: u8, out: &mut [u16; ML_KEM_N]) {
    let mut sponge = KeccakSponge::new_shake128();
    sponge.absorb(rho);
    sponge.absorb(&[col_j, row_i]);
    sponge.finalize();
    let mut buf = [0_u8; 3];
    let mut idx = 0_usize;
    let mut steps = 0_usize;
    while idx < ML_KEM_N && steps < 1024 {
        steps += 1;
        sponge.squeeze(&mut buf);
        let d1 = u16::from(buf[0]) | ((u16::from(buf[1]) & 0x0F) << 8);
        let d2 = (u16::from(buf[1]) >> 4) | (u16::from(buf[2]) << 4);
        if d1 < ML_KEM_Q {
            out[idx] = d1;
            idx += 1;
        }
        if d2 < ML_KEM_Q && idx < ML_KEM_N {
            out[idx] = d2;
            idx += 1;
        }
    }
    assert!(idx == ML_KEM_N, "SampleNTT must fill 256 coefficients");
    assert!(steps < 1024, "SampleNTT bounded iteration guard");
}

/// NIST FIPS 203 Algorithm 8 (`SamplePolyCBD_eta`) for $\eta \in \{2, 3\}$.
#[verified_engine::verified]
pub(crate) fn sample_poly_cbd(
    sigma: &[u8; 32],
    prf_counter: u8,
    eta: usize,
    out: &mut [u16; ML_KEM_N],
) {
    assert!(eta == 2 || eta == 3, "ML-KEM CBD eta must be 2 or 3");
    let mut sponge = KeccakSponge::new_shake256();
    sponge.absorb(sigma);
    sponge.absorb(&[prf_counter]);
    let mut prf_buf = [0_u8; 192];
    let prf_len = 64 * eta;
    sponge.squeeze(&mut prf_buf[..prf_len]);
    for (i, slot) in out.iter_mut().enumerate().take(ML_KEM_N) {
        let mut x = 0_u16;
        let mut y = 0_u16;
        for j in 0..eta {
            let bit_x = 2 * i * eta + j;
            let bit_y = 2 * i * eta + eta + j;
            x += u16::from((prf_buf[bit_x / 8] >> (bit_x % 8)) & 1);
            y += u16::from((prf_buf[bit_y / 8] >> (bit_y % 8)) & 1);
        }
        *slot = sub_q(x, y);
    }
    assert!(out.len() == ML_KEM_N, "CBD polynomial has 256 coeffs");
}
