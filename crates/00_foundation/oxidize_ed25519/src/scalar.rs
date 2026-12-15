//! Constant-time scalar arithmetic modulo the Ed25519 prime subgroup order `L`.

use crate::zeroize::{zeroize_bytes, zeroize_u32s};

/// Group order `L = 2^252 + 27742317777372353535851937790883648493` in little-endian bytes.
pub(crate) const L_BYTES: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

/// Constant-time unsigned little-endian comparison: returns `1` if `a < b`, else `0`.
pub(crate) fn ct_lt_le_32(a: &[u8; 32], b: &[u8; 32]) -> u8 {
    let mut borrow = 0u16;
    for i in 0..32 {
        let diff = u16::from(a[i]).wrapping_sub(u16::from(b[i]) + borrow);
        borrow = (diff >> 8) & 1;
    }
    borrow as u8
}

/// Constant-time 32-byte equality check: returns `1` if `a == b`, else `0`.
pub(crate) fn ct_eq_bytes_32(a: &[u8; 32], b: &[u8; 32]) -> u8 {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    // Map 0 -> 1 and nonzero -> 0 without branching.
    let nonzero = ((u16::from(diff).wrapping_sub(1)) >> 8) & 1;
    nonzero as u8
}

/// Branchless reduction of a 512-bit little-endian integer modulo `L`.
pub(crate) fn reduce_mod_l(wide_le: &[u8; 64]) -> [u8; 32] {
    let mut rem = [0u8; 33];
    let mut sub_buf = [0u8; 33];
    let mut l_ext = [0u8; 33];
    l_ext[..32].copy_from_slice(&L_BYTES);

    for byte_idx in (0..64).rev() {
        for bit_idx in (0..8).rev() {
            let mut carry = (wide_le[byte_idx] >> bit_idx) & 1;
            for r in &mut rem {
                let next_carry = *r >> 7;
                *r = (*r << 1) | carry;
                carry = next_carry;
            }
            let mut borrow = 0u16;
            for i in 0..33 {
                let diff = u16::from(rem[i]).wrapping_sub(u16::from(l_ext[i]) + borrow);
                sub_buf[i] = diff as u8;
                borrow = (diff >> 8) & 1;
            }
            let mask = 0u8.wrapping_sub(1u8 ^ (borrow as u8));
            for i in 0..33 {
                rem[i] = (rem[i] & !mask) | (sub_buf[i] & mask);
            }
        }
    }

    let mut out = [0u8; 32];
    out.copy_from_slice(&rem[..32]);
    zeroize_bytes(&mut rem);
    zeroize_bytes(&mut sub_buf);
    out
}

/// Computes `(a * b + c) mod L` with fixed-bound loops and branchless modular reduction.
pub(crate) fn scalar_muladd_mod_l(a: &[u8; 32], b: &[u8; 32], c: &[u8; 32]) -> [u8; 32] {
    let mut acc = [0u32; 64];
    for i in 0..32 {
        acc[i] = u32::from(c[i]);
    }
    for i in 0..32 {
        for j in 0..32 {
            acc[i + j] += u32::from(a[i]) * u32::from(b[j]);
        }
    }
    for k in 0..63 {
        let carry = acc[k] >> 8;
        acc[k] &= 0xff;
        acc[k + 1] += carry;
    }
    let mut wide = [0u8; 64];
    for i in 0..64 {
        wide[i] = acc[i] as u8;
    }
    let out = reduce_mod_l(&wide);
    zeroize_u32s(&mut acc);
    zeroize_bytes(&mut wide);
    out
}

/// Applies RFC 8032 Section 5.1.5 scalar clamping to the first 32 bytes of a SHA-512 seed digest.
pub(crate) fn clamp_scalar(hash_prefix: &[u8]) -> [u8; 32] {
    let mut scalar = [0u8; 32];
    scalar.copy_from_slice(&hash_prefix[..32]);
    scalar[0] &= 248;
    scalar[31] &= 127;
    scalar[31] |= 64;
    scalar
}
