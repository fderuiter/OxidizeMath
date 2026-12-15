//! Constant-time radix-2^51 field arithmetic over `GF(2^255 - 19)`.

use crate::scalar::{ct_eq_bytes_32, ct_lt_le_32};

const MASK51: u64 = (1u64 << 51) - 1;
const P_LIMBS: [u64; 5] = [MASK51 - 18, MASK51, MASK51, MASK51, MASK51];

/// Curve constant `d = -121665 / 121666 mod p`.
pub(crate) const FE_D: Fe = Fe([
    0x00034dca135978a3,
    0x0001a8283b156ebd,
    0x0005e7a26001c029,
    0x000739c663a03cbb,
    0x00052036cee2b6ff,
]);

/// `2 * d mod p`.
pub(crate) const FE_2D: Fe = Fe([
    0x00069b9426b2f159,
    0x00035050762add7a,
    0x0003cf44c0038052,
    0x0006738cc7407977,
    0x0002406d9dc56dff,
]);

/// `sqrt(-1) = 2^((p-1)/4) mod p`.
pub(crate) const FE_SQRT_M1: Fe = Fe([
    0x00061b274a0ea0b0,
    0x0000d5a5fc8f189d,
    0x0007ef5e9cbd0c60,
    0x00078595a6804c9e,
    0x0002b8324804fc1d,
]);

/// Element of `GF(2^255 - 19)` represented as five 51-bit limbs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fe(pub(crate) [u64; 5]);

impl Fe {
    pub(crate) const ZERO: Self = Self([0; 5]);
    pub(crate) const ONE: Self = Self([1, 0, 0, 0, 0]);

    fn reduce(mut h: [u64; 5]) -> Self {
        for _ in 0..2 {
            for i in 0..4 {
                let c = h[i] >> 51;
                h[i] &= MASK51;
                h[i + 1] += c;
            }
            let c4 = h[4] >> 51;
            h[4] &= MASK51;
            h[0] += c4 * 19;
        }
        Self(h)
    }

    pub(crate) fn add(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    pub(crate) fn sub(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + 2 * P_LIMBS[0] - rhs.0[0],
            self.0[1] + 2 * P_LIMBS[1] - rhs.0[1],
            self.0[2] + 2 * P_LIMBS[2] - rhs.0[2],
            self.0[3] + 2 * P_LIMBS[3] - rhs.0[3],
            self.0[4] + 2 * P_LIMBS[4] - rhs.0[4],
        ])
    }

    pub(crate) fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    pub(crate) fn mul(self, rhs: Self) -> Self {
        let a = self.0.map(u128::from);
        let b = rhs.0.map(u128::from);
        let b19 = [b[0], b[1] * 19, b[2] * 19, b[3] * 19, b[4] * 19];

        let mut t = [
            a[0] * b[0] + a[1] * b19[4] + a[2] * b19[3] + a[3] * b19[2] + a[4] * b19[1],
            a[0] * b[1] + a[1] * b[0] + a[2] * b19[4] + a[3] * b19[3] + a[4] * b19[2],
            a[0] * b[2] + a[1] * b[1] + a[2] * b[0] + a[3] * b19[4] + a[4] * b19[3],
            a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0] + a[4] * b19[4],
            a[0] * b[4] + a[1] * b[3] + a[2] * b[2] + a[3] * b[1] + a[4] * b[0],
        ];
        for _ in 0..2 {
            for i in 0..4 {
                let c = t[i] >> 51;
                t[i] &= u128::from(MASK51);
                t[i + 1] += c;
            }
            let c4 = t[4] >> 51;
            t[4] &= u128::from(MASK51);
            t[0] += c4 * 19;
        }
        Self([
            t[0] as u64,
            t[1] as u64,
            t[2] as u64,
            t[3] as u64,
            t[4] as u64,
        ])
    }

    pub(crate) fn sq(self) -> Self {
        self.mul(self)
    }

    fn sq_n(mut self, n: usize) -> Self {
        for _ in 0..n {
            self = self.sq();
        }
        self
    }

    /// Constant-time addition chain computing `(self^(2^250 - 1), self^11)`.
    fn pow22501(self) -> (Self, Self) {
        let z2 = self.sq();
        let z9 = z2.sq_n(2).mul(self);
        let z11 = z9.mul(z2);
        let z_5_0 = z11.sq().mul(z9);
        let z_10_0 = z_5_0.sq_n(5).mul(z_5_0);
        let z_20_0 = z_10_0.sq_n(10).mul(z_10_0);
        let z_40_0 = z_20_0.sq_n(20).mul(z_20_0);
        let z_50_0 = z_40_0.sq_n(10).mul(z_10_0);
        let z_100_0 = z_50_0.sq_n(50).mul(z_50_0);
        let z_200_0 = z_100_0.sq_n(100).mul(z_100_0);
        let z_250_0 = z_200_0.sq_n(50).mul(z_50_0);
        (z_250_0, z11)
    }

    /// Constant-time multiplicative inverse `self^(p - 2) = self^(2^255 - 21) mod p`.
    pub(crate) fn inv(self) -> Self {
        let (z_250_0, z11) = self.pow22501();
        z_250_0.sq_n(5).mul(z11)
    }

    /// Constant-time exponentiation `self^((p - 5) / 8) = self^(2^252 - 3) mod p`.
    pub(crate) fn pow_p_minus_5_div_8(self) -> Self {
        let (z_250_0, _) = self.pow22501();
        z_250_0.sq_n(2).mul(self)
    }

    /// Constant-time conditional swap of `a` and `b` when `choice == 1`.
    pub(crate) fn ct_swap(a: &mut Self, b: &mut Self, choice: u8) {
        let mask = 0u64.wrapping_sub(u64::from(choice & 1));
        for i in 0..5 {
            let t = mask & (a.0[i] ^ b.0[i]);
            a.0[i] ^= t;
            b.0[i] ^= t;
        }
    }

    /// Constant-time canonical equality check: returns `1` if `self == other (mod p)`, else `0`.
    pub(crate) fn ct_eq(self, other: Self) -> u8 {
        ct_eq_bytes_32(&self.to_bytes(), &other.to_bytes())
    }

    /// Canonical 32-byte little-endian encoding in `[0, p - 1]`.
    pub(crate) fn to_bytes(self) -> [u8; 32] {
        let mut h = Self::reduce(self.0).0;
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;
        h[0] += 19 * q;
        for i in 0..4 {
            let c = h[i] >> 51;
            h[i] &= MASK51;
            h[i + 1] += c;
        }
        h[4] &= MASK51;

        let mut out = [0u8; 32];
        let mut acc: u128 = 0;
        let mut bits = 0u32;
        let mut out_idx = 0usize;
        for limb in h {
            acc |= u128::from(limb) << bits;
            bits += 51;
            while bits >= 8 && out_idx < 32 {
                out[out_idx] = (acc & 0xff) as u8;
                acc >>= 8;
                bits -= 8;
                out_idx += 1;
            }
        }
        out[31] = (acc & 0xff) as u8;
        out
    }

    /// Decodes a canonical 32-byte field element (clearing bit 255 and rejecting `y >= p`).
    pub(crate) fn from_bytes_canonical(bytes: &[u8; 32]) -> Option<Self> {
        let mut cleared = *bytes;
        cleared[31] &= 0x7f;
        let mut p_le = [0xffu8; 32];
        p_le[0] = 0xed;
        p_le[31] = 0x7f;
        if ct_lt_le_32(&cleared, &p_le) == 0 {
            return None;
        }
        let mut limbs = [0u64; 5];
        let mut acc: u128 = 0;
        let mut bits = 0u32;
        let mut limb_idx = 0usize;
        for &byte in &cleared {
            acc |= u128::from(byte) << bits;
            bits += 8;
            while bits >= 51 && limb_idx < 5 {
                limbs[limb_idx] = (acc as u64) & MASK51;
                acc >>= 51;
                bits -= 51;
                limb_idx += 1;
            }
        }
        if limb_idx < 5 {
            limbs[limb_idx] = (acc as u64) & MASK51;
        }
        Some(Self(limbs))
    }

    /// Returns `1` if the canonical encoding of `self` is odd, else `0`.
    pub(crate) fn is_negative(self) -> u8 {
        self.to_bytes()[0] & 1
    }
}
