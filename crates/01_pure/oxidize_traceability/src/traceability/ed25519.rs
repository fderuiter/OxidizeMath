//! Pure-Rust RFC 8032 Ed25519 key derivation, signing, and signature verification.
//!
//! Uses radix-2^51 field arithmetic over `GF(2^255 - 19)` and extended twisted Edwards
//! coordinates so native CLI tools and `wasm32` browsers verify identical signatures with
//! zero external cryptographic dependencies.

use super::sha512::sha512_slices;

const MASK51: u64 = (1u64 << 51) - 1;
const P_LIMBS: [u64; 5] = [MASK51 - 18, MASK51, MASK51, MASK51, MASK51];

/// Curve constant `d = -121665 / 121666 mod p`.
const FE_D: Fe = Fe([
    0x00034dca135978a3,
    0x0001a8283b156ebd,
    0x0005e7a26001c029,
    0x000739c663a03cbb,
    0x00052036cee2b6ff,
]);

/// `2 * d mod p`.
const FE_2D: Fe = Fe([
    0x00069b9426b2f159,
    0x00035050762add7a,
    0x0003cf44c0038052,
    0x0006738cc7407977,
    0x0002406d9dc56dff,
]);

/// `sqrt(-1) = 2^((p-1)/4) mod p`.
const FE_SQRT_M1: Fe = Fe([
    0x00061b274a0ea0b0,
    0x0000d5a5fc8f189d,
    0x0007ef5e9cbd0c60,
    0x00078595a6804c9e,
    0x0002b8324804fc1d,
]);

/// Base point `B` coordinates `(x, y)` in radix 2^51.
const BASE_X: Fe = Fe([
    0x00062d608f25d51a,
    0x000412a4b4f6592a,
    0x00075b7171a4b31d,
    0x0001ff60527118fe,
    0x000216936d3cd6e5,
]);

const BASE_Y: Fe = Fe([
    0x0006666666666658,
    0x0004cccccccccccc,
    0x0001999999999999,
    0x0003333333333333,
    0x0006666666666666,
]);

/// Group order `L = 2^252 + 27742317777372353535851937790883648493` in little-endian bytes.
const L_BYTES: [u8; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Self([0; 5]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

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

    fn add(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    fn sub(self, rhs: Self) -> Self {
        Self::reduce([
            self.0[0] + 2 * P_LIMBS[0] - rhs.0[0],
            self.0[1] + 2 * P_LIMBS[1] - rhs.0[1],
            self.0[2] + 2 * P_LIMBS[2] - rhs.0[2],
            self.0[3] + 2 * P_LIMBS[3] - rhs.0[3],
            self.0[4] + 2 * P_LIMBS[4] - rhs.0[4],
        ])
    }

    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    fn mul(self, rhs: Self) -> Self {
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

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn pow_bytes_le(self, exp: &[u8; 32]) -> Self {
        let mut acc = Self::ONE;
        let mut base = self;
        for &byte in exp {
            for bit in 0..8 {
                if ((byte >> bit) & 1) == 1 {
                    acc = acc.mul(base);
                }
                base = base.sq();
            }
        }
        acc
    }

    fn inv(self) -> Self {
        let mut exp = [0xffu8; 32];
        exp[0] = 0xeb; // p - 2 = 2^255 - 21
        exp[31] = 0x7f;
        self.pow_bytes_le(&exp)
    }

    fn pow_p_minus_5_div_8(self) -> Self {
        let mut exp = [0xffu8; 32];
        exp[0] = 0xfd; // (p - 5) / 8 = 2^252 - 3
        exp[31] = 0x0f;
        self.pow_bytes_le(&exp)
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = Self::reduce(self.0).0;
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;
        h[0] += 19 * q;
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;
        let c1 = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c1;
        let c2 = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c2;
        let c3 = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c3;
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
        if out_idx < 32 {
            out[out_idx] = (acc & 0xff) as u8;
        }
        out
    }

    fn from_bytes_canonical(bytes: &[u8; 32]) -> Option<Self> {
        let mut cleared = *bytes;
        cleared[31] &= 0x7f;
        // Reject non-canonical y >= p = 2^255 - 19
        let mut p_le = [0xffu8; 32];
        p_le[0] = 0xed;
        p_le[31] = 0x7f;
        if !lt_le_32(&cleared, &p_le) {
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

    fn is_negative(self) -> bool {
        (self.to_bytes()[0] & 1) == 1
    }
}

#[derive(Clone, Copy)]
struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtPoint {
    fn identity() -> Self {
        Self {
            x: Fe::ZERO,
            y: Fe::ONE,
            z: Fe::ONE,
            t: Fe::ZERO,
        }
    }

    fn basepoint() -> Self {
        Self {
            x: BASE_X,
            y: BASE_Y,
            z: Fe::ONE,
            t: BASE_X.mul(BASE_Y),
        }
    }

    fn add(self, rhs: Self) -> Self {
        let a = self.y.sub(self.x).mul(rhs.y.sub(rhs.x));
        let b = self.y.add(self.x).mul(rhs.y.add(rhs.x));
        let c = self.t.mul(FE_2D).mul(rhs.t);
        let d = self.z.add(self.z).mul(rhs.z);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            z: f.mul(g),
            t: e.mul(h),
        }
    }

    fn scalar_mul(self, scalar: &[u8; 32]) -> Self {
        let mut acc = Self::identity();
        let mut cur = self;
        for &byte in scalar {
            for bit in 0..8 {
                if ((byte >> bit) & 1) == 1 {
                    acc = acc.add(cur);
                }
                cur = cur.add(cur);
            }
        }
        acc
    }

    fn encode(self) -> [u8; 32] {
        let recip = self.z.inv();
        let x = self.x.mul(recip);
        let y = self.y.mul(recip);
        let mut s = y.to_bytes();
        if x.is_negative() {
            s[31] |= 0x80;
        }
        s
    }

    fn decode(bytes: &[u8; 32]) -> Option<Self> {
        let sign = (bytes[31] >> 7) == 1;
        let y = Fe::from_bytes_canonical(bytes)?;
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = FE_D.mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p_minus_5_div_8());
        let vx2 = v.mul(x.sq());
        if vx2.to_bytes() != u.to_bytes() {
            if vx2.to_bytes() == u.neg().to_bytes() {
                x = x.mul(FE_SQRT_M1);
            } else {
                return None;
            }
        }
        if x.to_bytes() == [0u8; 32] && sign {
            return None;
        }
        if x.is_negative() != sign {
            x = x.neg();
        }
        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }
}

fn lt_le_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

fn reduce_mod_l(wide_le: &[u8; 64]) -> [u8; 32] {
    let mut rem = [0u8; 33];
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
            let ge = (0..33)
                .rev()
                .find_map(|i| (rem[i] != l_ext[i]).then_some(rem[i] > l_ext[i]))
                .unwrap_or(true);
            if ge {
                let mut borrow = 0u16;
                for i in 0..33 {
                    let diff = u16::from(rem[i]).wrapping_sub(u16::from(l_ext[i]) + borrow);
                    rem[i] = diff as u8;
                    borrow = (diff >> 8) & 1;
                }
            }
        }
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&rem[..32]);
    out
}

fn scalar_muladd_mod_l(a: &[u8; 32], b: &[u8; 32], c: &[u8; 32]) -> [u8; 32] {
    let mut acc = [0u16; 64];
    for i in 0..32 {
        acc[i] = u16::from(c[i]);
    }
    for i in 0..32 {
        let mut carry = 0u16;
        for j in 0..32 {
            let sum = acc[i + j] + u16::from(a[i]) * u16::from(b[j]) + carry;
            acc[i + j] = sum & 0xff;
            carry = sum >> 8;
        }
        let mut k = i + 32;
        while carry > 0 && k < 64 {
            let sum = acc[k] + carry;
            acc[k] = sum & 0xff;
            carry = sum >> 8;
            k += 1;
        }
    }
    let mut wide = [0u8; 64];
    for i in 0..64 {
        wide[i] = acc[i] as u8;
    }
    reduce_mod_l(&wide)
}

fn clamp_scalar(hash_prefix: &[u8]) -> [u8; 32] {
    let mut scalar = [0u8; 32];
    scalar.copy_from_slice(&hash_prefix[..32]);
    scalar[0] &= 248;
    scalar[31] &= 127;
    scalar[31] |= 64;
    scalar
}

/// Derives the 32-byte RFC 8032 Ed25519 public key from a 32-byte secret `seed`.
#[must_use]
pub fn ed25519_public_key(seed: &[u8; 32]) -> [u8; 32] {
    let digest = sha512_slices(&[seed]);
    let scalar = clamp_scalar(&digest[..32]);
    ExtPoint::basepoint().scalar_mul(&scalar).encode()
}

/// Produces a deterministic 64-byte RFC 8032 Ed25519 signature over `message` using `seed`.
#[must_use]
pub fn ed25519_sign(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let digest = sha512_slices(&[seed]);
    let a_scalar = clamp_scalar(&digest[..32]);
    let prefix = &digest[32..64];
    let public_key = ExtPoint::basepoint().scalar_mul(&a_scalar).encode();

    let r_hash = sha512_slices(&[prefix, message]);
    let r_scalar = reduce_mod_l(&r_hash);
    let r_encoded = ExtPoint::basepoint().scalar_mul(&r_scalar).encode();

    let k_hash = sha512_slices(&[&r_encoded, &public_key, message]);
    let k_scalar = reduce_mod_l(&k_hash);
    let s_scalar = scalar_muladd_mod_l(&k_scalar, &a_scalar, &r_scalar);

    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_encoded);
    sig[32..64].copy_from_slice(&s_scalar);
    sig
}

/// Verifies an RFC 8032 Ed25519 `signature` over `message` against `public_key`.
#[must_use]
pub fn ed25519_verify(public_key: &[u8; 32], message: &[u8], signature: &[u8; 64]) -> bool {
    let Some(a_point) = ExtPoint::decode(public_key) else {
        return false;
    };
    let mut r_bytes = [0u8; 32];
    r_bytes.copy_from_slice(&signature[..32]);
    let Some(r_point) = ExtPoint::decode(&r_bytes) else {
        return false;
    };
    let mut s_bytes = [0u8; 32];
    s_bytes.copy_from_slice(&signature[32..64]);
    if !lt_le_32(&s_bytes, &L_BYTES) {
        return false;
    }

    let k_hash = sha512_slices(&[&r_bytes, public_key, message]);
    let k_scalar = reduce_mod_l(&k_hash);

    let lhs = ExtPoint::basepoint().scalar_mul(&s_bytes).encode();
    let rhs = r_point.add(a_point.scalar_mul(&k_scalar)).encode();
    lhs == rhs
}

/// Encodes `bytes` as a lowercase hexadecimal string (exempt from entropy guard high-entropy rules).
#[must_use]
pub fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 0x0f)]));
    }
    out
}

/// Decodes an exact-length lowercase or uppercase hexadecimal string into `[u8; N]`.
#[must_use]
pub fn decode_hex_fixed<const N: usize>(hex: &str) -> Option<[u8; N]> {
    if hex.len() != N * 2 || !hex.is_ascii() {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
#[path = "ed25519_tests.rs"]
mod tests;
