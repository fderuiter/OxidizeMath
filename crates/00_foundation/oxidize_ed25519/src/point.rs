//! Constant-time extended twisted Edwards point arithmetic for Ed25519.

use crate::field::{FE_2D, FE_D, FE_SQRT_M1, Fe};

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

/// Point on the twisted Edwards curve `-x^2 + y^2 = 1 + d*x^2*y^2` in extended coordinates.
#[derive(Clone, Copy)]
pub(crate) struct ExtPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl ExtPoint {
    pub(crate) fn identity() -> Self {
        Self {
            x: Fe::ZERO,
            y: Fe::ONE,
            z: Fe::ONE,
            t: Fe::ZERO,
        }
    }

    pub(crate) fn basepoint() -> Self {
        Self {
            x: BASE_X,
            y: BASE_Y,
            z: Fe::ONE,
            t: BASE_X.mul(BASE_Y),
        }
    }

    /// Complete unified extended twisted Edwards point addition.
    pub(crate) fn add(self, rhs: Self) -> Self {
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

    /// Constant-time conditional swap of two points when `choice == 1`.
    fn ct_swap(a: &mut Self, b: &mut Self, choice: u8) {
        Fe::ct_swap(&mut a.x, &mut b.x, choice);
        Fe::ct_swap(&mut a.y, &mut b.y, choice);
        Fe::ct_swap(&mut a.z, &mut b.z, choice);
        Fe::ct_swap(&mut a.t, &mut b.t, choice);
    }

    /// Constant-time Montgomery ladder scalar multiplication `[scalar]self` with zero
    /// secret-dependent branches.
    pub(crate) fn scalar_mul(self, scalar: &[u8; 32]) -> Self {
        let mut r0 = Self::identity();
        let mut r1 = self;
        for byte_idx in (0..32).rev() {
            let byte = scalar[byte_idx];
            for bit_idx in (0..8).rev() {
                let bit = (byte >> bit_idx) & 1;
                Self::ct_swap(&mut r0, &mut r1, bit);
                r1 = r0.add(r1);
                r0 = r0.add(r0);
                Self::ct_swap(&mut r0, &mut r1, bit);
            }
        }
        r0
    }

    /// Cofactor-8 small-order torsion check: returns `true` iff `[8]self == identity`
    /// (covering the identity point and all 7 non-trivial order-2/4/8 torsion points).
    pub(crate) fn is_small_order(self) -> bool {
        let p2 = self.add(self);
        let p4 = p2.add(p2);
        let p8 = p4.add(p4);
        (p8.x.ct_eq(Fe::ZERO) & p8.y.ct_eq(p8.z)) == 1
    }

    /// Canonical 32-byte RFC 8032 compressed point encoding.
    pub(crate) fn encode(self) -> [u8; 32] {
        let recip = self.z.inv();
        let x = self.x.mul(recip);
        let y = self.y.mul(recip);
        let mut s = y.to_bytes();
        s[31] |= x.is_negative() << 7;
        s
    }

    /// Decodes a canonical 32-byte RFC 8032 compressed curve point.
    pub(crate) fn decode(bytes: &[u8; 32]) -> Option<Self> {
        let sign = bytes[31] >> 7;
        let y = Fe::from_bytes_canonical(bytes)?;
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = FE_D.mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p_minus_5_div_8());
        let vx2 = v.mul(x.sq());
        if vx2.ct_eq(u) == 0 {
            if vx2.ct_eq(u.neg()) == 1 {
                x = x.mul(FE_SQRT_M1);
            } else {
                return None;
            }
        }
        if x.ct_eq(Fe::ZERO) == 1 && sign == 1 {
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
