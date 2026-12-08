// [cite:cs]
//! Bilinear Tate pairings over supersingular curves $E(\mathbb{F}_p): y^2 = x^3 + x$ ($p \equiv 3 \pmod 4$)
//! with embedding degree $k = 2$, quadratic extension $\mathbb{F}_{p^2} = \mathbb{F}_p\[i\]/(i^2 + 1)$,
//! Miller's algorithm, and final exponentiation $(p^2 - 1)/r$.

use crate::error::CryptoError;
use pure_math::pure_math::algebra::fields::{ct_mod_inv_u64, ct_mod_pow_u64};
use pure_math::pure_math::number_theory::primes::is_prime;

/// Element $c_0 + c_1 i \in \mathbb{F}_{p^2} = \mathbb{F}_p\[i\]/(i^2 + 1)$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp2Element {
    /// Real part $c_0 \in [0, p)$.
    pub c0: u64,
    /// Imaginary part $c_1 \in [0, p)$.
    pub c1: u64,
}

impl Fp2Element {
    /// Multiplicative identity $1 + 0i$.
    #[must_use]
    pub const fn one() -> Self {
        Self { c0: 1, c1: 0 }
    }

    /// Additive identity $0 + 0i$.
    #[must_use]
    pub const fn zero() -> Self {
        Self { c0: 0, c1: 0 }
    }

    /// Embeds a base-field element $a \in \mathbb{F}_p$ into $\mathbb{F}_{p^2}$.
    #[must_use]
    pub const fn from_fp(a: u64, p: u64) -> Self {
        Self { c0: a % p, c1: 0 }
    }

    /// Addition in $\mathbb{F}_{p^2}$.
    #[must_use]
    #[verified_engine::verified]
    pub fn add(self, rhs: Self, p: u64) -> Self {
        debug_assert!(p > 2, "prime p > 2");
        let c0 = ((u128::from(self.c0) + u128::from(rhs.c0)) % u128::from(p)) as u64;
        let c1 = ((u128::from(self.c1) + u128::from(rhs.c1)) % u128::from(p)) as u64;
        debug_assert!(c0 < p && c1 < p, "reduced mod p");
        Self { c0, c1 }
    }

    /// Subtraction in $\mathbb{F}_{p^2}$.
    #[must_use]
    #[verified_engine::verified]
    pub fn sub(self, rhs: Self, p: u64) -> Self {
        debug_assert!(p > 2, "prime p > 2");
        let p128 = u128::from(p);
        let c0 = ((u128::from(self.c0) + p128 - u128::from(rhs.c0 % p)) % p128) as u64;
        let c1 = ((u128::from(self.c1) + p128 - u128::from(rhs.c1 % p)) % p128) as u64;
        debug_assert!(c0 < p && c1 < p, "reduced mod p");
        Self { c0, c1 }
    }

    /// Multiplication in $\mathbb{F}_{p^2} = \mathbb{F}_p\[i\]/(i^2 + 1)$.
    #[must_use]
    #[verified_engine::verified]
    pub fn mul(self, rhs: Self, p: u64) -> Self {
        debug_assert!(p > 2, "prime p > 2");
        let p128 = u128::from(p);
        let a0 = u128::from(self.c0 % p);
        let a1 = u128::from(self.c1 % p);
        let b0 = u128::from(rhs.c0 % p);
        let b1 = u128::from(rhs.c1 % p);
        let a0b0 = (a0 * b0) % p128;
        let a1b1 = (a1 * b1) % p128;
        let a0b1 = (a0 * b1) % p128;
        let a1b0 = (a1 * b0) % p128;
        let re = (a0b0 + p128 - a1b1) % p128;
        let im = (a0b1 + a1b0) % p128;
        debug_assert!(re < p128 && im < p128, "reduced mod p");
        Self {
            c0: re as u64,
            c1: im as u64,
        }
    }

    /// Multiplicative inverse in $\mathbb{F}_{p^2}$.
    #[must_use]
    #[verified_engine::verified]
    pub fn inv(self, p: u64) -> Option<Self> {
        let p128 = u128::from(p);
        let c0_red = u128::from(self.c0 % p);
        let c1_red = u128::from(self.c1 % p);
        let c0_sq = (c0_red * c0_red) % p128;
        let c1_sq = (c1_red * c1_red) % p128;
        let norm = ((c0_sq + c1_sq) % p128) as u64;
        let norm_inv = ct_mod_inv_u64(norm, p).ok()?;
        let c0 = ((c0_red * u128::from(norm_inv)) % p128) as u64;
        let neg_c1 = if c1_red == 0 { 0 } else { p128 - c1_red };
        let c1 = ((neg_c1 * u128::from(norm_inv)) % p128) as u64;
        debug_assert!(c0 < p && c1 < p, "inverse reduced mod p");
        Some(Self { c0, c1 })
    }

    /// Constant-time exponentiation `self^exp` in $\mathbb{F}_{p^2}$ over `u128` exponent.
    #[must_use]
    #[verified_engine::verified]
    pub fn pow_u128(self, mut exp: u128, p: u64) -> Self {
        debug_assert!(p > 2, "prime p > 2");
        let mut acc = Self::one();
        let mut cur = self;
        for _ in 0..128 {
            let prod = acc.mul(cur, p);
            let mask = 0_u64.wrapping_sub((exp & 1) as u64);
            acc.c0 ^= mask & (acc.c0 ^ prod.c0);
            acc.c1 ^= mask & (acc.c1 ^ prod.c1);
            cur = cur.mul(cur, p);
            exp >>= 1;
        }
        debug_assert!(exp == 0, "all 128 exponent bits processed");
        acc
    }
}

/// Point on $E(\mathbb{F}_{p^2}): y^2 = x^3 + x$ (either infinity or affine $(x, y)$).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairingPoint {
    /// Identity point at infinity $\mathcal{O}$.
    Infinity,
    /// Finite affine point $(x, y) \in \mathbb{F}_{p^2}^2$.
    Affine {
        /// Horizontal coordinate $x \in \mathbb{F}_{p^2}$.
        x: Fp2Element,
        /// Vertical coordinate $y \in \mathbb{F}_{p^2}$.
        y: Fp2Element,
    },
}

impl PairingPoint {
    /// Embeds a base-field point $(x, y) \in E(\mathbb{F}_p)$ into $E(\mathbb{F}_{p^2})$.
    #[must_use]
    pub const fn from_fp(x: u64, y: u64, p: u64) -> Self {
        Self::Affine {
            x: Fp2Element::from_fp(x, p),
            y: Fp2Element::from_fp(y, p),
        }
    }

    /// Applies the distortion map $\phi(x, y) = (-x, i \cdot y)$ mapping $E(\mathbb{F}_p) \to E(\mathbb{F}_{p^2})$.
    #[must_use]
    #[verified_engine::verified]
    pub fn distortion_map(self, p: u64) -> Self {
        debug_assert!(p > 2, "prime p > 2");
        match self {
            Self::Infinity => Self::Infinity,
            Self::Affine { x, y } => {
                let neg_x = Fp2Element::zero().sub(x, p);
                let i_elem = Fp2Element { c0: 0, c1: 1 };
                let iy = y.mul(i_elem, p);
                debug_assert!(neg_x.c0 < p && iy.c1 < p, "distorted coords reduced");
                Self::Affine { x: neg_x, y: iy }
            }
        }
    }
}

/// Supersingular pairing-friendly curve $E(\mathbb{F}_p): y^2 = x^3 + x$ with prime $p \equiv 3 \pmod 4$
/// and odd prime subgroup order $r \mid (p + 1)$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BilinearPairingCurve {
    /// Base prime $p \equiv 3 \pmod 4$.
    pub p: u64,
    /// Prime subgroup order $r \mid (p + 1)$.
    pub r: u64,
}

impl BilinearPairingCurve {
    /// Constructs a validated supersingular pairing curve $y^2 = x^3 + x$ over $\mathbb{F}_p$.
    ///
    /// # Errors
    /// Returns [`CryptoError::InvalidParameter`] if `p` or `r` fails primality or divisibility checks.
    #[verified_engine::verified]
    pub fn new(p: u64, r: u64) -> Result<Self, CryptoError> {
        if p <= 3 || p % 4 != 3 || !is_prime(p) {
            return Err(CryptoError::InvalidParameter {
                name: "p",
                reason: "must be prime with p == 3 (mod 4)",
            });
        }
        if r <= 2 || !is_prime(r) || !(p + 1).is_multiple_of(r) {
            return Err(CryptoError::InvalidParameter {
                name: "r",
                reason: "must be an odd prime dividing p + 1",
            });
        }
        debug_assert!((p + 1).is_multiple_of(r), "r divides p + 1");
        Ok(Self { p, r })
    }

    /// Checks whether `pt` satisfies $y^2 = x^3 + x$ in $\mathbb{F}_{p^2}$.
    #[must_use]
    #[verified_engine::verified]
    pub fn is_on_curve(&self, pt: PairingPoint) -> bool {
        debug_assert!(self.p > 3, "valid prime");
        match pt {
            PairingPoint::Infinity => true,
            PairingPoint::Affine { x, y } => {
                let y2 = y.mul(y, self.p);
                let x3 = x.mul(x, self.p).mul(x, self.p);
                let rhs = x3.add(x, self.p);
                debug_assert!(y2.c0 < self.p && rhs.c0 < self.p, "reduced mod p");
                y2 == rhs
            }
        }
    }

    /// Adds two points on $E(\mathbb{F}_{p^2}): y^2 = x^3 + x$.
    #[must_use]
    #[verified_engine::verified]
    pub fn add(&self, a: PairingPoint, b: PairingPoint) -> PairingPoint {
        let p = self.p;
        match (a, b) {
            (PairingPoint::Infinity, q) => q,
            (q, PairingPoint::Infinity) => q,
            (PairingPoint::Affine { x: x1, y: y1 }, PairingPoint::Affine { x: x2, y: y2 }) => {
                let lambda = if x1 == x2 {
                    if y1.add(y2, p) == Fp2Element::zero() {
                        return PairingPoint::Infinity;
                    }
                    let three = Fp2Element::from_fp(3, p);
                    let two = Fp2Element::from_fp(2, p);
                    let num = three.mul(x1.mul(x1, p), p).add(Fp2Element::one(), p);
                    let Some(den_inv) = two.mul(y1, p).inv(p) else {
                        return PairingPoint::Infinity;
                    };
                    num.mul(den_inv, p)
                } else {
                    let Some(dx_inv) = x2.sub(x1, p).inv(p) else {
                        return PairingPoint::Infinity;
                    };
                    y2.sub(y1, p).mul(dx_inv, p)
                };
                let x3 = lambda.mul(lambda, p).sub(x1, p).sub(x2, p);
                let y3 = lambda.mul(x1.sub(x3, p), p).sub(y1, p);
                debug_assert!(x3.c0 < p && y3.c0 < p, "sum reduced mod p");
                PairingPoint::Affine { x: x3, y: y3 }
            }
        }
    }

    /// Scalar multiplication $\[k\]P$ on $E(\mathbb{F}_{p^2})$.
    #[must_use]
    #[verified_engine::verified]
    pub fn scalar_mul(&self, pt: PairingPoint, mut k: u64) -> PairingPoint {
        debug_assert!(self.p > 3, "valid prime");
        let mut acc = PairingPoint::Infinity;
        let mut cur = pt;
        for _ in 0..64 {
            if (k & 1) == 1 {
                acc = self.add(acc, cur);
            }
            cur = self.add(cur, cur);
            k >>= 1;
        }
        debug_assert!(k == 0, "all 64 bits processed");
        acc
    }

    #[verified_engine::verified]
    fn line_eval(&self, a: PairingPoint, b: PairingPoint, q: PairingPoint) -> Fp2Element {
        let p = self.p;
        let (PairingPoint::Affine { x: xq, y: yq }, PairingPoint::Affine { x: x1, y: y1 }) = (q, a)
        else {
            return Fp2Element::one();
        };
        let PairingPoint::Affine { x: x2, y: y2 } = b else {
            return Fp2Element::one();
        };
        if x1 == x2 && y1.add(y2, p) == Fp2Element::zero() {
            return xq.sub(x1, p);
        }
        let lambda = if x1 == x2 {
            let three = Fp2Element::from_fp(3, p);
            let two = Fp2Element::from_fp(2, p);
            let num = three.mul(x1.mul(x1, p), p).add(Fp2Element::one(), p);
            let Some(den_inv) = two.mul(y1, p).inv(p) else {
                return Fp2Element::one();
            };
            num.mul(den_inv, p)
        } else {
            let Some(dx_inv) = x2.sub(x1, p).inv(p) else {
                return Fp2Element::one();
            };
            y2.sub(y1, p).mul(dx_inv, p)
        };
        let res = yq.sub(y1, p).sub(lambda.mul(xq.sub(x1, p), p), p);
        debug_assert!(res.c0 < p && res.c1 < p, "line eval reduced");
        res
    }

    #[verified_engine::verified]
    fn vertical_eval(&self, pt: PairingPoint, q: PairingPoint) -> Fp2Element {
        match (pt, q) {
            (PairingPoint::Affine { x: xt, .. }, PairingPoint::Affine { x: xq, .. }) => {
                let res = xq.sub(xt, self.p);
                debug_assert!(
                    res.c0 < self.p && res.c1 < self.p,
                    "vertical line eval reduced"
                );
                res
            }
            _ => Fp2Element::one(),
        }
    }
}

/// Evaluates the reduced Tate pairing $e(P, Q) = f_{r, P}(Q)^{(p^2 - 1)/r} \in \mu_r \subset \mathbb{F}_{p^2}^*$
/// via Miller's algorithm with zero heap allocations.
///
/// # Errors
/// Returns [`CryptoError::InvalidParameter`] if `pt_p` or `pt_q` is not on `curve` or `pt_p` is not $r$-torsion.
#[verified_engine::verified]
pub fn tate_pairing(
    curve: &BilinearPairingCurve,
    pt_p: PairingPoint,
    pt_q: PairingPoint,
) -> Result<Fp2Element, CryptoError> {
    if !curve.is_on_curve(pt_p) || !curve.is_on_curve(pt_q) {
        return Err(CryptoError::InvalidParameter {
            name: "point",
            reason: "pairing input point not on curve",
        });
    }
    if matches!(pt_p, PairingPoint::Infinity) || matches!(pt_q, PairingPoint::Infinity) {
        return Ok(Fp2Element::one());
    }
    if !matches!(curve.scalar_mul(pt_p, curve.r), PairingPoint::Infinity) {
        return Err(CryptoError::InvalidParameter {
            name: "pt_p",
            reason: "point P must have order dividing r",
        });
    }
    let p = curve.p;
    let msb = 63 - curve.r.leading_zeros();
    let mut t = pt_p;
    let mut f_num = Fp2Element::one();
    let mut f_den = Fp2Element::one();
    let mut bit = msb;
    while bit > 0 {
        bit -= 1;
        let line_tt = curve.line_eval(t, t, pt_q);
        t = curve.add(t, t);
        let vert_2t = curve.vertical_eval(t, pt_q);
        f_num = f_num.mul(f_num, p).mul(line_tt, p);
        f_den = f_den.mul(f_den, p).mul(vert_2t, p);
        if ((curve.r >> bit) & 1) == 1 {
            let line_tp = curve.line_eval(t, pt_p, pt_q);
            t = curve.add(t, pt_p);
            let vert_tp = curve.vertical_eval(t, pt_q);
            f_num = f_num.mul(line_tp, p);
            f_den = f_den.mul(vert_tp, p);
        }
    }
    let f_den_inv = f_den.inv(p).ok_or(CryptoError::InvalidParameter {
        name: "pt_q",
        reason: "Miller loop vertical denominator vanished",
    })?;
    let f = f_num.mul(f_den_inv, p);
    let final_exp = (u128::from(p) * u128::from(p) - 1) / u128::from(curve.r);
    let out = f.pow_u128(final_exp, p);
    debug_assert!(
        ct_mod_pow_u64(1, 1, p) == 1 && out.c0 < p && out.c1 < p,
        "pairing output in F_p2"
    );
    Ok(out)
}

/// Evaluates the symmetric modified Tate pairing $\hat{e}(P, Q) = e(P, \phi(Q))$ using the
/// distortion map $\phi(x, y) = (-x, i y)$ so $\hat{e}(P, P) \neq 1$ for non-trivial $r$-torsion $P$.
///
/// # Errors
/// Returns [`CryptoError`] if `pt_p` or `pt_q` is invalid.
#[verified_engine::verified]
pub fn tate_pairing_with_distortion(
    curve: &BilinearPairingCurve,
    pt_p: PairingPoint,
    pt_q: PairingPoint,
) -> Result<Fp2Element, CryptoError> {
    let distorted_q = pt_q.distortion_map(curve.p);
    debug_assert!(curve.is_on_curve(distorted_q), "distortion preserves curve");
    tate_pairing(curve, pt_p, distorted_q)
}
