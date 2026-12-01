// [cite:pure_coding]
//! Extension fields $\mathbb{F}_{p^m} \cong \mathbb{F}_p\[x\]/(f(x))$ (`GfExtField`) and fast binary
//! Galois extension scalars $\mathbb{F}_{2^m}$ (`Gf2m<M, POLY>`).

use crate::error::{CodingError, CodingResult};
use crate::gf_poly::{poly_div_rem, poly_mul, poly_trim_len};
use crate::gf_prime::{FiniteField, GfPrime};
use core::fmt;
use core::ops::{Add, Mul, Neg, Sub};

/// Element of $\mathbb{F}_{p^m} \cong \mathbb{F}_p\[x\]/(f(x))$ stored as $c_0 + c_1 x + \dots + c_{M-1} x^{M-1}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GfExtElem<const P: u32, const M: usize> {
    /// Polynomial basis coordinates in $\mathbb{F}_p$.
    pub coeffs: [GfPrime<P>; M],
}

impl<const P: u32, const M: usize> GfExtElem<P, M> {
    /// Additive identity $0 \in \mathbb{F}_{p^m}$.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            coeffs: [GfPrime::new(0); M],
        }
    }

    /// Multiplicative identity $1 \in \mathbb{F}_{p^m}$ ($M \ge 1$).
    #[must_use]
    pub fn one() -> Self {
        let mut coeffs = [GfPrime::new(0); M];
        if M > 0 {
            coeffs[0] = GfPrime::new(1);
        }
        Self { coeffs }
    }
}

/// Extension field context $\mathbb{F}_{p^m} = \mathbb{F}_p\[x\]/(f(x))$ defined by a monic degree-$M$
/// irreducible polynomial $f(x) = x^M + \sum_{i=0}^{M-1} m_i x^i$ ($1 \le M \le 8$).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GfExtField<const P: u32, const M: usize> {
    lower_modulus: [GfPrime<P>; M],
}

impl<const P: u32, const M: usize> GfExtField<P, M> {
    /// Constructs $\mathbb{F}_{p^m}$ after verifying $1 \le M \le 8$, $P \ge 2$, and irreducibility of
    /// $f(x) = x^M + \sum_{i=0}^{M-1} \text{lower\_modulus}\[i\] x^i$ via Rabin's test / root-divisor check.
    pub fn new(lower_modulus: [GfPrime<P>; M]) -> CodingResult<Self> {
        if !(1..=8).contains(&M) || P < 2 {
            return Err(CodingError::InvalidModulusPolynomial);
        }
        let field = Self { lower_modulus };
        if !field.verify_irreducible()? {
            return Err(CodingError::InvalidModulusPolynomial);
        }
        Ok(field)
    }

    fn full_modulus(&self) -> [GfPrime<P>; 10] {
        let mut f = [GfPrime::new(0); 10];
        f[..M].copy_from_slice(&self.lower_modulus);
        f[M] = GfPrime::new(1);
        f
    }

    fn verify_irreducible(&self) -> CodingResult<bool> {
        if M == 1 {
            return Ok(true);
        }
        let f = self.full_modulus();
        let mut x_pow = GfExtElem::zero();
        if M > 1 {
            x_pow.coeffs[1] = GfPrime::new(1);
        }
        let x_elem = x_pow;
        for deg in 1..=(M / 2) {
            x_pow = self.pow(x_elem, u64::from(P).pow(deg as u32))?;
            let mut diff = [GfPrime::new(0); 18];
            diff[..M].copy_from_slice(&x_pow.coeffs);
            diff[1] = diff[1] - GfPrime::new(1);
            let mut g = [GfPrime::new(0); 18];
            let glen = crate::gf_poly::poly_gcd::<GfPrime<P>, 18>(&f[..=M], &diff[..M], &mut g)?;
            if glen > 1 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Addition in $\mathbb{F}_{p^m}$.
    #[must_use]
    pub fn add(&self, a: GfExtElem<P, M>, b: GfExtElem<P, M>) -> GfExtElem<P, M> {
        let mut coeffs = [GfPrime::new(0); M];
        for (i, slot) in coeffs.iter_mut().enumerate().take(M) {
            *slot = a.coeffs[i] + b.coeffs[i];
        }
        GfExtElem { coeffs }
    }

    /// Subtraction in $\mathbb{F}_{p^m}$.
    #[must_use]
    pub fn sub(&self, a: GfExtElem<P, M>, b: GfExtElem<P, M>) -> GfExtElem<P, M> {
        let mut coeffs = [GfPrime::new(0); M];
        for (i, slot) in coeffs.iter_mut().enumerate().take(M) {
            *slot = a.coeffs[i] - b.coeffs[i];
        }
        GfExtElem { coeffs }
    }

    /// Multiplication $a(x) b(x) \bmod f(x)$ in $\mathbb{F}_{p^m}$.
    pub fn mul(&self, a: GfExtElem<P, M>, b: GfExtElem<P, M>) -> CodingResult<GfExtElem<P, M>> {
        let mut prod = [GfPrime::new(0); 18];
        let mut quot = [GfPrime::new(0); 18];
        let mut rem = [GfPrime::new(0); 18];
        let plen = poly_mul(&a.coeffs, &b.coeffs, &mut prod)?;
        let f = self.full_modulus();
        let (_, rlen) = poly_div_rem(&prod[..plen], &f[..=M], &mut quot, &mut rem)?;
        let mut coeffs = [GfPrime::new(0); M];
        coeffs[..rlen].copy_from_slice(&rem[..rlen]);
        Ok(GfExtElem { coeffs })
    }

    /// Exponentiation $a^e$ in $\mathbb{F}_{p^m}$.
    pub fn pow(&self, mut base: GfExtElem<P, M>, mut exp: u64) -> CodingResult<GfExtElem<P, M>> {
        let mut acc = GfExtElem::one();
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = self.mul(acc, base)?;
            }
            base = self.mul(base, base)?;
            exp >>= 1;
        }
        Ok(acc)
    }

    /// Multiplicative inverse $a^{p^m - 2}$ in $\mathbb{F}_{p^m}$ for $a \ne 0$.
    pub fn inv(&self, a: GfExtElem<P, M>) -> CodingResult<GfExtElem<P, M>> {
        if poly_trim_len(&a.coeffs) == 0 {
            return Err(CodingError::DivisionByZero);
        }
        let order = u64::from(P)
            .checked_pow(M as u32)
            .ok_or(CodingError::InvalidModulusPolynomial)?;
        self.pow(a, order - 2)
    }
}

/// Binary Galois extension scalar in $\mathbb{F}_{2^M} \cong \mathbb{F}_2\[x\]/(\text{POLY})$ ($1 \le M \le 15$).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Gf2m<const M: usize, const POLY: u32>(u16);

/// Quaternary field $\mathbb{F}_4 = \mathbb{F}_2\[x\]/(x^2 + x + 1)$.
pub type Gf4 = Gf2m<2, 0b111>;
/// Octal field $\mathbb{F}_8 = \mathbb{F}_2\[x\]/(x^3 + x + 1)$.
pub type Gf8 = Gf2m<3, 0b1011>;
/// Hexadecimal Galois field $\mathbb{F}_{16} = \mathbb{F}_2\[x\]/(x^4 + x + 1)$ (primitive $\alpha = x = 2$).
pub type Gf16 = Gf2m<4, 0b10011>;
/// Binary byte field $\mathbb{F}_{256} = \mathbb{F}_2\[x\]/(x^8 + x^4 + x^3 + x^2 + 1)$ (primitive $\alpha = x = 2$).
pub type Gf256Prim = Gf2m<8, 0x11D>;

impl<const M: usize, const POLY: u32> fmt::Debug for Gf2m<M, POLY> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Gf(2^{M})({:#x})", self.0)
    }
}

impl<const M: usize, const POLY: u32> Gf2m<M, POLY> {
    const MASK: u16 = if M >= 16 { 0xFFFF } else { (1u16 << M) - 1 };

    /// Masks `bits` into the canonical $M$-bit polynomial representation.
    #[must_use]
    pub const fn new(bits: u16) -> Self {
        Self(bits & Self::MASK)
    }

    /// Underlying $M$-bit polynomial representation.
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0
    }
}

impl<const M: usize, const POLY: u32> FiniteField for Gf2m<M, POLY> {
    const ZERO: Self = Self(0);
    const ONE: Self = Self(1);
    const CHARACTERISTIC: usize = 2;

    #[inline]
    fn gf_add(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }

    #[inline]
    fn gf_sub(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }

    #[inline]
    fn gf_neg(self) -> Self {
        self
    }

    fn gf_mul(self, rhs: Self) -> Self {
        let mut a = u32::from(self.0);
        let mut b = u32::from(rhs.0);
        let mut acc = 0u32;
        let top_bit = 1u32 << M;
        for _ in 0..M {
            if (b & 1) != 0 {
                acc ^= a;
            }
            a <<= 1;
            if (a & top_bit) != 0 {
                a ^= POLY;
            }
            b >>= 1;
        }
        Self((acc as u16) & Self::MASK)
    }

    fn gf_inv(self) -> CodingResult<Self> {
        if self.0 == 0 || M == 0 || M > 15 {
            return Err(CodingError::DivisionByZero);
        }
        let exp = (1u64 << M) - 2;
        Ok(self.gf_pow(exp))
    }
}

impl<const M: usize, const POLY: u32> Add for Gf2m<M, POLY> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.gf_add(rhs)
    }
}

impl<const M: usize, const POLY: u32> Sub for Gf2m<M, POLY> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self.gf_sub(rhs)
    }
}

impl<const M: usize, const POLY: u32> Mul for Gf2m<M, POLY> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.gf_mul(rhs)
    }
}

impl<const M: usize, const POLY: u32> Neg for Gf2m<M, POLY> {
    type Output = Self;
    fn neg(self) -> Self {
        self
    }
}
