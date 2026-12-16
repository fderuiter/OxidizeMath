//! Univariate polynomial division, pseudo-division, and Euclidean GCD over rings and fields.

// [cite:advanced_linear_algebra]

use super::subresultant::{ibig_gcd, try_ring_gcd_via_ibig};
use crate::pure_math::algebra::polynomial::Polynomial;
use crate::pure_math::algebra::traits::{EuclideanDomain, Field, Ring};
use math_commons::error::MathError;

#[verified_engine::verified]
fn ring_from_usize<T: Ring>(mut n: usize) -> T {
    let mut acc = T::zero();
    let mut base = T::one();
    while n > 0 {
        if n & 1 == 1 {
            acc += base.clone();
        }
        n >>= 1;
        if n > 0 {
            base = base.clone() + base;
        }
    }
    acc
}

#[verified_engine::verified]
fn scalar_euclid_gcd<T: EuclideanDomain>(mut a: T, mut b: T) -> T {
    if let (Some(ia), Some(ib)) = (a.to_ibig(), b.to_ibig()) {
        let g = ibig_gcd(ia, ib);
        if let Some(narrow) = T::from_ibig(&g) {
            return narrow;
        }
        return a;
    }
    while !b.is_zero() {
        let r = a % b.clone();
        a = b;
        b = r;
    }
    a.abs_canonical()
}

impl<T: Ring> Polynomial<T> {
    /// Returns `true` if `self` is the identically zero polynomial ($\deg(0) = -\infty$).
    #[must_use]
    #[verified_engine::verified]
    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// Returns a reference to the leading non-zero coefficient, or `None` for the zero polynomial.
    #[must_use]
    #[verified_engine::verified]
    pub fn leading_coeff(&self) -> Option<&T> {
        self.coeffs.last()
    }

    /// Computes the formal algebraic derivative $p'(x) = \sum_{k=1}^n k c_k x^{k-1}$ over any [`Ring`].
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn formal_derivative(&self) -> Self {
        if self.coeffs.len() <= 1 {
            return Self::zero();
        }
        let mut out = Vec::with_capacity(self.coeffs.len() - 1);
        for (k, c) in self.coeffs.iter().enumerate().skip(1) {
            out.push(ring_from_usize::<T>(k) * c.clone());
        }
        Self::new(out)
    }

    /// Exact polynomial division by a **monic** divisor $b(x)$ ($\text{lc}(b) = 1$) over any [`Ring`].
    ///
    /// # Mathematical Formulation
    /// Computes $(q, r) \in R\[x\]^2$ satisfying $a(x) = q(x)b(x) + r(x)$ with $\deg(r) < \deg(b)$.
    ///
    /// # Errors
    /// Returns [`MathError::NumericalError`] if `divisor` is zero or its leading coefficient is not $1_R$.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn monic_div_rem(&self, divisor: &Self) -> Result<(Self, Self), MathError> {
        let Some(lc) = divisor.leading_coeff() else {
            return Err(MathError::NumericalError {
                reason: "polynomial division by zero",
            });
        };
        if *lc != T::one() {
            return Err(MathError::NumericalError {
                reason: "monic_div_rem requires a monic divisor",
            });
        }
        let deg_b = divisor.coeffs.len() - 1;
        if self.coeffs.len() <= deg_b {
            return Ok((Self::zero(), self.clone()));
        }
        let mut rem = self.coeffs.clone();
        let q_len = self.coeffs.len() - deg_b;
        let mut quot = vec![T::zero(); q_len];
        for shift in (0..q_len).rev() {
            let coeff = rem[shift + deg_b].clone();
            if !coeff.is_zero() {
                quot[shift] = coeff.clone();
                for j in 0..=deg_b {
                    rem[shift + j] -= coeff.clone() * divisor.coeffs[j].clone();
                }
            }
        }
        Ok((Self::new(quot), Self::new(rem)))
    }

    /// Fraction-free pseudo-division over an arbitrary commutative [`Ring`].
    ///
    /// # Mathematical Formulation
    /// Returns $(q, r, s)$ where $s = \text{lc}(b)^{\max(0, \deg(a) - \deg(b) + 1)}$ such that
    /// $s \cdot a(x) = q(x)b(x) + r(x)$ and $\deg(r) < \deg(b)$.
    ///
    /// # Errors
    /// Returns [`MathError::NumericalError`] if `divisor` is the zero polynomial.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn pseudo_div_rem(&self, divisor: &Self) -> Result<(Self, Self, T), MathError> {
        let Some(lc_b) = divisor.leading_coeff() else {
            return Err(MathError::NumericalError {
                reason: "polynomial division by zero",
            });
        };
        let deg_b = divisor.coeffs.len() - 1;
        if self.coeffs.len() <= deg_b {
            return Ok((Self::zero(), self.clone(), T::one()));
        }
        let steps = self.coeffs.len() - deg_b;
        let mut rem = self.clone();
        let mut quot = Self::zero();
        let mut scale = T::one();
        for k in (0..steps).rev() {
            let lead = rem.coeffs.get(deg_b + k).cloned().unwrap_or_else(T::zero);
            rem = rem.scale(lc_b);
            quot = quot.scale(lc_b);
            scale *= lc_b.clone();
            if !lead.is_zero() {
                let mut term_coeffs = vec![T::zero(); k + 1];
                term_coeffs[k] = lead;
                let term = Self::new(term_coeffs);
                rem -= &term * divisor;
                quot += term;
            }
        }
        Ok((quot, rem, scale))
    }
}

impl<T: EuclideanDomain> Polynomial<T> {
    /// Exact polynomial division with remainder over a [`EuclideanDomain`] when each leading reduction step divides cleanly.
    ///
    /// # Errors
    /// Returns [`MathError::NumericalError`] if `divisor` is zero or if an intermediate leading coefficient is not divisible by $\text{lc}(b)$.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn ring_div_rem(&self, divisor: &Self) -> Result<(Self, Self), MathError> {
        let Some(lc_b) = divisor.leading_coeff() else {
            return Err(MathError::NumericalError {
                reason: "polynomial division by zero",
            });
        };
        let deg_b = divisor.coeffs.len() - 1;
        if self.coeffs.len() <= deg_b {
            return Ok((Self::zero(), self.clone()));
        }
        let mut rem = self.coeffs.clone();
        let q_len = self.coeffs.len() - deg_b;
        let mut quot = vec![T::zero(); q_len];
        for shift in (0..q_len).rev() {
            let lead = rem[shift + deg_b].clone();
            if !lead.is_zero() {
                if !(lead.clone() % lc_b.clone()).is_zero() {
                    return Err(MathError::NumericalError {
                        reason: "non-exact leading coefficient division in polynomial ring",
                    });
                }
                let q_coeff = lead / lc_b.clone();
                quot[shift] = q_coeff.clone();
                for j in 0..=deg_b {
                    rem[shift + j] -= q_coeff.clone() * divisor.coeffs[j].clone();
                }
            }
        }
        Ok((Self::new(quot), Self::new(rem)))
    }

    /// Scalar content $\text{cont}(p) = \gcd(c_0, c_1, \dots, c_n) \ge 0$ over a [`EuclideanDomain`].
    #[must_use]
    #[verified_engine::verified]
    pub fn content(&self) -> T {
        let mut g = T::zero();
        for c in &self.coeffs {
            if !c.is_zero() {
                g = if g.is_zero() {
                    c.abs_canonical()
                } else {
                    scalar_euclid_gcd(g, c.clone())
                };
            }
        }
        g
    }

    /// Primitive part $\text{pp}(p) = p / \text{cont}(p)$ over a [`EuclideanDomain`].
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn primitive_part(&self) -> Self {
        let cont = self.content();
        if cont.is_zero() {
            return Self::zero();
        }
        let coeffs = self
            .coeffs
            .iter()
            .map(|c| c.clone() / cont.clone())
            .collect();
        Self::new(coeffs)
    }

    /// Greatest common divisor in $D\[x\]$ for a [`EuclideanDomain`] $D$ via subresultant PRS.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn ring_gcd(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        if let Some(exact) = try_ring_gcd_via_ibig(self, other) {
            return exact;
        }
        let c_gcd = scalar_euclid_gcd(self.content(), other.content());
        let mut a = self.primitive_part();
        let mut b = other.primitive_part();
        if a.coeffs.len() < b.coeffs.len() {
            std::mem::swap(&mut a, &mut b);
        }
        while !b.is_zero() {
            let Ok((_, r, _)) = a.pseudo_div_rem(&b) else {
                break;
            };
            a = b;
            b = r.primitive_part();
        }
        a.primitive_part().scale(&c_gcd)
    }
}

impl<T: Field> Polynomial<T> {
    /// Normalizes a non-zero polynomial over a [`Field`] so its leading coefficient equals $1_F$.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn make_monic(&self) -> Self {
        let Some(lc) = self.leading_coeff() else {
            return Self::zero();
        };
        let coeffs = self.coeffs.iter().map(|c| c.clone() / lc.clone()).collect();
        Self::new(coeffs)
    }

    /// Euclidean division with remainder over a [`Field`]: $a(x) = q(x)b(x) + r(x)$, $\deg(r) < \deg(b)$.
    ///
    /// # Errors
    /// Returns [`MathError::NumericalError`] if `divisor` is the zero polynomial.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn div_rem(&self, divisor: &Self) -> Result<(Self, Self), MathError> {
        let Some(lc_b) = divisor.leading_coeff() else {
            return Err(MathError::NumericalError {
                reason: "polynomial division by zero",
            });
        };
        let deg_b = divisor.coeffs.len() - 1;
        if self.coeffs.len() <= deg_b {
            return Ok((Self::zero(), self.clone()));
        }
        let mut rem = self.coeffs.clone();
        let q_len = self.coeffs.len() - deg_b;
        let mut quot = vec![T::zero(); q_len];
        for shift in (0..q_len).rev() {
            let lead = rem[shift + deg_b].clone();
            if !lead.is_zero() {
                let q_coeff = lead / lc_b.clone();
                quot[shift] = q_coeff.clone();
                for j in 0..=deg_b {
                    rem[shift + j] -= q_coeff.clone() * divisor.coeffs[j].clone();
                }
            }
        }
        Ok((Self::new(quot), Self::new(rem)))
    }

    /// Monic Euclidean greatest common divisor $\gcd(a, b)$ over a [`Field`].
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn gcd(&self, other: &Self) -> Self {
        let mut a = self.clone();
        let mut b = other.clone();
        while !b.is_zero() {
            let Ok((_, r)) = a.div_rem(&b) else {
                break;
            };
            a = b;
            b = r;
        }
        a.make_monic()
    }

    /// Extended Euclidean algorithm over a [`Field`], returning monic $(g, s, t)$ with $s a + t b = g$.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn extended_gcd(&self, other: &Self) -> (Self, Self, Self) {
        let (mut old_r, mut r) = (self.clone(), other.clone());
        let (mut old_s, mut s) = (Self::one(), Self::zero());
        let (mut old_t, mut t) = (Self::zero(), Self::one());
        while !r.is_zero() {
            let Ok((q, rem)) = old_r.div_rem(&r) else {
                break;
            };
            old_r = r;
            r = rem;
            let next_s = &old_s - &(&q * &s);
            old_s = s;
            s = next_s;
            let next_t = &old_t - &(&q * &t);
            old_t = t;
            t = next_t;
        }
        if let Some(lc) = old_r.leading_coeff().cloned() {
            let inv = T::one() / lc;
            (old_r.scale(&inv), old_s.scale(&inv), old_t.scale(&inv))
        } else {
            (old_r, old_s, old_t)
        }
    }
}

impl Polynomial<f64> {
    /// Monic Euclidean greatest common divisor over $\mathbb{R}\[x\]$ delegating to
    /// [`engine_symbolic::poly::gcd::poly_gcd_into`].
    ///
    /// # Examples
    /// ```
    /// use pure_math::pure_math::algebra::polynomial::Polynomial;
    ///
    /// let a = Polynomial::new(vec![-1.0, 0.0, 1.0]); // x^2 - 1
    /// let b = Polynomial::new(vec![1.0, -2.0, 1.0]); // (x - 1)^2
    /// let g = a.gcd_real(&b, 1e-12);
    /// assert_eq!(g.degree(), Some(1));
    /// assert!((g.coeffs[0] + 1.0).abs() < 1e-10);
    /// assert!((g.coeffs[1] - 1.0).abs() < 1e-10);
    /// ```
    // [cite:engine_symbolic]
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn gcd_real(&self, other: &Self, tol: f64) -> Self {
        let max_len = self.coeffs.len().max(other.coeffs.len()).max(1);
        let bytes = engine_symbolic::poly::gcd::poly_gcd_workspace_bytes::<f64>(max_len);
        let Ok(mut arena) = math_memory::OwnedByteArena::try_with_capacity(bytes) else {
            return self.gcd(other);
        };
        let mut gcd_out = vec![0.0_f64; max_len];
        match engine_symbolic::poly::gcd::poly_gcd_into(
            &self.coeffs,
            &other.coeffs,
            &mut gcd_out,
            tol,
            &mut arena,
        ) {
            Ok(len) => Self::new(gcd_out[..len].to_vec()),
            Err(_) => self.gcd(other),
        }
    }

    /// Extended Euclidean algorithm over $\mathbb{R}\[x\]$ returning monic $(g, s, t)$ with
    /// $s a + t b = g$, delegating to [`engine_symbolic::poly::gcd::poly_extended_gcd_into`].
    // [cite:engine_symbolic]
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn extended_gcd_real(&self, other: &Self, tol: f64) -> (Self, Self, Self) {
        let max_len = self.coeffs.len().max(other.coeffs.len()).max(1);
        let cap = self.coeffs.len() + other.coeffs.len() + 2;
        let bytes = engine_symbolic::poly::gcd::poly_gcd_workspace_bytes::<f64>(max_len);
        let Ok(mut arena) = math_memory::OwnedByteArena::try_with_capacity(bytes) else {
            return self.extended_gcd(other);
        };
        let mut g_out = vec![0.0_f64; cap];
        let mut s_out = vec![0.0_f64; cap];
        let mut t_out = vec![0.0_f64; cap];
        match engine_symbolic::poly::gcd::poly_extended_gcd_into(
            &self.coeffs,
            &other.coeffs,
            &mut g_out,
            &mut s_out,
            &mut t_out,
            tol,
            &mut arena,
        ) {
            Ok((ng, ns, nt)) => (
                Self::new(g_out[..ng].to_vec()),
                Self::new(s_out[..ns].to_vec()),
                Self::new(t_out[..nt].to_vec()),
            ),
            Err(_) => self.extended_gcd(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::pure_math::algebra::{Fp, Polynomial};

    #[test]
    fn field_div_rem_and_bezout_gcd_over_fp7() {
        // (x + 2)(x + 3) = x^2 + 5x + 6, (x + 2)(x + 5) = x^2 + 0x + 3 mod 7
        let p = Polynomial::new(vec![Fp::<7>::new(6), Fp::<7>::new(5), Fp::<7>::new(1)]);
        let q = Polynomial::new(vec![Fp::<7>::new(3), Fp::<7>::new(0), Fp::<7>::new(1)]);
        let (g, s, t) = p.extended_gcd(&q);
        assert_eq!(g, Polynomial::new(vec![Fp::<7>::new(2), Fp::<7>::new(1)]));
        assert_eq!(&(&s * &p) + &(&t * &q), g);
    }

    #[test]
    fn ring_div_rem_pseudo_div_and_primitive_gcd_over_i64() {
        // p = 2*(x - 1)*(2x + 3) = 4x^2 + 2x - 6, q = 2*(x - 1)*(x + 2) = 2x^2 + 2x - 4
        let p = Polynomial::new(vec![-6_i64, 2, 4]);
        let q = Polynomial::new(vec![-4_i64, 2, 2]);
        let (quot, rem) = p.ring_div_rem(&q).expect("exact leading division");
        assert_eq!(&(&quot * &q) + &rem, p);

        let (pq, pr, scale) = p.pseudo_div_rem(&Polynomial::new(vec![1_i64, 3])).unwrap();
        assert_eq!(
            p.scale(&scale),
            &(&pq * &Polynomial::new(vec![1_i64, 3])) + &pr
        );

        let g = p.ring_gcd(&q);
        assert_eq!(g.degree(), Some(1));
        assert!(g == Polynomial::new(vec![-2_i64, 2]) || g == Polynomial::new(vec![2_i64, -2]));
    }

    #[test]
    fn ring_gcd_high_degree_i64_no_overflow_and_nonnegative_content() {
        // Common factor: x^2 + 3x - 5
        let common = Polynomial::new(vec![-5_i64, 3, 1]);
        let a = &common * &Polynomial::new(vec![7_i64, -11, 13, -5, 3]);
        let b = &common * &Polynomial::new(vec![-3_i64, 5, -7, 11, 2]);
        let g = a.ring_gcd(&b);
        assert_eq!(g, common);

        // Content must be non-negative and handle i64::MIN without overflowing
        let neg_poly = Polynomial::new(vec![-6_i64, -12, -18]);
        assert_eq!(neg_poly.content(), 6);
        let min_poly = Polynomial::new(vec![i64::MIN, 4_i64]);
        assert_eq!(min_poly.content(), 4);
    }

    #[test]
    fn real_poly_gcd_and_extended_gcd_delegate_to_engine_symbolic() {
        // (x - 2)(x + 1) = x^2 - x - 2, (x - 2)(x - 3) = x^2 - 5x + 6 => gcd = x - 2
        let a = Polynomial::new(vec![-2.0_f64, -1.0, 1.0]);
        let b = Polynomial::new(vec![6.0_f64, -5.0, 1.0]);
        let g = a.gcd_real(&b, 1e-12);
        assert_eq!(g.degree(), Some(1));
        assert!((g.coeffs[0] + 2.0).abs() < 1e-10 && (g.coeffs[1] - 1.0).abs() < 1e-10);

        let (eg, s, t) = a.extended_gcd_real(&b, 1e-12);
        assert_eq!(eg.degree(), Some(1));
        let bezout = &(&s * &a) + &(&t * &b);
        for x in [-1.5_f64, 0.0, 2.0, 4.0] {
            assert!((bezout.eval(x) - eg.eval(x)).abs() < 1e-10);
        }
    }
}
