//! Rational prime-limit just-intonation intervals and comma analysis.

use crate::error::MusicTheoryError;
use verified_engine::verified;

/// A reduced positive rational frequency ratio $p / q \in \mathbb{Q}_{>0}$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrimeLimitRatio {
    /// Reduced positive numerator $p$.
    pub num: u128,
    /// Reduced positive denominator $q$.
    pub den: u128,
}

impl PrimeLimitRatio {
    /// Constructs a reduced positive rational ratio $p / q$.
    ///
    /// # Mathematical Formulation
    ///
    /// Given positive integers $p, q > 0$ with $g = \gcd(p, q)$, stores
    /// $(p/g, q/g)$.
    ///
    /// # Complexity & Allocation
    ///
    /// $O(\log \min(p, q))$ time via Euclid's algorithm, zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`MusicTheoryError::InvalidRatio`] when `num == 0` or `den == 0`.
    ///
    /// # Examples
    ///
    /// ```
    /// # use domain_analytics::__doctest_facade as oxidizemath;
    /// use oxidizemath::analytics::music_theory::PrimeLimitRatio;
    ///
    /// let fifth = PrimeLimitRatio::new(6, 4).unwrap();
    /// assert_eq!(fifth.num, 3);
    /// assert_eq!(fifth.den, 2);
    /// ```
    #[verified]
    pub fn new(num: u128, den: u128) -> Result<Self, MusicTheoryError> {
        if num == 0 || den == 0 {
            return Err(MusicTheoryError::InvalidRatio { num, den });
        }
        let g = gcd_u128(num, den);
        Ok(Self {
            num: num / g,
            den: den / g,
        })
    }

    /// Converts this ratio to a floating-point frequency multiplier $p / q$.
    #[must_use]
    pub fn as_f64(self) -> f64 {
        (self.num as f64) / (self.den as f64)
    }

    /// Converts this ratio to cents: $1200 \log_2(p / q)$.
    #[must_use]
    pub fn cents(self) -> f64 {
        1200.0 * self.as_f64().log2()
    }

    /// Returns the reciprocal ratio $q / p$.
    #[must_use]
    pub const fn inverse(self) -> Self {
        Self {
            num: self.den,
            den: self.num,
        }
    }

    /// Multiplies two reduced ratios, canceling cross-factors before multiplying
    /// to avoid intermediate overflow.
    ///
    /// # Errors
    ///
    /// Returns [`MusicTheoryError::Overflow`] if the reduced product exceeds
    /// `u128::MAX`.
    #[verified]
    pub fn checked_mul(self, rhs: Self) -> Result<Self, MusicTheoryError> {
        let g1 = gcd_u128(self.num, rhs.den);
        let g2 = gcd_u128(rhs.num, self.den);
        let num = (self.num / g1)
            .checked_mul(rhs.num / g2)
            .ok_or(MusicTheoryError::Overflow)?;
        let den = (self.den / g2)
            .checked_mul(rhs.den / g1)
            .ok_or(MusicTheoryError::Overflow)?;
        assert!(num > 0 && den > 0);
        Ok(Self { num, den })
    }

    /// Divides `self` by `rhs` via multiplication by `rhs.inverse()`.
    ///
    /// # Errors
    ///
    /// Returns [`MusicTheoryError::Overflow`] if the reduced quotient exceeds
    /// `u128::MAX`.
    #[verified]
    pub fn checked_div(self, rhs: Self) -> Result<Self, MusicTheoryError> {
        self.checked_mul(rhs.inverse())
    }

    /// Raises `self` to an integer power $k \in \mathbb{Z}$.
    ///
    /// # Errors
    ///
    /// Returns [`MusicTheoryError::Overflow`] if the result overflows `u128`.
    #[verified]
    pub fn checked_pow(self, exp: i32) -> Result<Self, MusicTheoryError> {
        let (mut base, mut e) = if exp < 0 {
            (self.inverse(), exp.unsigned_abs())
        } else {
            (self, exp as u32)
        };
        let mut acc = Self { num: 1, den: 1 };
        while e > 0 {
            if (e & 1) == 1 {
                acc = acc.checked_mul(base)?;
            }
            e >>= 1;
            if e > 0 {
                base = base.checked_mul(base)?;
            }
        }
        Ok(acc)
    }

    /// Computes the prime limit of this interval (the largest prime dividing
    /// either `num` or `den`, or `1` for unison `1/1`).
    #[must_use]
    pub fn prime_limit(self) -> u128 {
        largest_prime_factor(self.num).max(largest_prime_factor(self.den))
    }

    /// Reduces the ratio into the fundamental octave $[1, 2)$ by multiplying or
    /// dividing by powers of $2$.
    ///
    /// # Errors
    ///
    /// Returns [`MusicTheoryError::Overflow`] if shifting exceeds `u128::MAX`.
    #[verified]
    pub fn octave_reduced(self) -> Result<Self, MusicTheoryError> {
        let mut num = self.num;
        let mut den = self.den;
        while num < den {
            num = num.checked_mul(2).ok_or(MusicTheoryError::Overflow)?;
        }
        while num >= den.saturating_mul(2) && den <= u128::MAX / 2 {
            den *= 2;
        }
        let g = gcd_u128(num, den);
        Ok(Self {
            num: num / g,
            den: den / g,
        })
    }
}

/// Returns the Pythagorean comma $(3/2)^{12} / 2^7 = 531441 / 524288 \approx +23.46001\text{ cents}$.
///
/// # Mathematical Formulation
///
/// Twelve pure perfect fifths exceed seven octaves by
/// $\kappa_P = \frac{3^{12}}{2^{19}} = \frac{531441}{524288}$.
///
/// # Complexity & Allocation
///
/// $O(1)$ time, zero heap allocations.
///
/// # Examples
///
/// ```
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::music_theory::pythagorean_comma;
///
/// let pc = pythagorean_comma();
/// assert_eq!((pc.num, pc.den), (531_441, 524_288));
/// assert!((pc.cents() - 23.46001).abs() < 1e-4);
/// ```
#[must_use]
pub const fn pythagorean_comma() -> PrimeLimitRatio {
    PrimeLimitRatio {
        num: 531_441,
        den: 524_288,
    }
}

/// Returns the syntonic (Didymus) comma $(3/2)^4 / (2^2 \cdot 5) = 81 / 80 \approx +21.50629\text{ cents}$.
///
/// # Mathematical Formulation
///
/// Four pure fifths minus two octaves yield the Pythagorean major third $81/64$,
/// which exceeds the 5-limit pure major third $5/4$ by
/// $\kappa_S = \frac{81}{80}$.
///
/// # Complexity & Allocation
///
/// $O(1)$ time, zero heap allocations.
///
/// # Examples
///
/// ```
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::music_theory::syntonic_comma;
///
/// let sc = syntonic_comma();
/// assert_eq!((sc.num, sc.den), (81, 80));
/// assert!((sc.cents() - 21.50629).abs() < 1e-4);
/// ```
#[must_use]
pub const fn syntonic_comma() -> PrimeLimitRatio {
    PrimeLimitRatio { num: 81, den: 80 }
}

/// Computes the pitch drift in cents of the classic harmonic progression
/// `I -> IV -> ii -> V -> I` (or equivalent pure-interval cycle `(4/3) * (5/6) * (3/2) * (3/4) * ...`
/// simplified as `(3/2)^(-1) * (4/3) * (5/4) * ...`): specifically, traversing
/// up a pure fifth ($3/2$), down a pure fourth ($3/4$), up a pure major third
/// ($5/4$), down a pure fifth ($2/3$), down a pure fourth ($3/4$), and up an
/// octave ($2/1$)—equivalently comparing a 5-limit just cycle against four
/// stacked fifths—drifts by $-1$ syntonic comma ($80/81 \approx -21.50629$ cents).
///
/// More generally, for any slice of just-intonation steps `intervals`, returns
/// the cumulative octave-nearest pitch drift in cents relative to unison $1/1$.
///
/// # Errors
///
/// Returns [`MusicTheoryError::Overflow`] if the cumulative rational product
/// overflows `u128`.
///
/// # Examples
///
/// ```
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::music_theory::{
///     harmonic_cycle_comma_drift_cents, PrimeLimitRatio,
/// };
///
/// // C -> G (3/2) -> D (3/4) -> A (3/2) -> E (3/4) -> C (4/5) => 81/80? Inverse:
/// // C -> F (4/3) -> D (5/6) -> G (4/3) -> C (2/3) = 80/81 (-21.50629 cents).
/// let cycle = [
///     PrimeLimitRatio::new(4, 3).unwrap(),
///     PrimeLimitRatio::new(5, 6).unwrap(),
///     PrimeLimitRatio::new(4, 3).unwrap(),
///     PrimeLimitRatio::new(2, 3).unwrap(),
/// ];
/// let drift = harmonic_cycle_comma_drift_cents(&cycle).unwrap();
/// assert!((drift - (-21.50629)).abs() < 1e-4);
/// ```
#[verified]
pub fn harmonic_cycle_comma_drift_cents(
    intervals: &[PrimeLimitRatio],
) -> Result<f64, MusicTheoryError> {
    let mut product = PrimeLimitRatio { num: 1, den: 1 };
    for &step in intervals {
        product = product.checked_mul(step)?;
    }
    let cents = product.cents();
    // Wrap to nearest octave offset in (-600, 600] cents.
    let octaves = (cents / 1200.0).round();
    let drift = cents - 1200.0 * octaves;
    assert!(drift.is_finite());
    Ok(drift)
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn largest_prime_factor(mut n: u128) -> u128 {
    if n <= 1 {
        return 1;
    }
    let mut largest = 1u128;
    while n.is_multiple_of(2) {
        largest = 2;
        n /= 2;
    }
    let mut d = 3u128;
    while d.saturating_mul(d) <= n {
        while n.is_multiple_of(d) {
            largest = d;
            n /= d;
        }
        d += 2;
    }
    if n > 1 {
        largest = n;
    }
    largest
}
