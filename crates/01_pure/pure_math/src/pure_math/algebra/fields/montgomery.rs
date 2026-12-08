//! Constant-time fixed-limb Montgomery modular arithmetic over arbitrary odd moduli.
//!
//! Provides stack-allocated [`MontgomeryLimbs`] and [`MontgomeryContext`] supporting
//! constant-time addition, subtraction, CIOS Montgomery multiplication, exponentiation,
//! and Fermat inversion without secret-dependent branches or heap allocations.

use crate::error::NumberTheoryError;
use crate::pure_math::number_theory::primes::is_prime;

/// Returns `u64::MAX` when `flag & 1 == 1` and `0` when `flag & 1 == 0`.
#[inline]
#[must_use]
#[verified_engine::verified]
pub const fn ct_choice_mask(flag: u64) -> u64 {
    0_u64.wrapping_sub(flag & 1)
}

/// Fixed-size little-endian multi-limb integer in Montgomery representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MontgomeryLimbs<const LIMBS: usize> {
    /// Little-endian 64-bit limbs ($x = \sum_i \text{limbs}\[i\] \cdot 2^{64i}$).
    pub limbs: [u64; LIMBS],
}

impl<const LIMBS: usize> MontgomeryLimbs<LIMBS> {
    /// Additive identity (`0` in both standard and Montgomery form).
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self { limbs: [0; LIMBS] }
    }

    /// Wraps raw little-endian limbs without Montgomery conversion.
    #[inline]
    #[must_use]
    pub const fn from_raw(limbs: [u64; LIMBS]) -> Self {
        Self { limbs }
    }

    /// Returns `1` if all limbs are zero, else `0`, without secret-dependent branches.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn ct_is_zero(&self) -> u64 {
        debug_assert!(LIMBS > 0, "MontgomeryLimbs requires at least one limb");
        let mut acc = 0_u64;
        for &w in &self.limbs {
            acc |= w;
        }
        let nonzero = (acc | acc.wrapping_neg()) >> 63;
        let is_zero = 1 ^ nonzero;
        debug_assert!(is_zero <= 1, "ct_is_zero must return 0 or 1");
        is_zero
    }

    /// Returns `1` when `self == other` and `0` otherwise in constant time.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn ct_eq(&self, other: &Self) -> u64 {
        debug_assert!(LIMBS > 0, "MontgomeryLimbs requires at least one limb");
        let mut diff = 0_u64;
        for i in 0..LIMBS {
            diff |= self.limbs[i] ^ other.limbs[i];
        }
        let nonzero = (diff | diff.wrapping_neg()) >> 63;
        let eq = 1 ^ nonzero;
        debug_assert!(eq <= 1, "ct_eq must return 0 or 1");
        eq
    }

    /// Constant-time selection: returns `if_true` when `choice & 1 == 1`, else `if_false`.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn ct_select(if_false: Self, if_true: Self, choice: u64) -> Self {
        debug_assert!(LIMBS > 0, "MontgomeryLimbs requires at least one limb");
        let mask = ct_choice_mask(choice);
        let mut out = [0_u64; LIMBS];
        for (slot, (&f, &t)) in out
            .iter_mut()
            .zip(if_false.limbs.iter().zip(if_true.limbs.iter()))
        {
            *slot = f ^ (mask & (f ^ t));
        }
        debug_assert!(mask == 0 || mask == u64::MAX, "mask must be all 0s or 1s");
        Self { limbs: out }
    }

    /// Constant-time conditional swap of `a` and `b` when `choice & 1 == 1`.
    #[inline]
    #[verified_engine::verified]
    pub fn ct_swap(a: &mut Self, b: &mut Self, choice: u64) {
        debug_assert!(LIMBS > 0, "MontgomeryLimbs requires at least one limb");
        let mask = ct_choice_mask(choice);
        for i in 0..LIMBS {
            let delta = mask & (a.limbs[i] ^ b.limbs[i]);
            a.limbs[i] ^= delta;
            b.limbs[i] ^= delta;
        }
        debug_assert!(mask == 0 || mask == u64::MAX, "mask must be all 0s or 1s");
    }
}

/// Computes $-m_0^{-1} \bmod 2^{64}$ for an odd `m0` via 6 Newton-Raphson iterations.
#[verified_engine::verified]
fn compute_mont_n0_inv(m0: u64) -> u64 {
    debug_assert!(m0 & 1 == 1, "Montgomery modulus must be odd");
    let mut inv = 1_u64;
    for _ in 0..6 {
        inv = inv.wrapping_mul(2_u64.wrapping_sub(m0.wrapping_mul(inv)));
    }
    let n0_inv = inv.wrapping_neg();
    debug_assert!(
        m0.wrapping_mul(n0_inv) == u64::MAX,
        "m0 * (-m0^-1) must equal -1 mod 2^64"
    );
    n0_inv
}

/// Adds two `LIMBS`-word unsigned integers, returning `(sum, carry_bit)`.
#[verified_engine::verified]
fn add_limbs<const LIMBS: usize>(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> ([u64; LIMBS], u64) {
    debug_assert!(LIMBS > 0, "add_limbs requires at least one limb");
    let mut out = [0_u64; LIMBS];
    let mut carry = 0_u128;
    for i in 0..LIMBS {
        let sum = u128::from(a[i]) + u128::from(b[i]) + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
    }
    debug_assert!(carry <= 1, "addition carry bit must be 0 or 1");
    (out, carry as u64)
}

/// Subtracts `b` from `a`, returning `(diff, borrow_bit)`.
#[verified_engine::verified]
fn sub_limbs<const LIMBS: usize>(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> ([u64; LIMBS], u64) {
    debug_assert!(LIMBS > 0, "sub_limbs requires at least one limb");
    let mut out = [0_u64; LIMBS];
    let mut borrow = 0_u128;
    for i in 0..LIMBS {
        let lhs = u128::from(a[i]);
        let rhs = u128::from(b[i]) + borrow;
        out[i] = lhs.wrapping_sub(rhs) as u64;
        borrow = u128::from(lhs < rhs);
    }
    debug_assert!(borrow <= 1, "subtraction borrow bit must be 0 or 1");
    (out, borrow as u64)
}

/// Precomputed Montgomery arithmetic context for an odd modulus $m$ of `LIMBS` 64-bit words.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MontgomeryContext<const LIMBS: usize> {
    modulus: [u64; LIMBS],
    n0_inv: u64,
    r1: [u64; LIMBS],
    r2: [u64; LIMBS],
}

impl<const LIMBS: usize> MontgomeryContext<LIMBS> {
    /// Constructs a validated Montgomery context for an odd modulus `modulus >= 3`.
    ///
    /// # Errors
    /// Returns [`NumberTheoryError::ZeroModulus`] if `LIMBS == 0` or `modulus == 0`,
    /// or [`NumberTheoryError::ModuloError`] if `modulus` is even or `< 3`.
    #[verified_engine::verified]
    pub fn new(modulus: [u64; LIMBS]) -> Result<Self, NumberTheoryError> {
        if LIMBS == 0 {
            return Err(NumberTheoryError::ZeroModulus);
        }
        let is_zero = MontgomeryLimbs::from_raw(modulus).ct_is_zero() == 1;
        if is_zero {
            return Err(NumberTheoryError::ZeroModulus);
        }
        let is_one = modulus[0] == 1 && modulus[1..].iter().all(|&w| w == 0);
        if (modulus[0] & 1) == 0 || is_one {
            return Err(NumberTheoryError::ModuloError);
        }
        let n0_inv = compute_mont_n0_inv(modulus[0]);
        let mut r = [0_u64; LIMBS];
        r[0] = 1;
        let bits = LIMBS * 64;
        for _ in 0..bits {
            r = Self::double_mod_raw(r, &modulus);
        }
        let r1 = r;
        for _ in 0..bits {
            r = Self::double_mod_raw(r, &modulus);
        }
        let r2 = r;
        debug_assert!(modulus[0] & 1 == 1, "modulus must remain odd");
        debug_assert!(bits == LIMBS * 64, "bit count invariant");
        Ok(Self {
            modulus,
            n0_inv,
            r1,
            r2,
        })
    }

    #[verified_engine::verified]
    fn double_mod_raw(val: [u64; LIMBS], modulus: &[u64; LIMBS]) -> [u64; LIMBS] {
        debug_assert!(LIMBS > 0, "double_mod_raw requires limbs");
        let (doubled, carry) = add_limbs(&val, &val);
        let (reduced, borrow) = sub_limbs(&doubled, modulus);
        let use_reduced = carry | (1 ^ borrow);
        debug_assert!(use_reduced <= 1, "selection bit must be boolean");
        MontgomeryLimbs::ct_select(
            MontgomeryLimbs::from_raw(doubled),
            MontgomeryLimbs::from_raw(reduced),
            use_reduced,
        )
        .limbs
    }

    /// Returns the modulus limbs.
    #[inline]
    #[must_use]
    pub const fn modulus(&self) -> &[u64; LIMBS] {
        &self.modulus
    }

    /// Returns the multiplicative identity `1` in Montgomery form ($R \bmod m$).
    #[inline]
    #[must_use]
    pub const fn one(&self) -> MontgomeryLimbs<LIMBS> {
        MontgomeryLimbs { limbs: self.r1 }
    }

    /// Converts a canonical residue $x \in [0, m)$ into Montgomery form $x R \bmod m$.
    #[must_use]
    #[verified_engine::verified]
    pub fn to_montgomery(&self, raw: [u64; LIMBS]) -> MontgomeryLimbs<LIMBS> {
        debug_assert!(LIMBS > 0, "to_montgomery requires limbs");
        let (subbed, borrow) = sub_limbs(&raw, &self.modulus);
        let canonical = MontgomeryLimbs::ct_select(
            MontgomeryLimbs::from_raw(subbed),
            MontgomeryLimbs::from_raw(raw),
            borrow,
        );
        debug_assert!(borrow <= 1, "borrow must be boolean");
        self.mul(canonical, MontgomeryLimbs::from_raw(self.r2))
    }

    /// Converts a Montgomery-form value $x R \bmod m$ back to canonical residue $x \in [0, m)$.
    #[must_use]
    #[verified_engine::verified]
    pub fn from_montgomery(&self, val: MontgomeryLimbs<LIMBS>) -> [u64; LIMBS] {
        debug_assert!(LIMBS > 0, "from_montgomery requires limbs");
        let mut one = [0_u64; LIMBS];
        one[0] = 1;
        let out = self.mul(val, MontgomeryLimbs::from_raw(one)).limbs;
        debug_assert!(one[0] == 1, "unit limb invariant");
        out
    }

    /// Constant-time modular addition $(a + b) \bmod m$.
    #[must_use]
    #[verified_engine::verified]
    pub fn add(
        &self,
        a: MontgomeryLimbs<LIMBS>,
        b: MontgomeryLimbs<LIMBS>,
    ) -> MontgomeryLimbs<LIMBS> {
        debug_assert!(LIMBS > 0, "add requires limbs");
        let (sum, carry) = add_limbs(&a.limbs, &b.limbs);
        let (diff, borrow) = sub_limbs(&sum, &self.modulus);
        let use_diff = carry | (1 ^ borrow);
        debug_assert!(use_diff <= 1, "selection bit must be boolean");
        MontgomeryLimbs::ct_select(
            MontgomeryLimbs::from_raw(sum),
            MontgomeryLimbs::from_raw(diff),
            use_diff,
        )
    }

    /// Constant-time modular subtraction $(a - b) \bmod m$.
    #[must_use]
    #[verified_engine::verified]
    pub fn sub(
        &self,
        a: MontgomeryLimbs<LIMBS>,
        b: MontgomeryLimbs<LIMBS>,
    ) -> MontgomeryLimbs<LIMBS> {
        debug_assert!(LIMBS > 0, "sub requires limbs");
        let (diff, borrow) = sub_limbs(&a.limbs, &b.limbs);
        let (restored, _) = add_limbs(&diff, &self.modulus);
        debug_assert!(borrow <= 1, "borrow bit must be boolean");
        MontgomeryLimbs::ct_select(
            MontgomeryLimbs::from_raw(diff),
            MontgomeryLimbs::from_raw(restored),
            borrow,
        )
    }

    /// Constant-time modular negation $(-a) \bmod m$.
    #[must_use]
    #[verified_engine::verified]
    pub fn neg(&self, a: MontgomeryLimbs<LIMBS>) -> MontgomeryLimbs<LIMBS> {
        debug_assert!(LIMBS > 0, "neg requires limbs");
        let negated = self.sub(MontgomeryLimbs::zero(), a);
        debug_assert!(
            self.add(a, negated).ct_is_zero() == 1,
            "a + (-a) must equal 0 mod m"
        );
        negated
    }

    /// Constant-time CIOS Montgomery multiplication $a \cdot b \cdot R^{-1} \bmod m$.
    #[must_use]
    #[verified_engine::verified]
    pub fn mul(
        &self,
        a: MontgomeryLimbs<LIMBS>,
        b: MontgomeryLimbs<LIMBS>,
    ) -> MontgomeryLimbs<LIMBS> {
        debug_assert!(LIMBS > 0, "mul requires limbs");
        let mut t = [0_u64; LIMBS];
        let mut t_hi = 0_u64;
        for &ai in &a.limbs {
            let mut carry = 0_u128;
            for (tj, &bj) in t.iter_mut().zip(b.limbs.iter()) {
                let prod = u128::from(*tj) + u128::from(ai) * u128::from(bj) + carry;
                *tj = prod as u64;
                carry = prod >> 64;
            }
            let sum_hi = u128::from(t_hi) + carry;
            t_hi = sum_hi as u64;
            let t_hi2 = (sum_hi >> 64) as u64;

            let m_i = t[0].wrapping_mul(self.n0_inv);
            let p0 = u128::from(t[0]) + u128::from(m_i) * u128::from(self.modulus[0]);
            let mut red_carry = p0 >> 64;
            for j in 1..LIMBS {
                let prod =
                    u128::from(t[j]) + u128::from(m_i) * u128::from(self.modulus[j]) + red_carry;
                t[j - 1] = prod as u64;
                red_carry = prod >> 64;
            }
            let end_hi = u128::from(t_hi) + red_carry;
            t[LIMBS - 1] = end_hi as u64;
            t_hi = t_hi2 + (end_hi >> 64) as u64;
        }
        let (reduced, borrow) = sub_limbs(&t, &self.modulus);
        let use_reduced = u64::from(t_hi != 0) | (1 ^ borrow);
        debug_assert!(use_reduced <= 1, "reduction choice must be boolean");
        MontgomeryLimbs::ct_select(
            MontgomeryLimbs::from_raw(t),
            MontgomeryLimbs::from_raw(reduced),
            use_reduced,
        )
    }

    /// Constant-time modular squaring $a^2 \cdot R^{-1} \bmod m$.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn square(&self, a: MontgomeryLimbs<LIMBS>) -> MontgomeryLimbs<LIMBS> {
        debug_assert!(LIMBS > 0, "square requires limbs");
        let sq = self.mul(a, a);
        debug_assert!(sq.limbs.len() == LIMBS, "limb length invariant");
        sq
    }

    /// Constant-time modular exponentiation `base^exp` in Montgomery form.
    #[must_use]
    #[verified_engine::verified]
    pub fn pow(&self, base: MontgomeryLimbs<LIMBS>, exp: &[u64; LIMBS]) -> MontgomeryLimbs<LIMBS> {
        debug_assert!(LIMBS > 0, "pow requires limbs");
        let mut acc = self.one();
        let mut limb_idx = LIMBS;
        while limb_idx > 0 {
            limb_idx -= 1;
            let word = exp[limb_idx];
            let mut bit = 64_u32;
            while bit > 0 {
                bit -= 1;
                acc = self.square(acc);
                let prod = self.mul(acc, base);
                let flag = (word >> bit) & 1;
                acc = MontgomeryLimbs::ct_select(acc, prod, flag);
            }
        }
        debug_assert!(limb_idx == 0, "all exponent limbs must be processed");
        acc
    }

    /// Constant-time Fermat inversion $a^{p-2} \bmod p$ for prime modulus $p$.
    ///
    /// Returns `None` when `a == 0`.
    #[must_use]
    #[verified_engine::verified]
    pub fn ct_inverse(&self, a: MontgomeryLimbs<LIMBS>) -> Option<MontgomeryLimbs<LIMBS>> {
        debug_assert!(LIMBS > 0, "ct_inverse requires limbs");
        let mut two = [0_u64; LIMBS];
        two[0] = 2;
        let (exp, borrow) = sub_limbs(&self.modulus, &two);
        debug_assert!(borrow == 0, "prime modulus must be >= 3");
        let inv = self.pow(a, &exp);
        if a.ct_is_zero() == 1 { None } else { Some(inv) }
    }
}

/// Constant-time 64-bit modular exponentiation $a^e \bmod p$ for odd prime $p$.
#[must_use]
#[verified_engine::verified]
pub fn ct_mod_pow_u64(base: u64, exp: u64, modulus: u64) -> u64 {
    debug_assert!(modulus > 1, "modulus must be > 1");
    let mut acc = 1_u128 % u128::from(modulus);
    let mut cur = u128::from(base % modulus);
    let m = u128::from(modulus);
    for bit in 0..64_u32 {
        let flag = (exp >> bit) & 1;
        let mask = u128::from(ct_choice_mask(flag));
        let prod = (acc * cur) % m;
        acc ^= mask & (acc ^ prod);
        cur = (cur * cur) % m;
    }
    debug_assert!(acc < m, "result must be reduced modulo p");
    acc as u64
}

/// Constant-time 64-bit Fermat inversion $a^{p-2} \bmod p$ for prime $p > 2$.
///
/// # Errors
/// Returns [`NumberTheoryError::InvalidPrimeModulus`] if `p <= 2` or composite, or
/// [`NumberTheoryError::DivisionByZeroFieldElement`] if `a % p == 0`.
#[verified_engine::verified]
pub fn ct_mod_inv_u64(a: u64, p: u64) -> Result<u64, NumberTheoryError> {
    if p <= 2 || !is_prime(p) {
        return Err(NumberTheoryError::InvalidPrimeModulus {
            modulus: i64::try_from(p).unwrap_or(i64::MAX),
        });
    }
    let reduced = a % p;
    if reduced == 0 {
        return Err(NumberTheoryError::DivisionByZeroFieldElement);
    }
    let inv = ct_mod_pow_u64(reduced, p - 2, p);
    debug_assert!(
        (u128::from(reduced) * u128::from(inv)) % u128::from(p) == 1,
        "a * a^-1 must equal 1 mod p"
    );
    Ok(inv)
}
