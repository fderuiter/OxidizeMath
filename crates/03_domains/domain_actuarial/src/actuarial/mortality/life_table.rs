// [cite:actuarial_mathematics]
//! Discrete radix life tables, net single premiums ($A_x$), life annuities ($a_x$, $\ddot{a}_x$), and reserves.

#[cfg(feature = "alloc")]
use crate::actuarial::mortality::laws::MortalityLaw;
#[cfg(feature = "alloc")]
use crate::error::ActuarialError;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use libm::pow;

/// Single integer-age row in a discrete radix life table.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LifeTableRow {
    /// Integer age $x$.
    pub age: usize,
    /// Expected number of survivors $l_x$ from initial radix $l_{x_0}$.
    pub l_x: f64,
    /// Expected deaths $d_x = l_x - l_{x+1}$ between ages $x$ and $x+1$.
    pub d_x: f64,
    /// One-year mortality rate $q_x = d_x / l_x$.
    pub q_x: f64,
    /// One-year survival rate $p_x = 1 - q_x$.
    pub p_x: f64,
}

/// Discrete radix life table supporting whole-life insurance, annuities, and net level reserves.
///
/// Computes discounted actuarial present values:
/// $$A_x = \sum_{k=0}^{\omega - x - 1} v^{k+1} \, {}_k p_x \, q_{x+k}, \qquad
/// \ddot{a}_x = \sum_{k=0}^{\omega - x - 1} v^k \, {}_k p_x, \qquad
/// {}_t V_x = 1 - \frac{\ddot{a}_{x+t}}{\ddot{a}_x}$$
///
/// Reference: Dickson, Hardy & Waters (2020), DOI: `10.1017/9781108784184`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Evaluates survival ratios directly from monotone radix counts $l_{x+k}/l_x$ with clamped
/// terminal age $q_\omega = 1$, preventing division by zero or negative tail probabilities.
///
/// # Domain of Validity
/// Requires `min_age < max_age`, finite `radix > 0`, and interest rate $i > -1$.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LifeTable {
    min_age: usize,
    max_age: usize,
    rows: Vec<LifeTableRow>,
}

#[cfg(feature = "alloc")]
impl LifeTable {
    /// Builds a discrete radix life table from any [`MortalityLaw`] over `[min_age..=max_age]`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn from_law<L: MortalityLaw>(
        law: &L,
        min_age: usize,
        max_age: usize,
        radix: f64,
    ) -> Result<Self, ActuarialError> {
        if min_age >= max_age {
            return Err(ActuarialError::DimensionMismatch {
                expected: min_age + 1,
                actual: max_age,
            });
        }
        if !radix.is_finite() || radix <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "radix",
                value: radix,
            });
        }
        let count = max_age - min_age + 1;
        let mut rows = Vec::with_capacity(count);
        let mut l_curr = radix;
        for age in min_age..=max_age {
            let (p_x, q_x) = if age == max_age {
                (0.0, 1.0)
            } else {
                let p = law.survival_probability(age as f64, 1.0).clamp(0.0, 1.0);
                (p, 1.0 - p)
            };
            let d_x = l_curr * q_x;
            rows.push(LifeTableRow {
                age,
                l_x: l_curr,
                d_x,
                q_x,
                p_x,
            });
            l_curr *= p_x;
        }
        Ok(Self {
            min_age,
            max_age,
            rows,
        })
    }

    /// Convenience alias for [`LifeTable::from_law`] with a [`crate::actuarial::mortality::GompertzMakeham`] law.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn from_gompertz_makeham(
        law: &crate::actuarial::mortality::GompertzMakeham,
        min_age: usize,
        max_age: usize,
        radix: f64,
    ) -> Result<Self, ActuarialError> {
        Self::from_law(law, min_age, max_age, radix)
    }

    /// Returns all life table rows.
    #[must_use]
    pub fn rows(&self) -> &[LifeTableRow] {
        &self.rows
    }

    /// Returns the row at integer `age`.
    #[verified_engine::verified]
    pub fn row(&self, age: usize) -> Result<&LifeTableRow, ActuarialError> {
        if age < self.min_age || age > self.max_age {
            return Err(ActuarialError::AgeOutOfBounds {
                age,
                min_age: self.min_age,
                max_age: self.max_age,
            });
        }
        Ok(&self.rows[age - self.min_age])
    }

    /// Computes whole-life net single premium $A_x$ for a unit ($1) benefit payable at end of year of death.
    #[verified_engine::verified]
    pub fn whole_life_nsp(&self, age: usize, interest_rate: f64) -> Result<f64, ActuarialError> {
        let v = discount_factor(interest_rate)?;
        let l_x = self.row(age)?.l_x;
        if l_x <= 0.0 {
            return Ok(v);
        }
        let start = age - self.min_age;
        let mut sum = 0.0;
        let mut v_pow = v;
        for row in &self.rows[start..] {
            sum += v_pow * (row.d_x / l_x);
            v_pow *= v;
        }
        Ok(sum)
    }

    /// Computes whole-life annuity-due $\ddot{a}_x = \sum_{k=0}^{\omega - x} v^k \, {}_k p_x$.
    #[verified_engine::verified]
    pub fn annuity_due(&self, age: usize, interest_rate: f64) -> Result<f64, ActuarialError> {
        let v = discount_factor(interest_rate)?;
        let l_x = self.row(age)?.l_x;
        if l_x <= 0.0 {
            return Ok(1.0);
        }
        let start = age - self.min_age;
        let mut sum = 0.0;
        let mut v_pow = 1.0;
        for row in &self.rows[start..] {
            sum += v_pow * (row.l_x / l_x);
            v_pow *= v;
        }
        Ok(sum)
    }

    /// Computes immediate whole-life annuity $a_x = \ddot{a}_x - 1$.
    #[verified_engine::verified]
    pub fn annuity_immediate(&self, age: usize, interest_rate: f64) -> Result<f64, ActuarialError> {
        Ok((self.annuity_due(age, interest_rate)? - 1.0).max(0.0))
    }

    /// Computes net level annual whole-life premium $P_x = A_x / \ddot{a}_x$ per unit benefit.
    #[verified_engine::verified]
    pub fn net_annual_premium(
        &self,
        age: usize,
        interest_rate: f64,
    ) -> Result<f64, ActuarialError> {
        let a_x = self.whole_life_nsp(age, interest_rate)?;
        let ddot_a = self.annuity_due(age, interest_rate)?;
        Ok(a_x / ddot_a)
    }

    /// Computes discrete whole-life net level reserve ${}_t V_x = 1 - \ddot{a}_{x+t} / \ddot{a}_x$ per unit benefit.
    #[verified_engine::verified]
    pub fn net_level_reserve(
        &self,
        issue_age: usize,
        duration: usize,
        interest_rate: f64,
    ) -> Result<f64, ActuarialError> {
        let attained = issue_age.saturating_add(duration);
        let ddot_x = self.annuity_due(issue_age, interest_rate)?;
        let ddot_xt = self.annuity_due(attained, interest_rate)?;
        Ok((1.0 - ddot_xt / ddot_x).clamp(0.0, 1.0))
    }

    /// Computes $n$-year endowment insurance net single premium $A_{x:\overline{n}|}$.
    #[verified_engine::verified]
    pub fn endowment_nsp(
        &self,
        age: usize,
        term: usize,
        interest_rate: f64,
    ) -> Result<f64, ActuarialError> {
        let v = discount_factor(interest_rate)?;
        let l_x = self.row(age)?.l_x;
        let end_age = age.saturating_add(term).min(self.max_age);
        let _ = self.row(end_age)?;
        if l_x <= 0.0 {
            return Ok(pow(v, term as f64));
        }
        let start = age - self.min_age;
        let end = end_age - self.min_age;
        let mut sum = 0.0;
        let mut v_pow = v;
        for row in &self.rows[start..end] {
            sum += v_pow * (row.d_x / l_x);
            v_pow *= v;
        }
        let pure_endowment = pow(v, (end - start) as f64) * (self.rows[end].l_x / l_x);
        Ok(sum + pure_endowment)
    }
}

#[cfg(feature = "alloc")]
#[verified_engine::verified]
fn discount_factor(interest_rate: f64) -> Result<f64, ActuarialError> {
    if !interest_rate.is_finite() || interest_rate <= -1.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "interest_rate",
            value: interest_rate,
        });
    }
    Ok(1.0 / (1.0 + interest_rate))
}
