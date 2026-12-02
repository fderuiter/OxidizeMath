// [cite:math_scalars]
//! Stack-allocated online [`WeightedMoments`] implementing West and Chan updates for weighted
//! mean, variance, covariance, and centered ordinary least squares.

use crate::accumulators::CompensatedSum;
use crate::traits::RealField;

/// Stack-allocated online bivariate weighted moment accumulator over [`RealField`] scalars.
///
/// Implements West's incremental weighted update and Chan, Golub, & LeVeque's pairwise merge
/// with first-sample anchoring and `TwoSum`-compensated means so centered variances and
/// covariances remain cancellation-free on arbitrarily shifted inputs (`1e9+`).
///
/// Reference: West (1979), *Commun. ACM* 22(9), 532–535, DOI: 10.1145/359146.359153;
/// Chan, Golub, & LeVeque (1979), *Commun. ACM* 22(9), 526–531, DOI: 10.1145/359146.359152.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WeightedMoments<T> {
    weight_sum: CompensatedSum<T>,
    mean_x: T,
    mean_x_comp: T,
    mean_y: T,
    mean_y_comp: T,
    m2_xx: CompensatedSum<T>,
    m2_yy: CompensatedSum<T>,
    m2_xy: CompensatedSum<T>,
    count: usize,
}

impl<T: RealField> WeightedMoments<T> {
    /// Creates an empty zero-initialized moment accumulator.
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            weight_sum: CompensatedSum::new(),
            mean_x: T::ZERO,
            mean_x_comp: T::ZERO,
            mean_y: T::ZERO,
            mean_y_comp: T::ZERO,
            m2_xx: CompensatedSum::new(),
            m2_yy: CompensatedSum::new(),
            m2_xy: CompensatedSum::new(),
            count: 0,
        }
    }

    /// Number of valid positive-weight observations accumulated so far.
    #[inline(always)]
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// Total accumulated positive weight $\sum_i w_i$.
    #[inline(always)]
    #[must_use]
    pub fn weight_sum(&self) -> T {
        self.weight_sum.total()
    }

    /// Adds a weighted `(x, y)` observation when `x`, `y`, and `weight` are finite and `weight > 0`.
    #[inline]
    pub fn push(&mut self, x: T, y: T, weight: T) {
        if !x.is_finite() || !y.is_finite() || !weight.is_finite() || weight <= T::ZERO {
            return;
        }
        if self.count == 0 {
            self.weight_sum = CompensatedSum::with_initial(weight);
            self.mean_x = x;
            self.mean_x_comp = T::ZERO;
            self.mean_y = y;
            self.mean_y_comp = T::ZERO;
            self.count = 1;
            return;
        }
        let w_old = self.weight_sum.total();
        self.weight_sum.push(weight);
        let w_new = self.weight_sum.total();
        if !w_new.is_finite() || w_new <= T::ZERO {
            return;
        }
        let dx = (x - self.mean_x) - self.mean_x_comp;
        let ratio = weight / w_new;
        let q = w_old * ratio;

        let (mx, ex) = self.mean_x.two_sum(dx * ratio);
        self.mean_x = mx;
        self.mean_x_comp += ex;
        self.m2_xx.push(q * dx * dx);

        if y != T::ZERO || self.mean_y != T::ZERO || self.mean_y_comp != T::ZERO {
            let dy = (y - self.mean_y) - self.mean_y_comp;
            let (my, ey) = self.mean_y.two_sum(dy * ratio);
            self.mean_y = my;
            self.mean_y_comp += ey;
            self.m2_yy.push(q * dy * dy);
            self.m2_xy.push(q * dx * dy);
        }
        self.count += 1;
    }

    /// Adds an unweighted `(x, y)` observation (`weight = 1`).
    #[inline(always)]
    pub fn push_unweighted(&mut self, x: T, y: T) {
        self.push(x, y, T::ONE);
    }

    /// Adds a univariate scalar sample `x` (`y = 0`, `weight = 1`).
    #[inline]
    pub fn push_value(&mut self, x: T) {
        if !x.is_finite() {
            return;
        }
        if self.count == 0 {
            self.weight_sum = CompensatedSum::with_initial(T::ONE);
            self.mean_x = x;
            self.mean_x_comp = T::ZERO;
            self.mean_y = T::ZERO;
            self.mean_y_comp = T::ZERO;
            self.count = 1;
            return;
        }
        let w_old = self.weight_sum.total();
        self.weight_sum.push(T::ONE);
        let w_new = self.weight_sum.total();
        if !w_new.is_finite() || w_new <= T::ZERO {
            return;
        }
        let dx = (x - self.mean_x) - self.mean_x_comp;
        let ratio = T::ONE / w_new;
        let q = w_old * ratio;
        let (mx, ex) = self.mean_x.two_sum(dx * ratio);
        self.mean_x = mx;
        self.mean_x_comp += ex;
        self.m2_xx.push(q * dx * dx);
        if self.mean_y != T::ZERO || self.mean_y_comp != T::ZERO {
            let dy = -self.mean_y - self.mean_y_comp;
            let (my, ey) = self.mean_y.two_sum(dy * ratio);
            self.mean_y = my;
            self.mean_y_comp += ey;
            self.m2_yy.push(q * dy * dy);
            self.m2_xy.push(q * dx * dy);
        }
        self.count += 1;
    }

    /// Adds a weighted univariate scalar sample `(x, weight)` (`y = 0`).
    #[inline(always)]
    pub fn push_weighted_value(&mut self, x: T, weight: T) {
        self.push(x, T::ZERO, weight);
    }

    /// Merges another [`WeightedMoments`] partition via Chan-Golub-LeVeque pairwise formulas.
    pub fn merge(&mut self, other: Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other;
            return;
        }
        let w_a = self.weight_sum.total();
        let w_b = other.weight_sum.total();
        let mut combined_w = self.weight_sum;
        combined_w.merge(other.weight_sum);
        let w_ab = combined_w.total();
        if !w_ab.is_finite() || w_ab <= T::ZERO {
            return;
        }
        let dx = (other.mean_x - self.mean_x) + (other.mean_x_comp - self.mean_x_comp);
        let dy = (other.mean_y - self.mean_y) + (other.mean_y_comp - self.mean_y_comp);
        let r_b = w_b / w_ab;
        let q = w_a * r_b;

        let (mx, ex) = self.mean_x.two_sum(dx * r_b);
        self.mean_x = mx;
        self.mean_x_comp += ex;

        let (my, ey) = self.mean_y.two_sum(dy * r_b);
        self.mean_y = my;
        self.mean_y_comp += ey;

        self.m2_xx.merge(other.m2_xx);
        self.m2_xx.push(q * dx * dx);
        self.m2_yy.merge(other.m2_yy);
        self.m2_yy.push(q * dy * dy);
        self.m2_xy.merge(other.m2_xy);
        self.m2_xy.push(q * dx * dy);
        self.weight_sum = combined_w;
        self.count += other.count;
    }

    /// Weighted mean $\bar{x} = \sum w_i x_i / \sum w_i$.
    #[inline]
    #[must_use]
    pub fn mean_x(&self) -> T {
        self.mean_x + self.mean_x_comp
    }

    /// Weighted mean $\bar{y} = \sum w_i y_i / \sum w_i$.
    #[inline]
    #[must_use]
    pub fn mean_y(&self) -> T {
        self.mean_y + self.mean_y_comp
    }

    /// Compensated `(high, low)` decomposition of $\bar{x}$.
    #[inline]
    #[must_use]
    pub const fn mean_x_parts(&self) -> (T, T) {
        (self.mean_x, self.mean_x_comp)
    }

    /// Compensated `(high, low)` decomposition of $\bar{y}$.
    #[inline]
    #[must_use]
    pub const fn mean_y_parts(&self) -> (T, T) {
        (self.mean_y, self.mean_y_comp)
    }

    /// Centered weighted sum of squares $C_{xx} = \sum w_i (x_i - \bar{x})^2$.
    #[inline]
    #[must_use]
    pub fn sum_sq_x(&self) -> T {
        self.m2_xx.total().max(T::ZERO)
    }

    /// Centered weighted sum of squares $C_{yy} = \sum w_i (y_i - \bar{y})^2$.
    #[inline]
    #[must_use]
    pub fn sum_sq_y(&self) -> T {
        self.m2_yy.total().max(T::ZERO)
    }

    /// Centered weighted co-moment $C_{xy} = \sum w_i (x_i - \bar{x})(y_i - \bar{y})$.
    #[inline]
    #[must_use]
    pub fn co_moment_xy(&self) -> T {
        self.m2_xy.total()
    }

    /// Population variance $C_{xx} / W$ (`0` when empty).
    #[inline]
    #[must_use]
    pub fn population_variance_x(&self) -> T {
        let w = self.weight_sum();
        if self.count == 0 || w <= T::ZERO {
            T::ZERO
        } else {
            self.sum_sq_x() / w
        }
    }

    /// Population variance $C_{yy} / W$ (`0` when empty).
    #[inline]
    #[must_use]
    pub fn population_variance_y(&self) -> T {
        let w = self.weight_sum();
        if self.count == 0 || w <= T::ZERO {
            T::ZERO
        } else {
            self.sum_sq_y() / w
        }
    }

    /// Unbiased unweighted sample variance $C_{xx} / (N - 1)$ (`0` when `count < 2`).
    #[inline]
    #[must_use]
    pub fn sample_variance_x(&self) -> T {
        if self.count < 2 {
            T::ZERO
        } else {
            self.sum_sq_x() / T::from_usize(self.count - 1)
        }
    }

    /// Unbiased unweighted sample variance $C_{yy} / (N - 1)$ (`0` when `count < 2`).
    #[inline]
    #[must_use]
    pub fn sample_variance_y(&self) -> T {
        if self.count < 2 {
            T::ZERO
        } else {
            self.sum_sq_y() / T::from_usize(self.count - 1)
        }
    }

    /// Population covariance $C_{xy} / W$ (`0` when empty).
    #[inline]
    #[must_use]
    pub fn population_covariance(&self) -> T {
        let w = self.weight_sum();
        if self.count == 0 || w <= T::ZERO {
            T::ZERO
        } else {
            self.co_moment_xy() / w
        }
    }

    /// Unbiased unweighted sample covariance $C_{xy} / (N - 1)$ (`0` when `count < 2`).
    #[inline]
    #[must_use]
    pub fn sample_covariance(&self) -> T {
        if self.count < 2 {
            T::ZERO
        } else {
            self.co_moment_xy() / T::from_usize(self.count - 1)
        }
    }

    /// Solves centered weighted OLS $y = \alpha + \beta x$, returning `(intercept, slope)`.
    #[must_use]
    pub fn ols_slope_intercept(&self) -> Option<(T, T)> {
        if self.count < 2 {
            return None;
        }
        let w_sum = self.weight_sum();
        let c_xx = self.sum_sq_x();
        let u_noise = T::EPSILON * self.mean_x().abs();
        let min_cxx = w_sum * u_noise * u_noise;
        if !w_sum.is_finite() || !c_xx.is_finite() || c_xx == T::ZERO || c_xx <= min_cxx {
            return None;
        }
        let slope = self.co_moment_xy() / c_xx;
        let (prod, prod_err) = slope.two_prod(self.mean_x);
        let (s, s_err) = self.mean_y.two_sum(-prod);
        let intercept = s + (s_err + self.mean_y_comp - prod_err - slope * self.mean_x_comp);
        (intercept.is_finite() && slope.is_finite()).then_some((intercept, slope))
    }
}
