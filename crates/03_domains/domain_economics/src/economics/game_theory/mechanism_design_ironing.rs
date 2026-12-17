//! Myerson (1981) quantile-space convex-hull ironing for irregular valuation distributions.
//!
//! Reference: Myerson, R. B. (1981), *Optimal Auction Design*, *Mathematics of Operations
//! Research* 6(1), 58–73, DOI: `10.1287/moor.6.1.58`.
// [cite:game_theory]

use super::distribution::{Continuous, ContinuousCDF, Distribution, DistributionError};
use super::{RandDistribution, ValuationDistribution};
use math_rng::RngCore as Rng;

/// Two-component continuous mixture distribution $F(v) = w F_1(v) + (1 - w) F_2(v)$,
/// commonly used to construct irregular (non-monotone virtual valuation) bimodal benchmarks.
#[derive(Debug, Clone)]
pub struct BimodalMixture<D1, D2> {
    /// Mixture weight $w \in (0, 1)$ on the first component.
    pub weight: f64,
    /// First valuation component.
    pub first: D1,
    /// Second valuation component.
    pub second: D2,
}

impl<D1, D2> BimodalMixture<D1, D2> {
    /// Constructs a validated two-component mixture with weight `w` in `(0, 1)`.
    pub fn new(weight: f64, first: D1, second: D2) -> Result<Self, DistributionError> {
        if !weight.is_finite() || weight <= 0.0 || weight >= 1.0 {
            return Err(DistributionError::InvalidShape);
        }
        Ok(Self {
            weight,
            first,
            second,
        })
    }
}

impl<D1: Continuous<f64, f64>, D2: Continuous<f64, f64>> Continuous<f64, f64>
    for BimodalMixture<D1, D2>
{
    fn pdf(&self, x: f64) -> f64 {
        self.weight * self.first.pdf(x) + (1.0 - self.weight) * self.second.pdf(x)
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        let p = self.pdf(x);
        if p <= 0.0 { f64::NEG_INFINITY } else { p.ln() }
    }
}

impl<D1: ContinuousCDF<f64, f64>, D2: ContinuousCDF<f64, f64>> ContinuousCDF<f64, f64>
    for BimodalMixture<D1, D2>
{
    fn cdf(&self, x: f64) -> f64 {
        (self.weight * self.first.cdf(x) + (1.0 - self.weight) * self.second.cdf(x)).clamp(0.0, 1.0)
    }

    fn sf(&self, x: f64) -> f64 {
        1.0 - self.cdf(x)
    }
}

impl<D1: Distribution<f64>, D2: Distribution<f64>> Distribution<f64> for BimodalMixture<D1, D2> {
    fn mean(&self) -> Option<f64> {
        Some(self.weight * self.first.mean()? + (1.0 - self.weight) * self.second.mean()?)
    }
}

impl<D1: RandDistribution<f64>, D2: RandDistribution<f64>> RandDistribution<f64>
    for BimodalMixture<D1, D2>
{
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
        if u < self.weight {
            self.first.sample(rng)
        } else {
            self.second.sample(rng)
        }
    }
}

impl<D1, D2> ValuationDistribution for BimodalMixture<D1, D2>
where
    D1: ValuationDistribution,
    D2: ValuationDistribution,
{
}

/// Myerson (1981) ironed revenue curve $\bar{R}(q)$ and non-decreasing ironed virtual valuation
/// $\bar{J}(v) = -\bar{R}'(F(v))$ computed via upper concave hull in quantile space $q \in [0, 1]$.
#[derive(Debug, Clone)]
pub struct IronedVirtualValuation {
    /// Hull vertex quantiles $0 = q_0 < q_1 < \dots < q_k = 1$.
    pub hull_q: Vec<f64>,
    /// Hull vertex valuations $v(q_j) = F^{-1}(q_j)$.
    pub hull_v: Vec<f64>,
    /// Concave-hull revenue values $\bar{R}(q_j)$.
    pub hull_revenue: Vec<f64>,
    /// Piecewise-constant non-decreasing ironed virtual valuation on each hull segment.
    pub segment_ironed_j: Vec<f64>,
    /// Optimal posted reserve price $r^* = \arg\max_v v(1 - F(v))$.
    pub optimal_reserve: f64,
    /// Theoretical optimal single-bidder expected revenue $\max_q \bar{R}(q)$.
    pub single_bidder_revenue: f64,
}

fn invert_cdf<D: ContinuousCDF<f64, f64>>(dist: &D, q: f64, v_min: f64, v_max: f64) -> f64 {
    let mut lo = v_min;
    let mut hi = v_max;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if dist.cdf(mid) < q {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn refine_reserve_golden<D: ContinuousCDF<f64, f64>>(dist: &D, mut lo: f64, mut hi: f64) -> f64 {
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    for _ in 0..64 {
        let c = hi - inv_phi * (hi - lo);
        let d = lo + inv_phi * (hi - lo);
        let rc = c * (1.0 - dist.cdf(c));
        let rd = d * (1.0 - dist.cdf(d));
        if rc < rd {
            lo = c;
        } else {
            hi = d;
        }
    }
    0.5 * (lo + hi)
}

impl IronedVirtualValuation {
    /// Computes the Myerson (1981) upper concave hull of $R(q) = (1 - q) F^{-1}(q)$ over `[v_min, v_max]`.
    pub fn build<D: ValuationDistribution>(
        dist: &D,
        v_min: f64,
        v_max: f64,
        grid_points: usize,
    ) -> Self {
        let m = grid_points.max(64);
        let mut pts_q = Vec::with_capacity(m + 1);
        let mut pts_v = Vec::with_capacity(m + 1);
        let mut pts_r = Vec::with_capacity(m + 1);
        for k in 0..=m {
            let q = (k as f64) / (m as f64);
            let v = if k == 0 {
                v_min
            } else if k == m {
                v_max
            } else {
                invert_cdf(dist, q, v_min, v_max)
            };
            pts_q.push(q);
            pts_v.push(v);
            pts_r.push(v * (1.0 - q));
        }

        // Upper concave hull of (q, R(q)) via monotone chain (cross product >= 0 pops middle point).
        let mut hull_idx: Vec<usize> = Vec::with_capacity(m + 1);
        for i in 0..=m {
            while hull_idx.len() >= 2 {
                let a = hull_idx[hull_idx.len() - 2];
                let b = hull_idx[hull_idx.len() - 1];
                let cross = (pts_q[b] - pts_q[a]) * (pts_r[i] - pts_r[a])
                    - (pts_r[b] - pts_r[a]) * (pts_q[i] - pts_q[a]);
                if cross >= 0.0 {
                    hull_idx.pop();
                } else {
                    break;
                }
            }
            hull_idx.push(i);
        }

        let hull_q: Vec<f64> = hull_idx.iter().map(|&i| pts_q[i]).collect();
        let hull_v: Vec<f64> = hull_idx.iter().map(|&i| pts_v[i]).collect();
        let hull_revenue: Vec<f64> = hull_idx.iter().map(|&i| pts_r[i]).collect();
        let mut segment_ironed_j = Vec::with_capacity(hull_q.len().saturating_sub(1));
        for w in 0..hull_q.len().saturating_sub(1) {
            let dq = hull_q[w + 1] - hull_q[w];
            let dr = hull_revenue[w + 1] - hull_revenue[w];
            segment_ironed_j.push(if dq > 0.0 { -dr / dq } else { 0.0 });
        }

        let (best_k, _) =
            pts_r
                .iter()
                .enumerate()
                .fold((0_usize, f64::NEG_INFINITY), |best, (k, &r)| {
                    if r > best.1 { (k, r) } else { best }
                });
        let lo = if best_k > 0 { pts_v[best_k - 1] } else { v_min };
        let hi = if best_k < m { pts_v[best_k + 1] } else { v_max };
        let optimal_reserve = refine_reserve_golden(dist, lo, hi);
        let single_bidder_revenue = optimal_reserve * (1.0 - dist.cdf(optimal_reserve));

        Self {
            hull_q,
            hull_v,
            hull_revenue,
            segment_ironed_j,
            optimal_reserve,
            single_bidder_revenue,
        }
    }

    /// Evaluates the non-decreasing ironed virtual valuation $\bar{J}(v)$ at valuation `v`.
    #[must_use]
    pub fn evaluate<D: ContinuousCDF<f64, f64>>(&self, dist: &D, v: f64) -> f64 {
        let q = dist.cdf(v).clamp(0.0, 1.0);
        if self.segment_ironed_j.is_empty() {
            return 0.0;
        }
        for w in 0..self.segment_ironed_j.len() {
            if q <= self.hull_q[w + 1] || w + 1 == self.segment_ironed_j.len() {
                return self.segment_ironed_j[w];
            }
        }
        *self.segment_ironed_j.last().unwrap_or(&0.0)
    }
}

/// Computes the Myerson (1981) ironed optimal reserve price $r^*$ and single-bidder revenue
/// on `[v_min, v_max]`, valid for both regular and irregular (e.g., bimodal) distributions.
#[must_use]
pub fn ironed_optimal_reserve<D: ValuationDistribution>(
    dist: &D,
    v_min: f64,
    v_max: f64,
    grid_points: usize,
) -> (f64, f64) {
    let ironed = IronedVirtualValuation::build(dist, v_min, v_max, grid_points);
    (ironed.optimal_reserve, ironed.single_bidder_revenue)
}
