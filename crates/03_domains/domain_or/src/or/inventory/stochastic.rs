// [cite:or]
//! Critical-fractile newsvendor quantiles and bullwhip variance amplification ratios.

use crate::error::InventoryError;
use crate::or::OrScratch;
use core::f64::consts::TAU;

/// Critical-fractile newsvendor order quantity and expected mismatch cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NewsvendorResult {
    /// Critical fractile $\alpha^\star = c_u / (c_u + c_o)$.
    pub critical_fractile: f64,
    /// Optimal stocking quantity $Q^\star = F^{-1}(\alpha^\star)$.
    pub optimal_quantity: f64,
    /// Expected underage plus overage cost at $Q^\star$.
    pub expected_cost: f64,
}

/// Bullwhip effect variance amplification ratio for a single supply-chain echelon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BullwhipResult {
    /// Variance amplification lower bound $\operatorname{Var}(q) / \operatorname{Var}(D) \ge 1$.
    pub variance_ratio: f64,
}

/// Acklam minimax rational approximation to the standard normal quantile $\Phi^{-1}(p)$ (`0 < p < 1`).
#[verified_engine::verified]
pub(crate) fn inv_normal_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

#[verified_engine::verified]
fn validate_newsvendor_costs(underage_cost: f64, overage_cost: f64) -> Result<f64, InventoryError> {
    if !underage_cost.is_finite() || underage_cost <= 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "underage_cost",
            value: underage_cost,
        });
    }
    if !overage_cost.is_finite() || overage_cost <= 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "overage_cost",
            value: overage_cost,
        });
    }
    let scale = underage_cost.max(overage_cost);
    let u = underage_cost / scale;
    let o = overage_cost / scale;
    Ok(u / (u + o))
}

/// Solves the single-period newsvendor model under Normal demand $D \sim \mathcal{N}(\mu, \sigma^2)$.
///
/// $$
/// \alpha^\star = \frac{c_u}{c_u + c_o}, \qquad Q^\star = \mu + \sigma \Phi^{-1}(\alpha^\star), \qquad
/// \mathbb{E}[C(Q^\star)] = (c_u + c_o)\,\sigma\,\phi\bigl(\Phi^{-1}(\alpha^\star)\bigr)
/// $$
///
/// Reference: Arrow, Harris & Marschak (1951), DOI: `10.2307/1906813`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Evaluates $\Phi^{-1}(\alpha^\star)$ via Acklam's rational approximation (relative error $< 1.15 \times 10^{-9}$)
/// with zero heap allocations.
///
/// # Domain of Validity
/// Requires finite `mean`, finite `std_dev >= 0`, strictly positive `underage_cost > 0`, and `overage_cost > 0`.
#[verified_engine::verified]
pub fn solve_newsvendor_normal(
    mean: f64,
    std_dev: f64,
    underage_cost: f64,
    overage_cost: f64,
) -> Result<NewsvendorResult, InventoryError> {
    if !mean.is_finite() {
        return Err(InventoryError::InvalidParameter {
            name: "mean",
            value: mean,
        });
    }
    if !std_dev.is_finite() || std_dev < 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "std_dev",
            value: std_dev,
        });
    }
    let fractile = validate_newsvendor_costs(underage_cost, overage_cost)?;
    if fractile <= 0.0 || fractile >= 1.0 {
        return Err(InventoryError::InvalidParameter {
            name: "critical_fractile",
            value: fractile,
        });
    }
    let z = inv_normal_cdf(fractile);
    let phi = (-0.5 * z * z).exp() / TAU.sqrt();
    let optimal_quantity = mean + std_dev * z;
    let factor = std_dev * phi;
    let expected_cost = underage_cost * factor + overage_cost * factor;
    if !optimal_quantity.is_finite() {
        return Err(InventoryError::InvalidParameter {
            name: "optimal_quantity",
            value: optimal_quantity,
        });
    }
    if !expected_cost.is_finite() {
        return Err(InventoryError::InvalidParameter {
            name: "expected_cost",
            value: expected_cost,
        });
    }
    Ok(NewsvendorResult {
        critical_fractile: fractile,
        optimal_quantity,
        expected_cost,
    })
}

/// Solves the empirical sample-average newsvendor model via exact order-statistic quantile in `scratch`.
///
/// $$
/// Q^\star = \inf\left\{q : \hat{F}_n(q) \ge \frac{c_u}{c_u + c_o}\right\}, \qquad
/// \hat{C}(q) = \frac{1}{n} \sum_{i=1}^{n} \bigl[c_u (d_i - q)^+ + c_o (q - d_i)^+\bigr]
/// $$
///
/// Reference: Arrow, Harris & Marschak (1951), DOI: `10.2307/1906813`; Levi, Perakis & Uichanco (2015), DOI: `10.1287/opre.2015.1422`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Copies and sorts `demand_samples` inside `scratch` with zero heap allocations and evaluates
/// the exact piecewise-linear empirical mismatch cost.
///
/// # Domain of Validity
/// Requires `demand_samples.len() >= 1` with finite entries, `underage_cost > 0`, and `overage_cost > 0`.
#[verified_engine::verified]
pub fn solve_newsvendor_empirical(
    demand_samples: &[f64],
    underage_cost: f64,
    overage_cost: f64,
    scratch: &mut OrScratch,
) -> Result<NewsvendorResult, InventoryError> {
    if demand_samples.is_empty() {
        return Err(InventoryError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    for &d in demand_samples {
        if !d.is_finite() {
            return Err(InventoryError::InvalidParameter {
                name: "demand_samples",
                value: d,
            });
        }
    }
    let fractile = validate_newsvendor_costs(underage_cost, overage_cost)?;
    let n = demand_samples.len();
    let mut cursor = scratch.cursor();
    let sorted = cursor.alloc_slice::<f64>(n)?;
    sorted.copy_from_slice(demand_samples);
    sorted.sort_unstable_by(f64::total_cmp);

    let rank = ((fractile * (n as f64)).ceil() as usize).clamp(1, n) - 1;
    let q_star = sorted[rank];
    let mut cost_sum = 0.0;
    for &d in sorted.iter() {
        if d > q_star {
            cost_sum += underage_cost * (d - q_star);
        } else {
            cost_sum += overage_cost * (q_star - d);
        }
    }
    Ok(NewsvendorResult {
        critical_fractile: fractile,
        optimal_quantity: q_star,
        expected_cost: cost_sum / (n as f64),
    })
}

/// Computes the Chen-Drezner-Ryan-Simchi-Levi bullwhip variance amplification ratio for AR(1) demand.
///
/// $$
/// \frac{\operatorname{Var}(q)}{\operatorname{Var}(D)} \ge 1 + \left(\frac{2L}{p} + \frac{2L^2}{p^2}\right)(1 - \rho^p)
/// $$
///
/// Reference: Chen, Drezner, Ryan & Simchi-Levi (2000), DOI: `10.1287/mnsc.46.3.436.12069`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Closed-form evaluation with zero heap allocations; strictly $\ge 1.0$ for all admissible parameters.
///
/// # Domain of Validity
/// Requires `lead_time >= 0.0`, `ar1_rho` in `(-1.0, 1.0)`, and `moving_avg_window >= 1`.
#[verified_engine::verified]
pub fn compute_bullwhip_ratio(
    lead_time: f64,
    ar1_rho: f64,
    moving_avg_window: usize,
) -> Result<BullwhipResult, InventoryError> {
    if !lead_time.is_finite() || lead_time < 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "lead_time",
            value: lead_time,
        });
    }
    if !ar1_rho.is_finite() || ar1_rho <= -1.0 || ar1_rho >= 1.0 {
        return Err(InventoryError::InvalidParameter {
            name: "ar1_rho",
            value: ar1_rho,
        });
    }
    if moving_avg_window == 0 {
        return Err(InventoryError::InvalidParameter {
            name: "moving_avg_window",
            value: 0.0,
        });
    }
    let p = moving_avg_window as f64;
    let l_over_p = lead_time / p;
    let rho_p = ar1_rho.powi(i32::try_from(moving_avg_window).unwrap_or(i32::MAX));
    let ratio = 1.0 + (2.0 * l_over_p + 2.0 * l_over_p * l_over_p) * (1.0 - rho_p);
    Ok(BullwhipResult {
        variance_ratio: ratio.max(1.0),
    })
}

/// Computes the multiplicative bullwhip variance amplification ratio across a serial multi-echelon chain.
///
/// $$
/// \frac{\operatorname{Var}(q_K)}{\operatorname{Var}(D)} \ge \prod_{k=1}^{K} \left[1 + \left(\frac{2 L_k}{p} + \frac{2 L_k^2}{p^2}\right)(1 - \rho^p)\right]
/// $$
///
/// Reference: Chen, Drezner, Ryan & Simchi-Levi (2000), DOI: `10.1287/mnsc.46.3.436.12069`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Evaluates the exact product of single-echelon amplification bounds with zero heap allocations.
///
/// # Domain of Validity
/// Requires `lead_times.len() >= 1` with finite nonnegative lead times, `ar1_rho` in `(-1.0, 1.0)`,
/// and `moving_avg_window >= 1`.
#[verified_engine::verified]
pub fn compute_multi_echelon_bullwhip(
    lead_times: &[f64],
    ar1_rho: f64,
    moving_avg_window: usize,
) -> Result<f64, InventoryError> {
    if lead_times.is_empty() {
        return Err(InventoryError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    let mut product = 1.0;
    for &lt in lead_times {
        product *= compute_bullwhip_ratio(lt, ar1_rho, moving_avg_window)?.variance_ratio;
    }
    Ok(product)
}
