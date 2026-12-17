// [cite:or]
//! Deterministic and continuous-review lot sizing: EOQ, `(Q, R)`, and exact Wagner-Whitin DP.

use super::stochastic::inv_normal_cdf;
use crate::error::InventoryError;
use crate::or::OrScratch;
use crate::or::numerics::{sqrt_product3, sqrt_ratio1_2, sqrt_ratio2_1};
use core::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

/// Closed-form Economic Order Quantity (EOQ) solution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EoqResult {
    /// Optimal order quantity $Q^\star = \sqrt{2 D K / h}$.
    pub order_quantity: f64,
    /// Minimum annual setup plus holding cost $\sqrt{2 D K h}$.
    pub total_cost: f64,
    /// Optimal replenishment cycle length $T^\star = Q^\star / D$.
    pub cycle_time: f64,
    /// Optimal order frequency $D / Q^\star$.
    pub orders_per_period: f64,
}

/// Continuous-review `(Q, R)` inventory policy with Type-I cycle service level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QrPolicyResult {
    /// Replenishment batch size $Q^\star$.
    pub order_quantity: f64,
    /// Reorder point $R = \mu_L + z_\alpha \sigma_L$.
    pub reorder_point: f64,
    /// Safety stock $SS = z_\alpha \sigma_L$.
    pub safety_stock: f64,
    /// Standard normal quantile $z_\alpha = \Phi^{-1}(\alpha)$.
    pub z_score: f64,
}

/// Exact Wagner-Whitin dynamic lot-sizing schedule.
#[derive(Clone, Debug, PartialEq)]
pub struct WagnerWhitinResult {
    /// Order quantity placed in each period `t = 0..T`.
    pub orders: Vec<f64>,
    /// Minimum total setup plus holding cost over the planning horizon.
    pub total_cost: f64,
}

/// Computes the exact Economic Order Quantity (`EOQ`) and minimum inventory cost.
///
/// $$
/// Q^\star = \sqrt{\frac{2 D K}{h}}, \qquad TC(Q^\star) = \sqrt{2 D K h}
/// $$
///
/// Reference: Harris (1913), *Factory* 10(2), 135–136; Zipkin (2000), *Foundations of Inventory Management*, DOI: `10.1287/opre.48.1.1`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Evaluates the closed-form strictly convex minimizer directly in IEEE-754 `f64` with zero heap allocations.
///
/// # Domain of Validity
/// Requires strictly positive finite `demand_rate > 0`, `setup_cost > 0`, and `holding_cost > 0`.
#[verified_engine::verified]
pub fn solve_eoq(
    demand_rate: f64,
    setup_cost: f64,
    holding_cost: f64,
) -> Result<EoqResult, InventoryError> {
    if !demand_rate.is_finite() || demand_rate <= 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "demand_rate",
            value: demand_rate,
        });
    }
    if !setup_cost.is_finite() || setup_cost <= 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "setup_cost",
            value: setup_cost,
        });
    }
    if !holding_cost.is_finite() || holding_cost <= 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "holding_cost",
            value: holding_cost,
        });
    }
    let q = SQRT_2 * sqrt_ratio2_1(demand_rate, setup_cost, holding_cost);
    let total_cost = SQRT_2 * sqrt_product3(demand_rate, setup_cost, holding_cost);
    let cycle_time = SQRT_2 * sqrt_ratio1_2(setup_cost, demand_rate, holding_cost);
    let orders_per_period = FRAC_1_SQRT_2 * sqrt_ratio2_1(demand_rate, holding_cost, setup_cost);
    if !q.is_finite() {
        return Err(InventoryError::InvalidParameter {
            name: "order_quantity",
            value: q,
        });
    }
    if !total_cost.is_finite() {
        return Err(InventoryError::InvalidParameter {
            name: "total_cost",
            value: total_cost,
        });
    }
    if !cycle_time.is_finite() {
        return Err(InventoryError::InvalidParameter {
            name: "cycle_time",
            value: cycle_time,
        });
    }
    if !orders_per_period.is_finite() {
        return Err(InventoryError::InvalidParameter {
            name: "orders_per_period",
            value: orders_per_period,
        });
    }
    Ok(EoqResult {
        order_quantity: q,
        total_cost,
        cycle_time,
        orders_per_period,
    })
}

/// Computes a continuous-review `(Q, R)` reorder-point policy under Gaussian lead-time demand.
///
/// $$
/// Q^\star = \sqrt{\frac{2 D K}{h}}, \qquad R = \mu_L + \Phi^{-1}(\alpha)\,\sigma_L
/// $$
///
/// Reference: Nahmias & Olsen (2015), *Production and Operations Analysis*; Zipkin (2000), DOI: `10.1287/opre.48.1.1`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Uses Acklam's minimax rational approximation to $\Phi^{-1}(\alpha)$ (relative error $< 1.15 \times 10^{-9}$)
/// with zero heap allocations.
///
/// # Domain of Validity
/// Requires `demand_rate > 0`, `setup_cost > 0`, `holding_cost > 0`, `lead_time_mean >= 0`,
/// `lead_time_std >= 0`, and `service_level` strictly inside `(0.0, 1.0)`.
#[verified_engine::verified]
pub fn solve_qr_policy(
    demand_rate: f64,
    setup_cost: f64,
    holding_cost: f64,
    lead_time_mean: f64,
    lead_time_std: f64,
    service_level: f64,
) -> Result<QrPolicyResult, InventoryError> {
    let eoq = solve_eoq(demand_rate, setup_cost, holding_cost)?;
    if !lead_time_mean.is_finite() || lead_time_mean < 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "lead_time_mean",
            value: lead_time_mean,
        });
    }
    if !lead_time_std.is_finite() || lead_time_std < 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "lead_time_std",
            value: lead_time_std,
        });
    }
    if !service_level.is_finite() || service_level <= 0.0 || service_level >= 1.0 {
        return Err(InventoryError::InvalidParameter {
            name: "service_level",
            value: service_level,
        });
    }
    let z = inv_normal_cdf(service_level);
    let safety_stock = z * lead_time_std;
    let reorder_point = lead_time_mean + safety_stock;
    if !safety_stock.is_finite() || !reorder_point.is_finite() {
        return Err(InventoryError::InvalidParameter {
            name: "reorder_point",
            value: reorder_point,
        });
    }
    Ok(QrPolicyResult {
        order_quantity: eoq.order_quantity,
        reorder_point,
        safety_stock,
        z_score: z,
    })
}

#[verified_engine::verified]
fn validate_ww_inputs(
    demands: &[f64],
    setup_cost: f64,
    holding_cost: f64,
    orders_out: &[f64],
) -> Result<(), InventoryError> {
    if demands.is_empty() || orders_out.len() != demands.len() {
        return Err(InventoryError::DimensionMismatch {
            expected: demands.len().max(1),
            actual: orders_out.len(),
        });
    }
    if !setup_cost.is_finite() || setup_cost < 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "setup_cost",
            value: setup_cost,
        });
    }
    if !holding_cost.is_finite() || holding_cost < 0.0 {
        return Err(InventoryError::InvalidParameter {
            name: "holding_cost",
            value: holding_cost,
        });
    }
    for &d in demands {
        if !d.is_finite() || d < 0.0 {
            return Err(InventoryError::InvalidParameter {
                name: "demands",
                value: d,
            });
        }
    }
    Ok(())
}

/// Solves exact dynamic lot-sizing via the Wagner-Whitin algorithm into `orders_out` in `scratch`.
///
/// $$
/// F(t) = \min_{1 \le j \le t} \left[F(j-1) + K \cdot \mathbf{1}_{\sum_{k=j}^{t} d_k > 0} + h \sum_{k=j}^{t} (k - j)\, d_k\right]
/// $$
///
/// Reference: Wagner & Whitin (1958), DOI: `10.1287/mnsc.5.1.89`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Exploits the zero-inventory-ordering property ($I_{t-1} x_t = 0$) in $O(T^2)$ time with
/// nonnegative cumulative holding costs and zero heap allocations inside `scratch`.
///
/// # Domain of Validity
/// Requires `demands.len() >= 1`, `orders_out.len() == demands.len()`, finite nonnegative demands,
/// `setup_cost >= 0`, and `holding_cost >= 0`.
#[verified_engine::verified]
pub fn solve_wagner_whitin_in_place(
    demands: &[f64],
    setup_cost: f64,
    holding_cost: f64,
    orders_out: &mut [f64],
    scratch: &mut OrScratch,
) -> Result<f64, InventoryError> {
    validate_ww_inputs(demands, setup_cost, holding_cost, orders_out)?;
    let t_len = demands.len();
    orders_out.fill(0.0);
    let mut cursor = scratch.cursor();
    let dp = cursor.alloc_slice::<f64>(t_len + 1)?;
    let prev = cursor.alloc_slice::<usize>(t_len + 1)?;
    dp.fill(f64::INFINITY);
    dp[0] = 0.0;

    for t in 1..=t_len {
        let mut hold_acc = 0.0;
        let mut dem_sum = 0.0;
        for j in (1..=t).rev() {
            let dj = demands[j - 1];
            hold_acc += holding_cost * dem_sum;
            dem_sum += dj;
            let k_cost = if dem_sum > 0.0 { setup_cost } else { 0.0 };
            let cand = dp[j - 1] + k_cost + hold_acc;
            if cand < dp[t] {
                dp[t] = cand;
                prev[t] = j - 1;
            }
        }
    }
    let mut end = t_len;
    while end > 0 {
        let start = prev[end];
        let mut qty = 0.0;
        for &d in &demands[start..end] {
            qty += d;
        }
        orders_out[start] = qty;
        end = start;
    }
    Ok(dp[t_len])
}

/// Solves exact dynamic lot-sizing via the Wagner-Whitin algorithm using `scratch`.
///
/// $$
/// \min_{x \ge 0} \sum_{t=1}^{T} \bigl(K \cdot \mathbf{1}_{x_t > 0} + h I_t\bigr)
/// $$
///
/// Reference: Wagner & Whitin (1958), DOI: `10.1287/mnsc.5.1.89`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates exact $O(T^2)$ dynamic programming and order reconstruction to [`solve_wagner_whitin_in_place`].
///
/// # Domain of Validity
/// Requires `demands.len() >= 1`, finite nonnegative demands, `setup_cost >= 0`, and `holding_cost >= 0`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_wagner_whitin(
    demands: &[f64],
    setup_cost: f64,
    holding_cost: f64,
    scratch: &mut OrScratch,
) -> Result<WagnerWhitinResult, InventoryError> {
    let mut orders = vec![0.0; demands.len()];
    let total_cost =
        solve_wagner_whitin_in_place(demands, setup_cost, holding_cost, &mut orders, scratch)?;
    Ok(WagnerWhitinResult { orders, total_cost })
}
