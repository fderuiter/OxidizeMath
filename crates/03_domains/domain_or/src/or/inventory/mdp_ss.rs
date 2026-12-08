// [cite:or]
//! Exact discounted `(s, S)` inventory control via `engine_opt::dp::DiscreteMdp` and Howard policy iteration.

use crate::error::InventoryError;
use crate::or::OrScratch;
use engine_opt::dp::{
    DiscreteMdp, DpStats, HowardDpConfig, dp_infinite_workspace_len, solve_infinite_horizon_dp,
};
use math_scalars::workspace::ScalarWorkspace;

/// Stationary periodic-review stochastic inventory MDP implementing [`DiscreteMdp`].
///
/// States $x \in \{0, \dots, S_{\max}\}$ represent starting on-hand inventory and actions
/// $y \in \{0, \dots, S_{\max}\}$ represent the post-order inventory level $\max(x, y)$.
#[derive(Clone, Copy, Debug)]
pub struct InventoryMdp<'a> {
    /// Maximum storage capacity $S_{\max} \ge 1$ (`num_states = max_inventory + 1`).
    pub max_inventory: usize,
    /// Fixed setup/ordering cost $K \ge 0$ incurred whenever $y > x$.
    pub setup_cost: f64,
    /// Variable per-unit ordering cost $c \ge 0$.
    pub unit_order_cost: f64,
    /// End-of-period per-unit holding cost $h \ge 0$.
    pub holding_cost: f64,
    /// Per-unit lost-sales shortage penalty $p \ge 0$.
    pub shortage_cost: f64,
    /// Discrete demand PMF `demand_probs[d] = P(D = d)` summing to `1.0`.
    pub demand_probs: &'a [f64],
}

impl DiscreteMdp for InventoryMdp<'_> {
    #[inline]
    fn num_states(&self) -> usize {
        self.max_inventory + 1
    }

    #[inline]
    fn num_actions(&self) -> usize {
        self.max_inventory + 1
    }

    #[verified_engine::verified]
    fn visit_transitions<F>(&self, state: usize, action: usize, mut visitor: F)
    where
        F: FnMut(f64, usize, f64, bool),
    {
        let y = state.max(action).min(self.max_inventory);
        let order_qty = y - state;
        let order_cost = if order_qty > 0 {
            self.setup_cost + self.unit_order_cost * (order_qty as f64)
        } else {
            0.0
        };
        for (d, &prob) in self.demand_probs.iter().enumerate() {
            if prob <= 0.0 {
                continue;
            }
            let next_s = y.saturating_sub(d);
            let shortage = d.saturating_sub(y) as f64;
            let period_cost =
                order_cost + self.holding_cost * (next_s as f64) + self.shortage_cost * shortage;
            visitor(prob, next_s, -period_cost, false);
        }
    }
}

/// Zero-allocation summary returned by [`solve_ss_policy_mdp_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SsPolicySummary {
    /// Extracted reorder threshold $s$ (`Some(s)` if any state orders, `None` if never ordering).
    pub reorder_point_s: Option<usize>,
    /// Extracted order-up-to target $S$ (`Some(S)` if any state orders).
    pub order_up_to_s: Option<usize>,
    /// Howard policy iteration convergence telemetry from `engine_opt::dp`.
    pub dp_stats: DpStats,
}

/// Full optimal `(s, S)` inventory policy and value function returned by [`solve_ss_policy_mdp`].
#[derive(Clone, Debug, PartialEq)]
pub struct SsPolicyResult {
    /// Extracted reorder point $s$.
    pub reorder_point_s: Option<usize>,
    /// Extracted order-up-to level $S$.
    pub order_up_to_s: Option<usize>,
    /// Optimal discounted expected cost $-V^\star(x)$ for each starting inventory state $x$.
    pub expected_costs: Vec<f64>,
    /// Optimal post-order target level $y^\star(x) = \max(x, \pi^\star(x))$ for each state $x$.
    pub order_up_to_policy: Vec<usize>,
    /// Howard policy iteration convergence telemetry from `engine_opt::dp`.
    pub dp_stats: DpStats,
}

#[verified_engine::verified]
fn validate_inventory_mdp(mdp: &InventoryMdp<'_>) -> Result<(), InventoryError> {
    if mdp.max_inventory == 0 || mdp.demand_probs.is_empty() {
        return Err(InventoryError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    for (name, val) in [
        ("setup_cost", mdp.setup_cost),
        ("unit_order_cost", mdp.unit_order_cost),
        ("holding_cost", mdp.holding_cost),
        ("shortage_cost", mdp.shortage_cost),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(InventoryError::InvalidParameter { name, value: val });
        }
    }
    let mut sum = 0.0;
    for &p in mdp.demand_probs {
        if !p.is_finite() || p < 0.0 {
            return Err(InventoryError::InvalidParameter {
                name: "demand_probs",
                value: p,
            });
        }
        sum += p;
    }
    if (sum - 1.0).abs() > 1e-6 {
        return Err(InventoryError::InvalidParameter {
            name: "demand_probs_sum",
            value: sum,
        });
    }
    Ok(())
}

/// Solves an infinite-horizon discounted `(s, S)` inventory MDP via `engine_opt::dp` in `scratch`.
///
/// $$
/// V^\star(x) = \max_{y \ge x} \left\{ -K\mathbf{1}_{y>x} - c(y-x) + \sum_{d} p_d \bigl[-h(y-d)^+ - p(d-y)^+ + \gamma V^\star((y-d)^+)\bigr] \right\}
/// $$
///
/// Reference: Scarf (1960), *The Optimality of $(S, s)$ Policies in the Dynamic Inventory Problem*; Puterman (1994), DOI: `10.1002/9780470316887`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates exact Bellman policy evaluation to `engine_opt::dp::solve_infinite_horizon_dp`
/// over a `ScalarWorkspace` carved from `scratch` with zero heap allocations.
///
/// # Domain of Validity
/// Requires `1 <= max_inventory <= 511`, nonnegative finite costs, valid discrete `demand_probs`
/// summing to `1.0`, `gamma` in `[0.0, 1.0)`, and output slices of length `max_inventory + 1`.
#[verified_engine::verified]
pub fn solve_ss_policy_mdp_in_place(
    mdp: &InventoryMdp<'_>,
    cfg: &HowardDpConfig,
    values_out: &mut [f64],
    policy_out: &mut [usize],
    scratch: &mut OrScratch,
) -> Result<SsPolicySummary, InventoryError> {
    validate_inventory_mdp(mdp)?;
    let n = mdp.num_states();
    let na = mdp.num_actions();
    if values_out.len() != n || policy_out.len() != n {
        return Err(InventoryError::DimensionMismatch {
            expected: n,
            actual: values_out.len().min(policy_out.len()),
        });
    }
    let ws_len = dp_infinite_workspace_len(n, na);
    let mut cursor = scratch.cursor();
    let q_table = cursor.alloc_slice::<f64>(n * na)?;
    let ws_buf = cursor.alloc_slice::<f64>(ws_len)?;
    let mut ws = ScalarWorkspace::new(ws_buf);
    let dp_stats = solve_infinite_horizon_dp(mdp, cfg, values_out, q_table, policy_out, &mut ws)?;

    let mut reorder_s = None;
    let mut target_s = None;
    for (x, p) in policy_out.iter_mut().enumerate() {
        let y = (*p).max(x).min(mdp.max_inventory);
        *p = y;
        if y > x {
            reorder_s = Some(x);
            if target_s.is_none() {
                target_s = Some(y);
            }
        }
    }
    Ok(SsPolicySummary {
        reorder_point_s: reorder_s,
        order_up_to_s: target_s,
        dp_stats,
    })
}

/// Solves an infinite-horizon discounted `(s, S)` inventory MDP via `engine_opt::dp` using `scratch`.
///
/// $$
/// (I - \gamma P_\pi) V^\pi = r_\pi, \qquad \pi^\star(x) = \begin{cases} S & x \le s \\ x & x > s \end{cases}
/// $$
///
/// Reference: Scarf (1960); Puterman (1994), DOI: `10.1002/9780470316887`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates Howard policy iteration to [`solve_ss_policy_mdp_in_place`] over `scratch`.
///
/// # Domain of Validity
/// Requires `1 <= max_inventory <= 511`, nonnegative finite costs, valid `demand_probs`, and `gamma` in `[0.0, 1.0)`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_ss_policy_mdp(
    mdp: &InventoryMdp<'_>,
    cfg: &HowardDpConfig,
    scratch: &mut OrScratch,
) -> Result<SsPolicyResult, InventoryError> {
    let n = mdp.num_states();
    let mut values = vec![0.0; n];
    let mut policy = vec![0usize; n];
    let summary = solve_ss_policy_mdp_in_place(mdp, cfg, &mut values, &mut policy, scratch)?;
    let expected_costs = values.into_iter().map(|v| -v).collect();
    Ok(SsPolicyResult {
        reorder_point_s: summary.reorder_point_s,
        order_up_to_s: summary.order_up_to_s,
        expected_costs,
        order_up_to_policy: policy,
        dp_stats: summary.dp_stats,
    })
}
