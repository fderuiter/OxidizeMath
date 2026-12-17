# ADR 20261216: Shared Scale-Aware Numerical Helpers and Targeted `domain_or` Solver Fixes

## Status

Accepted

## Context

Numerical and boundary audits of the four solver families in [`domain_or`](../../crates/03_domains/domain_or/README.md) identified five classes of defects affecting extreme magnitudes and asymmetric routing instances:

1. **Job-Shop Cumulative Duration Overflow and Unscaled Tie-Breaking**: [`job_shop.rs`](../../crates/03_domains/domain_or/src/or/scheduling/job_shop.rs) accepted finite durations whose cumulative sum overflowed `f64` and initialized `best_j = 0usize` with `best_est = f64::INFINITY`, causing out-of-bounds panics or `mach_seq` corruption when `est` reached `Inf`, alongside unscaled `1e-12` tolerances in MWKR dispatch and local search.
2. **CVRP Asymmetric Route Reversal Cost Blow-Up**: [`cvrp.rs`](../../crates/03_domains/domain_or/src/or/routing/cvrp.rs) reversed multi-node routes inside `try_merge_routes` without verifying the true directed cost of the merged route, allowing asymmetric graphs to incur severe cost increases during savings merges.
3. **TSP 3-Node 2-Opt Early Return and Unscaled Threshold**: [`tsp.rs`](../../crates/03_domains/domain_or/src/or/routing/tsp.rs) returned early in `improve_tour_2opt_in_place` when `n <= 3`, skipping improving reversals on 3-node asymmetric tours, and compared deltas against an unscaled `-1e-12` threshold.
4. **Unscaled `1e-12` Tolerances in Routing and Minimum-Cost Flow**: [`cvrp.rs`](../../crates/03_domains/domain_or/src/or/routing/cvrp.rs), [`vrptw.rs`](../../crates/03_domains/domain_or/src/or/routing/vrptw.rs), and [`min_cost_flow.rs`](../../crates/03_domains/domain_or/src/or/network/min_cost_flow.rs) applied fixed `1e-12` capacity, time-window, improvement, and path-relaxation margins, permitting capacity violations or dropping 100% of feasible flow on micro-scale inputs (`<= 1e-13`).
5. **EOQ Intermediate Product Overflow and Underflow**: [`lot_sizing.rs`](../../crates/03_domains/domain_or/src/or/inventory/lot_sizing.rs) multiplied `demand_rate`, `setup_cost`, and `holding_cost` before taking square roots and divided by `q`, causing intermediate overflow to `Inf`, underflow to `0.0`, or `NaN` in `solve_eoq` and `solve_qr_policy`.

## Decision

1. Add a crate-private zero-allocation helper module [`numerics.rs`](../../crates/03_domains/domain_or/src/or/numerics.rs) providing `rel_tol(scale) = 1e-12 * |scale|` (bounded below by `0.0`) and sorted factored square-root evaluators (`sqrt_product3`, `sqrt_ratio2_1`, `sqrt_ratio1_2`).
2. Reject job-shop inputs whose cumulative duration overflows `f64` with `SchedulingError::InvalidParameter`, track `best_j` as `Option<usize>` in `build_mwkr_initial_sequences`, and apply `rel_tol` with overflow-safe subtraction to `est` tie-breaking and `cmax` local search comparisons.
3. Pass `n` and `dist` into `try_merge_routes`, evaluate the exact directed merged route cost via `oriented_chain_cost` before committing any reversal, and skip merges that do not strictly reduce total directed cost beyond `rel_tol(old_cost)`.
4. Replace unscaled `1e-12` margins in `cvrp.rs`, `vrptw.rs`, and `min_cost_flow.rs` with scale-relative tolerances derived from `vehicle_capacity`, route cost, customer/depot time horizons, maximum finite capacity/`target_flow`, and node-scaled maximum absolute arc unit cost.
5. Allow 3-node tours in `improve_tour_2opt_in_place` (`n <= 2` early return) and compare `two_opt_segment_delta` against `-rel_tol(tour_cost)`.
6. Rewrite `solve_eoq` using factored square roots for `order_quantity`, `total_cost`, `cycle_time`, and `orders_per_period`, returning `InventoryError::InvalidParameter` if any final output is non-finite.

## Consequences

- **Positive**: Eliminates panics, asymmetric CVRP cost regressions, skipped 3-node asymmetric TSP moves, micro-scale capacity violations and dropped flows, and EOQ overflow/underflow across `1e-200` to `1e200` parameter scales.
- **Neutral**: Preserves all public function signatures, error enums, `semver_lock` baselines, `#[verified_engine::verified]` zero-allocation guarantees, and `OrScratch` memory budgets.
