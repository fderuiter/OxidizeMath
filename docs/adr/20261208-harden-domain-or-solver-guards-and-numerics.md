# ADR 20261208: Harden `domain_or` Solver Validation Guards and Numerics

## Status

Accepted

## Context

Static and numerical audits of the six operations research solvers in [`domain_or`](../../crates/03_domains/domain_or/README.md) identified safety, termination, and accuracy defects on valid boundary inputs:

1. **Job-Shop Uneven Machine Counts**: [`job_shop.rs`](../../crates/03_domains/domain_or/src/or/scheduling/job_shop.rs) validated machine index bounds and durations, but did not verify that each machine appears exactly `num_jobs` times across `ops`, allowing uneven routings to overflow per-machine buckets or leave zeroed slots in `mach_seq`.
2. **RCPSP Unchecked Integer Arithmetic**: [`rcpsp.rs`](../../crates/03_domains/domain_or/src/or/scheduling/rcpsp.rs) summed `durations` and added `t + duration`, `start + dur`, and `usage[row + k] + demands[k]` without overflow checks, causing debug panics or release wraparound on large durations or resource demands.
3. **Hungarian Assignment Non-Finite Loop Stall**: [`assignment.rs`](../../crates/03_domains/domain_or/src/or/network/assignment.rs) did not check reduced costs, `delta`, dual potential updates, or `j1 != 0` during `hungarian_augment_row`, allowing opposing-sign finite costs near `f64::MAX` to overflow to `Inf`/`NaN` and loop indefinitely.
4. **0-1 Knapsack Zero-Weight and Threshold Omissions**: [`knapsack.rs`](../../crates/03_domains/domain_or/src/or/network/knapsack.rs) returned early when `capacity == 0` (skipping zero-weight positive-value items) and required `cand > dp[w] + 1e-12` (discarding positive values below `1e-12`).
5. **CVRP Swapped Directed Depot Arcs**: [`cvrp.rs`](../../crates/03_domains/domain_or/src/or/routing/cvrp.rs) computed `s1 = dist[i] + dist[j * n] - d(i, j)` instead of `dist[i * n] + dist[j] - d(i, j)` in `populate_savings_pairs`, inverting directed depot savings on asymmetric distance matrices.
6. **Newsvendor Critical Fractile Overflow and `NaN` Leakage**: [`stochastic.rs`](../../crates/03_domains/domain_or/src/or/inventory/stochastic.rs) computed `underage_cost / (underage_cost + overage_cost)` without scaling and passed degenerate `0.0`/`1.0` fractiles to `inv_normal_cdf`, producing `NaN` or non-finite `expected_cost`.

## Decision

1. Reuse the already-allocated `mwkr.mach_len` slice in `solve_job_shop_in_place` via `validate_machine_counts` to reject uneven per-machine operation counts with `SchedulingError::Infeasible`.
2. Compute RCPSP `horizon` with `try_fold(0usize, usize::checked_add)`, check `t.checked_add(duration)` and `usage[row + k] > capacities[k] - demands[k]` in `earliest_resource_feasible_time`, and guard `start.checked_add(dur)` and `usage[row + k].checked_add(demands[k])` in `solve_rcpsp_serial_in_place`.
3. Change `hungarian_augment_row` to return `Result<(), NetworkFlowError>`, checking finiteness of `cur`, `delta`, dual updates, and `j1 != 0`, returning `NetworkFlowError::InvalidParameter` on overflow.
4. Remove `capacity == 0` from the early return in `solve_knapsack_01_in_place` and replace `cand > dp[w] + 1e-12` with `cand > dp[w]`.
5. Fix `populate_savings_pairs` to evaluate directed savings `s1 = dist[i * n] + dist[j] - dist[flatten_2d_index(j, i, n)]` and `s2 = dist[j * n] + dist[i] - dist[flatten_2d_index(i, j, n)]`.
6. Scale `underage_cost` and `overage_cost` by `underage_cost.max(overage_cost)` in `validate_newsvendor_costs`, reject `fractile <= 0.0 || fractile >= 1.0` in `solve_newsvendor_normal`, evaluate `expected_cost` via `underage_cost * (std_dev * phi) + overage_cost * (std_dev * phi)`, and reject non-finite outputs with `InventoryError::InvalidParameter`.

## Consequences

- **Positive**: Eliminates panics, infinite loops, asymmetric savings inversions, and `NaN` outputs across all six `domain_or` solvers.
- **Neutral**: Preserves all public function signatures, error enums, `#[verified_engine::verified]` zero-allocation guarantees, and `OrScratch` memory budgets.
