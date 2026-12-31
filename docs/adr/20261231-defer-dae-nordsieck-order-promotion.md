# ADR: Defer DaeSolver Nordsieck Order Promotion Until Step 1 Sets the Slope

## Status

Accepted (2026-12-31)

## Context

`DaeSolver` (`crates/02_engines/engine_diffeq/src/dae.rs`) shares `nordsieck_commit_step` (`crates/02_engines/engine_diffeq/src/nordsieck.rs`) with `BdfStepper`. Unlike `BdfStepper`, which evaluates $z_1^{(0)} = \Delta t \, f(t_0, y_0)$ and $y^{(0)} = y_0 + z_1^{(0)}$ on step 1, an index-1 mass-matrix DAE $M y' = f(t, y)$ does not have an explicit initial derivative $y'(t_0)$ without differentiating algebraic constraints. Consequently, `DaeSolver` starts step 1 with $y^{(0)} = y_0$ and $z_1^{(0)} = 0$ on both lazy startup and `try_init_history`.

Because `nordsieck_commit_step` previously called `nordsieck_seed_next_order` and incremented `order` unconditionally whenever `*order < max_order`, step 1 treated the $O(h)$ displacement $\text{corr} = y_1 - y_0$ as an $O(h^2)$ predictor-corrector defect:

1. `history[2]` was seeded with $0.5 (y_1 - y_0)$ and `order` was promoted to 2 prematurely.
2. `DaeSolver::step_impl` passed the $O(h)$ state displacement into `scaled_rms_norm`, producing an inflated step-1 `error_norm`.
3. Linear DAEs failed exactness and higher-order BDF2–BDF5 collapsed to first-order global accuracy.

## Decision

1. **Gate order promotion in `nordsieck_commit_step`**:
   - Add an `allow_order_increase: bool` parameter to `nordsieck_commit_step` in `crates/02_engines/engine_diffeq/src/nordsieck.rs` and guard `nordsieck_seed_next_order` and `*order += 1` with `if allow_order_increase && *order < max_order`.
   - Pass `true` from `BdfStepper::step_impl` so `BdfStepper` retains its existing startup behavior.
2. **Track slope availability in `DaeSolver`**:
   - Add `#[cfg_attr(feature = "serde", serde(default))] slope_initialized: bool` to `DaeSolver<T>`, initialized to `false` in `try_new`, `reset`, and `try_init_history`.
   - In `DaeSolver::step_impl`, capture `let had_slope = self.slope_initialized;`, pass `had_slope` as `allow_order_increase` to `nordsieck_commit_step`, set `self.slope_initialized = true` only after commit succeeds (preserving transactional rollback on Newton failure), and return `T::ZERO` for `error_norm` when `!had_slope`.
3. **Preserve `#![no_std]`, zero-allocation, and public API invariants**:
   - Keep all public signatures, `SolverWorkspace` capacities, and `history_len` unchanged.
   - Add `VerifiedAllocator` regression tests for linear DAE exactness (lazy and `try_init_history`), variable step size between step 1 and step 2, zero step-1 `error_norm`, serde default compatibility, and order-2+ convergence on $y_0' = -y_0, y_1 = y_0$.

## Consequences

- Step 1 of `DaeSolver` populates `history[1] = y_1 - y_0` while staying at order 1 with `error_norm == 0`, without corrupting `history[2]`.
- Starting at step 2, `corr` is a true $O(h^2)$ curvature estimate, restoring linear DAE exactness and higher-order BDF convergence across constant and variable initial step sizes.
- Deserializing older `DaeSolver` states without `slope_initialized` defaults safely to `false` via `#[serde(default)]`, deferring order promotion by one step without corrupting Nordsieck history.
