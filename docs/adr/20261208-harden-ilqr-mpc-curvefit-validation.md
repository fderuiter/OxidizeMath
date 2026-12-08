# ADR 20261208: Harden Entry Validation in iLQR, MPC, and CurveFit

## Status

Accepted

## Context

Three entry points in Tier 2 [`engine_opt`](../../crates/02_engines/engine_opt/README.md) accepted malformed dimensions, non-finite inputs, or capacity-violating metadata without failing closed:

1. **Unchecked Horizon Products and Unvalidated Box Bounds (`ilqr`)**: `validate_ilqr_inputs` computed `(cfg.horizon + 1) * nx` and `cfg.horizon * nu` without overflow checks and did not reject `NaN`, `+inf` lower bounds, or `-inf` upper bounds (including one-sided `Some`/`None` bounds). Downstream routines in `ilqr::box_qp`, `ilqr::rollout`, and `ilqr::cost` treat any non-finite bound as disabled, silently dropping constraints.
2. **Missing Zero-Dimension, Finiteness, and Tightening Overflow Guards (`mpc`)**: `validate_mpc_problem` omitted `nx == 0 || nu == 0` checks (reaching `debug_assert!(nx >= 1 && nu >= 1)`), omitted finiteness checks on `q_diag`, `qf_diag`, `r_diag`, `x_ref`, and `u_ref`, and did not reject `NaN` or impossible infinite bounds. In `build_tightened_bounds`, finite one-sided bounds near `f64::MAX` or `f64::MIN` shifted by `state_margin` could overflow to infinity and silently disable state barriers.
3. **Unchecked Stack Buffer Length (`fit::CurveFit`)**: `CurveFit::new` stored `coeff_len` without enforcing the 5-element `[f64; 5]` array capacity invariant, allowing out-of-bounds slice panics in `coefficients()`, `centered_polynomial()`, and `eval()`.

## Decision

1. **Checked Horizon Arithmetic and Shared Box-Bound Validation (`engine_opt::ilqr`)**:
   - Replace unchecked horizon products in `validate_ilqr_inputs` with `checked_add` and `checked_mul`, returning `OptError::InvalidDimension` on overflow or mismatch.
   - Add `pub(crate) fn validate_box_bounds` rejecting length mismatches (`OptError::InvalidDimension`), `NaN` entries (`OptError::NonFiniteInput`), and `+inf` lower bounds, `-inf` upper bounds, or `lo > hi` (`OptError::InvalidParameter`), while preserving `f64::NEG_INFINITY` lower bounds and `f64::INFINITY` upper bounds as disabled per-component bounds.
2. **Fail-Closed MPC Entry Validation and Overflow-Safe Tightening (`engine_opt::mpc`)**:
   - Guard `nx == 0 || nu == 0` in `validate_mpc_problem` before `debug_assert!`, validate finiteness of `q_diag`, `qf_diag`, `r_diag`, `x_ref`, and `u_ref`, and reuse `validate_box_bounds` on `(x_min, x_max)` and `(u_min, u_max)`.
   - Guard tightened finite bounds in `build_tightened_bounds` using overflow-safe half-spans (`0.5 * hi - 0.5 * lo`) and return `OptError::NumericalInstability` if any finite tightened bound overflows to infinity.
3. **Capacity-Safe `CurveFit` Constructors (`engine_opt::fit`)**:
   - Clamp `coeff_len` to `coeffs.len()` (`5`) inside `CurveFit::new` to preserve the infallible SemVer signature while enforcing `self.coeff_len <= 5`.
   - Add `CurveFit::try_new` returning `Result<Self, FitError>` with `FitError::InvalidDomain` when `coeff_len > 5`, and record the additive public method in [`engine_opt.json`](../../apps/unified_verification/api_baseline/engine_opt.json).

## Consequences

- **Positive**: `solve_ilqr` and `solve_mpc` fail closed with typed `OptError` diagnostics on invalid dimensions, arithmetic overflow, non-finite inputs, impossible bounds, and bound-tightening overflow; `CurveFit` never panics on out-of-range `coeff_len`.
- **Positive**: Preserves `#![no_std]` and optional `alloc` compatibility, zero heap allocations under `VerifiedAllocator`, existing behavior on all valid inputs (including disabled `-inf`/`+inf` bounds), `<= 500`-line source files, and `<= 60`-line functions.
- **Trade-offs**: Adds the additive `CurveFit::try_new` constructor to the `engine_opt` public API baseline.
