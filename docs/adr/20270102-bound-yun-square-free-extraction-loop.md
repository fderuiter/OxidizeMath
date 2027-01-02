# ADR: Bound Yun Square-Free Extraction Loop and Validate Coefficient Finiteness

## Status

Accepted (2027-01-02)

## Context

In `crates/02_engines/engine_symbolic/src/poly/yun.rs`, `yun_square_free_into` computes an approximate initial GCD $c_0 = \gcd(f, f')$ via `poly_gcd_into` and enters `yun_extract_factors` whenever `nc0 > 1`. Inside `yun_extract_factors`, the loop `while nz > 0 && nw > 1` had no upper bound on the multiplicity counter `mult` and no finiteness guard on active coefficients.

Under floating-point perturbation near a multiple root (for example `[-0.03125 + 3e-8, 0.3125, -1.0, 1.0]` with `tol = 1e-6`), `c0` can have degree $\ge 1$ while subsequent `poly_gcd_into(w, z, tol)` calls return a constant (`ng == 1`). In that regime, `w` never shrinks while `subtract_deriv` updates `z` on every iteration, causing `z` to diverge and `yun_square_free_into` to hang indefinitely. Additionally, `poly_effective_len` uses `<= tol`, which does not strip `NaN` coefficients, allowing non-finite inputs to propagate into the polynomial division and GCD routines.

## Decision

1. **Validate input coefficient finiteness**:
   - In `yun_square_free_into`, validate that every coefficient in `coeffs[..eff]` is finite using a zero-allocation `#![no_std]` helper `ensure_finite`, returning `Err(SymbolicError::NonFiniteValue)` if any input coefficient is `NaN` or infinite.
2. **Bound the `yun_extract_factors` loop by polynomial degree**:
   - Pass `max_mult = nf - 1` (i.e. $\deg(f)$) from `yun_square_free_into` into `yun_extract_factors`.
   - At the top of `while nz > 0 && nw > 1`, return `Err(SymbolicError::DepthLimitExceeded { limit: max_mult })` when `mult >= max_mult`, matching the bounded-iteration convention in `crates/02_engines/engine_symbolic/src/poly/sturm.rs`.
   - Verify on each iteration that all active coefficients in `w[..nw]` and `z[..nz]` remain finite, returning `Err(SymbolicError::NonFiniteValue)` otherwise.
3. **Preserve exact pure-power behavior and public contracts**:
   - An exact pure-power polynomial $c(x - a)^d$ executes $d - 1$ iterations (`mult = 1..d-1`), exits with `nz == 0` at `mult == d`, and emits $(x - a)^d$ after the loop, so `mult >= max_mult` never rejects valid exact inputs.
   - Public function signatures, `yun_workspace_bytes`, the `#![no_std]` zero-allocation workspace contract, and `SymbolicError` variants remain unchanged.

## Consequences

- `yun_square_free_into` is guaranteed to terminate in at most $\deg(f)$ extraction iterations with zero heap allocation and deterministic `SymbolicError` diagnostics on perturbed multiple roots and non-finite inputs.
- Regression tests in `crates/02_engines/engine_symbolic/src/tests.rs` and `crates/02_engines/engine_symbolic/tests/hardening_regressions.rs` lock in termination on the perturbed cubic, exact pure-power `(x - 2)^4` factorization, and `NaN`/infinite input rejection.
