# ADR 20261208: Fix Polynomial Scaling and DAG Power Cancellation Guards

## Status

Accepted

## Context

Following [ADR 20261207](20261207-harden-symbolic-dag-poly-tape-kernels.md), four localized scaling and real-domain soundness defects remained in `engine_symbolic`:

1. **Quotient Trimming in `poly_div_rem_into`**: [`univariate.rs`](../../crates/02_engines/engine_symbolic/src/poly/univariate.rs) trimmed `quotient_out` against `lead_tol` proportional to `lead_b.abs()`, even though quotient coefficients scale inversely with `lead_b`, wiping out valid small quotients such as $x / (10^{10} x)$ in `f64` or $x / (10^4 x)$ in `f32`.
2. **Post-`ldexp` Unscaled Trimming in `poly_gcd_into`**: [`gcd.rs`](../../crates/02_engines/engine_symbolic/src/poly/gcd.rs) passed unscaled `tol` to `normalize_linf` after forward `ldexp` coordinate scaling and to `copy_monic` after inverse `-shift` scaling, wiping out small-root polynomials ($x - 10^{-12}$) or stripping leading terms on unscaled large-root GCDs ($x - 10^{12}$).
3. **Unscaled Bézout Cofactor Trimming in `poly_extended_gcd_into`**: [`gcd.rs`](../../crates/02_engines/engine_symbolic/src/poly/gcd.rs) initialized Bézout cofactors inversely to input norms ($1 / \|A\|_\infty$, $1 / \|B\|_\infty$) but trimmed them against unscaled `tol` in `step_bezout` and `finalize_extended_gcd`, collapsing cofactors on large-norm inputs.
4. **Incomplete Power Cancellation Guard in `ArenaDag::div`**: [`simplify_mul.rs`](../../crates/02_engines/engine_symbolic/src/dag/simplify_mul.rs) checked only `is_definitely_nonzero(base_a)` in `cancel_factor_against_den`, allowing undefined real power ratios such as $(-(x^2 + 1))^{0.5} / (-(x^2 + 1))^{0.5}$, $(-(x^2 + 1))^{1.5} / (-(x^2 + 1))^{0.5}$, and $(x^2 + 1)^{\ln(x)} / (x^2 + 1)^{\ln(x)}$ to cancel instead of preserving `NaN`.

## Decision

1. Remove `lead_tol` in `poly_div_rem_into` and trim `quotient_out[..q_cap]` with `T::ZERO`, matching `remainder_out` because pivot noise is already filtered by `pivot_tol`.
2. Pass `T::ZERO` to `normalize_linf` after forward coordinate shifts and to `copy_monic` after inverse coordinate shifts in `poly_gcd_into`, matching `yun.rs` and `sturm.rs`.
3. Scale cofactor trimming in `step_bezout` by `tol.max(T::EPSILON * T::from_usize(out_len.max(4))) * contrib_scale` (where `contrib_scale` combines `poly_max_norm` of `u0` and `q * u1`) and in `finalize_extended_gcd` by `tol * poly_max_norm(...)`.
4. Guard `cancel_factor_against_den` with `self.is_definitely_nonzero(fac_a)` and `self.is_definitely_nonzero(fb[j])` so undefined real powers remain uncancelled while valid integer-exponent cancellations on non-zero negative bases and positive-base cancellations are preserved.
5. Add regression coverage in [`hardening_regressions.rs`](../../crates/02_engines/engine_symbolic/tests/hardening_regressions.rs).

## Consequences

- **Positive**: Restores exact algebraic identities across scaled polynomials and real-domain soundness for power ratios without changing public signatures, `#![no_std]` / optional `alloc` support, zero `unsafe` invariants, or workspace byte budgets.
- **Neutral**: No API baseline or traceability manifest changes are required.
