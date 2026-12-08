# ADR 20261207: Align Battery Degradation Calibration Bounds and Post-Clamp Residuals

## Status

Accepted

## Context

`calibrate_electrochemical_model` in Tier 3 [`domain_engineering`](../../crates/03_domains/domain_engineering/README.md) clamped the optimization variable $\ln(N_{70})$ to fixed bounds `[-2.0, 18.0]` and computed `rmse` and `r_squared` from the pre-clamp Levenberg-Marquardt parameters before constructing the final `ElectrochemicalAgingModel` via `with_dod_law(fitted_alpha, base.beta())`, which clamps $\alpha \in [1.0, 1.0 \times 10^9]$. Under elevated stress regimes (such as `80%` DoD, `45 °C`, and `2.0C`), $\alpha$ could hit the clamp ceiling, causing reported `rmse` and `r_squared` metrics to diverge from the actual residuals of `fit.model.capacity(...)`.

## Decision

1. Compute the exact feasible effective cycle-life bounds $[N_{70,\min}, N_{70,\max}]$ corresponding to $\alpha \in [1.0, 1.0 \times 10^9]$ at the calibration `dod`, temperature, and C-rate, and clamp $\ln(N_{70})$ to $[\ln(N_{70,\min}), \ln(N_{70,\max})]$ during stack-allocated Levenberg-Marquardt optimization.
2. Construct the clamped `ElectrochemicalAgingModel` first and evaluate `sse`, `rmse`, and `r_squared` directly from `calibrated.capacity(Cycles::new(x), dod).as_f64()` over all finite `(cycles, capacity)` samples with zero dynamic heap allocations.

## Consequences

- **Positive**: Guarantees that `CalibratedAgingFit.rmse` and `CalibratedAgingFit.r_squared` match `fit.model` residuals to machine precision across all stress regimes without changing any public API signatures in [`domain_engineering.json`](../../apps/unified_verification/api_baseline/domain_engineering.json).
- **Positive**: Preserves `#![no_std]` compatibility and zero dynamic heap allocations inside `#[verified_engine::verified]`.
- **Trade-offs**: Adds one linear pass over `samples` to compute post-clamp residuals directly against `calibrated.capacity`.
