# ADR-20261207: Create `#![no_std]` Tier 3 `domain_actuarial` Crate, Tail-Dependent Copulas, Greenwood SE, and Interactive Actuarial Workbench

## Status
Accepted (2026-12-07)

## Context
OxidizeMath previously lacked a dedicated actuarial science domain crate, relied on `clinical_trials_statistics.tex` as a placeholder citation for copula and ruin modules, lacked Greenwood survival variance estimators in `domain_medicine`, and supported only Gaussian copulas (with zero asymptotic tail dependence $\lambda_L = \lambda_U = 0$) in `domain_finance` and the `PortfolioCopulaWorkbenchTool`.

## Decision
1. **Create `#![no_std]` Tier 3 Crate `crates/03_domains/domain_actuarial`**:
   - Strictly depends only on Tier 0 foundation crates (`libm`, `math_diagnostics`, `thiserror`, `verified_engine`, optional `serde`) and builds for `thumbv7em-none-eabihf` without `std`.
   - Provides four sub-domains:
     - `actuarial::mortality`: Gompertz--Makeham, Makeham, Weibull, Lee--Carter rank-1 SVD, discrete life tables & prospective reserves, zero-allocation RK4 continuous Thiele ODE solver, and Greenwood standard errors.
     - `actuarial::risk`: Panjer $(a, b, 0)$ aggregate loss recursion, XL & stop-loss reinsurance pricing, and deterministic Pollaczek--Khinchine heavy-tailed Pareto ruin solver.
     - `actuarial::reserving`: Mack (1993) Chain-Ladder with analytic reserve standard errors, Bornhuetter--Ferguson, and B\"uhlmann--Straub empirical Bayes credibility.
     - `actuarial::evt`: GEV (Hosking PWM), GPD Peaks-Over-Threshold Solvency~II `99.5%` SCR / `99.6%` PML / Expected Shortfall, and tail-dependent `Clayton`, `Gumbel`, and `Student-t` copulas.
2. **Cross-Domain Enhancements (Zero Sideways Tier-3 Edges)**:
   - Export `GreenwoodTimePoint`, `greenwood_standard_error`, and `kaplan_meier_with_greenwood` in `domain_medicine::medicine::clinical_trials::survival_analysis`.
   - Export `CopulaFamily`, `ClaytonCopula`, `GumbelCopula`, `StudentTCopula`, and `equicorr_crash_probability` in `domain_finance::finance::copula`.
   - Author `papers/actuarial_mathematics.tex`, register `actuarial` and `actuarial_mathematics` in `traceability.toml`, and update `[cite:actuarial_mathematics]` across actuarial, ruin, and copula modules.
3. **Facade & Interactive GUI Workbench**:
   - Wire `actuarial` feature into `oxidizemath`, `math_explorer`, `markdown_tests`, and `math_explorer_gui`.
   - Upgrade `PortfolioCopulaWorkbenchTool` with a `CopulaFamily` selector (`Gaussian`, `Student-t(4)`, `Clayton`, `Gumbel`).
   - Add interactive `ActuarialTab` (`#tab=actuarial`) with four views (`Life & Thiele`, `Panjer & Ruin`, `Chain-Ladder & Credibility`, `GPD & Tail Copulas`), `egui_plot` visualizations, striped audit tables, CSV/JSON import/export with `2 MiB` bounds and `FiniteStateGuard` validation, and `#state=` URL preset serialization.

## Consequences
- All actuarial benchmark invariants (SOA SULT `$96,534.59` $A_{35}$, `$153,530.90` discrete ${}_{20}V_{35}$, `$157,728.30` Thiele ${}_{20}\bar{V}_{35}$, `$5,563.00` Mack IBNR, `$833.33` B\"uhlmann--Straub, `0.5100%` Pareto ruin, `$77.47M` SCR / `$85.64M` PML, `38.81x` Clayton crash amplification) are verified by automated tests and zero-allocation `VerifiedEngine` proofs.
- Public API baselines (`apps/unified_verification/api_baseline/`) are regenerated to track the new `domain_actuarial`, `domain_medicine`, `domain_finance`, and `oxidizemath` exports.
