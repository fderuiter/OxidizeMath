# ADR: Quantitative Finance Engine — Positivity-Preserving CIR/QE, Multivariate Ogata Hawkes, Fourier Pricing, Rough Volterra FFT & Microstructure

- **Date**: 2026-12-07
- **Scope**: `engine_diffeq`, `domain_finance`, `math_explorer_gui`, `papers/quantitative_finance.tex`, `traceability.toml`

## Status

Accepted

## Context

OxidizeMath's `domain_finance` crate previously covered Black-Scholes-Merton European pricing, Kelly sizing, Markowitz portfolios, copula risk, and rating systems. Quantitative derivatives pricing, stochastic volatility calibration, affine fixed-income term structures, and high-frequency market microstructure require four foundational numerical engines that respect OxidizeMath's five-tier DAG, `#![no_std]` Tier 2 constraints, and zero-allocation `#[verified]` hot loops:

1. **Positivity-preserving variance & short-rate SDE steppers** (Exact CIR non-central chi-square and Andersen Quadratic-Exponential Heston) so variance never goes negative when the Feller condition $2\kappa\theta < \xi^2$ is violated.
2. **History-aware multivariate Hawkes simulation** via Ogata thinning with exact inter-jump exponential intensity decay ($R_{ij}(t^-) = R_{ij}(t_k) e^{-\beta_{ij}(t - t_k)}$).
3. **Safeguarded implied volatility inversion and Fourier/Volterra surface pricing** (rational Halley-Brent IV, Carr-Madan Heston FFT, Hagan SABR, hybrid Volterra FFT Rough Bergomi, CRR American binomial, Reiner-Rubinstein barriers, Kemna-Vorst geometric Asians).
4. **Affine short-rate term structures and Hawkes-driven microstructure** (Vasicek, CIR, 1-factor Hull-White, discrete price-time `LimitOrderBook`, Avellaneda-Stoikov market making, and Almgren-Chriss execution).

## Decision

1. **Tier 2 (`engine_diffeq`, `#![no_std]` compatible)**:
   - Added `cir_qe.rs` implementing `CirParams`, `CirExactStepper`, `AndersenQeParams`, `AndersenQeStepper`, and `HestonState`.
   - Added `ogata.rs` implementing `HawkesEvent`, `HawkesParams`, and `OgataThinningSolver` with caller-supplied scratch slices (`r_scratch`, `events_out`) and zero heap allocations.
2. **Tier 3 (`domain_finance`, zero peer `domain_*` edges)**:
   - Added Tier 2 dependencies (`engine_diffeq`, `engine_opt`, `engine_pde`, `num-complex`) without introducing any cross-domain coupling.
   - Added `implied_vol`, `options`, `vol_surface`, `rough_vol`, `yield_curves`, and `microstructure` modules under `domain_finance::finance`, all annotated with `#[verified]` and caller-provided scratch workspaces (`*_into`) verified with `heap_allocations == 0` under `VerifiedAllocator`.
3. **Traceability & Tier 5 GUI (`math_explorer_gui`)**:
   - Authored `papers/quantitative_finance.tex` and bound it in `traceability.toml` under `finance` and `quantitative_finance`.
   - Registered two feature-gated (`#[cfg(feature = "finance")]`) interactive workbenches in `apps/math_explorer_gui/src/tabs/financial_math/`:
     - `DerivativesRoughVolTool` with 2D `RoughVolSkewCartographer` (`ParameterAtlasController` over `(hurst, vol_of_vol)`).
     - `YieldMicrostructureTool` with 2D `YieldMicrostructureCartographer` (`ParameterAtlasController` over `(hawkes_alpha, risk_aversion)`).

## Consequences

- All Tier 2 stochastic primitives remain `#![no_std]` and compile cleanly for `thumbv7em-none-eabihf`.
- All Tier 3 pricing, Volterra FFT, and microstructure kernels execute with zero dynamic allocations in hot loops and full deterministic reproducibility via `OxidizeRng`.
- Both GUI workbenches are cleanly isolated behind `#[cfg(feature = "finance")]` so `core-only` builds remain unaffected, while full builds expose interactive smiles, yield curves, L2 order book depth, 2D parameter atlases, starter presets, and CSV/JSON/PNG/SVG exports.
