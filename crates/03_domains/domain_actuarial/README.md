# `domain_actuarial`

Zero-allocation `#![no_std]` Tier 3 actuarial mathematics crate for **OxidizeMath**, covering life contingencies, collective risk theory, non-life loss reserving, empirical Bayes credibility, and Extreme Value Theory (`GEV`, `GPD`, and tail-dependent copulas).

## 1. Overview & Architecture

`domain_actuarial` sits in Tier 3 (`crates/03_domains/domain_actuarial`) with strict Tier 0 foundation dependencies (`libm`, `math_diagnostics`, `thiserror`, `verified_engine`, optional `serde`) and zero `std` requirement, compiling cleanly for `x86_64-unknown-linux-gnu`, `wasm32-unknown-unknown`, and `thumbv7em-none-eabihf`.

The crate is organized into four cohesive actuarial sub-domains:

- **`actuarial::mortality`**: Gompertz–Makeham, Weibull, and Constant Hazard mortality laws; rank-1 SVD Lee–Carter fitting; discrete radix life tables ($A_x$, $\ddot{a}_x$, ${}_t V_x$); zero-allocation RK4 continuous Thiele reserve ODE solver; and Greenwood (1926) survival standard errors.
- **`actuarial::risk`**: Panjer $(a, b, 0)$ compound aggregate loss recursion, Excess-of-Loss (`XL`) and stop-loss reinsurance layer pricing, and deterministic Pollaczek–Khinchine heavy-tailed Pareto ruin probabilities.
- **`actuarial::reserving`**: Mack (1993) distribution-free Chain-Ladder `IBNR` with analytic reserve standard errors, Bornhuetter–Ferguson reserving, and Bühlmann–Straub empirical Bayes credibility.
- **`actuarial::evt`**: Generalized Extreme Value (`GEV`) Hosking PWM estimation, Generalized Pareto (`GPD`) Peaks-Over-Threshold Solvency II `99.5%` SCR / `99.6%` PML / Expected Shortfall, and tail-dependent `Clayton`, `Gumbel`, and `Student-t` copulas.

## 2. Developer Instructions

Run the actuarial benchmark and security bounds suites:

```bash
cargo test -p domain_actuarial --all-features
cargo test --doc -p domain_actuarial --all-features
```

Verify `#![no_std]` embedded compatibility and strict Clippy compliance:

```bash
cargo check -p domain_actuarial --no-default-features --target thumbv7em-none-eabihf
cargo clippy -p domain_actuarial --all-targets --all-features -- -D warnings
```

### Quick Start

```rust
# use domain_actuarial::__doctest_facade as oxidizemath;
use oxidizemath::actuarial::evt::GpdDistribution;

let gpd = GpdDistribution::new(8.0, 0.40).unwrap();
let scr_995 = gpd.var_at(10.0, 0.20, 0.995).unwrap();
assert!((scr_995 - 77.47).abs() < 0.10);
```
