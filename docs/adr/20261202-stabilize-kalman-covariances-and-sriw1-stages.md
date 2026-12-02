# ADR 20261202: Stabilize Kalman Covariances and Multi-Channel SRIW1 Stages

## Status

Accepted

## Context

Following the promotion of `KalmanFilter`, `FastCvKalman`, and `Sriw1Solver` into Tier 2 [`engine_diffeq`](../../crates/02_engines/engine_diffeq/README.md) under [ADR 20261127](20261127-enforce-tier-dag-and-kernel-promotion.md), three numerical and contract defects remained across state estimation and stochastic Runge-Kutta integration:

1. **Unchecked Measurement Subtraction & Unstabilized Posterior Covariance in `KalmanFilter`**: [`kalman.rs`](../../crates/02_engines/engine_diffeq/src/kalman.rs) evaluated `measurement - z_pred` before checking `measurement.len()`, `H`, or `R` dimensions — turning mismatched inputs inside fallible `KalmanFilter::update` into `nalgebra` panics (`SIGABRT` under `[profile.release]` `panic = "abort"` in [`Cargo.toml`](../../Cargo.toml)) — and updated `self.covariance` via `(I - K H) P`, which loses symmetry and positive-semidefiniteness under diffuse priors in `f32` and `f64`.
2. **Unscaled Zero-Step Process Noise & Asymmetric Updates in `FastCvKalman` and `ConstantVelocityModel`**: [`fast_cv.rs`](../../crates/02_engines/engine_diffeq/src/fast_cv.rs) added unscaled `process_var` even when `dt <= 0.0`, diverged from `dt`-scaled continuous-to-discrete noise conventions in [`tracking.rs`](../../crates/03_domains/domain_engineering/src/engineering/radar/tracking.rs), and updated `cov[0][1]` and `cov[1][0]` with asymmetric scalar subtraction formulas.
3. **Incomplete Multi-Channel Rößler Stages in `Sriw1Solver`**: [`sriw1.rs`](../../crates/02_engines/engine_diffeq/src/sriw1.rs) evaluated only single-channel `j == k` second derivatives for $I_{(0, j)}$ and pure diagonal $I_{(j, j, j)}$ triple integrals, omitting cross-channel Itô Laplacian curvature $\frac{1}{2}\sum_{k} (D^2 g_j)(g_k, g_k) I_{(0, j)}$ and mixed commutative triple integrals from Rößler (2010), degrading multi-channel commutative convergence from strong order $1.5$ to $1.0$.

## Decision

1. **Dimension-Validated Bucy-Joseph `KalmanFilter` Updates (`engine_diffeq::kalman`)**:
   - Validate `covariance` (`n x n`), `measurement.len()`, `H` (`m x n`), and `R` (`m x m`) before computing `measurement - z_pred`, returning `KalmanError::Math(MathError::DimensionMismatch { .. })` without mutating filter state.
   - Reject non-finite or singular innovations without mutating `state` or `covariance`, skip `predict` mutation when `!(dt > 0 && dt.is_finite())`, and propagate covariances via the symmetrized Bucy-Joseph quadratic update $(I - K H) P (I - K H)^T + K R K^T$.

2. **Synchronized `dt` Scaling & Closed-Form `2x2` Bucy-Joseph Updates (`fast_cv.rs`, `tracking.rs`)**:
   - Guard `FastCvKalman::predict` and `ConstantVelocityModel` when `!(dt > 0.0 && dt.is_finite())`, scale isotropic process noise by `dt` (`process_var * dt`), and compute the closed-form `2x2` Bucy-Joseph covariance update $A P A^T + K R K^T$ with shared off-diagonals in `FastCvKalman::update`.

3. **Full Multi-Channel Commutative Rößler Stages (`sriw1.rs`, `sriw1/stages.rs`)**:
   - Extract private stage helpers into `crates/02_engines/engine_diffeq/src/sriw1/stages.rs` to keep every file `<= 500` lines and every function `<= 60` lines without changing [`api_baseline.json`](../../apps/unified_verification/api_baseline.json) or `Sriw1Solver::scratch_len`.
   - Accumulate full multi-channel Itô Laplacian curvature $\frac{1}{2}\sum_k (D^2 g_j)(g_k, g_k) I_{(0, j)}$ alongside odd-symmetrized triple integrals $\frac{1}{6} L_w(L_w g_w) - \frac{1}{2}\Delta t \sum_k L^k(L^k g_w)$ using normalized directional perturbations $\hat{w} = \Delta W / \|\Delta W\|$ (skipping directional perturbations when $\|\Delta W\| = 0$ or `wiener_dim == 0`).

## Consequences

- **Positive**: Eliminates `SIGABRT` traps on mismatched measurements, preserves symmetric positive-semidefinite covariances and forward sensor updates under diffuse `f32`/`f64` priors, maintains exact parity across `TrackingFilter`, `FastCvKalman`, and `FastEkf`, and restores strong order `1.5` convergence on multi-channel commutative SDEs under both Itô and Stratonovich calculi.
- **Neutral**: Preserves `#![no_std]`, zero dynamic heap allocations under `VerifiedAllocator`, all public signatures in `apps/unified_verification/api_baseline.json`, and `Sriw1Solver::scratch_len` workspace capacity bounds.
