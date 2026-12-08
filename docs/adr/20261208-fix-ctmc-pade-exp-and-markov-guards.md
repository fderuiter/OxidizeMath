# ADR 20261208: Fix CTMC Padé(6,6) Matrix Exponential and Markov Input Guards

## Status

Accepted

## Context

Inspection of [`pure_math::statistics::markov`](../../crates/01_pure/pure_math/src/pure_math/statistics/markov/mod.rs) identified three numerical and input-validation defects:

1. **Corrupted Padé Matrix Exponential and Unbounded Scaling in CTMC**:
   - [`ctmc/mod.rs`](../../crates/01_pure/pure_math/src/pure_math/statistics/markov/ctmc/mod.rs) (`ContinuousMarkovChain::matrix_exponential`) mixed Padé(5,5) constants with swapped odd/even polynomial terms ($U$ and $V$), producing $(V - U)^{-1}(V + U) \approx \exp(2Gt)$ instead of $\exp(Gt)$.
   - Scaling used threshold `1.0` and computed `2.0^s` without guarding against non-finite norms, `s > 1022`, or scalar overflow (`f32`/`f64`), and `matrix_norm_1` used `f64::max` which silently swallowed `NaN` column sums.
2. **Unchecked Transient State Indexing in Absorption Times**:
   - `ContinuousMarkovChain::expected_absorption_times` indexed `self.generator[(idx_i, idx_j)]` without validating `idx < self.num_states`, causing out-of-bounds panics instead of returning `MarkovError::InvalidState`.
3. **Division by Zero in Single-Sample `TransitionTensor::average_transition`**:
   - [`tensor.rs`](../../crates/01_pure/pure_math/src/pure_math/statistics/markov/tensor.rs) divided by `num_samples - 1`, producing division by zero and `NaN` when `num_samples == 1`.

## Decision

1. **Exact Padé(6,6) Coefficients, Polynomial Assembly, and Overflow Guards**:
   - Use exact Padé(6,6) coefficients ($c_0 = 1$, $c_1 = \frac{1}{2}$, $c_2 = \frac{5}{44}$, $c_3 = \frac{1}{66}$, $c_4 = \frac{1}{792}$, $c_5 = \frac{1}{15840}$, $c_6 = \frac{1}{665280}$) with odd polynomial $U = A(c_5 A^4 + c_3 A^2 + c_1 I)$ and even polynomial $V = c_6 A^6 + c_4 A^4 + c_2 A^2 + c_0 I$.
   - Scale to $\|A\|_1 \le 0.25$ via `s = (norm / 0.25).log2().ceil()` and return `MarkovError::Math(MathError::NumericalError)` on non-finite norms, `s > 1022`, or non-finite/non-positive `scale`, registering the static reason in [`math_serde.rs`](../../crates/01_pure/math_commons/src/error/math_serde.rs).
   - Propagate non-finite column sums immediately in `matrix_norm_1`.
2. **Explicit Transient State Bounds Validation**:
   - Validate `idx < self.num_states` for all indices in `expected_absorption_times` before indexing `self.generator`, returning `MarkovError::InvalidState` on out-of-bounds indices while preserving `MarkovError::SingularMatrix` for duplicate valid indices.
3. **Single-Sample Midpoint Evaluation & Out-of-Line Tests**:
   - Handle `num_samples == 1` in `TransitionTensor::average_transition` by evaluating `transition_matrix_at` at the interval midpoint `(start_time + end_time) / 2` with full `TimeIndex` and bounds validation.
   - Extract `tensor.rs` inline unit tests to `tensor/tests.rs` via `#[cfg(test)] mod tests;` while keeping `tensor.rs` in place to preserve the `Certified` API baseline path without SemVer churn.

## Consequences

- **Positive**: Restores `f64`-accurate $\exp(Gt)$ transition probabilities across CTMC callers, eliminates out-of-bounds panics in `expected_absorption_times`, prevents `NaN` in single-sample `average_transition`, and keeps all source files well below the 500-line ceiling.
- **Neutral**: Preserves all public signatures, error types, module paths, and `Certified` API baseline locks in `pure_math` and `math_commons`.
