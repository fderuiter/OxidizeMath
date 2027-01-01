# ADR: 4-Row Parallel Accumulator Kernel for Small-Matrix Replicator Fitness

## Status

Accepted (2026-12-31)

## Context

In `crates/01_pure/pure_math/src/pure_math/analysis/evolutionary/strategies.rs`, `MatrixPayoff::eval_fitness_checked` evaluated small payoff matrices ($n \le 64$) one row at a time via `out_slice.iter_mut().zip(rows.chunks_exact(n))` using a single scalar `f64` accumulator. Under release builds, this emitted per-call integer division (`div`), non-inlined iterator calls per row, and serial floating-point latency chains. Similarly, `ReplicatorDynamics::derivative_in_place` in `crates/01_pure/pure_math/src/pure_math/analysis/evolutionary/replicator.rs` accumulated `average_fitness` in a single scalar variable.

## Decision

1. **Safe zero-allocation 4-row parallel accumulator kernel (`crates/01_pure/pure_math/src/pure_math/analysis/evolutionary/strategies.rs`)**:
   - Mark `MatrixPayoff::eval_fitness_checked` as `#[inline]` while keeping `#[verified_engine::verified]`, early return for `n == 0`, and the `n > SMALL_MATRIX_THRESHOLD` fallback to `DenseMatrix::mul_to` unchanged.
   - Add an `#[inline]` + `#[verified_engine::verified]` helper `matvec_small_4row` using direct slice splitting (`split_at(n)`) and indexing over four simultaneous row accumulators (`acc0..acc3`) plus a scalar row tail loop for `n % 4 != 0`.
   - Preserve strict left-to-right IEEE-754 summation order (`j = 0..n`) per row so results remain bit-exact with `DenseMatrix::mul_to`.
2. **Four-way chunked `average_fitness` accumulation (`crates/01_pure/pure_math/src/pure_math/analysis/evolutionary/replicator.rs`)**:
   - Add an `#[inline]` + `#[verified_engine::verified]` helper `dot_product_4way` using `as_chunks::<4>()` with four independent `f64` accumulators reduced via `(s0 + s1) + (s2 + s3)` plus a scalar tail loop, enabling packed `mulpd`/`addpd` auto-vectorization without unsafe code or heap allocation.
3. **Edge-case parity and zero-allocation regression tests (`crates/01_pure/pure_math/src/pure_math/analysis/evolutionary/replicator_tests.rs`)**:
   - Add `test_edge_sizes_signed_non_uniform_parity_and_zero_alloc` covering `n = 1, 2, 3, 4, 5, 10, 64` with signed, non-uniform matrices and state vectors, asserting bit-exact parity (`to_bits()`) with `DenseMatrix::mul_to`, zero heap allocation via `VerifiedEngine::run_verified`, and `derivative_in_place` accuracy within `TOLERANCE_STANDARD`.

## Consequences

- Release disassembly of `ReplicatorDynamics::derivative_in_place` confirms zero `div` instructions and zero non-inlined iterator calls, with packed SSE2 `mulpd`/`addpd` in both the 4-row matrix-vector kernel and 4-way `average_fitness` dot product.
- `bench_replicator` (10x10 matrix, 1,000,000 `derivative_in_place` calls + 10,000-step RK4 simulation) improves from 75.65 ms / 5.21 ms median baseline to 67.47 ms (best 60.30 ms) / 4.24 ms median with identical dummy checksum (`-2866.830440294847`).
- Preserves all public signatures, panic messages, `GameTheoryError` checks, `#[verified_engine::verified]` zero-allocation guarantees, and bit-exact parity with `DenseMatrix::mul_to`.
