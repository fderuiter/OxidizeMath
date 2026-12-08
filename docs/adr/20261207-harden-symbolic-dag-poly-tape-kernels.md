# ADR 20261207: Harden Symbolic DAG, Polynomial, and Wengert Tape Kernels

## Status

Accepted

## Context

Following the introduction of `engine_symbolic` and unified `ReverseTape` differentiation in [ADR 20261204](20261204-arena-dag-engine-symbolic-and-wengert-tape.md), an audit identified 21 correctness, domain-soundness, numerical-stability, and capacity defects across four kernel families:

1. **Symbolic DAG Canonicalization & Real-Domain Soundness**: Product power coalescing sorted by raw `NodeId` rather than `(base, exponent)`, `simplify_fraction` skipped multi-factor `Mul` quotients, and rewrites (`0 * u`, `u - u`, `u / u`, `u^0`, `1^u`, `(u^p)^q`, `u^p * u^q`) collapsed across singular or undefined real domains while `Pow` evaluation dropped `NaN` bases.
2. **DAG Memoization, Traversal Depth, CSE Lowering & Error Mapping**: Multi-variable differentiation overflowed single-pass `memo_keys` capacity and fixed 128-slot traversal stacks; explicit axis `"E"` was shadowed by Euler's constant; `to_expr` unrolled shared DAGs exponentially instead of lowering directly to CSE bytecode; and `EvalError` variants were erased to `SymbolicError::CapacityExceeded`.
3. **Polynomial Scaling, Sturm Isolation & Integer `ring_gcd`**: Unscaled `normalize_linf` tolerances and global `poly_div_rem_into` thresholds wiped out small Sturm remainders and dropped large/ULP-separated roots, `poly_gcd_workspace_bytes` under-budgeted extended GCD scratchpads, and naive integer `pseudo_div_rem` overflowed `i64` in `pure_math::algebra::Polynomial::ring_gcd`.
4. **Wengert Tape Bounds, Pullbacks, Rendering Clamps & `domain_ai` Adapters**: `ReverseTape::value`/`grad` checked slice capacity instead of `self.num_vars`; `softplus`, `powf(0, 0)`, all-`-inf` `softmax_slice`, and `f32` `layer_norm` suffered underflow, `NaN`, or overflow; rendering kernels lacked optical-depth and `0.99` splat-opacity clamps; `VolumetricRadianceNeRF` rejected `> 256` rays and truncated `query` at 64 hidden units; and `Transformer` omitted causal decoder masking, head/decoder-aware capacity sizing, and full multi-layer gradient extraction.

## Decision

1. **Domain-Guarded DAG Canonicalization & Direct CSE Bytecode Lowering**:
   - Introduce iterative `#![no_std]` real-domain predicates in [`dag/domain.rs`](../../crates/02_engines/engine_symbolic/src/dag/domain.rs) and guard all domain-sensitive rewrites in [`simplify.rs`](../../crates/02_engines/engine_symbolic/src/dag/simplify.rs) and [`simplify_mul.rs`](../../crates/02_engines/engine_symbolic/src/dag/simplify_mul.rs).
   - Double `memo_keys` capacity with 50%-load flushing in [`diff.rs`](../../crates/02_engines/engine_symbolic/src/dag/diff.rs) and size iterative stacks to `3 * MAX_DAG_DEPTH + 1`.
   - Add `Instruction::TeeLocal(u16)`, `Instruction::LoadLocal(u16)`, and `CompiledExpr::from_instructions` via [`compiled_vm.rs`](../../crates/01_pure/math_commons/src/ast/compiled_vm.rs), prioritize explicit axes/params before universal constants, lower shared DAG nodes directly to CSE bytecode in [`bridge_helpers.rs`](../../crates/02_engines/engine_symbolic/src/dag/bridge_helpers.rs), bound `to_expr` at `4_096` nodes, and map `EvalError` categories accurately in [`bridge.rs`](../../crates/02_engines/engine_symbolic/src/dag/bridge.rs) and [`custom_christoffel.rs`](../../crates/03_domains/domain_physics/src/physics/high_energy/general_relativity/custom_christoffel.rs).
2. **Scale-Consistent Polynomial Solvers & Subresultant Integer `ring_gcd`**:
   - Apply `RealField::ldexp` coordinate scaling, `1 / norm` tolerances, per-coefficient cancellation noise bounds, unclamped Sturm sign variations, and ULP-level bisection across [`univariate.rs`](../../crates/02_engines/engine_symbolic/src/poly/univariate.rs), [`gcd.rs`](../../crates/02_engines/engine_symbolic/src/poly/gcd.rs), [`yun.rs`](../../crates/02_engines/engine_symbolic/src/poly/yun.rs), and [`sturm.rs`](../../crates/02_engines/engine_symbolic/src/poly/sturm.rs).
   - Add defaulted `IBig` lift hooks on [`EuclideanDomain`](../../crates/01_pure/pure_math/src/pure_math/algebra/traits.rs) and run Collins-Brown subresultant PRS in [`subresultant.rs`](../../crates/01_pure/pure_math/src/pure_math/algebra/polynomial/subresultant.rs) with non-negative `content()` and overflow-safe scalar GCD in [`euclid.rs`](../../crates/01_pure/pure_math/src/pure_math/algebra/polynomial/euclid.rs).
3. **Hardened `ReverseTape` Kernels & `domain_ai` Adapters**:
   - Enforce `var.index() < self.num_vars` in [`wengert.rs`](../../crates/02_engines/engine_symbolic/src/tape/wengert.rs), stabilize `softplus`/`powf`/`softmax_slice`/`layer_norm`, and clamp optical depth `>= 0` and splat opacity to `[0, 0.99]` with zero saturated partials in [`ops_render.rs`](../../crates/02_engines/engine_symbolic/src/tape/ops_render.rs).
   - Chunk `<= 256` rays in [`VolumetricRadianceNeRF::backward_into`](../../crates/03_domains/domain_ai/src/ai/sds/nerf_tape.rs), add `try_backward`, remove the 64-unit `query` cap, and add causal decoder masking, head/decoder-aware `tape_capacity`, and zero-allocation `backward_all_on_workspace` in [`tape_grad.rs`](../../crates/03_domains/domain_ai/src/ai/transformer/tape_grad.rs).

## Consequences

- **Positive**: All 21 defects are resolved while preserving `#![no_std]` + `alloc` compatibility, `Certified` public signatures in `pure_math` and `math_commons`, and zero-allocation `VerifiedEngine::run_verified` hot-loop invariants.
- **Neutral**: Additive public API additions (`Instruction::TeeLocal`/`LoadLocal`, `CompiledExpr::from_instructions`, defaulted `EuclideanDomain` hooks, `VolumetricRadianceNeRF::try_backward`, and `Transformer::backward_all_on_workspace` with `*GradsMut` views) are recorded in [`api_baseline.json`](../../apps/unified_verification/api_baseline.json).
