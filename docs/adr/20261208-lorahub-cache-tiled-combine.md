# ADR 20261208: Layer-Outer Cache-Tiled LoRAHub Combination

## Status

Accepted

## Context

`LinearCombinationStrategy::combine` in [`domain_ai`](../../crates/03_domains/domain_ai/README.md) previously allocated the entire output `LoraStateDict` from `modules[0]` and iterated over `modules[1..]` outside all layer tensors. For large ensembles (such as 10 modules of 3 `1000x1000` `f64` layers in `bench_lorahub`), each module pass evicted the 24 MB output matrices from CPU caches, repeated `HashMap::get` lookups per layer, and scanned `.iter().count()` because `LoraStateDict` lacked a `len` helper. In addition, `compose_low_rank_adapters` iterated module-outer and allocated temporary scaled matrices (`a_i * w`, `b_i * w`) on every step.

## Decision

1. **Internal Sizing Helpers (`LoraStateDict`)**: Add `pub(crate) fn len(&self) -> usize` and `pub(crate) fn with_capacity(capacity: usize) -> Self` to `LoraStateDict` so callers can query key counts in $O(1)$ and preallocate output maps without altering the SemVer-locked public API baseline.
2. **Layer-Outer L1-Tiled Combination (`strategies.rs`)**: Refactor `LinearCombinationStrategy::combine` to validate key counts upfront, collect `&[f64]` layer slices once per key, and accumulate into each output matrix in 4,096-element (32 KiB) tiles via `combine_weighted_slices_tiled`. Each tile initializes from `modules[0] * weights[0]` and accumulates `modules[1..]` in module order to preserve exact IEEE-754 summation order and `NaN`/`Inf` propagation.
3. **Shared Tiled Accumulation in Low-Rank Composition (`optimization.rs`)**: Replace `.iter().count()` calls in `validate_lora_opt_config` and `optimize_weights_fista` with `LoraStateDict::len`, and update `compose_low_rank_adapters` to validate shapes and finite weights upfront before calling `combine_weighted_slices_tiled` directly without temporary scaled matrix allocations.

## Consequences

- **Positive**: Keeps active output tiles resident in L1 cache across all modules, eliminates repeated `HashMap::get` and `.iter().count()` overhead, removes temporary matrix allocations in `compose_low_rank_adapters`, and preserves exact numerical output, `LoraError` precedence, `wasm32` compatibility, and the SemVer public API baseline.
- **Trade-offs**: Introduces a small internal slice-collection helper and fixed 4,096-element tile loop in `domain_ai::ai::lorahub::strategies`.
