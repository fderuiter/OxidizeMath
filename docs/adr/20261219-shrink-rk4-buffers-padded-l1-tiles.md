# ADR: Shrink TiledRungeKutta4 Buffers to Padded Exact L1 Tiles

## Status

Accepted (2026-12-19)

## Context

`TiledRungeKutta4::TILE` in `crates/01_pure/pure_math/src/pure_math/analysis/ode/tiled.rs` was previously set to `1024` `f64` elements (`8 KiB` per stack buffer, `32 KiB` total working set across `y_acc`, `tmp`, `k`, and the active `state` chunk). This filled 100% of a typical `32 KiB` L1d cache and placed the three stack scratch arrays at exact `8,192`-byte strides, inducing 4K aliasing stalls. Additionally, `step_slice` iterated with dynamic `chunks_mut` into a single `step_tile` helper whose nested `.zip()` loops prevented LLVM from proving equal slice lengths across stages, emitting out-of-line `slice::Iter::len` calls per tile, and `BenchmarkSystem::derivative_slice` in `apps/oxidize-cli/examples/bench_rk4_alloc.rs` compiled out of line.

## Decision

1. **Shrink `TiledRungeKutta4::TILE` to `256` with cache-line-padded stack scratch**:
   - Reduce `TiledRungeKutta4::TILE` from `1024` to `256` (`2 KiB` per buffer, `~8.2 KiB` total working set).
   - Introduce a private `#[repr(C)]` `PaddedTileScratch` struct separating `y_acc`, `tmp`, and `k` with `[f64; 8]` (64-byte) padding fields so adjacent arrays sit at `2,112`-byte non-4K-aliased strides (`2112 % 4096 != 0`) with zero `unsafe` and zero heap allocation.
2. **Split `step_slice` into fixed-length exact-tile and remainder tail paths**:
   - Partition `state` with `state.as_chunks_mut::<{ Self::TILE }>()` and advance `offset` with `wrapping_add(Self::TILE)` to eliminate per-tile release overflow-check branches while preserving exact `tile_idx * Self::TILE` and `exact_tiles.len() * Self::TILE` offsets passed to `SliceOdeSystem::derivative_slice`.
   - Add an `#[inline(always)]` `#[verified_engine::verified]` `step_tile_exact` helper operating on `&mut [f64; TiledRungeKutta4::TILE]` arrays indexed over `0..TiledRungeKutta4::TILE` across all four RK4 stages, and retain a `#[verified_engine::verified]` `step_tile_tail` helper for remainder slices shorter than `Self::TILE`.
3. **Allow derivative inlining in the allocation benchmark**:
   - Mark `BenchmarkSystem::derivative_slice` in `apps/oxidize-cli/examples/bench_rk4_alloc.rs` with `#[inline]`.

## Consequences

- `TiledRungeKutta4::step_slice` reduces its L1d working set from `32 KiB` to `~8.2 KiB` with non-4K-aliased stack strides and eliminates dynamic iterator length checks on full tiles.
- All locked public API signatures (`TILE: usize`, `new`, `step_slice`, and `SliceOdeSystem::derivative_slice`), `#![no_std]` compatibility, safe Rust (`#![forbid(unsafe_code)]`), zero-allocation guarantees, and numerical equivalence within `1e-14` of `RungeKutta4` remain intact.
