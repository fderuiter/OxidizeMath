# ADR: Precompute Splat Step Factors, Cull Corner Tiles, and Vectorize the Tile Loop

## Status

Accepted (2026-12-20)

## Context

In `domain_ai::ai::gaussian_splatting`, the 16x16 tiled CPU rasterizer (`rasterize_gaussians_into`) exhibited three hot-path bottlenecks in `bench_gaussian`:

1. `PreparedSplat` in `crates/03_domains/domain_ai/src/ai/gaussian_splatting/raster_workspace.rs` omitted splat-invariant recurrence step multipliers, forcing `accumulate_splat_in_tile` and `accumulate_splat_2d_recurrence` in `rasterizer_tile.rs` to recompute `ddp_x`, `ddp_y`, `ddp_xy`, and three `exp()` calls on every overlapping tile visit.
2. `prepare_and_count_tiles` and `build_csr_bins` in `rasterizer.rs` inserted every splat into all tiles inside its axis-aligned bounding box without rejecting empty corner tiles outside the `Q(dx, dy) >= -16.0` ellipse.
3. `accumulate_splat_2d_recurrence` in `rasterizer_tile.rs` ran a scalar pixel loop with loop-carried floating-point recurrences (`p`, `dp`, `w`, `m`), per-pixel branches, redundant `.clamp(0.0, 1.0)` on transmittance, and in-loop active-counter decrements that emitted overflow-check panic branches under `overflow-checks = true` in the release profile.

## Decision

1. **Extend `PreparedSplat` with precomputed recurrence fields** in `crates/03_domains/domain_ai/src/ai/gaussian_splatting/raster_workspace.rs` and `rasterizer.rs`:
   - Add `ddp_x`, `ddp_y`, `ddp_xy`, `r_x`, `r_y`, `r_xy`, and `w_cutoff: f64` to `PreparedSplat`, and replace `_pad: u32` with `can_recur: u32` to preserve 8-byte alignment, zero implicit padding, `#[repr(C)]` `bytemuck::Pod` safety, and `#![forbid(unsafe_code)]`.
   - Compute these once per splat in `prepare_single_splat` (via `recurrence_factors`), setting `can_recur = 1` only when `is_neg_def`, `ddp_x > -32.0`, `ddp_y > -32.0`, and `ddp_xy.abs() < 32.0`.
2. **Exact tile-ellipse intersection culling during CSR binning** in `crates/03_domains/domain_ai/src/ai/gaussian_splatting/rasterizer.rs`:
   - Add `tile_intersects_splat_ellipse` testing whether a tile rectangle intersects `Q(dx, dy) >= POWER_CUTOFF - BOUND_EPS`. Normalize bounds with `min`/`max` for signed/negative grid steps, return `true` immediately for fallback splats (`is_neg_def == 0`) or tiles containing `(0.0, 0.0)`, and evaluate the closed-form maximum of the strictly concave quadratic form along the four clamped tile edges using `inv_a` and `1.0 / c`.
   - Call `tile_intersects_splat_ellipse` in both `prepare_and_count_tiles` and `build_csr_bins` so tile counts and CSR offsets/indices match exactly.
3. **Factored, branchless, auto-vectorizable tile compositing** in `crates/03_domains/domain_ai/src/ai/gaussian_splatting/rasterizer_tile.rs`:
   - Read precomputed fields from `PreparedSplat` in `accumulate_splat_in_tile`, preserving the fallback to `accumulate_splat_schur_rows` when `can_recur == 0` or `p0 <= -500.0`.
   - Precompute horizontal weights `hx: [f64; SPLAT_TILE_DIM]` and cross-term multipliers `r_xy_pow: [f64; SPLAT_TILE_DIM]` before the row loop, updating `hx[i] *= r_xy_pow[i]` after each row only when `s.b != 0.0`.
   - Extract `composite_recurrence_row` with branchless `alpha` selection (`w.min(MAX_SPLAT_ALPHA)` when `t >= TRANSMITTANCE_CUTOFF && w >= s.w_cutoff`, else `0.0`), un-clamped `next_t = t * (1.0 - alpha)`, and a local `terminated: u8` counter updated via `wrapping_add` inside the loop and subtracted once per row via `saturating_sub`.

## Consequences

- LLVM auto-vectorizes `composite_recurrence_row` into packed SSE2 `f64x2` instructions (`mulpd`, `addpd`, `minpd`, `cmpltpd`, `andpd`) with zero in-loop panic branches.
- `bench_gaussian` (100 frames, 100 Gaussians, 100x100 grid) improves from ~311.1 ms median to ~252–258 ms median while retaining `< 1.0e-7` pixel parity against `blend_gaussians_rgba` and zero heap allocations under `VerifiedEngine::run_verified`.
- All public signatures (`SplatRasterGrid`, `SplatRasterWorkspace`, `rasterize_gaussians_into`) remain unchanged, all modified functions stay `<= 60` lines, and all modified files stay `<= 500` lines.
