# ADR: Canonical Hermitian Half-Plane for Even-Grid Nyquist Bins in `SpectralAnalyzer2D`

## Status

Accepted (2026-12-19)

## Context

In `crates/02_engines/engine_spectral/src/analyzer2d.rs`, `SpectralAnalyzer2D::write_shifted_magnitudes` maps raw DFT indices via `fftshift_index`, placing even-grid Nyquist bins at `kx = -W/2` (`x == 0`) and `ky = -H/2` (`y == 0`). Previously, `top_peaks` skipped all `ky < 0` and `(ky == 0 && kx < 0)` bins, and `extract_top_modes` skipped all `ky < 0` and `(ky == 0 && kx <= 0)` bins. As a result, all unpaired even-grid Nyquist modes — horizontal `(-W/2, 0)`, vertical `(0, -H/2)`, and checkerboard `(-W/2, -H/2)` — were silently dropped by `dominant_peak`, `top_peaks`, and `extract_top_modes`.

## Decision

1. **Add `is_canonical_half_plane` in `crates/02_engines/engine_spectral/src/analyzer2d_helpers.rs`**:
   - Introduce a `pub(crate)` `#[verified_engine::verified]` `const fn` using only integer arithmetic: returns `true` when `ky > 0`, or when `(ky == 0 || (h.is_multiple_of(2) && y == 0))` holds alongside `(kx >= 0 || (w.is_multiple_of(2) && x == 0))`.
   - Guard Nyquist bins by axis parity (`w.is_multiple_of(2)`, `h.is_multiple_of(2)`) so odd dimensions never admit negative-index conjugates.
   - Along an even vertical Nyquist row `ky = -H/2`, keep `kx >= 0` plus `kx = -W/2` (when `W` is even) so conjugate pairs `(kx, -H/2)` and `(-kx, -H/2)` for `1 <= kx < W/2` are never duplicated.
2. **Adopt the shared predicate in `SpectralAnalyzer2D::top_peaks` and `SpectralAnalyzer2D::extract_top_modes`**:
   - Replace the ad-hoc upper-half-plane checks with `!is_canonical_half_plane(...)` while preserving `kx * kx + ky * ky <= self.dc_exclusion_radius_sq` and clamped 3x3 local-maximum checks.
   - Preserve `#![no_std]` + `alloc`-optional compilation, zero post-init heap allocations, the 500-line file ceiling, and `semver_lock` API compatibility (`apps/unified_verification/api_baseline/engine_spectral.json`).

## Consequences

- `dominant_peak`, `top_peaks`, and `extract_top_modes` retain even-grid horizontal, vertical, and checkerboard Nyquist peaks and modes without duplicating conjugate pairs.
- Odd-grid and non-Nyquist frequency extraction behavior, public API signatures, and zero-allocation bounds remain unchanged.
