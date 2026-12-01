# ADR 20261130: Bound Sample Size Conversions and Two-Arm Total Enrollment Arithmetic

## Status

Accepted

## Context

In Tier 3 [`domain_applied`](../../crates/03_domains/domain_applied/README.md) (`applied::clinical_trials::sample_size`) and the interactive [`SampleSizeCalculatorTool`](../../apps/math_explorer_gui/README.md) workbench, two-arm Neyman-Pearson sample-size sizing exhibited unchecked float-to-integer conversion and integer multiplication overflow hazards:

1. **Unbounded `f64` to `usize` Casts and Missing Finiteness/Positivity Guards in `domain_applied`**:
   - `calculate_sample_size_means` and `calculate_sample_size_proportions` omitted explicit `is_finite()` checks on `alpha`, `power`, `delta`, `sigma`, `p1`, and `p2` (allowing IEEE-754 `NaN` operands to bypass `<= 0.0 || >= 1.0` comparisons), allowed negative `delta` and non-positive `sigma` in `calculate_sample_size_means`, and cast `n.ceil() as usize` without bounding `n` against `usize::MAX / 2`.
   - When `|p1 - p2|` exceeded `TOLERANCE_STANDARD` (`1e-9`) by a tiny margin (for example `p1 = 0.5`, `p2 = 0.5000000014` at `alpha = 0.001`, `power = 0.999`), `n` evaluated to `~1.04e19`, which exceeded `usize::MAX / 2` (`~9.22e18` on 64-bit targets and `2.14e9` on `wasm32`).
   - Furthermore, on 64-bit targets, `(usize::MAX / 2) as f64` rounds upward from `2^63 - 1` to `2^63`, so a float comparison alone without a post-cast `usize::checked_mul(2)` check admits `2^63`.

2. **Unchecked `n * 2` Multiplication in `SampleSizeCalculatorTool`**:
   - `SampleSizeCalculatorTool::try_load_state` accepted close in-range proportions without verifying `result.checked_mul(2)`, while `recalculate` and `render_required_size_banner` evaluated unchecked `n * 2`. Under `[profile.release]` (`overflow-checks = true`, `panic = "abort"`), hydrating a boundary share link aborted the application.

## Decision

1. **Harden `domain_applied::applied::clinical_trials::sample_size`**:
   - Reject non-finite `alpha`, `power`, `delta`, `sigma`, `p1`, and `p2`, as well as non-positive `delta` or `sigma`, with `ClinicalTrialError::InvalidData` while preserving existing `Result<usize, ClinicalTrialError>` signatures in [`api_baseline.json`](../../apps/unified_verification/api_baseline.json).
   - Route both calculators through `checked_per_group_sample_size(n)`, verifying `n.is_finite() && n >= 0.0`, guarding `ceiled <= (usize::MAX / 2) as f64` prior to `as usize`, and requiring `usize_n.checked_mul(2).is_some()` so both 64-bit (`2^63` upward float rounding) and `wasm32` (`2^31 - 1`) targets strictly enforce representable two-arm totals.
   - Fall back to `2.0 * (sigma / delta).powi(2) * z_term` when `sigma.powi(2)` or `delta.powi(2)` overflows or underflows on extreme well-conditioned scales.

2. **Use Checked Two-Arm Multiplication Across `SampleSizeCalculatorTool`**:
   - Require `result.checked_mul(2)` in `SampleSizeCalculatorTool::try_load_state` before mutating tool state so overflowing share URLs fail atomically and emit a warning toast.
   - Replace unchecked `n * 2` and saturating totals across `recalculate`, `render_required_size_banner`, `format_protocol_csv`, and `format_protocol_markdown` with `n.checked_mul(2)`, rendering a semantic error label if total enrollment overflows.

## Consequences

- **Positive**: Eliminates release-mode `panic = "abort"` crashes from crafted or extreme clinical-trial share links on both native 64-bit and `wasm32-unknown-unknown` targets while keeping all public signatures and starter presets unchanged.
- **Positive**: Rejects `NaN`, infinite, and non-positive effect/dispersion inputs consistently across sample-size and power calculators without heap allocations on valid `Ok` paths.
- **Trade-offs**: Per-arm sample sizes exceeding `usize::MAX / 2` now return `Err(ClinicalTrialError::InvalidData(...))` rather than saturating to `usize::MAX`.
