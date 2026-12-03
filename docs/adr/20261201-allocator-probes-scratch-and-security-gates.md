# ADR 20261201: Runtime Allocator Probes, Zero-Allocation Climate Workspaces, and Native Supply-Chain Security Gates

## Status

Accepted

## Context

OxidizeMath enforces NASA Power of 10 Rule 3 (*do not allocate dynamic memory after initialization*) via `verified_engine::allocator::VerifiedAllocator` and `VerifiedEngine::run_verified`. However, workspace audits uncovered four structural verification gaps:

1. **Silent Global Allocator Omissions**: `VerifiedEngine::run_verified` toggled `MEMORY_LOCK` without verifying that `VerifiedAllocator` was actually installed as `#[global_allocator]`. Unit and integration test binaries omitting `#[global_allocator]` executed under `std::alloc::System`, allowing post-initialization heap allocations to pass silently while `ComplexityMetrics` recorded zero allocation counts or byte totals.
2. **Unannotated Heap Allocations in `#[verified]` Functions**: `#[verified]` treated cold-path constructors, builders, and string formatters identically to inner-loop simulation kernels, leaving hot-path solvers in `domain_climate` (`ConvLayer`, `Encoder`, `Decoder`, `TemporalPredictor`, `Cera`, `CeraTrainer`, and `try_earth_movers_distance`) allocating heap `DMatrix`, `DVector`, and `Vec` buffers per call.
3. **Unchecked Kernel Dimension Products and Degenerate Grids**: Several solver and geometry entrypoints multiplied grid dimensions (`width * height * depth`, `n * n`, `num_rules * width`, `nrows * ncols`) without `checked_mul` or divided by `(resolution - 1)` / `height` when `0` or `1` dimensions were supplied, risking overflow or `0.0 / 0.0` `NaN` propagation, while six of the eight math crates lacked dedicated `tests/security_*.rs` suites.
4. **Incomplete Native Supply-Chain Policy Gates**: `unified_verification::vulnerabilities` hardcoded seven `RUSTSEC-*` advisory exemptions in Rust source and did not audit `Cargo.lock` registry sources, SHA-256 checksums, duplicate crate family ceilings, or external SPDX license expressions.

## Decision

1. **Thread-Local Allocation Telemetry and `OnceLock` Probe (`verified_engine`)**:
   - Extend `VerifiedAllocator` and `ComplexityMetrics` with thread-local `heap_allocations` and `allocated_bytes` counters (`reset_thread_alloc_stats`, `thread_alloc_stats`, `has_observed_allocation`), replacing ad-hoc size filters in GUI performance tests with exact counter assertions.
   - Add a `OnceLock` 1-byte probe (`is_verified_allocator_installed`) in `VerifiedEngine::run_verified` that fails fast in unit and integration test binaries whenever `VerifiedAllocator` is not active as `#[global_allocator]`, while permitting standalone rustdoc doctest binaries (`RUSTDOC_DOCTEST_RUN_NB_TEST` / `rustdoctest` / `rust_out` detection) to collect `ComplexityMetrics` without boilerplate `#[global_allocator]` declarations.
   - Install `#[cfg(test)] #[global_allocator]` across all missing library crates (`math_memory`, `engine_linalg`, `engine_diffeq`, `engine_pde`, `domain_climate`, `domain_epidemiology`, `math_explorer`, `oxidizemath`), `scientific_verification`, `unified_verification`, and every integration test target invoking `run_verified` or `lock_allocations`.

2. **Explicit `#[verified(alloc_ok = "...")]` Contract and Single-Pass AST Audit (`verified_engine_macros`, `oxidize_core`, `unified_verification`)**:
   - Extend `#[verified]` to accept `alloc_ok = "<reason>"` (requiring a non-empty justification string at macro expansion time) for constructors, arena builders, resize fallbacks, and batch convenience wrappers.
   - Require `#[global_allocator]` presence in `ZeroAllocTargetTracker` (`oxidize_core::ast_visitor::maturity`) before granting `has_zero_alloc_proof` credit toward `Certified` maturity.
   - Add `alloc_audit` to `unified_verification batch-ast` so test targets calling `run_verified` or `lock_allocations` without `#[global_allocator]` and non-test `#[verified]` functions performing unannotated heap allocations fail static verification.

3. **Zero-Allocation `domain_climate` Scratch Workspaces and Checked Kernel Boundaries**:
   - Introduce pre-allocated workspace types (`ConvLayerWorkspace`, `EncoderWorkspace`, `DecoderWorkspace`, `PredictorWorkspace`, `CeraWorkspace`, `CeraTrainerWorkspace`) and `*_into` / `*_with_workspace` entrypoints across `domain_climate` (`autoencoder.rs`, `predictor.rs`, `cera.rs`, `loss.rs`, `training.rs`) executing with `heap_allocations == 0` and `allocated_bytes == 0` under `VerifiedEngine::run_verified`, while preserving existing convenience APIs.
   - Enforce `checked_mul`, row-stride bounds, finite scalar checks, and zero/unit resolution guards across `cera.rs`, `fractran_factor.rs`, `filtration.rs`, `kalman.rs`, `sds/rendering.rs`, `radar/surface.rs`, `isosurface/{types.rs, capped.rs}`, `svd_bidiag.rs`, `svd_ops.rs`, and `diffusion/fd2d/mask.rs`.
   - Add Tier 5 `tests/security_*.rs` suites across all eight math crates (`pure_math`, `domain_ai`, `domain_applied`, `domain_biology`, `domain_climate`, `domain_engineering`, `domain_epidemiology`, `domain_physics`) covering `checked_mul` overflow, zero/unit dimensions, `NaN`/`±Inf` rejection, and IEEE-754 subnormal stability.

4. **Native `check-security` Supply-Chain and Tier 5 Gate (`unified_verification`, `xtask`, `.github/workflows/ci.yml`)**:
   - Move all seven informational `RUSTSEC-*` advisory exemptions into crate-bound `[[security.ignored_advisories]]` entries with mandatory reasons under `[security]` in `verification_whitelist.toml`.
   - Add `unified_verification check-security` and `cargo run -p xtask -- check-security` (wired into `xtask lint-all` and `.github/workflows/ci.yml` `pre-flight`) to verify `Cargo.lock` allowed registry sources, crates.io SHA-256 checksums, the ratcheted duplicate crate family ceiling (`max_duplicate_crate_families = 39`), external SPDX license expressions (`cargo metadata --format-version 1 --locked`), OSV advisories, and execution of all eight math crates' `tests/security_*.rs` suites.

5. **Merge-Hotspot Elimination for ADR Indexing and Public API Baselines (`.gitattributes`, `docs/adr/README.md`, `unified_verification::api_drift`)**:
   - Extract the inline ADR bullet list out of `docs/README.md` into `docs/adr/README.md` configured with `merge=union` in `.gitattributes`, and validate `docs/adr/README.md` in `unified_verification::records` (rejecting broken or duplicate ADR targets while ensuring edits to `docs/adr/README.md` alone never bypass mandatory `docs/adr/YYYYMMDD-slug.md` records).
   - Shard the monolithic `apps/unified_verification/api_baseline.json` into per-crate `apps/unified_verification/api_baseline/<crate>.json` files indexed by a compact v2 manifest at `apps/unified_verification/api_baseline.json` (failing closed on missing or unlisted shards while preserving legacy v1 compatibility).

## Consequences

- **Positive**: Accidental omission of `#[global_allocator]` in unit or integration tests fails both at AST verification time (`batch-ast`) and at runtime (`OnceLock` probe). Hot-path `domain_climate` training, inference, and EMD kernels execute with provable zero post-initialization heap allocations. Degenerate dimensions, overflows, non-finite inputs, and subnormals are regression-tested across every math crate and gated in CI without adding external CLI dependencies. Concurrent PRs appending ADRs or modifying disjoint crates' public APIs merge cleanly without colliding in `docs/README.md` or a single 30,000-line JSON baseline.
- **Trade-offs**: Public additive workspace types and `*_into` / `*_with_workspace` companion functions expand per-crate `api_baseline/<crate>.json` shards, and legitimate allocating constructors/formatters annotated with `#[verified]` must carry a concise `alloc_ok = "..."` rationale.
