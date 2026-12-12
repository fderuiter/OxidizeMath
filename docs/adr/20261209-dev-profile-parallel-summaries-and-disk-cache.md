# ADR-20261209: Dev Profile Verification Optimization, Dynamic Parallel Summaries, and Disk Cache

## Status
Accepted

## Context
Batched static verification (`unified_verification batch-static`) and standalone traceability commands incurred multi-second latency even on repeated runs over unchanged files because:
1. `xtask` and CI build `unified_verification` under Cargo's `dev` profile (avoiding release fat LTO), leaving `oxidize_traceability` and `unified_verification` at `opt-level = 0`.
2. `AstCache::summarize_sources_batch` and `AstCache::get_or_load_summary_fs` fell back to single-threaded `syn::parse_file` whenever `self.entries` was non-empty (such as after Static Gate 5 `doc_audit` or clone detection).
3. `summarize_sources_parallel` used static-count chunking (`pending.len().div_ceil(workers)`), allowing large Rust files to stall individual workers.
4. `FileAstSummary` existed only in memory, forcing repeated full-workspace `syn::parse_file` passes across consecutive `traceability`, `check-maturity`, `check-certificate`, and `batch-static` invocations.

See also [ADR-20261207](20261207-parallel-ast-summaries-and-fused-visitors.md) for the fused single-pass visitor and `FileAstSummary` baseline.

## Decision
1. **Optimize verification crates in `[profile.dev.package.*]`**:
   - Add `[profile.dev.package.oxidize_traceability]` and `[profile.dev.package.unified_verification]` with `opt-level = 2` and `debug = false` in root `Cargo.toml`, keeping `[profile.dev]` at `opt-level = 0` for all other workspace crates and preserving `target/debug/unified_verification` and `[profile.release]` / `[profile.wasm-release]` invariants.
2. **Restore parallel summarization with dynamic work-stealing**:
   - Remove the global `if !self.entries.is_empty()` fallback in `AstCache::summarize_sources_batch` and `AstCache::get_or_load_summary_fs`. Already-parsed `entries` are summarized in place without re-parsing, while uncached files dispatch to `summarize_sources_parallel`.
   - Replace static chunking in `summarize_sources_parallel` with lock-free `AtomicUsize` dynamic work-stealing inside `std::thread::scope`.
3. **Add `serde` support and native persistent disk cache for `FileAstSummary`**:
   - Implement `serde::Serialize` and `serde::Deserialize` for `FileAstSummary`, `ExternalSubmodule`, and `FormalProofMacroBinding`, serializing `MaturityTier` through a local `serde(with = ...)` adapter (`MaturityTier::as_str` / `MaturityTier::parse_label`) without adding external dependencies to `scientific_metadata`.
   - Add a native-only (`#[cfg(not(target_arch = "wasm32"))]`) persistent JSON cache (`target/verification/ast_summary_cache.json`) in `crates/01_pure/oxidize_traceability/src/traceability/disk_cache.rs`, keyed by canonical workspace-relative path, schema version, build-time SHA-256 extractor fingerprint (`OXIDIZE_AST_EXTRACTOR_FINGERPRINT` computed by `crates/01_pure/oxidize_traceability/build.rs` over `src/ast_visitor.rs`, `src/ast_visitor/**/*.rs`, `src/traceability/summary.rs`, and `src/traceability/analysis.rs`), and deterministic SHA-256 content hash.
   - Strip the canonical workspace root prefix before reading or writing disk entries so absolute and relative paths to the same workspace file share one canonical key, while leaving out-of-workspace custom test paths untouched.
   - Track local mutations separately from the startup snapshot; during `SummaryDiskCache::flush`, acquire an exclusive advisory lock (`std::fs::File::lock()`) on a sibling `.ast_summary_cache.json.lock` file, reload valid on-disk entries matching both `schema_version` and `extractor_fingerprint`, merge local mutations on top, prune workspace-relative entries whose source files no longer exist on disk, and atomically replace the cache file via sibling temp file + rename. Any cache or lock I/O error falls back safely to cold in-memory parsing without failing verification.
   - Load valid disk cache entries before module-wave expansion in `module_tree.rs` and `AstCache::summarize_files_fs`, expose `AstCache::with_workspace_disk_cache`, `AstCache::with_disk_cache`, and `AstCache::flush_disk_cache` for CLI entrypoints, and support explicit disk-cache bypass via `OXIDIZE_NO_AST_CACHE=1` (or `true`) and `--no-ast-cache` across `unified_verification` and `traceability_cli` while preserving purely in-memory `AstCache::new()` semantics for isolated unit tests and `wasm32`.
4. **Reorder summary-only gates in `run_batch_ast_with_caches`**:
   - Run `run_traceability_with_cache` and `check_maturity_with_cache` before `run_clone_detector_with_cache` in `apps/unified_verification/src/batch.rs` so summary-only gates reuse disk-cached summaries or run parallel worker summarization while summarizing already-parsed `doc_audit` entries in place.

## Consequences
- **Positive**: Verification binaries compile with `opt-level = 2` under the dev profile, uncached summary batches scale dynamically across host cores even when `entries` is non-empty, and repeat runs skip `syn::parse_file` for unchanged files with identical diagnostics and full `wasm32` compatibility.
- **Negative / Trade-offs**: `oxidize_traceability` enables optional `serde_json` under the `ast-analysis` feature and adds public disk-cache constructors on `AstCache`, requiring a corresponding update to `apps/unified_verification/api_baseline/oxidize_traceability.json`.
