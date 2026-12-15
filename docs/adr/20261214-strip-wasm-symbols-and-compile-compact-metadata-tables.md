# Strip WebAssembly Symbols and Compile Compact Metadata Tables

## Status
Accepted

## Context
The WebAssembly build configuration in `apps/math_explorer_gui/Trunk.toml` previously passed `-C strip=debuginfo` in `[build].rustflags`, overriding `strip = true` inherited by `[profile.wasm-release]` in root `Cargo.toml` and retaining symbol tables in the compiled `.wasm` artifact. In addition, `apps/unified_verification/src/profile.rs` checked only for the presence of `Trunk.toml` without auditing its `cargo_profile` or `rustflags` settings.

At the same time, `apps/math_explorer_gui` embedded the entire `traceability_manifest.json` payload into the `wasm32` binary (duplicating `./traceability_manifest.json` staged over HTTP and cached by `sw.js` via `scripts/finalize_web_dist.sh`), and `apps/gui_framework` embedded the raw `papers/references.bib` file verbatim via `include_str!` and parsed it at runtime inside `theory_links_bib.rs`.

## Decision
1. Remove `"-C", "strip=debuginfo"` from `[build].rustflags` in `apps/math_explorer_gui/Trunk.toml` so `cargo_profile = "wasm-release"` inherits `strip = true` from root `Cargo.toml`.
2. Add `apps/unified_verification/src/profile/trunk_policy.rs` and wire it into `apps/unified_verification/src/profile.rs` so `check-profiles` parses every member `Trunk.toml`, requires `build.cargo_profile = "wasm-release"`, and rejects `-C strip=...` or `-C debuginfo=...` overrides that weaken `[profile.wasm-release]`.
3. Gate `TRACEABILITY_MANIFEST_JSON` and `TraceabilityManifestProvider` registration in `apps/math_explorer_gui` and embedded manifest helpers in `apps/gui_framework/src/tabs/traceability/web_snapshot.rs` to `#[cfg(not(target_arch = "wasm32"))]`, so `wasm32` embeds zero bytes of `traceability_manifest.json`. On `wasm32`, `TraceabilityTab::refresh` fetches `./traceability_manifest.json` via `WasmVfs` and surfaces an explicit error with Retry when unavailable.
4. Emit a deterministic compact static Rust slice `PAPER_COVERAGE_TABLE` (`OUT_DIR/paper_coverage_table.rs`) from `apps/math_explorer_gui/build_snapshot.rs` containing only non-`spec:` / non-`registry:` paper coverage entries, and register it via `PaperCoverageProvider` (`inventory` + `register_paper_coverage_table`) in `gui_framework::framework::theory_links` so `resolve_portal_paper_links` remains synchronous with identical results across native and `wasm32` while preserving `apps/gui_framework/build.rs`'s zero-watch isolation.
5. Compile `papers/references.bib` at build time in `apps/gui_framework/build_bib.rs` into a deterministic static Rust slice (`OUT_DIR/bib_entries.rs`), removing `include_str!(concat!(env!("OUT_DIR"), "/references.bib"))`, stale `OUT_DIR/references.bib` artifacts, and the runtime BibTeX parser from `apps/gui_framework/src/framework/theory_links_bib.rs`.

## Consequences
- `wasm-release` builds of `math_explorer_gui` inherit `strip = true` with zero `name` or `.debug_*` custom sections, and CI blocks future `Trunk.toml` stripping regressions via `check-profiles`.
- The `wasm32` binary embeds zero bytes of `traceability_manifest.json` and zero bytes of raw `papers/references.bib`, while Theory Context Portal paper and citation links remain instant and synchronous with identical output on native and `wasm32`.
- `apps/gui_framework/build.rs` retains zero workspace source watches and cleans up stale `OUT_DIR/references.bib` artifacts on warm Cargo caches.
