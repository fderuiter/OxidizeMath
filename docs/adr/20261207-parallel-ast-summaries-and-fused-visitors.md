# ADR-20261207: Parallel Worker AST Summaries and Fused Single-Pass Visitors

## Status
Accepted

## Context
Cold release traceability scans over the OxidizeMath workspace (~2,970 Rust files) took ~6.1 seconds because:
1. `syn::File` contains `!Send` `proc_macro2::Span` handles, so parsing and AST traversal executed serially on a single thread.
2. Each scanned file underwent up to four separate AST traversals (`SubmoduleCollector`, `AstVisitor`, `AssertVisitor`, and `FileEvidenceScanner`) plus heap-allocating `Ident::to_string()` comparisons on every macro and path segment.
3. Maturity qualification (`qualification.rs`) cloned `entry.content` and `entry.ast` per file, while downstream callers in `unified_verification` (`opt_out_scope.rs`, `report.rs`, `report/trust.rs`, `staged_traceability.rs`) repeatedly walked the same `syn::File`.
4. `RootedVfs::resolve_confined` in `apps/math_explorer_gui` executed `Path::canonicalize()` on every read, adding thousands of redundant path-resolution syscalls for regular non-symlink files.

See also [ADR-20261123](20261123-precompiled-verification-patterns-and-ast-prefetch.md) for the prior pre-compiled pattern and `AstCache` prefetching baseline.

## Decision
1. **Introduce `Send + Sync` `FileAstSummary` (`oxidize_traceability::traceability::FileAstSummary`)**:
   - Captures all deterministic traceability, verification-pyramid, maturity-evidence, citation, and external submodule metadata (`ExternalSubmodule`) in plain owned Rust data types (`String`, `Vec`, `HashMap`, `BTreeMap`, `usize`, `bool`).
   - Enforces `Send + Sync` via a compile-time assertion.
2. **Wave-based sequential VFS pre-read + worker-local parallel summarization**:
   - `module_tree.rs` reads each BFS wave of active module files sequentially through the `VirtualFileSystem` (preserving `RefCell` and async VFS single-threaded semantics and `BuildSnapshotVfs` `cargo:rerun-if-changed` tracking).
   - On non-WASM targets (`#[cfg(not(target_arch = "wasm32"))]`), `AstCache::summarize_sources_batch` partitions uncached sources across `std::thread::scope` workers; each worker parses with `syn::parse_file`, runs the fused visitor, returns `(String, FileAstSummary)`, and drops `!Send` `syn::File` on the worker thread. On `wasm32`, summarization falls back sequentially.
   - When `AstCache` already holds owner-thread `syn::File` entries (e.g., in `unified_verification` single-pass batch runs shared with clone detection and WASM coverage), `AstCache` computes `FileAstSummary` in place from the cached AST without re-parsing, preserving the invariant that each unique file is parsed at most once.
3. **Fuse AST visitors and eliminate hot-path `Ident::to_string()` allocations**:
   - Merge `SubmoduleCollector`, `FileEvidenceScanner`, and `AssertVisitor` into a single-pass `AstVisitor` (`ast_visitor.rs` + `ast_visitor/visit_impl.rs`).
   - Match `syn::Ident` directly against string literals (`ident == "assert_eq"`, etc.) instead of allocating temporary `String`s.
   - Support O(1) per-file scope projection (`is_dedicated_test` and `inherited_opt_out`) from a single `FileAstSummary` via `unscoped_unverified_funcs` and `unscoped_unverified_prod_funcs`.
4. **Eliminate clones and redundant walks across consumers**:
   - `qualification.rs`, `traceability.rs`, `analysis.rs`, `runner.rs`, and `apps/unified_verification/src/{opt_out_scope.rs, report.rs, report/trust.rs, staged_traceability.rs}` borrow cached `&FileAstSummary` directly without cloning `syn::File` or re-running `AstVisitor`.
5. **Optimize `RootedVfs::resolve_confined` without weakening confinement**:
   - Cache verified non-symlink ancestor directories in `RootedVfs::verified_dirs` and check targets with `std::fs::symlink_metadata`.
   - Regular non-symlink files inside verified directories skip `canonicalize()`, while any symlink (file or directory) falls back to `canonicalize()` + `starts_with(&self.root)` so symlink escapes are strictly rejected with `PermissionDenied`.

## Consequences
- **Positive**: Cold release traceability scans run in parallel across host CPU cores with a single AST walk per file and zero `syn::File` deep clones, substantially reducing scan latency while preserving exact diagnostic parity, `wasm32` compatibility, and the single-parse `AstCache` invariant.
- **Negative / Trade-offs**: `AstVisitor` and `FileAstSummary` carry additional fields to support O(1) scope projection and fused submodule/evidence extraction, requiring updates to the public API baseline in `apps/unified_verification/api_baseline/`.
