# 20261217 Reconcile Dependabot Dependency Bumps and Restore Workspace CI

## Status

Accepted

## Context

On 2026-12-17, Dependabot pull requests #2097–#2109 (ending at `15028e30`) were merged to `main`, leaving workspace builds and CI gates broken across several fronts:

1. **#2107 (`rand_core` 0.6.4 -> 0.10.1)**: Broke `crates/00_foundation/math_rng/src/rng.rs` (`unresolved import rand_core::Error` and removed/changed `RngCore` methods), mismatched workspace `rand = "0.8.6"` and `rand_chacha = "0.3.1"`, and added a duplicate `rand_core` family to the host runtime graph.
2. **#2101 (`epaint_default_fonts` 0.33.3 -> 0.38.0)**: Broke `apps/math_explorer_gui/build.rs` (`unresolved imports EMOJI_ICON, NOTO_EMOJI_REGULAR`), mismatched `egui`/`eframe`/`epaint` `0.33.3`, and introduced a duplicate `epaint_default_fonts` crate family.
3. **#2102 (`accesskit_consumer` 0.31.0 -> 0.39.3)**: Broke `apps/gui_framework` (`unresolved import accesskit_consumer::Node` and `accesskit` type mismatches against `egui` `0.33.3`'s `accesskit` `0.21.1`) and introduced duplicate `accesskit` and `accesskit_consumer` crate families.
4. **#2104 (`walkdir` 2.4 -> 3.1)**: Introduced a duplicate `walkdir` crate family (`2.5.1` from `criterion` alongside `3.1.1`), pushing `Cargo.lock` and the host dependency graph over the `verification_whitelist.toml` ceilings (`36` and `12`).
5. **#2100 (`cargo-non-major` group)**: Bumping `flate2` from `1.1.9` to `1.1.11` pulled `miniz_oxide` `0.9.1` alongside `png` `0.18.1`'s `miniz_oxide` `0.8.9`, pushing the compiled host dependency graph to `13/12` duplicate crate families.
6. **#2105 (`criterion` 0.5.1 -> 0.8.2)**: Deprecated `criterion::black_box` in favor of `std::hint::black_box`, failing `cargo clippy --all-targets --all-features -- -D warnings`.

## Decision

1. **Revert ecosystem-mismatched and duplicate-inducing Cargo bumps**:
   - Revert `rand_core` to `0.6.4` (#2107) until `rand` / `rand_chacha` are upgraded together.
   - Revert `epaint_default_fonts` to `0.33.3` (#2101) and `accesskit_consumer` to `0.31.0` (#2102) so they remain aligned with `egui`/`eframe` `0.33.3`.
   - Revert `walkdir` to `2.4` (#2104) while `criterion` transitively pins `walkdir` `2.x`.
   - Roll back only `flate2` (`1.1.11` -> `1.1.9`) in `Cargo.lock` from #2100 to eliminate the `miniz_oxide` duplicate family while preserving the other four non-major updates (`ahash`, `regex`, `serde`, `toml`).
2. **Reconcile `criterion` 0.8.2 (#2105)**:
   - Keep `criterion = "0.8.2"` and replace deprecated `criterion::black_box` imports with `std::hint::black_box` in `apps/benchmarks/benches/domains_criterion.rs`, `apps/benchmarks/benches/engines_criterion.rs`, and `crates/04_bindings/math_explorer/benches/sorting_benchmark.rs`.
3. **Keep verified compatible bumps**:
   - Retain GitHub Actions bumps #2097 (`r-lib/actions/setup-r`), #2098 (`actions/checkout`), and #2099 (`actions/setup-python`), plus Cargo bumps #2103 (`nalgebra 0.35.0`), #2106 (`dashu 0.6.3`), #2108 (`serde-saphyr 3.0.0`), and #2109 (`petgraph 0.8.3`).

## Consequences

- Full workspace compilation, native and `wasm32-unknown-unknown` Clippy (`-D warnings`), `no_std` bare-metal checks, benchmark targets, examples, rustdoc, doctests, and unit/integration tests pass cleanly.
- `Cargo.lock` duplicate crate families stay within policy ceilings (`35/36` lockfile, `12/12` host dependency graph) without relaxing `verification_whitelist.toml`.
