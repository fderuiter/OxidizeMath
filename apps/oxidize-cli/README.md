# Oxidize CLI & Simulation Examples

Command-line application, offline verification tool, and runnable example suite for the [`oxidizemath`](../../crates/04_bindings/oxidizemath/README.md) scientific simulation library.

> **Note:** For full workspace architecture, see the [Project Root README](../../README.md) and the [Examples Domain Catalog](examples/README.md).

## 1. Overview & Architecture

`oxidize-cli` provides headless execution for Tier 2 numerical engines and Tier 3 scientific domain solvers, deterministic golden-fixture validation, air-gapped offline verification of `Verification_Certificate.json` / `traceability_manifest.json` / `SHA256SUMS`, and 32 runnable simulation examples decoupled from the core `oxidizemath` library facade.

- **Structured Subcommands (`std::env::args` + `serde_json`)**: Supports `list-solvers`, `describe`, `run`, `check-fixtures`, `verify-certificate`, and `--version` / `-V` with zero `clap` overhead.
- **Full Domain Defaults (`default = ["full"]`)**: Source builds enable all 7 Tier 2 engine solvers and all 14 Tier 3 domain solvers out of the box (matching release packages). Pass `--no-default-features` for minimal Tier 2 engine and `verify-certificate` builds.
- **Strict Parameter Contracts & Bounded Execution**: Every solver rejects unknown JSON keys (`deny_unknown_fields`), `--input -` reads bounded UTF-8 stdin up to 8 MiB, and grid dimensions, iteration counts, and tolerances are capped against `oxidizemath::registry::{MAX_GRID_SIZE, MAX_ITERATIONS, TOLERANCE_STANDARD}`.
- **Air-Gapped Offline Verification**: Validates the 15-key `Verification_Certificate.json` schema, embedded `traceability_manifest.json` certificates, Lean 4 proof digests, and `SHA256SUMS` checksums using `oxidize_traceability` without requiring workspace source files.
- **Domain-Gated `[[example]]` Targets**: Every simulation example declares explicit `required-features` forwarded to `oxidizemath`, supports optional `--input` and `--output` flags, and preserves `MATH_EXPLORER_SMOKE=1` scaling.
- **Facade-Only Imports**: Solvers and examples consume public exports strictly through `oxidizemath::*` without bypassing into internal tier crates.

## 2. Developer Instructions

### Headless Solver Execution & Golden Fixtures

```bash
# Check CLI version and list all 21 Tier 2 engine and Tier 3 domain solvers (enabled by default)
cargo run --package oxidize-cli -- --version
cargo run --package oxidize-cli -- list-solvers

# Inspect accepted input parameters and defaults for any solver
cargo run --package oxidize-cli -- describe --solver analytics_glicko2
cargo run --package oxidize-cli -- describe --solver prob_beta_binomial --format json

# Run a solver from defaults, file input, or piped stdin (`--input -`) and emit JSON, CSV, or OBJ
cargo run --package oxidize-cli -- run --solver linalg_lu
cargo run --package oxidize-cli -- run --solver opt_linear_fit --input apps/oxidize-cli/fixtures/opt_linear_fit_points.csv --format csv
printf '{"rating":1500,"matches":[{"opponent_rating":1700,"score":1.0}]}\n' | cargo run --package oxidize-cli -- run --solver analytics_glicko2 --input -
cargo run --package oxidize-cli -- run --solver cs_isosurface_torus --format obj --output /tmp/torus.obj

# Build minimal Tier 2 engine + offline verification binary without domain crates
cargo run --package oxidize-cli --no-default-features -- list-solvers

# Validate tracked golden reference fixtures
cargo run --package oxidize-cli -- check-fixtures
```

### Offline Certificate & Checksum Verification

```bash
cargo run --package oxidize-cli --no-default-features -- verify-certificate \
  --cert Verification_Certificate.json \
  --manifest traceability_manifest.json \
  --sums SHA256SUMS
```

### Running Domain Simulation Examples

Pass `--features <domain>` and `--example <name>` (with optional `--input <json>` and `--output <path>` flags) to run any cataloged demonstration:

```bash
cargo run --release --package oxidize-cli --features quantum --example hello_world
cargo run --release --package oxidize-cli --features biology --example hodgkin_huxley_demo
cargo run --release --package oxidize-cli --features ai --example transformer_demo
```

See [examples/README.md](examples/README.md) for the complete 32-example catalog and [CONTRIBUTING.md](../../CONTRIBUTING.md) for contributor standards.
