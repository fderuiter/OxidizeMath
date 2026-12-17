# Contributing to OxidizeMath

This guide covers branch workflow, local Git hooks, workspace verification gates, documentation rules, and safety standards for contributing to OxidizeMath.

## The "Golden Rule" of Contribution

**"Code explains HOW; Docs explain WHY."**

Every pull request adds both executable code and technical context. Keep public APIs documented and backed by deterministic tests.

## Architecture Guides

Before implementing new features or making structural changes, review our centralized architecture documentation:

- [System Overview & Crate Topology](docs/architecture/system_overview.md): System layers and crate dependencies across all workspace crates.
- [CERA Framework Guide](docs/architecture/cera_framework.md): Climate-invariant encoding, representation alignment, and modeling pipelines.
- [Zero-Allocation Runtime Guide](docs/architecture/zero_allocation_runtime.md): NASA Power of 10 Rule 3 enforcement and `VerifiedEngine` runtime rules.
- [Interactive Tool Walkthrough](docs/architecture/interactive_tool_walkthrough.md): Step-by-step tutorial to implement and register simulation tabs.
- [Documentation Index](docs/README.md): Overview of architecture guides and architectural decision records.

##  Getting Started

1.  **Fork the repository** on GitHub.
2.  **Clone your fork** locally:
    ```bash
    git clone https://github.com/fderuiter/OxidizeMath.git
    cd OxidizeMath
    ```
3.  **Create a branch** for your feature or fix:
    ```bash
    git checkout -b feature/amazing-new-math
    ```

##  Workflow

```mermaid
graph TD
    A[Start] --> B[Fork Repository]
    B --> C[Create Branch]
    C --> D[Code Changes]
    D --> E{Tests Pass?}
    E -->|No| D
    E -->|Yes| F[Write Docs]
    F --> G[Submit PR]
    G --> H{Review}
    H -->|Changes Requested| D
    H -->|Approved| I[Merge]
```

## Git Hooks & Guardrails

To ensure immediate commit feedback and high pre-push integrity, repository quality standards are enforced automatically across two 100% offline Git hook tiers: `.githooks/pre-commit` (`lint-staged`) for scoped staged-file and direct-crate checks, and `.githooks/pre-push` (`lint-push`) for reverse-dependent Clippy and full workspace traceability.

### Version-Controlled Hooks via `core.hooksPath`

Both `.githooks/pre-commit` and `.githooks/pre-push` are tracked directly under version control in the `.githooks/` directory instead of untracked local directories like `.git/hooks/`. Git is configured to use this version-controlled directory through the `core.hooksPath` setting:

```bash
git config core.hooksPath .githooks
```

#### Tier 1: Scoped Pre-Commit (`.githooks/pre-commit` -> `xtask lint-staged`)

Git executes `.githooks/pre-commit` before completing any `git commit`. The pre-commit hook runs the fast, offline, snapshot-backed suite (`cargo run -p xtask -- lint-staged`), anchored to the workspace root so nested crate invocations behave identically:
- Synchronizes the exact staged Git index (`git ls-files --stage` + `git cat-file --batch` with `--no-optional-locks`) into a stable reusable snapshot directory (`<target_dir>/lint-staged-snapshot`) and prunes untracked/deleted paths without touching or stashing the developer working tree, sharing Cargo compilation caches via `CARGO_TARGET_DIR` (with `OUT_DIR`-staged build scripts preventing `CARGO_MANIFEST_DIR` fingerprint drift).
- Checks formatting (`rustfmt --check`) on staged `.rs` files in the snapshot, escalating to `cargo fmt --all -- --check` when `.rustfmt.toml` or `rustfmt.toml` is staged.
- Runs `unified_verification batch-staged` (built with Cargo's default `dev` profile) scoped to staged files and directly touched crates when unescalated: staged ADR enforcement (`verify-records --staged`), touched-crate Cargo profile & lint inheritance checks (`check-profiles`), staged file-length limits (`check-file-lengths`), touched-crate & staged-guide documentation audits (`check-docs`), staged `.rs` AST clone detection (`check-duplicates`), staged `.rs` `@cite` citation verification (deferring full 804-file `traceability` unless `traceability.toml` or `papers/` changes), staged secret/entropy scanning (`check-entropy`), touched-crate & staged-`.md` fence policy auditing (`test-policy-audit`), and staged duplicate warnings.
- Runs `.github/` workflow and composite action linting (`lint-workflows`) once via `xtask` when `.github/` paths are staged.
- Validates internal relative Markdown links against the snapshot when `.md` files are staged, escalating to a full-repository Markdown link scan whenever tracked files are deleted or renamed.
- Restricts pre-commit host Clippy to directly modified member crates (`direct_crates`), running `wasm32-unknown-unknown` Clippy at commit time only when `math_explorer_gui` or `wasm32`-specific sources change, and escalates root manifest (`Cargo.toml`), lockfile (`Cargo.lock`), toolchain (`rust-toolchain*`, `.cargo/*`), or lint/trust configuration (`.clippy.toml`, `.rustfmt.toml`, `verification_whitelist.toml`, `verification_trust.json`) edits to full-workspace static checks and host/`wasm32` Clippy.
- Keeps pre-commit 100% offline by deferring reverse-dependent Clippy and full workspace traceability to `.githooks/pre-push` (`lint-push`), and deferring network-bound OSV vulnerability queries (`check-vulnerabilities`) and public API baseline drift (`check-api-drift`) to `cargo run -p xtask -- lint-all`.

If any scoped check fails, `.githooks/pre-commit` exits with a non-zero status and blocks the commit.

#### Tier 2: Pre-Push Reverse-Dependent & Traceability Gate (`.githooks/pre-push` -> `xtask lint-push`)

Git executes `.githooks/pre-push` before pushing commits to a remote (`cargo run -p xtask -- lint-push`), remaining 100% offline:
- Resolves changed paths across the commits being pushed (via `pre-push` stdin OID ranges or diffing against the upstream tracking ref / `origin/main` / `main`).
- Expands modified crates across workspace reverse dependents for host Clippy (`--all-targets --all-features -- -D warnings`), and runs `--target wasm32-unknown-unknown` Clippy across impacted web-compiled crates reachable from `math_explorer_gui/Cargo.toml` (escalating root manifest, lockfile, toolchain, or lint configuration edits to `--workspace`).
- Runs read-only ADR validation (`unified_verification verify-records`), full 804-file in-process literature citation and module verification coverage (`unified_verification traceability`), and declarative trust & quality floor checks (`unified_verification check-certificate`) across the pushed range without mutating tracked files.

If any pre-push check fails, `.githooks/pre-push` exits with a non-zero status and aborts the push.

### Automated Activation

Running the workspace setup command configures `core.hooksPath` to `.githooks` and ensures `0755` executable permissions on both `.githooks/pre-commit` and `.githooks/pre-push` on Unix platforms first, then adds the `wasm32-unknown-unknown` target, warns if optional browser tools are missing (pass `--web` to enforce them or `--hooks-only` to configure hooks only), and runs `cargo check --workspace` (unless `--check-only` is passed):

```bash
cargo run -p xtask -- setup
```

### Pre-PR Full Verification (`xtask lint-all`)

Before opening or updating a pull request, run the full workspace verification suite (aligned with [apps/unified_verification/README.md](apps/unified_verification/README.md) and `.github/workflows/ci.yml`):

```bash
cargo run -p xtask -- lint-all
```

This command builds `unified_verification` once with Cargo's development profile and executes all workspace quality gates (combining all `syn` AST passes into a single parse per Rust file via `batch-static`):
1. **Formatting**: `cargo fmt --all -- --check`
2. **Batched Static & Single-Pass AST Verification** (`unified_verification batch-static`):
   - **Cargo Profile & Lint Inheritance Verification** (`check-profiles`): enforces workspace `[profile.release]` (`opt-level = 3`, `overflow-checks = true`) and `[profile.wasm-release]` (`inherits = "release"`, `opt-level = "z"`), rejects member `[profile.release]`, `[profile.wasm-release]`, `[profile.dev]`, and `[profile.test]` overrides, and requires `[lints] workspace = true` in first-party member manifests.
   - **Architectural Decision Records** (`verify-records`): discovers ADRs directly from `docs/adr/` without requiring edits to `docs/adr/README.md`, enforcing `docs/adr/YYYYMMDD-slug.md` naming with valid calendar dates and unique `<slug>` identifiers for new ADRs (rejecting newly added 4-digit `NNNN-slug.md` files while keeping legacy `NNNN-slug.md` prefixes frozen and checking historical collisions against `[adr_verification]` in `verification_whitelist.toml`), `# ` and `## Status` headings outside code fences, and active (`--diff-filter=ACMR`) ADR updates when staged or branch diffs add `> 5` non-comment, non-blank production Rust lines in `src/*.rs` across `crates/` (excluding `unified_verification`, `markdown_tests`, and vendored `egui_plot`), `math_explorer/`, or `apps/math_explorer_gui/` (excluding `#[cfg(test)]` items, `tests/`, `benches/`, `*_tests.rs`, and prose/READMEs) or modify `api_baseline*`, `traceability.toml`, or runtime `Cargo.toml` tables.
   - **File Length Constraints** (`check-file-lengths`): enforces the 500-line ceiling per source file.
   - **CI Workflows** (`lint-workflows`): validates GitHub Actions workflows, local reusable workflows, and `.github/actions` composite actions for read-only permissions, concurrency controls, job timeouts, commit-pinned actions, and safe `run` expressions.
   - **Crate Documentation Audit** (`check-docs`): verifies README files and entrypoint docs.
   - **Single-Pass AST Verification** (`batch-ast`): parses each unique workspace `.rs` file at most once with `syn::parse_file` and runs AST clone detection (`check-duplicates`), public API drift against `apps/unified_verification/api_baseline.json` and per-crate `apps/unified_verification/api_baseline/<crate>.json` shards (`check-api-drift`), in-process literature/test traceability (`traceability`), entropy/secret scanning (`check-entropy`), and lint-bypass/unused-dependency policy auditing (`test-policy-audit`).
   - **Declarative Verification Trust & Quality Floors** (`check-certificate`): verifies declarative `verification_trust.json` (`interval_bounds`, `lean4_proof_bindings`, and `lean4_proof_digests`) against live Lean 4 proof digests and AST theorem bindings alongside ratcheted `[verify_suite]` assertion density and WASM path coverage floors and `[verification_debt]` caps in `verification_whitelist.toml` without tracking volatile density/coverage telemetry in git.
3. **Clippy Lints (Host & WebAssembly)**:
   ```bash
   cargo clippy --workspace --all-targets --all-features -- -D warnings
   cargo clippy --workspace --lib --bins --tests --target wasm32-unknown-unknown --all-features -- -D warnings
   ```
4. **Documentation**: `cargo doc --workspace --no-deps --all-features` (with warnings treated as errors)
5. **Documentation Tests**: `cargo test --doc --workspace --all-features`
6. **Bare-Metal `no_std` Verification**: `cargo run -p xtask -- check-no-std --skip-std-default-docs`
7. **Markdown Links**: `cargo run -p xtask -- check-markdown-links` (validates internal relative links in active guides, `.rs` docstrings, and edited ADRs, while restricting unchanged historical `docs/adr/*.md` records to sibling `docs/adr/` and `papers/references.bib` targets)
8. **System Overview Freshness**: `cargo run -p xtask -- generate-overview --check`
9. **Supply-Chain & Numerical Security Gate**: `cargo run -p xtask -- check-security` (scans dependencies against OSV advisories alongside lockfile and numerical security policies)
10. **6-Tier Scientific Verification Pyramid**: `cargo run -p xtask -- verify-pyramid` (certifies all 55 numerical solvers via MMS convergence, property sweeps, golden fixtures, stochastic moments, outward-rounded interval enclosures, and `sorry`-free Lean 4 proof digests)

Individual gates, baseline regeneration, and the full coverage-backed verification suite can also be invoked directly:

```bash
# Run individual pre-flight static gates via xtask or unified_verification
cargo run -p xtask -- check-profiles
cargo run -p xtask -- check-duplicates
cargo run -p xtask -- check-api-drift

# Regenerate api_baseline.json and per-crate api_baseline/<crate>.json shards after intentional public API changes (must accompany an ADR in docs/adr/)
cargo run -p xtask -- regenerate-baseline
cargo run -p unified_verification --release -- regenerate-baseline

# Verify declarative trust and emit target/verification/Verification_Certificate.json without llvm-cov
cargo run -p xtask -- check-certificate --output-cert target/verification/Verification_Certificate.json
cargo run -p unified_verification --release --features scientific --bin unified_verification_scientific -- check-certificate --output-cert target/verification/Verification_Certificate.json

# Execute the full high-integrity verification suite in read-only --check mode and emit target/verification/Verification_Certificate.json
cargo run -p xtask -- verify-suite --check --output-cert target/verification/Verification_Certificate.json
cargo run -p unified_verification --release --features scientific,advisories --bin unified_verification_scientific -- verify-suite --check --output-cert target/verification/Verification_Certificate.json

# Execute the coverage-only verification suite variant (requires --features scientific only)
cargo run -p xtask -- verify-suite --coverage-only --check --allow-local-dev --output-cert target/verification/Verification_Certificate.json
cargo run -p unified_verification --release --features scientific --bin unified_verification_scientific -- verify-suite --coverage-only --check --allow-local-dev --output-cert target/verification/Verification_Certificate.json

# Explicitly refresh tracked verification_trust.json when Lean 4 proofs or Tier 5 interval enclosures intentionally change
cargo run -p xtask -- check-certificate --write-trust
cargo run -p unified_verification --release --features scientific --bin unified_verification_scientific -- check-certificate --write-trust
```

### Troubleshooting

- **Git hooks do not execute on `git commit` or `git push`**:
  Verify your local Git configuration points to `.githooks`:
  ```bash
  git config core.hooksPath
  ```
  If this command returns nothing or an unexpected path, configure it by running:
  ```bash
  cargo run -p xtask -- setup --hooks-only
  # or manually:
  git config core.hooksPath .githooks
  ```

- **Permission denied when committing or pushing (Unix / macOS)**:
  Ensure both hook scripts have executable permissions:
  ```bash
  chmod +x .githooks/pre-commit .githooks/pre-push
  ```

- **Emergency Hook Bypass**:
  In rare situations where a local commit or push must be made without running verification checks (such as an emergency work-in-progress checkpoint on a private development branch), pass `--no-verify` (`git commit --no-verify` or `git push --no-verify`):
  ```bash
  git commit --no-verify -m "wip: checkpoint"
  ```
  Note that continuous integration (CI) workflows enforce all checks on pull requests regardless of local bypasses.

##  Testing

We take reliability seriously. Before submitting, ensure all tests pass across the entire workspace member list in `Cargo.toml`.

```bash
# Run tests across all workspace member crates
cargo test --workspace --all-features

# Run checks across all workspace members (including GUI and tooling)
cargo check --workspace
```

If you add new functionality, **you must add tests**.
- **Unit Tests**: Place them in an inline `#[cfg(test)] mod tests { ... }` block or extract them into an out-of-line `#[cfg(test)] mod tests;` sibling `tests.rs` (or `*_tests.rs`) file so unit tests receive a dedicated 500-line file budget without requiring file-level `opt_out = "tests"` attributes.
- **Integration Tests**: Place them in the `tests/` directory.

##  Contributing to the GUI

The `math_explorer_gui` crate is built with **egui** and **eframe**. For a complete walkthrough on creating and registering new interactive simulation tools, follow the [Interactive Tool Walkthrough](docs/architecture/interactive_tool_walkthrough.md).

*   **Structure:**
    *   UI code resides in `apps/math_explorer_gui/src`.
    *   The GUI should primarily visualize and control logic defined in domain crates or the core `oxidizemath` library. Avoid implementing heavy mathematical logic directly in the GUI crate.
*   **Dependencies:** We maintain strict version compatibility between `egui`, `eframe`, and `egui_plot`. Check `Cargo.toml` before updating dependencies.

##  Documentation Style Guide

We follow the **Curator's Philosophy**: "Code explains HOW; Docs explain WHY."

*   **Public API**: Every new or updated public struct, enum, trait, and function must have a docstring (`///`). Our automated integration checks will fail if you submit undocumented public APIs.
*   **Legacy Exemptions**: To prevent delaying ongoing work, older undocumented modules are grandfathered in. If you are touching a legacy module that has no documentation, you may leave it exempt. Existing exemptions are declared at the module level using `#[allow(missing_docs)]`. **Do not** add crate-level exemptions (e.g., `#![allow(missing_docs)]` in `lib.rs`), as any new files must be properly documented.
*   **Examples**: Include runnable examples in your docstrings using generic code blocks or doctests.
*   **Clarity**: Avoid fluff words ("simple", "easy"). Be precise.
*   **Mental Compilation**: Ensure your examples are syntactically correct and import necessary dependencies.
*   **Update the "Front Door"**: If you touch a core feature, update the `README.md` summary to reflect it.

Example:

```text
/// Checks if a number is a prime number.
///
/// # Arguments
///
/// * `n` - The number to check.
///
/// # Returns
///
/// `true` if `n` is prime, `false` otherwise.
///
/// # Example
///
/// ```
/// use math_explorer::pure_math::number_theory::is_prime;
/// assert!(is_prime(5));
/// assert!(!is_prime(4));
/// ```text
pub fn is_prime(n: u64) -> bool { ... }
```

##  Submission Process

1.  **Commit your changes** with a descriptive message.
2.  **Push to your branch**.
3.  **Open a Pull Request**.
4.  **Wait for review**. We might ask for changes to code or documentation.

###  Documentation Checklist

Before marking your PR as ready, ensure you have:

- [ ] Added docstrings to all new public items.
- [ ] Included a runnable example for complex logic.
- [ ] Verified that `cargo test --doc` passes.
- [ ] Updated `README.md` if you added a new module or feature.
- [ ] Checked for broken links or typos.

Thank you for helping us fight Knowledge Rot!

## Architectural Decision Records (ADRs)

Before making significant structural changes, please review our existing architectural decisions. For example, our approach to workspace design is detailed in the [Dynamic Workspace Discovery](docs/adr/0001-dynamic-workspace-discovery.md) ADR, and conventions are documented in [docs/adr/README.md](docs/adr/README.md). New ADRs under `docs/adr/` must use `YYYYMMDD-slug.md` filenames with a valid calendar date, a unique lowercase kebab-case `<slug>`, and top-level `# <Title>` plus `## Status` headings; `unified_verification` discovers ADRs directly from `docs/adr/` so contributors do not edit `docs/adr/README.md` or `docs/README.md` when adding a new ADR (eliminating parallel PR merge conflicts), while historical 4-digit `NNNN-slug.md` prefixes remain frozen so existing links stay stable.

## Critical Safety & Quality Standards (The NASA Power of 10)

To ensure reliability and verifiability, we adopt an adaptation of NASA's "Power of 10" rules for this codebase. Adherence to these rules is mandatory for core logic.

1.  **Simple Control Flow**:
    *   **Rule**: Restrict code to very simple control flow constructs.
    *   **Implementation**: Do not use recursion; use iterative solutions. Avoid complex `break`/`continue` logic where a simple iterator would suffice. No `goto` (obviously).

2.  **Fixed Loop Bounds**:
    *   **Rule**: All loops must have fixed upper bounds.
    *   **Implementation**: Ensure iterators are finite. When using `while` loops, include a safety counter to prevent infinite execution (e.g., `let mut safety = 0; while condition && safety < MAX_ITER { ... safety += 1; }`).

3.  **No Dynamic Memory Allocation (Post-Init)**:
    *   **Rule**: Do not use dynamic memory allocation after initialization.
    *   **Implementation**: Minimize dynamic allocation during the core simulation loop. Pre-allocate `Vec` capacities (`Vec::with_capacity`). Avoid creating new heap-allocated structures inside hot loops. See the [Zero-Allocation Runtime Guide](docs/architecture/zero_allocation_runtime.md) for details.

4.  **Limit Function Length**:
    *   **Rule**: No function should be longer than what can be printed on a single sheet of paper (approx. 60 lines).
    *   **Implementation**: Decompose large functions into smaller, testable helper functions. If a function is too long, it likely violates the Single Responsibility Principle.

5.  **Assertion Density**:
    *   **Rule**: The assertion density of the code should average to a minimum of two assertions per function.
    *   **Implementation**: Use `assert!` to enforce invariants (e.g., "mass must be positive") and `debug_assert!` for performance-critical checks. Validate function inputs and state consistency rigorously.

6.  **Small Data Scope**:
    *   **Rule**: Data objects must be declared at the smallest possible level of scope.
    *   **Implementation**: Avoid `static` or global state. Variables should be local to their usage block. Pass data explicitly via arguments rather than relying on shared mutable state.

7.  **Check Return Values**:
    *   **Rule**: The return value of non-void functions must be checked by each calling function.
    *   **Implementation**: **Never ignore `Result`**. Use `?` propagation or handle errors explicitly. Do not use `let _ = ...` to suppress errors. Compiler warnings about unused results must be resolved.

8.  **Limited Preprocessor Use**:
    *   **Rule**: The use of the preprocessor must be limited.
    *   **Implementation**: Avoid complex macros and conditional compilation (`#[cfg]`) inside function bodies. Use generic traits and polymorphism instead of macros where possible.

9.  **Restricted Pointer Use**:
    *   **Rule**: The use of pointers should be restricted.
    *   **Implementation**: Avoid `unsafe` blocks and raw pointers unless absolutely necessary for FFI or performance (with rigorous justification). Prefer safe references and smart pointers (`Box`, `Rc`, `Arc`).

10. **Compile with All Warnings**:
    *   **Rule**: All code must be compiled with all compiler warnings enabled.
    *   **Implementation**: Treat warnings as errors. Inherit `[workspace.lints]` via `[lints] workspace = true` in every first-party `Cargo.toml`, avoid crate-level or module-level Clippy bypasses, and run `cargo clippy -- -D warnings` regularly. Zero tolerance for compiler warnings.
