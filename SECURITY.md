# Security Policy

## Supported Versions

Security fixes and dependency updates apply to the current workspace release line declared in root `Cargo.toml`.

| Version | Supported |
| :--- | :--- |
| `0.5.x` | Yes |
| `< 0.5.0` | No |

## Reporting a Vulnerability

Do not open a public GitHub issue for suspected security vulnerabilities, memory-safety bugs in `unsafe` FFI/WASM boundaries, supply-chain tampering, or CSP bypasses in the web shell.

1. Use **GitHub Private Vulnerability Reporting** under the repository's **Security > Advisories** tab to submit a confidential report.
2. Include the affected crate or file path, reproduction steps (or minimal failing input), target triple (`x86_64`, `wasm32`, or `thumbv7em-none-eabihf`), and any suggested fix.
3. Maintainers aim to acknowledge reports within 5 business days and provide a triage update or remediation timeline once reproduced.

## Automated Security and Supply-Chain Gates

OxidizeMath enforces deterministic verification and dependency integrity checks in CI and locally via `xtask`:

- **Dependency advisory scan:** scans workspace dependencies against OSV vulnerability advisories.
  ```bash
  cargo run -p xtask -- check-vulnerabilities
  ```
- **Lockfile, license, and security suite gate:** validates `Cargo.lock` package sources, allowed SPDX licenses, advisories, and Tier 5 `security_*` regression suites.
  ```bash
  cargo run -p xtask -- check-security
  ```
- **Cryptographic proof and interval trust anchor (`verification_trust.json`):** binds live Lean 4 proof digests and outward-rounded interval enclosures to workspace modules. Verify integrity locally without mutating tracked files:
  ```bash
  cargo run -p xtask -- check-certificate --output-cert target/verification/Verification_Certificate.json
  ```
- **WebAssembly shell CSP and fault isolation:** `apps/math_explorer_gui/index.html` and `Trunk.toml` enforce a strict Content Security Policy verified by headless Chromium tests (`scripts/playwright_smoke.py`).

## Scope Notes

- Experimental research crates (`domain_climate` / `Cera`, `favoritism`, and other `[EXP]` modules in `traceability.toml`) are not audited for production safety; check a module's `MaturityTier` before deploying it in sensitive workloads.
- Release installers, CLI archives, Python wheels, C FFI archives, and GitHub Pages artifacts ship with verified `SHA256SUMS` manifests generated in CI.
