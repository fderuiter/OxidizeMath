# Security Policy

## Supported versions

OxidizeMath hasn't published a tagged release yet. Security fixes land on `main`, and the next release will carry them.

| Version | Supported |
| :--- | :--- |
| `main` | Yes |
| Anything older | No |

## Reporting a vulnerability

Please don't open a public issue for a security problem.

Report it privately through GitHub instead: open the repository's **Security** tab and choose **Report a vulnerability**, or go straight to the [new advisory form](https://github.com/fderuiter/OxidizeMath/security/advisories/new). Include the affected crate or app, the commit you tested, and the smallest input that reproduces the problem.

This is a volunteer project, so replies are best effort. You'll hear back in the advisory thread, and fixes are credited there unless you ask otherwise.

## What's in scope

- Memory safety or soundness bugs in any workspace crate, including the C ABI in `oxidize_ffi` and the Python bindings in `oxidize_py`.
- Inputs that make `oxidize-cli` or the bindings run unbounded, despite their documented limits on grid size, iterations, and tolerances.
- Script injection or Content Security Policy bypasses in the Math Explorer web app, including crafted share links.
- Weaknesses in the offline certificate and checksum verification done by `oxidize-cli verify-certificate`.

Numerical accuracy problems are bugs, not vulnerabilities. Please file those as regular issues.

## How the repo guards itself

CI runs a security and lockfile policy gate on every pull request:

```bash
cargo run -p xtask -- check-security
```

Workflow actions are pinned to full commit SHAs, and workflow permissions default to read-only.
