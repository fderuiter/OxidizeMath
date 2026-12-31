use std::path::Path;
use std::process::Command;

const DOCS_ONLY_EXACT_PATHS: &[&str] = &[
    "README.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "AGENTS.md",
    "CHANGELOG.md",
    ".github/CODEOWNERS",
    ".github/pull_request_template.md",
    ".github/PULL_REQUEST_TEMPLATE.md",
];

const DOCS_ONLY_PREFIXES: &[&str] = &["docs/", ".github/ISSUE_TEMPLATE/"];

pub(super) const WHITELIST_EXACT_PATH: &str = "verification_whitelist.toml";

const PAPERS_EXACT_PATHS: &[&str] = &[
    "traceability.toml",
    "verification_trust.json",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".github/workflows/ci.yml",
    ".github/workflows/ci-artifacts.yml",
    ".github/workflows/ci-pages.yml",
    ".github/workflows/ci-release.yml",
    "apps/xtask/Cargo.toml",
    "apps/xtask/src/main.rs",
    "apps/unified_verification/Cargo.toml",
    "apps/unified_verification/src/lib.rs",
    "apps/unified_verification/src/main.rs",
    "apps/unified_verification/src/bin/unified_verification_scientific.rs",
    "apps/unified_verification/src/report.rs",
    "apps/unified_verification/src/pyramid_cli.rs",
    "apps/unified_verification/src/suite_cli.rs",
    "apps/unified_verification/src/whitelist.rs",
    "apps/unified_verification/src/manifest_cache.rs",
    "apps/unified_verification/src/opt_out_scope.rs",
    "apps/unified_verification/src/wasm_coverage.rs",
    "apps/unified_verification/src/utils.rs",
];

const PAPERS_PREFIXES: &[&str] = &[
    "papers/",
    "apps/xtask/src/papers",
    "apps/unified_verification/src/report/",
    "apps/unified_verification/src/whitelist/",
    "crates/01_pure/oxidize_traceability/",
    "proofs/",
    ".cargo/",
    ".github/actions/cargo-cache/",
    ".github/actions/setup-rust-env/",
    "scripts/ci/",
];

const INSTALLER_EXACT_PATHS: &[&str] = &[
    "LICENSE",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".github/workflows/ci.yml",
    ".github/workflows/ci-artifacts.yml",
    ".github/workflows/ci-release.yml",
    "scripts/ci/package_installer.sh",
    "scripts/ci/package_cli.sh",
    "scripts/ci/prepare_release_assets.sh",
    "scripts/ci/publish_github_release.sh",
];

const INSTALLER_PREFIXES: &[&str] = &[
    "apps/oxidize-cli/",
    ".cargo/",
    ".github/actions/cargo-cache/",
    ".github/actions/ci-tool-cache/",
    ".github/actions/setup-rust-env/",
    ".github/actions/verify-sha256sums/",
];

const BINDINGS_EXACT_PATHS: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    ".github/workflows/ci.yml",
    ".github/workflows/bindings.yml",
    "apps/xtask/src/bindings_abi.rs",
    "scripts/ci/package_c_ffi.sh",
    "scripts/ci/package_python_wheel.sh",
    "scripts/ci/pip_install_locked.sh",
    "scripts/ci/requirements-wheel.txt",
    "scripts/ci/requirements-lint.txt",
];

const BINDINGS_PREFIXES: &[&str] = &[
    "crates/04_bindings/oxidize_ffi/",
    "crates/04_bindings/oxidize_py/",
    "bindings/",
    "apps/xtask/src/bindings_abi/",
    ".cargo/",
    ".github/actions/cargo-cache/",
    ".github/actions/ci-tool-cache/",
    ".github/actions/setup-rust-env/",
    ".github/actions/verify-sha256sums/",
];

const WASM_EXACT_PATHS: &[&str] = &[
    "traceability.toml",
    "verification_trust.json",
    "Cargo.toml",
    "Cargo.lock",
    "rust-toolchain.toml",
    "biome.json",
    ".github/workflows/ci.yml",
    ".github/workflows/ci-wasm.yml",
    "scripts/verify_wasm_budget.sh",
    "scripts/finalize_web_dist.sh",
    "scripts/compress_dist.sh",
    "scripts/test_web_shell_contract.mjs",
    "scripts/test_web_shell_sw_contract.mjs",
    "scripts/playwright_smoke.py",
    "scripts/wasm_test_runner.py",
    "scripts/web_test_common.py",
    "scripts/ci/package_wasm_sdk.sh",
    "scripts/ci/lint_wasm_sdk_js.sh",
    "scripts/ci/install_pinned_binary.sh",
    "scripts/ci/install_brotli_cli.sh",
    "scripts/ci/brotli_cli.py",
    "scripts/ci/pip_install_locked.sh",
    "scripts/ci/requirements-brotli.txt",
    "scripts/ci/requirements-playwright.txt",
];

const WASM_PREFIXES: &[&str] = &[
    "crates/",
    "scripts/playwright_smoke/",
    "scripts/wasm_runner/",
    ".cargo/",
    ".github/actions/cargo-cache/",
    ".github/actions/ci-binary-cache/",
    ".github/actions/ci-tool-cache/",
    ".github/actions/setup-playwright/",
    ".github/actions/setup-rust-env/",
    ".github/actions/setup-wasm-web/",
    ".github/actions/verify-sha256sums/",
];

/// Path-scoped change flags emitted by `xtask ci-detect-changes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScopedChangeFlags {
    pub docs_only: bool,
    pub rust_changed: bool,
    pub wasm_changed: bool,
    pub bindings_changed: bool,
    pub installer_changed: bool,
    pub papers_changed: bool,
}

impl ScopedChangeFlags {
    /// Returns fail-closed defaults used for non-PR events and git-diff fallbacks.
    pub(crate) const fn all_enabled() -> Self {
        Self {
            docs_only: false,
            rust_changed: true,
            wasm_changed: true,
            bindings_changed: true,
            installer_changed: true,
            papers_changed: true,
        }
    }
}

fn matches_any(path: &str, exact: &[&str], prefixes: &[&str], extra: &[String]) -> bool {
    exact.contains(&path)
        || prefixes.iter().any(|p| path.starts_with(p))
        || extra.iter().any(|p| path.starts_with(p.as_str()))
}

fn is_docs_only_path(path: &str) -> bool {
    matches_any(path, DOCS_ONLY_EXACT_PATHS, DOCS_ONLY_PREFIXES, &[])
}

fn discover_gui_path_prefixes(ws_root: &Path) -> Result<Vec<String>, String> {
    let specs = workspace_manifest::discover_gui_crates_std(ws_root)
        .map_err(|e| format!("Failed to discover GUI crates: {e}"))?;
    if specs.is_empty() {
        return Err("No GUI crates discovered from [package.metadata.oxidize].gui_role".into());
    }
    Ok(specs
        .into_iter()
        .map(|s| format!("{}/", s.member_path.trim_end_matches('/')))
        .collect())
}

fn discover_workspace_member_prefixes(ws_root: &Path) -> Result<Vec<String>, String> {
    let crates = workspace_manifest::load_workspace_crates(ws_root);
    if crates.is_empty() {
        return Err("Failed to load workspace member crates from Cargo.toml".into());
    }
    Ok(crates
        .into_iter()
        .map(|c| format!("{}/", c.dir.trim_end_matches('/')))
        .collect())
}

fn git_show_blob(ws_root: &Path, sha: &str, rel_path: &str) -> Option<String> {
    let spec = format!("{sha}:{rel_path}");
    let out = Command::new("git")
        .current_dir(ws_root)
        .args(["--no-optional-locks", "show", &spec])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Classifies a PR diff of `verification_whitelist.toml` between `base` and `head`.
///
/// Returns `true` (fail-closed) if git blobs or workspace crates cannot be loaded, or if
/// `classify_whitelist_diff` returns [`workspace_manifest::ConfigDiffScope::FullWorkspace`].
pub(super) fn whitelist_diff_forces_papers(ws_root: &Path, base: &str, head: &str) -> bool {
    let crates = workspace_manifest::load_workspace_crates(ws_root);
    if crates.is_empty() {
        return true;
    }
    let (Some(base_wl), Some(head_wl)) = (
        git_show_blob(ws_root, base, WHITELIST_EXACT_PATH),
        git_show_blob(ws_root, head, WHITELIST_EXACT_PATH),
    ) else {
        return true;
    };
    workspace_manifest::classify_whitelist_diff(&base_wl, &head_wl, &crates).is_full_workspace()
}

/// Evaluates whether a changed file list triggers scoped CI gates using workspace metadata.
#[cfg(test)]
pub(crate) fn evaluate_changed_paths<S: AsRef<str>>(changed_files: &[S]) -> ScopedChangeFlags {
    evaluate_changed_paths_for_workspace(&crate::gates::resolve_workspace_root(), changed_files)
}

/// Evaluates whether a changed file list triggers scoped CI gates for `ws_root` (fail-closed).
#[cfg(test)]
pub(crate) fn evaluate_changed_paths_for_workspace<S: AsRef<str>>(
    ws_root: &Path,
    changed_files: &[S],
) -> ScopedChangeFlags {
    evaluate_changed_paths_with_whitelist_scope(ws_root, changed_files, true)
}

/// Evaluates scoped CI gates for `ws_root`, using `whitelist_forces_papers` when
/// `verification_whitelist.toml` is present in `changed_files`.
pub(super) fn evaluate_changed_paths_with_whitelist_scope<S: AsRef<str>>(
    ws_root: &Path,
    changed_files: &[S],
    whitelist_forces_papers: bool,
) -> ScopedChangeFlags {
    let gui_prefixes = match discover_gui_path_prefixes(ws_root) {
        Ok(prefixes) => prefixes,
        Err(err) => {
            eprintln!("Warning: {err}; forcing scoped gates to true.");
            return ScopedChangeFlags::all_enabled();
        }
    };
    let member_prefixes = match discover_workspace_member_prefixes(ws_root) {
        Ok(prefixes) => prefixes,
        Err(err) => {
            eprintln!("Warning: {err}; forcing scoped gates to true.");
            return ScopedChangeFlags::all_enabled();
        }
    };
    let mut flags = ScopedChangeFlags::default();
    let (mut saw_any, mut all_docs) = (false, true);

    for raw in changed_files {
        let path = raw.as_ref().trim().replace('\\', "/");
        if path.is_empty() {
            continue;
        }
        saw_any = true;
        let p = path.as_str();
        if is_docs_only_path(p) {
            continue;
        }
        all_docs = false;
        if !p.starts_with("papers/") {
            flags.rust_changed = true;
        }
        if (p == WHITELIST_EXACT_PATH && whitelist_forces_papers)
            || matches_any(p, PAPERS_EXACT_PATHS, PAPERS_PREFIXES, &[])
        {
            flags.papers_changed = true;
        }
        if matches_any(p, INSTALLER_EXACT_PATHS, INSTALLER_PREFIXES, &gui_prefixes) {
            flags.installer_changed = true;
        }
        if matches_any(p, BINDINGS_EXACT_PATHS, BINDINGS_PREFIXES, &[]) {
            flags.bindings_changed = true;
        }
        if matches_any(p, WASM_EXACT_PATHS, WASM_PREFIXES, &member_prefixes) {
            flags.wasm_changed = true;
        }
    }

    flags.docs_only = saw_any && all_docs;
    flags
}
