use super::manifest_model::WorkspaceManifestModel;
use regex::Regex;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

pub(super) const FALLBACK_DOMAIN_NAMES: &[&str] = &[
    "pure_math",
    "domain_ai",
    "domain_applied",
    "domain_biology",
    "domain_climate",
    "domain_engineering",
    "domain_epidemiology",
    "domain_or",
    "domain_physics",
];

fn is_rust_code_fence(tag: &str) -> bool {
    let trimmed = tag.trim();
    trimmed.is_empty()
        || matches!(
            trimmed,
            "rust" | "no_run" | "should_panic" | "compile_fail" | "ignore"
        )
        || trimmed.starts_with("rust,")
        || trimmed.starts_with("rust ")
}

fn collect_files_with_ext(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for path in paths {
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name == "target" || name == ".git" {
            continue;
        }
        if path.is_dir() {
            collect_files_with_ext(&path, ext, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some(ext) {
            out.push(path);
        }
    }
}

pub(super) fn discover_domain_dirs(workspace_root: &Path) -> Vec<PathBuf> {
    if let Ok(model) = WorkspaceManifestModel::load(workspace_root) {
        let mut dirs: Vec<PathBuf> = model
            .domain_pkgs()
            .into_iter()
            .map(|p| workspace_root.join(&p.member_dir))
            .collect();
        dirs.sort();
        return dirs;
    }
    let mut dirs = Vec::new();
    for tier_sub in ["crates", "crates/03_domains"] {
        for name in FALLBACK_DOMAIN_NAMES {
            let p = workspace_root.join(tier_sub).join(name);
            if p.is_dir() {
                dirs.push(p);
            }
        }
    }
    dirs.sort();
    dirs.dedup();
    dirs
}

pub(super) fn discover_facade_and_cli_dirs(workspace_root: &Path) -> Vec<PathBuf> {
    let mut set = BTreeSet::new();
    if let Ok(model) = WorkspaceManifestModel::load(workspace_root) {
        for p in model.facade_pkgs() {
            set.insert(workspace_root.join(&p.member_dir));
        }
        if let Some(cli) = model.cli_examples_pkg() {
            set.insert(workspace_root.join(&cli.member_dir));
        }
        return set.into_iter().collect();
    }
    for rel in [
        "oxidizemath",
        "math_explorer",
        "crates/04_bindings/oxidizemath",
        "crates/04_bindings/math_explorer",
        "apps/oxidize-cli",
    ] {
        let p = workspace_root.join(rel);
        if p.is_dir() {
            set.insert(p);
        }
    }
    set.into_iter().collect()
}

fn collect_active_guide_paths(workspace_root: &Path) -> Vec<PathBuf> {
    let mut guides = Vec::new();
    let root_readme = workspace_root.join("README.md");
    if root_readme.is_file() {
        guides.push(root_readme);
    }
    for dir in discover_facade_and_cli_dirs(workspace_root) {
        collect_files_with_ext(&dir, "md", &mut guides);
    }
    for dom_dir in discover_domain_dirs(workspace_root) {
        collect_files_with_ext(&dom_dir, "md", &mut guides);
    }

    let mut docs_md = Vec::new();
    collect_files_with_ext(&workspace_root.join("docs"), "md", &mut docs_md);
    let adr_dir = workspace_root.join("docs").join("adr");
    for md_path in docs_md {
        if !md_path.starts_with(&adr_dir) {
            guides.push(md_path);
        }
    }
    guides.sort();
    guides.dedup();
    guides
}

pub(super) struct FacadeImportPatterns {
    pub(super) doc_re: Regex,
    pub(super) forbidden_re: Regex,
    pub(super) bypass_re: Regex,
}

impl FacadeImportPatterns {
    pub(super) fn new() -> Self {
        Self {
            doc_re: Regex::new(r"^\s*(?://!|///)\s?(.*)$").expect("Valid regex"),
            forbidden_re: Regex::new(r"(?:^|[^:\w])(domain_[a-z0-9_]+|pure_math)::")
                .expect("Valid regex"),
            bypass_re: Regex::new(
                r"(?:^|[^:\w])(domain_[a-z0-9_]+|pure_math|math_commons|oxidize_core|nalgebra|num_complex|petgraph|rand)::",
            )
            .expect("Valid regex"),
        }
    }
}

pub(super) fn check_markdown_facade_imports_with_regex(
    path: &Path,
    content: &str,
    forbidden_re: &Regex,
) -> Vec<String> {
    let mut violations = Vec::new();
    let mut in_fence = false;
    let mut is_rust = false;

    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if let Some(after_ticks) = trimmed.strip_prefix("```") {
            if !in_fence {
                in_fence = true;
                is_rust = is_rust_code_fence(after_ticks);
            } else {
                in_fence = false;
                is_rust = false;
            }
            continue;
        }
        if !in_fence || !is_rust {
            continue;
        }
        if trimmed.starts_with("# ") || trimmed == "#" || trimmed.starts_with("//") {
            continue;
        }
        let code_part = trimmed.split("//").next().unwrap_or(trimmed);
        if let Some(caps) = forbidden_re.captures(code_part) {
            violations.push(format!(
                "{}:{}: Consumer guide snippet imports internal crate `{}` directly instead of `oxidizemath::` / `math_explorer::`",
                path.display(),
                idx + 1,
                caps.get(1).unwrap().as_str()
            ));
        }
    }
    violations
}

/// Checks Markdown content for visible internal `domain_*::` or `pure_math::` imports/paths
/// inside Rust code fences (ignoring hidden `# ` lines and comments).
#[cfg(test)]
pub fn check_markdown_facade_imports(path: &Path, content: &str) -> Vec<String> {
    let forbidden_re =
        Regex::new(r"(?:^|[^:\w])(domain_[a-z0-9_]+|pure_math)::").expect("Valid regex");
    check_markdown_facade_imports_with_regex(path, content, &forbidden_re)
}

pub(super) fn owning_crate_for_rust_path(path: &Path) -> Option<String> {
    let comps: Vec<String> = path
        .components()
        .filter_map(|c| c.as_os_str().to_str().map(str::to_string))
        .collect();
    for idx in 1..comps.len() {
        if comps[idx] == "src" {
            let candidate = &comps[idx - 1];
            if candidate == "pure_math" || candidate.starts_with("domain_") {
                return Some(candidate.clone());
            }
        }
    }
    None
}

pub(super) fn check_rustdoc_facade_imports_with_regexes(
    path: &Path,
    content: &str,
    doc_re: &Regex,
    forbidden_re: &Regex,
    owning_crate: Option<&str>,
) -> Vec<String> {
    let mut violations = Vec::new();
    let mut in_fence = false;
    let mut is_rust = false;

    for (idx, line) in content.lines().enumerate() {
        let Some(caps) = doc_re.captures(line) else {
            in_fence = false;
            is_rust = false;
            continue;
        };
        let doc_line = caps.get(1).map_or("", |m| m.as_str()).trim();
        if let Some(after_ticks) = doc_line.strip_prefix("```") {
            if !in_fence {
                in_fence = true;
                is_rust = is_rust_code_fence(after_ticks);
            } else {
                in_fence = false;
                is_rust = false;
            }
            continue;
        }
        if !in_fence || !is_rust {
            continue;
        }
        if doc_line.starts_with("# ") || doc_line == "#" || doc_line.starts_with("//") {
            continue;
        }
        let code_part = doc_line.split("//").next().unwrap_or(doc_line);
        for caps in forbidden_re.captures_iter(code_part) {
            let matched = caps.get(1).unwrap().as_str();
            if owning_crate == Some(matched) {
                continue;
            }
            violations.push(format!(
                "{}:{}: Visible rustdoc snippet imports internal crate `{matched}` directly instead of `oxidizemath::` / `math_explorer::`",
                path.display(),
                idx + 1,
            ));
        }
    }
    violations
}

/// Checks Rust source doc-comment fences (`///` / `//!`) for visible internal
/// `domain_*::` or `pure_math::` imports/paths (permitting owning-crate paths in Tier 1/3).
#[cfg(test)]
pub fn check_rustdoc_facade_imports(path: &Path, content: &str) -> Vec<String> {
    let patterns = FacadeImportPatterns::new();
    let owning = owning_crate_for_rust_path(path);
    check_rustdoc_facade_imports_with_regexes(
        path,
        content,
        &patterns.doc_re,
        &patterns.forbidden_re,
        owning.as_deref(),
    )
}

pub(super) fn check_example_facade_imports_with_regex(
    path: &Path,
    content: &str,
    bypass_re: &Regex,
) -> Vec<String> {
    let mut violations = Vec::new();

    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") {
            continue;
        }
        let code_part = trimmed.split("//").next().unwrap_or(trimmed);
        for caps in bypass_re.captures_iter(code_part) {
            let ident_match = caps.get(1).unwrap();
            let prefix_before = &code_part[..ident_match.start()];
            if prefix_before.ends_with("oxidizemath::")
                || prefix_before.ends_with("math_explorer::")
            {
                continue;
            }
            violations.push(format!(
                "{}:{}: Example/benchmark bypasses `oxidizemath` / `math_explorer` facade via `{}`",
                path.display(),
                idx + 1,
                ident_match.as_str()
            ));
        }
    }
    violations
}

/// Checks CLI `examples/*.rs` and facade `benches/*.rs` for facade-bypassing imports.
#[cfg(test)]
pub fn check_example_facade_imports(path: &Path, content: &str) -> Vec<String> {
    let bypass_re = Regex::new(
        r"(?:^|[^:\w])(domain_[a-z0-9_]+|pure_math|math_commons|oxidize_core|nalgebra|num_complex|petgraph|rand)::",
    )
    .expect("Valid regex");
    check_example_facade_imports_with_regex(path, content, &bypass_re)
}

/// Audits active Markdown guides, domain rustdoc blocks, and facade examples/benchmarks.
pub fn audit_facade_import_hygiene(workspace_root: &Path) -> Vec<String> {
    let patterns = FacadeImportPatterns::new();
    let mut violations = Vec::new();

    for md_path in collect_active_guide_paths(workspace_root) {
        if let Ok(content) = fs::read_to_string(&md_path) {
            violations.extend(check_markdown_facade_imports_with_regex(
                &md_path,
                &content,
                &patterns.forbidden_re,
            ));
        }
    }

    for src_dir in discover_domain_dirs(workspace_root) {
        let owning = src_dir.file_name().and_then(|s| s.to_str());
        let mut rs_files = Vec::new();
        collect_files_with_ext(&src_dir.join("src"), "rs", &mut rs_files);
        for rs_path in rs_files {
            if let Ok(content) = fs::read_to_string(&rs_path) {
                violations.extend(check_rustdoc_facade_imports_with_regexes(
                    &rs_path,
                    &content,
                    &patterns.doc_re,
                    &patterns.forbidden_re,
                    owning,
                ));
            }
        }
    }
    for src_dir in discover_facade_and_cli_dirs(workspace_root) {
        let mut rs_files = Vec::new();
        collect_files_with_ext(&src_dir.join("src"), "rs", &mut rs_files);
        for rs_path in rs_files {
            if let Ok(content) = fs::read_to_string(&rs_path) {
                violations.extend(check_rustdoc_facade_imports_with_regexes(
                    &rs_path,
                    &content,
                    &patterns.doc_re,
                    &patterns.forbidden_re,
                    None,
                ));
            }
        }
    }

    for base_dir in discover_facade_and_cli_dirs(workspace_root) {
        for sub in ["examples", "benches"] {
            let mut targets = Vec::new();
            collect_files_with_ext(&base_dir.join(sub), "rs", &mut targets);
            for target_path in targets {
                if let Ok(content) = fs::read_to_string(&target_path) {
                    violations.extend(check_example_facade_imports_with_regex(
                        &target_path,
                        &content,
                        &patterns.bypass_re,
                    ));
                }
            }
        }
    }

    violations
}

fn audit_active_markdown_contracts(
    workspace_root: &Path,
    active_md: &[PathBuf],
    model: &WorkspaceManifestModel,
    violations: &mut Vec<String>,
) {
    let trait_registry = super::trait_contracts::TraitContractRegistry::load(workspace_root);
    for md_path in active_md {
        let Ok(content) = fs::read_to_string(md_path) else {
            continue;
        };
        violations.extend(super::cargo_cli_checks::check_markdown_cargo_commands(
            md_path,
            workspace_root,
            &content,
            model,
        ));
        violations.extend(super::toml_dep_checks::check_markdown_toml_dependencies(
            md_path,
            workspace_root,
            &content,
            model,
        ));
        violations.extend(
            super::trait_contracts::check_markdown_trait_and_gui_contracts(
                md_path,
                &content,
                &trait_registry,
            ),
        );
    }
}

/// Audits Cargo CLI commands, TOML `[dependencies]` blocks, examples catalog parity,
/// paper/rustdoc gate instructions, trait/GUI onboarding contracts, and static doc gates.
pub fn audit_workspace_guides_and_manifests(workspace_root: &Path) -> Vec<String> {
    let mut violations = Vec::new();
    let model = match WorkspaceManifestModel::load(workspace_root) {
        Ok(m) => m,
        Err(err) => {
            violations.push(err);
            return violations;
        }
    };

    let active_md = super::cargo_cli_checks::collect_active_markdown_files(workspace_root);
    audit_active_markdown_contracts(workspace_root, &active_md, &model, &mut violations);

    if let Some(cli_pkg) = model.cli_examples_pkg() {
        let mut ex_files = Vec::new();
        collect_files_with_ext(
            &workspace_root.join(&cli_pkg.member_dir).join("examples"),
            "rs",
            &mut ex_files,
        );
        for ex_path in ex_files {
            if let Ok(content) = fs::read_to_string(&ex_path) {
                violations.extend(super::cargo_cli_checks::check_rustdoc_cargo_commands(
                    &ex_path, &content, &model,
                ));
            }
        }
    }

    violations.extend(super::catalog_and_guide_checks::audit_examples_catalog(
        workspace_root,
        &model,
    ));
    violations.extend(
        super::catalog_and_guide_checks::audit_paper_and_gate_instructions(
            workspace_root,
            &active_md,
        ),
    );
    violations.extend(super::static_gates::audit_static_doc_gates(
        workspace_root,
        &active_md,
        &model,
    ));
    violations
}

#[cfg(test)]
#[path = "facade_imports_tests.rs"]
mod tests;
