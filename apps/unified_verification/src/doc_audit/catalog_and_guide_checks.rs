use super::manifest_model::WorkspaceManifestModel;
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

fn collect_known_domain_features(
    model: &WorkspaceManifestModel,
    cli_pkg_name: &str,
) -> Vec<String> {
    let mut feats = BTreeSet::new();
    for pkg in model.domain_pkgs() {
        let feat = pkg
            .metadata
            .facade_module
            .clone()
            .unwrap_or_else(|| pkg.name.trim_start_matches("domain_").to_string());
        if !feat.is_empty() {
            feats.insert(feat);
        }
    }
    if let Some(cli) = model.packages_by_name.get(cli_pkg_name) {
        for feat in cli.features.keys() {
            if feat != "default" && !feat.is_empty() {
                feats.insert(feat.clone());
            }
        }
    }
    let mut sorted: Vec<String> = feats.into_iter().collect();
    sorted.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    sorted
}

fn extract_flag_feature(heading_line: &str) -> Option<String> {
    let idx = heading_line.find("--features")?;
    let rest = heading_line[idx + "--features".len()..].trim_start();
    let token: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    (!token.is_empty()).then_some(token.to_ascii_lowercase())
}

fn heading_to_domain_feature(heading_line: &str, known_features: &[String]) -> Option<String> {
    if let Some(flag_feat) = extract_flag_feature(heading_line)
        && known_features.iter().any(|f| f == &flag_feat)
    {
        return Some(flag_feat);
    }
    let lower = heading_line.to_ascii_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .collect();
    for feat in known_features {
        if words.contains(&feat.as_str()) {
            return Some(feat.clone());
        }
        if feat.contains('_') && lower.contains(&feat.replace('_', " ")) {
            return Some(feat.clone());
        }
    }
    None
}

/// Validates 1-to-1 parity across CLI `examples/*.rs`, `Cargo.toml` `[[example]]` entries,
/// and `examples/README.md` domain sections.
pub fn audit_examples_catalog(
    workspace_root: &Path,
    model: &WorkspaceManifestModel,
) -> Vec<String> {
    let mut violations = Vec::new();
    let Some(pkg) = model.cli_examples_pkg() else {
        return violations;
    };
    let examples_dir = workspace_root.join(&pkg.member_dir).join("examples");
    let readme_path = examples_dir.join("README.md");
    if !examples_dir.is_dir() {
        return violations;
    }

    check_disk_vs_manifest_examples(
        &examples_dir,
        &pkg.member_dir,
        &pkg.examples,
        &mut violations,
    );

    let Ok(readme_content) = fs::read_to_string(&readme_path) else {
        violations.push(format!(
            "{}: Missing examples catalog README.md",
            readme_path.display()
        ));
        return violations;
    };

    check_readme_vs_manifest_examples(
        &readme_path,
        &readme_content,
        model,
        &pkg.name,
        &pkg.examples,
        &mut violations,
    );
    violations
}

fn check_disk_vs_manifest_examples(
    examples_dir: &Path,
    member_dir: &str,
    manifest_examples: &BTreeMap<String, Vec<String>>,
    violations: &mut Vec<String>,
) {
    let mut disk_stems = BTreeSet::new();
    if let Ok(entries) = fs::read_dir(examples_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file()
                && path.extension().and_then(|s| s.to_str()) == Some("rs")
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            {
                disk_stems.insert(stem.to_string());
                if !manifest_examples.contains_key(stem) {
                    violations.push(format!(
                        "{}: Unregistered example `.rs` file missing `[[example]]` entry in `{member_dir}/Cargo.toml`",
                        path.display()
                    ));
                }
            }
        }
    }

    for (name, req_features) in manifest_examples {
        if !disk_stems.contains(name) {
            violations.push(format!(
                "{member_dir}/Cargo.toml: Registered `[[example]]` `{name}` has no `{name}.rs` in `{member_dir}/examples/`"
            ));
        }
        if req_features.is_empty() {
            violations.push(format!(
                "{member_dir}/Cargo.toml: `[[example]]` `{name}` omits `required-features` while `default = []`"
            ));
        }
    }
}

fn check_readme_vs_manifest_examples(
    readme_path: &Path,
    content: &str,
    model: &WorkspaceManifestModel,
    cli_pkg_name: &str,
    manifest_examples: &BTreeMap<String, Vec<String>>,
    violations: &mut Vec<String>,
) {
    let item_re = Regex::new(r"^-\s+`([a-zA-Z0-9_]+)`\s*:").expect("Valid regex");
    let known_features = collect_known_domain_features(model, cli_pkg_name);
    let mut current_domain: Option<(String, usize)> = None;
    let mut cataloged: BTreeMap<String, (String, usize)> = BTreeMap::new();

    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with("### ") {
            match heading_to_domain_feature(trimmed, &known_features) {
                Some(dom) => current_domain = Some((dom, idx + 1)),
                None => violations.push(format!(
                    "{}:{}: Unrecognized domain heading `{trimmed}` in examples catalog",
                    readme_path.display(),
                    idx + 1
                )),
            }
            continue;
        }
        let Some(caps) = item_re.captures(trimmed) else {
            continue;
        };
        let ex_name = caps.get(1).unwrap().as_str();
        let Some((section_dom, _)) = current_domain.as_ref() else {
            violations.push(format!(
                "{}:{}: Example `{ex_name}` appears outside any `### <Domain>` heading",
                readme_path.display(),
                idx + 1
            ));
            continue;
        };
        if cataloged
            .insert(ex_name.to_string(), (section_dom.clone(), idx + 1))
            .is_some()
        {
            violations.push(format!(
                "{}:{}: Duplicate example entry `{ex_name}` in catalog",
                readme_path.display(),
                idx + 1
            ));
        }
    }

    verify_catalog_completeness_and_domains(
        readme_path,
        model,
        cli_pkg_name,
        manifest_examples,
        &cataloged,
        violations,
    );
}

fn verify_catalog_completeness_and_domains(
    readme_path: &Path,
    model: &WorkspaceManifestModel,
    cli_pkg_name: &str,
    manifest_examples: &BTreeMap<String, Vec<String>>,
    cataloged: &BTreeMap<String, (String, usize)>,
    violations: &mut Vec<String>,
) {
    for (ex_name, (section_dom, line_num)) in cataloged {
        let Some(req_features) = manifest_examples.get(ex_name) else {
            violations.push(format!(
                "{}:{}: Catalog lists unregistered example `{ex_name}`",
                readme_path.display(),
                line_num
            ));
            continue;
        };
        if let Some(expected_dom) = model.primary_domain_feature(cli_pkg_name, req_features)
            && expected_dom != *section_dom
        {
            violations.push(format!(
                "{}:{}: Example `{ex_name}` requires `{expected_dom}` in Cargo.toml but is listed under `{section_dom}`",
                readme_path.display(),
                line_num
            ));
        }
    }

    for manifest_name in manifest_examples.keys() {
        if !cataloged.contains_key(manifest_name) {
            violations.push(format!(
                "{}: Missing registered example `{manifest_name}` from domain catalog",
                readme_path.display()
            ));
        }
    }
}

/// Rejects stale `Tectonic` paper instructions when `apps/xtask/src/papers.rs` uses TeXLive `pdflatex`/`bibtex`,
/// and checks `gates.rs` / `ci.yml` full-feature rustdoc gates.
pub fn audit_paper_and_gate_instructions(
    workspace_root: &Path,
    active_md_files: &[std::path::PathBuf],
) -> Vec<String> {
    let mut violations = Vec::new();
    let xtask_dir =
        oxidize_traceability::workspace::find_package_member_path_std(workspace_root, "xtask")
            .unwrap_or_else(|| "apps/xtask".to_string());
    let papers_rs = workspace_root.join(&xtask_dir).join("src/papers.rs");
    let uses_texlive = fs::read_to_string(&papers_rs)
        .map(|src| src.contains("\"pdflatex\"") && !src.contains("\"tectonic\""))
        .unwrap_or(true);

    if uses_texlive {
        let tectonic_re = Regex::new(r"(?i)\btectonic\b").expect("Valid regex");
        for md_path in active_md_files {
            if let Ok(content) = fs::read_to_string(md_path) {
                scan_forbidden_pattern(
                    md_path,
                    &content,
                    &tectonic_re,
                    "Stale `Tectonic` reference (paper compiler uses TeXLive `pdflatex` and `bibtex`)",
                    &mut violations,
                );
            }
        }
        if let Ok(entries) = fs::read_dir(workspace_root.join(&xtask_dir).join("src")) {
            let mut xtask_files: Vec<_> = entries.flatten().map(|e| e.path()).collect();
            xtask_files.sort();
            for xtask_rs in xtask_files {
                let is_test_mod = xtask_rs
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|stem| stem == "tests" || stem.ends_with("_tests"));
                if !is_test_mod
                    && xtask_rs.extension().and_then(|s| s.to_str()) == Some("rs")
                    && let Ok(content) = fs::read_to_string(&xtask_rs)
                {
                    let prod_content = content.split("#[cfg(test)]").next().unwrap_or(&content);
                    scan_forbidden_pattern(
                        &xtask_rs,
                        prod_content,
                        &tectonic_re,
                        "Stale `Tectonic` help text (paper compiler uses TeXLive `pdflatex` and `bibtex`)",
                        &mut violations,
                    );
                }
            }
        }
    }

    check_full_feature_rustdoc_gates(workspace_root, &mut violations);
    violations
}

fn scan_forbidden_pattern(
    path: &Path,
    content: &str,
    re: &Regex,
    reason: &str,
    violations: &mut Vec<String>,
) {
    for (idx, line) in content.lines().enumerate() {
        if re.is_match(line) {
            violations.push(format!("{}:{}: {reason}", path.display(), idx + 1));
        }
    }
}

fn check_full_feature_rustdoc_gates(workspace_root: &Path, violations: &mut Vec<String>) {
    let xtask_dir =
        oxidize_traceability::workspace::find_package_member_path_std(workspace_root, "xtask")
            .unwrap_or_else(|| "apps/xtask".to_string());
    let gates_rs = workspace_root.join(xtask_dir).join("src/gates.rs");
    if let Ok(src) = fs::read_to_string(&gates_rs)
        && src.contains("\"doc\"")
        && src.contains("\"--no-deps\"")
        && !src.contains("\"--all-features\"")
    {
        violations.push(format!(
            "{}: `check_cargo_docs` omits `\"--all-features\"`",
            gates_rs.display()
        ));
    }

    let workflows_dir = workspace_root.join(".github/workflows");
    if let Ok(entries) = fs::read_dir(&workflows_dir) {
        let mut paths: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("yml" | "yaml")))
            .collect();
        paths.sort();
        for wf_path in paths {
            if let Ok(ci_src) = fs::read_to_string(&wf_path) {
                for (idx, line) in ci_src.lines().enumerate() {
                    let trimmed = line.trim();
                    if trimmed.contains("cargo doc --workspace --no-deps")
                        && !trimmed.contains("--all-features")
                    {
                        violations.push(format!(
                            "{}:{}: CI `cargo doc --workspace --no-deps` omits `--all-features`",
                            wf_path.display(),
                            idx + 1
                        ));
                    }
                }
            }
        }
    }
}
