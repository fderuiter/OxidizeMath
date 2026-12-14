//! Deterministic generator for the fenced Mermaid topology and crate catalog blocks
//! in `docs/architecture/system_overview.md`, driven by `workspace_manifest`.

use crate::gates::workspace_root;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::exit;
use workspace_manifest::{FacadeRole, WorkspaceCrate, load_workspace_crates, unquote_str_slice};

pub(crate) const TOPOLOGY_BEGIN: &str = "<!-- BEGIN GENERATED: crate-topology -->";
pub(crate) const TOPOLOGY_END: &str = "<!-- END GENERATED: crate-topology -->";
pub(crate) const CATALOG_BEGIN: &str = "<!-- BEGIN GENERATED: crate-catalog -->";
pub(crate) const CATALOG_END: &str = "<!-- END GENERATED: crate-catalog -->";

const OVERVIEW_REL_PATH: &str = "docs/architecture/system_overview.md";

const TIER_GROUPS: &[(&str, &str, &str)] = &[
    ("apps/", "Apps_and_Tooling", "apps/ & Developer Tooling"),
    (
        "crates/04_bindings/",
        "Tier_04_Bindings",
        "crates/04_bindings",
    ),
    (
        "crates/03_domains/",
        "Tier_03_Domains",
        "03_domains (Isolated Scientific Domains)",
    ),
    (
        "crates/02_engines/",
        "Tier_02_Engines",
        "02_engines (#![no_std] Solver Engines)",
    ),
    (
        "crates/01_pure/",
        "Tier_01_Pure",
        "01_pure (Core Infrastructure & Pure Mathematics)",
    ),
    (
        "crates/00_foundation/",
        "Tier_00_Foundation",
        "00_foundation (#![no_std] Primitives & Verification)",
    ),
];

fn mermaid_node_id(package_name: &str) -> String {
    format!("pkg_{}", package_name.replace('-', "_"))
}

fn mermaid_node_decl(package_name: &str) -> String {
    let id = mermaid_node_id(package_name);
    if package_name.contains('-') {
        format!("{id}[\"{package_name}\"]")
    } else {
        format!("{id}[{package_name}]")
    }
}

fn tier_sort_rank(dir: &str) -> usize {
    if dir.starts_with("crates/00_foundation/") {
        0
    } else if dir.starts_with("crates/01_pure/") {
        1
    } else if dir.starts_with("crates/02_engines/") {
        2
    } else if dir.starts_with("crates/03_domains/") {
        3
    } else if dir.starts_with("crates/04_bindings/") {
        4
    } else if dir.starts_with("apps/") {
        5
    } else {
        6
    }
}

fn is_tooling_edge_crate(pkg: &str) -> bool {
    matches!(
        pkg,
        "xtask"
            | "unified_verification"
            | "ci_verification"
            | "scientific_verification"
            | "markdown_tests"
    )
}

fn append_mermaid_subgraphs(crates: &[WorkspaceCrate], out: &mut String) {
    for &(prefix, subgraph_id, label) in TIER_GROUPS {
        let mut members: Vec<&WorkspaceCrate> = crates
            .iter()
            .filter(|c| c.dir.starts_with(prefix))
            .collect();
        if members.is_empty() {
            continue;
        }
        members.sort_by(|a, b| a.package_name.cmp(&b.package_name));
        out.push_str(&format!("    subgraph {subgraph_id}[\"{label}\"]\n"));
        for krate in members {
            out.push_str(&format!(
                "        {}\n",
                mermaid_node_decl(&krate.package_name)
            ));
        }
        out.push_str("    end\n\n");
    }
}

fn append_mermaid_edges(crates: &[WorkspaceCrate], out: &mut String) {
    let mut ordered: Vec<&WorkspaceCrate> = crates.iter().collect();
    ordered.sort_by(|a, b| {
        tier_sort_rank(&b.dir)
            .cmp(&tier_sort_rank(&a.dir))
            .then_with(|| a.package_name.cmp(&b.package_name))
    });
    for krate in ordered {
        let is_tooling = is_tooling_edge_crate(&krate.package_name);
        let mut deps: BTreeSet<&str> = krate.normal_deps.iter().map(String::as_str).collect();
        if is_tooling {
            deps.extend(krate.dev_deps.iter().map(String::as_str));
        }
        if deps.is_empty() {
            continue;
        }
        let arrow = if is_tooling { "-.->" } else { "-->" };
        let rhs: Vec<String> = deps.into_iter().map(mermaid_node_id).collect();
        out.push_str(&format!(
            "    {} {arrow} {}\n",
            mermaid_node_id(&krate.package_name),
            rhs.join(" & ")
        ));
    }
}

fn append_mermaid_styles(crates: &[WorkspaceCrate], out: &mut String) {
    let mut styled = Vec::new();
    for krate in crates {
        let style = if matches!(
            krate.metadata.facade_role,
            FacadeRole::Facade | FacadeRole::CompatFacade
        ) || matches!(
            krate.package_name.as_str(),
            "math_explorer_gui" | "oxidize_wasm"
        ) {
            Some("fill:#cde,stroke:#333")
        } else if krate.package_name == "verified_engine" {
            Some("fill:#fed,stroke:#333")
        } else if matches!(
            krate.package_name.as_str(),
            "unified_verification" | "ci_verification"
        ) {
            Some("fill:#eee,stroke:#333")
        } else {
            None
        };
        if let Some(s) = style {
            styled.push((krate.package_name.as_str(), s));
        }
    }
    styled.sort_by(|a, b| a.0.cmp(b.0));
    if !styled.is_empty() {
        out.push('\n');
        for (pkg, style) in styled {
            out.push_str(&format!("    style {} {style}\n", mermaid_node_id(pkg)));
        }
    }
}

/// Renders the deterministic Mermaid crate dependency topology fence from `crates`.
#[must_use]
pub(crate) fn render_topology_mermaid(crates: &[WorkspaceCrate]) -> String {
    let mut out = String::from("```mermaid\ngraph TD\n");
    append_mermaid_subgraphs(crates, &mut out);
    append_mermaid_edges(crates, &mut out);
    append_mermaid_styles(crates, &mut out);
    out.push_str("```");
    out
}

fn parse_manifest_description(manifest: &str) -> Option<String> {
    let mut in_package = false;
    for raw_line in manifest.lines() {
        let line = workspace_manifest::strip_toml_comment(raw_line).trim();
        if line.starts_with('[') && line.ends_with(']') {
            in_package = line == "[package]";
            continue;
        }
        if in_package
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == "description"
            && let Some(desc) = unquote_str_slice(v)
        {
            let clean = desc.trim();
            if !clean.is_empty() {
                return Some(clean.to_string());
            }
        }
    }
    None
}

fn extract_readme_summary(readme: &str) -> Option<String> {
    let mut in_fence = false;
    for raw_line in readme.lines() {
        let line = raw_line.trim();
        if line.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence
            || line.is_empty()
            || line.starts_with('#')
            || line.starts_with("![")
            || line.starts_with("[![")
            || line.starts_with('|')
            || line.starts_with('>')
            || line.starts_with('-')
        {
            continue;
        }
        let sentence = line
            .split(". ")
            .next()
            .unwrap_or(line)
            .trim_end_matches('.')
            .trim();
        if !sentence.is_empty() {
            return Some(sentence.to_string());
        }
    }
    None
}

fn fallback_role_description(krate: &WorkspaceCrate) -> String {
    match krate.metadata.facade_role {
        FacadeRole::Facade => "Primary library facade crate".to_string(),
        FacadeRole::CompatFacade => "Compatibility facade crate".to_string(),
        FacadeRole::Domain => "Scientific domain crate".to_string(),
        FacadeRole::Engine => "`#![no_std]` numerical solver engine".to_string(),
        FacadeRole::Foundation => "Foundational mathematical primitives".to_string(),
        FacadeRole::None => {
            if krate.dir.starts_with("apps/") {
                "Workspace application / developer tooling".to_string()
            } else {
                "Workspace infrastructure crate".to_string()
            }
        }
    }
}

fn strip_markdown_links(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open_bracket) = rest.find('[') {
        out.push_str(&rest[..open_bracket]);
        let after_bracket = &rest[open_bracket + 1..];
        if let Some(mid) = after_bracket.find("](")
            && let Some(close_paren) = after_bracket[mid + 2..].find(')')
        {
            out.push_str(&after_bracket[..mid]);
            rest = &after_bracket[mid + 2 + close_paren + 1..];
            continue;
        }
        out.push('[');
        rest = after_bracket;
    }
    out.push_str(rest);
    out
}

fn sanitize_table_cell(text: &str) -> String {
    strip_markdown_links(text)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "\\|")
}

fn resolve_crate_role(ws_root: &Path, krate: &WorkspaceCrate) -> String {
    let member_dir = ws_root.join(&krate.dir);
    let desc = fs::read_to_string(member_dir.join("Cargo.toml"))
        .ok()
        .and_then(|src| parse_manifest_description(&src))
        .or_else(|| {
            fs::read_to_string(member_dir.join("README.md"))
                .ok()
                .and_then(|src| extract_readme_summary(&src))
        })
        .unwrap_or_else(|| fallback_role_description(krate));
    sanitize_table_cell(&desc)
}

/// Renders the deterministic Markdown crate catalog table from `crates`.
#[must_use]
pub(crate) fn render_crate_catalog_table(ws_root: &Path, crates: &[WorkspaceCrate]) -> String {
    let mut ordered: Vec<&WorkspaceCrate> = crates.iter().collect();
    ordered.sort_by(|a, b| {
        tier_sort_rank(&a.dir)
            .cmp(&tier_sort_rank(&b.dir))
            .then_with(|| a.dir.cmp(&b.dir))
    });

    let mut out = String::from(
        "| Crate Directory | Primary Role | Documentation Reference |\n| :--- | :--- | :--- |\n",
    );
    for krate in ordered {
        let role = resolve_crate_role(ws_root, krate);
        let has_readme = ws_root.join(&krate.dir).join("README.md").is_file();
        let doc_target = if has_readme {
            "README.md"
        } else {
            "Cargo.toml"
        };
        out.push_str(&format!(
            "| `{}` | {} | [{}](../../{}/{}) |\n",
            krate.dir, role, krate.package_name, krate.dir, doc_target
        ));
    }
    out.trim_end_matches('\n').to_string()
}

fn replace_fenced_block(
    content: &str,
    begin_marker: &str,
    end_marker: &str,
    generated: &str,
) -> Result<String, String> {
    let begin_idx = content
        .find(begin_marker)
        .ok_or_else(|| format!("Missing marker `{begin_marker}`"))?;
    let after_begin = begin_idx + begin_marker.len();
    let end_rel = content[after_begin..]
        .find(end_marker)
        .ok_or_else(|| format!("Missing marker `{end_marker}`"))?;
    let end_idx = after_begin + end_rel;

    let mut out = String::with_capacity(content.len() + generated.len());
    out.push_str(&content[..after_begin]);
    out.push('\n');
    out.push_str(generated);
    out.push('\n');
    out.push_str(&content[end_idx..]);
    Ok(out)
}

/// Regenerates the fenced topology and catalog blocks in `content` using `ws_root`.
pub(crate) fn regenerate_overview_content(ws_root: &Path, content: &str) -> Result<String, String> {
    let crates = load_workspace_crates(ws_root);
    if crates.is_empty() {
        return Err(format!(
            "No workspace crates discovered in {}",
            ws_root.display()
        ));
    }
    let topology = render_topology_mermaid(&crates);
    let catalog = render_crate_catalog_table(ws_root, &crates);
    let with_topology = replace_fenced_block(content, TOPOLOGY_BEGIN, TOPOLOGY_END, &topology)?;
    replace_fenced_block(&with_topology, CATALOG_BEGIN, CATALOG_END, &catalog)
}

pub fn generate_overview(args: &[String]) {
    let check_only = args.iter().any(|a| a == "--check");
    let ws_root = workspace_root();
    let overview_path = ws_root.join(OVERVIEW_REL_PATH);
    let current = fs::read_to_string(&overview_path).unwrap_or_else(|err| {
        eprintln!("Failed to read {}: {err}", overview_path.display());
        exit(1);
    });
    let updated = regenerate_overview_content(&ws_root, &current).unwrap_or_else(|err| {
        eprintln!("Failed to regenerate {}: {err}", overview_path.display());
        exit(1);
    });

    if updated == current {
        println!("{OVERVIEW_REL_PATH} is up to date.");
        return;
    }
    if check_only {
        eprintln!(
            "{OVERVIEW_REL_PATH} is out of date; run `cargo run -p xtask -- generate-overview` to regenerate."
        );
        exit(1);
    }
    fs::write(&overview_path, updated).unwrap_or_else(|err| {
        eprintln!("Failed to write {}: {err}", overview_path.display());
        exit(1);
    });
    println!("Regenerated {OVERVIEW_REL_PATH}.");
}

#[cfg(test)]
#[path = "overview_tests.rs"]
mod tests;
