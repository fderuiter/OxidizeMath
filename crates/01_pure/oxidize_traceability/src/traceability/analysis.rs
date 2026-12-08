//! Registry parsing, citation resolution, and AST analysis helpers for [`super::TraceabilityEngine`].

#[cfg(feature = "ast-analysis")]
use super::TraceabilityReport;
#[cfg(feature = "ast-analysis")]
use std::collections::{HashMap, HashSet};

#[cfg(feature = "ast-analysis")]
pub(super) fn invalid_link_key(file: &str, cite: &str) -> String {
    format!("{file}::{cite}")
}

#[cfg(feature = "ast-analysis")]
pub(super) fn format_path_line(path: &str, line: usize) -> String {
    if line > 0 {
        format!("{path}:{line}")
    } else {
        path.to_string()
    }
}

pub(super) fn extract_citations_with_lines(content: &str) -> Vec<(String, usize)> {
    let mut cites = Vec::new();
    let mut search_idx = 0;
    while let Some(start) = content[search_idx..].find("[cite:") {
        let tag_start = search_idx + start;
        let real_start = tag_start + 6;
        if let Some(end) = content[real_start..].find(']') {
            let paper_name = content[real_start..real_start + end].to_string();
            if paper_name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == '-')
                && paper_name.chars().any(|c| c.is_ascii_alphanumeric())
            {
                let line = content[..tag_start].bytes().filter(|&b| b == b'\n').count() + 1;
                cites.push((paper_name, line));
            }
            search_idx = real_start + end + 1;
        } else {
            break;
        }
    }
    cites
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_double {
            escaped = true;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '#' && !in_double && !in_single {
            return &line[..idx];
        }
    }
    line
}

fn is_quoted_toml_string(val: &str) -> bool {
    let trimmed = val.trim();
    trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
}

fn trim_toml_key(raw_key: &str) -> &str {
    let trimmed = raw_key.trim();
    if is_quoted_toml_string(trimmed) {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    }
}

pub(super) fn is_module_in_registry_toml(registry_content: &str, module_name: &str) -> bool {
    let mut in_links = false;
    for raw_line in registry_content.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_links = line == "[links]";
            continue;
        }
        if in_links
            && let Some((raw_key, raw_val)) = line.split_once('=')
            && trim_toml_key(raw_key) == module_name
        {
            return is_quoted_toml_string(raw_val);
        }
    }
    false
}

#[cfg(feature = "ast-analysis")]
pub(super) fn apply_registry_table(
    value: &toml::Table,
    valid_papers: &HashSet<String>,
    registered_modules: &mut HashSet<String>,
    registry_links: &mut HashMap<String, String>,
    report: &mut TraceabilityReport,
) {
    let Some(links) = value.get("links").and_then(|v| v.as_table()) else {
        return;
    };
    for (module_name, paper_val) in links {
        registered_modules.insert(module_name.clone());
        let Some(paper_name) = paper_val.as_str() else {
            report
                .invalid_links
                .push((module_name.clone(), "INVALID_FORMAT".to_string()));
            continue;
        };
        let paper_str = paper_name.to_string();
        registry_links.insert(module_name.clone(), paper_str.clone());
        if valid_papers.contains(&paper_str)
            || paper_str.starts_with("spec:")
            || paper_str.starts_with("registry:")
        {
            report
                .paper_coverage
                .entry(paper_str)
                .or_default()
                .push(module_name.clone());
        } else {
            report.invalid_links.push((module_name.clone(), paper_str));
        }
    }
    apply_maturity_subtables(value, report);
}

#[cfg(feature = "ast-analysis")]
fn apply_maturity_subtables(value: &toml::Table, report: &mut TraceabilityReport) {
    use scientific_metadata::theory::MaturityTier;
    if let Some(crates_tbl) = value.get("crates").and_then(|v| v.as_table()) {
        for (crate_name, tier_val) in crates_tbl {
            match tier_val.as_str().and_then(MaturityTier::parse_label) {
                Some(tier) => {
                    report
                        .crate_maturity_tiers
                        .insert(crate_name.clone(), tier.as_str().to_string());
                }
                None => report.maturity_violations.push(format!(
                    "Invalid crate maturity tier for `{crate_name}` in `traceability.toml`"
                )),
            }
        }
    }
    if let Some(mods_tbl) = value.get("modules").and_then(|v| v.as_table()) {
        for (mod_name, tier_val) in mods_tbl {
            match tier_val.as_str().and_then(MaturityTier::parse_label) {
                Some(tier) => {
                    report
                        .module_maturity_tiers
                        .insert(mod_name.clone(), tier.as_str().to_string());
                }
                None => report.maturity_violations.push(format!(
                    "Invalid module maturity tier for `{mod_name}` in `traceability.toml`"
                )),
            }
        }
    }
}

#[cfg(feature = "ast-analysis")]
pub(super) fn populate_paper_semantic_status(
    valid_papers: &HashSet<String>,
    registry_links: &HashMap<String, String>,
    report: &mut TraceabilityReport,
) {
    for paper in valid_papers {
        let model_name = paper.strip_suffix(".tex").unwrap_or(paper);
        if report.semantic_integrity_status.contains_key(model_name) {
            continue;
        }
        let is_verified = registry_links.iter().any(|(module, target_paper)| {
            let target_clean = target_paper.strip_suffix(".tex").unwrap_or(target_paper);
            (target_paper == paper || target_clean == model_name)
                && matches!(
                    report.semantic_integrity_status.get(module),
                    Some(status) if status == "Verified"
                )
        });
        let status = if is_verified {
            "Verified"
        } else {
            "Unverified"
        };
        report
            .semantic_integrity_status
            .insert(model_name.to_string(), status.to_string());
    }
}

#[cfg(feature = "ast-analysis")]
pub(super) fn finalize_report_orphans(report: &mut TraceabilityReport) {
    for (name, linked_code) in &mut report.paper_coverage {
        linked_code.sort();
        linked_code.dedup();
        if linked_code.is_empty() {
            report.orphaned_papers.push(name.clone());
        }
    }
    for list in [
        &mut report.orphaned_papers,
        &mut report.unlinked_code,
        &mut report.unverified_modules,
        &mut report.invalid_tiers,
        &mut report.vacuous_bypasses,
        &mut report.deterministic_contract_modules,
        &mut report.zero_alloc_modules,
        &mut report.maturity_violations,
    ] {
        list.sort();
        list.dedup();
    }
    report.unlinked_module_details.sort();
    report.unlinked_module_details.dedup();
    report.invalid_links.sort();
    report.invalid_links.dedup();
}

#[cfg(feature = "ast-analysis")]
pub(super) fn collect_valid_citations(
    file: &str,
    citations: Vec<(String, usize)>,
    registered_modules: &HashSet<String>,
    report: &mut TraceabilityReport,
) -> Vec<String> {
    let mut unused = String::new();
    fix_and_collect_citations(
        file,
        &mut unused,
        citations,
        registered_modules,
        &HashMap::new(),
        report,
        false,
    )
    .1
}

#[cfg(feature = "ast-analysis")]
pub(super) fn fix_and_collect_citations(
    file: &str,
    content: &mut String,
    citations: Vec<(String, usize)>,
    registered_modules: &HashSet<String>,
    registry_links: &HashMap<String, String>,
    report: &mut TraceabilityReport,
    auto_fix: bool,
) -> (bool, Vec<String>) {
    let mut file_modified = false;
    let mut final_citations = Vec::new();

    for (cite, line) in citations {
        if registered_modules.contains(&cite) {
            final_citations.push(cite);
            continue;
        }
        if let Some(key) = auto_fix
            .then(|| find_best_autofix_key(file, &cite, registry_links))
            .flatten()
        {
            let old_tag = format!("[cite:{cite}]");
            let new_tag = format!("[cite:{key}]");
            *content = content.replace(&old_tag, &new_tag);
            file_modified = true;
            final_citations.push(key);
        } else {
            if line > 0 {
                report
                    .invalid_link_lines
                    .entry(invalid_link_key(file, &cite))
                    .or_insert(line);
            }
            report.invalid_links.push((file.to_string(), cite));
        }
    }

    (file_modified, final_citations)
}

#[cfg(feature = "ast-analysis")]
fn find_best_autofix_key(
    file: &str,
    cite: &str,
    registry_links: &HashMap<String, String>,
) -> Option<String> {
    let mut sorted_registry: Vec<_> = registry_links.iter().collect();
    sorted_registry.sort_by_key(|(k, _)| *k);

    let mut best_key = None;
    for (key, val) in sorted_registry {
        let base_val = val.replace(".tex", "").replace("spec:", "");
        if base_val == cite || val == cite {
            best_key = Some(key.clone());
            if file.contains(key) {
                break;
            }
        }
    }
    best_key
}

#[cfg(feature = "ast-analysis")]
pub(super) fn analyze_file_summary(
    file: &str,
    summary: &super::FileAstSummary,
    is_module: bool,
    final_citations: &[String],
    registered_modules: &HashSet<String>,
    inherited_opt_out: Option<&str>,
    report: &mut TraceabilityReport,
) {
    if !summary.parsed_ok {
        return;
    }
    report.total_funcs += summary.total_funcs;
    report.total_asserts += summary.total_asserts;
    report.verified_funcs += summary.verified_funcs;
    report.verified_asserts += summary.verified_asserts;
    if summary.verified_funcs > 0 {
        report.file_verified_counts.insert(
            file.to_string(),
            [summary.verified_asserts, summary.verified_funcs],
        );
    }
    for (tier, &count) in &summary.tier_counts {
        *report.tier_counts.entry(tier.clone()).or_insert(0) += count;
    }
    for fb in &summary.formal_proof_bindings {
        if !fb.proof.is_empty() {
            let entry = report
                .lean4_proof_bindings
                .entry(fb.proof.clone())
                .or_default();
            if !entry.rust_modules.contains(&fb.module) {
                entry.rust_modules.push(fb.module.clone());
                entry.rust_modules.sort();
            }
            for thm in &fb.theorems {
                if !entry.theorems.contains(thm) {
                    entry.theorems.push(thm.clone());
                }
            }
            entry.theorems.sort();
        }
    }
    report
        .deterministic_contract_modules
        .extend(summary.non_vacuous_deterministic_modules.iter().cloned());
    if summary.has_zero_alloc_proof {
        for m in final_citations.iter().chain(&summary.verified_modules) {
            if registered_modules.contains(m) {
                report.zero_alloc_modules.push(m.clone());
            }
        }
    }
    record_summary_semantic_status(summary, final_citations, report);
    record_summary_violations(
        file,
        is_module,
        summary,
        final_citations,
        registered_modules,
        inherited_opt_out.is_some(),
        report,
    );
}

#[cfg(feature = "ast-analysis")]
fn record_summary_semantic_status(
    summary: &super::FileAstSummary,
    final_citations: &[String],
    report: &mut TraceabilityReport,
) {
    let mut all_citations = final_citations.to_vec();
    all_citations.extend(summary.verified_modules.iter().cloned());
    all_citations.sort();
    all_citations.dedup();
    let has_verified_fn = summary.semantic_integrity_funcs > 0 || summary.verified_funcs > 0;
    for cite in all_citations {
        if has_verified_fn {
            report
                .semantic_integrity_status
                .insert(cite, "Verified".to_string());
        } else {
            report
                .semantic_integrity_status
                .entry(cite)
                .or_insert_with(|| "Unverified".to_string());
        }
    }
}

#[cfg(feature = "ast-analysis")]
fn record_unverified_module_violation(
    file: &str,
    summary: &super::FileAstSummary,
    final_citations: &[String],
    has_inherited_opt_out: bool,
    report: &mut TraceabilityReport,
) {
    let is_dedicated_test = crate::ast_visitor::is_dedicated_test_path(std::path::Path::new(file));
    let effective_opted_out = summary.opted_out || (!is_dedicated_test && has_inherited_opt_out);
    let opted_out_funcs = if !is_dedicated_test && has_inherited_opt_out {
        summary.opted_out_funcs + summary.unscoped_unverified_funcs
    } else {
        summary.opted_out_funcs
    };
    let unopted_funcs = summary.total_funcs.saturating_sub(opted_out_funcs);
    if is_dedicated_test
        || unopted_funcs == 0
        || summary.verified_funcs > 0
        || !summary.verified_modules.is_empty()
        || !final_citations.is_empty()
        || effective_opted_out
    {
        return;
    }
    report.unverified_modules.push(file.to_string());
    if let Some((fn_name, line)) = &summary.first_unverified_fn {
        report
            .unverified_module_spans
            .insert(file.to_string(), (fn_name.clone(), *line));
    }
}

#[cfg(feature = "ast-analysis")]
fn record_summary_violations(
    file: &str,
    is_module: bool,
    summary: &super::FileAstSummary,
    final_citations: &[String],
    registered_modules: &HashSet<String>,
    has_inherited_opt_out: bool,
    report: &mut TraceabilityReport,
) {
    if summary.has_vacuous_bypass && file.contains("domain_ai") {
        report.vacuous_bypasses.push(file.to_string());
        if let Some(line) = summary.vacuous_bypass_line.filter(|&l| l > 0) {
            report.vacuous_bypass_spans.insert(file.to_string(), line);
        }
    }
    let tiers = &report.module_maturity_tiers;
    for (module, tier) in &summary.module_tiers {
        let cert = tiers.get(module).is_some_and(|m| m == "Certified");
        if (file.contains("pure_math") || cert) && tier != "Deterministic" {
            let loc =
                format_path_line(file, summary.module_spans.get(module).copied().unwrap_or(0));
            report
                .invalid_tiers
                .push(format!("{module} at {loc} used tier {tier}"));
            if cert {
                report.maturity_violations.push(format!(
                    "Certified module `{module}` at {loc} must use deterministic `theory_verification!`"
                ));
            }
        }
    }
    for (module, line) in &summary.vacuous_deterministic_modules {
        if tiers.get(module).is_some_and(|m| m == "Certified") {
            let loc = format_path_line(file, *line);
            report.maturity_violations.push(format!(
                "Certified module `{module}` at {loc} has vacuous `theory_verification!` (`test = {{}}`)"
            ));
        }
    }
    if is_module {
        for module in &summary.verified_modules {
            if !registered_modules.contains(module) {
                let line = summary.module_spans.get(module).copied().unwrap_or(0);
                report.unlinked_code.push(file.to_string());
                report
                    .unlinked_module_details
                    .push((file.to_string(), module.clone(), line));
            }
        }
    }
    record_unverified_module_violation(
        file,
        summary,
        final_citations,
        has_inherited_opt_out,
        report,
    );
}
