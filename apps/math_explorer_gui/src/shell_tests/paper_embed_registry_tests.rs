//! Validates that every published HTML paper in `docs/papers/*.html` references
//! a registered `TabDescriptor` slug and registered `ToolMetadata` identifier
//! from the live `inventory` registries.

use crate::framework::ToolMetadata;
use crate::tabs::TabDescriptor;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

fn extract_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let needle = format!("{attr}=\"");
    let start = tag.find(&needle)? + needle.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn validate_paper_figures(
    stem: &str,
    html: &str,
    tab_ids: &BTreeSet<&'static str>,
    tools_by_domain: &BTreeMap<&'static str, BTreeSet<&'static str>>,
) -> usize {
    let mut rest = html;
    let mut file_figures = 0usize;
    while let Some(idx) = rest.find("<figure ") {
        let after = &rest[idx..];
        let end = after.find('>').expect("unclosed <figure> tag");
        let tag = &after[..end];
        if tag.contains("class=\"sim-sandbox\"") {
            file_figures += 1;
            let tab = extract_attr(tag, "data-tab")
                .unwrap_or_else(|| panic!("missing data-tab in {stem}"));
            let tool = extract_attr(tag, "data-tool")
                .unwrap_or_else(|| panic!("missing data-tool in {stem}"));
            assert!(
                tab_ids.contains(tab),
                "paper '{stem}' embeds unregistered TabDescriptor slug '{tab}'"
            );
            assert_ne!(
                tab, "traceability",
                "paper '{stem}' should not fall back to generic traceability embed"
            );
            let domain_tools = tools_by_domain.get(tab).unwrap_or_else(|| {
                panic!("paper '{stem}' targets tab '{tab}' which has no registered ToolMetadata")
            });
            assert!(
                domain_tools.contains(tool),
                "paper '{stem}' embeds unregistered ToolMetadata id '{tool}' for tab '{tab}' (registered: {domain_tools:?})"
            );
        }
        rest = &after[end + 1..];
    }
    file_figures
}

#[test]
fn test_all_published_html_papers_embed_registered_tabs_and_tools() {
    let tab_ids: BTreeSet<&'static str> = inventory::iter::<TabDescriptor>
        .into_iter()
        .map(|desc| desc.id)
        .collect();
    let mut tools_by_domain: BTreeMap<&'static str, BTreeSet<&'static str>> = BTreeMap::new();
    for meta in inventory::iter::<ToolMetadata> {
        tools_by_domain
            .entry(meta.domain)
            .or_default()
            .insert(meta.id);
    }

    let docs_papers_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/papers");
    let mut html_files: Vec<_> = fs::read_dir(&docs_papers_dir)
        .expect("docs/papers directory must exist")
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "html"))
        .collect();
    html_files.sort();
    assert!(
        html_files.len() >= 34,
        "expected at least 34 published HTML papers, found {}",
        html_files.len()
    );

    let mut validated_figures = 0usize;
    for path in &html_files {
        let stem = path.file_stem().unwrap().to_string_lossy();
        let html = fs::read_to_string(path).expect("failed to read paper HTML");
        let file_figures = validate_paper_figures(&stem, &html, &tab_ids, &tools_by_domain);
        assert!(
            file_figures >= 1,
            "paper '{stem}' must contain at least one sim-sandbox figure"
        );
        validated_figures += file_figures;
    }
    assert!(validated_figures >= 34);
}
