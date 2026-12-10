use super::{instantiate_tab, instantiate_tabs};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

#[test]
fn test_inventory_tabs_preserve_deterministic_slug_order() {
    let tabs = instantiate_tabs();
    assert!(!tabs.is_empty(), "Traceability tab is always enabled");
    let slugs: Vec<&str> = tabs.iter().map(|t| t.url_slug()).collect();
    let unique: HashSet<&str> = slugs.iter().copied().collect();
    assert_eq!(unique.len(), tabs.len(), "Tab slugs must be unique");

    let expected_slugs: Vec<&str> = super::sorted_tab_descriptors()
        .into_iter()
        .map(|d| d.id)
        .collect();
    assert_eq!(
        slugs, expected_slugs,
        "Instantiated tabs must follow deterministic (order, id) descriptor order"
    );

    for (idx, tab) in tabs.iter().enumerate() {
        let single = instantiate_tab(idx).expect("instantiate_tab must resolve valid index");
        assert_eq!(single.name(), tab.name());
        assert_eq!(single.url_slug(), tab.url_slug());
    }
    assert!(instantiate_tab(tabs.len()).is_none());

    #[cfg(all(
        feature = "pure_math",
        feature = "applied",
        feature = "ai",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics"
    ))]
    {
        assert_eq!(slugs.first().copied(), Some("quantum"));
        assert_eq!(slugs.last().copied(), Some("cs"));
    }
}

fn collect_static_mod_gates(mod_rs: &str) -> std::collections::BTreeMap<String, Option<String>> {
    let mut gates = std::collections::BTreeMap::new();
    let mut active_cfg = None;
    for line in mod_rs.lines() {
        let clean = line.split("//").next().unwrap_or("").trim();
        if clean.is_empty() {
            continue;
        }
        if let Some(cfg_expr) = clean
            .strip_prefix("#[cfg(")
            .and_then(|s| s.strip_suffix(")]"))
        {
            active_cfg = Some(cfg_expr.to_string());
        } else if let Some(name) = clean
            .strip_prefix("pub mod ")
            .and_then(|s| s.strip_suffix(';'))
        {
            gates.insert(name.trim().to_string(), active_cfg.take());
        } else if let Some(rest) = clean
            .strip_prefix("pub use ")
            .and_then(|s| s.strip_suffix(';'))
        {
            if let Some((_, item)) = rest.rsplit_once("::tabs::") {
                if item.starts_with('{') && item.contains("traceability") {
                    gates.insert("traceability".to_string(), active_cfg.take());
                } else if !item.starts_with('{') {
                    gates.insert(item.trim().to_string(), active_cfg.take());
                }
            }
        } else if !clean.starts_with("#[") {
            active_cfg = None;
        }
    }
    gates
}

fn collect_discovered_tab_modules(apps_dir: &Path) -> std::collections::BTreeSet<String> {
    let mut discovered = std::collections::BTreeSet::new();
    let mut tab_dirs = vec![apps_dir.join("gui_framework/src/tabs")];
    for entry in fs::read_dir(apps_dir).expect("read apps").flatten() {
        if entry
            .file_name()
            .to_string_lossy()
            .starts_with("gui_workbench_")
        {
            tab_dirs.push(entry.path().join("src/tabs"));
        }
    }
    for tabs_dir in tab_dirs {
        for entry in fs::read_dir(&tabs_dir).expect("read tabs dir").flatten() {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if matches!(name.as_str(), "mod.rs" | "tests.rs") {
                continue;
            }
            let (mod_name, target) = if path.is_dir() {
                (name, path.join("mod.rs"))
            } else if let Some(stem) = name.strip_suffix(".rs") {
                (stem.to_string(), path)
            } else {
                continue;
            };
            let Ok(src) = fs::read_to_string(&target) else {
                continue;
            };
            let has_tab_impl = src.lines().any(|l| {
                l.contains("impl ExplorerTab for ")
                    || l.contains("impl crate::tabs::ExplorerTab for ")
                    || l.contains("impl gui_framework::tabs::ExplorerTab for ")
            });
            if !has_tab_impl {
                continue;
            }
            assert!(
                src.contains("TabDescriptor"),
                "ExplorerTab module `{mod_name}` must submit a static TabDescriptor via inventory"
            );
            discovered.insert(mod_name);
        }
    }
    discovered
}

#[test]
fn test_static_tab_modules_match_filesystem_tabs_and_inventory_descriptors() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let apps_dir = manifest_dir.parent().expect("apps dir");
    let mod_rs =
        fs::read_to_string(manifest_dir.join("src/tabs/mod.rs")).expect("read tabs/mod.rs");
    let declared = collect_static_mod_gates(&mod_rs);
    let discovered = collect_discovered_tab_modules(apps_dir);
    let declared_names: std::collections::BTreeSet<String> = declared.keys().cloned().collect();
    assert!(
        !discovered.is_empty(),
        "Expected GUI tab modules across workbenches"
    );
    assert_eq!(
        declared_names, discovered,
        "Tab re-exports in src/tabs/mod.rs must match ExplorerTab modules"
    );
    assert_eq!(
        declared.get("traceability"),
        Some(&None),
        "traceability tab must remain unconditionally enabled"
    );
}

#[test]
fn test_decentralized_tab_metadata_resolves_without_central_tables() {
    for tab in instantiate_tabs() {
        let slug = tab.url_slug();
        assert_eq!(
            crate::tab_metadata::tab_name_by_slug(slug),
            Some(tab.name()),
            "TabDescriptor index must resolve display name for `{slug}`"
        );
        assert_eq!(
            crate::command_palette::format_domain_title(slug).as_ref(),
            tab.name(),
            "Command palette domain title must resolve `{slug}` via TabDescriptor"
        );
    }
}

fn assert_tokens_in_registry(
    owner: &str,
    tokens: &[&str],
    registry: &oxidize_traceability::traceability::MaturityRegistry,
) {
    for &tok in tokens {
        assert!(
            registry.modules.contains_key(tok) || registry.links.contains_key(tok),
            "Descriptor `{owner}` references unmapped traceability.toml module token `{tok}`"
        );
    }
}

pub(crate) fn assert_paper_tokens_resolve_tex(
    owner: &str,
    tokens: &[&str],
    registry: &oxidize_traceability::traceability::MaturityRegistry,
) {
    for &tok in tokens {
        let target = registry.links.get(tok).unwrap_or_else(|| {
            panic!(
                "Descriptor `{owner}` paper_token `{tok}` missing from traceability.toml [links]"
            )
        });
        assert!(
            !target.starts_with("spec:")
                && !target.starts_with("registry:")
                && target.ends_with(".tex"),
            "Descriptor `{owner}` paper_token `{tok}` must map to a `.tex` paper, got `{target}`"
        );
    }
}

fn assert_child_descriptor_refs(
    kind: &str,
    id: &str,
    domain: &str,
    tool_name: Option<&str>,
    tab_ids: &HashSet<&str>,
    tools_by_domain: &std::collections::HashMap<&str, Vec<&'static crate::framework::ToolMetadata>>,
) {
    assert!(
        tab_ids.contains(domain),
        "{kind} `{id}` references unknown or non-canonical tab slug `{domain}`"
    );
    if let Some(target_tool) = tool_name {
        let domain_tools = tools_by_domain
            .get(domain)
            .map_or(&[][..], std::vec::Vec::as_slice);
        assert!(
            domain_tools
                .iter()
                .any(|t| t.id == target_tool || t.display_name == target_tool),
            "{kind} `{id}` references unknown tool `{target_tool}` in tab `{domain}`"
        );
    }
}

fn collect_verified_tab_ids(
    registry: &oxidize_traceability::traceability::MaturityRegistry,
) -> HashSet<&'static str> {
    let descriptors = super::sorted_tab_descriptors();
    let mut tab_ids: HashSet<&'static str> = HashSet::with_capacity(descriptors.len());
    let mut aliases: HashSet<&'static str> = HashSet::new();
    for desc in &descriptors {
        assert!(!desc.display_name.trim().is_empty());
        assert!(
            tab_ids.insert(desc.id),
            "Duplicate TabDescriptor id `{}`",
            desc.id
        );
        assert_tokens_in_registry(desc.id, desc.module_tokens, registry);
        assert_paper_tokens_resolve_tex(desc.id, desc.paper_tokens, registry);
        for &alias in desc.legacy_aliases {
            assert!(
                aliases.insert(alias),
                "Duplicate legacy alias `{alias}` on tab `{}`",
                desc.id
            );
            assert_eq!(
                crate::tab_metadata::canonical_tab_slug(alias),
                Some(desc.id)
            );
        }
    }
    for alias in &aliases {
        assert!(
            !tab_ids.contains(alias),
            "Legacy alias `{alias}` collides with a canonical TabDescriptor id"
        );
    }
    tab_ids
}

fn assert_all_child_descriptors_valid(
    tab_ids: &HashSet<&str>,
    tools_by_domain: &std::collections::HashMap<&str, Vec<&'static crate::framework::ToolMetadata>>,
) {
    use crate::starter_gallery::{
        ChallengeMetadata, GoalChallengeMetadata, PresetStoryMetadata, StarterPresetMetadata,
    };
    let check = |kind, id, dom, tool| {
        assert_child_descriptor_refs(kind, id, dom, tool, tab_ids, tools_by_domain);
    };
    for p in inventory::iter::<StarterPresetMetadata> {
        check("StarterPresetMetadata", p.id, p.domain, p.tool_name);
    }
    for c in inventory::iter::<ChallengeMetadata> {
        check("ChallengeMetadata", c.id, c.domain, Some(c.tool_name));
    }
    for g in inventory::iter::<GoalChallengeMetadata> {
        check("GoalChallengeMetadata", g.id, g.domain, Some(g.tool_name));
    }
    for s in inventory::iter::<PresetStoryMetadata> {
        check("PresetStoryMetadata", s.id, s.domain, Some(s.tool_name));
    }
}

#[test]
fn test_inventory_referential_contract_and_traceability_tokens() {
    let registry = oxidize_traceability::traceability::MaturityRegistry::embedded();
    for key in registry.links.keys().chain(registry.modules.keys()) {
        assert!(
            !key.ends_with("_mod"),
            "traceability.toml must not contain duplicate `*_mod` key `{key}`"
        );
    }

    let tab_ids = collect_verified_tab_ids(&registry);
    let mut tools_by_domain: std::collections::HashMap<
        &str,
        Vec<&'static crate::framework::ToolMetadata>,
    > = std::collections::HashMap::new();
    let mut seen_tools: HashSet<(&str, &str)> = HashSet::new();
    for tool in inventory::iter::<crate::framework::ToolMetadata> {
        assert!(
            tab_ids.contains(tool.domain),
            "ToolMetadata `{}` references unknown or non-canonical tab `{}`",
            tool.id,
            tool.domain
        );
        assert!(
            seen_tools.insert((tool.domain, tool.id)),
            "Duplicate ToolMetadata `({}: {})`",
            tool.domain,
            tool.id
        );
        assert_tokens_in_registry(tool.id, tool.module_tokens, &registry);
        assert_paper_tokens_resolve_tex(tool.id, tool.paper_tokens, &registry);
        tools_by_domain.entry(tool.domain).or_default().push(tool);
    }
    assert_all_child_descriptors_valid(&tab_ids, &tools_by_domain);
}

#[test]
fn test_optimization_certified_tiers_and_neuroscience_portal_links() {
    assert_eq!(
        crate::starter_gallery::card_academic_domain("physics"),
        crate::app::AcademicDomain::Physics
    );
    #[cfg(feature = "applied")]
    {
        use crate::framework::maturity_badge::resolve_tool_maturity_tier as tier;
        use oxidizemath::scientific_metadata::theory::MaturityTier::Certified;
        for id in [
            "LpSimplexTool",
            "QpActiveSetTool",
            "ConstrainedContourTool",
            "ParetoWorkbenchTool",
        ] {
            assert_eq!(tier(id, "optimization", None), Certified, "{id}");
        }
    }
    #[cfg(feature = "biology")]
    {
        use crate::{app::AcademicDomain, framework::theory_links, starter_gallery, tab_metadata};
        let links =
            theory_links::resolve_portal_paper_links("NeuralNetworkVizTool", "neuroscience");
        assert!(
            links
                .iter()
                .any(|l| l.paper_name == "computational_biology.tex"),
            "{links:?}"
        );
        assert!(links.iter().all(|l| !l.paper_name.starts_with("spec:")));
        assert_eq!(
            tab_metadata::canonical_tab_slug("biology"),
            Some("morphogenesis")
        );
        assert_eq!(
            starter_gallery::card_academic_domain("biology"),
            AcademicDomain::Biology
        );
    }
}
