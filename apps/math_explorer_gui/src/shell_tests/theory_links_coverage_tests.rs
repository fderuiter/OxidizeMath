#![cfg_attr(any(), verified(opt_out = "tests"))]

#[cfg(any(feature = "physics", feature = "pure_math"))]
use crate::framework::maturity_badge::resolve_tool_maturity_tier;
#[cfg(any(feature = "physics", feature = "pure_math"))]
use crate::framework::theory_links::resolve_portal_paper_links;
use oxidize_traceability::traceability::MaturityRegistry;
#[cfg(any(feature = "physics", feature = "pure_math"))]
use oxidizemath::scientific_metadata::theory::MaturityTier;

/// Documented `.tex` papers in `papers/` that are intentionally standalone non-tool documents:
/// - `essay.tex`: standalone satirical companion essay (`FavoritismTool` links `favorite_child.tex`).
/// - `lorahub.tex`: CLI/library-only `domain_ai::ai::lorahub` paper with no registered GUI tool.
#[cfg(all(
    feature = "actuarial",
    feature = "ai",
    feature = "applied",
    feature = "analytics",
    feature = "biology",
    feature = "climate",
    feature = "economics",
    feature = "engineering",
    feature = "epidemiology",
    feature = "finance",
    feature = "medicine",
    feature = "physics",
    feature = "pure_math"
))]
const STANDALONE_NON_TOOL_PAPERS: &[&str] = &["essay.tex", "lorahub.tex"];

#[test]
fn test_paper_token_validation_rejects_specs_registries_and_unknowns() {
    let mut registry = MaturityRegistry::embedded();
    registry.links.insert(
        "synthetic_registry_tok".to_string(),
        "registry:example".to_string(),
    );

    crate::tabs::tests::assert_paper_tokens_resolve_tex(
        "ValidOwner",
        &["chaos_theory", "advanced_linear_algebra"],
        &registry,
    );

    for bad_token in ["chaos", "synthetic_registry_tok", "unknown_nonexistent_tok"] {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::tabs::tests::assert_paper_tokens_resolve_tex(
                "InvalidOwner",
                &[bad_token],
                &registry,
            );
        }));
        assert!(
            outcome.is_err(),
            "assert_paper_tokens_resolve_tex must reject `{bad_token}`"
        );
    }
}

#[cfg(feature = "physics")]
#[test]
fn test_chaos_tools_resolve_chaos_theory_without_maturity_regression() {
    assert_eq!(
        crate::tab_metadata::tab_paper_tokens("chaos"),
        &["chaos_theory"]
    );
    for tool_id in [
        "AttractorPlotter",
        "BifurcationDiagram",
        "FractalViewer",
        "HamiltonianChaosLab",
    ] {
        let links = resolve_portal_paper_links(tool_id, "chaos");
        assert!(
            links.iter().any(|l| {
                l.paper_name == "chaos_theory.tex" && l.pdf_url.is_some() && l.tex_url.is_some()
            }),
            "chaos tool `{tool_id}` must resolve paired PDF+.tex links for chaos_theory.tex: {links:?}"
        );
        assert_eq!(
            resolve_tool_maturity_tier(tool_id, "chaos", None),
            MaturityTier::Validated,
            "chaos tool `{tool_id}` maturity tier must remain Validated"
        );
    }
}

#[cfg(feature = "pure_math")]
#[test]
fn test_chladni_resolves_advanced_linear_algebra_without_maturity_regression() {
    let links = resolve_portal_paper_links("ChladniWaveTankTool", "analysis");
    assert!(
        links.iter().any(|l| {
            l.paper_name == "advanced_linear_algebra.tex"
                && l.pdf_url.is_some()
                && l.tex_url.is_some()
        }),
        "ChladniWaveTankTool must resolve paired PDF+.tex links for advanced_linear_algebra.tex: {links:?}"
    );
    assert_eq!(
        resolve_tool_maturity_tier("ChladniWaveTankTool", "analysis", None),
        MaturityTier::Certified,
        "ChladniWaveTankTool maturity tier must remain Certified"
    );
}

#[cfg(all(
    feature = "ai",
    feature = "biology",
    feature = "climate",
    feature = "physics",
    feature = "pure_math"
))]
#[test]
fn test_all_eleven_audited_tabs_resolve_expected_papers() {
    let expected: &[(&str, &str, &str)] = &[
        (
            "AttentionMapsTool",
            "ai",
            "attention_is_all_you_need_rust.tex",
        ),
        (
            "ChladniWaveTankTool",
            "analysis",
            "advanced_linear_algebra.tex",
        ),
        (
            "GalacticOrbitSimulator",
            "astrophysics",
            "dwarf_galaxy_empirical_dependencies.tex",
        ),
        ("BifurcationDiagram", "chaos", "chaos_theory.tex"),
        ("CeraTool", "climate", "cera_framework.tex"),
        (
            "TurbulenceTool",
            "fluid_dynamics",
            "generative_turbulence.tex",
        ),
        (
            "KnotBraidStudio",
            "geometry_topology",
            "knot_braid_topology.tex",
        ),
        (
            "RadarGatingTool",
            "medical",
            "mmwave_radiotherapy_setup.tex",
        ),
        (
            "HodgkinHuxleyTool",
            "neuroscience",
            "computational_biology.tex",
        ),
        (
            "PartitionsWidget",
            "number_theory",
            "partitions_implementation.tex",
        ),
        (
            "OpticsWaveTool",
            "optics_waves",
            "geometric_optics_and_caustics.tex",
        ),
    ];
    for &(tool_id, domain, paper) in expected {
        let links = resolve_portal_paper_links(tool_id, domain);
        assert!(
            links
                .iter()
                .any(|l| l.paper_name == paper && l.pdf_url.is_some() && l.tex_url.is_some()),
            "Expected `{tool_id}` ({domain}) to resolve `{paper}`, got {links:?}"
        );
    }
}

#[cfg(all(
    feature = "actuarial",
    feature = "ai",
    feature = "applied",
    feature = "analytics",
    feature = "biology",
    feature = "climate",
    feature = "economics",
    feature = "engineering",
    feature = "epidemiology",
    feature = "finance",
    feature = "medicine",
    feature = "physics",
    feature = "pure_math"
))]
#[test]
fn test_all_manifest_tex_papers_are_reachable_or_allowlisted() {
    use crate::framework::ToolMetadata;
    use crate::tabs::traceability::embedded_traceability_report;
    use crate::tabs::TabDescriptor;
    use std::collections::BTreeSet;
    let report = embedded_traceability_report().expect("embedded traceability manifest must load");
    let all_tex: BTreeSet<String> = report
        .paper_coverage
        .keys()
        .filter(|k| k.ends_with(".tex"))
        .cloned()
        .collect();
    assert_eq!(all_tex.len(), 34, "Expected 34 .tex papers in manifest");

    let tab_ids: BTreeSet<&str> = inventory::iter::<TabDescriptor>
        .into_iter()
        .map(|d| d.id)
        .collect();
    let mut reachable: BTreeSet<String> = BTreeSet::new();
    for tool in inventory::iter::<ToolMetadata> {
        if !tab_ids.contains(tool.domain) {
            continue;
        }
        for link in resolve_portal_paper_links(tool.id, tool.domain) {
            reachable.insert(link.paper_name);
        }
    }

    let allowlist: BTreeSet<String> = STANDALONE_NON_TOOL_PAPERS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    for entry in &allowlist {
        assert!(
            all_tex.contains(entry),
            "Allowlisted `{entry}` missing from manifest"
        );
        assert!(
            !reachable.contains(entry),
            "Allowlisted `{entry}` is reachable; remove from allowlist"
        );
    }
    let unreachable: Vec<String> = all_tex.difference(&reachable).cloned().collect();
    let expected_unreachable: Vec<String> = allowlist.into_iter().collect();
    assert_eq!(
        unreachable, expected_unreachable,
        "Unreachable .tex papers must match STANDALONE_NON_TOOL_PAPERS"
    );
}

#[cfg(all(
    feature = "actuarial",
    feature = "ai",
    feature = "applied",
    feature = "analytics",
    feature = "biology",
    feature = "climate",
    feature = "economics",
    feature = "engineering",
    feature = "epidemiology",
    feature = "finance",
    feature = "medicine",
    feature = "physics",
    feature = "pure_math"
))]
#[test]
fn test_paper_backed_tabs_reject_silent_zero_paper_regressions() {
    use crate::framework::ToolMetadata;
    use crate::tabs::TabDescriptor;
    use std::collections::BTreeMap;
    let registry = MaturityRegistry::embedded();
    let mut tools_by_domain: BTreeMap<&str, Vec<&ToolMetadata>> = BTreeMap::new();
    for tool in inventory::iter::<ToolMetadata> {
        tools_by_domain.entry(tool.domain).or_default().push(tool);
    }

    for desc in inventory::iter::<TabDescriptor> {
        let has_tab_paper = !desc.paper_tokens.is_empty()
            || desc.module_tokens.iter().any(|tok| {
                registry
                    .links
                    .get(*tok)
                    .is_some_and(|p| p.ends_with(".tex"))
            });
        if !has_tab_paper {
            continue;
        }
        for tool in tools_by_domain.get(desc.id).into_iter().flatten() {
            let links = resolve_portal_paper_links(tool.id, desc.id);
            assert!(
                !links.is_empty(),
                "Paper-backed tab `{}` tool `{}` silently regressed to zero papers",
                desc.id,
                tool.id
            );
        }
    }

    for hetero_tab in [
        "ai",
        "analysis",
        "astrophysics",
        "climate",
        "fluid_dynamics",
        "geometry_topology",
        "medical",
        "number_theory",
    ] {
        let any_paper = tools_by_domain
            .get(hetero_tab)
            .into_iter()
            .flatten()
            .any(|tool| !resolve_portal_paper_links(tool.id, hetero_tab).is_empty());
        assert!(
            any_paper,
            "Heterogeneous paper-backed tab `{hetero_tab}` must resolve >= 1 tool paper"
        );
    }
}
