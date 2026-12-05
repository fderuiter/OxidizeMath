//! Decentralized [`crate::tabs::TabDescriptor`] lookup index and legacy fallback metadata
//! for [`crate::tabs::ExplorerTab`] and [`crate::command_palette::format_domain_title`].

use std::collections::BTreeMap;
use std::sync::OnceLock;

struct TabMetadataIndex {
    name_by_slug: BTreeMap<&'static str, &'static str>,
    slug_by_name: BTreeMap<&'static str, &'static str>,
}

fn tab_metadata_index() -> &'static TabMetadataIndex {
    static INDEX: OnceLock<TabMetadataIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut name_by_slug = BTreeMap::new();
        let mut slug_by_name = BTreeMap::new();
        for descriptor in crate::tabs::sorted_tab_descriptors() {
            let tab = (descriptor.build)();
            let name = tab.name();
            name_by_slug.insert(descriptor.id, name);
            slug_by_name.insert(name, descriptor.id);
        }
        TabMetadataIndex {
            name_by_slug,
            slug_by_name,
        }
    })
}

/// Resolves the user-facing [`crate::tabs::ExplorerTab::name`] for a registered [`crate::tabs::TabDescriptor`] slug.
pub(crate) fn tab_name_by_slug(slug: &str) -> Option<&'static str> {
    tab_metadata_index().name_by_slug.get(slug).copied()
}

/// Fallback academic domain grouping for legacy tabs that do not override [`crate::tabs::ExplorerTab::academic_domain`].
pub(crate) fn default_academic_domain(tab_name: &str) -> &'static str {
    match tab_name {
        "Algorithmic Information"
        | "Analysis & Calculus"
        | "Elliptic Curves"
        | "Financial Math"
        | "Geometry & Topology"
        | "Graph Theory"
        | "Hyperbolic Geometry"
        | "Number Theory"
        | "Stochastic Processes" => "Pure Math",

        "Astrophysics"
        | "Chaos Theory"
        | "Fluid Dynamics"
        | "General Relativity"
        | "Medical Physics"
        | "MRI Physics"
        | "Optics & Caustics"
        | "Optics & Waves"
        | "Quantum Mechanics"
        | "Solid State Physics" => "Physics",

        "Battery Degradation"
        | "Clinical Trials"
        | "Favoritism"
        | "Game Theory"
        | "Paradox Lab"
        | "Population Structure"
        | "Traceability Portal" => "Applied Math",

        "Biochemical Dynamics" | "Morphogenesis" | "Neuroscience" | "Epidemiology" => "Biology",
        "Climate" => "Climate",
        "Artificial Intelligence" => "AI",
        _ => "Applied Math",
    }
}

/// Fallback URL slug lookup for tabs that do not override [`crate::tabs::ExplorerTab::url_slug`].
pub(crate) fn default_url_slug(tab_name: &str) -> &'static str {
    match tab_name {
        "Artificial Intelligence" => "ai",
        "Algorithmic Information" => "algorithmic_information",
        "Analysis & Calculus" => "analysis",
        "Astrophysics" => "astrophysics",
        "Battery Degradation" => "battery_degradation",
        "Biochemical Dynamics" => "biochemical",
        "Chaos Theory" => "chaos",
        "Climate" => "climate",
        "Clinical Trials" => "clinical_trials",
        "Elliptic Curves" => "elliptic_curves",
        "Epidemiology" => "epidemiology",
        "Favoritism" => "favoritism",
        "Financial Math" => "financial_math",
        "Fluid Dynamics" => "fluid_dynamics",
        "Game Theory" => "game_theory",
        "General Relativity" => "relativity",
        "Geometry & Topology" => "geometry_topology",
        "Graph Theory" => "graph_theory",
        "Hyperbolic Geometry" => "hyperbolic_geometry",
        "Medical Physics" => "medical",
        "Morphogenesis" => "morphogenesis",
        "MRI Physics" => "mri",
        "Neuroscience" => "neuroscience",
        "Number Theory" => "number_theory",
        "Optics & Caustics" => "optics",
        "Optics & Waves" => "optics_waves",
        "Paradox Lab" => "paradox_lab",
        "Population Structure" => "cannibalism",
        "Quantum Mechanics" => "quantum",
        "Solid State Physics" => "solid_state",
        "Stochastic Processes" => "stochastic_processes",
        "Traceability Portal" => "traceability",
        other => tab_metadata_index()
            .slug_by_name
            .get(other)
            .copied()
            .unwrap_or("simulation"),
    }
}
