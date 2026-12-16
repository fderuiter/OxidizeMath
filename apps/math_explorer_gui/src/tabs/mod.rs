#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Thin tab aggregator collecting [`gui_framework::tabs::TabDescriptor`] registrations from all enabled
//! `gui_workbench_*` crates via [`inventory`].

pub use gui_framework::tabs::{sorted_tab_descriptors, traceability, ExplorerTab, TabDescriptor};

#[cfg(feature = "ai")]
pub use gui_workbench_ai::tabs::ai;
#[cfg(feature = "cs")]
pub use gui_workbench_ai::tabs::computer_science;

#[cfg(feature = "actuarial")]
pub use gui_workbench_applied::tabs::actuarial;
#[cfg(feature = "engineering")]
pub use gui_workbench_applied::tabs::battery_degradation;
#[cfg(feature = "medicine")]
pub use gui_workbench_applied::tabs::clinical_trials;
#[cfg(feature = "economics")]
pub use gui_workbench_applied::tabs::economics;
#[cfg(all(feature = "applied", feature = "analytics"))]
pub use gui_workbench_applied::tabs::favoritism;
#[cfg(feature = "applied")]
pub use gui_workbench_applied::tabs::game_theory;
#[cfg(feature = "or")]
pub use gui_workbench_applied::tabs::operations_research;
#[cfg(feature = "applied")]
pub use gui_workbench_applied::tabs::optimization;
#[cfg(all(feature = "applied", feature = "economics"))]
pub use gui_workbench_applied::tabs::paradox_lab;
#[cfg(feature = "applied")]
pub use gui_workbench_applied::tabs::probability_bayesian;

#[cfg(feature = "biology")]
pub use gui_workbench_biology::tabs::biochemical;
#[cfg(feature = "biology")]
pub use gui_workbench_biology::tabs::cannibalism;
#[cfg(feature = "epidemiology")]
pub use gui_workbench_biology::tabs::epidemiology;
#[cfg(feature = "biology")]
pub use gui_workbench_biology::tabs::morphogenesis;
#[cfg(feature = "biology")]
pub use gui_workbench_biology::tabs::neuroscience;

#[cfg(feature = "climate")]
pub use gui_workbench_climate::tabs::climate;
#[cfg(feature = "physics")]
pub use gui_workbench_physics::tabs::astrophysics;
#[cfg(feature = "physics")]
pub use gui_workbench_physics::tabs::chaos;
#[cfg(feature = "physics")]
pub use gui_workbench_physics::tabs::fluid_dynamics;
#[cfg(feature = "medical_physics")]
pub use gui_workbench_physics::tabs::medical;
#[cfg(feature = "medical_physics")]
pub use gui_workbench_physics::tabs::mri;
#[cfg(feature = "physics")]
pub use gui_workbench_physics::tabs::optics;
#[cfg(feature = "physics")]
pub use gui_workbench_physics::tabs::optics_waves;
#[cfg(feature = "quantum")]
pub use gui_workbench_physics::tabs::quantum;
#[cfg(all(feature = "physics", feature = "quantum"))]
pub use gui_workbench_physics::tabs::relativity;
#[cfg(any(feature = "physics", feature = "quantum"))]
pub use gui_workbench_physics::tabs::solid_state;

#[cfg(feature = "pure_math")]
pub use gui_workbench_pure_math::tabs::algorithmic_information;
#[cfg(feature = "pure_math")]
pub use gui_workbench_pure_math::tabs::analysis;
#[cfg(feature = "pure_math")]
pub use gui_workbench_pure_math::tabs::elliptic_curves;
#[cfg(feature = "finance")]
pub use gui_workbench_pure_math::tabs::financial_math;
#[cfg(feature = "pure_math")]
pub use gui_workbench_pure_math::tabs::geometry_topology;
#[cfg(feature = "pure_math")]
pub use gui_workbench_pure_math::tabs::graph_theory;
#[cfg(feature = "pure_math")]
pub use gui_workbench_pure_math::tabs::hyperbolic_geometry;
#[cfg(feature = "pure_math")]
pub use gui_workbench_pure_math::tabs::number_theory;
#[cfg(feature = "pure_math")]
pub use gui_workbench_pure_math::tabs::stochastic_processes;

/// Anchors all enabled workbench crates so linkers retain their `inventory::submit!` descriptors
/// and registers the embedded metadata providers.
pub fn link_workbenches() {
    #[cfg(not(target_arch = "wasm32"))]
    gui_framework::tabs::traceability::web_snapshot::register_embedded_manifest_json(
        crate::TRACEABILITY_MANIFEST_JSON,
    );
    gui_framework::framework::theory_links::register_paper_coverage_table(
        crate::paper_coverage_table::PAPER_COVERAGE_TABLE,
    );
    #[cfg(any(feature = "ai", feature = "cs"))]
    gui_workbench_ai::register_workbench();
    #[cfg(any(
        feature = "actuarial",
        feature = "analytics",
        feature = "applied",
        feature = "economics",
        feature = "engineering",
        feature = "medicine",
        feature = "or"
    ))]
    gui_workbench_applied::register_workbench();
    #[cfg(any(feature = "biology", feature = "epidemiology"))]
    gui_workbench_biology::register_workbench();
    #[cfg(feature = "climate")]
    gui_workbench_climate::register_workbench();
    #[cfg(any(feature = "physics", feature = "quantum", feature = "medical_physics"))]
    gui_workbench_physics::register_workbench();
    #[cfg(any(feature = "pure_math", feature = "finance"))]
    gui_workbench_pure_math::register_workbench();
}

/// Instantiates all enabled GUI tabs in deterministic `(order, id)` navigation order.
#[must_use]
pub fn instantiate_tabs() -> Vec<Box<dyn ExplorerTab>> {
    link_workbenches();
    gui_framework::tabs::instantiate_tabs()
}

/// Instantiates a single enabled GUI tab by its deterministic `(order, id)` index.
#[must_use]
pub fn instantiate_tab(index: usize) -> Option<Box<dyn ExplorerTab>> {
    link_workbenches();
    gui_framework::tabs::instantiate_tab(index)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod build_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod tests;
