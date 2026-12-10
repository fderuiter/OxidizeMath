#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_pure_math`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "pure_math")]
/// `algorithmic_information` (a module).
pub mod algorithmic_information;
#[cfg(feature = "pure_math")]
/// `analysis` (a module).
pub mod analysis;
#[cfg(feature = "pure_math")]
/// `elliptic_curves` (a module).
pub mod elliptic_curves;
#[cfg(feature = "finance")]
/// `financial_math` (a module).
pub mod financial_math;
#[cfg(feature = "pure_math")]
/// `geometry_topology` (a module).
pub mod geometry_topology;
#[cfg(feature = "pure_math")]
/// `graph_theory` (a module).
pub mod graph_theory;
#[cfg(feature = "pure_math")]
/// `hyperbolic_geometry` (a module).
pub mod hyperbolic_geometry;
#[cfg(feature = "pure_math")]
/// `number_theory` (a module).
pub mod number_theory;
#[cfg(feature = "pure_math")]
/// `stochastic_processes` (a module).
pub mod stochastic_processes;
