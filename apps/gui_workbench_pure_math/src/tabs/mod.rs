#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_pure_math`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "pure_math")]
pub mod algorithmic_information;
#[cfg(feature = "pure_math")]
pub mod analysis;
#[cfg(feature = "pure_math")]
pub mod elliptic_curves;
#[cfg(feature = "finance")]
pub mod financial_math;
#[cfg(feature = "pure_math")]
pub mod geometry_topology;
#[cfg(feature = "pure_math")]
pub mod graph_theory;
#[cfg(feature = "pure_math")]
pub mod hyperbolic_geometry;
#[cfg(feature = "pure_math")]
pub mod number_theory;
#[cfg(feature = "pure_math")]
pub mod stochastic_processes;
