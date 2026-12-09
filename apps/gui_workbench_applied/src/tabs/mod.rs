#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_applied`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "actuarial")]
pub mod actuarial;
#[cfg(feature = "engineering")]
pub mod battery_degradation;
#[cfg(feature = "medicine")]
pub mod clinical_trials;
#[cfg(feature = "economics")]
pub mod economics;
#[cfg(all(feature = "applied", feature = "analytics"))]
pub mod favoritism;
#[cfg(feature = "applied")]
pub mod game_theory;
#[cfg(feature = "or")]
pub mod operations_research;
#[cfg(feature = "applied")]
pub mod optimization;
#[cfg(all(feature = "applied", feature = "economics"))]
pub mod paradox_lab;
#[cfg(feature = "applied")]
pub mod probability_bayesian;
