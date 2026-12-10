#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_applied`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "actuarial")]
/// `actuarial` (a module).
pub mod actuarial;
#[cfg(feature = "engineering")]
/// `battery_degradation` (a module).
pub mod battery_degradation;
#[cfg(feature = "medicine")]
/// `clinical_trials` (a module).
pub mod clinical_trials;
#[cfg(feature = "economics")]
/// `economics` (a module).
pub mod economics;
#[cfg(all(feature = "applied", feature = "analytics"))]
/// `favoritism` (a module).
pub mod favoritism;
#[cfg(feature = "applied")]
/// `game_theory` (a module).
pub mod game_theory;
#[cfg(feature = "or")]
/// `operations_research` (a module).
pub mod operations_research;
#[cfg(feature = "applied")]
pub mod optimization;
#[cfg(all(feature = "applied", feature = "economics"))]
/// `paradox_lab` (a module).
pub mod paradox_lab;
#[cfg(feature = "applied")]
pub mod probability_bayesian;
