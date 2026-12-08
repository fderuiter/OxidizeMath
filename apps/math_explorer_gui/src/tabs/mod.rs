#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

#[cfg(feature = "ai")]
pub mod ai;
#[cfg(feature = "pure_math")]
pub mod algorithmic_information;
#[cfg(feature = "pure_math")]
pub mod analysis;
#[cfg(feature = "physics")]
pub mod astrophysics;
#[cfg(feature = "engineering")]
pub mod battery_degradation;
#[cfg(feature = "biology")]
pub mod biochemical;
#[cfg(feature = "biology")]
pub mod cannibalism;
#[cfg(feature = "physics")]
pub mod chaos;
#[cfg(feature = "climate")]
pub mod climate;
#[cfg(feature = "medicine")]
pub mod clinical_trials;
#[cfg(feature = "pure_math")]
pub mod elliptic_curves;
#[cfg(feature = "epidemiology")]
pub mod epidemiology;
#[cfg(feature = "applied")]
pub mod favoritism;
#[cfg(feature = "finance")]
pub mod financial_math;
#[cfg(feature = "physics")]
pub mod fluid_dynamics;
#[cfg(feature = "applied")]
pub mod game_theory;
#[cfg(feature = "pure_math")]
pub mod geometry_topology;
#[cfg(feature = "pure_math")]
pub mod graph_theory;
#[cfg(feature = "pure_math")]
pub mod hyperbolic_geometry;
#[cfg(feature = "physics")]
pub mod medical;
#[cfg(feature = "biology")]
pub mod morphogenesis;
#[cfg(feature = "physics")]
pub mod mri;
#[cfg(feature = "biology")]
pub mod neuroscience;
#[cfg(feature = "pure_math")]
pub mod number_theory;
#[cfg(feature = "physics")]
pub mod optics;
#[cfg(feature = "physics")]
pub mod optics_waves;
#[cfg(feature = "applied")]
pub mod optimization;
#[cfg(feature = "applied")]
pub mod paradox_lab;
#[cfg(feature = "physics")]
pub mod quantum;
#[cfg(feature = "physics")]
pub mod relativity;
#[cfg(feature = "physics")]
pub mod solid_state;
#[cfg(feature = "pure_math")]
pub mod stochastic_processes;
pub mod traceability;

pub use math_explorer_gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, ExplorerTab, TabDescriptor,
};

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
