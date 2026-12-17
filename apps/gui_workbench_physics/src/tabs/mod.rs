#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_physics`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "physics")]
/// `astrophysics` (a module).
pub mod astrophysics;
#[cfg(feature = "physics")]
/// `chaos` (a module).
pub mod chaos;
#[cfg(feature = "physics")]
/// `fluid_dynamics` (a module).
pub mod fluid_dynamics;
#[cfg(feature = "medical_physics")]
/// `medical` (a module).
pub mod medical;
#[cfg(feature = "medical_physics")]
/// `mri` (a module).
pub mod mri;
#[cfg(feature = "physics")]
/// `optics` (a module).
pub mod optics;
#[cfg(feature = "physics")]
pub mod optics_waves;
#[cfg(feature = "quantum")]
/// `quantum` (a module).
pub mod quantum;
#[cfg(all(feature = "physics", feature = "quantum"))]
pub mod relativity;
#[cfg(any(feature = "physics", feature = "quantum"))]
/// `solid_state` (a module).
pub mod solid_state;
