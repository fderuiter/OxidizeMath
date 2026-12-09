#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_physics`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "physics")]
pub mod astrophysics;
#[cfg(feature = "physics")]
pub mod chaos;
#[cfg(feature = "physics")]
pub mod fluid_dynamics;
#[cfg(feature = "physics")]
pub mod medical;
#[cfg(feature = "physics")]
pub mod mri;
#[cfg(feature = "physics")]
pub mod optics;
#[cfg(feature = "physics")]
pub mod optics_waves;
#[cfg(feature = "physics")]
pub mod quantum;
#[cfg(feature = "physics")]
pub mod relativity;
#[cfg(feature = "physics")]
pub mod solid_state;
