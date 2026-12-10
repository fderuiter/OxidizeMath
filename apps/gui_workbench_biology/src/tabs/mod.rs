#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_biology`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "biology")]
/// `biochemical` (a module).
pub mod biochemical;
#[cfg(feature = "biology")]
/// `cannibalism` (a module).
pub mod cannibalism;
#[cfg(feature = "epidemiology")]
/// `epidemiology` (a module).
pub mod epidemiology;
#[cfg(feature = "biology")]
/// `morphogenesis` (a module).
pub mod morphogenesis;
#[cfg(feature = "biology")]
/// `neuroscience` (a module).
pub mod neuroscience;
