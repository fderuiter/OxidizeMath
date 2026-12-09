#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_biology`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "biology")]
pub mod biochemical;
#[cfg(feature = "biology")]
pub mod cannibalism;
#[cfg(feature = "epidemiology")]
pub mod epidemiology;
#[cfg(feature = "biology")]
pub mod morphogenesis;
#[cfg(feature = "biology")]
pub mod neuroscience;
