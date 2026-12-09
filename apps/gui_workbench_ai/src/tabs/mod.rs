#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_ai`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "ai")]
pub mod ai;
#[cfg(feature = "cs")]
pub mod computer_science;
