#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Domain tab modules registered by `gui_workbench_ai`.

pub use gui_framework::tabs::{
    instantiate_tab, instantiate_tabs, sorted_tab_descriptors, traceability, ExplorerTab,
    TabDescriptor,
};

#[cfg(feature = "ai")]
/// `ai` (a module).
pub mod ai;
#[cfg(feature = "cs")]
/// `computer_science` (a module).
pub mod computer_science;
