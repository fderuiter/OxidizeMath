#![cfg_attr(any(), verified(opt_out = "tests"))]
//! Test-only [`MathExplorerApp`] accessors gated on the domain features that exercise them.

use super::dataflow_bus::PanePipelineDag;
use super::{ComparisonSyncConfig, MathExplorerApp};
use crate::command_palette::CommandPalette;

impl MathExplorerApp {
    pub(crate) fn command_palette_mut(&mut self) -> &mut CommandPalette {
        &mut self.chrome.command_palette
    }
    pub(crate) fn set_show_help_menu(&mut self, open: bool) {
        self.chrome.show_help_menu = open;
    }
    pub(crate) fn show_diagnostics_panel(&self) -> bool {
        self.diagnostics.show_diagnostics_panel
    }
    pub(crate) fn pane_tabs(&self) -> &[usize] {
        &self.layout.pane_tabs
    }
    pub(crate) fn quad_split_ratios(&self) -> (f32, f32) {
        self.layout.quad_split_ratios
    }
    pub(crate) fn set_quad_split_ratios(&mut self, ratios: (f32, f32)) {
        self.layout.quad_split_ratios = ratios;
    }
    pub(crate) fn compare_sync(&self) -> ComparisonSyncConfig {
        self.layout.compare_sync
    }
    pub(crate) fn set_compare_sync(&mut self, cfg: ComparisonSyncConfig) {
        self.layout.compare_sync = cfg;
    }
    pub(crate) fn pipeline_dag(&self) -> &PanePipelineDag {
        &self.buses.pipeline_dag
    }
}
