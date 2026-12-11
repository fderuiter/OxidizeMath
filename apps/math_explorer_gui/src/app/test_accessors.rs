#![cfg_attr(any(), verified(opt_out = "tests"))]
//! Test-only [`MathExplorerApp`] accessors gated on the domain features that exercise them.

#[cfg(all(
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "engineering",
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
use super::bus::PanePipelineDag;
#[cfg(all(
    feature = "applied",
    feature = "biology",
    feature = "climate",
    feature = "engineering",
    feature = "epidemiology",
    feature = "physics",
    feature = "pure_math"
))]
use super::ComparisonSyncConfig;
use super::MathExplorerApp;
#[cfg(all(feature = "pure_math", feature = "ai", feature = "epidemiology"))]
use crate::command_palette::CommandPalette;

impl MathExplorerApp {
    #[cfg(all(feature = "pure_math", feature = "ai", feature = "epidemiology"))]
    pub(crate) fn command_palette_mut(&mut self) -> &mut CommandPalette {
        &mut self.chrome.command_palette
    }
    #[cfg(all(feature = "pure_math", feature = "ai", feature = "epidemiology"))]
    pub(crate) fn set_show_help_menu(&mut self, open: bool) {
        self.chrome.show_help_menu = open;
    }
    #[cfg(all(feature = "pure_math", feature = "ai", feature = "epidemiology"))]
    pub(crate) fn show_diagnostics_panel(&self) -> bool {
        self.diagnostics.show_diagnostics_panel
    }
    #[cfg(all(
        feature = "actuarial",
        feature = "ai",
        feature = "analytics",
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "cs",
        feature = "economics",
        feature = "engineering",
        feature = "epidemiology",
        feature = "finance",
        feature = "medicine",
        feature = "or",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn pane_tabs(&self) -> &[usize] {
        &self.layout.pane_tabs
    }
    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn quad_split_ratios(&self) -> (f32, f32) {
        self.layout.quad_split_ratios
    }
    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn set_quad_split_ratios(&mut self, ratios: (f32, f32)) {
        self.layout.quad_split_ratios = ratios;
    }
    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn compare_sync(&self) -> ComparisonSyncConfig {
        self.layout.compare_sync
    }
    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn set_compare_sync(&mut self, cfg: ComparisonSyncConfig) {
        self.layout.compare_sync = cfg;
    }
    #[cfg(all(
        feature = "applied",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    ))]
    pub(crate) fn pipeline_dag(&self) -> &PanePipelineDag {
        &self.buses.pipeline_dag
    }
    #[cfg(test)]
    pub(crate) fn url_sync_last_fragment_for_test(&self) -> Option<&str> {
        self.chrome.url_sync.last_synced_fragment()
    }
}
