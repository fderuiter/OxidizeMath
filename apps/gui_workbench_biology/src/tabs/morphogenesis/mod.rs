#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::async_sim::SimWorkerState;
use crate::framework::InteractiveToolExt;
use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;
use serde::{Deserialize, Serialize};

pub mod advection;
/// `atlas` (a module).
pub mod atlas;
mod atlas_bridge;
/// `brush` (a module).
pub mod brush;
pub mod counterfactual;
mod counterfactual_tool;
mod dataflow;
mod export;
pub mod gray_scott_atlas;
pub mod kinetics;
#[doc(hidden)]
pub mod legacy_runner;
pub mod lenia;
pub mod minimap;
pub mod phyllotaxis_lsystem;
/// `presets` (a module).
pub mod presets;
/// `runner` (a module).
pub mod runner;
mod runner_twin;
pub mod sculpt;
mod seeding;
mod starter_presets;
/// `tool` (a module).
pub mod tool;
/// `ui` (a module).
pub mod ui;

#[doc(hidden)]
pub use atlas::{
    classify_schnakenberg_regime, grid_u_variance, MorphogenesisCartographer, MorphogenesisRegime,
};
#[doc(hidden)]
pub use counterfactual::MorphogenesisHeatmapMode;
#[doc(hidden)]
pub use gray_scott_atlas::{
    classify_gray_scott_regime, GrayScottCartographer, GrayScottRegime, GRAY_SCOTT_ATLAS_AXIS_PAIRS,
};
pub use lenia::LeniaTool;
pub use phyllotaxis_lsystem::PhyllotaxisLSystemTool;
#[doc(hidden)]
pub use presets::MorphogenesisTheory;
pub use presets::SimpleRng;
#[doc(hidden)]
pub use runner::{MorphogenesisKineticsRunner, MorphogenesisRunner, MorphogenesisSharedParams};
pub use tool::{MorphogenesisTool, MorphogenesisToolState};

/// Legacy flat `MorphoState` schema saved by pre-framework `.mws` workspaces.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyMorphoState {
    /// Time step size `dt`.
    pub dt: f64,
    /// Optional worker execution state.
    #[serde(default)]
    pub state: Option<SimWorkerState>,
    /// Legacy boolean pause flag.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused: Option<bool>,
    /// Legacy starter gallery visibility flag (ignored on load; managed by framework).
    #[serde(default)]
    pub show_starter_gallery: bool,
    /// Deferred start flag keeping hidden tabs idle until first rendered frame.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pending_initial_start: bool,
}

/// Biology tab hosting [`MorphogenesisTool`] and [`lenia::LeniaTool`] inside [`crate::framework::SimulationFramework`].
pub struct MorphogenesisTab {
    /// Underlying simulation framework managing exports, presets, theory portal, and state guard.
    pub framework: crate::framework::SimulationFramework,
}

impl Default for MorphogenesisTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("morphogenesis"),
        }
    }
}

impl MorphogenesisTab {
    #[cfg(test)]
    pub(crate) fn create_runner(
        params: &std::sync::Arc<std::sync::RwLock<MorphogenesisSharedParams>>,
        width: usize,
        height: usize,
    ) -> MorphogenesisKineticsRunner {
        MorphogenesisTool::create_runner(params, width, height)
    }

    fn try_load_legacy_state(&mut self, state: &str) -> bool {
        let Ok(legacy) = serde_json::from_str::<LegacyMorphoState>(state) else {
            return false;
        };
        if self.framework.active_tool_id() != Some("MorphogenesisTool") {
            let _ = self.framework.select_tool_by_name("MorphogenesisTool");
        }
        let Some(tool) = self.framework.active_tool.as_mut() else {
            return true;
        };
        let Some(current_json) = tool.save_state() else {
            return true;
        };
        let Ok(mut current_state) = serde_json::from_str::<MorphogenesisToolState>(&current_json)
        else {
            return true;
        };
        current_state.dt = legacy.dt.clamp(1e-4, 0.1);
        current_state.state = legacy.state;
        current_state.paused = legacy.paused;
        current_state.pending_initial_start = legacy.pending_initial_start;
        if let Ok(updated_json) = serde_json::to_string(&current_state) {
            if tool.try_load_state(&updated_json).is_ok() {
                self.framework.show_starter_gallery = false;
                self.framework.sync_active_tool_saved_state();
                self.framework.cache_valid_snapshot();
            }
        }
        true
    }
}

impl ExplorerTab for MorphogenesisTab {
    fn name(&self) -> &'static str {
        "Morphogenesis"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "morphogenesis");
    }

    fn state_revision(&self) -> u64 {
        self.framework.state_revision()
    }

    fn save_state(&self) -> Option<String> {
        self.framework.save_state()
    }

    fn load_state(&mut self, state: &str) {
        if !self.try_load_legacy_state(state) {
            self.framework.load_state(state);
        }
    }

    fn select_tool_by_name(&mut self, name: &str) -> bool {
        self.framework.select_tool_by_name(name)
    }

    fn framework(&self) -> Option<&crate::framework::SimulationFramework> {
        Some(&self.framework)
    }

    fn framework_mut(&mut self) -> Option<&mut crate::framework::SimulationFramework> {
        Some(&mut self.framework)
    }
}

inventory::submit! {
    TabDescriptor {
        id: "morphogenesis",
        display_name: "Morphogenesis",
        academic_domain: crate::app::AcademicDomain::Biology,
        legacy_aliases: &["biology"],
        module_tokens: &["biology", "computational_biology"],
        paper_tokens: &[],
        order: 40,
        build: || Box::new(MorphogenesisTab::default()),
    }
}

#[cfg(test)]
mod advection_tests;
#[cfg(test)]
mod brush_tests;
#[cfg(test)]
mod counterfactual_tests;
#[cfg(test)]
mod tests;

// [cite:biology]
