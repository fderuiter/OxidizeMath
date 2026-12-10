#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

pub mod clinical_io;
pub mod composite_win_ratio;
pub mod pharmacokinetics;
pub mod randomization;
pub mod randomization_schedule;
pub mod sample_size;
pub mod simpson_atlas;
pub mod simpson_paradox;
pub mod survival;
pub mod win_ratio;
pub mod win_ratio_io;
pub mod win_ratio_weibull;
pub mod win_ratio_workbench;

/// `ClinicalTrialsTab` (a struct).
pub struct ClinicalTrialsTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for ClinicalTrialsTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("clinical_trials"),
        }
    }
}

impl ExplorerTab for ClinicalTrialsTab {
    fn name(&self) -> &'static str {
        "Clinical Trials"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "clinical_trials");
    }

    fn state_revision(&self) -> u64 {
        self.framework.state_revision()
    }

    fn save_state(&self) -> Option<String> {
        self.framework.save_state()
    }

    fn load_state(&mut self, state: &str) {
        self.framework.load_state(state);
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
        id: "clinical_trials",
        display_name: "Clinical Trials",
        academic_domain: crate::app::AcademicDomain::AppliedMath,
        legacy_aliases: &[],
        module_tokens: &["clinical_trials"],
        paper_tokens: &[],
        order: 31,
        build: || Box::new(ClinicalTrialsTab::default()),
    }
}

// [cite:clinical_trials_statistics]
