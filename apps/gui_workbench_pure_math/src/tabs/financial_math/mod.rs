#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::tabs::{ExplorerTab, TabDescriptor};
use eframe::egui;

pub mod bankroll_ensemble;
pub mod bankroll_growth;
pub mod bet_size;
/// `correlated_risk` (a module).
pub mod correlated_risk;
#[cfg(feature = "finance")]
pub mod derivatives_surface;
#[cfg(feature = "analytics")]
pub mod market_devig;
#[cfg(feature = "analytics")]
pub mod market_execution;
pub mod markowitz;
pub mod monte_carlo_workbench;
pub mod parrondo;
/// `portfolio_workbench` (a module).
pub mod portfolio_workbench;
pub mod tail_risk;
#[cfg(test)]
pub(crate) mod tests;
#[cfg(feature = "finance")]
pub mod yield_microstructure;

/// `FinancialMathTab` (a struct).
pub struct FinancialMathTab {
    framework: crate::framework::SimulationFramework,
}

impl Default for FinancialMathTab {
    fn default() -> Self {
        Self {
            framework: crate::framework::SimulationFramework::new("financial_math"),
        }
    }
}

impl ExplorerTab for FinancialMathTab {
    fn name(&self) -> &'static str {
        "Financial Math"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.framework.show_inside(ui, "financial_math");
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
        id: "financial_math",
        display_name: "Financial Math",
        academic_domain: crate::app::AcademicDomain::PureMath,
        legacy_aliases: &[],
        module_tokens: &["finance", "quantitative_finance", "engine_diffeq"],
        paper_tokens: &[],
        order: 24,
        build: || Box::new(FinancialMathTab::default()),
    }
}

// [cite:quantitative_finance]
