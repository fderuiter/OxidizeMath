use super::*;

impl InteractiveTool for WinRatioWorkbenchTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Win Ratio Workbench"
    }
    fn domain(&self) -> &'static str {
        "clinical_trials"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        let panel_id = crate::framework::scoped_panel_id(ui, "win_ratio_side_panel");
        crate::framework::PaneSidePanel::left(panel_id)
            .min_width(310.0)
            .show_inside(ui, |ui| self.render_side_controls(ui));
        egui::CentralPanel::default().show_inside(ui, |ui| self.render_central_plot(ui));
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}
