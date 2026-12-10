use super::*;

impl InteractiveTool for RandomizationTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Randomization"
    }

    fn domain(&self) -> &'static str {
        "clinical_trials"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        self.io_state.poll_save("allocation schedule");
        let panel_id = crate::framework::scoped_panel_id(ui, "randomization_side_panel");
        crate::framework::PaneSidePanel::left(panel_id)
            .min_width(300.0)
            .show_inside(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.render_controls_panel(ui));
            });
        egui::CentralPanel::default().show_inside(ui, |ui| self.render_central_panel(ui));
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}
