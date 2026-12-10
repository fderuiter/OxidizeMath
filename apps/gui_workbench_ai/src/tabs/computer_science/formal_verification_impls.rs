use super::*;

impl InteractiveTool for FormalVerificationTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Formal Verification"
    }

    fn domain(&self) -> &'static str {
        "cs"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let palette = SemanticPalette::for_theme(ThemeMode::from_visuals(parent_ui.visuals()));
        let outcome = self.evaluate();
        egui::TopBottomPanel::top("cs_fv_controls").show_inside(parent_ui, |ui| {
            self.draw_top_strip(ui, &outcome.meta_badge);
        });
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            canvas::render_two_column_canvas(ui, &palette, &outcome);
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}
