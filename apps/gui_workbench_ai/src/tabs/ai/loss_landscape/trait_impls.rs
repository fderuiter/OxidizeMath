use super::*;

impl InteractiveTool for LossLandscapeTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Loss Landscape"
    }

    fn domain(&self) -> &'static str {
        "ai"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        if self.is_playing && self.has_finite_parameters() {
            self.step_simulation();
            parent_ui.ctx().request_repaint();
        }
        self.draw_controls(parent_ui);
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            if !self.has_finite_parameters() {
                return;
            }
            self.ensure_surface_cache();
            match self.view_mode {
                LandscapeViewMode::View3D => self.show_3d_arena(ui),
                LandscapeViewMode::Contour2D => self.show_2d_contours(ui),
            }
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            input: Some(self),
            persistence: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            any: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}
