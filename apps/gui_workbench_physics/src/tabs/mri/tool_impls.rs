use super::*;

impl InteractiveTool for MriTool {
    fn name(&self) -> &'static str {
        "MRI Bloch Relaxation"
    }

    fn domain(&self) -> &'static str {
        "mri"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        self.show_ui_inside(ui);
    }

    fn theory(&self) -> &dyn TheoryDescribable {
        &self.theory
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            sonifier: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}
