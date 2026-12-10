use super::*;

impl InteractiveTool for ModularInvariantsTool {
    fn name(&self) -> &'static str {
        "Modular Invariants & Traces"
    }

    fn domain(&self) -> &'static str {
        "elliptic_curves"
    }

    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        let panel_id = scoped_panel_id(ui, "modular_invariants_controls");
        PaneSidePanel::left(panel_id).show_inside(ui, |ui| {
            ui.heading(self.name());
            ui.separator();
            modular_invariants_ui::render_controls(self, ui);
        });
        egui::CentralPanel::default().show_inside(ui, |ui| {
            modular_invariants_ui::render_modular_atlas_split(self, ui);
            modular_invariants_ui::render_plot(self, ui);
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            challenge: Some(self),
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
