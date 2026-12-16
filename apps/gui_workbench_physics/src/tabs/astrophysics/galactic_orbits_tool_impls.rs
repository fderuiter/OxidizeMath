use super::*;

impl InteractiveTool for GalacticOrbitSimulator {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Galactic Orbit Simulator"
    }
    fn domain(&self) -> &'static str {
        "astrophysics"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        if !self.has_finite_parameters() {
            FiniteStateGuard::clamp_parameters(self);
        }
        if self.cfg.is_playing {
            self.advance_burst();
            ui.ctx().request_repaint();
        }
        let panel_id = crate::framework::scoped_panel_id(ui, "galactic_orbits_controls");
        crate::framework::PaneSidePanel::left(panel_id).show_inside_with_collapsed(
            ui,
            self,
            |tool, ui| {
                let scroll_out = egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Playback & Invariants");
                    tool.render_transport_and_metrics(ui);
                    ui.separator();
                    if tool.render_controls(ui) {
                        tool.rebuild_system(8);
                    }
                });
                crate::accessibility::labeled_controls::register_scroll_area_a11y(
                    ui.ctx(),
                    scroll_out.id,
                    "Galactic orbit controls",
                    true,
                    false,
                );
            },
            |tool, ui| tool.run_orbit_transport(ui, false),
        );

        egui::CentralPanel::default().show_inside(ui, |ui| {
            ui.heading("Galactic Disk, Slingshot & Tidal Stream Orbits");
            ui.label("Zero-allocation leapfrog integration with SpatialBrushKit velocity slingshots, rosetta precession, and Doppler sonification.");
            self.render_orbit_plot(ui);
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            input: Some(self),
            persistence: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            sonifier: Some(self),
            any: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}
