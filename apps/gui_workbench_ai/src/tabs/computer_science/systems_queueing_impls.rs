use super::*;

impl InteractiveTool for SystemsQueueingTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Systems & Queueing"
    }

    fn domain(&self) -> &'static str {
        "cs"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let palette = SemanticPalette::for_theme(ThemeMode::from_visuals(parent_ui.visuals()));
        egui::TopBottomPanel::top("cs_systems_controls").show_inside(parent_ui, |ui| {
            self.draw_controls(ui);
        });
        let out = self.evaluate();
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            ui.colored_label(palette.info, egui::RichText::new(&out.headline).strong());
            egui::Grid::new("cs_systems_table")
                .striped(true)
                .show(ui, |ui| {
                    for (k, v) in &out.rows {
                        ui.strong(k);
                        ui.monospace(v);
                        ui.end_row();
                    }
                });
            ui.add_space(4.0_f32);
            Plot::new("cs_systems_plot")
                .legend(Legend::default())
                .show(ui, |plot_ui| {
                    plot_ui.line(
                        Line::new(out.curve_label, PlotPoints::new(out.curve_pts))
                            .width(2.0_f32)
                            .color(palette.series[4]),
                    );
                });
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
