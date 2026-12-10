use super::*;

impl InteractiveTool for SirTool {
    fn theory(&self) -> &dyn TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "SIR Model"
    }
    fn domain(&self) -> &'static str {
        "epidemiology"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show_inside(ui, |ui| {
            self.sync_series_cache();
            ui.vertical(|ui| {
                ui.heading("Parameters");
                let sweeps_before =
                    crate::reflective_ui::slider::current_pass_active_sweep_count(ui.ctx());
                let changed = self.render_parameter_controls(ui);
                let sweep_active =
                    crate::reflective_ui::slider::current_pass_active_sweep_count(ui.ctx())
                        > sweeps_before;
                if changed {
                    self.record_history_and_recalculate(sweep_active);
                }
                metrics::render_epidemic_metrics(ui, self);
                self.render_sir_readouts_and_atlas(ui);
                self.render_counterfactual_bar(ui);
                ui.separator();
                let net_trace = crate::app::bus::read_epidemic_trace(ui.ctx());
                metrics::render_simulation_plot(ui, self, net_trace.as_deref());
                ui.add_space(6.0);
                self.render_snapshot_bar(ui);
                let defer_sensitivity =
                    crate::sensitivity::is_transient_parameter_gesture(ui.ctx(), sweep_active);
                self.evaluate_sensitivity(ui, defer_sensitivity);
            });
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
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
