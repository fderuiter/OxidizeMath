use super::*;

impl InteractiveTool for PotentialFlowTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Potential Flow"
    }

    fn domain(&self) -> &'static str {
        "fluid_dynamics"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        self.high_contrast = crate::app::ThemeMode::from_visuals(ui.visuals())
            == crate::app::ThemeMode::HighContrast;
        self.reconcile_arrows();
        self.ensure_contour_cache();
        if self.dye_playing && self.show_dye_streaks {
            let dt = ui
                .ctx()
                .input(|i| i.stable_dt.clamp(1.0 / 120.0, 0.05) as f64)
                * self.dye_speed;
            self.step_dye_tracers(dt);
            ui.ctx().request_repaint();
        }
        self.draw_sidebar_controls(ui);
        self.draw_wind_tunnel_canvas(ui);
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            input: Some(self),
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

impl crate::framework::ToolStepping for PotentialFlowTool {
    fn step_simulation(&mut self) {
        self.step_dye_tracers(0.03 * self.dye_speed);
    }
}
