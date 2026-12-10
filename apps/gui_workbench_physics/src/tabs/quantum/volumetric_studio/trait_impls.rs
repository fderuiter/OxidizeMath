use super::*;

impl InteractiveTool for VolumetricFieldStudioTool {
    fn name(&self) -> &'static str {
        "Volumetric Field Studio"
    }

    fn domain(&self) -> &'static str {
        "quantum"
    }

    fn theory(&self) -> &dyn TheoryDescribable {
        self
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        if self
            .webgpu_runner
            .enforce_navigator_gpu_fallback(&mut self.config)
        {
            self.refresh_zero_alloc();
        }
        self.poll_async_and_playback(ui.ctx());
        self.draw_side_panel(ui);
        self.draw_viewport(ui);
        if self.webgpu_runner.gpu_dispatcher.has_pending_readback() {
            ui.ctx().request_repaint();
        }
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
