use super::*;

impl crate::framework::ToolPersistence for WaveSimulatorTool {
    fn state_revision(&self) -> u64 {
        self.compute_state_revision()
    }

    fn has_finite_parameters(&self) -> bool {
        self.parameters_are_valid()
    }

    fn runtime_divergence_status(&self) -> Option<crate::framework::DiagnosticReport> {
        crate::async_sim::ui::worker_divergence_status(
            self.worker.state(),
            self.worker.diagnostic_report(),
        )
    }

    fn apply_runtime_recovery(&mut self, action: RecoveryAction) -> bool {
        self.handle_recovery_action(action, None);
        true
    }

    fn save_state(&self) -> Option<String> {
        self.serialize_state()
    }

    fn save_recovery_state(&self) -> Option<String> {
        self.serialize_state()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        (self.deserialize_state(state)).map_err(crate::GuiError::from)
    }

    fn try_load_recovery_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        crate::framework::ToolPersistence::state_bounds(self).validate_json(state)?;
        (self.deserialize_state(state)).map_err(crate::GuiError::from)
    }

    fn clamp_parameters(&mut self) -> bool {
        self.clamp_wave_parameters();
        true
    }
}
