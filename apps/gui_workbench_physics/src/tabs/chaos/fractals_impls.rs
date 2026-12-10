use super::*;

impl crate::framework::ToolPersistence for FractalViewer {
    fn has_finite_parameters(&self) -> bool {
        self.build_state(false).validate_bounds().is_ok()
            && self
                .math_input
                .param_slice()
                .iter()
                .all(|v| v.is_finite() && (-1.0e4..=1.0e4).contains(v))
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&self.build_state(true))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&self.build_state(true)).ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        (self.apply_loaded_state(state)).map_err(crate::GuiError::from)
    }
}
