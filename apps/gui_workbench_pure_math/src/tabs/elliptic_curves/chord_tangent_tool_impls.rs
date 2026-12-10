use super::*;

impl crate::framework::ToolPersistence for WeierstrassPlaygroundTool {
    fn state_revision(&self) -> u64 {
        self.revision
    }

    fn has_finite_parameters(&self) -> bool {
        self.state.real_a.is_finite()
            && self.state.real_b.is_finite()
            && self.state.real_px.is_finite()
            && self.state.real_qx.is_finite()
    }

    fn state_bounds(&self) -> ToolStateBounds {
        PLAYGROUND_STATE_BOUNDS
    }

    fn save_state(&self) -> Option<String> {
        let mut out = self.state.clone();
        let (xk, yk) = self.atlas.axis_keys();
        out.atlas_visible = self.atlas.is_visible();
        out.atlas_axes = [xk.to_string(), yk.to_string()];
        serde_json::to_string(&out).ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        crate::framework::ToolPersistence::state_bounds(self).validate_json(state)?;
        let parsed: WeierstrassPlaygroundState = serde_json::from_str(state)
            .map_err(|e| format!("Invalid Weierstrass playground state: {e}"))?;
        validate_playground_state(&parsed)?;
        self.atlas
            .set_axis_keys(&parsed.atlas_axes[0], &parsed.atlas_axes[1])?;
        self.atlas.set_visible(parsed.atlas_visible);
        self.state = parsed;
        if self.active_challenge.is_some() {
            self.state.field_mode = CurveFieldMode::FiniteField;
            self.state.prime_p = 23;
        }
        self.rebuild_lattice();
        Ok(())
    }
}
