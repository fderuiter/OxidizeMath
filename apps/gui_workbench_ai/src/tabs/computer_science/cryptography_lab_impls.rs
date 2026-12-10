use super::*;

impl crate::framework::ToolPersistence for CryptographyLabTool {
    fn has_finite_parameters(&self) -> bool {
        self.seed >= 1 && self.security_tier <= 2
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.mode,
            &self.message,
            self.seed,
            self.security_tier,
            self.pairing_scalar_a,
            self.pairing_scalar_b,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&CryptoLabState {
            mode: self.mode,
            message: self.message.clone(),
            seed: self.seed,
            security_tier: self.security_tier,
            pairing_scalar_a: self.pairing_scalar_a,
            pairing_scalar_b: self.pairing_scalar_b,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let parsed: CryptoLabState =
            serde_json::from_str(state).map_err(|e| format!("Invalid crypto state: {e}"))?;
        if parsed.seed == 0 || parsed.security_tier > 2 {
            return Err("Seed must be >= 1 and security tier in 0..=2".into());
        }
        self.mode = parsed.mode;
        self.message = parsed.message;
        self.seed = parsed.seed;
        self.security_tier = parsed.security_tier;
        self.pairing_scalar_a = parsed.pairing_scalar_a.clamp(1, 4);
        self.pairing_scalar_b = parsed.pairing_scalar_b.clamp(1, 4);
        Ok(())
    }
}
