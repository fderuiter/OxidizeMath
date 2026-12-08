//! Domain-free mock [`InteractiveTool`] fixtures for testing [`SimulationFramework`],
//! export pipelines, state persistence, challenge HUDs, and capability subtraits
//! without enabling any `crates/03_domains/*` feature flags.

use crate::audio::{AcousticSettings, SonificationFrame};
use crate::framework::{
    ChallengeEvaluation, CodeArtifact, ExportCapabilities, ExportTable, InteractiveTool,
    ShaderDialect, ShaderExportFormat, ToolAtlasProvider, ToolChallengeHost, ToolExporter,
    ToolInputTarget, ToolPersistence, ToolSonifier, ToolStepping,
};
use crate::scientific_metadata::theory::TheoryDescribable;

/// Lightweight mock [`InteractiveTool`] with configurable persistence, export, stepping,
/// challenge, and sonification hooks for zero-domain framework tests.
#[derive(Clone, Debug)]
pub struct MockInteractiveTool {
    /// Static display name returned by [`InteractiveTool::name`].
    pub tool_name: &'static str,
    /// Domain slug returned by [`ToolPersistence::domain`].
    pub tool_domain: &'static str,
    /// Primary scalar parameter persisted in JSON state.
    pub alpha: f64,
    /// Secondary scalar parameter persisted in JSON state.
    pub beta: f64,
    /// Monotonic revision counter incremented on mutations.
    pub revision: u64,
    /// Number of simulation steps executed via [`ToolStepping::step_simulation`].
    pub steps: usize,
    /// Whether background simulation is currently suspended.
    pub suspended: bool,
    /// Active inverse challenge identifier, if any.
    pub active_challenge: Option<&'static str>,
    /// Persisted acoustic settings.
    pub acoustic: AcousticSettings,
    /// Optional code artifact returned by [`ToolExporter::export_code_artifact`].
    pub code_artifact: Option<CodeArtifact>,
}

impl Default for MockInteractiveTool {
    fn default() -> Self {
        Self {
            tool_name: "Mock Oscillatory Tool",
            tool_domain: "mock_domain",
            alpha: 1.5,
            beta: 0.25,
            revision: 1,
            steps: 0,
            suspended: false,
            active_challenge: None,
            acoustic: AcousticSettings::default(),
            code_artifact: Some(CodeArtifact {
                symbolic_latex: r"\ddot{x} + \beta \dot{x} + \alpha x = 0".to_string(),
                calibrated_latex: r"\ddot{x} + 0.50 \dot{x} + 1.00 x = 0".to_string(),
                rust_source: "pub fn step(x: f64, alpha: f64) -> f64 { x * (1.0 - alpha) }"
                    .to_string(),
                python_source: "def step(x, alpha):\n    return x * (1.0 - alpha)\n".to_string(),
            }),
        }
    }
}

impl TheoryDescribable for MockInteractiveTool {
    fn theory_description(&self) -> String {
        "Domain-free mock damped harmonic oscillator fixture for verifying GUI framework capability subtraits.".to_string()
    }

    fn phonetic_description(&self) -> String {
        "Mock damped harmonic oscillator with parameters alpha and beta.".to_string()
    }

    fn theory_citation(&self) -> String {
        "spec:mock_framework_fixture".to_string()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::from([("default".to_string(), self.theory_description())])
    }
}

impl ToolInputTarget for MockInteractiveTool {}

impl ToolPersistence for MockInteractiveTool {
    fn domain(&self) -> &'static str {
        self.tool_domain
    }

    fn state_revision(&self) -> u64 {
        self.revision
    }

    fn has_finite_parameters(&self) -> bool {
        self.alpha.is_finite() && self.beta.is_finite()
    }

    fn save_state(&self) -> Option<String> {
        Some(format!(
            r#"{{"alpha":{},"beta":{}}}"#,
            self.alpha, self.beta
        ))
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        let val: serde_json::Value =
            serde_json::from_str(state).map_err(|e| format!("Invalid JSON: {e}"))?;
        let alpha = val
            .get("alpha")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| "Missing finite 'alpha'".to_string())?;
        let beta = val
            .get("beta")
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| "Missing finite 'beta'".to_string())?;
        if !alpha.is_finite() || !beta.is_finite() {
            return Err("Non-finite mock parameters".to_string());
        }
        self.alpha = alpha;
        self.beta = beta;
        self.revision = self.revision.saturating_add(1);
        Ok(())
    }

    fn clamp_parameters(&mut self) -> bool {
        let mut clamped = false;
        if !self.alpha.is_finite() || !(0.0..=10.0).contains(&self.alpha) {
            self.alpha = 1.5;
            clamped = true;
        }
        if !self.beta.is_finite() || !(0.0..=5.0).contains(&self.beta) {
            self.beta = 0.25;
            clamped = true;
        }
        clamped
    }
}

impl ToolAtlasProvider for MockInteractiveTool {}

impl ToolChallengeHost for MockInteractiveTool {
    fn observables(&self) -> Vec<(&'static str, f64)> {
        vec![("alpha", self.alpha), ("beta", self.beta)]
    }

    fn apply_challenge(&mut self, challenge_id: Option<&str>) -> Result<(), String> {
        self.active_challenge = match challenge_id {
            None => None,
            Some("mock_target") => Some("mock_target"),
            Some(other) => return Err(format!("Unknown mock challenge: {other}")),
        };
        Ok(())
    }

    fn active_challenge_id(&self) -> Option<&'static str> {
        self.active_challenge
    }

    fn evaluate_challenge(&self) -> Option<ChallengeEvaluation> {
        self.active_challenge.map(|_| {
            let err = (self.alpha - 2.0).abs();
            let score = (1.0 - (err / 2.0).min(1.0)) * 100.0;
            ChallengeEvaluation::new(
                score,
                err <= 0.1,
                "|alpha - 2.0|",
                err,
                format!("|alpha - 2.0| = {err:.3}"),
            )
        })
    }
}

impl ToolExporter for MockInteractiveTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::plot()
    }

    fn export_code_artifact(&self) -> Option<CodeArtifact> {
        self.code_artifact.clone()
    }

    fn export_tables(&self) -> Vec<ExportTable> {
        vec![ExportTable::new(
            "mock_series",
            vec!["step".to_string(), "alpha".to_string()],
            vec![vec![
                super::ExportCell::Int(self.steps as i64),
                super::ExportCell::Float(self.alpha),
            ]],
        )]
    }

    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        vec![(
            "mock_curve".to_string(),
            vec![[0.0, self.alpha], [1.0, self.alpha * (1.0 - self.beta)]],
        )]
    }

    fn export_shader_source(&self, _format: ShaderExportFormat) -> Result<String, String> {
        Ok("// mock shader\n".to_string())
    }

    fn export_glsl_shader(&self, _dialect: ShaderDialect) -> Result<String, String> {
        Ok("// mock glsl\n".to_string())
    }
}

impl ToolStepping for MockInteractiveTool {
    fn step_simulation(&mut self) {
        self.steps = self.steps.saturating_add(1);
    }

    fn set_suspended(&mut self, suspended: bool) {
        self.suspended = suspended;
    }
}

impl ToolSonifier for MockInteractiveTool {
    fn sonification_frame(&self) -> Option<SonificationFrame> {
        Some(SonificationFrame::default())
    }

    fn acoustic_settings(&self) -> AcousticSettings {
        self.acoustic
    }

    fn set_acoustic_settings(&mut self, settings: AcousticSettings) {
        self.acoustic = settings;
    }
}

impl InteractiveTool for MockInteractiveTool {
    fn name(&self) -> &'static str {
        self.tool_name
    }

    fn theory(&self) -> &dyn TheoryDescribable {
        self
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mock_tool_exercises_all_seven_capability_subtraits_without_domains() {
        let mut tool = MockInteractiveTool::default();
        assert_eq!(tool.name(), "Mock Oscillatory Tool");
        assert_eq!(tool.domain(), "mock_domain");
        assert!(tool.has_finite_parameters());

        // ToolPersistence round-trip
        tool.try_load_state(r#"{"alpha":2.0,"beta":0.5}"#).unwrap();
        assert_eq!(tool.alpha, 2.0);
        assert_eq!(tool.beta, 0.5);
        assert!(tool.save_state().unwrap().contains("\"alpha\":2"));

        // ToolChallengeHost
        tool.apply_challenge(Some("mock_target")).unwrap();
        let eval = tool.evaluate_challenge().expect("active challenge eval");
        assert!(eval.passed);
        assert!((eval.score - 100.0).abs() < 1e-9);

        // ToolExporter
        assert!(tool.export_code_artifact().is_some());
        assert_eq!(tool.export_tables().len(), 1);
        assert_eq!(tool.export_datasets().len(), 1);

        // ToolStepping & ToolSonifier
        tool.step_simulation();
        assert_eq!(tool.steps, 1);
        tool.set_suspended(true);
        assert!(tool.suspended);
        assert!(tool.sonification_frame().is_some());
    }
}
