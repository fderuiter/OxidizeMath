//! Unified headless code artifact representation (`.tex`, `.rs`, and `.py`).

use std::fmt;

/// Typed validation error returned by [`CodeArtifact::validate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodeArtifactError {
    /// One of the required generated code or LaTeX payloads was empty or whitespace-only.
    EmptyPayload {
        /// Human-readable label identifying the empty section (e.g. `"Rust source"`).
        section: &'static str,
    },
}

impl fmt::Display for CodeArtifactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPayload { section } => {
                write!(f, "Generated {section} payload is empty.")
            }
        }
    }
}

impl std::error::Error for CodeArtifactError {}

impl From<CodeArtifactError> for String {
    fn from(value: CodeArtifactError) -> Self {
        value.to_string()
    }
}

/// Self-contained LaTeX, Rust, and Python representations calibrated to a solver's active state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeArtifact {
    /// Symbolic governing equation(s) in display LaTeX (`\begin{aligned} ... \end{aligned}` or inline display math).
    pub symbolic_latex: String,
    /// Parameter-calibrated governing equation(s) with active finite parameter values substituted.
    pub calibrated_latex: String,
    /// Standalone Rust 2024 source file (`rustc --edition 2024` compatible with zero external crates).
    pub rust_source: String,
    /// Standalone Python 3 (`numpy` / `scipy`) reproducible numerical script.
    pub python_source: String,
}

impl CodeArtifact {
    /// Validates that every generated representation is non-empty.
    ///
    /// # Errors
    /// Returns [`CodeArtifactError::EmptyPayload`] if any section is empty or whitespace-only.
    pub fn validate(&self) -> Result<(), CodeArtifactError> {
        for (section, text) in [
            ("symbolic LaTeX", &self.symbolic_latex),
            ("calibrated LaTeX", &self.calibrated_latex),
            ("Rust source", &self.rust_source),
            ("Python source", &self.python_source),
        ] {
            if text.trim().is_empty() {
                return Err(CodeArtifactError::EmptyPayload { section });
            }
        }
        Ok(())
    }

    /// Formats a standalone `.tex` snippet containing both symbolic and parameter-calibrated equations.
    #[must_use]
    pub fn to_tex_document(&self, tool_name: &str) -> String {
        format!(
            "% OxidizeMath Reproducible Model Export: {tool_name}\n\
             % Requires: \\usepackage{{amsmath}}\n\n\
             % Symbolic governing model:\n\
             \\[\n{}\n\\]\n\n\
             % Calibrated governing model (active parameters):\n\
             \\[\n{}\n\\]\n",
            self.symbolic_latex.trim(),
            self.calibrated_latex.trim()
        )
    }
}
