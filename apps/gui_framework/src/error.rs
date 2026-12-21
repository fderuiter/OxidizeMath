//! Typed domain error enum for GUI framework and workbench fallible operations.

use std::fmt;

/// Typed error returned by fallible GUI framework and workbench operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuiError {
    /// Validation or parameter-bound error.
    Validation(String),
    /// Serialization, deserialization, or URL/snapshot codec error.
    Codec(String),
    /// I/O, export, or file dialog error.
    Io(String),
    /// General runtime or state transition error.
    Message(String),
}

impl GuiError {
    /// Constructs a [`GuiError::Validation`] variant.
    #[oxidizemath::verified_engine::verified(alloc_ok = "formatter")]
    #[must_use]
    pub fn validation(msg: impl Into<String>) -> Self {
        Self::Validation(msg.into())
    }

    /// Constructs a [`GuiError::Codec`] variant.
    #[oxidizemath::verified_engine::verified(alloc_ok = "formatter")]
    #[must_use]
    pub fn codec(msg: impl Into<String>) -> Self {
        Self::Codec(msg.into())
    }

    /// Constructs a [`GuiError::Io`] variant.
    #[oxidizemath::verified_engine::verified(alloc_ok = "formatter")]
    #[must_use]
    pub fn io(msg: impl Into<String>) -> Self {
        Self::Io(msg.into())
    }

    /// Constructs a [`GuiError::Message`] variant.
    #[oxidizemath::verified_engine::verified(alloc_ok = "formatter")]
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Returns the underlying diagnostic message string slice.
    #[oxidizemath::verified_engine::verified]
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Validation(s) | Self::Codec(s) | Self::Io(s) | Self::Message(s) => s.as_str(),
        }
    }

    /// Returns `true` if the underlying message contains `pat`.
    #[oxidizemath::verified_engine::verified]
    #[must_use]
    pub fn contains(&self, pat: &str) -> bool {
        self.as_str().contains(pat)
    }

    /// Returns `true` if the underlying message is empty.
    #[oxidizemath::verified_engine::verified]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_str().is_empty()
    }

    /// Returns a lowercased copy of the underlying diagnostic message.
    #[oxidizemath::verified_engine::verified(alloc_ok = "formatter")]
    #[must_use]
    pub fn to_lowercase(&self) -> String {
        self.as_str().to_lowercase()
    }

    /// Returns an ASCII-lowercased copy of the underlying diagnostic message.
    #[oxidizemath::verified_engine::verified(alloc_ok = "formatter")]
    #[must_use]
    pub fn to_ascii_lowercase(&self) -> String {
        self.as_str().to_ascii_lowercase()
    }
}

impl fmt::Display for GuiError {
    #[oxidizemath::verified_engine::verified]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for GuiError {}

impl From<String> for GuiError {
    #[oxidizemath::verified_engine::verified]
    fn from(value: String) -> Self {
        Self::Message(value)
    }
}

impl From<&str> for GuiError {
    #[oxidizemath::verified_engine::verified(alloc_ok = "formatter")]
    fn from(value: &str) -> Self {
        Self::Message(value.to_string())
    }
}

impl From<GuiError> for String {
    #[oxidizemath::verified_engine::verified]
    fn from(value: GuiError) -> Self {
        match value {
            GuiError::Validation(s)
            | GuiError::Codec(s)
            | GuiError::Io(s)
            | GuiError::Message(s) => s,
        }
    }
}

impl From<serde_json::Error> for GuiError {
    #[oxidizemath::verified_engine::verified(alloc_ok = "formatter")]
    fn from(value: serde_json::Error) -> Self {
        Self::Codec(value.to_string())
    }
}

impl From<std::io::Error> for GuiError {
    #[oxidizemath::verified_engine::verified(alloc_ok = "formatter")]
    fn from(value: std::io::Error) -> Self {
        Self::Io(value.to_string())
    }
}

impl From<oxidizemath::export::TabularError> for GuiError {
    fn from(value: oxidizemath::export::TabularError) -> Self {
        Self::Codec(value.to_string())
    }
}

impl From<oxidizemath::export::CodeArtifactError> for GuiError {
    fn from(value: oxidizemath::export::CodeArtifactError) -> Self {
        Self::Validation(value.to_string())
    }
}

impl From<oxidizemath::audio::AudioError> for GuiError {
    fn from(value: oxidizemath::audio::AudioError) -> Self {
        Self::Validation(value.to_string())
    }
}

impl From<oxidizemath::math_commons::ast::ShaderEmitError> for GuiError {
    fn from(value: oxidizemath::math_commons::ast::ShaderEmitError) -> Self {
        Self::Validation(value.to_string())
    }
}

impl From<oxidizemath::pure_math::differential_geometry::MeshExportError> for GuiError {
    fn from(value: oxidizemath::pure_math::differential_geometry::MeshExportError) -> Self {
        Self::Validation(value.to_string())
    }
}

impl From<oxidizemath::pure_math::statistics::tda::PointCloudIoError> for GuiError {
    fn from(value: oxidizemath::pure_math::statistics::tda::PointCloudIoError) -> Self {
        Self::Codec(value.to_string())
    }
}

impl From<oxidizemath::pure_math::statistics::markov::MarkovIoError> for GuiError {
    fn from(value: oxidizemath::pure_math::statistics::markov::MarkovIoError) -> Self {
        Self::Codec(value.to_string())
    }
}

impl From<plot_workbench::PlotWorkbenchError> for GuiError {
    fn from(value: plot_workbench::PlotWorkbenchError) -> Self {
        match value {
            plot_workbench::PlotWorkbenchError::Validation(s) => Self::Validation(s),
            plot_workbench::PlotWorkbenchError::Io(s)
            | plot_workbench::PlotWorkbenchError::Export(s)
            | plot_workbench::PlotWorkbenchError::Clipboard(s) => Self::Io(s),
            plot_workbench::PlotWorkbenchError::Fit(s)
            | plot_workbench::PlotWorkbenchError::Message(s) => Self::Message(s),
        }
    }
}

impl PartialEq<&str> for GuiError {
    #[oxidizemath::verified_engine::verified]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for GuiError {
    #[oxidizemath::verified_engine::verified]
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl AsRef<str> for GuiError {
    #[oxidizemath::verified_engine::verified]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}
