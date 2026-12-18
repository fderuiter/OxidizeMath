//! Typed domain error enum for fallible `plot_workbench` operations.

use std::fmt;

/// Typed error returned by fallible plotting workbench export, I/O, clipboard, and fitting APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlotWorkbenchError {
    /// Validation or parameter-bound error.
    Validation(String),
    /// Image, SVG, PNG, GIF, or code export error.
    Export(String),
    /// System or browser clipboard access error.
    Clipboard(String),
    /// File I/O, CSV import, or browser download error.
    Io(String),
    /// Custom curve-fitting or evaluator error.
    Fit(String),
    /// General plotting workbench error message.
    Message(String),
}

impl PlotWorkbenchError {
    /// Constructs a [`PlotWorkbenchError::Validation`] variant.
    #[must_use]
    pub fn validation(msg: impl Into<String>) -> Self {
        Self::Validation(msg.into())
    }

    /// Constructs a [`PlotWorkbenchError::Export`] variant.
    #[must_use]
    pub fn export(msg: impl Into<String>) -> Self {
        Self::Export(msg.into())
    }

    /// Constructs a [`PlotWorkbenchError::Clipboard`] variant.
    #[must_use]
    pub fn clipboard(msg: impl Into<String>) -> Self {
        Self::Clipboard(msg.into())
    }

    /// Constructs a [`PlotWorkbenchError::Io`] variant.
    #[must_use]
    pub fn io(msg: impl Into<String>) -> Self {
        Self::Io(msg.into())
    }

    /// Constructs a [`PlotWorkbenchError::Fit`] variant.
    #[must_use]
    pub fn fit(msg: impl Into<String>) -> Self {
        Self::Fit(msg.into())
    }

    /// Constructs a [`PlotWorkbenchError::Message`] variant.
    #[must_use]
    pub fn message(msg: impl Into<String>) -> Self {
        Self::Message(msg.into())
    }

    /// Returns the underlying diagnostic message string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Validation(s)
            | Self::Export(s)
            | Self::Clipboard(s)
            | Self::Io(s)
            | Self::Fit(s)
            | Self::Message(s) => s.as_str(),
        }
    }

    /// Returns `true` if the underlying diagnostic message contains `pat`.
    #[must_use]
    pub fn contains(&self, pat: &str) -> bool {
        self.as_str().contains(pat)
    }

    /// Returns `true` if the underlying diagnostic message is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_str().is_empty()
    }

    /// Returns a lowercased copy of the underlying diagnostic message.
    #[must_use]
    pub fn to_lowercase(&self) -> String {
        self.as_str().to_lowercase()
    }

    /// Returns an ASCII-lowercased copy of the underlying diagnostic message.
    #[must_use]
    pub fn to_ascii_lowercase(&self) -> String {
        self.as_str().to_ascii_lowercase()
    }
}

impl fmt::Display for PlotWorkbenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for PlotWorkbenchError {}

impl From<String> for PlotWorkbenchError {
    fn from(value: String) -> Self {
        Self::Message(value)
    }
}

impl From<&str> for PlotWorkbenchError {
    fn from(value: &str) -> Self {
        Self::Message(value.to_string())
    }
}

impl From<PlotWorkbenchError> for String {
    fn from(value: PlotWorkbenchError) -> Self {
        match value {
            PlotWorkbenchError::Validation(s)
            | PlotWorkbenchError::Export(s)
            | PlotWorkbenchError::Clipboard(s)
            | PlotWorkbenchError::Io(s)
            | PlotWorkbenchError::Fit(s)
            | PlotWorkbenchError::Message(s) => s,
        }
    }
}

impl PartialEq<&str> for PlotWorkbenchError {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<String> for PlotWorkbenchError {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl AsRef<str> for PlotWorkbenchError {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}
