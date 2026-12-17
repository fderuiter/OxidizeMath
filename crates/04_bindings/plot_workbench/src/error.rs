//! Typed domain error enum for `plot_workbench` operations.

use std::fmt;

/// Typed error returned by `plot_workbench` export, clipboard, file I/O, curve-fitting,
/// and GIF encoding APIs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlotWorkbenchError {
    /// Failure while rendering or encoding an exported PNG, SVG, or raster figure.
    Export(String),
    /// Failure while accessing or updating the system or browser clipboard.
    Clipboard(String),
    /// Failure while reading, parsing, or downloading a plot data file.
    FileIo(String),
    /// Failure while evaluating, fitting, or exporting a curve-fit model.
    CurveFit(String),
    /// Failure while encoding or decoding an animated GIF stream.
    GifEncoding(String),
    /// Failure caused by an invalid parameter, dimension, or state precondition.
    InvalidInput(String),
}

impl PlotWorkbenchError {
    /// Returns the human-readable error message slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Export(msg)
            | Self::Clipboard(msg)
            | Self::FileIo(msg)
            | Self::CurveFit(msg)
            | Self::GifEncoding(msg)
            | Self::InvalidInput(msg) => msg.as_str(),
        }
    }

    /// Returns `true` if the error message contains the given substring.
    #[must_use]
    pub fn contains(&self, pattern: &str) -> bool {
        self.as_str().contains(pattern)
    }

    /// Returns `true` if the error message is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_str().is_empty()
    }
}

impl fmt::Display for PlotWorkbenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for PlotWorkbenchError {}

impl AsRef<str> for PlotWorkbenchError {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl From<PlotWorkbenchError> for String {
    fn from(err: PlotWorkbenchError) -> Self {
        match err {
            PlotWorkbenchError::Export(msg)
            | PlotWorkbenchError::Clipboard(msg)
            | PlotWorkbenchError::FileIo(msg)
            | PlotWorkbenchError::CurveFit(msg)
            | PlotWorkbenchError::GifEncoding(msg)
            | PlotWorkbenchError::InvalidInput(msg) => msg,
        }
    }
}
