//! Typed error definitions for Cargo workspace manifest discovery and parsing.

use std::fmt;

/// Typed error returned when discovering or parsing Cargo workspace manifests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WorkspaceError {
    /// Manifest TOML or array syntax could not be parsed.
    InvalidManifestSyntax(String),
    /// Manifest does not contain a `[workspace]` table.
    MissingWorkspaceSection,
    /// `[workspace]` table does not contain a `members` array.
    MissingMembersArray,
    /// Failed to read a manifest file from disk.
    ManifestIo {
        /// Path to the manifest that failed to read.
        path: String,
        /// Underlying OS error description.
        reason: String,
    },
    /// Member `Cargo.toml` is missing `[package]` or `package.name`.
    MissingPackageField {
        /// Path to the member manifest.
        path: String,
        /// Name of the missing TOML key or table.
        field: &'static str,
    },
}

impl fmt::Display for WorkspaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidManifestSyntax(reason) => {
                write!(f, "Failed to parse Cargo.toml: {reason}")
            }
            Self::MissingWorkspaceSection => {
                write!(f, "Could not find [workspace] section in Cargo.toml")
            }
            Self::MissingMembersArray => {
                write!(f, "Could not find workspace.members array in Cargo.toml")
            }
            Self::ManifestIo { path, reason } => write!(f, "Failed to read {path}: {reason}"),
            Self::MissingPackageField { path, field } => {
                write!(f, "Missing {field} in {path}")
            }
        }
    }
}

impl std::error::Error for WorkspaceError {}
