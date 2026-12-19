#![doc = include_str!("../README.md")]

use std::fmt;
use std::path::{Path, PathBuf};

/// Typed domain error returned by public `ci_verification` validation APIs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CiVerificationError {
    /// Invalid configuration entry in `verification_whitelist.toml`.
    InvalidConfig(String),
    /// Invalid UTC calendar date string (`YYYY-MM-DD`).
    InvalidDate(String),
    /// Invalid SemVer or WiX-bounded release version string.
    InvalidReleaseVersion(String),
}

impl fmt::Display for CiVerificationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg)
            | Self::InvalidDate(msg)
            | Self::InvalidReleaseVersion(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for CiVerificationError {}

/// Shared CI whitelist configuration structs and loaders (`[workflow_linter]` and `[security]`).
pub mod config;
/// Zero-dependency UTC calendar date parser (`YYYY-MM-DD`).
pub mod date;
/// Release tag SemVer/WiX validation and `GITHUB_OUTPUT` emission (`check-release-tag`).
pub mod release_tag;
/// Supply-chain and Tier 5 security gate (`check-security`).
pub mod security_gate;
/// Lockfile source/checksum/license checks and OSV advisory queries (`check-vulnerabilities`).
pub mod vulnerabilities;
/// GitHub Actions workflow and composite action linter (`lint-workflows`).
pub mod workflow_linter;

#[cfg(test)]
pub(crate) mod test_utils;

/// Resolves the workspace root directory relative to the current directory.
#[must_use]
pub fn workspace_root_dir() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("Cargo.toml").is_file()
        && let Ok(raw) = std::fs::read_to_string(cwd.join("Cargo.toml"))
        && raw.contains("[workspace]")
    {
        return PathBuf::from(".");
    }
    workspace_manifest::find_workspace_root(&cwd).unwrap_or_else(|| PathBuf::from("../.."))
}

/// Resolves a workspace-relative path against [`workspace_root_dir`].
#[must_use]
pub fn resolve_workspace_path(rel: &str) -> PathBuf {
    let root = workspace_root_dir();
    if root == Path::new(".") {
        PathBuf::from(rel)
    } else {
        root.join(rel)
    }
}
