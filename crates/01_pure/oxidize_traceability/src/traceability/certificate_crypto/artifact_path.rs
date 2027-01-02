//! Safe relative artifact path resolution rejecting traversal, symlinks, and non-regular files.

use std::fmt;
use std::path::{Component, Path, PathBuf};

/// Failure reasons returned when resolving a relative artifact path under a base directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArtifactPathError {
    /// The relative artifact path is empty, absolute, contains unsafe characters, or has non-normal components.
    UnsafePath {
        /// Untrusted relative artifact path.
        rel_path: String,
    },
    /// Canonicalizing the base directory failed.
    BaseDirResolution {
        /// Base directory path.
        base_dir: String,
        /// Underlying I/O error message.
        reason: String,
    },
    /// An intermediate or target path segment was missing or could not be inspected.
    MetadataRead {
        /// Untrusted relative artifact path.
        rel_path: String,
        /// Full path where `symlink_metadata` failed.
        path: String,
        /// Underlying I/O error message.
        reason: String,
    },
    /// A symlink was encountered in the artifact path or one of its parent directories.
    Symlink {
        /// Untrusted relative artifact path.
        rel_path: String,
        /// Full path of the rejected symlink.
        path: String,
    },
    /// The resolved target is not a regular file.
    NonRegularFile {
        /// Untrusted relative artifact path.
        rel_path: String,
        /// Full path of the rejected non-regular entry.
        path: String,
    },
    /// Canonicalizing the resolved target file failed.
    CanonicalizeTarget {
        /// Untrusted relative artifact path.
        rel_path: String,
        /// Full path of the target file.
        path: String,
        /// Underlying I/O error message.
        reason: String,
    },
    /// The canonicalized target path escaped the canonicalized base directory.
    EscapesBaseDir {
        /// Untrusted relative artifact path.
        rel_path: String,
        /// Base directory path.
        base_dir: String,
    },
}

impl fmt::Display for ArtifactPathError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsafePath { rel_path } => {
                write!(f, "Refusing unsafe artifact path `{rel_path}`")
            }
            Self::BaseDirResolution { base_dir, reason } => {
                write!(f, "Failed to resolve base directory `{base_dir}`: {reason}")
            }
            Self::MetadataRead {
                rel_path,
                path,
                reason,
            } => write!(
                f,
                "Missing or unreadable artifact `{rel_path}` at {path}: {reason}"
            ),
            Self::Symlink { rel_path, path } => {
                write!(
                    f,
                    "Refusing symlink in artifact path `{rel_path}` at {path}"
                )
            }
            Self::NonRegularFile { rel_path, path } => write!(
                f,
                "Refusing non-regular file for artifact path `{rel_path}` at {path}"
            ),
            Self::CanonicalizeTarget {
                rel_path,
                path,
                reason,
            } => write!(
                f,
                "Failed to canonicalize artifact `{rel_path}` at {path}: {reason}"
            ),
            Self::EscapesBaseDir { rel_path, base_dir } => write!(
                f,
                "Refusing artifact path `{rel_path}` escaping base directory `{base_dir}`"
            ),
        }
    }
}

impl std::error::Error for ArtifactPathError {}

fn validate_relative_artifact_path(rel_path: &str) -> Result<&Path, ArtifactPathError> {
    let unsafe_err = || ArtifactPathError::UnsafePath {
        rel_path: rel_path.to_string(),
    };
    if rel_path.is_empty()
        || rel_path.contains('\0')
        || rel_path.contains('\\')
        || rel_path.starts_with('/')
        || rel_path.ends_with('/')
    {
        return Err(unsafe_err());
    }
    let rel = Path::new(rel_path);
    let mut saw_component = false;
    for component in rel.components() {
        if !matches!(component, Component::Normal(_)) {
            return Err(unsafe_err());
        }
        saw_component = true;
    }
    if !saw_component {
        return Err(unsafe_err());
    }
    Ok(rel)
}

fn walk_no_symlink_components(
    canonical_base: &Path,
    rel: &Path,
    rel_path: &str,
) -> Result<(PathBuf, std::fs::Metadata), ArtifactPathError> {
    let mut current = canonical_base.to_path_buf();
    let mut final_meta = None;
    for component in rel.components() {
        let Component::Normal(segment) = component else {
            return Err(ArtifactPathError::UnsafePath {
                rel_path: rel_path.to_string(),
            });
        };
        current.push(segment);
        let meta =
            std::fs::symlink_metadata(&current).map_err(|err| ArtifactPathError::MetadataRead {
                rel_path: rel_path.to_string(),
                path: current.display().to_string(),
                reason: err.to_string(),
            })?;
        if meta.file_type().is_symlink() {
            return Err(ArtifactPathError::Symlink {
                rel_path: rel_path.to_string(),
                path: current.display().to_string(),
            });
        }
        final_meta = Some(meta);
    }
    let Some(meta) = final_meta else {
        return Err(ArtifactPathError::UnsafePath {
            rel_path: rel_path.to_string(),
        });
    };
    Ok((current, meta))
}

/// Resolves `rel_path` strictly inside `base_dir`, rejecting traversal segments, symlinks, and non-regular files.
pub fn resolve_safe_relative_artifact_path(
    base_dir: &Path,
    rel_path: &str,
) -> Result<PathBuf, ArtifactPathError> {
    let rel = validate_relative_artifact_path(rel_path)?;
    let canonical_base =
        std::fs::canonicalize(base_dir).map_err(|err| ArtifactPathError::BaseDirResolution {
            base_dir: base_dir.display().to_string(),
            reason: err.to_string(),
        })?;
    let (current, meta) = walk_no_symlink_components(&canonical_base, rel, rel_path)?;
    if !meta.file_type().is_file() {
        return Err(ArtifactPathError::NonRegularFile {
            rel_path: rel_path.to_string(),
            path: current.display().to_string(),
        });
    }
    let canonical_target =
        std::fs::canonicalize(&current).map_err(|err| ArtifactPathError::CanonicalizeTarget {
            rel_path: rel_path.to_string(),
            path: current.display().to_string(),
            reason: err.to_string(),
        })?;
    if !canonical_target.starts_with(&canonical_base) {
        return Err(ArtifactPathError::EscapesBaseDir {
            rel_path: rel_path.to_string(),
            base_dir: base_dir.display().to_string(),
        });
    }
    Ok(canonical_target)
}
