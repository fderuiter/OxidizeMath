//! Pure-`std` FIPS 180-4 SHA-256 digest and Lean 4 proof certificate verification helpers.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

/// Typed error returned when reading or validating Lean 4 proof sources and SHA-256 digests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProofDigestError {
    /// A forbidden unproven keyword (`sorry`, `admit`, or `axiom`) appeared outside comments.
    ForbiddenKeyword {
        /// Lean 4 proof file name.
        filename: String,
        /// Matched forbidden keyword token.
        keyword: String,
    },
    /// Proof file contained zero `theorem` or `lemma` declarations outside comments.
    MissingTheoremDeclaration {
        /// Lean 4 proof file name.
        filename: String,
    },
    /// Reading the `proofs/OxidizeMath` directory failed.
    ReadProofDirectory {
        /// Directory path string.
        path: String,
        /// Underlying I/O error message.
        reason: String,
    },
    /// Reading an individual `.lean` proof file failed.
    ReadProofFile {
        /// File path string.
        path: String,
        /// Underlying I/O error message.
        reason: String,
    },
    /// No `.lean` proof files were found in `proofs/OxidizeMath`.
    EmptyProofDirectory {
        /// Directory path string.
        path: String,
    },
}

impl fmt::Display for ProofDigestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForbiddenKeyword { filename, keyword } => write!(
                f,
                "Forbidden unproven keyword `{keyword}` found in Lean 4 proof `{filename}`"
            ),
            Self::MissingTheoremDeclaration { filename } => write!(
                f,
                "Lean 4 proof `{filename}` contains no `theorem` or `lemma` declarations"
            ),
            Self::ReadProofDirectory { path, reason } => {
                write!(f, "Failed reading Lean 4 proof directory {path}: {reason}")
            }
            Self::ReadProofFile { path, reason } => write!(f, "Failed reading {path}: {reason}"),
            Self::EmptyProofDirectory { path } => {
                write!(f, "No `.lean` proof files found in {path}")
            }
        }
    }
}

impl std::error::Error for ProofDigestError {}

/// Canonical 6-tier scientific verification pyramid names recorded in AST scans and certificates.
pub const CANONICAL_PYRAMID_TIERS: [&str; 6] = [
    "Tier1_Convergence",
    "Tier2_Property",
    "Tier3_Golden",
    "Tier4_Stochastic",
    "Tier5_Interval",
    "Tier6_Formal",
];

/// Canonical count of mathematical solvers certified by the Method of Manufactured Solutions (Tier 1).
pub const CERTIFIED_SOLVER_COUNT: usize = 62;

/// Computes the deterministic lowercase 64-character hex FIPS 180-4 SHA-256 digest of `data`.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    super::sha256::sha256_hex(data)
}

/// Strips Lean 4 line (`-- ...`) and nested block (`/- ... -/`) comments so keyword checks
/// inspect executable declarations only.
#[must_use]
pub fn strip_lean_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'-' {
            block_depth += 1;
            i += 2;
            continue;
        }
        if block_depth > 0 && i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'/' {
            block_depth -= 1;
            i += 2;
            out.push(' ');
            continue;
        }
        if block_depth == 0 && i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if block_depth == 0 {
            let ch = src[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
        } else {
            i += 1;
        }
    }
    out
}

/// Extracts sorted, deduplicated public `theorem` and `lemma` names declared outside comments.
#[must_use]
pub fn extract_lean_theorem_names(src: &str) -> Vec<String> {
    let stripped = strip_lean_comments(src);
    let mut names = Vec::new();
    let mut prev_tok: Option<&str> = None;
    let mut expect_name = false;
    for tok in stripped.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'') {
        if tok.is_empty() {
            continue;
        }
        if expect_name {
            names.push(tok.to_string());
            expect_name = false;
            prev_tok = Some(tok);
            continue;
        }
        if matches!(tok, "theorem" | "lemma") && prev_tok != Some("private") {
            expect_name = true;
        }
        prev_tok = Some(tok);
    }
    names.sort();
    names.dedup();
    names
}

/// Validates that a Lean 4 source file contains at least one public `theorem` or `lemma` and zero
/// `sorry`, `sorryAx`, `admit`, `axiom`, `opaque`, `extern`, or `implemented_by` tokens outside comments.
pub fn validate_lean_proof_source(filename: &str, src: &str) -> Result<(), ProofDigestError> {
    let stripped = strip_lean_comments(src);
    for tok in stripped.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'') {
        if matches!(
            tok,
            "sorry" | "sorryAx" | "admit" | "axiom" | "opaque" | "extern" | "implemented_by"
        ) {
            return Err(ProofDigestError::ForbiddenKeyword {
                filename: filename.to_string(),
                keyword: tok.to_string(),
            });
        }
    }
    if extract_lean_theorem_names(src).is_empty() {
        return Err(ProofDigestError::MissingTheoremDeclaration {
            filename: filename.to_string(),
        });
    }
    Ok(())
}

/// Scans `proofs/OxidizeMath/*.lean` under `workspace_root`, validates every proof file, and
/// returns exported public theorem names keyed by `.lean` file name.
pub fn collect_lean4_proof_theorems(
    workspace_root: &Path,
) -> Result<BTreeMap<String, Vec<String>>, ProofDigestError> {
    let dir = workspace_root.join("proofs").join("OxidizeMath");
    let entries = fs::read_dir(&dir).map_err(|err| ProofDigestError::ReadProofDirectory {
        path: dir.display().to_string(),
        reason: err.to_string(),
    })?;
    let mut theorems = BTreeMap::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("lean") {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let normalized = fs::read_to_string(&path)
            .map_err(|err| ProofDigestError::ReadProofFile {
                path: path.display().to_string(),
                reason: err.to_string(),
            })?
            .replace("\r\n", "\n");
        validate_lean_proof_source(name, &normalized)?;
        theorems.insert(name.to_string(), extract_lean_theorem_names(&normalized));
    }
    if theorems.is_empty() {
        return Err(ProofDigestError::EmptyProofDirectory {
            path: dir.display().to_string(),
        });
    }
    Ok(theorems)
}

/// Scans `proofs/OxidizeMath/*.lean` under `workspace_root`, validates every proof file is free
/// of `sorry`/`admit`/`axiom`, and returns deterministic SHA-256 digests keyed by file name.
pub fn collect_lean4_proof_digests(
    workspace_root: &Path,
) -> Result<BTreeMap<String, String>, ProofDigestError> {
    let dir = workspace_root.join("proofs").join("OxidizeMath");
    let entries = fs::read_dir(&dir).map_err(|err| ProofDigestError::ReadProofDirectory {
        path: dir.display().to_string(),
        reason: err.to_string(),
    })?;
    let mut digests = BTreeMap::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("lean") {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let normalized = fs::read_to_string(&path)
            .map_err(|err| ProofDigestError::ReadProofFile {
                path: path.display().to_string(),
                reason: err.to_string(),
            })?
            .replace("\r\n", "\n");
        validate_lean_proof_source(name, &normalized)?;
        digests.insert(name.to_string(), sha256_hex(normalized.as_bytes()));
    }
    if digests.is_empty() {
        return Err(ProofDigestError::EmptyProofDirectory {
            path: dir.display().to_string(),
        });
    }
    Ok(digests)
}

#[cfg(test)]
mod tests {
    use super::{sha256_hex, strip_lean_comments, validate_lean_proof_source};

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn lean_proof_validator_accepts_complete_theorems_and_rejects_sorry() {
        let valid = "/- sorry mentioned in comment -/\ntheorem demo (x : Int) : x = x := rfl\n";
        assert!(validate_lean_proof_source("Demo.lean", valid).is_ok());
        assert!(!strip_lean_comments(valid).contains("sorry"));

        let broken = "theorem bad (x : Int) : x = x + 1 := by sorry\n";
        assert!(validate_lean_proof_source("Bad.lean", broken).is_err());
    }
}
