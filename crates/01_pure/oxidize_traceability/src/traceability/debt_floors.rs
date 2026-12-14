//! Ratcheted assertion density floor loader for workspace traceability gates.

use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

/// Typed error returned when parsing `[verification_debt]` density floors from TOML.
#[derive(Clone, Debug, PartialEq)]
pub enum DensityFloorsError {
    /// Underlying TOML document syntax failed to parse.
    InvalidToml(String),
    /// `[verification_debt]` exists in the document but is not a TOML table.
    InvalidVerificationDebtTable,
    /// One or more configured density floor values were negative or non-finite.
    InvalidDensityValue {
        /// Parsed `min_verified_density` floor.
        min_verified_density: f64,
        /// Parsed `min_total_density` floor.
        min_total_density: f64,
        /// Optional parsed `min_unverified_density` floor.
        min_unverified_density: Option<f64>,
    },
}

impl fmt::Display for DensityFloorsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidToml(reason) => {
                write!(f, "Invalid TOML in verification_whitelist.toml: {reason}")
            }
            Self::InvalidVerificationDebtTable => {
                write!(f, "[verification_debt] must be a TOML table")
            }
            Self::InvalidDensityValue {
                min_verified_density,
                min_total_density,
                min_unverified_density,
            } => match min_unverified_density {
                Some(unverified) => write!(
                    f,
                    "[verification_debt] density floors must be finite and >= 0.0 (verified={min_verified_density}, total={min_total_density}, unverified={unverified})"
                ),
                None => write!(
                    f,
                    "[verification_debt] density floors must be finite and >= 0.0 (verified={min_verified_density}, total={min_total_density})"
                ),
            },
        }
    }
}

impl std::error::Error for DensityFloorsError {}

/// Minimum assertion density floors enforced during traceability evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityFloors {
    /// Minimum required assertion density (`verified_asserts / verified_funcs`) across verified functions.
    pub min_verified_density: f64,
    /// Minimum required overall assertion density (`total_asserts / total_funcs`) across production functions.
    pub min_total_density: f64,
    /// Optional minimum required assertion density across unverified functions.
    pub min_unverified_density: Option<f64>,
}

impl Default for DensityFloors {
    fn default() -> Self {
        Self {
            min_verified_density: 0.4,
            min_total_density: 0.0,
            min_unverified_density: None,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn find_workspace_whitelist_file() -> Option<PathBuf> {
    let local = Path::new("verification_whitelist.toml");
    if local.is_file() {
        return Some(local.to_path_buf());
    }
    crate::workspace::find_workspace_root()
        .map(|root| root.join("verification_whitelist.toml"))
        .filter(|p| p.is_file())
}

/// Parses `[verification_debt]` density floors from `verification_whitelist.toml` TOML content.
pub fn parse_density_floors_toml(
    content: &str,
) -> Result<Option<DensityFloors>, DensityFloorsError> {
    let parsed: toml::Table = content
        .parse()
        .map_err(|err: toml::de::Error| DensityFloorsError::InvalidToml(err.to_string()))?;
    let Some(debt_val) = parsed.get("verification_debt") else {
        return Ok(None);
    };
    let Some(debt) = debt_val.as_table() else {
        return Err(DensityFloorsError::InvalidVerificationDebtTable);
    };
    let min_verified_density = debt
        .get("min_verified_density")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .unwrap_or(0.4);
    let min_total_density = debt
        .get("min_total_density")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .unwrap_or(0.0);
    let min_unverified_density = debt
        .get("min_unverified_density")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)));
    if !min_verified_density.is_finite()
        || min_verified_density < 0.0
        || !min_total_density.is_finite()
        || min_total_density < 0.0
        || min_unverified_density.is_some_and(|u| !u.is_finite() || u < 0.0)
    {
        return Err(DensityFloorsError::InvalidDensityValue {
            min_verified_density,
            min_total_density,
            min_unverified_density,
        });
    }
    Ok(Some(DensityFloors {
        min_verified_density,
        min_total_density,
        min_unverified_density,
    }))
}

/// Authorized `[[verify_suite.opt_outs]]` rule loaded from `verification_whitelist.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OptOutAllowRule {
    pub(crate) path: String,
    pub(crate) reason: String,
}

/// Parses `[[verify_suite.opt_outs]]` rules from `verification_whitelist.toml` TOML content.
pub(crate) fn parse_verify_suite_opt_outs_toml(content: &str) -> Vec<OptOutAllowRule> {
    let Ok(parsed) = content.parse::<toml::Table>() else {
        return Vec::new();
    };
    let Some(entries) = parsed
        .get("verify_suite")
        .and_then(|v| v.as_table())
        .and_then(|t| t.get("opt_outs"))
        .and_then(|v| v.as_array())
    else {
        return Vec::new();
    };
    entries
        .iter()
        .filter_map(|v| {
            let tbl = v.as_table()?;
            let path = tbl.get("path")?.as_str()?.trim().to_string();
            let reason = tbl.get("reason")?.as_str()?.trim().to_string();
            (!path.is_empty() && !reason.is_empty()).then_some(OptOutAllowRule { path, reason })
        })
        .collect()
}

/// Returns `true` when `(file, reason)` matches an authorized `[[verify_suite.opt_outs]]` rule.
pub(crate) fn is_opt_out_rule_allowed(rules: &[OptOutAllowRule], file: &str, reason: &str) -> bool {
    let norm_file = file.replace('\\', "/");
    let clean_file = norm_file.trim_start_matches("./");
    rules.iter().any(|entry| {
        if entry.reason != reason {
            return false;
        }
        let norm_pat = entry.path.replace('\\', "/");
        let clean_pat = norm_pat.trim_start_matches("./");
        if clean_pat.is_empty() {
            return false;
        }
        let is_dir_prefix = clean_pat.ends_with('/') || clean_pat.ends_with(':');
        if let Some((pkg, rel)) = clean_pat.split_once(':') {
            let suffix = format!("{}/{}", pkg.trim(), rel.trim_start_matches('/'));
            return if is_dir_prefix {
                clean_file.contains(&format!("/{suffix}")) || clean_file.starts_with(&suffix)
            } else {
                clean_file == suffix || clean_file.ends_with(&format!("/{suffix}"))
            };
        }
        if is_dir_prefix {
            clean_file.starts_with(clean_pat) || clean_file.contains(&format!("/{clean_pat}"))
        } else {
            clean_file == clean_pat || clean_file.ends_with(&format!("/{clean_pat}"))
        }
    })
}

/// Reads `[[verify_suite.opt_outs]]` rules from `verification_whitelist.toml` and any per-crate
/// `<member>/verification_debt.toml` files reachable via `vfs` relative to `papers_dir`.
pub(crate) async fn read_vfs_opt_out_rules<V: crate::vfs::VirtualFileSystem>(
    vfs: &V,
    papers_dir: &str,
) -> Vec<OptOutAllowRule> {
    let norm_papers = crate::path_utils::normalize_path(papers_dir);
    let parent = norm_papers.rsplit_once('/').map_or("", |(dir, _)| dir);
    let join_rel = |rel: &str| {
        if parent.is_empty() {
            rel.to_string()
        } else {
            format!("{parent}/{rel}")
        }
    };
    if let Ok(content) = vfs
        .read_to_string(&join_rel("verification_whitelist.toml"))
        .await
    {
        let mut rules = parse_verify_suite_opt_outs_toml(&content);
        if let Ok(cargo_toml) = vfs.read_to_string(&join_rel("Cargo.toml")).await
            && let Ok(members) = workspace_manifest::parse_workspace_members_std(&cargo_toml)
        {
            for member in members {
                let rel = format!("{member}/verification_debt.toml");
                if let Ok(debt) = vfs.read_to_string(&join_rel(&rel)).await {
                    rules.extend(parse_verify_suite_opt_outs_toml(&debt));
                }
            }
        }
        return rules;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        load_workspace_opt_out_rules()
    }
    #[cfg(target_arch = "wasm32")]
    {
        Vec::new()
    }
}

/// Loads `[[verify_suite.opt_outs]]` rules from workspace `verification_whitelist.toml` and
/// per-crate `<member>/verification_debt.toml` manifests when present.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load_workspace_opt_out_rules() -> Vec<OptOutAllowRule> {
    let Some(path) = find_workspace_whitelist_file() else {
        return Vec::new();
    };
    let mut rules = std::fs::read_to_string(&path)
        .map(|content| parse_verify_suite_opt_outs_toml(&content))
        .unwrap_or_default();
    let ws_root = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if let Ok(cargo_toml) = std::fs::read_to_string(ws_root.join("Cargo.toml"))
        && let Ok(members) = workspace_manifest::parse_workspace_members_std(&cargo_toml)
    {
        for member in members {
            let debt_path = ws_root.join(&member).join("verification_debt.toml");
            if let Ok(content) = std::fs::read_to_string(&debt_path) {
                rules.extend(parse_verify_suite_opt_outs_toml(&content));
            }
        }
    }
    rules
}

/// Loads ratcheted [`DensityFloors`] from `verification_whitelist.toml` when present,
/// falling back to [`DensityFloors::default`] outside a configured workspace.
pub fn load_workspace_density_floors() -> Result<DensityFloors, std::io::Error> {
    #[cfg(target_arch = "wasm32")]
    {
        Ok(DensityFloors::default())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(path) = find_workspace_whitelist_file() else {
            return Ok(DensityFloors::default());
        };
        let content = std::fs::read_to_string(&path)?;
        let parsed = parse_density_floors_toml(&content)
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err.to_string()))?;
        Ok(parsed.unwrap_or_default())
    }
}
