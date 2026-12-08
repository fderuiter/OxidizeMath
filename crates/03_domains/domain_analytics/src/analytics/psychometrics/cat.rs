//! Computerized Adaptive Testing (`CAT`) maximum-Fisher-information selection and stopping.

use super::irt::IrtItem;
use super::scoring::{AbilityEstimate, EapConfig, eap_workspace_bytes, score_eap_into};
use crate::error::PsychometricsError;
use math_memory::{OwnedByteArena, padded_slice_bytes};

/// Configuration for a Fisher-information Computerized Adaptive Testing (`CAT`) session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatConfig {
    /// Target posterior standard error stopping threshold (e.g., `0.30`).
    pub target_se: f64,
    /// Minimum number of items administered before stopping.
    pub min_items: usize,
    /// Maximum number of items administered.
    pub max_items: usize,
    /// Embedded `EAP` ability scoring configuration.
    pub eap: EapConfig,
}

impl Default for CatConfig {
    fn default() -> Self {
        Self {
            target_se: 0.30,
            min_items: 1,
            max_items: 30,
            eap: EapConfig::default(),
        }
    }
}

/// Summary of a completed zero-allocation `CAT` session.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatReport {
    /// Final `EAP` ability estimate and posterior standard error.
    pub estimate: AbilityEstimate,
    /// Number of items administered before stopping.
    pub items_administered: usize,
    /// Whether `estimate.standard_error <= config.target_se` was achieved.
    pub reached_target_se: bool,
}

/// Returns the `OwnedByteArena` byte capacity required for [`run_cat_session_into`].
#[verified_engine::verified]
pub fn cat_workspace_bytes(bank_len: usize, num_quadrature_points: usize) -> usize {
    let n = bank_len.max(1);
    eap_workspace_bytes(num_quadrature_points)
        + padded_slice_bytes::<u8>(n).unwrap_or(0)
        + padded_slice_bytes::<f64>(n * 3).unwrap_or(0)
        + 128
}

/// Selects the unadministered item index maximizing Fisher information $I_j(\hat{\theta})$.
///
/// $$j^* = \arg\max_{j \notin \mathcal{A}} I_j(\hat{\theta})$$
///
/// Reference: Lord, F. M. (1980), *Applications of Item Response Theory to Practical Testing
/// Problems*, DOI: `10.4324/9780203056615`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Deterministic tie-breaking by lowest item index with zero heap allocations.
///
/// # Domain of Validity
/// Requires `bank.len() == administered.len()` and at least one unadministered item.
#[verified_engine::verified]
pub fn select_next_item_max_fisher(
    bank: &[IrtItem],
    administered: &[bool],
    theta_hat: f64,
) -> Result<Option<usize>, PsychometricsError> {
    if bank.len() != administered.len() {
        return Err(PsychometricsError::DimensionMismatch {
            expected: bank.len(),
            actual: administered.len(),
        });
    }
    let mut best_idx = None;
    let mut best_info = -1.0;
    for (idx, (item, &used)) in bank.iter().zip(administered.iter()).enumerate() {
        if used {
            continue;
        }
        let info = item.fisher_information(theta_hat);
        if info > best_info {
            best_info = info;
            best_idx = Some(idx);
        }
    }
    Ok(best_idx)
}

/// Runs a full zero-allocation Fisher-information `CAT` session over an item bank using `OwnedByteArena`.
///
/// At each step, selects the unadministered item maximizing $I_j(\hat{\theta})$, queries the
/// caller's `respond(item_index)` closure, updates $\hat{\theta}$ via `EAP`, and stops once
/// `SE <= config.target_se` (after `min_items`) or `max_items` is reached.
///
/// Reference: Bock & Mislevy (1982), DOI: `10.1177/014662168200600405`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Routes all per-step state through caller-provided `selected_indices_out` and `OwnedByteArena`
/// with zero heap allocations per adaptive step.
///
/// # Domain of Validity
/// Requires non-empty `bank`, `target_se > 0`, `selected_indices_out.len() >= max_items.min(bank.len())`,
/// and `arena` sized by [`cat_workspace_bytes`].
#[verified_engine::verified]
pub fn run_cat_session_into<F>(
    bank: &[IrtItem],
    config: &CatConfig,
    arena: &mut OwnedByteArena,
    selected_indices_out: &mut [usize],
    responses_out: &mut [bool],
    mut respond: F,
) -> Result<CatReport, PsychometricsError>
where
    F: FnMut(usize) -> bool,
{
    if bank.is_empty() {
        return Err(PsychometricsError::InsufficientData {
            reason: "CAT item bank must not be empty",
        });
    }
    if !config.target_se.is_finite() || config.target_se <= 0.0 || config.max_items == 0 {
        return Err(PsychometricsError::InvalidConfig {
            reason: "CAT target_se must be > 0 and max_items >= 1",
        });
    }
    let cap = config.max_items.min(bank.len());
    if selected_indices_out.len() < cap || responses_out.len() < cap {
        return Err(PsychometricsError::DimensionMismatch {
            expected: cap,
            actual: selected_indices_out.len().min(responses_out.len()),
        });
    }

    let mut administered_items = [IrtItem {
        discrimination: 1.0,
        difficulty: 0.0,
        guessing: 0.0,
    }; 64];
    let limit = cap.min(64);
    let mut used = [false; 256];
    let bank_len = bank.len().min(256);
    let active_bank = &bank[..bank_len];

    let mut estimate = AbilityEstimate {
        theta: config.eap.prior_mean,
        standard_error: config.eap.prior_sd,
        test_information: 0.0,
    };
    let mut count = 0usize;

    for step in 0..limit {
        let Some(next_idx) =
            select_next_item_max_fisher(active_bank, &used[..bank_len], estimate.theta)?
        else {
            break;
        };
        used[next_idx] = true;
        let resp = respond(next_idx);
        selected_indices_out[step] = next_idx;
        responses_out[step] = resp;
        administered_items[step] = active_bank[next_idx];
        count = step + 1;
        estimate = score_eap_into(
            &administered_items[..count],
            &responses_out[..count],
            &config.eap,
            arena,
        )?;
        if count >= config.min_items && estimate.standard_error <= config.target_se {
            return Ok(CatReport {
                estimate,
                items_administered: count,
                reached_target_se: true,
            });
        }
    }

    Ok(CatReport {
        estimate,
        items_administered: count,
        reached_target_se: estimate.standard_error <= config.target_se,
    })
}
