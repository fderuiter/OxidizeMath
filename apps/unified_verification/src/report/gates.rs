use super::{DebtSources, FileMetrics};
use crate::whitelist::VerifySuiteConfig;

pub(crate) fn collect_debt_violations(
    m: &FileMetrics,
    debt: &DebtSources<'_>,
    config: &VerifySuiteConfig,
) -> (Vec<String>, usize, usize) {
    let mut unauthorized = Vec::new();
    let mut auth_opt_outs = 0usize;
    let mut auth_crates = 0usize;

    for (file, reason) in &m.opt_outs {
        if config.is_opt_out_allowed(file, reason) {
            auth_opt_outs += 1;
        } else {
            unauthorized.push(format!("Unauthorized opt_out in {file}: '{reason}'"));
        }
    }
    for (file, fn_name) in &m.legacy_funcs {
        unauthorized.push(format!("Legacy function in {file}: {fn_name}"));
    }
    for fm in debt.unverified_crates {
        if config.is_unverified_module_allowed(fm) {
            auth_crates += 1;
        } else {
            unauthorized.push(format!("Unwhitelisted unverified module: {fm}"));
        }
    }
    unauthorized.extend(debt.file_length_debt.iter().cloned());
    unauthorized.extend(debt.entropy_debt.iter().cloned());
    unauthorized.extend(debt.extra_debt.iter().cloned());
    (unauthorized, auth_opt_outs, auth_crates)
}

pub(super) fn check_density_floor(
    label: &str,
    actual: f64,
    floor: f64,
    kind: &str,
    errors: &mut Vec<String>,
) {
    if !actual.is_finite() || actual < floor {
        errors.push(format!(
            "{label} {actual:.4} is below {kind} {floor:.4} asserts/fn"
        ));
    }
}

pub(super) fn check_coverage_floor(label: &str, actual: f64, floor: f64, errors: &mut Vec<String>) {
    if !actual.is_finite() || !(0.0..=100.0).contains(&actual) {
        errors.push(format!(
            "{label} {actual:.2}% must be finite within 0.0%..=100.0%"
        ));
    } else if actual < floor {
        errors.push(format!(
            "{label} {actual:.2}% is below ratcheted floor {floor:.2}%"
        ));
    }
}
