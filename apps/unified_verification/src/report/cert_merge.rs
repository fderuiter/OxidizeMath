use super::{IntegrityReport, format_coverage_badge};
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConflictRegion {
    Common,
    Ours,
    Base,
    Theirs,
}

fn reconstruct_conflict_sides(raw: &str) -> (String, String) {
    let mut ours = String::with_capacity(raw.len());
    let mut theirs = String::with_capacity(raw.len());
    let mut region = ConflictRegion::Common;

    for line in raw.lines() {
        if line.starts_with("<<<<<<<") {
            region = ConflictRegion::Ours;
            continue;
        }
        if line.starts_with("|||||||") && region != ConflictRegion::Common {
            region = ConflictRegion::Base;
            continue;
        }
        if line.starts_with("=======") && region != ConflictRegion::Common {
            region = ConflictRegion::Theirs;
            continue;
        }
        if line.starts_with(">>>>>>>") && region != ConflictRegion::Common {
            region = ConflictRegion::Common;
            continue;
        }
        if matches!(region, ConflictRegion::Common | ConflictRegion::Ours) {
            ours.push_str(line);
            ours.push('\n');
        }
        if matches!(region, ConflictRegion::Common | ConflictRegion::Theirs) {
            theirs.push_str(line);
            theirs.push('\n');
        }
    }
    (ours, theirs)
}

fn is_valid_coverage_pct(val: f64) -> bool {
    val.is_finite() && (0.0..=100.0).contains(&val)
}

fn parse_coverage_from_json_candidate(raw: &str) -> Option<f64> {
    if let Ok(report) = serde_json::from_str::<IntegrityReport>(raw)
        && is_valid_coverage_pct(report.native_execution_coverage_pct)
    {
        return Some(report.native_execution_coverage_pct);
    }
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    let pct = val.get("native_execution_coverage_pct")?.as_f64()?;
    is_valid_coverage_pct(pct).then_some(pct)
}

fn scan_coverage_fields_from_lines(raw: &str) -> Vec<f64> {
    let mut found = Vec::new();
    for line in raw.lines() {
        let Some((_, rhs)) = line.split_once("\"native_execution_coverage_pct\"") else {
            continue;
        };
        let Some((_, after_colon)) = rhs.split_once(':') else {
            continue;
        };
        let token = after_colon.trim().trim_end_matches(',');
        if let Ok(pct) = token.parse::<f64>()
            && is_valid_coverage_pct(pct)
            && !found.iter().any(|&prev: &f64| (prev - pct).abs() <= 1e-12)
        {
            found.push(pct);
        }
    }
    found
}

pub(super) fn resolve_static_cert_coverage(cert_path: &Path, readme_path: &Path) -> f64 {
    let Ok(raw) = fs::read_to_string(cert_path) else {
        return 100.0;
    };
    if let Some(clean_cov) = parse_coverage_from_json_candidate(&raw) {
        return clean_cov;
    }

    let mut candidates = Vec::new();
    if raw.contains("<<<<<<<") {
        let (ours, theirs) = reconstruct_conflict_sides(&raw);
        for side in [&ours, &theirs] {
            if let Some(pct) = parse_coverage_from_json_candidate(side)
                && !candidates.iter().any(|&p: &f64| (p - pct).abs() <= 1e-12)
            {
                candidates.push(pct);
            }
        }
    }
    for pct in scan_coverage_fields_from_lines(&raw) {
        if !candidates.iter().any(|&p: &f64| (p - pct).abs() <= 1e-12) {
            candidates.push(pct);
        }
    }

    if candidates.len() > 1
        && let Ok(readme) = fs::read_to_string(readme_path)
        && let Some(&matched) = candidates
            .iter()
            .find(|&&pct| readme.contains(&format_coverage_badge(pct)))
    {
        return matched;
    }
    candidates.into_iter().next().unwrap_or(100.0)
}
