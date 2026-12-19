use super::*;
use crate::date::SimpleDate;

#[test]
fn test_workflow_linter_supply_chain_config_parsing_and_validation() {
    let raw = r#"
[workflow_linter]
min_dependabot_cooldown_days = 7
max_dependabot_open_prs_per_ecosystem = 4
max_dependabot_open_prs_per_slot = 4

[[workflow_linter.required_dependabot_ecosystems]]
ecosystem = "cargo"
directory = "/"

[[workflow_linter.required_security_workflows]]
workflow = ".github/workflows/codeql.yml"
action_prefix = "github/codeql-action/"

[[workflow_linter.required_release_policies]]
workflow = ".github/workflows/ci-release.yml"
job = "publish-release"
require_environment = true
required_action_prefixes = ["anchore/sbom-action@", "actions/attest-build-provenance@"]
"#;
    let parsed: CiWhitelistSections = toml::from_str(raw).expect("valid config");
    let cfg = parsed.workflow_linter.expect("workflow_linter section");
    assert!(cfg.has_supply_chain_policy());
    assert_eq!(cfg.min_dependabot_cooldown_days, Some(7));
    assert_eq!(cfg.max_dependabot_open_prs_per_ecosystem, Some(4));
    assert_eq!(cfg.max_dependabot_open_prs_per_slot, Some(4));
    assert_eq!(cfg.required_dependabot_ecosystems.len(), 1);
    assert_eq!(cfg.required_security_workflows.len(), 1);
    assert_eq!(cfg.required_release_policies.len(), 1);
    assert!(validate_workflow_linter_config(&cfg, Path::new("test.toml")).is_ok());

    let eco_cap_only = WorkflowLinterConfig {
        max_dependabot_open_prs_per_ecosystem: Some(4),
        ..Default::default()
    };
    assert!(eco_cap_only.has_supply_chain_policy());

    let slot_cap_only = WorkflowLinterConfig {
        max_dependabot_open_prs_per_slot: Some(4),
        ..Default::default()
    };
    assert!(slot_cap_only.has_supply_chain_policy());
}

#[test]
fn test_workflow_linter_config_rejects_invalid_supply_chain_fields() {
    let zero_cooldown = WorkflowLinterConfig {
        min_dependabot_cooldown_days: Some(0),
        ..Default::default()
    };
    assert!(validate_workflow_linter_config(&zero_cooldown, Path::new("t.toml")).is_err());

    let zero_per_eco = WorkflowLinterConfig {
        max_dependabot_open_prs_per_ecosystem: Some(0),
        ..Default::default()
    };
    assert!(validate_workflow_linter_config(&zero_per_eco, Path::new("t.toml")).is_err());

    let zero_per_slot = WorkflowLinterConfig {
        max_dependabot_open_prs_per_slot: Some(0),
        ..Default::default()
    };
    assert!(validate_workflow_linter_config(&zero_per_slot, Path::new("t.toml")).is_err());

    let bad_dir = WorkflowLinterConfig {
        required_dependabot_ecosystems: vec![RequiredDependabotEcosystem {
            ecosystem: "pip".to_string(),
            directory: "crates/04_bindings/oxidize_py".to_string(),
        }],
        ..Default::default()
    };
    assert!(validate_workflow_linter_config(&bad_dir, Path::new("t.toml")).is_err());

    let empty_action = WorkflowLinterConfig {
        required_security_workflows: vec![RequiredSecurityWorkflow {
            workflow: ".github/workflows/codeql.yml".to_string(),
            action_prefix: "   ".to_string(),
        }],
        ..Default::default()
    };
    assert!(validate_workflow_linter_config(&empty_action, Path::new("t.toml")).is_err());

    let noop_release = WorkflowLinterConfig {
        required_release_policies: vec![RequiredReleasePolicy {
            workflow: ".github/workflows/ci-release.yml".to_string(),
            job: "publish-release".to_string(),
            require_environment: false,
            required_action_prefixes: vec![],
        }],
        ..Default::default()
    };
    assert!(validate_workflow_linter_config(&noop_release, Path::new("t.toml")).is_err());
}

#[test]
fn test_ignored_advisory_expiry_and_review_validation() {
    let today = SimpleDate {
        year: 2026,
        month: 12,
        day: 18,
    };
    let valid_cfg = SecurityConfig {
        ignored_advisories: vec![IgnoredAdvisoryEntry {
            id: "RUSTSEC-2026-0001".to_string(),
            krate: "demo".to_string(),
            reason: "Bounded exemption".to_string(),
            expires_on: "2027-06-30".to_string(),
            review_by: Some("2027-05-01".to_string()),
        }],
        ..Default::default()
    };
    assert!(validate_security_config_on_date(&valid_cfg, Path::new("w.toml"), today).is_ok());

    let expired_cfg = SecurityConfig {
        ignored_advisories: vec![IgnoredAdvisoryEntry {
            id: "RUSTSEC-2024-0436".to_string(),
            krate: "paste".to_string(),
            reason: "Stale exemption".to_string(),
            expires_on: "2026-12-17".to_string(),
            review_by: None,
        }],
        ..Default::default()
    };
    let err = validate_security_config_on_date(&expired_cfg, Path::new("w.toml"), today)
        .unwrap_err()
        .to_string();
    assert!(err.contains("RUSTSEC-2024-0436"));
    assert!(err.contains("expired"));

    let bad_review_cfg = SecurityConfig {
        ignored_advisories: vec![IgnoredAdvisoryEntry {
            id: "RUSTSEC-2026-0001".to_string(),
            krate: "demo".to_string(),
            reason: "Review after expiry".to_string(),
            expires_on: "2027-01-01".to_string(),
            review_by: Some("2027-02-01".to_string()),
        }],
        ..Default::default()
    };
    assert!(validate_security_config_on_date(&bad_review_cfg, Path::new("w.toml"), today).is_err());

    let bad_date_cfg = SecurityConfig {
        ignored_advisories: vec![IgnoredAdvisoryEntry {
            id: "RUSTSEC-2026-0001".to_string(),
            krate: "demo".to_string(),
            reason: "Bad date".to_string(),
            expires_on: "2027-02-30".to_string(),
            review_by: None,
        }],
        ..Default::default()
    };
    assert!(validate_security_config_on_date(&bad_date_cfg, Path::new("w.toml"), today).is_err());
}

#[test]
fn test_toolchain_eol_config_parsing_and_validation() {
    let raw = r#"
[security]
allowed_sources = ["registry+https://github.com/rust-lang/crates.io-index"]
allowed_licenses = ["MIT"]
max_duplicate_crate_families = 10

[security.toolchain_eol]
min_rust = "1.90.0"
min_lean = "4.14.0"
min_python = "3.11"
min_node = "22.0.0"

[security.toolchain_eol.eol_dates]
"python:3.10" = "2026-10-31"
"node:20" = "2026-04-30"
"#;
    let parsed: CiWhitelistSections = toml::from_str(raw).expect("valid security config");
    let cfg = parsed.security.expect("security section");
    assert!(validate_security_config(&cfg, Path::new("w.toml")).is_ok());

    let mut bad_eol = cfg.clone();
    bad_eol
        .toolchain_eol
        .as_mut()
        .unwrap()
        .eol_dates
        .insert("badkey".to_string(), "2026-10-31".to_string());
    assert!(validate_security_config(&bad_eol, Path::new("w.toml")).is_err());

    let mut bad_date = cfg;
    bad_date
        .toolchain_eol
        .as_mut()
        .unwrap()
        .eol_dates
        .insert("python:3.10".to_string(), "not-a-date".to_string());
    assert!(validate_security_config(&bad_date, Path::new("w.toml")).is_err());
}
