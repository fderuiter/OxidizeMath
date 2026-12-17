use super::supply_chain::{
    validate_dependabot_config, validate_required_release_policies,
    validate_required_security_workflows,
};
use super::*;

const SAMPLE_WHITELIST: &str = r#"
[workflow_linter]
min_dependabot_cooldown_days = 7
max_dependabot_open_prs_per_ecosystem = 4
max_dependabot_open_prs_per_slot = 4

[[workflow_linter.required_dependabot_ecosystems]]
ecosystem = "cargo"
directory = "/"

[[workflow_linter.required_dependabot_ecosystems]]
ecosystem = "github-actions"
directory = "/"

[[workflow_linter.required_dependabot_ecosystems]]
ecosystem = "pip"
directory = "/crates/04_bindings/oxidize_py"

[[workflow_linter.required_dependabot_ecosystems]]
ecosystem = "npm"
directory = "/crates/04_bindings/oxidize_wasm"

[[workflow_linter.required_security_workflows]]
workflow = ".github/workflows/codeql.yml"
action_prefix = "github/codeql-action/"

[[workflow_linter.required_security_workflows]]
workflow = ".github/workflows/dependency-review.yml"
action_prefix = "actions/dependency-review-action"

[[workflow_linter.required_release_policies]]
workflow = ".github/workflows/ci-release.yml"
job = "publish-release"
require_environment = true
required_action_prefixes = [
    "anchore/sbom-action@",
    "actions/attest-build-provenance@",
    "actions/attest-sbom@",
]

[[workflow_linter.exceptions]]
workflow = ".github/workflows/ci-release.yml"
job = "publish-release"
allow_write = ["contents", "id-token", "attestations"]
reason = "Release publishing requires contents, OIDC id-token, and attestations write scopes"

[[workflow_linter.exceptions]]
workflow = ".github/workflows/codeql.yml"
job = "analyze"
allow_write = ["security-events"]
reason = "CodeQL SARIF upload requires security-events: write"
"#;

const SAMPLE_DEPENDABOT: &str = r#"
version: 2
updates:
  - package-ecosystem: "cargo"
    directory: "/"
    schedule:
      interval: "weekly"
      day: "monday"
      time: "06:00"
      timezone: "UTC"
    cooldown:
      default-days: 7
    open-pull-requests-limit: 4
  - package-ecosystem: "github-actions"
    directory: "/"
    schedule:
      interval: "weekly"
      day: "tuesday"
      time: "06:00"
      timezone: "UTC"
    cooldown:
      default-days: 7
    open-pull-requests-limit: 2
  - package-ecosystem: "pip"
    directory: "/crates/04_bindings/oxidize_py"
    schedule:
      interval: "weekly"
      day: "wednesday"
      time: "06:00"
      timezone: "UTC"
    cooldown:
      default-days: 7
    open-pull-requests-limit: 2
  - package-ecosystem: "npm"
    directory: "/crates/04_bindings/oxidize_wasm"
    schedule:
      interval: "weekly"
      day: "thursday"
      time: "06:00"
      timezone: "UTC"
    cooldown:
      default-days: 7
    open-pull-requests-limit: 2
"#;

const SAMPLE_CODEQL: &str = r#"
name: CodeQL
permissions: {}
concurrency:
  group: codeql-${{ github.workflow }}-${{ github.event_name == 'pull_request' && format('pr-{0}', github.event.pull_request.number || github.ref) || format('{0}-{1}', github.event_name, github.ref) }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' || github.event_name == 'push' }}
on:
  push:
    branches: [main]
  pull_request:
    branches: [main]
jobs:
  analyze:
    runs-on: ubuntu-latest
    timeout-minutes: 30
    permissions:
      actions: read
      contents: read
      security-events: write
    steps:
      - uses: actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803
        with:
          persist-credentials: false
      - uses: github/codeql-action/init@536ab0cf61cdc964bbc218ac93b5274e7c297b2c
      - uses: github/codeql-action/analyze@536ab0cf61cdc964bbc218ac93b5274e7c297b2c
"#;

const SAMPLE_DEP_REVIEW: &str = r#"
name: Dependency Review
permissions: {}
concurrency:
  group: dep-review-${{ github.workflow }}-${{ github.event_name == 'pull_request' && format('pr-{0}', github.event.pull_request.number || github.ref) || github.run_id }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}
on:
  pull_request:
    branches: [main]
jobs:
  dependency-review:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    permissions:
      contents: read
    steps:
      - uses: actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803
        with:
          persist-credentials: false
      - uses: actions/dependency-review-action@bbc44d14a204704ccc493733616cd1e93a0321ec
"#;

const SAMPLE_RELEASE: &str = r#"
name: CI Release Publication
permissions: {}
concurrency: { group: "ci-release-${{ github.workflow }}-${{ github.run_id }}", cancel-in-progress: false }
on: { workflow_call: {} }
jobs:
  publish-release:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    environment: { name: release }
    permissions: { contents: write, id-token: write, attestations: write }
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
        with: { persist-credentials: false }
      - uses: anchore/sbom-action@dfcb83b97731532d72be422cbc51ee64adb6fd56
      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8
      - uses: actions/attest-sbom@c604332985a26aa8cf1bdc465b92731239ec6b9e
"#;

fn write_fixture(root: &Path, rel: &str, content: &str) {
    let full = root.join(rel);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(full, content).unwrap();
}

fn setup_compliant_repo(tag: &str) -> PathBuf {
    let root = crate::test_utils::create_temp_test_dir(&format!("oxidize_supply_chain_{tag}"));
    write_fixture(&root, "verification_whitelist.toml", SAMPLE_WHITELIST);
    write_fixture(&root, ".github/dependabot.yml", SAMPLE_DEPENDABOT);
    write_fixture(&root, ".github/workflows/codeql.yml", SAMPLE_CODEQL);
    write_fixture(
        &root,
        ".github/workflows/dependency-review.yml",
        SAMPLE_DEP_REVIEW,
    );
    write_fixture(&root, ".github/workflows/ci-release.yml", SAMPLE_RELEASE);
    root
}

#[test]
fn test_compliant_supply_chain_repo_passes_lint_workflows_in_dir() {
    let root = setup_compliant_repo("compliant");
    let wl = root.join("verification_whitelist.toml");
    assert!(lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_missing_dependabot_or_ecosystem_fails_linting() {
    let root = setup_compliant_repo("missing_dependabot");
    let wl = root.join("verification_whitelist.toml");
    let cfg = load_workflow_linter_config(&root, Some(&wl));

    fs::remove_file(root.join(".github/dependabot.yml")).unwrap();
    let err = validate_dependabot_config(&root, &cfg).expect_err("missing dependabot must fail");
    assert!(err.contains("Missing .github/dependabot.yml"), "{err}");
    assert!(!lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));

    let without_npm = r#"
version: 2
updates:
  - package-ecosystem: "cargo"
    directory: "/"
    schedule: { interval: "weekly", day: "monday", time: "06:00", timezone: "UTC" }
    cooldown: { default-days: 7 }
    open-pull-requests-limit: 4
  - package-ecosystem: "github-actions"
    directory: "/"
    schedule: { interval: "weekly", day: "tuesday", time: "06:00", timezone: "UTC" }
    cooldown: { default-days: 7 }
    open-pull-requests-limit: 2
  - package-ecosystem: "pip"
    directory: "/crates/04_bindings/oxidize_py"
    schedule: { interval: "weekly", day: "wednesday", time: "06:00", timezone: "UTC" }
    cooldown: { default-days: 7 }
    open-pull-requests-limit: 2
"#;
    write_fixture(&root, ".github/dependabot.yml", without_npm);
    let eco_err = validate_dependabot_config(&root, &cfg).expect_err("missing npm must fail");
    assert!(eco_err.contains("npm"), "{eco_err}");
    assert!(!lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_missing_or_short_dependabot_cooldown_fails_linting() {
    let root = setup_compliant_repo("bad_cooldown");
    let wl = root.join("verification_whitelist.toml");
    let cfg = load_workflow_linter_config(&root, Some(&wl));

    let short_cooldown = SAMPLE_DEPENDABOT.replace("default-days: 7", "default-days: 3");
    write_fixture(&root, ".github/dependabot.yml", &short_cooldown);
    let err = validate_dependabot_config(&root, &cfg).expect_err("short cooldown must fail");
    assert!(err.contains("below required minimum of 7 days"), "{err}");
    assert!(!lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));

    let no_cooldown = r#"
version: 2
updates:
  - package-ecosystem: "cargo"
    directory: "/"
  - package-ecosystem: "github-actions"
    directory: "/"
  - package-ecosystem: "pip"
    directory: "/crates/04_bindings/oxidize_py"
  - package-ecosystem: "npm"
    directory: "/crates/04_bindings/oxidize_wasm"
"#;
    write_fixture(&root, ".github/dependabot.yml", no_cooldown);
    let missing_err =
        validate_dependabot_config(&root, &cfg).expect_err("missing cooldown must fail");
    assert!(
        missing_err.contains("missing required cooldown"),
        "{missing_err}"
    );
    assert!(!lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_removed_or_inactive_security_workflows_fail_linting() {
    let root = setup_compliant_repo("removed_workflows");
    let wl = root.join("verification_whitelist.toml");
    let cfg = load_workflow_linter_config(&root, Some(&wl));

    fs::remove_file(root.join(".github/workflows/codeql.yml")).unwrap();
    let err = validate_required_security_workflows(&root, &cfg)
        .expect_err("removed codeql workflow must fail");
    assert!(err.contains("codeql.yml"), "{err}");
    assert!(!lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));

    write_fixture(&root, ".github/workflows/codeql.yml", SAMPLE_CODEQL);
    fs::remove_file(root.join(".github/workflows/dependency-review.yml")).unwrap();
    let dep_err = validate_required_security_workflows(&root, &cfg)
        .expect_err("removed dependency-review workflow must fail");
    assert!(dep_err.contains("dependency-review.yml"), "{dep_err}");
    assert!(!lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));

    let wrong_action = SAMPLE_DEP_REVIEW.replace(
        "actions/dependency-review-action@bbc44d14a204704ccc493733616cd1e93a0321ec",
        "actions/checkout@d23441a48e516b6c34aea4fa41551a30e30af803",
    );
    write_fixture(
        &root,
        ".github/workflows/dependency-review.yml",
        &wrong_action,
    );
    let prefix_err = validate_required_security_workflows(&root, &cfg)
        .expect_err("workflow missing required action must fail");
    assert!(
        prefix_err.contains("actions/dependency-review-action"),
        "{prefix_err}"
    );
    assert!(!lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_missing_or_oversized_dependabot_open_pr_limit_fails_linting() {
    let root = setup_compliant_repo("bad_pr_limit");
    let wl = root.join("verification_whitelist.toml");
    let cfg = load_workflow_linter_config(&root, Some(&wl));

    let oversized =
        SAMPLE_DEPENDABOT.replace("open-pull-requests-limit: 4", "open-pull-requests-limit: 5");
    write_fixture(&root, ".github/dependabot.yml", &oversized);
    let err = validate_dependabot_config(&root, &cfg).expect_err("oversized limit must fail");
    assert!(
        err.contains("exceeding maximum of 4 per ecosystem"),
        "{err}"
    );
    assert!(!lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));

    let missing_limit = SAMPLE_DEPENDABOT.replacen("    open-pull-requests-limit: 4\n", "", 1);
    write_fixture(&root, ".github/dependabot.yml", &missing_limit);
    let missing_err = validate_dependabot_config(&root, &cfg)
        .expect_err("missing open-pull-requests-limit must fail");
    assert!(
        missing_err.contains("missing required 'open-pull-requests-limit'"),
        "{missing_err}"
    );
    assert!(!lint_workflows_in_dir(
        &root.join(".github/workflows"),
        Some(&wl)
    ));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_colliding_dependabot_schedule_slots_fail_linting() {
    let root = setup_compliant_repo("slot_collision");
    let wl = root.join("verification_whitelist.toml");
    let cfg = load_workflow_linter_config(&root, Some(&wl));

    let explicit_collision = SAMPLE_DEPENDABOT.replace("day: \"tuesday\"", "day: \"monday\"");
    write_fixture(&root, ".github/dependabot.yml", &explicit_collision);
    let err =
        validate_dependabot_config(&root, &cfg).expect_err("explicit slot collision must fail");
    assert!(
        err.contains("combined open-pull-requests-limit=6")
            && err.contains("exceeding maximum of 4 per slot"),
        "{err}"
    );

    let implicit_collision = r#"
version: 2
updates:
  - package-ecosystem: "cargo"
    directory: "/"
    schedule: { interval: "WEEKLY", time: "06:00" }
    cooldown: { default-days: 7 }
    open-pull-requests-limit: 4
  - package-ecosystem: "github-actions"
    directory: "/"
    schedule: { interval: "weekly", day: " MONDAY ", time: " 06:00 ", timezone: "utc" }
    cooldown: { default-days: 7 }
    open-pull-requests-limit: 2
  - package-ecosystem: "pip"
    directory: "/crates/04_bindings/oxidize_py"
    schedule: { interval: "weekly", day: "wednesday", time: "06:00", timezone: "UTC" }
    cooldown: { default-days: 7 }
    open-pull-requests-limit: 2
  - package-ecosystem: "npm"
    directory: "/crates/04_bindings/oxidize_wasm"
    schedule: { interval: "weekly", day: "thursday", time: "06:00", timezone: "UTC" }
    cooldown: { default-days: 7 }
    open-pull-requests-limit: 2
"#;
    write_fixture(&root, ".github/dependabot.yml", implicit_collision);
    let implicit_err = validate_dependabot_config(&root, &cfg)
        .expect_err("implicit default slot collision must fail");
    assert!(
        implicit_err.contains("combined open-pull-requests-limit=6"),
        "{implicit_err}"
    );

    let shared_within_cap = SAMPLE_DEPENDABOT.replace("day: \"wednesday\"", "day: \"tuesday\"");
    write_fixture(&root, ".github/dependabot.yml", &shared_within_cap);
    assert!(validate_dependabot_config(&root, &cfg).is_ok());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn test_release_policy_enforces_environment_provenance_and_sbom_steps() {
    let root = setup_compliant_repo("release_policy");
    let wl = root.join("verification_whitelist.toml");
    let cfg = load_workflow_linter_config(&root, Some(&wl));
    assert!(validate_required_release_policies(&root, &cfg).is_ok());

    let cases = [
        (
            "    environment: { name: release }\n",
            "",
            "must declare a non-empty 'environment'",
        ),
        (
            "environment: { name: release }",
            "environment: { name: \"   \" }",
            "must declare a non-empty 'environment'",
        ),
        (
            "      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8\n",
            "",
            "actions/attest-build-provenance@",
        ),
        (
            "      - uses: anchore/sbom-action@dfcb83b97731532d72be422cbc51ee64adb6fd56\n",
            "",
            "anchore/sbom-action@",
        ),
        (
            "      - uses: actions/attest-sbom@c604332985a26aa8cf1bdc465b92731239ec6b9e\n",
            "",
            "actions/attest-sbom@",
        ),
    ];
    for (needle, replacement, expected_err) in cases {
        let mutated = SAMPLE_RELEASE.replace(needle, replacement);
        write_fixture(&root, ".github/workflows/ci-release.yml", &mutated);
        let err = validate_required_release_policies(&root, &cfg)
            .expect_err("weakened release workflow must fail");
        assert!(err.contains(expected_err), "unexpected error: {err}");
        assert!(!lint_workflows_in_dir(
            &root.join(".github/workflows"),
            Some(&wl)
        ));
    }
    let _ = fs::remove_dir_all(&root);
}
