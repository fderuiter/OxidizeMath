use super::supply_chain::validate_required_release_policies;
use super::{load_workflow_linter_config, validate_permissions_with_exceptions};
use serde_json::{Map, Value};
use std::fs;
use std::path::Path;

const RELEASE_CUT_REL: &str = ".github/workflows/release-cut.yml";
const CREATE_APP_TOKEN_PREFIX: &str = "actions/create-github-app-token@";
const MINTED_TOKEN_EXPR: &str = "${{ steps.release-app-token.outputs.token }}";

fn load_release_cut(root: &Path) -> (String, Value) {
    let raw = fs::read_to_string(root.join(RELEASE_CUT_REL))
        .unwrap_or_else(|e| panic!("failed to read {RELEASE_CUT_REL}: {e}"))
        .replace("\r\n", "\n");
    let yaml: Value = serde_saphyr::from_str(&raw)
        .unwrap_or_else(|e| panic!("failed to parse {RELEASE_CUT_REL} as YAML: {e}"));
    (raw, yaml)
}

fn job_map<'a>(yaml: &'a Value, job_id: &str) -> &'a Map<String, Value> {
    yaml.get("jobs")
        .and_then(Value::as_object)
        .and_then(|jobs| jobs.get(job_id))
        .and_then(Value::as_object)
        .unwrap_or_else(|| panic!("{RELEASE_CUT_REL} missing job '{job_id}'"))
}

fn job_steps<'a>(job: &'a Map<String, Value>, job_id: &str) -> &'a [Value] {
    job.get("steps")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_else(|| panic!("{RELEASE_CUT_REL} job '{job_id}' missing steps"))
}

fn assert_release_cut_root_contract(raw: &str, yaml: &Value) -> Result<(), String> {
    if raw.contains("secrets.GITHUB_TOKEN") {
        return Err("release-cut.yml must never reference secrets.GITHUB_TOKEN".to_string());
    }
    let root_perms = yaml.get("permissions").and_then(Value::as_object);
    if root_perms.is_none_or(|m| !m.is_empty()) {
        return Err("release-cut.yml must declare top-level permissions: {}".to_string());
    }
    let cancel = yaml
        .get("concurrency")
        .and_then(|c| c.get("cancel-in-progress"))
        .and_then(Value::as_bool);
    if cancel != Some(false) {
        return Err("release-cut.yml must keep concurrency.cancel-in-progress: false".to_string());
    }
    Ok(())
}

fn assert_checkout_and_validation_steps(
    steps: &[Value],
    job_id: &str,
) -> Result<(usize, usize), String> {
    let checkout = steps
        .first()
        .ok_or_else(|| format!("{job_id} missing checkout step"))?;
    let checkout_uses = checkout.get("uses").and_then(Value::as_str).unwrap_or("");
    if !checkout_uses.starts_with("actions/checkout@") {
        return Err(format!("{job_id} first step must be actions/checkout"));
    }
    let persist = checkout
        .get("with")
        .and_then(|w| w.get("persist-credentials"))
        .and_then(Value::as_bool);
    if persist != Some(false) {
        return Err(format!(
            "{job_id} checkout must preserve persist-credentials: false"
        ));
    }

    let validate_idx = steps
        .iter()
        .position(|s| {
            let env = s.get("env").and_then(Value::as_object);
            let has_id = env
                .and_then(|e| e.get("RELEASE_CUT_APP_ID"))
                .and_then(Value::as_str)
                == Some("${{ vars.RELEASE_CUT_APP_ID }}");
            let has_key = env
                .and_then(|e| e.get("RELEASE_CUT_APP_PRIVATE_KEY"))
                .and_then(Value::as_str)
                == Some("${{ secrets.RELEASE_CUT_APP_PRIVATE_KEY }}");
            let exits_nonzero = s
                .get("run")
                .and_then(Value::as_str)
                .is_some_and(|r| r.contains("exit 1"));
            has_id && has_key && exits_nonzero
        })
        .ok_or_else(|| format!("{job_id} missing fail-closed GitHub App credential check"))?;

    let mint_idx = steps
        .iter()
        .position(|s| {
            s.get("uses")
                .and_then(Value::as_str)
                .is_some_and(|u| u.starts_with(CREATE_APP_TOKEN_PREFIX))
        })
        .ok_or_else(|| format!("{job_id} missing {CREATE_APP_TOKEN_PREFIX} step"))?;

    if validate_idx >= mint_idx {
        return Err(format!(
            "{job_id} must validate credentials before minting GitHub App token"
        ));
    }
    Ok((validate_idx, mint_idx))
}

fn assert_token_mint_step(
    mint_step: &Value,
    job_id: &str,
    expect_pr_write: bool,
) -> Result<(), String> {
    if mint_step.get("id").and_then(Value::as_str) != Some("release-app-token") {
        return Err(format!(
            "{job_id} token step must have id 'release-app-token'"
        ));
    }
    let with = mint_step
        .get("with")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{job_id} token step missing 'with' block"))?;
    for (key, expected) in [
        ("app-id", "${{ vars.RELEASE_CUT_APP_ID }}"),
        ("private-key", "${{ secrets.RELEASE_CUT_APP_PRIVATE_KEY }}"),
        ("owner", "${{ github.repository_owner }}"),
        ("repositories", "${{ github.event.repository.name }}"),
        ("permission-contents", "write"),
    ] {
        if with.get(key).and_then(Value::as_str) != Some(expected) {
            return Err(format!("{job_id} token step must set {key}: {expected}"));
        }
    }
    let pr_perm = with.get("permission-pull-requests").and_then(Value::as_str);
    let expected_pr = expect_pr_write.then_some("write");
    if pr_perm != expected_pr {
        return Err(format!(
            "{job_id} permission-pull-requests mismatch: expected {expected_pr:?}, got {pr_perm:?}"
        ));
    }
    Ok(())
}

fn assert_release_cut_job_contract(
    yaml: &Value,
    job_id: &str,
    expect_pr_write: bool,
    expect_release_env: bool,
) -> Result<(), String> {
    let job = job_map(yaml, job_id);
    let perms = job
        .get("permissions")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{job_id} missing permissions mapping"))?;
    if perms.len() != 1 || perms.get("contents").and_then(Value::as_str) != Some("read") {
        return Err(format!(
            "{job_id} must restrict GITHUB_TOKEN permissions to {{ contents: read }}"
        ));
    }
    if expect_release_env {
        let env_name = job
            .get("environment")
            .and_then(|e| e.get("name"))
            .and_then(Value::as_str);
        if env_name != Some("release") {
            return Err(format!("{job_id} must target environment 'release'"));
        }
    }

    let steps = job_steps(job, job_id);
    let (_, mint_idx) = assert_checkout_and_validation_steps(steps, job_id)?;
    assert_token_mint_step(&steps[mint_idx], job_id, expect_pr_write)?;

    let cut_step = steps
        .iter()
        .find(|s| {
            s.get("run")
                .and_then(Value::as_str)
                .is_some_and(|r| r.contains("scripts/ci/release_cut.sh"))
        })
        .ok_or_else(|| format!("{job_id} missing scripts/ci/release_cut.sh step"))?;
    let cut_env = cut_step
        .get("env")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("{job_id} release_cut.sh step missing env"))?;
    for key in ["GH_TOKEN", "GITHUB_TOKEN"] {
        if cut_env.get(key).and_then(Value::as_str) != Some(MINTED_TOKEN_EXPR) {
            return Err(format!(
                "{job_id} release_cut.sh must bind {key} to {MINTED_TOKEN_EXPR}"
            ));
        }
    }
    Ok(())
}

#[test]
fn test_release_cut_workflow_uses_scoped_github_app_tokens() {
    let root = crate::workspace_root_dir();
    let (raw, yaml) = load_release_cut(&root);

    assert_release_cut_root_contract(&raw, &yaml).expect("root release-cut contract failed");
    assert_release_cut_job_contract(&yaml, "prepare-release-pr", true, false)
        .expect("prepare-release-pr contract failed");
    assert_release_cut_job_contract(&yaml, "tag-release", false, true)
        .expect("tag-release contract failed");

    let cfg = load_workflow_linter_config(&root, None);
    assert!(
        !cfg.exceptions
            .iter()
            .any(|e| e.workflow.ends_with("release-cut.yml")),
        "verification_whitelist.toml must not keep GITHUB_TOKEN write exceptions for release-cut.yml"
    );
    validate_permissions_with_exceptions(&yaml, Some(&root.join(RELEASE_CUT_REL)), &cfg.exceptions)
        .expect("release-cut.yml permissions must pass without write exceptions");
    validate_required_release_policies(&root, &cfg)
        .expect("required_release_policies must pass for release-cut.yml");
}

#[test]
fn test_release_cut_contract_rejects_github_token_and_weakened_controls() {
    let root = crate::workspace_root_dir();
    let (raw, _) = load_release_cut(&root);
    let cfg = load_workflow_linter_config(&root, None);

    let with_default_token = raw.replacen(MINTED_TOKEN_EXPR, "${{ secrets.GITHUB_TOKEN }}", 1);
    let with_default_yaml: Value = serde_saphyr::from_str(&with_default_token).unwrap();
    assert!(assert_release_cut_root_contract(&with_default_token, &with_default_yaml).is_err());
    assert!(
        assert_release_cut_job_contract(&with_default_yaml, "prepare-release-pr", true, false)
            .is_err()
    );

    let with_persisted_creds =
        raw.replacen("persist-credentials: false", "persist-credentials: true", 1);
    let with_persisted_yaml: Value = serde_saphyr::from_str(&with_persisted_creds).unwrap();
    assert!(
        assert_release_cut_job_contract(&with_persisted_yaml, "prepare-release-pr", true, false)
            .is_err()
    );

    let with_cancel_true = raw.replace("cancel-in-progress: false", "cancel-in-progress: true");
    let with_cancel_yaml: Value = serde_saphyr::from_str(&with_cancel_true).unwrap();
    assert!(assert_release_cut_root_contract(&with_cancel_true, &with_cancel_yaml).is_err());

    let with_write_perm = raw.replacen(
        "permissions: { contents: read }",
        "permissions: { contents: write }",
        1,
    );
    let with_write_yaml: Value = serde_saphyr::from_str(&with_write_perm).unwrap();
    assert!(
        validate_permissions_with_exceptions(
            &with_write_yaml,
            Some(&root.join(RELEASE_CUT_REL)),
            &cfg.exceptions,
        )
        .is_err()
    );
}
