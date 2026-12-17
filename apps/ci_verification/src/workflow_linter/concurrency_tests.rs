use super::concurrency::analyze_and_render_template;
use super::concurrency_eval::{PushSimContext, SimEvent};
use super::*;

fn check_concurrency(content: &str) -> Result<(), String> {
    let yaml: Value =
        serde_saphyr::from_str(content).map_err(|e| format!("Invalid YAML syntax: {e}"))?;
    validate_concurrency_block(&yaml)
}

#[test]
fn test_accepts_ref_scoped_concurrency_and_pure_validation_push_cancel() {
    for valid_yaml in [
        r#"
name: Rust CI
concurrency:
  group: ${{ github.workflow }}-${{ github.event_name == 'pull_request' && format('pr-{0}', github.event.pull_request.number || github.ref) || format('{0}-{1}', github.event_name, github.ref) }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}
on:
  push:
    branches: [ "main", "master" ]
    tags: [ "v*" ]
  pull_request:
    branches: [ "main", "master" ]
  merge_group:
    branches: [ "main", "master" ]
  workflow_dispatch:
  schedule:
    - cron: "17 7 * * *"
jobs:
  deploy-pages:
    uses: ./.github/workflows/ci-pages.yml
"#,
        r#"
name: CodeQL
concurrency:
  group: codeql-${{ github.workflow }}-${{ github.event_name == 'pull_request' && format('pr-{0}', github.event.pull_request.number || github.ref) || format('{0}-{1}', github.event_name, github.ref) }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' || github.event_name == 'push' }}
on:
  push:
    branches: [ "main", "master" ]
  pull_request:
    branches: [ "main", "master" ]
  schedule:
    - cron: "17 4 * * 1"
  workflow_dispatch:
jobs:
  analyze:
    runs-on: ubuntu-latest
    permissions:
      actions: read
      contents: read
      security-events: write
"#,
        r#"
name: Wildcard Validation
concurrency:
  group: ${{ github.workflow }}-${{ github.event_name }}-${{ github.ref }}
  cancel-in-progress: ${{ github.event_name == 'push' }}
on:
  push:
    branches: [ "main", "release/*", "!release/*-wip" ]
jobs:
  check:
    runs-on: ubuntu-latest
    permissions: { contents: read }
"#,
    ] {
        assert_eq!(
            check_concurrency(valid_yaml),
            Ok(()),
            "expected valid workflow concurrency for:\n{valid_yaml}"
        );
    }
}

#[test]
fn test_rejects_run_id_sha_static_and_colliding_push_groups() {
    for bad_group in [
        "${{ github.workflow }}-${{ github.event_name == 'pull_request' && format('pr-{0}', github.event.pull_request.number || github.ref) || github.run_id }}",
        "${{ github.workflow }}-${{ github.ref }}-${{ github.run_id }}",
        "${{ github.workflow }}-${{ github.ref }}-${{ github.sha }}",
        "${{ github.workflow }}-${{ github.event.pull_request.number }}",
        "static-ci-group",
    ] {
        let wf = format!(
            "name: CI\nconcurrency:\n  group: {bad_group}\n  cancel-in-progress: false\non:\n  push:\n    branches: [\"main\", \"master\"]\n"
        );
        let err =
            check_concurrency(&wf).expect_err(&format!("expected failure for group: {bad_group}"));
        assert!(err.contains("concurrency"), "unexpected error: {err}");
    }

    let colliding_schedule = r#"
name: Colliding Schedule
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: false
on:
  push:
    branches: [ "main" ]
  schedule:
    - cron: "0 0 * * *"
"#;
    let err =
        check_concurrency(colliding_schedule).expect_err("schedule must not collide with push");
    assert!(err.contains("collides"), "unexpected error: {err}");
}

#[test]
fn test_deploy_aware_cancel_rules_on_push_schedule_and_dispatch() {
    for (label, job_block) in [
        ("environment block", "    environment: github-pages\n"),
        ("pages write", "    permissions: { pages: write }\n"),
        ("contents write", "    permissions: { contents: write }\n"),
        ("id-token write", "    permissions: { id-token: write }\n"),
        (
            "ci-pages reusable",
            "    uses: ./.github/workflows/ci-pages.yml\n",
        ),
        (
            "ci-release reusable",
            "    uses: ./.github/workflows/ci-release.yml\n",
        ),
    ] {
        let wf = format!(
            "name: Deploy\nconcurrency:\n  group: ${{{{ github.workflow }}}}-${{{{ github.event_name }}}}-${{{{ github.ref }}}}\n  cancel-in-progress: ${{{{ github.event_name == 'push' }}}}\non:\n  push:\n    branches: [\"main\"]\njobs:\n  deploy:\n{job_block}"
        );
        let err = check_concurrency(&wf).expect_err(&format!("expected rejection for {label}"));
        assert!(err.contains("cancel-in-progress"), "case '{label}': {err}");
    }

    for (label, extra_trigger) in [
        (
            "schedule cancel",
            "  schedule:\n    - cron: \"0 0 * * *\"\n",
        ),
        ("workflow_dispatch cancel", "  workflow_dispatch:\n"),
    ] {
        let wf = format!(
            "name: Validation\nconcurrency:\n  group: ${{{{ github.workflow }}}}-${{{{ github.event_name }}}}-${{{{ github.ref }}}}\n  cancel-in-progress: true\non:\n  push:\n    branches: [\"main\"]\n{extra_trigger}jobs:\n  check:\n    runs-on: ubuntu-latest\n    permissions: {{ contents: read }}\n"
        );
        let err = check_concurrency(&wf).expect_err(&format!("expected rejection for {label}"));
        assert!(err.contains("cancel-in-progress"), "case '{label}': {err}");
    }
}

#[test]
fn test_validates_job_level_pages_lock_and_rejects_invalid_job_concurrency() {
    let valid_pages = r#"
name: CI With Pages Lock
concurrency:
  group: ${{ github.workflow }}-${{ github.event_name == 'pull_request' && format('pr-{0}', github.event.pull_request.number || github.ref) || format('{0}-{1}', github.event_name, github.ref) }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}
on:
  push:
    branches: [ "main", "master" ]
  pull_request:
    branches: [ "main", "master" ]
jobs:
  deploy-pages:
    if: github.ref == 'refs/heads/main' && (github.event_name == 'push' || github.event_name == 'workflow_dispatch')
    runs-on: ubuntu-latest
    timeout-minutes: 10
    environment: github-pages
    concurrency:
      group: pages
      cancel-in-progress: false
  pr-preview:
    if: github.event_name == 'pull_request'
    runs-on: ubuntu-latest
    timeout-minutes: 10
    concurrency:
      group: preview-${{ github.ref }}
      cancel-in-progress: true
"#;
    assert_eq!(check_concurrency(valid_pages), Ok(()));

    for (label, bad_job_conc, expected_msg) in [
        (
            "pages canceling main",
            "group: pages\n      cancel-in-progress: true",
            "Job 'deploy-pages'",
        ),
        (
            "job run_id on main",
            "group: pages-${{ github.run_id }}\n      cancel-in-progress: false",
            "Job 'deploy-pages'",
        ),
        ("job missing group", "cancel-in-progress: false", "group"),
        ("job empty group", "group: \"   \"", "empty"),
        (
            "job invalid cancel type",
            "group: pages\n      cancel-in-progress: 123",
            "cancel-in-progress",
        ),
        (
            "job unknown key",
            "group: pages\n      extra-key: true",
            "extra-key",
        ),
    ] {
        let wf = format!(
            "name: Bad Job\nconcurrency:\n  group: ${{{{ github.workflow }}}}-${{{{ github.event_name }}}}-${{{{ github.ref }}}}\n  cancel-in-progress: false\non:\n  push:\n    branches: [\"main\"]\njobs:\n  deploy-pages:\n    runs-on: ubuntu-latest\n    environment: github-pages\n    concurrency:\n      {bad_job_conc}\n"
        );
        let err = check_concurrency(&wf).expect_err(&format!("expected failure for {label}"));
        assert!(err.contains(expected_msg), "case '{label}': {err}");
    }
}

fn read_workflow_group(rel_path: &str) -> String {
    let path = crate::resolve_workspace_path(rel_path);
    let content = fs::read_to_string(&path).expect("workflow should be readable");
    let yaml: Value = serde_saphyr::from_str(&content).expect("valid workflow YAML");
    assert_eq!(validate_concurrency_block(&yaml), Ok(()));
    yaml["concurrency"]["group"]
        .as_str()
        .expect("group string")
        .to_string()
}

#[test]
fn test_simulates_ci_event_isolation_and_repo_lint() {
    let ci_group = read_workflow_group(".github/workflows/ci.yml");
    let render = |ctx: PushSimContext<'_>| {
        analyze_and_render_template(&ci_group, Some(&ctx))
            .expect("group should render")
            .0
    };
    let push_a = render(PushSimContext::for_event(SimEvent::PushBranch("main")));
    let push_b = render(
        PushSimContext::for_event(SimEvent::PushBranch("main"))
            .with_run("2002", "2222222222222222222222222222222222222222"),
    );
    let tag_g = render(PushSimContext::for_event(SimEvent::PushTag("v1.0.0")));
    let mg_g = render(PushSimContext::for_event(SimEvent::MergeGroup("main")));
    let sched_g = render(PushSimContext::for_event(SimEvent::Schedule("main")));

    assert_eq!(push_a, push_b);
    assert_ne!(push_a, tag_g);
    assert_ne!(push_a, mg_g);
    assert_ne!(push_a, sched_g);
    assert_ne!(tag_g, sched_g);
    assert!(
        lint_workflows(),
        "Repository workflows must pass lint_workflows()"
    );
}

#[test]
fn test_simulates_ci_artifacts_mode_isolation() {
    let artifacts_group = read_workflow_group(".github/workflows/ci-artifacts.yml");
    let render_mode = |mode: &str| {
        analyze_and_render_template(
            &artifacts_group,
            Some(
                &PushSimContext::for_event(SimEvent::PushBranch("main"))
                    .with_inputs(&[("mode", mode)]),
            ),
        )
        .expect("artifacts group should render")
        .0
    };
    assert_ne!(render_mode("compile-papers"), render_mode("package"));
}
