use super::adr_validation::{check_markdown_headings, strip_and_validate_frontmatter};
use super::tests::{commit_file, git_in_test, init_temp_repo, stage_file};
use super::{verify_records_in_dir, verify_records_in_dir_opts};
use crate::report::{self, DebtSources};
use crate::whitelist::VerifySuiteConfig;
use oxidize_traceability::traceability::AstCache;
use std::fs;
use std::path::Path;
use std::process::Command;

#[test]
fn test_workspace_gitattributes_retires_shared_merge_drivers() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gitattributes = fs::read_to_string(ws_root.join(".gitattributes")).unwrap();
    assert!(
        !gitattributes.contains("merge=union"),
        ".gitattributes must not configure merge=union on shared ADR index files"
    );
    assert!(
        !gitattributes.contains("merge=verification-cert"),
        ".gitattributes must not configure custom merge=verification-cert driver"
    );
    assert!(
        !ws_root.join("Verification_Certificate.json").exists(),
        "Volatile Verification_Certificate.json must not be tracked at repository root"
    );
    assert!(
        ws_root.join("verification_trust.json").is_file(),
        "Declarative verification_trust.json must exist at repository root"
    );
}

fn seed_parallel_conflict_repo(ws_root: &Path) -> (std::path::PathBuf, String, String, String) {
    let static_adr_readme = fs::read_to_string(ws_root.join("docs/adr/README.md")).unwrap();
    let static_docs_readme = fs::read_to_string(ws_root.join("docs/README.md")).unwrap();
    let gitattributes = fs::read_to_string(ws_root.join(".gitattributes")).unwrap();
    let trust_json = fs::read_to_string(ws_root.join("verification_trust.json")).unwrap();

    let repo = init_temp_repo();
    stage_file(&repo, ".gitattributes", &gitattributes);
    stage_file(&repo, "docs/README.md", &static_docs_readme);
    stage_file(&repo, "docs/adr/README.md", &static_adr_readme);
    stage_file(&repo, "verification_trust.json", &trust_json);
    stage_file(
        &repo,
        "verification_whitelist.toml",
        "[verify_suite]\nmin_verified_assertion_density = 0.80\nmin_total_assertion_density = 0.80\nmin_total_production_density = 0.50\nmin_verified_production_density = 0.50\n",
    );
    stage_file(
        &repo,
        "crates/pure_math/src/base.rs",
        concat!(
            "#[verified_engine::verified]\n",
            "pub fn base_norm(x: f64) -> f64 { assert!(x.is_finite()); x.abs() }\n",
            "theory_verification! { module = \"base\", test = { assert_eq!(base_norm(-2.0), 2.0); } }\n",
        ),
    );
    let base_sha = commit_file(
        &repo,
        "docs/adr/20261201-base-foundation.md",
        "# ADR 20261201: Base Foundation\n\n## Status\n\nAccepted\n",
        "seed conflict-free base",
    );
    (repo, base_sha, static_adr_readme, static_docs_readme)
}

fn assert_merged_quality_and_trust(repo: &Path, ws_root: &Path) {
    let rs_files = vec![
        repo.join("crates/pure_math/src/base.rs"),
        repo.join("crates/pure_math/src/alpha.rs"),
        repo.join("crates/pure_math/src/beta.rs"),
    ];
    let mut cache = AstCache::new();
    let metrics = report::analyze_files_with_cache(&rs_files, &mut cache);
    let cfg = VerifySuiteConfig {
        min_verified_assertion_density: 0.80,
        min_total_assertion_density: 0.80,
        min_total_production_density: 0.50,
        min_verified_production_density: 0.50,
        ..VerifySuiteConfig::default()
    };
    let eval = report::evaluate_integrity_gates(
        85.0,
        100.0,
        &metrics,
        &DebtSources {
            unverified_crates: &[],
            file_length_debt: &[],
            entropy_debt: &[],
            extra_debt: &[],
        },
        &cfg,
    );
    assert!(
        eval.report.passed,
        "Merged branches must satisfy all quality floors: {:?}",
        eval.gate_errors
    );
    let trust =
        report::trust::load_trust_manifest(&repo.join("verification_trust.json")).expect("trust");
    let ws = ws_root.to_path_buf();
    let ok = crate::with_workspace_ast_cache(move |ws_cache| {
        report::trust::verify_static_workspace_against_trust(&ws, &trust, ws_cache).is_ok()
    });
    assert!(ok);
}

fn commit_parallel_feature_branch(
    repo: &Path,
    base_sha: &str,
    branch: &str,
    rs_rel: &str,
    rs_src: &str,
    adr_rel: &str,
    adr_src: &str,
) {
    git_in_test(repo, &["checkout", "-b", branch, base_sha]);
    stage_file(repo, rs_rel, rs_src);
    let head = commit_file(repo, adr_rel, adr_src, &format!("feat: {branch}"));
    assert!(verify_records_in_dir(repo, Some(base_sha), Some(&head)));
}

#[test]
fn test_parallel_branches_with_distinct_adrs_and_rust_edits_merge_cleanly_and_verify() {
    let ws_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (repo, base_sha, static_adr_readme, static_docs_readme) =
        seed_parallel_conflict_repo(&ws_root);

    commit_parallel_feature_branch(
        &repo,
        &base_sha,
        "branch-a",
        "crates/pure_math/src/alpha.rs",
        concat!(
            "#[verified_engine::verified]\n",
            "pub fn alpha_step(x: f64) -> f64 { assert!(x.is_finite()); assert!(x >= -1e6); x + 1.0 }\n",
            "theory_verification! { module = \"alpha\", test = { assert_eq!(alpha_step(1.0), 2.0); } }\n",
        ),
        "docs/adr/20261204-alpha-solver-step.md",
        "---\nstatus: Accepted\ndate: 2026-12-04\n---\n\n# ADR 20261204: Alpha Solver Step\n\n## Status\n\nAccepted\n",
    );
    commit_parallel_feature_branch(
        &repo,
        &base_sha,
        "branch-b",
        "crates/pure_math/src/beta.rs",
        concat!(
            "#[verified_engine::verified]\n",
            "pub fn beta_scale(x: f64, s: f64) -> f64 { assert!(x.is_finite() && s.is_finite() && s > 0.0); x * s }\n",
            "theory_verification! { module = \"beta\", test = { assert_eq!(beta_scale(3.0, 2.0), 6.0); } }\n",
        ),
        "docs/adr/20261204-beta-scaling-kernel.md",
        "# ADR 20261204: Beta Scaling Kernel\n\n## Status\n\nAccepted\n",
    );

    let mt = Command::new("git")
        .current_dir(&repo)
        .args(["merge-tree", "--write-tree", "branch-a", "branch-b"])
        .output()
        .unwrap();
    assert!(
        mt.status.success(),
        "git merge-tree reported conflicts: {}",
        String::from_utf8_lossy(&mt.stdout)
    );

    git_in_test(&repo, &["checkout", "main"]);
    git_in_test(&repo, &["merge", "--ff-only", "branch-a"]);
    git_in_test(&repo, &["merge", "--no-edit", "branch-b"]);
    let merged_sha = git_in_test(&repo, &["rev-parse", "HEAD"]);

    assert_eq!(
        fs::read_to_string(repo.join("docs/adr/README.md")).unwrap(),
        static_adr_readme
    );
    assert_eq!(
        fs::read_to_string(repo.join("docs/README.md")).unwrap(),
        static_docs_readme
    );
    assert!(verify_records_in_dir(
        &repo,
        Some(&base_sha),
        Some(&merged_sha)
    ));
    assert_merged_quality_and_trust(&repo, &ws_root);
    let _ = fs::remove_dir_all(&repo);
}

#[test]
fn test_adr_validation_blocks_invalid_frontmatter_empty_status_and_readme_only_bypass() {
    assert!(strip_and_validate_frontmatter("---\nstatus: Accepted\n---\n# Title\n").is_ok());
    assert!(strip_and_validate_frontmatter("---\n---\n# Title\n").is_err());
    assert!(strip_and_validate_frontmatter("---\nstatus: Accepted\n# Unclosed\n").is_err());
    assert!(strip_and_validate_frontmatter("---\nnot_a_kv_pair\n---\n# Title\n").is_err());
    assert!(strip_and_validate_frontmatter("---\n: empty_key\n---\n# Title\n").is_err());

    // Empty `## Status` section followed immediately by another heading or EOF must fail
    assert_eq!(
        check_markdown_headings("# ADR 20261204: Empty Status\n\n## Status\n\n## Context\nBody\n"),
        (true, false)
    );
    assert_eq!(
        check_markdown_headings("# ADR 20261204: Trailing Empty Status\n\n## Status\n   \n"),
        (true, false)
    );

    let repo = init_temp_repo();
    stage_file(&repo, "docs/adr/README.md", "# ADR Guide\n");
    let base = commit_file(&repo, "README.md", "base\n", "seed adr readme");
    git_in_test(&repo, &["checkout", "-b", "feature/invalid-adr"]);

    // Touching docs/adr/README.md alone must NEVER satisfy core Rust ADR requirement
    stage_file(
        &repo,
        "crates/pure_math/src/lib.rs",
        "pub fn core(x: i32) -> i32 {\n    let a = x + 1;\n    let b = a + 2;\n    let c = b + 3;\n    c * 2\n}\n",
    );
    stage_file(&repo, "docs/adr/README.md", "# ADR Guide\nUpdated\n");
    assert!(
        !verify_records_in_dir_opts(&repo, None, None, true),
        "Editing docs/adr/README.md without a YYYYMMDD-<slug>.md ADR must fail"
    );

    // Malformed frontmatter and empty ## Status ADRs must fail closed
    for bad_adr in [
        "---\nstatus: Accepted\n# Missing closing fence\n\n## Status\n\nAccepted\n",
        "---\nbroken_frontmatter_line\n---\n# ADR\n\n## Status\n\nAccepted\n",
        "# ADR 20261204: Empty Status\n\n## Status\n\n## Decision\n\nUse X.\n",
    ] {
        stage_file(&repo, "docs/adr/20261204-bad-case.md", bad_adr);
        assert!(
            !verify_records_in_dir_opts(&repo, None, None, true),
            "Malformed ADR content must fail verification:\n{bad_adr}"
        );
    }

    let valid_head = commit_file(
        &repo,
        "docs/adr/20261204-bad-case.md",
        "---\nstatus: Accepted\n---\n\n# ADR 20261204: Valid Frontmatter\n\n## Status\n\nAccepted\n",
        "fix adr",
    );
    assert!(verify_records_in_dir(&repo, Some(&base), Some(&valid_head)));
    let _ = fs::remove_dir_all(&repo);
}
