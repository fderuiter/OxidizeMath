use super::tests::{commit_file, git_in_test, init_temp_repo, stage_file};
use super::{verify_records_in_dir, verify_records_in_dir_opts};
use std::fs;

const ADR_BASE: &str = "# ADR 20261201: Base Decision\n\n## Status\n\nAccepted\n";
const ADR_ALPHA: &str = "# ADR 20261202: Alpha `#[verified]` Gate\n\n## Status\n\nAccepted\n";
const ADR_BETA: &str = "# ADR 20261202: Beta Sharding\n\n## Status\n\nAccepted\n";

#[test]
fn test_adr_index_rejects_broken_and_duplicate_links_and_cannot_bypass_dated_adr() {
    let dir = init_temp_repo();
    commit_file(&dir, "docs/adr/20261201-base.md", ADR_BASE, "seed adr");
    let base = commit_file(
        &dir,
        "docs/adr/README.md",
        "# ADRs\n\n- [ADR 20261201: Base](20261201-base.md)\n",
        "seed adr index",
    );
    git_in_test(&dir, &["checkout", "-b", "feature/adr-index-checks"]);

    stage_file(&dir, "crates/pure_math/src/lib.rs", "pub fn calc() {}\n");
    stage_file(
        &dir,
        "docs/adr/README.md",
        "# ADRs\n\n- [ADR 20261201: Base Updated](20261201-base.md)\n",
    );
    assert!(
        !verify_records_in_dir_opts(&dir, None, None, true),
        "Editing docs/adr/README.md alone must not satisfy core ADR requirement"
    );

    stage_file(&dir, "docs/adr/20261202-alpha.md", ADR_ALPHA);
    stage_file(
        &dir,
        "docs/adr/README.md",
        "# ADRs\n\n- [ADR 20261201: Base](20261201-base.md)\n- [ADR 20261202: Missing](20261202-missing.md)\n",
    );
    assert!(!verify_records_in_dir_opts(&dir, None, None, true));

    stage_file(
        &dir,
        "docs/adr/README.md",
        "# ADRs\n\n- [ADR 20261201: Base](20261201-base.md)\n- [ADR 20261201: Dup](20261201-base.md)\n",
    );
    assert!(!verify_records_in_dir_opts(&dir, None, None, true));

    stage_file(
        &dir,
        "docs/adr/README.md",
        "# ADRs\n\n- [ADR 20261201: Base](20261201-base.md)\n- [ADR 20261202: Alpha `#[verified]` Gate](20261202-alpha.md)\n",
    );
    assert!(verify_records_in_dir_opts(&dir, None, None, true));
    git_in_test(&dir, &["commit", "-m", "valid adr and index"]);
    let head = git_in_test(&dir, &["rev-parse", "HEAD"]);
    assert!(verify_records_in_dir(&dir, Some(&base), Some(&head)));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_gitattributes_union_merge_resolves_concurrent_adr_index_appends() {
    let dir = init_temp_repo();
    commit_file(
        &dir,
        ".gitattributes",
        "* text=auto eol=lf\ndocs/adr/README.md merge=union\n",
        "add gitattributes",
    );
    commit_file(&dir, "docs/adr/20261201-base.md", ADR_BASE, "seed base adr");
    let base_index = "# ADRs\n\n- [ADR 20261201: Base](20261201-base.md)\n";
    commit_file(&dir, "docs/adr/README.md", base_index, "seed index");

    git_in_test(&dir, &["checkout", "-b", "feat/alpha"]);
    stage_file(&dir, "crates/pure_math/src/lib.rs", "pub fn alpha() {}\n");
    stage_file(&dir, "docs/adr/20261202-alpha.md", ADR_ALPHA);
    commit_file(
        &dir,
        "docs/adr/README.md",
        &format!("{base_index}- [ADR 20261202: Alpha](20261202-alpha.md)\n"),
        "feat alpha",
    );

    git_in_test(&dir, &["checkout", "main"]);
    stage_file(&dir, "crates/domain_ai/src/lib.rs", "pub fn beta() {}\n");
    stage_file(&dir, "docs/adr/20261202-beta.md", ADR_BETA);
    let main_head = commit_file(
        &dir,
        "docs/adr/README.md",
        &format!("{base_index}- [ADR 20261202: Beta](20261202-beta.md)\n"),
        "main beta",
    );

    git_in_test(&dir, &["checkout", "feat/alpha"]);
    git_in_test(&dir, &["merge", "--no-edit", "main"]);
    let merged_head = git_in_test(&dir, &["rev-parse", "HEAD"]);
    let merged_index = fs::read_to_string(dir.join("docs/adr/README.md")).unwrap();
    assert!(merged_index.contains("20261202-alpha.md"));
    assert!(merged_index.contains("20261202-beta.md"));
    assert!(verify_records_in_dir(
        &dir,
        Some(&main_head),
        Some(&merged_head)
    ));

    let _ = fs::remove_dir_all(&dir);
}
