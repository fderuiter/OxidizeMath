use super::snapshot::sync_index_snapshot;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

static SNAPSHOT_TEST_NONCE: AtomicUsize = AtomicUsize::new(0);

fn run_git(repo: &Path, args: &[&str]) {
    let status = Command::new("git")
        .current_dir(repo)
        .args(args)
        .status()
        .expect("git command failed to spawn");
    assert!(status.success(), "git {args:?} failed");
}

fn init_temp_git_repo() -> PathBuf {
    let id = SNAPSHOT_TEST_NONCE.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "xtask_snapshot_sync_test_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("src")).unwrap();
    run_git(&dir, &["init", "-q"]);
    run_git(&dir, &["config", "user.email", "test@example.com"]);
    run_git(&dir, &["config", "user.name", "Test"]);
    fs::write(dir.join("src/keep.rs"), "pub fn keep() -> i32 { 1 }\n").unwrap();
    fs::write(dir.join("src/edit.rs"), "pub fn clean() -> i32 { 2 }\n").unwrap();
    fs::write(dir.join("obsolete.md"), "# old\n").unwrap();
    run_git(&dir, &["add", "."]);
    run_git(&dir, &["commit", "-q", "-m", "initial"]);
    dir
}

#[test]
fn test_sync_index_snapshot_isolates_staged_blobs_and_preserves_warm_mtime() {
    let repo = init_temp_git_repo();
    let snap = repo.join("target/lint-staged-snapshot");
    let manifest = repo.join("target/lint-staged-snapshot.manifest");

    sync_index_snapshot(&repo, &snap, &manifest).expect("initial sync should succeed");
    let keep_mtime_before = fs::metadata(snap.join("src/keep.rs"))
        .unwrap()
        .modified()
        .unwrap();

    // Stage a clean hunk, then write invalid unstaged WIP to working tree + untracked file in snapshot
    fs::write(
        repo.join("src/edit.rs"),
        "pub fn staged_ok() -> i32 { 3 }\n",
    )
    .unwrap();
    run_git(&repo, &["add", "src/edit.rs"]);
    run_git(&repo, &["rm", "-q", "obsolete.md"]);
    fs::write(repo.join("src/edit.rs"), "BROKEN UNSTAGED SYNTAX {{{{\n").unwrap();
    fs::create_dir_all(snap.join("untracked_dir")).unwrap();
    fs::write(snap.join("untracked_dir/junk.txt"), "stale").unwrap();

    thread::sleep(Duration::from_millis(20));
    sync_index_snapshot(&repo, &snap, &manifest).expect("warm sync should succeed");

    assert_eq!(
        fs::read_to_string(snap.join("src/edit.rs")).unwrap(),
        "pub fn staged_ok() -> i32 { 3 }\n"
    );
    assert_eq!(
        fs::read_to_string(repo.join("src/edit.rs")).unwrap(),
        "BROKEN UNSTAGED SYNTAX {{{{\n"
    );
    assert!(!snap.join("obsolete.md").exists());
    assert!(!snap.join("untracked_dir").exists());
    assert!(!repo.join(".git/index.lock").exists());
    assert_eq!(
        fs::metadata(snap.join("src/keep.rs"))
            .unwrap()
            .modified()
            .unwrap(),
        keep_mtime_before,
        "Unchanged files must preserve mtime across snapshot syncs"
    );

    let _ = fs::remove_dir_all(repo);
}
