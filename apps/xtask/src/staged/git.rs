use std::path::Path;
use std::process::{Command, exit};

pub(super) fn git_lines_in(repo_root: &Path, args: &[&str]) -> Result<Vec<String>, String> {
    let output = Command::new("git")
        .current_dir(repo_root)
        .args(args)
        .output()
        .map_err(|err| {
            format!(
                "failed to execute `git {}` in {}: {err}",
                args.join(" "),
                repo_root.display()
            )
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            String::new()
        } else {
            format!(": {stderr}")
        };
        return Err(format!(
            "`git {}` failed in {} with status {}{}",
            args.join(" "),
            repo_root.display(),
            output.status,
            detail
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(|l| l.trim().replace('\\', "/"))
        .filter(|l| !l.is_empty())
        .collect())
}

pub(super) fn git_staged_paths_in(
    repo_root: &Path,
    extra_args: &[&str],
) -> Result<Vec<String>, String> {
    let mut args = vec![
        "--no-optional-locks",
        "-c",
        "core.quotepath=false",
        "diff",
        "--cached",
        "--name-only",
    ];
    args.extend_from_slice(extra_args);
    git_lines_in(repo_root, &args)
}

pub(super) fn unwrap_git_or_exit<T>(res: Result<T, String>, context: &str) -> T {
    res.unwrap_or_else(|err| {
        eprintln!("Failed to {context}: {err}");
        exit(1);
    })
}
