use regex::Regex;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use walkdir::WalkDir;

fn should_visit_entry(root: &Path, entry: &walkdir::DirEntry, excluded_dirs: &[&str]) -> bool {
    if entry.depth() == 0 {
        if root.is_relative() {
            let check_path = if entry.file_type().is_dir() {
                Some(root)
            } else {
                root.parent()
            };
            if let Some(p) = check_path {
                let norm = crate::whitelist::lossy_slash_path(p);
                let trimmed = norm.trim_start_matches("./");
                if trimmed
                    .split('/')
                    .filter(|seg| !seg.is_empty() && *seg != ".")
                    .any(|seg| excluded_dirs.contains(&seg))
                {
                    return false;
                }
            }
            return true;
        }
        if entry.file_type().is_dir()
            && let Some(name) = root.file_name()
        {
            return !excluded_dirs.contains(&name.to_string_lossy().as_ref());
        }
        return true;
    }
    if entry.file_type().is_dir() {
        return !excluded_dirs.contains(&entry.file_name().to_string_lossy().as_ref());
    }
    true
}

/// Collects sorted source file paths matching `extensions` across `roots`, skipping `excluded_dirs`.
pub(crate) fn collect_files_by_extensions<P: AsRef<Path>>(
    roots: &[P],
    extensions: &[&str],
    excluded_dirs: &[&str],
) -> Vec<PathBuf> {
    let mut matched_files = Vec::new();
    for root_ref in roots {
        let root = root_ref.as_ref();
        if !root.exists() {
            continue;
        }
        for entry in WalkDir::new(root)
            .into_iter()
            .filter_entry(|e| should_visit_entry(root, e, excluded_dirs))
            .filter_map(Result::ok)
        {
            if entry.file_type().is_file()
                && entry
                    .path()
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| extensions.contains(&ext))
            {
                matched_files.push(entry.path().to_path_buf());
            }
        }
    }
    matched_files.sort();
    matched_files
}

/// Collects sorted `.rs` file paths across `roots`, skipping any directories in `excluded_dirs`.
pub(crate) fn collect_rs_files_filtered<P: AsRef<Path>>(
    roots: &[P],
    excluded_dirs: &[&str],
) -> Vec<PathBuf> {
    collect_files_by_extensions(roots, &["rs"], excluded_dirs)
}

pub const FILE_LENGTH_WARN_LINES: usize = 450;
pub const FILE_LENGTH_MAX_LINES: usize = 500;
pub const FILE_LENGTH_EXTENSIONS: &[&str] = &["rs", "js", "mjs", "html", "css", "py", "sh"];
pub const FILE_LENGTH_EXCLUDED_DIRS: &[&str] =
    &["target", "egui_plot", "dist", "node_modules", "__pycache__"];

pub fn is_file_length_tracked_path(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| FILE_LENGTH_EXTENSIONS.contains(&ext))
}

pub fn default_file_length_targets(members: &[String]) -> Vec<String> {
    let mut targets = members.to_vec();
    if !targets.iter().any(|t| t == "scripts") {
        targets.push("scripts".to_string());
    }
    targets
}

pub fn check_file_lengths_with_warnings(
    members: &[String],
    warn_threshold: usize,
) -> (Vec<String>, Vec<String>) {
    let mut exceeding = Vec::new();
    let mut warnings = Vec::new();

    for path in
        collect_files_by_extensions(members, FILE_LENGTH_EXTENSIONS, FILE_LENGTH_EXCLUDED_DIRS)
    {
        if let Ok(content) = fs::read_to_string(&path) {
            let lines = content.lines().count();
            if lines > FILE_LENGTH_MAX_LINES {
                exceeding.push(format!(
                    "File length violation: {} ({} lines)",
                    path.display(),
                    lines
                ));
            } else if lines >= warn_threshold {
                warnings.push(format!(
                    "WARN: File approaching {FILE_LENGTH_MAX_LINES}-line ceiling: {} ({} lines; consider splitting or moving #[cfg(test)] to a sibling tests.rs)",
                    path.display(),
                    lines
                ));
            }
        }
    }
    (exceeding, warnings)
}

pub fn check_file_lengths(members: &[String]) -> Vec<String> {
    check_file_lengths_with_warnings(members, usize::MAX).0
}

pub fn check_staged_duplicates() {
    let output = Command::new("git")
        .args(["diff", "--cached", "--no-color"])
        .output()
        .expect("Failed to run git diff --cached");

    if !output.status.success() {
        return;
    }

    let diff = String::from_utf8_lossy(&output.stdout);
    let mut current_file = String::new();
    let mut warnings = Vec::new();

    let trait_re = Regex::new(r"trait\s+\w*(Solver|Integrator)").unwrap();
    let proj_re =
        Regex::new(r"(fovy|aspect|projection|look_at|Perspective|matrix element)").unwrap();

    for line in diff.lines() {
        if let Some(stripped) = line.strip_prefix("+++ b/") {
            current_file = stripped.to_string();
        } else if line.starts_with('+') && !line.starts_with("+++") {
            let content = &line[1..];
            if trait_re.is_match(content) {
                warnings.push(format!("File {}: Possible duplicated mathematical trait detected: '{}'. Consider reusing existing utilities.", current_file, content.trim()));
            }
            if proj_re.is_match(content) {
                warnings.push(format!("File {}: Possible duplicated camera/projection logic detected: '{}'. Consider consolidating.", current_file, content.trim()));
            }
        }
    }

    if !warnings.is_empty() {
        println!("=== Code Duplication Warnings ===");
        for w in warnings {
            println!("WARN: {}", w);
        }
        println!(
            "Please verify you are not duplicating existing utilities in pure_math or math_commons."
        );
        println!("These warnings are non-blocking.");
    }
}

#[cfg(test)]
pub(crate) mod test_utils {
    use std::fs;
    use std::ops::Deref;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEMP_DIR_COUNTER: AtomicUsize = AtomicUsize::new(0);

    pub(crate) fn create_temp_test_dir(prefix: &str) -> PathBuf {
        let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("{}_{}_{}", prefix, std::process::id(), id));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    pub(crate) struct TempTestDir(PathBuf);

    impl TempTestDir {
        pub(crate) fn new(prefix: &str) -> Self {
            Self(create_temp_test_dir(prefix))
        }
    }

    impl Deref for TempTestDir {
        type Target = Path;

        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    pub(crate) struct CurrentDirGuard(pub(crate) PathBuf);

    impl Drop for CurrentDirGuard {
        fn drop(&mut self) {
            let _ = std::env::set_current_dir(&self.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_check_file_lengths() {
        let _lock = crate::DIR_LOCK.lock().unwrap();
        let members = vec!["crates/01_pure/pure_math".to_string()];
        let violations = check_file_lengths(&members);
        // files should not exceed 500 lines limit in pure_math
        assert!(violations.is_empty(), "Violations: {:?}", violations);
    }

    #[test]
    fn test_check_staged_duplicates_run() {
        let _lock = crate::DIR_LOCK.lock().unwrap();
        // Should execute git diff without panic
        check_staged_duplicates();
    }

    #[test]
    fn test_collect_rs_files_filtered_excludes_and_sorts() {
        let dir = test_utils::TempTestDir::new("test_rs_walker");
        for rel in [
            "src/z.rs",
            "src/a.rs",
            "src/notes.md",
            "target/gen.rs",
            ".git/hook.rs",
            "egui_plot/plot.rs",
        ] {
            let p = dir.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, "pub fn item() {}\n").unwrap();
        }

        let report_set = collect_rs_files_filtered(
            &[&*dir, &dir.join("missing")],
            &["target", ".git", "egui_plot"],
        );
        assert_eq!(report_set, vec![dir.join("src/a.rs"), dir.join("src/z.rs")]);

        let utils_set = collect_rs_files_filtered(&[&*dir], &["target", "egui_plot"]);
        assert_eq!(
            utils_set,
            vec![
                dir.join(".git/hook.rs"),
                dir.join("src/a.rs"),
                dir.join("src/z.rs")
            ]
        );
    }

    #[test]
    fn test_check_file_lengths_enforces_js_and_ignores_dist() {
        let dir = test_utils::TempTestDir::new("test_js_lengths");
        let long_js = "const x = 1;\n".repeat(501);
        fs::write(dir.join("too_long.js"), &long_js).unwrap();
        fs::create_dir_all(dir.join("dist")).unwrap();
        fs::write(dir.join("dist/bundled.js"), &long_js).unwrap();

        let members = vec![dir.to_string_lossy().to_string()];
        let violations = check_file_lengths(&members);
        assert_eq!(violations.len(), 1);
        assert!(violations[0].contains("too_long.js"));
    }

    #[test]
    fn test_check_file_lengths_enforces_html_and_css_and_ignores_dist() {
        let dir = test_utils::TempTestDir::new("test_web_shell_lengths");
        let long_html = "<div></div>\n".repeat(501);
        let long_css = ".x { color: red; }\n".repeat(501);
        fs::write(dir.join("too_long.html"), &long_html).unwrap();
        fs::write(dir.join("too_long.css"), &long_css).unwrap();
        fs::create_dir_all(dir.join("dist")).unwrap();
        fs::write(dir.join("dist/index.html"), &long_html).unwrap();
        fs::write(dir.join("dist/shell.css"), &long_css).unwrap();

        let members = vec![dir.to_string_lossy().to_string()];
        let violations = check_file_lengths(&members);
        assert_eq!(violations.len(), 2, "Violations: {:?}", violations);
        assert!(violations.iter().any(|v| v.contains("too_long.html")));
        assert!(violations.iter().any(|v| v.contains("too_long.css")));
    }

    #[test]
    fn test_check_file_lengths_enforces_py_sh_mjs_and_ignores_pycache() {
        let dir = test_utils::TempTestDir::new("test_script_lengths");
        let long_py = "x = 1\n".repeat(501);
        let long_sh = "echo ok\n".repeat(501);
        let long_mjs = "const x = 1;\n".repeat(501);
        fs::write(dir.join("too_long.py"), &long_py).unwrap();
        fs::write(dir.join("too_long.sh"), &long_sh).unwrap();
        fs::write(dir.join("too_long.mjs"), &long_mjs).unwrap();
        fs::create_dir_all(dir.join("__pycache__")).unwrap();
        fs::write(dir.join("__pycache__/cached.py"), &long_py).unwrap();

        let members = vec![dir.to_string_lossy().to_string()];
        let violations = check_file_lengths(&members);
        assert_eq!(violations.len(), 3, "Violations: {:?}", violations);
        assert!(violations.iter().any(|v| v.contains("too_long.py")));
        assert!(violations.iter().any(|v| v.contains("too_long.sh")));
        assert!(violations.iter().any(|v| v.contains("too_long.mjs")));
        assert!(!violations.iter().any(|v| v.contains("__pycache__")));
    }

    #[test]
    fn test_check_file_lengths_with_warnings_warns_at_450_for_scripts() {
        let dir = test_utils::TempTestDir::new("test_script_warn_lengths");
        fs::write(dir.join("approaching.py"), "x = 1\n".repeat(450)).unwrap();
        fs::write(dir.join("short.sh"), "echo ok\n".repeat(100)).unwrap();

        let targets = vec![dir.to_string_lossy().to_string()];
        let (violations, warnings) =
            check_file_lengths_with_warnings(&targets, FILE_LENGTH_WARN_LINES);
        assert!(violations.is_empty(), "Violations: {:?}", violations);
        assert_eq!(warnings.len(), 1, "Warnings: {:?}", warnings);
        assert!(warnings[0].contains("approaching.py"));
    }
}
