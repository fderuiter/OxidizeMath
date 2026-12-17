use regex::Regex;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use walkdir::WalkDir;

fn should_visit_entry(root: &Path, entry: &walkdir::DirEntry, excluded_dirs: &[&str]) -> bool {
    if entry.depth() == 0 {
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
pub const INLINE_TEST_MAX_LINES: usize = 400;
pub const FILE_LENGTH_EXTENSIONS: &[&str] = &["rs", "js", "mjs", "html", "css", "py", "sh"];
pub const FILE_LENGTH_EXCLUDED_DIRS: &[&str] = &["target", "dist", "node_modules", "__pycache__"];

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

fn check_raw_file_length(
    path: &Path,
    lines: usize,
    warn_threshold: usize,
    exceeding: &mut Vec<String>,
    warnings: &mut Vec<String>,
) {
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

fn count_split_rust_lines(total_lines: usize, ast: &syn::File) -> (usize, usize) {
    let cfg_test_ranges =
        crate::records::comment_scanner::collect_cfg_test_line_ranges_from_ast(ast);
    if cfg_test_ranges.is_empty() {
        return (total_lines, 0);
    }
    let mut inline_test_lines = 0usize;
    for line_no in 1..=total_lines {
        if cfg_test_ranges
            .iter()
            .any(|&(start, end)| line_no >= start && line_no <= end)
        {
            inline_test_lines += 1;
        }
    }
    (
        total_lines.saturating_sub(inline_test_lines),
        inline_test_lines,
    )
}

fn check_single_rs_file_length(
    path: &Path,
    warn_threshold: usize,
    cache: &mut oxidize_traceability::traceability::AstCache,
    exceeding: &mut Vec<String>,
    warnings: &mut Vec<String>,
) {
    if oxidize_traceability::ast_visitor::is_dedicated_test_path(path) {
        if let Ok(content) = fs::read_to_string(path) {
            check_raw_file_length(
                path,
                content.lines().count(),
                warn_threshold,
                exceeding,
                warnings,
            );
        }
        return;
    }
    let Some(cached) = cache.get_or_load_fs(path) else {
        return;
    };
    let total_lines = cached.content.lines().count();
    let Some(ast) = cached.ast.as_ref() else {
        check_raw_file_length(path, total_lines, warn_threshold, exceeding, warnings);
        return;
    };
    if crate::records::comment_scanner::has_cfg_test_attr(&ast.attrs) {
        check_raw_file_length(path, total_lines, warn_threshold, exceeding, warnings);
        return;
    }
    let (prod_lines, inline_test_lines) = count_split_rust_lines(total_lines, ast);
    if prod_lines > FILE_LENGTH_MAX_LINES {
        exceeding.push(format!(
            "File length violation: {} ({} production lines; limit {})",
            path.display(),
            prod_lines,
            FILE_LENGTH_MAX_LINES
        ));
    } else if prod_lines >= warn_threshold {
        warnings.push(format!(
            "WARN: File approaching {FILE_LENGTH_MAX_LINES}-line ceiling: {} ({} production lines; consider splitting or moving #[cfg(test)] to a sibling tests.rs)",
            path.display(),
            prod_lines
        ));
    }
    if inline_test_lines > INLINE_TEST_MAX_LINES {
        exceeding.push(format!(
            "Inline #[cfg(test)] length violation: {} ({} inline test lines; limit {})",
            path.display(),
            inline_test_lines,
            INLINE_TEST_MAX_LINES
        ));
    }
}

pub(crate) fn check_file_lengths_with_whitelist(
    members: &[String],
    warn_threshold: usize,
    whitelist: &crate::whitelist::VerificationWhitelist,
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> (Vec<String>, Vec<String>) {
    let mut exceeding = Vec::new();
    let mut warnings = Vec::new();

    for path in
        collect_files_by_extensions(members, FILE_LENGTH_EXTENSIONS, FILE_LENGTH_EXCLUDED_DIRS)
    {
        if whitelist.is_vendored_file(&path) {
            continue;
        }
        if path.extension().and_then(|s| s.to_str()) == Some("rs") {
            check_single_rs_file_length(
                &path,
                warn_threshold,
                cache,
                &mut exceeding,
                &mut warnings,
            );
        } else if let Ok(content) = fs::read_to_string(&path) {
            check_raw_file_length(
                &path,
                content.lines().count(),
                warn_threshold,
                &mut exceeding,
                &mut warnings,
            );
        }
    }
    (exceeding, warnings)
}

pub(crate) fn check_file_lengths_with_warnings_and_cache(
    members: &[String],
    warn_threshold: usize,
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> (Vec<String>, Vec<String>) {
    let whitelist = crate::whitelist::load_workspace_whitelist();
    check_file_lengths_with_whitelist(members, warn_threshold, &whitelist, cache)
}

pub(crate) fn check_file_lengths_with_cache(
    members: &[String],
    cache: &mut oxidize_traceability::traceability::AstCache,
) -> Vec<String> {
    check_file_lengths_with_warnings_and_cache(members, usize::MAX, cache).0
}

pub fn check_file_lengths_with_warnings(
    members: &[String],
    warn_threshold: usize,
) -> (Vec<String>, Vec<String>) {
    let mut cache = oxidize_traceability::traceability::AstCache::new();
    check_file_lengths_with_warnings_and_cache(members, warn_threshold, &mut cache)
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_check_file_lengths() {
        let ws_root = crate::manifest_cache::workspace_root_dir();
        let members = vec![
            crate::manifest_cache::resolve_workspace_path_from(
                &ws_root,
                "crates/01_pure/pure_math",
            )
            .to_string_lossy()
            .into_owned(),
        ];
        let violations = check_file_lengths(&members);
        // files should not exceed 500 lines limit in pure_math
        assert!(violations.is_empty(), "Violations: {:?}", violations);
    }

    #[test]
    fn test_check_staged_duplicates_run() {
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

    #[test]
    fn test_split_ast_budgets_allow_430_prod_plus_240_inline_tests() {
        let dir = test_utils::TempTestDir::new("test_split_ast_pass");
        let mut src = String::new();
        for i in 0..430 {
            src.push_str(&format!("pub fn p_{i}() {{}}\n"));
        }
        src.push_str("#[cfg(test)]\nmod tests {\n");
        for i in 0..237 {
            src.push_str(&format!("    #[test] fn t_{i}() {{}}\n"));
        }
        src.push_str("}\n");
        assert_eq!(src.lines().count(), 670);

        let rs_path = dir.join("src/widget.rs");
        fs::create_dir_all(rs_path.parent().unwrap()).unwrap();
        fs::write(&rs_path, &src).unwrap();

        let targets = vec![dir.to_string_lossy().to_string()];
        let (violations, warnings) =
            check_file_lengths_with_warnings(&targets, FILE_LENGTH_WARN_LINES);
        assert!(violations.is_empty(), "Violations: {:?}", violations);
        assert!(warnings.is_empty(), "Warnings: {:?}", warnings);
    }

    #[test]
    fn test_split_ast_budgets_reject_501_prod_or_401_inline_test_and_warn_450_prod() {
        let dir = test_utils::TempTestDir::new("test_split_ast_fail");
        fs::create_dir_all(dir.join("src")).unwrap();

        // 501 production lines -> fail
        let mut over_prod = String::new();
        for i in 0..501 {
            over_prod.push_str(&format!("pub fn p_{i}() {{}}\n"));
        }
        fs::write(dir.join("src/over_prod.rs"), &over_prod).unwrap();

        // 20 prod + 401 inline test lines -> fail
        let mut over_test = String::new();
        for i in 0..20 {
            over_test.push_str(&format!("pub fn p_{i}() {{}}\n"));
        }
        over_test.push_str("#[cfg(test)]\nmod tests {\n");
        for i in 0..398 {
            over_test.push_str(&format!("    #[test] fn t_{i}() {{}}\n"));
        }
        over_test.push_str("}\n");
        fs::write(dir.join("src/over_test.rs"), &over_test).unwrap();

        // 450 prod + 100 inline test lines -> warn (no violation)
        let mut warn_prod = String::new();
        for i in 0..450 {
            warn_prod.push_str(&format!("pub fn p_{i}() {{}}\n"));
        }
        warn_prod.push_str("#[cfg(test)]\nmod tests {\n");
        for i in 0..97 {
            warn_prod.push_str(&format!("    #[test] fn t_{i}() {{}}\n"));
        }
        warn_prod.push_str("}\n");
        fs::write(dir.join("src/warn_prod.rs"), &warn_prod).unwrap();

        let targets = vec![dir.to_string_lossy().to_string()];
        let (violations, warnings) =
            check_file_lengths_with_warnings(&targets, FILE_LENGTH_WARN_LINES);
        assert_eq!(violations.len(), 2, "Violations: {:?}", violations);
        assert!(violations.iter().any(|v| v.contains("over_prod.rs")));
        assert!(violations.iter().any(|v| v.contains("over_test.rs")));
        assert_eq!(warnings.len(), 1, "Warnings: {:?}", warnings);
        assert!(warnings[0].contains("warn_prod.rs"));
    }

    #[test]
    fn test_split_ast_budgets_fallback_on_syntax_error_and_raw_ceiling_for_dedicated_tests() {
        let dir = test_utils::TempTestDir::new("test_split_ast_fallback");
        fs::create_dir_all(dir.join("src")).unwrap();

        // Syntax error with 501 lines -> falls back to raw 500-line ceiling and fails
        let broken = format!("fn broken( {{\n{}", "// pad\n".repeat(500));
        fs::write(dir.join("src/broken.rs"), &broken).unwrap();

        // Dedicated test file with 501 lines -> raw 500-line ceiling and fails
        let mut dedicated = String::new();
        for i in 0..501 {
            dedicated.push_str(&format!("#[test] fn t_{i}() {{}}\n"));
        }
        fs::write(dir.join("src/foo_tests.rs"), &dedicated).unwrap();

        let targets = vec![dir.to_string_lossy().to_string()];
        let violations = check_file_lengths(&targets);
        assert_eq!(violations.len(), 2, "Violations: {:?}", violations);
        assert!(violations.iter().any(|v| v.contains("broken.rs")));
        assert!(violations.iter().any(|v| v.contains("foo_tests.rs")));
    }
}
