//! Static FFI boundary invariant gate for `oxidize_ffi`.
//!
//! Ensures every `extern "C"` entrypoint returning `OxidizeStatus` wraps its body in
//! `catch_ffi_panic` and enforces span disjointness validation (`check_spans_disjoint` or
//! unified `ffi_safety.rs` primitives), and forbids legacy unguarded helpers.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

const FFI_SRC_REL: &str = "crates/04_bindings/oxidize_ffi/src";
const PY_SRC_REL: &str = "crates/04_bindings/oxidize_py/src";
const FORBIDDEN_LEGACY_HELPERS: [&str; 2] = ["fn validate_const_slice", "fn validate_out_ptr("];
const FORBIDDEN_ARENA_CONSTRUCTORS: [&str; 2] = [
    "OwnedByteArena::with_capacity(",
    "OwnedByteArena::from_layout(",
];
const SPAN_VALIDATOR_TOKENS: [&str; 3] = [
    "check_spans_disjoint(",
    "validate_two_const_and_one_mut_slices(",
    "validate_mut_slice(",
];

struct ParsedFn {
    name: String,
    is_extern_c: bool,
    returns_status: bool,
    body: String,
}

fn collect_ffi_prod_files(src_dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let entries = fs::read_dir(src_dir)
        .map_err(|e| format!("[!] Failed to read {}: {e}", src_dir.display()))?;
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if !path.is_file() || path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "tests.rs" || n.ends_with("_tests.rs"))
        {
            continue;
        }
        files.push(path);
    }
    files.sort();
    Ok(files)
}

fn strip_cfg_test_tail(src: &str) -> &str {
    src.find("#[cfg(test)]").map_or(src, |idx| &src[..idx])
}

fn strip_line_comments(src: &str) -> String {
    src.lines()
        .map(|line| {
            if let Some(pos) = line.find("//") {
                &line[..pos]
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn find_matching_brace(bytes: &[u8], open_idx: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = open_idx;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'{' => depth += 1,
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn parse_top_level_fns(clean_src: &str) -> Vec<ParsedFn> {
    let mut fns = Vec::new();
    let bytes = clean_src.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel_pos) = clean_src[search_from..].find("fn ") {
        let fn_pos = search_from + rel_pos;
        let line_start = clean_src[..fn_pos].rfind('\n').map_or(0, |i| i + 1);
        let prefix = clean_src[line_start..fn_pos].trim();
        let after_fn = &clean_src[fn_pos + 3..];
        let name_end = after_fn
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(after_fn.len());
        let name = after_fn[..name_end].to_string();
        let Some(brace_rel) = clean_src[fn_pos..].find('{') else {
            break;
        };
        let brace_idx = fn_pos + brace_rel;
        let Some(close_idx) = find_matching_brace(bytes, brace_idx) else {
            break;
        };
        let sig = &clean_src[fn_pos..brace_idx];
        let is_extern_c = prefix.contains("extern \"C\"");
        let returns_status = sig.contains("-> OxidizeStatus");
        if !name.is_empty() && !prefix.contains("use ") {
            fns.push(ParsedFn {
                name,
                is_extern_c,
                returns_status,
                body: clean_src[brace_idx..=close_idx].to_string(),
            });
        }
        search_from = close_idx + 1;
    }
    fns
}

fn check_forbidden_patterns(path: &Path, clean: &str, violations: &mut Vec<String>) {
    for forbidden in FORBIDDEN_LEGACY_HELPERS {
        if clean.contains(forbidden) {
            violations.push(format!(
                "[!] Legacy unguarded FFI helper `{forbidden}` found in {}",
                path.display()
            ));
        }
    }
    for forbidden in FORBIDDEN_ARENA_CONSTRUCTORS {
        if clean.contains(forbidden) {
            violations.push(format!(
                "[!] Infallible arena constructor `{forbidden}` found in {} (use `try_with_capacity` or `try_from_layout`)",
                path.display()
            ));
        }
    }
}

fn validate_ffi_file(path: &Path, violations: &mut Vec<String>) -> usize {
    let Ok(raw) = fs::read_to_string(path) else {
        violations.push(format!("[!] Failed to read FFI file {}", path.display()));
        return 0;
    };
    let clean = strip_line_comments(strip_cfg_test_tail(&raw));
    check_forbidden_patterns(path, &clean, violations);

    let fns = parse_top_level_fns(&clean);
    let mut span_checked_fns: HashSet<String> = fns
        .iter()
        .filter(|f| SPAN_VALIDATOR_TOKENS.iter().any(|tok| f.body.contains(tok)))
        .map(|f| f.name.clone())
        .collect();

    loop {
        let mut added = false;
        for f in &fns {
            if span_checked_fns.contains(&f.name) {
                continue;
            }
            if span_checked_fns
                .iter()
                .any(|helper| f.body.contains(&format!("{helper}(")))
            {
                span_checked_fns.insert(f.name.clone());
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    let mut checked_entrypoints = 0usize;
    for f in fns.iter().filter(|f| f.is_extern_c && f.returns_status) {
        checked_entrypoints += 1;
        if !f.body.contains("catch_ffi_panic(") {
            violations.push(format!(
                "[!] FFI entrypoint `{}` in {} is missing `catch_ffi_panic` unwind guard",
                f.name,
                path.display()
            ));
        }
        if !span_checked_fns.contains(&f.name) {
            violations.push(format!(
                "[!] FFI entrypoint `{}` in {} is missing span disjointness validation (`check_spans_disjoint`)",
                f.name,
                path.display()
            ));
        }
    }
    checked_entrypoints
}

pub(crate) fn check_ffi_boundary_invariants(ws_root: &Path) -> Result<usize, Vec<String>> {
    let mut violations = Vec::new();
    let mut total_entrypoints = 0usize;
    for rel_dir in [FFI_SRC_REL, PY_SRC_REL] {
        let src_dir = ws_root.join(rel_dir);
        if !src_dir.is_dir() {
            continue;
        }
        let files = collect_ffi_prod_files(&src_dir).map_err(|e| vec![e])?;
        for file in files {
            total_entrypoints += validate_ffi_file(&file, &mut violations);
        }
    }
    if violations.is_empty() {
        Ok(total_entrypoints)
    } else {
        Err(violations)
    }
}
