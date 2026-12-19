//! Verifies and regenerates C (`oxidizemath.h`) and Julia (`abi_generated.jl`) FFI ABI files
//! from `crates/04_bindings/oxidize_ffi/src/types.rs` and `cbindgen.toml`.

use crate::gates::workspace_root;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, exit};

const TYPES_RS_REL: &str = "crates/04_bindings/oxidize_ffi/src/types.rs";
const CBINDGEN_TOML_REL: &str = "crates/04_bindings/oxidize_ffi/cbindgen.toml";
const C_HEADER_REL: &str = "crates/04_bindings/oxidize_ffi/include/oxidizemath.h";
const JULIA_ABI_REL: &str = "bindings/julia/OxidizeMath.jl/src/abi_generated.jl";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AbiEnum {
    pub name: String,
    pub variants: Vec<(String, i32)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AbiStruct {
    pub name: String,
    pub fields: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AbiSpec {
    pub enums: Vec<AbiEnum>,
    pub structs: Vec<AbiStruct>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReprKind {
    I32,
    C,
}

pub fn check_bindings_abi(args: &[String]) {
    let write_mode = parse_cli_args(args);
    let root = workspace_root();
    if let Err(err) = run_bindings_abi_gate(&root, write_mode) {
        eprintln!("Error: {err}");
        exit(1);
    }
    if write_mode {
        println!("Updated C header and Julia ABI definitions successfully.");
    } else {
        println!("Bindings ABI check passed (oxidizemath.h and abi_generated.jl are up to date).");
    }
}

fn parse_cli_args(args: &[String]) -> bool {
    let mut write_mode = false;
    for arg in args {
        match arg.as_str() {
            "--write" => write_mode = true,
            "--check" => write_mode = false,
            other => {
                eprintln!(
                    "Unknown flag for check-bindings-abi: '{other}'. Expected --check or --write."
                );
                exit(1);
            }
        }
    }
    write_mode
}

fn run_bindings_abi_gate(root: &Path, write_mode: bool) -> Result<(), String> {
    let types_src = fs::read_to_string(root.join(TYPES_RS_REL))
        .map_err(|e| format!("Failed to read {TYPES_RS_REL}: {e}"))?;
    let spec = parse_ffi_types_rs(&types_src)?;
    let expected_julia = render_julia_abi(&spec)?;
    let expected_header = run_cbindgen_to_string(root)?;

    let mut drifts = Vec::new();
    sync_or_check_file(
        &root.join(C_HEADER_REL),
        C_HEADER_REL,
        &expected_header,
        write_mode,
        &mut drifts,
    )?;
    sync_or_check_file(
        &root.join(JULIA_ABI_REL),
        JULIA_ABI_REL,
        &expected_julia,
        write_mode,
        &mut drifts,
    )?;

    if !drifts.is_empty() {
        return Err(format!(
            "Bindings ABI drift detected in:\n  - {}\nRun `cargo run -p xtask -- check-bindings-abi --write` to regenerate.",
            drifts.join("\n  - ")
        ));
    }
    Ok(())
}

fn sync_or_check_file(
    path: &Path,
    rel_label: &str,
    expected: &str,
    write_mode: bool,
    drifts: &mut Vec<String>,
) -> Result<(), String> {
    let current = fs::read_to_string(path)
        .ok()
        .map(|s| normalize_line_endings(&s));
    let expected_norm = normalize_line_endings(expected);
    if current.as_deref() == Some(expected_norm.as_str()) {
        return Ok(());
    }
    if write_mode {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
        }
        fs::write(path, expected_norm.as_bytes())
            .map_err(|e| format!("Failed to write {rel_label}: {e}"))?;
        println!("Regenerated {rel_label}");
    } else {
        drifts.push(rel_label.to_string());
    }
    Ok(())
}

fn normalize_line_endings(input: &str) -> String {
    input.replace("\r\n", "\n")
}

fn temp_header_path() -> PathBuf {
    let pid = std::process::id();
    std::env::temp_dir().join(format!("oxidizemath_cbindgen_{pid}.h"))
}

fn run_cbindgen_to_string(root: &Path) -> Result<String, String> {
    let tmp_path = temp_header_path();
    let config_path = root.join(CBINDGEN_TOML_REL);
    let output = Command::new("cbindgen")
        .current_dir(root)
        .arg("--config")
        .arg(&config_path)
        .arg("--crate")
        .arg("oxidize_ffi")
        .arg("--output")
        .arg(&tmp_path)
        .output()
        .map_err(|e| {
            format!(
                "Failed to execute `cbindgen` ({e}). Install it with `cargo install --locked cbindgen`."
            )
        })?;
    if !output.status.success() {
        let _ = fs::remove_file(&tmp_path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("`cbindgen` failed:\n{stderr}"));
    }
    let content = fs::read_to_string(&tmp_path)
        .map_err(|e| format!("Failed to read cbindgen output {}: {e}", tmp_path.display()));
    let _ = fs::remove_file(&tmp_path);
    content.map(|s| normalize_line_endings(&s))
}

pub(crate) fn parse_ffi_types_rs(src: &str) -> Result<AbiSpec, String> {
    let lines: Vec<&str> = src.lines().collect();
    let mut enums = Vec::new();
    let mut structs = Vec::new();
    let mut pending_repr: Option<ReprKind> = None;
    let mut idx = 0usize;

    while idx < lines.len() {
        let clean = strip_line_comment(lines[idx]);
        if clean.is_empty() {
            idx += 1;
            continue;
        }
        if clean.starts_with("#[") {
            if let Some(kind) = parse_repr_attr(clean) {
                pending_repr = Some(kind);
            }
            idx += 1;
            continue;
        }
        if let Some(name) = parse_decl_name(clean, "pub enum ") {
            if pending_repr != Some(ReprKind::I32) {
                return Err(format!("Expected #[repr(i32)] on pub enum {name}"));
            }
            let (variants, next_idx) = parse_enum_variants(&lines, idx + 1, &name)?;
            enums.push(AbiEnum { name, variants });
            pending_repr = None;
            idx = next_idx;
            continue;
        }
        if let Some(name) = parse_decl_name(clean, "pub struct ") {
            if pending_repr != Some(ReprKind::C) {
                return Err(format!("Expected #[repr(C)] on pub struct {name}"));
            }
            let (fields, next_idx) = parse_struct_fields(&lines, idx + 1, &name)?;
            structs.push(AbiStruct { name, fields });
            pending_repr = None;
            idx = next_idx;
            continue;
        }
        pending_repr = None;
        idx += 1;
    }

    if enums.is_empty() || structs.is_empty() {
        return Err("Failed to parse expected #[repr(i32)] enums and #[repr(C)] structs".into());
    }
    Ok(AbiSpec { enums, structs })
}

fn strip_line_comment(line: &str) -> &str {
    match line.find("//") {
        Some(pos) => line[..pos].trim(),
        None => line.trim(),
    }
}

fn parse_repr_attr(line: &str) -> Option<ReprKind> {
    if line == "#[repr(i32)]" {
        Some(ReprKind::I32)
    } else if line == "#[repr(C)]" {
        Some(ReprKind::C)
    } else {
        None
    }
}

fn parse_decl_name(line: &str, prefix: &str) -> Option<String> {
    let rest = line.strip_prefix(prefix)?;
    let name = rest.strip_suffix('{')?.trim();
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    Some(name.to_string())
}

fn parse_enum_variants(
    lines: &[&str],
    start: usize,
    enum_name: &str,
) -> Result<(Vec<(String, i32)>, usize), String> {
    let mut variants = Vec::new();
    let mut idx = start;
    while idx < lines.len() {
        let clean = strip_line_comment(lines[idx]);
        if clean == "}" {
            return Ok((variants, idx + 1));
        }
        if clean.is_empty() || clean.starts_with("#[") {
            idx += 1;
            continue;
        }
        let body = clean.trim_end_matches(',').trim();
        let (var_name, raw_val) = body
            .split_once('=')
            .ok_or_else(|| format!("Enum {enum_name} variant missing '= <i32>': '{clean}'"))?;
        let val = raw_val
            .trim()
            .parse::<i32>()
            .map_err(|e| format!("Invalid i32 discriminant in {enum_name}: '{clean}' ({e})"))?;
        variants.push((var_name.trim().to_string(), val));
        idx += 1;
    }
    Err(format!("Unterminated enum {enum_name}"))
}

fn parse_struct_fields(
    lines: &[&str],
    start: usize,
    struct_name: &str,
) -> Result<(Vec<(String, String)>, usize), String> {
    let mut fields = Vec::new();
    let mut idx = start;
    while idx < lines.len() {
        let clean = strip_line_comment(lines[idx]);
        if clean == "}" {
            return Ok((fields, idx + 1));
        }
        if clean.is_empty() || clean.starts_with("#[") {
            idx += 1;
            continue;
        }
        let body = clean.trim_end_matches(',').trim();
        let rest = body
            .strip_prefix("pub ")
            .ok_or_else(|| format!("Expected pub field in {struct_name}: '{clean}'"))?;
        let (field_name, ty) = rest
            .split_once(':')
            .ok_or_else(|| format!("Malformed field in {struct_name}: '{clean}'"))?;
        fields.push((field_name.trim().to_string(), ty.trim().to_string()));
        idx += 1;
    }
    Err(format!("Unterminated struct {struct_name}"))
}

pub(crate) fn camel_to_screaming_snake(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len() + 4);
    for (i, &ch) in chars.iter().enumerate() {
        if ch.is_ascii_uppercase() && i > 0 {
            let prev = chars[i - 1];
            let next_is_lower = chars.get(i + 1).is_some_and(|c| c.is_ascii_lowercase());
            if prev.is_ascii_lowercase() || prev.is_ascii_digit() || next_is_lower {
                out.push('_');
            }
        }
        out.push(ch.to_ascii_uppercase());
    }
    out
}

fn rust_type_to_julia(rust_ty: &str, enum_names: &BTreeSet<&str>) -> Result<String, String> {
    let ty = rust_ty.trim();
    if enum_names.contains(ty) {
        return Ok("Int32".to_string());
    }
    if let Some(inner) = ty.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return map_fixed_array_to_julia(inner, ty);
    }
    let mapped = match ty {
        "*const f64" | "*mut f64" => "Ptr{Float64}",
        "*const f32" | "*mut f32" => "Ptr{Float32}",
        "*const usize" | "*mut usize" => "Ptr{Csize_t}",
        "usize" => "Csize_t",
        "f64" => "Float64",
        "f32" => "Float32",
        "i32" => "Int32",
        "u32" => "UInt32",
        "i64" => "Int64",
        "u64" => "UInt64",
        "bool" => "Bool",
        _ => return Err(format!("Unsupported FFI field type for Julia: '{ty}'")),
    };
    Ok(mapped.to_string())
}

fn map_fixed_array_to_julia(inner: &str, full_ty: &str) -> Result<String, String> {
    let (elem, len_str) = inner
        .split_once(';')
        .ok_or_else(|| format!("Malformed fixed array type '{full_ty}'"))?;
    let len = len_str
        .trim()
        .parse::<usize>()
        .map_err(|e| format!("Invalid array length in '{full_ty}': {e}"))?;
    let elem_jl = match elem.trim() {
        "f64" => "Float64",
        "f32" => "Float32",
        "c_char" | "u8" => "UInt8",
        "i32" => "Int32",
        other => {
            return Err(format!(
                "Unsupported array element type '{other}' in '{full_ty}'"
            ));
        }
    };
    Ok(format!("NTuple{{{len},{elem_jl}}}"))
}

pub(crate) fn render_julia_abi(spec: &AbiSpec) -> Result<String, String> {
    let enum_names: BTreeSet<&str> = spec.enums.iter().map(|e| e.name.as_str()).collect();
    let mut out = String::new();
    out.push_str("# Auto-generated by `cargo run -p xtask -- check-bindings-abi --write`.\n");
    out.push_str(
        "# Source of truth: crates/04_bindings/oxidize_ffi/src/types.rs. Do not edit manually.\n\n",
    );

    for abi_enum in &spec.enums {
        let prefix = camel_to_screaming_snake(&abi_enum.name);
        let const_names: Vec<String> = abi_enum
            .variants
            .iter()
            .map(|(v, _)| format!("{prefix}_{}", camel_to_screaming_snake(v)))
            .collect();
        out.push_str(&format!(
            "# {} ({} variants)\n",
            abi_enum.name,
            abi_enum.variants.len()
        ));
        out.push_str("export ");
        out.push_str(&const_names.join(",\n       "));
        out.push('\n');
        for ((_, val), const_name) in abi_enum.variants.iter().zip(&const_names) {
            out.push_str(&format!("const {const_name} = Int32({val})\n"));
        }
        out.push('\n');
    }

    for abi_struct in &spec.structs {
        out.push_str(&format!("struct {}\n", abi_struct.name));
        for (field_name, field_ty) in &abi_struct.fields {
            let jl_ty = rust_type_to_julia(field_ty, &enum_names)?;
            out.push_str(&format!("    {field_name}::{jl_ty}\n"));
        }
        out.push_str("end\n\n");
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
