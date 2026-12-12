//! CLI tool for verifying codebase traceability and semantic integrity.

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let auto_fix = args.iter().any(|arg| arg == "--auto-fix");
    let no_ast_cache = args.iter().any(|arg| arg == "--no-ast-cache");

    let mut cache = if no_ast_cache {
        oxidize_traceability::traceability::AstCache::new()
    } else {
        oxidize_traceability::traceability::AstCache::with_workspace_disk_cache()
    };

    match oxidize_traceability::traceability::run_workspace_traceability_with_cache(
        auto_fix, &mut cache,
    ) {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(err) => {
            eprintln!("Error scanning repository: {}", err);
            std::process::exit(1);
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn main() {}
