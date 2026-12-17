//! Build script compiling `bib_entries.rs` and staging `web_shell_contract.rs` for `gui_framework`.
mod build_bib;
mod build_contract;
mod build_stage;

use std::env;
use std::path::Path;

fn main() {
    let out_dir = env::var_os("OUT_DIR").expect("OUT_DIR must be set by Cargo");
    let out_path = Path::new(&out_dir);
    let _ = std::fs::remove_file(out_path.join("traceability_manifest.json"));
    let _ = std::fs::remove_file(out_path.join("references.bib"));
    println!("cargo:rerun-if-changed=build.rs");
    build_stage::stage_gui_inputs_to_out_dir(out_path);
}
