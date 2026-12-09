//! Build script staging `references.bib`, `web_shell_contract.rs`, and `traceability_manifest.json`
//! for `gui_framework`.
mod build_contract;
mod build_snapshot;
mod build_stage;

use std::env;
use std::path::Path;

fn main() {
    let out_dir = env::var_os("OUT_DIR").expect("OUT_DIR must be set by Cargo");
    let out_path = Path::new(&out_dir);
    println!("cargo:rerun-if-changed=build.rs");
    build_stage::stage_gui_inputs_to_out_dir(out_path);
    build_snapshot::generate_traceability_snapshot(out_path);
}
