#![doc = include_str!("../README.md")]
//! CLI binary entrypoint for `unified_verification`.

use std::env;

#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_ALLOC: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let ctx = unified_verification::WorkspaceContext::discover();
    if !unified_verification::run_cli_with_context(&ctx, &args) {
        std::process::exit(1);
    }
}
