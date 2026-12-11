#![doc = include_str!("../../README.md")]

use std::env;
use unified_verification::{WorkspaceContext, dispatch_cli_in_workspace};

#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_ALLOC: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

fn main() {
    let args: Vec<String> = env::args().collect();
    let ctx = WorkspaceContext::discover();
    if !dispatch_cli_in_workspace(&ctx, &args) {
        std::process::exit(1);
    }
}
