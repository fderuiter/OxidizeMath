#![doc = include_str!("../README.md")]
//! Thin native and WebAssembly binary entrypoint for `math_explorer_gui`.

#[cfg(not(target_arch = "wasm32"))]
#[global_allocator]
static GLOBAL_ALLOCATOR: math_explorer_gui::verified_engine::allocator::VerifiedAllocator =
    math_explorer_gui::verified_engine::allocator::VerifiedAllocator;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result {
    math_explorer_gui::run_native()
}

#[cfg(target_arch = "wasm32")]
fn main() {
    math_explorer_gui::run_wasm();
}
