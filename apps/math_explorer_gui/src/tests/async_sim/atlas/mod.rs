#![cfg_attr(any(), verified(opt_out = "tests"))]

#[allow(unused_imports)]
use crate::async_sim::atlas::*;
#[allow(unused_imports)]
use eframe::egui;

mod tests;
#[cfg(target_arch = "wasm32")]
mod wasm_tests;
