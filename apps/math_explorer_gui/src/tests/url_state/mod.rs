#![cfg_attr(any(), verified(opt_out = "tests"))]

#[allow(unused_imports)]
use crate::url_state::*;
#[allow(unused_imports)]
use eframe::egui;

#[cfg(target_arch = "wasm32")]
mod browser_wasm_tests;
mod contract_tests;
#[cfg(target_arch = "wasm32")]
mod history_bridge_wasm_tests;
mod param_only_tests;
mod privacy_session_tests;
mod workspace_contract_tests;
mod workspace_large_tools_tests;
mod workspace_tests;
