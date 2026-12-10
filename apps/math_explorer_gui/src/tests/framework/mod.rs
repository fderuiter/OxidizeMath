#![cfg_attr(any(), verified(opt_out = "tests"))]

#[allow(unused_imports)]
use crate::framework::*;
#[allow(unused_imports)]
use eframe::egui;
#[allow(unused_imports)]
use std::collections::HashMap;

mod brush_dispatch_tests;
mod clamp_tests;
mod code_export_tests;
mod deferred_export_adapters_tests;
mod deferred_export_audit_tests;
mod drag_bounds_and_rollback_tests;
mod export_shader_tests;
mod math_input;
mod metadata_label_tests;
mod perf_guard_tests;
mod recovery_centralization_tests;
mod recovery_tests;
mod rollback_tests;
mod shared_points_perf_tests;
mod spatial_brush_integration_tests;
mod state_bounds_tests;
mod workbench_contract_tests;
