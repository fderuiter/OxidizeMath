#![cfg_attr(any(), verified(opt_out = "tests"))]

#[allow(unused_imports)]
use crate::camera::*;
#[allow(unused_imports)]
use eframe::egui;

mod gizmo_tests;
mod scene_tests;
mod tests;
mod world_readout_tests;
