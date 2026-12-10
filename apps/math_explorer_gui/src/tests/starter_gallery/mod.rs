#![cfg_attr(any(), verified(opt_out = "tests"))]

#[allow(unused_imports)]
use crate::framework::ToolMetadata;
#[allow(unused_imports)]
use crate::starter_gallery::*;
#[allow(unused_imports)]
use eframe::egui;

mod contract_tests;
mod search_tests;
mod tests;
