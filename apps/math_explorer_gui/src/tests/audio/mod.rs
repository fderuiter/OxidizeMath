#![cfg_attr(any(), verified(opt_out = "tests"))]

#[allow(unused_imports)]
use crate::audio::*;

#[cfg(target_arch = "wasm32")]
mod audio_wasm_tests;
mod integration_tests;
mod mri_radar_tests;
#[cfg(feature = "physics")]
mod relativity_tests;
