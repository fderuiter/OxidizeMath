//! Domain sonification mappings layered on top of [`math_explorer_gui_framework::audio`].

pub use math_explorer_gui_framework::audio::*;

pub mod mappings;

#[cfg(all(test, feature = "pure_math"))]
mod chladni_tests;

#[cfg(test)]
mod tests;
