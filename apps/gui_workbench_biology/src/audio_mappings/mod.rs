//! Biology and neuroscience zero-allocation [`crate::audio::SonificationFrame`] extractors.

pub mod neuroscience;

pub use neuroscience::{hodgkin_huxley_frame, neural_ring_frame, spike_analysis_frame};
