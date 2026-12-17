//! AI and reinforcement learning zero-allocation [`crate::audio::SonificationFrame`] extractors.

pub mod reinforcement_learning;

pub use reinforcement_learning::rl_td_surprise_frame;

#[cfg(test)]
mod rl_tests;
