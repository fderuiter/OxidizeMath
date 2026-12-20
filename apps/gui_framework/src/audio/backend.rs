//! Dual-backend sonification trait and lifecycle fault reasons.

use super::frame::{MeterReading, SonificationFrame};

pub use oxidizemath::audio::MuteReason;

/// Unified interface shared by `WebAudioNodeBackend` (`wasm32`) and `OfflinePcmSynthesizer`.
pub trait SonificationBackend {
    /// Returns `true` when output is muted or suspended.
    fn is_muted(&self) -> bool;

    /// Unlocks or toggles audio strictly in response to an explicit user click or keypress.
    ///
    /// # Errors
    /// Returns a human-readable error message if the browser rejects `AudioContext` creation.
    fn set_muted_from_user_gesture(&mut self, muted: bool) -> Result<(), crate::GuiError>;

    /// Ramps output to silence within `<= 30 ms` and suspends active audio resources.
    fn mute_and_suspend(&mut self, reason: MuteReason);

    /// Applies the next stack-allocated [`SonificationFrame`] to smooth mixer parameters.
    fn apply_frame(&mut self, frame: &SonificationFrame);

    /// Sets user master volume (`0.0..=1.0`).
    fn set_master_volume(&mut self, volume: f32);

    /// Returns the current user master volume (`0.0..=1.0`).
    fn master_volume(&self) -> f32;

    /// Reads the latest peak `dBFS` and dominant `Hz` meter state.
    fn meter_reading(&self) -> MeterReading;
}

impl SonificationBackend for oxidizemath::audio::OfflinePcmSynthesizer {
    #[oxidizemath::verified_engine::verified(
        allow_recursion = "trait delegation to inherent OfflinePcmSynthesizer method"
    )]
    fn is_muted(&self) -> bool {
        self.is_muted()
    }

    #[oxidizemath::verified_engine::verified]
    fn set_muted_from_user_gesture(&mut self, muted: bool) -> Result<(), crate::GuiError> {
        self.set_muted(muted);
        Ok(())
    }

    #[oxidizemath::verified_engine::verified(
        allow_recursion = "trait delegation to inherent OfflinePcmSynthesizer method"
    )]
    fn mute_and_suspend(&mut self, reason: MuteReason) {
        self.mute_and_suspend(reason);
    }

    #[oxidizemath::verified_engine::verified(
        allow_recursion = "trait delegation to inherent OfflinePcmSynthesizer method"
    )]
    fn apply_frame(&mut self, frame: &SonificationFrame) {
        self.apply_frame(frame);
    }

    #[oxidizemath::verified_engine::verified(
        allow_recursion = "trait delegation to inherent OfflinePcmSynthesizer method"
    )]
    fn set_master_volume(&mut self, volume: f32) {
        self.set_master_volume(volume);
    }

    #[oxidizemath::verified_engine::verified(
        allow_recursion = "trait delegation to inherent OfflinePcmSynthesizer method"
    )]
    fn master_volume(&self) -> f32 {
        self.master_volume()
    }

    #[oxidizemath::verified_engine::verified(
        allow_recursion = "trait delegation to inherent OfflinePcmSynthesizer method"
    )]
    fn meter_reading(&self) -> MeterReading {
        self.meter_reading()
    }
}
