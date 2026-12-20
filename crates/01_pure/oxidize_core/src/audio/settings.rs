//! Persisted non-mute `AcousticSettings` bounded for safe synthesis, JSON presets, and share URLs.

use std::fmt;

/// Default safe user master gain (`0.5` = 50%).
pub const DEFAULT_AUDIO_GAIN: f32 = 0.5;

/// Default user pitch multiplier (`1.0` = nominal pitch).
pub const DEFAULT_PITCH_SCALE: f32 = 1.0;

#[cfg(feature = "serde")]
const fn default_gain() -> f32 {
    DEFAULT_AUDIO_GAIN
}

#[cfg(feature = "serde")]
const fn default_pitch_scale() -> f32 {
    DEFAULT_PITCH_SCALE
}

/// Typed validation error for acoustic settings and synthesis parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum AudioError {
    /// Master gain was non-finite or outside `[0.0, 1.0]`.
    InvalidGain(f32),
    /// Pitch scale was non-finite or outside `[0.25, 4.0]`.
    InvalidPitchScale(f32),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGain(gain) => {
                write!(f, "Acoustic gain {gain} must be finite within [0.0, 1.0]")
            }
            Self::InvalidPitchScale(pitch) => {
                write!(
                    f,
                    "Acoustic pitch_scale {pitch} must be finite within [0.25, 4.0]"
                )
            }
        }
    }
}

impl std::error::Error for AudioError {}

/// Persisted non-mute acoustic parameters for JSON presets and URL state.
///
/// Deliberately omits mute state so application startup, preset import, and URL hydration
/// always boot muted until an explicit user gesture unmutes playback.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct AcousticSettings {
    /// Master output gain scalar (`0.0..=1.0`).
    #[cfg_attr(feature = "serde", serde(default = "default_gain"))]
    pub gain: f32,
    /// Pitch transposition multiplier (`0.25..=4.0`).
    #[cfg_attr(feature = "serde", serde(default = "default_pitch_scale"))]
    pub pitch_scale: f32,
}

impl Default for AcousticSettings {
    fn default() -> Self {
        Self {
            gain: DEFAULT_AUDIO_GAIN,
            pitch_scale: DEFAULT_PITCH_SCALE,
        }
    }
}

impl AcousticSettings {
    /// Returns `true` when settings match factory defaults (used for `skip_serializing_if`).
    #[must_use]
    pub fn is_default(&self) -> bool {
        (self.gain - DEFAULT_AUDIO_GAIN).abs() < 1e-6
            && (self.pitch_scale - DEFAULT_PITCH_SCALE).abs() < 1e-6
    }

    /// Validates finiteness and safe acoustic bounds for preset and URL deserialization.
    ///
    /// # Errors
    /// Returns [`AudioError::InvalidGain`] or [`AudioError::InvalidPitchScale`] if out of bounds.
    pub fn validate(&self) -> Result<(), AudioError> {
        if !self.gain.is_finite() || !(0.0..=1.0).contains(&self.gain) {
            return Err(AudioError::InvalidGain(self.gain));
        }
        if !self.pitch_scale.is_finite() || !(0.25..=4.0).contains(&self.pitch_scale) {
            return Err(AudioError::InvalidPitchScale(self.pitch_scale));
        }
        Ok(())
    }

    /// Clamps potentially untrusted values into safe finite ranges.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let gain = if self.gain.is_finite() {
            self.gain.clamp(0.0, 1.0)
        } else {
            DEFAULT_AUDIO_GAIN
        };
        let pitch_scale = if self.pitch_scale.is_finite() {
            self.pitch_scale.clamp(0.25, 4.0)
        } else {
            DEFAULT_PITCH_SCALE
        };
        Self { gain, pitch_scale }
    }
}
