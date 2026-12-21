//! Headless deterministic polyphonic PCM audio synthesis and RIFF `WAVE` (`PCM16` stereo) encoding.
//!
//! Strictly GUI-free and `web-sys`-free; compiles on both native and `wasm32-unknown-unknown`.

/// Continuous Fourier series harmonic table generation for preset timbres.
pub mod fourier;
/// Stack-allocated acoustic frame types, constants, and limiter/dBFS helpers.
pub mod frame;
/// Bounded acoustic settings (`gain`, `pitch_scale`) and typed validation error.
pub mod settings;
/// Deterministic zero-allocation `OfflinePcmSynthesizer`.
pub mod synth;
/// Deterministic RIFF `WAVE` (`PCM16` stereo) header and synthesis exporters.
pub mod wav;

#[cfg(test)]
mod tests;

pub use fourier::{PresetHarmonicBank, compute_preset_harmonics};
pub use frame::{
    FLOOR_DBFS, HarmonicWeights, LIMITER_CEILING_DBFS, LIMITER_CEILING_LINEAR, MAX_FREQ_HZ,
    MAX_VOICES, MIN_FREQ_HZ, MUTE_RAMP_TAU_SEC, MeterReading, MuteReason, NUM_HARMONICS,
    PARAM_SMOOTH_TAU_SEC, SonificationFrame, VoiceSpec, WaveformPreset, clamp_freq_hz,
    linear_to_dbfs, sanitize_f32, soft_limit_sample,
};
pub use settings::{AcousticSettings, AudioError, DEFAULT_AUDIO_GAIN, DEFAULT_PITCH_SCALE};
pub use synth::OfflinePcmSynthesizer;
pub use wav::{
    DEFAULT_WAV_DURATION_SECS, DEFAULT_WAV_FRAME_COUNT, DEFAULT_WAV_SAMPLE_RATE,
    WAV_EXPORT_SAMPLE_RATE, WAV_HEADER_BYTES, encode_wav_stereo_pcm16, synthesize_frames_to_wav,
    synthesize_wav_16bit, write_wav_header,
};

impl From<AudioError> for String {
    fn from(value: AudioError) -> Self {
        value.to_string()
    }
}
