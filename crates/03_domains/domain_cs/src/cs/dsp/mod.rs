// [cite:cs]
//! Digital signal processing: arena-backed `STFT`/`ISTFT`, Mel `MFCC` cepstra, Audio EQ Cookbook
//! `BiquadFilter`, cascaded `ButterworthIir`, windowed-sinc `FirFilter`, and Levinson-Durbin `LPC`.

/// Audio EQ Cookbook biquads and cascaded Butterworth IIR digital filters.
pub mod biquad;
/// Windowed-sinc FIR filters and Levinson-Durbin Linear Predictive Coding (LPC).
pub mod fir_lpc;
/// Arena-backed STFT, COLA ISTFT, and Mel-frequency cepstral coefficients (MFCC).
pub mod stft;

pub use biquad::{BiquadFilter, ButterworthIir};
pub use fir_lpc::{
    FirFilter, LpcResult, autocorrelation_into, levinson_durbin_into, lpc_is_stable,
    lpc_predict_into,
};
pub use stft::{MelFilterbank, StftWorkspace};
