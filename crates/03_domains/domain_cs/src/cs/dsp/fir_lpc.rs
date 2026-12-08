// [cite:cs]
//! Windowed-sinc FIR filters (`FirFilter`) and Levinson-Durbin Linear Predictive Coding (`LPC`).

use crate::error::DspError;
use core::f64::consts::PI;
use engine_spectral::{WindowKind, window_weight};

/// Linear-phase windowed-sinc Finite Impulse Response (`FIR`) digital filter.
///
/// ## Mathematical Formulation
/// Constructs symmetric $M$-tap impulse responses $h_n = w_n\cdot 2 f_c \operatorname{sinc}(2 f_c (n - \frac{M-1}{2}))$
/// normalized to unit passband DC gain, and evaluates direct discrete convolution
/// $y_n = \sum_{k=0}^{M-1} h_k\, x_{n - k}$.
///
/// Reference: Oppenheim & Schafer (2009), *Discrete-Time Signal Processing*, §7.5;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// All FIR filters are unconditionally BIBO stable with exact linear phase for symmetric taps.
///
/// # Domain of Validity
/// Requires odd `num_taps >= 3`, `sample_rate > 0`, and `0 < cutoff_hz < sample_rate / 2`.
#[derive(Clone, Debug)]
pub struct FirFilter {
    taps: Vec<f64>,
}

impl FirFilter {
    /// Designs a linear-phase windowed-sinc lowpass FIR filter with odd `num_taps >= 3`.
    pub fn lowpass_windowed_sinc(
        num_taps: usize,
        sample_rate: f64,
        cutoff_hz: f64,
        window: WindowKind,
    ) -> Result<Self, DspError> {
        if num_taps < 3 || num_taps.is_multiple_of(2) {
            return Err(DspError::InvalidParameter {
                name: "num_taps",
                value: num_taps as f64,
            });
        }
        if !sample_rate.is_finite()
            || sample_rate <= 0.0
            || !cutoff_hz.is_finite()
            || cutoff_hz <= 0.0
            || cutoff_hz >= 0.5 * sample_rate
        {
            return Err(DspError::InvalidParameter {
                name: "cutoff_hz",
                value: cutoff_hz,
            });
        }
        let fc = cutoff_hz / sample_rate;
        let mid = (num_taps - 1) as f64 * 0.5;
        let mut taps = vec![0.0_f64; num_taps];
        let mut sum = 0.0;
        for (n, dst) in taps.iter_mut().enumerate() {
            let x = n as f64 - mid;
            let sinc = if x.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * x).sin() / (PI * x)
            };
            let v = sinc * window_weight::<f64>(window, n, num_taps);
            *dst = v;
            sum += v;
        }
        if sum.abs() > 1e-15 {
            for v in &mut taps {
                *v /= sum;
            }
        }
        Ok(Self { taps })
    }

    /// Returns the immutable FIR tap slice.
    #[must_use]
    #[verified_engine::verified]
    pub fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// Convolves `input` with the FIR taps into `output` (`output.len() == input.len()`)
    /// with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn convolve_into(&self, input: &[f64], output: &mut [f64]) -> Result<(), DspError> {
        if input.len() != output.len() {
            return Err(DspError::BufferMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }
        let m = self.taps.len();
        for (n, dst) in output.iter_mut().enumerate() {
            let mut acc = 0.0;
            let k_max = m.min(n + 1);
            for k in 0..k_max {
                acc += self.taps[k] * input[n - k];
            }
            *dst = acc;
        }
        Ok(())
    }
}

/// Summary metrics returned by [`levinson_durbin_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LpcResult {
    /// Final minimum prediction error variance $E_p > 0$.
    pub prediction_error: f64,
    /// Maximum reflection coefficient magnitude $\max_i |k_i|$ (`< 1.0` iff all-pole filter is stable).
    pub max_reflection_mag: f64,
}

/// Computes biased autocorrelation lags $r[0..=order]$ of `signal` into `acf_out` with **zero heap allocations**.
#[verified_engine::verified]
pub fn autocorrelation_into(signal: &[f64], acf_out: &mut [f64]) -> Result<(), DspError> {
    if signal.is_empty() || acf_out.is_empty() || acf_out.len() > signal.len() {
        return Err(DspError::BufferMismatch {
            expected: signal.len(),
            actual: acf_out.len(),
        });
    }
    let n = signal.len();
    for (lag, dst) in acf_out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for i in 0..(n - lag) {
            sum += signal[i] * signal[i + lag];
        }
        *dst = sum;
    }
    debug_assert!(acf_out[0] >= 0.0);
    Ok(())
}

/// Solves the Yule-Walker Toeplitz normal equations for order-$p$ Linear Predictive Coding (`LPC`)
/// via Levinson-Durbin recursion with **zero heap allocations**.
///
/// ## Mathematical Formulation
/// Given autocorrelation sequence $r_0, \dots, r_p$ ($r_0 > 0$), recursively computes predictor
/// coefficients $a_1, \dots, a_p$ and reflection coefficients $k_1, \dots, k_p$ satisfying
/// $x_n \approx -\sum_{i=1}^p a_i x_{n - i}$ and Schur-Cohn stability iff $|k_i| < 1$ for all $i$.
///
/// Reference: Makhoul (1975), DOI: `10.1109/PROC.1975.9792`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Rejects non-positive zero-lag energy $r_0 \le 0$ and singular Toeplitz submatrices ($E_m \le 0$).
///
/// # Domain of Validity
/// Requires `acf.len() == order + 1`, `lpc_out.len() == order`, `reflection_out.len() == order`,
/// `scratch.len() >= order`, and `acf[0] > 0`.
#[verified_engine::verified]
pub fn levinson_durbin_into(
    acf: &[f64],
    lpc_out: &mut [f64],
    reflection_out: &mut [f64],
    scratch: &mut [f64],
) -> Result<LpcResult, DspError> {
    let p = lpc_out.len();
    if p == 0 || acf.len() != p + 1 || reflection_out.len() != p || scratch.len() < p {
        return Err(DspError::BufferMismatch {
            expected: p + 1,
            actual: acf.len(),
        });
    }
    let mut err = acf[0];
    if !err.is_finite() || err <= 1e-15 {
        return Err(DspError::UnstableSystem {
            reason: "non-positive zero-lag autocorrelation",
        });
    }
    lpc_out.fill(0.0);
    let mut max_k = 0.0_f64;
    for m in 0..p {
        let mut acc = acf[m + 1];
        for j in 0..m {
            acc += lpc_out[j] * acf[m - j];
        }
        let k = -acc / err;
        if !k.is_finite() || k.abs() >= 1.0 {
            return Err(DspError::UnstableSystem {
                reason: "reflection coefficient reached or exceeded unit magnitude",
            });
        }
        reflection_out[m] = k;
        debug_assert!(k.abs() < 1.0);
        max_k = max_k.max(k.abs());
        for j in 0..m {
            scratch[j] = lpc_out[j] + k * lpc_out[m - 1 - j];
        }
        lpc_out[..m].copy_from_slice(&scratch[..m]);
        lpc_out[m] = k;
        err *= 1.0 - k * k;
        if err <= 1e-15 {
            return Err(DspError::UnstableSystem {
                reason: "prediction error collapsed to zero",
            });
        }
    }
    debug_assert!(err > 0.0 && max_k < 1.0);
    Ok(LpcResult {
        prediction_error: err,
        max_reflection_mag: max_k,
    })
}

/// Checks Schur-Cohn stability of an LPC filter from its reflection coefficients ($\max_i |k_i| < 1$).
#[must_use]
#[verified_engine::verified]
pub fn lpc_is_stable(reflection_coeffs: &[f64]) -> bool {
    reflection_coeffs
        .iter()
        .all(|&k| k.is_finite() && k.abs() < 1.0)
}

/// Evaluates one-step linear predictions $\hat{x}_n = -\sum_{i=1}^p a_i x_{n - i}$ into `pred_out`
/// with **zero heap allocations**.
#[verified_engine::verified]
pub fn lpc_predict_into(signal: &[f64], lpc: &[f64], pred_out: &mut [f64]) -> Result<(), DspError> {
    if signal.len() != pred_out.len() {
        return Err(DspError::BufferMismatch {
            expected: signal.len(),
            actual: pred_out.len(),
        });
    }
    let p = lpc.len();
    for (n, dst) in pred_out.iter_mut().enumerate() {
        let mut s = 0.0;
        let lim = p.min(n);
        for i in 0..lim {
            s -= lpc[i] * signal[n - 1 - i];
        }
        *dst = s;
    }
    Ok(())
}
