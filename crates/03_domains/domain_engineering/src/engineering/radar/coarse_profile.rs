//! Coarse FMCW FFT range profile extraction backed by [`engine_spectral`].

use super::physics::FmcwConfig;
use engine_spectral::{fft_1d_workspace_bytes, try_fft_1d_inplace};
use math_memory::OwnedByteArena;
use math_scalars::Complex;

/// Computes the normalized coarse FMCW FFT range profile (`[range_m, normalized_power]`) within
/// `[win_start - delta_r, win_end + delta_r]` in $\mathcal{O}(N \log N)$ via [`engine_spectral`].
///
/// ## Mathematical Formulation
/// Evaluates the $N$-point discrete Fourier transform
/// $$X_k = \sum_{n=0}^{N-1} x_n e^{-i 2\pi k n / N}, \qquad f_k = \frac{k}{T_c}, \qquad R_k = \frac{c T_c f_k}{2 B},$$
/// retaining bins with $R_k \in [R_{\text{start}} - \Delta R,\, R_{\text{end}} + \Delta R]$ where
/// $\Delta R = c / (2 B)$ and normalizing power $|X_k|^2$ by $\max(\max_k |X_k|^2, 10^{-12})$.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(N \log N)$ via radix-2 Cooley-Tukey or Bluestein FFT.
/// - **Space**: $\mathcal{O}(N)$ complex spectrum buffer plus arena scratch bytes.
///
/// ## Error Bounds & Conditioning
/// Unitary-scaled FFT achieves $\mathcal{O}(\varepsilon_{\text{mach}} \log N)$ relative accuracy;
/// denominator floor $10^{-12}$ prevents division by zero on silent inputs.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn compute_coarse_fft_profile(
    signal: &[Complex<f64>],
    fmcw: &FmcwConfig,
    win_start: f64,
    win_end: f64,
) -> Vec<[f64; 2]> {
    let n = signal.len();
    if n == 0 || !fmcw.chirp_time.is_finite() || fmcw.chirp_time <= 0.0 {
        return Vec::new();
    }

    let ws_bytes = fft_1d_workspace_bytes::<f64>(n);
    if ws_bytes == usize::MAX {
        return Vec::new();
    }
    let Ok(mut arena) = OwnedByteArena::try_with_capacity(ws_bytes) else {
        return Vec::new();
    };

    let mut spectrum = signal.to_vec();
    if try_fft_1d_inplace(&mut spectrum, &mut arena).is_err() {
        return Vec::new();
    }

    let df = 1.0 / fmcw.chirp_time;
    let delta_r = fmcw.range_resolution();
    let min_r = win_start - delta_r;
    let max_r = win_end + delta_r;

    let mut raw = Vec::with_capacity(n);
    let mut max_power = 1.0e-12_f64;
    for (bin, coeff) in spectrum.iter().enumerate() {
        let freq = bin as f64 * df;
        let range_m = fmcw.range_from_beat_frequency(freq);
        if range_m < min_r || range_m > max_r {
            continue;
        }
        let power = coeff.norm_sqr();
        max_power = max_power.max(power);
        raw.push([range_m, power]);
    }
    for pt in &mut raw {
        pt[1] /= max_power;
    }
    raw
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    #[verified_engine::verified]
    fn test_coarse_fft_profile_matches_direct_dft_for_radix2_and_prime_lengths() {
        let fmcw = FmcwConfig::iwr6843_default();
        let slope = fmcw.bandwidth / fmcw.chirp_time;
        let target_range = 0.85;
        let beat_hz = FmcwConfig::beat_frequency(slope, target_range);

        for n in [64_usize, 53_usize] {
            let dt = fmcw.chirp_time / n as f64;
            let signal: Vec<Complex<f64>> = (0..n)
                .map(|k| {
                    let phase = 2.0 * PI * beat_hz * (k as f64 * dt);
                    Complex::new(phase.cos(), phase.sin())
                })
                .collect();

            let profile = compute_coarse_fft_profile(&signal, &fmcw, 0.2, 1.8);
            assert!(!profile.is_empty());

            // Verify against direct O(N^2) DFT reference
            let df = 1.0 / fmcw.chirp_time;
            let delta_r = fmcw.range_resolution();
            let mut direct_raw = Vec::new();
            let mut max_p = 1.0e-12_f64;
            for bin in 0..n {
                let range_m = fmcw.range_from_beat_frequency(bin as f64 * df);
                if range_m < 0.2 - delta_r || range_m > 1.8 + delta_r {
                    continue;
                }
                let mut acc = Complex::new(0.0, 0.0);
                for (k, &s) in signal.iter().enumerate() {
                    let angle = -2.0 * PI * (bin * k) as f64 / n as f64;
                    acc += s * Complex::new(angle.cos(), angle.sin());
                }
                let p = acc.norm_sqr();
                max_p = max_p.max(p);
                direct_raw.push([range_m, p]);
            }
            for pt in &mut direct_raw {
                pt[1] /= max_p;
            }

            assert_eq!(profile.len(), direct_raw.len());
            for (got, exp) in profile.iter().zip(direct_raw.iter()) {
                assert!((got[0] - exp[0]).abs() < 1.0e-12);
                assert!((got[1] - exp[1]).abs() < 1.0e-11);
            }
        }
    }
}
