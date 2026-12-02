//! Sinusoidal frequency/harmonic seed estimation helpers for [`super::seed_sinusoidal`].
// [cite:engine_opt]

use super::super::poly::{solve_dense_small_raw, symmetrize_upper};
use crate::error::FitError;
use math_scalars::series::PointSeries;
use math_scalars::{CompensatedSum, ComplexField, RealField};

const MAX_SIN_SAMPLES: usize = 256;

pub(super) fn seed_sinusoidal_inner<P: PointSeries + ?Sized>(
    points: &P,
) -> Result<[f64; 4], FitError> {
    let mut sample = [[0.0_f64; 2]; MAX_SIN_SAMPLES];
    let (finite_n, sample_len) = sample_sorted_points(points, &mut sample);
    if finite_n < 4 || sample_len < 4 {
        return Err(FitError::InsufficientPoints {
            required: 4,
            actual: finite_n,
        });
    }
    let sub = &sample[..sample_len];
    let x0 = sub[0][0];
    let span_x = sub[sample_len - 1][0] - x0;
    let x_mag = x0.abs().max(sub[sample_len - 1][0].abs());
    if !span_x.is_finite() || span_x <= 0.0 || span_x <= 0.5 * f64::EPSILON * x_mag {
        return Err(FitError::InvalidDomain {
            reason: "sinusoidal fit requires non-degenerate x span",
        });
    }

    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;
    let mut y_sum = CompensatedSum::<f64>::new();
    for &[_, y] in sub {
        y_min = y_min.min(y);
        y_max = y_max.max(y);
        y_sum.push(y);
    }
    let mean_y = y_sum.total() / (sample_len as f64);
    let y_mag = y_min.abs().max(y_max.abs());
    let amp_floor = (f64::EPSILON * y_mag).max(f64::MIN_POSITIVE);
    let amp_fallback = (0.5 * (y_max - y_min)).max(amp_floor);

    let freqs = candidate_frequencies(sub, mean_y, span_x, amp_fallback);
    let (best_b, best_lin) = search_best_harmonic(sub, &freqs, x0, mean_y);
    if let Some((alpha, beta, d)) = best_lin {
        let amp = RealField::hypot(alpha, beta).max(amp_floor);
        let mut phase = RealField::rem_euclid(
            RealField::atan2(alpha, beta) - best_b * x0,
            core::f64::consts::TAU,
        );
        if phase > core::f64::consts::PI {
            phase -= core::f64::consts::TAU;
        }
        Ok([amp, best_b, phase, d])
    } else {
        Ok([
            amp_fallback,
            (core::f64::consts::TAU / span_x).max(f64::MIN_POSITIVE),
            0.0,
            mean_y,
        ])
    }
}

fn sample_sorted_points<P: PointSeries + ?Sized>(
    points: &P,
    out: &mut [[f64; 2]; MAX_SIN_SAMPLES],
) -> (usize, usize) {
    let mut finite_n = 0usize;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if p[0].is_finite() && p[1].is_finite() {
            finite_n += 1;
        }
    }
    if finite_n == 0 {
        return (0, 0);
    }
    let stride = (finite_n / MAX_SIN_SAMPLES).max(1);
    let mut seen = 0usize;
    let mut len = 0usize;
    for i in 0..points.len() {
        let p = points.point_at(i);
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if seen.is_multiple_of(stride) && len < MAX_SIN_SAMPLES {
            out[len] = p;
            len += 1;
        }
        seen += 1;
    }
    for i in 1..len {
        let key = out[i];
        let mut j = i;
        while j > 0 && out[j - 1][0] > key[0] {
            out[j] = out[j - 1];
            j -= 1;
        }
        out[j] = key;
    }
    (finite_n, len)
}

fn candidate_frequencies(sub: &[[f64; 2]], mean_y: f64, span_x: f64, y_scale: f64) -> [f64; 67] {
    let mut freqs = [0.0_f64; 67];
    let b_min = (0.25 * core::f64::consts::TAU / span_x).max(f64::MIN_POSITIVE);
    let max_cycles = ((sub.len() as f64) * 0.25).clamp(4.0, 24.0);
    let b_max = (max_cycles * core::f64::consts::TAU / span_x).max(b_min * 2.0);
    freqs[0] = jacquelin_frequency(sub, mean_y, span_x, y_scale).unwrap_or(0.0);
    freqs[1] = zero_crossing_frequency(sub, mean_y, span_x).unwrap_or(0.0);
    freqs[2] = core::f64::consts::TAU / span_x;
    for (idx, slot) in freqs.iter_mut().enumerate().skip(3) {
        let t = (idx - 3) as f64 / 63.0;
        *slot = b_min + t * (b_max - b_min);
    }
    freqs
}

fn zero_crossing_frequency(sorted: &[[f64; 2]], mean_y: f64, span_x: f64) -> Option<f64> {
    let mut crossings = 0usize;
    for i in 1..sorted.len() {
        let y0 = sorted[i - 1][1] - mean_y;
        let y1 = sorted[i][1] - mean_y;
        if (y0 <= 0.0 && y1 > 0.0) || (y0 >= 0.0 && y1 < 0.0) {
            crossings += 1;
        }
    }
    (crossings >= 1).then_some(core::f64::consts::PI * (crossings as f64) / span_x)
}

fn search_best_harmonic(
    sub: &[[f64; 2]],
    freqs: &[f64; 67],
    x0: f64,
    mean_y: f64,
) -> (f64, Option<(f64, f64, f64)>) {
    let mut best_sse = f64::INFINITY;
    let mut best_b = freqs[2].max(f64::MIN_POSITIVE);
    let mut best_lin = None;
    for &b in freqs {
        if !b.is_finite() || b <= 0.0 {
            continue;
        }
        let Ok((alpha, beta, d, sse)) = solve_harmonic_linear(sub, b, x0, mean_y) else {
            continue;
        };
        if sse.is_finite() && sse < best_sse {
            best_sse = sse;
            best_b = b;
            best_lin = Some((alpha, beta, d));
        }
    }
    (best_b, best_lin)
}

fn jacquelin_frequency(sorted: &[[f64; 2]], mean_y: f64, span_x: f64, y_scale: f64) -> Option<f64> {
    let n = sorted.len();
    if n < 5 || y_scale <= 0.0 {
        return None;
    }
    let x0 = sorted[0][0];
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut m = [[0.0_f64; 5]; 5];
    let mut rhs = [0.0_f64; 5];

    for i in 0..n {
        let yc = (sorted[i][1] - mean_y) / y_scale;
        if i > 0 {
            let dtau = (sorted[i][0] - sorted[i - 1][0]) / span_x;
            let prev_yc = (sorted[i - 1][1] - mean_y) / y_scale;
            let next_s1 = s1 + 0.5 * (yc + prev_yc) * dtau;
            s2 += 0.5 * (next_s1 + s1) * dtau;
            s1 = next_s1;
        }
        let tau = (sorted[i][0] - x0) / span_x;
        let row = [s2, tau * tau, tau, 1.0];
        for r in 0..4 {
            rhs[r] += row[r] * yc;
            for c in r..4 {
                m[r][c] += row[r] * row[c];
            }
        }
    }
    symmetrize_upper(&mut m, 4);
    let sol = solve_dense_small_raw(&mut m, &rhs, 4).ok()?;
    let omega_norm_sq = -sol[0];
    (omega_norm_sq.is_finite() && omega_norm_sq > 0.0)
        .then(|| ComplexField::sqrt(omega_norm_sq) / span_x)
}

fn solve_harmonic_linear(
    points: &[[f64; 2]],
    b: f64,
    x0: f64,
    mean_y: f64,
) -> Result<(f64, f64, f64, f64), FitError> {
    let mut mat = [[0.0_f64; 5]; 5];
    let mut rhs = [0.0_f64; 5];
    for &[x, y] in points {
        let (s, c) = ComplexField::sin_cos(b * (x - x0));
        let basis = [c, s, 1.0];
        let yc = y - mean_y;
        for r in 0..3 {
            rhs[r] += basis[r] * yc;
            for col in r..3 {
                mat[r][col] += basis[r] * basis[col];
            }
        }
    }
    symmetrize_upper(&mut mat, 3);
    let sol = solve_dense_small_raw(&mut mat, &rhs, 3)?;
    let mut sse = CompensatedSum::<f64>::new();
    for &[x, y] in points {
        let (s, c) = ComplexField::sin_cos(b * (x - x0));
        let r = (y - mean_y) - (sol[0] * c + sol[1] * s + sol[2]);
        sse.push(r * r);
    }
    Ok((sol[0], sol[1], mean_y + sol[2], sse.total().max(0.0)))
}
