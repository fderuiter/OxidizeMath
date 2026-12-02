//! Sub-segment Hermite threshold crossings and vertical line crossings.
// [cite:math_commons]

use crate::series::PointSeries;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[allow(unused_imports)]
use num_traits::Float;

/// Writes sub-segment `x` coordinates where `pts` crosses `y = y_target` into `out`.
///
/// Uses Fritsch-Carlson monotone cubic Hermite slopes with bracketed Newton-bisection
/// on strictly monotone 4-point stencils and falls back to linear interpolation otherwise.
/// Returns the number of crossings written (up to `out.len()`).
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn threshold_crossings_into<P: PointSeries + ?Sized>(
    pts: &P,
    y_target: f64,
    out: &mut [f64],
) -> usize {
    threshold_crossings_into_raw(pts, y_target, out)
}

pub(super) fn threshold_crossings_into_raw<P: PointSeries + ?Sized>(
    pts: &P,
    y_target: f64,
    out: &mut [f64],
) -> usize {
    let n = pts.len();
    if n < 2 || out.is_empty() || !y_target.is_finite() {
        return 0;
    }
    let mut written = 0;
    let mut p0 = pts.point_at(0);
    let mut p0_fin = is_finite_pair(p0);
    for i in 0..(n - 1) {
        let p1 = pts.point_at(i + 1);
        let p1_fin = is_finite_pair(p1);
        if p0_fin
            && p1_fin
            && let Some(x_hit) = segment_threshold_hit(pts, i, n, p0, p1, y_target)
        {
            written = push_unique_scalar(out, written, x_hit);
            if written == out.len() {
                break;
            }
        }
        p0 = p1;
        p0_fin = p1_fin;
    }
    written
}

/// Finds the sub-segment `y = y_target` crossing closest to `x_ref` with zero heap allocations.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn closest_threshold_crossing<P: PointSeries + ?Sized>(
    pts: &P,
    y_target: f64,
    x_ref: f64,
) -> Option<f64> {
    closest_threshold_crossing_raw(pts, y_target, x_ref)
}

fn closest_threshold_crossing_raw<P: PointSeries + ?Sized>(
    pts: &P,
    y_target: f64,
    x_ref: f64,
) -> Option<f64> {
    let n = pts.len();
    if n < 2 || !y_target.is_finite() || !x_ref.is_finite() {
        return None;
    }
    let mut best: Option<f64> = None;
    let mut p0 = pts.point_at(0);
    let mut p0_fin = is_finite_pair(p0);
    for i in 0..(n - 1) {
        let p1 = pts.point_at(i + 1);
        let p1_fin = is_finite_pair(p1);
        if p0_fin
            && p1_fin
            && let Some(x_hit) = segment_threshold_hit(pts, i, n, p0, p1, y_target)
            && best.is_none_or(|prev| (x_hit - x_ref).abs() < (prev - x_ref).abs())
        {
            best = Some(x_hit);
        }
        p0 = p1;
        p0_fin = p1_fin;
    }
    best
}

/// Convenience wrapper collecting all sub-segment `y = y_target` crossings into a `Vec<f64>`.
#[cfg(feature = "alloc")]
pub fn interpolate_threshold_crossings<P: PointSeries + ?Sized>(
    pts: &P,
    y_target: f64,
) -> Vec<f64> {
    let n = pts.len();
    let mut out = Vec::new();
    if n < 2 || !y_target.is_finite() {
        return out;
    }
    let mut p0 = pts.point_at(0);
    let mut p0_fin = is_finite_pair(p0);
    for i in 0..(n - 1) {
        let p1 = pts.point_at(i + 1);
        let p1_fin = is_finite_pair(p1);
        if p0_fin
            && p1_fin
            && let Some(x_hit) = segment_threshold_hit(pts, i, n, p0, p1, y_target)
        {
            push_unique_vec(&mut out, x_hit);
        }
        p0 = p1;
        p0_fin = p1_fin;
    }
    out
}

#[inline]
pub(super) fn segment_threshold_hit<P: PointSeries + ?Sized>(
    pts: &P,
    i: usize,
    n: usize,
    p0: [f64; 2],
    p1: [f64; 2],
    y_target: f64,
) -> Option<f64> {
    let d0 = p0[1] - y_target;
    let d1 = p1[1] - y_target;
    let y_tol = f64::EPSILON * p0[1].abs().max(p1[1].abs()).max(y_target.abs());
    if (d0 < 0.0 && d1 > 0.0) || (d0 > 0.0 && d1 < 0.0) {
        Some(crossing_on_segment(pts, i, p0, p1, y_target))
    } else if d0.abs() <= y_tol && d1.abs() <= y_tol {
        None
    } else if d0.abs() <= y_tol {
        Some(p0[0])
    } else if d1.abs() <= y_tol {
        (i + 2 == n).then_some(p1[0])
    } else {
        None
    }
}

pub(super) fn crossing_on_segment<P: PointSeries + ?Sized>(
    pts: &P,
    i: usize,
    p0: [f64; 2],
    p1: [f64; 2],
    y_target: f64,
) -> f64 {
    let dx = p1[0] - p0[0];
    let x_tol = f64::EPSILON * p0[0].abs().max(p1[0].abs());
    if dx > x_tol
        && let Some(xh) = hermite_root_on_segment(pts, i, p0, p1, y_target)
    {
        return xh;
    }
    let dy = p1[1] - p0[1];
    let t = if dy != 0.0 {
        ((y_target - p0[1]) / dy).clamp(0.0, 1.0)
    } else {
        0.5
    };
    p0[0] + t * dx
}

fn hermite_root_on_segment<P: PointSeries + ?Sized>(
    pts: &P,
    i: usize,
    p0: [f64; 2],
    p1: [f64; 2],
    y_target: f64,
) -> Option<f64> {
    let h = p1[0] - p0[0];
    if h <= f64::EPSILON * p0[0].abs().max(p1[0].abs()) || h <= 0.0 {
        return None;
    }
    let dy = p1[1] - p0[1];
    let dm0 = endpoint_monotone_scaled_slope_left(pts, i, p0, h, dy)?;
    let dm1 = endpoint_monotone_scaled_slope_right(pts, i, p1, h, dy)?;
    solve_hermite_bracket(p0, p1, h, dm0, dm1, y_target)
}

fn endpoint_monotone_scaled_slope_left<P: PointSeries + ?Sized>(
    pts: &P,
    i: usize,
    p0: [f64; 2],
    h: f64,
    dy: f64,
) -> Option<f64> {
    if i == 0 {
        return Some(dy);
    }
    let pm1 = pts.point_at(i - 1);
    let dx_prev = p0[0] - pm1[0];
    if !is_finite_pair(pm1) || dx_prev <= f64::EPSILON * p0[0].abs().max(pm1[0].abs()) {
        return None;
    }
    let dy_prev = p0[1] - pm1[1];
    let scaled_prev = dy_prev * (h / dx_prev);
    if !scaled_prev.is_finite() {
        return None;
    }
    Some(
        if (dy_prev > 0.0) == (dy > 0.0) && dy_prev != 0.0 && dy != 0.0 {
            0.5 * (scaled_prev + dy)
        } else {
            0.0
        },
    )
}

fn endpoint_monotone_scaled_slope_right<P: PointSeries + ?Sized>(
    pts: &P,
    i: usize,
    p1: [f64; 2],
    h: f64,
    dy: f64,
) -> Option<f64> {
    if i + 2 >= pts.len() {
        return Some(dy);
    }
    let p2 = pts.point_at(i + 2);
    let dx_next = p2[0] - p1[0];
    if !is_finite_pair(p2) || dx_next <= f64::EPSILON * p2[0].abs().max(p1[0].abs()) {
        return None;
    }
    let dy_next = p2[1] - p1[1];
    let scaled_next = dy_next * (h / dx_next);
    if !scaled_next.is_finite() {
        return None;
    }
    Some(
        if (dy > 0.0) == (dy_next > 0.0) && dy != 0.0 && dy_next != 0.0 {
            0.5 * (dy + scaled_next)
        } else {
            0.0
        },
    )
}

fn solve_hermite_bracket(
    p0: [f64; 2],
    p1: [f64; 2],
    h: f64,
    mut dm0: f64,
    mut dm1: f64,
    y_target: f64,
) -> Option<f64> {
    let dy = p1[1] - p0[1];
    if dy == 0.0 {
        dm0 = 0.0;
        dm1 = 0.0;
    } else {
        let a = dm0 / dy;
        let b = dm1 / dy;
        let hypot = Float::sqrt(a * a + b * b);
        if hypot > 3.0 {
            let tau = 3.0 / hypot;
            dm0 *= tau;
            dm1 *= tau;
        }
    }
    let d0 = p0[1] - y_target;
    let d1 = p1[1] - y_target;
    let f_tol = f64::EPSILON * dy.abs().max(d0.abs()).max(d1.abs());
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut t = if dy != 0.0 {
        (-d0 / dy).clamp(0.0, 1.0)
    } else {
        0.5
    };
    for _ in 0..16 {
        let (ft, dft) = eval_hermite_shifted(d0, dy, dm0, dm1, t);
        if ft.abs() <= f_tol {
            break;
        }
        if (ft > 0.0) == (d0 > 0.0) {
            lo = t;
        } else {
            hi = t;
        }
        let cand = if dft.abs() > f_tol {
            t - ft / dft
        } else {
            -1.0
        };
        t = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }
    Some(p0[0] + t.clamp(0.0, 1.0) * h)
}

#[inline(always)]
fn eval_hermite_shifted(d0: f64, dy: f64, dm0: f64, dm1: f64, t: f64) -> (f64, f64) {
    let t2 = t * t;
    let t3 = t2 * t;
    let val = d0 + (3.0 * t2 - 2.0 * t3) * dy + (t3 - 2.0 * t2 + t) * dm0 + (t3 - t2) * dm1;
    let deriv = 6.0 * (t - t2) * dy + (3.0 * t2 - 4.0 * t + 1.0) * dm0 + (3.0 * t2 - 2.0 * t) * dm1;
    (val, deriv)
}

/// Writes interpolated `y` values where `pts` crosses vertical line `x = x_target` into `out`.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn y_at_x_into<P: PointSeries + ?Sized>(pts: &P, x_target: f64, out: &mut [f64]) -> usize {
    y_at_x_into_raw(pts, x_target, out)
}

fn y_at_x_into_raw<P: PointSeries + ?Sized>(pts: &P, x_target: f64, out: &mut [f64]) -> usize {
    let n = pts.len();
    if n < 2 || out.is_empty() || !x_target.is_finite() {
        return 0;
    }
    let mut written = 0;
    let mut p0 = pts.point_at(0);
    let mut p0_fin = is_finite_pair(p0);
    for i in 0..(n - 1) {
        let p1 = pts.point_at(i + 1);
        let p1_fin = is_finite_pair(p1);
        if p0_fin
            && p1_fin
            && let Some(yh) = segment_vertical_hit(i, n, p0, p1, x_target)
        {
            written = push_unique_scalar(out, written, yh);
            if written == out.len() {
                break;
            }
        }
        p0 = p1;
        p0_fin = p1_fin;
    }
    written
}

/// Convenience wrapper collecting interpolated `y` values at `x = x_target` into a `Vec<f64>`.
#[cfg(feature = "alloc")]
pub fn interpolate_y_at_x<P: PointSeries + ?Sized>(pts: &P, x_target: f64) -> Vec<f64> {
    let n = pts.len();
    let mut out = Vec::new();
    if n < 2 || !x_target.is_finite() {
        return out;
    }
    let mut p0 = pts.point_at(0);
    let mut p0_fin = is_finite_pair(p0);
    for i in 0..(n - 1) {
        let p1 = pts.point_at(i + 1);
        let p1_fin = is_finite_pair(p1);
        if p0_fin
            && p1_fin
            && let Some(yh) = segment_vertical_hit(i, n, p0, p1, x_target)
        {
            push_unique_vec(&mut out, yh);
        }
        p0 = p1;
        p0_fin = p1_fin;
    }
    out
}

#[inline]
pub(super) fn segment_vertical_hit(
    i: usize,
    n: usize,
    p0: [f64; 2],
    p1: [f64; 2],
    x_target: f64,
) -> Option<f64> {
    let d0 = p0[0] - x_target;
    let d1 = p1[0] - x_target;
    let x_tol = f64::EPSILON * p0[0].abs().max(p1[0].abs()).max(x_target.abs());
    if (d0 < 0.0 && d1 > 0.0) || (d0 > 0.0 && d1 < 0.0) {
        let t = ((x_target - p0[0]) / (p1[0] - p0[0])).clamp(0.0, 1.0);
        Some(p0[1] + t * (p1[1] - p0[1]))
    } else if d0.abs() <= x_tol && d1.abs() <= x_tol {
        None
    } else if d0.abs() <= x_tol {
        Some(p0[1])
    } else if d1.abs() <= x_tol {
        (i + 2 == n).then_some(p1[1])
    } else {
        None
    }
}

#[inline(always)]
pub(super) fn is_finite_pair(p: [f64; 2]) -> bool {
    (p[0] * 0.0 + p[1] * 0.0) == 0.0
}

#[inline(always)]
fn scalar_dedup_tol(a: f64, b: f64) -> f64 {
    (64.0 * f64::EPSILON * a.abs().max(b.abs())).max(f64::MIN_POSITIVE)
}

#[inline(always)]
fn push_unique_scalar(out: &mut [f64], written: usize, val: f64) -> usize {
    if written > 0 && (out[written - 1] - val).abs() <= scalar_dedup_tol(out[written - 1], val) {
        written
    } else {
        out[written] = val;
        written + 1
    }
}

#[cfg(feature = "alloc")]
#[inline(always)]
pub(super) fn push_unique_vec(out: &mut Vec<f64>, val: f64) {
    if out
        .last()
        .is_none_or(|&prev| (prev - val).abs() > scalar_dedup_tol(prev, val))
    {
        out.push(val);
    }
}
