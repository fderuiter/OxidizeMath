//! Zero-allocation 2D polyline intersection solvers for monotone and general curves.
// [cite:math_commons]

use crate::series::PointSeries;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use math_scalars::RealField;

/// Default maximum intersections collected by `intersect_polylines`.
pub const MAX_POLYLINE_INTERSECTIONS: usize = 256;

/// Writes intersections `[x, y]` between polylines `a` and `b` within `x_bounds` into `out`.
///
/// Uses an $O(|a| + |b|)$ two-cursor knot sweep when both polylines are strictly increasing
/// in `x`, and falls back to bounded segment-pair AABB filtering for parametric curves.
/// Performs zero heap allocations.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn intersect_polylines_into<A, B>(
    a: &A,
    b: &B,
    x_bounds: [f64; 2],
    out: &mut [[f64; 2]],
) -> usize
where
    A: PointSeries + ?Sized,
    B: PointSeries + ?Sized,
{
    intersect_polylines_into_raw(a, b, x_bounds, out)
}

fn intersect_polylines_into_raw<A, B>(
    a: &A,
    b: &B,
    x_bounds: [f64; 2],
    out: &mut [[f64; 2]],
) -> usize
where
    A: PointSeries + ?Sized,
    B: PointSeries + ?Sized,
{
    if a.len() < 2 || b.len() < 2 || out.is_empty() {
        return 0;
    }
    if is_strictly_increasing_x(a) && is_strictly_increasing_x(b) {
        intersect_monotone_into(a, b, x_bounds, out)
    } else {
        intersect_general_into(a, b, x_bounds, out)
    }
}

/// Convenience wrapper returning up to [`MAX_POLYLINE_INTERSECTIONS`] polyline intersections.
#[cfg(feature = "alloc")]
pub fn intersect_polylines<A, B>(a: &A, b: &B, x_bounds: [f64; 2]) -> Vec<[f64; 2]>
where
    A: PointSeries + ?Sized,
    B: PointSeries + ?Sized,
{
    let mut stack_buf = [[0.0_f64; 2]; MAX_POLYLINE_INTERSECTIONS];
    let count = intersect_polylines_into_raw(a, b, x_bounds, &mut stack_buf);
    stack_buf[..count].to_vec()
}

fn is_strictly_increasing_x<P: PointSeries + ?Sized>(pts: &P) -> bool {
    let n = pts.len();
    let mut prev_x = f64::NEG_INFINITY;
    for i in 0..n {
        let p = pts.point_at(i);
        if !p[0].is_finite() || !p[1].is_finite() {
            return false;
        }
        if i > 0 && p[0] <= prev_x {
            return false;
        }
        prev_x = p[0];
    }
    true
}

#[inline]
fn knot_eps(x_ref: f64) -> f64 {
    2.0 * f64::EPSILON * x_ref.abs()
}

fn intersect_monotone_into<A, B>(a: &A, b: &B, x_bounds: [f64; 2], out: &mut [[f64; 2]]) -> usize
where
    A: PointSeries + ?Sized,
    B: PointSeries + ?Sized,
{
    let na = a.len();
    let nb = b.len();
    let x_lo = a.x_at(0).max(b.x_at(0)).max(x_bounds[0]);
    let x_hi = a.x_at(na - 1).min(b.x_at(nb - 1)).min(x_bounds[1]);
    if x_hi <= x_lo {
        return 0;
    }
    let hi_tol = knot_eps(x_hi);
    let mut ka = first_index_gt(a, x_lo);
    let mut kb = first_index_gt(b, x_lo);
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut x0 = x_lo;
    let mut written = 0usize;

    while x0 + hi_tol < x_hi && written < out.len() {
        let x1 = next_merged_knot(a, b, &mut ka, &mut kb, x0, x_hi);
        let step_tol = knot_eps(x0.abs().max(x1.abs()));
        if x1 <= x0 + step_tol {
            if x1 <= x0 {
                break;
            }
            x0 = x1;
            continue;
        }
        while ia + 2 < na && a.x_at(ia + 1) <= x0 + step_tol {
            ia += 1;
        }
        while ib + 2 < nb && b.x_at(ib + 1) <= x0 + step_tol {
            ib += 1;
        }
        if let Some(hit) = monotone_slab_hit(a, b, ia, ib, x0, x1) {
            written = push_unique_point(out, written, hit);
        }
        x0 = x1;
    }
    written
}

fn first_index_gt<P: PointSeries + ?Sized>(pts: &P, x_lo: f64) -> usize {
    let mut idx = 0usize;
    let n = pts.len();
    let tol = knot_eps(x_lo);
    while idx < n && pts.x_at(idx) <= x_lo + tol {
        idx += 1;
    }
    idx
}

fn next_merged_knot<A, B>(
    a: &A,
    b: &B,
    ka: &mut usize,
    kb: &mut usize,
    prev_x: f64,
    x_hi: f64,
) -> f64
where
    A: PointSeries + ?Sized,
    B: PointSeries + ?Sized,
{
    let prev_tol = knot_eps(prev_x);
    while *ka < a.len() && a.x_at(*ka) <= prev_x + prev_tol {
        *ka += 1;
    }
    while *kb < b.len() && b.x_at(*kb) <= prev_x + prev_tol {
        *kb += 1;
    }
    let ca = if *ka < a.len() { a.x_at(*ka) } else { x_hi };
    let cb = if *kb < b.len() { b.x_at(*kb) } else { x_hi };
    let next = ca.min(cb).min(x_hi);
    let next_tol = knot_eps(next);
    if *ka < a.len() && (a.x_at(*ka) - next).abs() <= next_tol {
        *ka += 1;
    }
    if *kb < b.len() && (b.x_at(*kb) - next).abs() <= next_tol {
        *kb += 1;
    }
    next
}

fn monotone_slab_hit<A, B>(a: &A, b: &B, ia: usize, ib: usize, x0: f64, x1: f64) -> Option<[f64; 2]>
where
    A: PointSeries + ?Sized,
    B: PointSeries + ?Sized,
{
    let a0 = a.point_at(ia);
    let a1 = a.point_at(ia + 1);
    let b0 = b.point_at(ib);
    let b1 = b.point_at(ib + 1);
    let ya0 = eval_segment_at_x_raw(a0, a1, x0);
    let ya1 = eval_segment_at_x_raw(a0, a1, x1);
    let yb0 = eval_segment_at_x_raw(b0, b1, x0);
    let yb1 = eval_segment_at_x_raw(b0, b1, x1);
    let d0 = ya0 - yb0;
    let d1 = ya1 - yb1;
    let y_tol = 4.0 * f64::EPSILON * ya0.abs().max(ya1.abs()).max(yb0.abs()).max(yb1.abs());
    if (d0 < 0.0 && d1 > 0.0) || (d0 > 0.0 && d1 < 0.0) {
        let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
        let xh = x0 + t * (x1 - x0);
        let yh_a = ya0 + t * (ya1 - ya0);
        let yh_b = yb0 + t * (yb1 - yb0);
        Some([xh, yh_a + 0.5 * (yh_b - yh_a)])
    } else if d0.abs() <= y_tol && d1.abs() <= y_tol {
        None
    } else if d0.abs() <= y_tol {
        Some([x0, ya0 + 0.5 * (yb0 - ya0)])
    } else if d1.abs() <= y_tol {
        Some([x1, ya1 + 0.5 * (yb1 - ya1)])
    } else {
        None
    }
}

fn intersect_general_into<A, B>(a: &A, b: &B, x_bounds: [f64; 2], out: &mut [[f64; 2]]) -> usize
where
    A: PointSeries + ?Sized,
    B: PointSeries + ?Sized,
{
    let mut written = 0usize;
    let bound_pad = x_bounds[0].abs().max(x_bounds[1].abs()).rel_tol();
    for i in 0..(a.len() - 1) {
        let a0 = a.point_at(i);
        let a1 = a.point_at(i + 1);
        if !finite_seg(a0, a1) {
            continue;
        }
        let a_min_x = a0[0].min(a1[0]);
        let a_max_x = a0[0].max(a1[0]);
        if a_max_x < x_bounds[0] - bound_pad || a_min_x > x_bounds[1] + bound_pad {
            continue;
        }
        written = scan_general_against_b(a0, a1, a_min_x, a_max_x, b, x_bounds, out, written);
        if written == out.len() {
            break;
        }
    }
    written
}

#[allow(clippy::too_many_arguments)]
fn scan_general_against_b<B: PointSeries + ?Sized>(
    a0: [f64; 2],
    a1: [f64; 2],
    a_min_x: f64,
    a_max_x: f64,
    b: &B,
    x_bounds: [f64; 2],
    out: &mut [[f64; 2]],
    mut written: usize,
) -> usize {
    let a_min_y = a0[1].min(a1[1]);
    let a_max_y = a0[1].max(a1[1]);
    let x_pad = a_min_x.abs().max(a_max_x.abs()).rel_tol();
    let y_pad = a_min_y.abs().max(a_max_y.abs()).rel_tol();
    let bound_pad = x_bounds[0].abs().max(x_bounds[1].abs()).rel_tol();
    for j in 0..(b.len() - 1) {
        let b0 = b.point_at(j);
        let b1 = b.point_at(j + 1);
        if !finite_seg(b0, b1) {
            continue;
        }
        if b0[0].max(b1[0]) < a_min_x - x_pad || b0[0].min(b1[0]) > a_max_x + x_pad {
            continue;
        }
        if b0[1].max(b1[1]) < a_min_y - y_pad || b0[1].min(b1[1]) > a_max_y + y_pad {
            continue;
        }
        if let Some(hit) = segment_intersection_2d_raw(a0, a1, b0, b1)
            && hit[0] >= x_bounds[0] - bound_pad
            && hit[0] <= x_bounds[1] + bound_pad
        {
            written = push_unique_point(out, written, hit);
            if written == out.len() {
                break;
            }
        }
    }
    written
}

/// Linearly interpolates segment `(p0, p1)` at horizontal coordinate `x`.
#[inline]
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn eval_segment_at_x(p0: [f64; 2], p1: [f64; 2], x: f64) -> f64 {
    eval_segment_at_x_raw(p0, p1, x)
}

#[inline(always)]
fn eval_segment_at_x_raw(p0: [f64; 2], p1: [f64; 2], x: f64) -> f64 {
    let dx = p1[0] - p0[0];
    if dx == 0.0 || dx.abs() <= f64::EPSILON * p0[0].abs().max(p1[0].abs()) {
        return p0[1] + 0.5 * (p1[1] - p0[1]);
    }
    let t = ((x - p0[0]) / dx).clamp(0.0, 1.0);
    p0[1] + t * (p1[1] - p0[1])
}

/// Computes the exact 2D intersection of closed line segments `(a0, a1)` and `(b0, b1)`.
#[cfg_attr(feature = "std", verified_engine::verified)]
pub fn segment_intersection_2d(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
) -> Option<[f64; 2]> {
    segment_intersection_2d_raw(a0, a1, b0, b1)
}

#[inline]
fn segment_intersection_2d_raw(
    a0: [f64; 2],
    a1: [f64; 2],
    b0: [f64; 2],
    b1: [f64; 2],
) -> Option<[f64; 2]> {
    let rx = a1[0] - a0[0];
    let ry = a1[1] - a0[1];
    let sx = b1[0] - b0[0];
    let sy = b1[1] - b0[1];
    let denom = RealField::diff_of_products(rx, sy, ry, sx);
    let cross_scale = (rx.abs() * sy.abs()).max(ry.abs() * sx.abs());
    if !denom.is_finite() || denom == 0.0 || denom.abs() <= f64::EPSILON * cross_scale {
        return None;
    }
    let qpx = b0[0] - a0[0];
    let qpy = b0[1] - a0[1];
    let t = RealField::diff_of_products(qpx, sy, qpy, sx) / denom;
    let u = RealField::diff_of_products(qpx, ry, qpy, rx) / denom;
    let param_tol = 64.0 * f64::EPSILON;
    if (-param_tol..=1.0 + param_tol).contains(&t) && (-param_tol..=1.0 + param_tol).contains(&u) {
        let tc = t.clamp(0.0, 1.0);
        Some([a0[0] + tc * rx, a0[1] + tc * ry])
    } else {
        None
    }
}

#[inline(always)]
fn finite_seg(p0: [f64; 2], p1: [f64; 2]) -> bool {
    p0[0].is_finite() && p0[1].is_finite() && p1[0].is_finite() && p1[1].is_finite()
}

#[inline]
fn push_unique_point(out: &mut [[f64; 2]], written: usize, candidate: [f64; 2]) -> usize {
    for prev in &out[..written] {
        let tol_x =
            (1024.0 * f64::EPSILON * prev[0].abs().max(candidate[0].abs())).max(f64::MIN_POSITIVE);
        let tol_y =
            (1024.0 * f64::EPSILON * prev[1].abs().max(candidate[1].abs())).max(f64::MIN_POSITIVE);
        if (prev[0] - candidate[0]).abs() <= tol_x && (prev[1] - candidate[1]).abs() <= tol_y {
            return written;
        }
    }
    out[written] = candidate;
    written + 1
}
