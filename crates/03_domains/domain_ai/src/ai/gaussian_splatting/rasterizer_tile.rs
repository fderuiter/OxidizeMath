//! Per-tile 16x16 Schur recurrence and early-ray termination kernels for [`super::rasterize_gaussians_into`].

// [cite:gaussian_splatting]

use super::super::raster_workspace::{PreparedSplat, SPLAT_TILE_DIM, SplatRasterGrid};
use super::super::rendering::{MAX_SPLAT_ALPHA, TRANSMITTANCE_CUTOFF};
use super::{BOUND_EPS, POWER_CUTOFF, TILE_PIXELS};
use math_commons::math_kernel::types::flatten_2d_index;

struct TileAccumulators<'a> {
    r: &'a mut [f64; TILE_PIXELS],
    g: &'a mut [f64; TILE_PIXELS],
    b: &'a mut [f64; TILE_PIXELS],
    t: &'a mut [f64; TILE_PIXELS],
    row_active: [u8; SPLAT_TILE_DIM],
    active_pixels: usize,
}

pub(super) fn rasterize_single_tile(
    grid: SplatRasterGrid,
    bounds: (usize, usize, usize, usize),
    prepared: &[PreparedSplat],
    bin: &[u32],
    (tile_r, tile_g, tile_b, tile_t): (
        &mut [f64; TILE_PIXELS],
        &mut [f64; TILE_PIXELS],
        &mut [f64; TILE_PIXELS],
        &mut [f64; TILE_PIXELS],
    ),
    rgba_buf: &mut [[f64; 4]],
) {
    let (x0, x1, y0, y1) = bounds;
    let tile_w = x1 - x0;
    let tile_h = y1 - y0;
    let count = tile_w * tile_h;
    tile_r[..count].fill(0.0);
    tile_g[..count].fill(0.0);
    tile_b[..count].fill(0.0);
    tile_t[..count].fill(1.0);
    let mut row_active = [0u8; SPLAT_TILE_DIM];
    row_active[..tile_h].fill(tile_w as u8);
    let mut acc = TileAccumulators {
        r: tile_r,
        g: tile_g,
        b: tile_b,
        t: tile_t,
        row_active,
        active_pixels: count,
    };

    for &splat_id in bin {
        if acc.active_pixels == 0 {
            break;
        }
        accumulate_splat_in_tile(grid, &prepared[splat_id as usize], bounds, tile_w, &mut acc);
    }

    for ly in 0..tile_h {
        let gy = y0 + ly;
        let local_row = ly * tile_w;
        let global_row = flatten_2d_index(x0, gy, grid.width);
        for lx in 0..tile_w {
            let idx = local_row + lx;
            let accum_alpha = (1.0 - acc.t[idx]).clamp(0.0, 1.0);
            rgba_buf[global_row + lx] = [acc.r[idx], acc.g[idx], acc.b[idx], accum_alpha];
        }
    }
}

#[inline]
fn schur_row_span(
    s: &PreparedSplat,
    dy: f64,
    grid: SplatRasterGrid,
    x0: usize,
    x1: usize,
) -> Option<(usize, usize)> {
    if s.is_neg_def == 0 {
        return Some((x0, x1 - 1));
    }
    let q_max = s.det_over_a * dy * dy;
    if q_max < POWER_CUTOFF {
        return None;
    }
    let dx_center = -s.b * s.inv_a * dy;
    let dx_half = ((q_max - POWER_CUTOFF) * (-s.inv_a)).max(0.0).sqrt();
    let u0 = (s.mean_x + dx_center - dx_half - grid.origin_x) / grid.step_x;
    let u1 = (s.mean_x + dx_center + dx_half - grid.origin_x) / grid.step_x;
    if !u0.is_finite() || !u1.is_finite() {
        return None;
    }
    let u_min = u0.min(u1);
    let u_max = u0.max(u1);
    let max_x = (x1 - 1) as f64;
    if u_max + BOUND_EPS < (x0 as f64) || u_min - BOUND_EPS > max_x {
        return None;
    }
    let gx0 = (u_min - BOUND_EPS).ceil().max(x0 as f64) as usize;
    let gx1 = (u_max + BOUND_EPS).floor().min(max_x) as usize;
    (gx0 <= gx1).then_some((gx0, gx1))
}

fn accumulate_splat_in_tile(
    grid: SplatRasterGrid,
    s: &PreparedSplat,
    bounds: (usize, usize, usize, usize),
    tile_w: usize,
    acc: &mut TileAccumulators<'_>,
) {
    let (x0, x1, y0, y1) = bounds;
    let row_start = y0.max(s.px_y0 as usize);
    let row_end = (y1 - 1).min(s.px_y1 as usize);
    let col_start = x0.max(s.px_x0 as usize);
    let col_end = (x1 - 1).min(s.px_x1 as usize);
    if row_start > row_end || col_start > col_end {
        return;
    }

    let dx0 = (grid.origin_x + (col_start as f64) * grid.step_x) - s.mean_x;
    let dy0 = (grid.origin_y + (row_start as f64) * grid.step_y) - s.mean_y;
    let p0 = s.a * dx0 * dx0 + 2.0 * s.b * dx0 * dy0 + s.c * dy0 * dy0;

    if s.can_recur != 0 && p0 > -500.0 {
        let dpx0 = (2.0 * s.a * dx0 + 2.0 * s.b * dy0 + s.a * grid.step_x) * grid.step_x;
        let dpy0 = (2.0 * s.b * dx0 + 2.0 * s.c * dy0 + s.c * grid.step_y) * grid.step_y;
        accumulate_splat_2d_recurrence(
            s,
            (col_start - x0, col_end - x0, row_start - y0, row_end - y0),
            tile_w,
            (p0, dpx0, dpy0),
            acc,
        );
    } else {
        accumulate_splat_schur_rows(
            grid,
            s,
            (x0, x1, y0, row_start, row_end),
            tile_w,
            s.ddp_x,
            acc,
        );
    }
}

#[inline(always)]
fn composite_recurrence_row(
    s: &PreparedSplat,
    w_col0: f64,
    hx: &[f64],
    start: usize,
    acc: &mut TileAccumulators<'_>,
) -> u8 {
    let span_len = hx.len();
    let end = start + span_len;
    let row_r = &mut acc.r[start..end];
    let row_g = &mut acc.g[start..end];
    let row_b = &mut acc.b[start..end];
    let row_t = &mut acc.t[start..end];
    let mut terminated = 0u8;
    for i in 0..span_len {
        let t = row_t[i];
        let w = w_col0 * hx[i];
        let active = t >= TRANSMITTANCE_CUTOFF && w >= s.w_cutoff;
        let alpha = if active { w.min(MAX_SPLAT_ALPHA) } else { 0.0 };
        let contrib = alpha * t;
        row_r[i] += s.color_r * contrib;
        row_g[i] += s.color_g * contrib;
        row_b[i] += s.color_b * contrib;
        let next_t = t * (1.0 - alpha);
        row_t[i] = next_t;
        let just_terminated = active && next_t < TRANSMITTANCE_CUTOFF;
        terminated = terminated.wrapping_add(u8::from(just_terminated));
    }
    terminated
}

fn accumulate_splat_2d_recurrence(
    s: &PreparedSplat,
    (lx0, lx1, ly0, ly1): (usize, usize, usize, usize),
    tile_w: usize,
    (p_col0, dpx_col0, dpy_col0): (f64, f64, f64),
    acc: &mut TileAccumulators<'_>,
) {
    let span_len = lx1 - lx0 + 1;
    let mut hx = [0.0_f64; SPLAT_TILE_DIM];
    let mut h = 1.0;
    let mut mx = dpx_col0.exp();
    for slot in &mut hx[..span_len] {
        *slot = h;
        h *= mx;
        mx *= s.r_x;
    }

    let mut r_xy_pow = [1.0_f64; SPLAT_TILE_DIM];
    let has_cross = s.b != 0.0;
    if has_cross {
        let mut r_pow = 1.0;
        for slot in &mut r_xy_pow[..span_len] {
            *slot = r_pow;
            r_pow *= s.r_xy;
        }
    }

    let mut w_col0 = s.opacity * p_col0.exp();
    let mut my_col0 = dpy_col0.exp();
    for ly in ly0..=ly1 {
        if acc.row_active[ly] > 0 {
            let start = flatten_2d_index(lx0, ly, tile_w);
            let terminated = composite_recurrence_row(s, w_col0, &hx[..span_len], start, acc);
            acc.row_active[ly] = acc.row_active[ly].saturating_sub(terminated);
            acc.active_pixels = acc.active_pixels.saturating_sub(usize::from(terminated));
        }
        w_col0 *= my_col0;
        my_col0 *= s.r_y;
        if has_cross {
            for (h_slot, &r_slot) in hx[..span_len].iter_mut().zip(&r_xy_pow[..span_len]) {
                *h_slot *= r_slot;
            }
        }
    }
}

fn accumulate_splat_schur_rows(
    grid: SplatRasterGrid,
    s: &PreparedSplat,
    (x0, x1, y0, row_start, row_end): (usize, usize, usize, usize, usize),
    tile_w: usize,
    ddp: f64,
    acc: &mut TileAccumulators<'_>,
) {
    for gy in row_start..=row_end {
        let ly = gy - y0;
        if acc.row_active[ly] == 0 {
            continue;
        }
        let dy = (grid.origin_y + (gy as f64) * grid.step_y) - s.mean_y;
        let Some((gx0, gx1)) = schur_row_span(s, dy, grid, x0, x1) else {
            continue;
        };
        let dx0 = (grid.origin_x + (gx0 as f64) * grid.step_x) - s.mean_x;
        let mut power = s.a * dx0 * dx0 + 2.0 * s.b * dx0 * dy + s.c * dy * dy;
        let mut dp = (2.0 * s.a * dx0 + 2.0 * s.b * dy + s.a * grid.step_x) * grid.step_x;
        let local_row = ly * tile_w;

        for gx in gx0..=gx1 {
            let idx = local_row + (gx - x0);
            let t = acc.t[idx];
            if t >= TRANSMITTANCE_CUTOFF
                && power.is_finite()
                && (POWER_CUTOFF..=0.0).contains(&power)
            {
                let alpha = (s.opacity * power.exp()).clamp(0.0, MAX_SPLAT_ALPHA);
                if alpha > 0.0 {
                    let contrib = alpha * t;
                    acc.r[idx] += s.color_r * contrib;
                    acc.g[idx] += s.color_g * contrib;
                    acc.b[idx] += s.color_b * contrib;
                    let next_t = (t * (1.0 - alpha)).clamp(0.0, 1.0);
                    acc.t[idx] = next_t;
                    if next_t < TRANSMITTANCE_CUTOFF {
                        acc.row_active[ly] -= 1;
                        acc.active_pixels -= 1;
                    }
                }
            }
            power += dp;
            dp += ddp;
        }
    }
}
