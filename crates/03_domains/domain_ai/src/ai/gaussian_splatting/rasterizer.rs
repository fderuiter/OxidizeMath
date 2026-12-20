//! Zero-allocation 16x16 tiled 2D Gaussian splat rasterizer with Schur scanline recurrence.

// [cite:gaussian_splatting]

use super::raster_workspace::{
    PreparedSplat, SPLAT_TILE_DIM, SplatRasterGrid, SplatRasterWorkspace,
};
use super::structs::Gaussian2D;
use math_commons::math_kernel::types::flatten_2d_index;

#[path = "rasterizer_tile.rs"]
mod tile;

/// Quadratic power cutoff matching [`super::rendering::evaluate_gaussian_opacity`].
const POWER_CUTOFF: f64 = -16.0;
const NEG_DEF_DET_EPS: f64 = 1.0e-18;
const BOUND_EPS: f64 = 1.0e-9;
const TILE_PIXELS: usize = SPLAT_TILE_DIM * SPLAT_TILE_DIM;

/// Rasterizes depth-sorted 2D Gaussians into `workspace` using 16x16 CSR tile binning,
/// tight `-16.0` conic bounding boxes, Schur scanline recurrence, and early-ray termination.
///
/// # Mathematical Formulation
///
/// Each splat evaluates $Q(\Delta x, \Delta y) = a\,\Delta x^2 + 2 b\,\Delta x\,\Delta y + c\,\Delta y^2$
/// over its active region $Q \in [-16, 0]$. For negative-definite conics ($a < 0, c < 0,
/// \det = a c - b^2 > 0$), tight axis bounds follow from the Schur complement:
/// $$|\Delta x| \le \sqrt{\frac{-16 c}{a c - b^2}}, \qquad |\Delta y| \le \sqrt{\frac{-16 a}{a c - b^2}}$$
/// Active tile rows advance $Q$ along $\Delta x \mapsto \Delta x + \text{step\_x}$ via finite
/// differences ($\Delta Q_0 = (2 a\,\Delta x_0 + 2 b\,\Delta y + a\,\text{step\_x})\,\text{step\_x}$,
/// $\Delta^2 Q = 2 a\,\text{step\_x}^2$) and composite front-to-back until $T < 10^{-4}$.
///
/// # Domain of Validity
///
/// Requires `grid.is_valid()` with `grid.width <= workspace.max_width()` and
/// `grid.height <= workspace.max_height()`. Splats beyond `workspace.max_splats()` or with
/// non-finite attributes or non-positive opacity are skipped without heap allocation.
///
/// # Stability
///
/// Re-initializing the scanline recurrence at each 16-pixel tile row bounds quadratic drift
/// to $\mathcal{O}(16\,\epsilon_{\text{mach}})$, matching [`super::rendering::blend_gaussians`]
/// within $10^{-7}$ across positive and negative grid steps.
///
/// # Example
///
/// ```rust
/// # use domain_ai::__doctest_facade as math_explorer;
/// use math_explorer::ai::gaussian_splatting::{
///     Gaussian2D, SplatRasterGrid, SplatRasterWorkspace, rasterize_gaussians_into,
/// };
/// use math_explorer::engine_linalg::{Mat2 as Matrix2, Point2, Vec3 as Vector3};
///
/// let splat = Gaussian2D {
///     mean: Point2::new(0.0, 0.0),
///     conic: Matrix2::from_diagonal_element(-0.5),
///     opacity: 0.8,
///     color: Vector3::new(1.0, 0.2, 0.1),
///     depth: 1.0,
/// };
/// let grid = SplatRasterGrid::centered_viewport(16, 16, 2.0, 2.0, [0.0, 0.0]);
/// let mut ws = SplatRasterWorkspace::new(16, 16, 8);
/// rasterize_gaussians_into(&[splat], grid, &mut ws);
/// assert_eq!(ws.rgba_pixels().len(), 256);
/// ```
#[verified_engine::verified]
pub fn rasterize_gaussians_into(
    sorted_gaussians: &[Gaussian2D],
    grid: SplatRasterGrid,
    workspace: &mut SplatRasterWorkspace,
) {
    if !grid.is_valid()
        || grid.width > workspace.max_width()
        || grid.height > workspace.max_height()
    {
        workspace.set_active_dims(0, 0);
        return;
    }

    let pixel_count = grid.pixel_count();
    let tile_cols = grid.tile_cols();
    let tile_rows = grid.tile_rows();
    let tile_count = tile_cols * tile_rows;
    let splat_limit = sorted_gaussians.len().min(workspace.max_splats());

    workspace.set_active_dims(grid.width, grid.height);
    let (prepared, tile_counts, tile_offsets, tile_cursors, tile_indices, rgba_buf) =
        workspace.split_buffers_mut();

    if splat_limit == 0 {
        rgba_buf[..pixel_count].fill([0.0; 4]);
        return;
    }

    tile_counts[..tile_count].fill(0);
    let prepared_count = prepare_and_count_tiles(
        &sorted_gaussians[..splat_limit],
        grid,
        tile_cols,
        prepared,
        &mut tile_counts[..tile_count],
    );

    if prepared_count == 0 {
        rgba_buf[..pixel_count].fill([0.0; 4]);
        return;
    }

    build_csr_bins(
        grid,
        &prepared[..prepared_count],
        (tile_cols, tile_count),
        &tile_counts[..tile_count],
        (
            &mut tile_offsets[..=tile_count],
            &mut tile_cursors[..tile_count],
            tile_indices,
        ),
    );

    rasterize_all_tiles(
        grid,
        tile_cols,
        tile_rows,
        &prepared[..prepared_count],
        &tile_offsets[..=tile_count],
        tile_indices,
        &mut rgba_buf[..pixel_count],
    );
}

#[inline]
fn axis_pixel_range(
    center: f64,
    half_span: f64,
    origin: f64,
    step: f64,
    dim: usize,
) -> Option<(u32, u32)> {
    let u0 = (center - half_span - origin) / step;
    let u1 = (center + half_span - origin) / step;
    if !u0.is_finite() || !u1.is_finite() {
        return None;
    }
    let u_min = u0.min(u1);
    let u_max = u0.max(u1);
    let max_idx = (dim - 1) as f64;
    if u_max + BOUND_EPS < 0.0 || u_min - BOUND_EPS > max_idx {
        return None;
    }
    let lo = (u_min - BOUND_EPS).ceil().max(0.0) as usize;
    let hi = (u_max + BOUND_EPS).floor().min(max_idx) as usize;
    (lo <= hi).then_some((lo as u32, hi as u32))
}

#[inline]
fn recurrence_factors(
    a: f64,
    b: f64,
    c: f64,
    grid: SplatRasterGrid,
    is_neg_def: bool,
) -> (f64, f64, f64, f64, f64, f64, u32) {
    let ddp_x = 2.0 * a * grid.step_x * grid.step_x;
    let ddp_y = 2.0 * c * grid.step_y * grid.step_y;
    let ddp_xy = 2.0 * b * grid.step_x * grid.step_y;
    let can_recur = is_neg_def && ddp_x > -32.0 && ddp_y > -32.0 && ddp_xy.abs() < 32.0;
    let (r_x, r_y, r_xy) = if can_recur {
        (ddp_x.exp(), ddp_y.exp(), ddp_xy.exp())
    } else {
        (0.0, 0.0, 0.0)
    };
    (ddp_x, ddp_y, ddp_xy, r_x, r_y, r_xy, u32::from(can_recur))
}

fn prepare_single_splat(g: &Gaussian2D, grid: SplatRasterGrid) -> Option<PreparedSplat> {
    if !g.mean.x.is_finite()
        || !g.mean.y.is_finite()
        || !g.opacity.is_finite()
        || g.opacity <= 0.0
        || !g.color.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let (a, b, c) = (g.conic[(0, 0)], g.conic[(0, 1)], g.conic[(1, 1)]);
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return None;
    }

    let det = a * c - b * b;
    let is_neg_def = a < 0.0 && c < 0.0 && det.is_finite() && det > NEG_DEF_DET_EPS;
    let ((px_x0, px_x1), (px_y0, px_y1), inv_a, det_over_a) = if is_neg_def {
        let rx = (POWER_CUTOFF * c / det).max(0.0).sqrt();
        let ry = (POWER_CUTOFF * a / det).max(0.0).sqrt();
        let xr = axis_pixel_range(g.mean.x, rx, grid.origin_x, grid.step_x, grid.width)?;
        let yr = axis_pixel_range(g.mean.y, ry, grid.origin_y, grid.step_y, grid.height)?;
        (xr, yr, 1.0 / a, det / a)
    } else {
        (
            (0, (grid.width - 1) as u32),
            (0, (grid.height - 1) as u32),
            0.0,
            0.0,
        )
    };
    let (ddp_x, ddp_y, ddp_xy, r_x, r_y, r_xy, can_recur) =
        recurrence_factors(a, b, c, grid, is_neg_def);
    let w_cutoff = g.opacity * POWER_CUTOFF.exp();

    Some(PreparedSplat {
        mean_x: g.mean.x,
        mean_y: g.mean.y,
        a,
        b,
        c,
        opacity: g.opacity,
        color_r: g.color.x,
        color_g: g.color.y,
        color_b: g.color.z,
        inv_a,
        det_over_a,
        ddp_x,
        ddp_y,
        ddp_xy,
        r_x,
        r_y,
        r_xy,
        w_cutoff,
        px_x0,
        px_x1,
        px_y0,
        px_y1,
        is_neg_def: u32::from(is_neg_def),
        can_recur,
    })
}

#[inline]
fn tile_intersects_splat_ellipse(
    s: &PreparedSplat,
    grid: SplatRasterGrid,
    tx: usize,
    ty: usize,
) -> bool {
    if s.is_neg_def == 0 {
        return true;
    }
    let x0 = tx * SPLAT_TILE_DIM;
    let x1 = (x0 + SPLAT_TILE_DIM).min(grid.width) - 1;
    let y0 = ty * SPLAT_TILE_DIM;
    let y1 = (y0 + SPLAT_TILE_DIM).min(grid.height) - 1;

    let dx_a = (grid.origin_x + (x0 as f64) * grid.step_x) - s.mean_x;
    let dx_b = (grid.origin_x + (x1 as f64) * grid.step_x) - s.mean_x;
    let dx_min = dx_a.min(dx_b);
    let dx_max = dx_a.max(dx_b);

    let dy_a = (grid.origin_y + (y0 as f64) * grid.step_y) - s.mean_y;
    let dy_b = (grid.origin_y + (y1 as f64) * grid.step_y) - s.mean_y;
    let dy_min = dy_a.min(dy_b);
    let dy_max = dy_a.max(dy_b);

    if dx_min <= 0.0 && dx_max >= 0.0 && dy_min <= 0.0 && dy_max >= 0.0 {
        return true;
    }

    let inv_c = 1.0 / s.c;
    let eval_q = |dx: f64, dy: f64| s.a * dx * dx + 2.0 * s.b * dx * dy + s.c * dy * dy;
    let dx_top = (-s.b * s.inv_a * dy_min).clamp(dx_min, dx_max);
    let dx_bot = (-s.b * s.inv_a * dy_max).clamp(dx_min, dx_max);
    let dy_left = (-s.b * inv_c * dx_min).clamp(dy_min, dy_max);
    let dy_right = (-s.b * inv_c * dx_max).clamp(dy_min, dy_max);

    let q_max = eval_q(dx_top, dy_min)
        .max(eval_q(dx_bot, dy_max))
        .max(eval_q(dx_min, dy_left))
        .max(eval_q(dx_max, dy_right));
    q_max >= POWER_CUTOFF - BOUND_EPS
}

fn prepare_and_count_tiles(
    splats: &[Gaussian2D],
    grid: SplatRasterGrid,
    tile_cols: usize,
    prepared: &mut [PreparedSplat],
    tile_counts: &mut [u32],
) -> usize {
    let mut count = 0usize;
    for g in splats {
        let Some(rec) = prepare_single_splat(g, grid) else {
            continue;
        };
        let tx0 = (rec.px_x0 as usize) / SPLAT_TILE_DIM;
        let tx1 = (rec.px_x1 as usize) / SPLAT_TILE_DIM;
        let ty0 = (rec.px_y0 as usize) / SPLAT_TILE_DIM;
        let ty1 = (rec.px_y1 as usize) / SPLAT_TILE_DIM;
        let mut tile_hits = 0u32;
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                if tile_intersects_splat_ellipse(&rec, grid, tx, ty) {
                    tile_counts[flatten_2d_index(tx, ty, tile_cols)] += 1;
                    tile_hits += 1;
                }
            }
        }
        if tile_hits > 0 {
            prepared[count] = rec;
            count += 1;
        }
    }
    count
}

fn build_csr_bins(
    grid: SplatRasterGrid,
    prepared: &[PreparedSplat],
    (tile_cols, tile_count): (usize, usize),
    tile_counts: &[u32],
    (tile_offsets, tile_cursors, tile_indices): (&mut [u32], &mut [u32], &mut [u32]),
) {
    let mut running = 0u32;
    for t in 0..tile_count {
        tile_offsets[t] = running;
        tile_cursors[t] = running;
        running += tile_counts[t];
    }
    tile_offsets[tile_count] = running;

    for (idx, rec) in prepared.iter().enumerate() {
        let tx0 = (rec.px_x0 as usize) / SPLAT_TILE_DIM;
        let tx1 = (rec.px_x1 as usize) / SPLAT_TILE_DIM;
        let ty0 = (rec.px_y0 as usize) / SPLAT_TILE_DIM;
        let ty1 = (rec.px_y1 as usize) / SPLAT_TILE_DIM;
        let splat_id = idx as u32;
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                if !tile_intersects_splat_ellipse(rec, grid, tx, ty) {
                    continue;
                }
                let tile_id = flatten_2d_index(tx, ty, tile_cols);
                let pos = tile_cursors[tile_id] as usize;
                tile_indices[pos] = splat_id;
                tile_cursors[tile_id] = (pos + 1) as u32;
            }
        }
    }
}

fn rasterize_all_tiles(
    grid: SplatRasterGrid,
    tile_cols: usize,
    tile_rows: usize,
    prepared: &[PreparedSplat],
    tile_offsets: &[u32],
    tile_indices: &[u32],
    rgba_buf: &mut [[f64; 4]],
) {
    let mut tile_r = [0.0_f64; TILE_PIXELS];
    let mut tile_g = [0.0_f64; TILE_PIXELS];
    let mut tile_b = [0.0_f64; TILE_PIXELS];
    let mut tile_t = [1.0_f64; TILE_PIXELS];

    for ty in 0..tile_rows {
        let y0 = ty * SPLAT_TILE_DIM;
        let y1 = (y0 + SPLAT_TILE_DIM).min(grid.height);
        for tx in 0..tile_cols {
            let x0 = tx * SPLAT_TILE_DIM;
            let x1 = (x0 + SPLAT_TILE_DIM).min(grid.width);
            let tile_id = flatten_2d_index(tx, ty, tile_cols);
            let start = tile_offsets[tile_id] as usize;
            let end = tile_offsets[tile_id + 1] as usize;
            if start == end {
                clear_tile_output(grid.width, x0, x1, y0, y1, rgba_buf);
                continue;
            }
            tile::rasterize_single_tile(
                grid,
                (x0, x1, y0, y1),
                prepared,
                &tile_indices[start..end],
                (&mut tile_r, &mut tile_g, &mut tile_b, &mut tile_t),
                rgba_buf,
            );
        }
    }
}

#[inline]
fn clear_tile_output(
    width: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    rgba_buf: &mut [[f64; 4]],
) {
    for gy in y0..y1 {
        let row_start = flatten_2d_index(x0, gy, width);
        let row_end = row_start + (x1 - x0);
        rgba_buf[row_start..row_end].fill([0.0; 4]);
    }
}

#[cfg(test)]
#[path = "rasterizer_tests.rs"]
mod tests;
