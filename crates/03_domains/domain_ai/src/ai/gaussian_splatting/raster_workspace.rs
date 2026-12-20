//! Pre-allocated `OwnedByteArena`-backed workspace for zero-allocation 2D Gaussian tile rasterization.

// [cite:gaussian_splatting]

use bytemuck::{Pod, Zeroable};
use engine_linalg::Vec3 as Vector3;
use math_commons::math_kernel::types::flatten_2d_index;
use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};

/// Edge length (in pixels) of each square CPU rasterization tile (`16 × 16 = 256` pixels).
pub const SPLAT_TILE_DIM: usize = 16;

/// Affine 2D pixel grid mapping column/row indices `(x, y)` to image-plane coordinates.
///
/// # Mathematical Definition
///
/// Pixel `(x, y)` with $0 \le x < \text{width}$ and $0 \le y < \text{height}$ is sampled at
/// $$p(x, y) = \bigl(\text{origin\_x} + x \cdot \text{step\_x},\; \text{origin\_y} + y \cdot \text{step\_y}\bigr)$$
/// supporting both positive and negative axis increments (`step_x`, `step_y`).
///
/// # Domain of Validity
///
/// Requires `width > 0`, `height > 0`, finite origin/step coordinates, and non-zero
/// `step_x` and `step_y`.
///
/// # Stability
///
/// Grid coordinates are evaluated in IEEE-754 `f64` with `flatten_2d_index(x, y, width)`
/// row-major indexing.
///
/// # Example
///
/// ```rust
/// # use domain_ai::__doctest_facade as math_explorer;
/// use math_explorer::ai::gaussian_splatting::SplatRasterGrid;
///
/// let grid = SplatRasterGrid::centered_viewport(32, 32, 2.5, 2.5, [0.0, 0.0]);
/// assert!(grid.is_valid());
/// assert_eq!(grid.pixel_count(), 1024);
/// assert_eq!(grid.tile_cols(), 2);
/// assert_eq!(grid.tile_rows(), 2);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplatRasterGrid {
    /// Horizontal pixel count (`width > 0`).
    pub width: usize,
    /// Vertical pixel count (`height > 0`).
    pub height: usize,
    /// Image-plane $x$ coordinate of column `0`.
    pub origin_x: f64,
    /// Image-plane $y$ coordinate of row `0`.
    pub origin_y: f64,
    /// Signed image-plane increment per column step ($\Delta x \ne 0$).
    pub step_x: f64,
    /// Signed image-plane increment per row step ($\Delta y \ne 0$).
    pub step_y: f64,
}

impl SplatRasterGrid {
    /// Constructs a centered viewport grid spanning `pan[0] ± x_half` (left-to-right)
    /// and `pan[1] ± y_half` (top-to-bottom, negative `step_y`).
    #[inline]
    #[must_use]
    pub fn centered_viewport(
        width: usize,
        height: usize,
        x_half: f64,
        y_half: f64,
        pan: [f64; 2],
    ) -> Self {
        let step_x = if width > 0 {
            (2.0 * x_half) / (width as f64)
        } else {
            0.0
        };
        let step_y = if height > 0 {
            -(2.0 * y_half) / (height as f64)
        } else {
            0.0
        };
        Self {
            width,
            height,
            origin_x: pan[0] - x_half + 0.5 * step_x,
            origin_y: pan[1] + y_half + 0.5 * step_y,
            step_x,
            step_y,
        }
    }

    /// Returns `true` when dimensions are positive and all affine parameters are finite and non-zero.
    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self.origin_x.is_finite()
            && self.origin_y.is_finite()
            && self.step_x.is_finite()
            && self.step_y.is_finite()
            && self.step_x != 0.0
            && self.step_y != 0.0
    }

    /// Total pixel count `width * height`.
    #[inline]
    #[must_use]
    pub const fn pixel_count(&self) -> usize {
        self.width.saturating_mul(self.height)
    }

    /// Number of `SPLAT_TILE_DIM`-wide tile columns covering `width`.
    #[inline]
    #[must_use]
    pub const fn tile_cols(&self) -> usize {
        self.width.div_ceil(SPLAT_TILE_DIM)
    }

    /// Number of `SPLAT_TILE_DIM`-tall tile rows covering `height`.
    #[inline]
    #[must_use]
    pub const fn tile_rows(&self) -> usize {
        self.height.div_ceil(SPLAT_TILE_DIM)
    }
}

/// Packed, `Pod`-safe per-splat conic and bounding-box record stored inside [`SplatRasterWorkspace`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(super) struct PreparedSplat {
    pub(super) mean_x: f64,
    pub(super) mean_y: f64,
    pub(super) a: f64,
    pub(super) b: f64,
    pub(super) c: f64,
    pub(super) opacity: f64,
    pub(super) color_r: f64,
    pub(super) color_g: f64,
    pub(super) color_b: f64,
    pub(super) inv_a: f64,
    pub(super) det_over_a: f64,
    pub(super) ddp_x: f64,
    pub(super) ddp_y: f64,
    pub(super) ddp_xy: f64,
    pub(super) r_x: f64,
    pub(super) r_y: f64,
    pub(super) r_xy: f64,
    pub(super) w_cutoff: f64,
    pub(super) px_x0: u32,
    pub(super) px_x1: u32,
    pub(super) px_y0: u32,
    pub(super) px_y1: u32,
    pub(super) is_neg_def: u32,
    pub(super) can_recur: u32,
}

#[derive(Clone, Copy, Debug)]
struct SplatRasterRegions {
    prepared: ArenaRegion<PreparedSplat>,
    tile_counts: ArenaRegion<u32>,
    tile_offsets: ArenaRegion<u32>,
    tile_write_cursors: ArenaRegion<u32>,
    tile_splat_indices: ArenaRegion<u32>,
    rgba_buffer: ArenaRegion<[f64; 4]>,
}

fn build_splat_raster_arena(
    max_width: usize,
    max_height: usize,
    max_splats: usize,
) -> (OwnedByteArena, SplatRasterRegions) {
    let tile_cols = max_width.div_ceil(SPLAT_TILE_DIM).max(1);
    let tile_rows = max_height.div_ceil(SPLAT_TILE_DIM).max(1);
    let max_tiles = tile_cols.saturating_mul(tile_rows);
    let max_entries = max_splats.saturating_mul(max_tiles);
    let max_pixels = max_width.saturating_mul(max_height);

    let mut layout = ArenaLayout::new();
    let prepared = layout
        .reserve::<PreparedSplat>(max_splats)
        .expect("prepared splat layout");
    let tile_counts = layout
        .reserve::<u32>(max_tiles)
        .expect("tile_counts layout");
    let tile_offsets = layout
        .reserve::<u32>(max_tiles + 1)
        .expect("tile_offsets layout");
    let tile_write_cursors = layout
        .reserve::<u32>(max_tiles)
        .expect("tile_write_cursors layout");
    let tile_splat_indices = layout
        .reserve::<u32>(max_entries)
        .expect("tile_splat_indices layout");
    let rgba_buffer = layout
        .reserve::<[f64; 4]>(max_pixels)
        .expect("rgba_buffer layout");
    let arena = OwnedByteArena::from_layout(&layout);

    (
        arena,
        SplatRasterRegions {
            prepared,
            tile_counts,
            tile_offsets,
            tile_write_cursors,
            tile_splat_indices,
            rgba_buffer,
        },
    )
}

pub(super) type RasterMutSlices<'a> = (
    &'a mut [PreparedSplat],
    &'a mut [u32],
    &'a mut [u32],
    &'a mut [u32],
    &'a mut [u32],
    &'a mut [[f64; 4]],
);

/// Pre-allocated single-arena workspace for zero-allocation 16x16 tiled Gaussian rasterization.
///
/// Backed by [`OwnedByteArena`] and `bytemuck::Pod` regions so repeated calls to
/// [`super::rasterize_gaussians_into`] perform zero heap allocations.
///
/// # Mathematical Role
///
/// Holds packed conic records, compressed-sparse-row (CSR) tile bins, and row-major
/// premultiplied `[r, g, b, alpha]` pixel accumulators for grids up to
/// `max_width × max_height` and `max_splats` primitives.
///
/// # Domain of Validity
///
/// Dimensions and splat capacity are clamped to at least `1` at construction. Calls to
/// [`super::rasterize_gaussians_into`] with grids within capacity never reallocate.
///
/// # Stability
///
/// All intermediate conic reciprocals, tile accumulators, and RGBA outputs use `f64`
/// precision matching [`super::rendering::blend_gaussians_rgba`].
///
/// # Example
///
/// ```rust
/// # use domain_ai::__doctest_facade as math_explorer;
/// use math_explorer::ai::gaussian_splatting::SplatRasterWorkspace;
///
/// let ws = SplatRasterWorkspace::new(32, 32, 64);
/// assert_eq!(ws.max_width(), 32);
/// assert_eq!(ws.max_height(), 32);
/// assert_eq!(ws.max_splats(), 64);
/// ```
#[derive(Clone, Debug)]
pub struct SplatRasterWorkspace {
    max_width: usize,
    max_height: usize,
    max_splats: usize,
    active_width: usize,
    active_height: usize,
    arena: OwnedByteArena,
    regions: SplatRasterRegions,
}

impl SplatRasterWorkspace {
    /// Allocates all CSR tile-binning tables and RGBA pixel buffers up front in one [`OwnedByteArena`].
    #[must_use]
    pub fn new(max_width: usize, max_height: usize, max_splats: usize) -> Self {
        let w = max_width.max(1);
        let h = max_height.max(1);
        let s = max_splats.max(1);
        let (arena, regions) = build_splat_raster_arena(w, h, s);
        Self {
            max_width: w,
            max_height: h,
            max_splats: s,
            active_width: 0,
            active_height: 0,
            arena,
            regions,
        }
    }

    /// Grows backing arena capacity if any requested dimension or splat count exceeds current limits.
    pub fn ensure_capacity(&mut self, max_width: usize, max_height: usize, max_splats: usize) {
        let w = max_width.max(1);
        let h = max_height.max(1);
        let s = max_splats.max(1);
        if w <= self.max_width && h <= self.max_height && s <= self.max_splats {
            return;
        }
        let next_w = self.max_width.max(w);
        let next_h = self.max_height.max(h);
        let next_s = self.max_splats.max(s);
        let (arena, regions) = build_splat_raster_arena(next_w, next_h, next_s);
        self.max_width = next_w;
        self.max_height = next_h;
        self.max_splats = next_s;
        self.active_width = 0;
        self.active_height = 0;
        self.arena = arena;
        self.regions = regions;
    }

    /// Maximum supported raster grid width.
    #[inline]
    #[must_use]
    pub const fn max_width(&self) -> usize {
        self.max_width
    }

    /// Maximum supported raster grid height.
    #[inline]
    #[must_use]
    pub const fn max_height(&self) -> usize {
        self.max_height
    }

    /// Maximum supported number of input 2D Gaussians per frame.
    #[inline]
    #[must_use]
    pub const fn max_splats(&self) -> usize {
        self.max_splats
    }

    /// Width of the most recently rasterized frame (`0` if uninitialized or invalid grid).
    #[inline]
    #[must_use]
    pub const fn active_width(&self) -> usize {
        self.active_width
    }

    /// Height of the most recently rasterized frame (`0` if uninitialized or invalid grid).
    #[inline]
    #[must_use]
    pub const fn active_height(&self) -> usize {
        self.active_height
    }

    /// Row-major premultiplied `[r, g, b, accum_alpha]` slice for the last rasterized frame.
    #[inline]
    #[must_use]
    pub fn rgba_pixels(&self) -> &[[f64; 4]] {
        let len = self.active_width.saturating_mul(self.active_height);
        &self.arena.region_slice(self.regions.rgba_buffer)[..len]
    }

    /// Reads premultiplied `[r, g, b, accum_alpha]` at `(x, y)` (`[0.0; 4]` if out of bounds).
    #[inline]
    #[must_use]
    pub fn pixel_rgba(&self, x: usize, y: usize) -> [f64; 4] {
        if x >= self.active_width || y >= self.active_height {
            return [0.0; 4];
        }
        let idx = flatten_2d_index(x, y, self.active_width);
        self.rgba_pixels()[idx]
    }

    /// Reads premultiplied RGB [`Vector3<f64>`] at `(x, y)` (zero vector if out of bounds).
    #[inline]
    #[must_use]
    pub fn pixel_rgb(&self, x: usize, y: usize) -> Vector3<f64> {
        let px = self.pixel_rgba(x, y);
        Vector3::new(px[0], px[1], px[2])
    }

    #[inline]
    pub(super) fn set_active_dims(&mut self, width: usize, height: usize) {
        self.active_width = width;
        self.active_height = height;
    }

    #[inline]
    pub(super) fn split_buffers_mut(&mut self) -> RasterMutSlices<'_> {
        let regs = self.regions;
        let mut cursor = self.arena.raw_cursor();
        let prepared = cursor.region_mut(regs.prepared);
        let tile_counts = cursor.region_mut(regs.tile_counts);
        let tile_offsets = cursor.region_mut(regs.tile_offsets);
        let tile_write_cursors = cursor.region_mut(regs.tile_write_cursors);
        let tile_splat_indices = cursor.region_mut(regs.tile_splat_indices);
        let rgba_buffer = cursor.region_mut(regs.rgba_buffer);
        (
            prepared,
            tile_counts,
            tile_offsets,
            tile_write_cursors,
            tile_splat_indices,
            rgba_buffer,
        )
    }
}
