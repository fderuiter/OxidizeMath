use crate::error::FluidError;
use math_commons::math_kernel::types::flatten_2d_index;
use pure_math::pure_math::analysis::evolution::DoubleBufferedState;

/// State container for Lattice Boltzmann Simulation.
///
/// Holds the distribution functions and macroscopic variables in row-major
/// Structure-of-Arrays (SoA) layout with `Q` contiguous directional planes.
/// This struct is purely a data holder and does not implement the solver logic.
#[derive(Debug, Clone)]
pub struct LatticeState<const Q: usize> {
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Distribution functions stored as `Q` contiguous row-major directional planes (`Q * cells`).
    pub(crate) f: Vec<f64>,
    /// Secondary double-buffer for fused streaming and collision (`Q * cells`).
    pub(crate) f_new: Vec<f64>,
    /// Macroscopic density in row-major order.
    pub(crate) rho: Vec<f64>,
    /// Macroscopic velocity X in row-major order.
    pub(crate) ux: Vec<f64>,
    /// Macroscopic velocity Y in row-major order.
    pub(crate) uy: Vec<f64>,
    /// Boolean grid for obstacles in row-major order (`true` = solid).
    pub(crate) obstacles: Vec<bool>,
    /// Per-row obstacle presence flag (`true` if any cell in row `y` is solid).
    pub(crate) row_has_obstacle: Vec<bool>,
    /// Cached finiteness flag across density and velocity fields.
    pub(crate) is_finite: bool,
    /// Drag force accumulated during the most recent streaming bounce-back pass.
    pub(crate) last_drag_force: f64,
    /// Lift force accumulated during the most recent streaming bounce-back pass.
    pub(crate) last_lift_force: f64,
    /// Whether `last_drag_force` and `last_lift_force` come from a completed streaming pass.
    pub(crate) has_stepped_forces: bool,
}

impl<const Q: usize> DoubleBufferedState for LatticeState<Q> {
    fn swap_buffers(&mut self) {
        std::mem::swap(&mut self.f, &mut self.f_new);
    }
}

impl<const Q: usize> LatticeState<Q> {
    /// Fallibly constructs a new Lattice Boltzmann state grid with checked allocation bounds.
    ///
    /// Returns [`FluidError::GridDimensionsOverflow`] if `width * height` or the byte footprint of
    /// a distribution buffer overflows addressable memory (`isize::MAX`).
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn try_new(width: usize, height: usize) -> Result<Self, FluidError> {
        let cell_bytes = std::mem::size_of::<[f64; Q]>().max(1);
        let Some(cells) = width.checked_mul(height) else {
            return Err(FluidError::GridDimensionsOverflow { width, height });
        };
        let Some(total_f) = cells.checked_mul(Q) else {
            return Err(FluidError::GridDimensionsOverflow { width, height });
        };
        let valid_capacity = cells
            .checked_mul(cell_bytes)
            .is_some_and(|bytes| bytes <= isize::MAX as usize);
        if !valid_capacity {
            return Err(FluidError::GridDimensionsOverflow { width, height });
        }
        Ok(Self {
            width,
            height,
            f: vec![0.0; total_f],
            f_new: vec![0.0; total_f],
            rho: vec![1.0; cells],
            ux: vec![0.0; cells],
            uy: vec![0.0; cells],
            obstacles: vec![false; cells],
            row_has_obstacle: vec![false; height],
            is_finite: true,
            last_drag_force: 0.0,
            last_lift_force: 0.0,
            has_stepped_forces: false,
        })
    }

    /// Creates a new state with the given dimensions.
    /// Initialized with:
    /// - Density = 1.0
    /// - Velocity = 0.0
    /// - f = 0.0 (Caller must initialize equilibrium)
    #[verified_engine::verified]
    pub fn new(width: usize, height: usize) -> Self {
        Self::try_new(width, height).expect("Grid dimensions too large")
    }

    /// Checks if the coordinates are within the grid.
    #[inline]
    #[verified_engine::verified]
    pub fn is_valid(&self, x: usize, y: usize) -> bool {
        x < self.width && y < self.height
    }

    // --- Crate-Internal Row-Major SoA Helpers ---

    #[inline]
    #[verified_engine::verified]
    pub(crate) fn cells(&self) -> usize {
        self.width * self.height
    }

    #[inline]
    #[verified_engine::verified]
    pub(crate) fn cell_index(&self, x: usize, y: usize) -> usize {
        flatten_2d_index(x, y, self.width)
    }

    #[inline]
    #[verified_engine::verified]
    pub(crate) fn f_index(&self, k: usize, idx: usize) -> usize {
        flatten_2d_index(idx, k, self.cells())
    }

    #[inline]
    #[verified_engine::verified]
    pub(crate) fn set_f(&mut self, idx: usize, values: [f64; Q]) {
        let cells = self.cells();
        for (k, val) in values.into_iter().enumerate() {
            self.f[flatten_2d_index(idx, k, cells)] = val;
        }
    }

    #[inline]
    #[verified_engine::verified]
    pub(crate) fn set_f_both(&mut self, idx: usize, values: [f64; Q]) {
        let cells = self.cells();
        for (k, val) in values.into_iter().enumerate() {
            let off = flatten_2d_index(idx, k, cells);
            self.f[off] = val;
            self.f_new[off] = val;
        }
    }

    #[inline]
    #[verified_engine::verified]
    pub(crate) fn fill_f(&mut self, values: [f64; Q]) {
        let cells = self.cells();
        for (k, val) in values.into_iter().enumerate() {
            let range = k * cells..(k + 1) * cells;
            self.f[range.clone()].fill(val);
            self.f_new[range].fill(val);
        }
    }

    #[inline]
    #[verified_engine::verified]
    pub(crate) fn set_obstacle_at(&mut self, x: usize, y: usize, is_obstacle: bool) {
        if x >= self.width || y >= self.height {
            return;
        }
        let idx = flatten_2d_index(x, y, self.width);
        let was_obstacle = self.obstacles[idx];
        self.obstacles[idx] = is_obstacle;
        if is_obstacle {
            self.ux[idx] = 0.0;
            self.uy[idx] = 0.0;
            self.row_has_obstacle[y] = true;
        } else if was_obstacle {
            let row_start = flatten_2d_index(0, y, self.width);
            self.row_has_obstacle[y] = self.obstacles[row_start..row_start + self.width]
                .iter()
                .any(|&obs| obs);
        }
    }

    #[inline]
    #[verified_engine::verified]
    pub(crate) fn refresh_row_obstacles(&mut self) {
        if self.width == 0 {
            self.row_has_obstacle.fill(false);
            return;
        }
        for (flag, row) in self
            .row_has_obstacle
            .iter_mut()
            .zip(self.obstacles.chunks_exact(self.width))
        {
            *flag = row.iter().any(|&obs| obs);
        }
    }

    #[inline]
    #[verified_engine::verified]
    pub(crate) fn clear_obstacles_flags(&mut self) {
        self.obstacles.fill(false);
        self.row_has_obstacle.fill(false);
    }

    // --- Public Accessors ---

    /// Returns the width of the lattice grid.
    #[verified_engine::verified]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Returns the height of the lattice grid.
    #[verified_engine::verified]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Returns a slice of the macroscopic density field.
    #[verified_engine::verified]
    pub fn density(&self) -> &[f64] {
        self.rho.as_slice()
    }

    /// Returns a slice of the macroscopic X-velocity field.
    #[verified_engine::verified]
    pub fn velocity_x(&self) -> &[f64] {
        self.ux.as_slice()
    }

    /// Returns a slice of the macroscopic Y-velocity field.
    #[verified_engine::verified]
    pub fn velocity_y(&self) -> &[f64] {
        self.uy.as_slice()
    }

    /// Returns a slice of the obstacle mask (true = obstacle).
    #[verified_engine::verified]
    pub fn obstacles(&self) -> &[bool] {
        self.obstacles.as_slice()
    }
}
