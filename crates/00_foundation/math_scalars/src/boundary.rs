// [cite:math_scalars]
//! `#![no_std]` Cartesian grid boundary descriptors and ghost-cell sampling helpers for 1D, 2D, and 3D grids.

use crate::error::ScalarError;
use crate::traits::RealField;
use crate::workspace::{StepSize, flatten_2d_index, flatten_3d_index};

/// Spatial boundary condition descriptor applied along regular Cartesian grid boundaries.
///
/// Shared across Tier 1 (`oxidize_core`, `pure_math`), Tier 2 (`engine_pde`), and Tier 3 domain
/// finite-difference solvers without requiring `std` or `alloc`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum GridBoundary<T = f64> {
    /// Periodic wrap-around ($u(-1) = u(N - 1)$, $u(N) = u(0)$).
    #[default]
    Periodic,
    /// Cell-centered zero-flux Neumann boundary ($u(-1) = u(0)$, $u(N) = u(N - 1)$),
    /// strictly conserving discrete finite-volume sums.
    Neumann,
    /// Node-centered symmetric reflection Neumann boundary ($u(-1) = u(1)$, $u(N) = u(N - 2)$).
    SymmetricNeumann,
    /// Fixed exterior/boundary Dirichlet value $u_{\partial\Omega} = c$.
    Dirichlet(T),
}

impl<T> GridBoundary<T> {
    /// Returns `true` when boundary nodes are pinned to a fixed Dirichlet value.
    #[inline]
    #[must_use]
    pub const fn is_dirichlet(&self) -> bool {
        matches!(self, Self::Dirichlet(_))
    }

    /// Resolves `(prev_index, next_index)` around `i` along a single axis of length `len > 0`.
    ///
    /// For [`Self::Dirichlet`], returns clamped interior indices `(i.saturating_sub(1), (i + 1).min(len - 1))`;
    /// use [`Self::sample_1d`], [`Self::sample_2d`], or [`Self::sample_3d`] for Dirichlet value pinning.
    #[inline]
    #[must_use]
    pub const fn axis_neighbors(&self, i: usize, len: usize) -> (usize, usize) {
        if len <= 1 {
            return (0, 0);
        }
        match self {
            Self::Periodic => (
                if i > 0 { i - 1 } else { len - 1 },
                if i + 1 < len { i + 1 } else { 0 },
            ),
            Self::SymmetricNeumann => (
                if i > 0 { i - 1 } else { 1 },
                if i + 1 < len { i + 1 } else { len - 2 },
            ),
            Self::Neumann | Self::Dirichlet(_) => {
                let prev = i.saturating_sub(1);
                let next = if i + 1 < len { i + 1 } else { len - 1 };
                (prev, next)
            }
        }
    }

    /// Resolves a signed 1D lattice coordinate `i` against an axis of length `len`.
    ///
    /// Returns `None` if `len == 0` or if `self` is [`Self::Dirichlet`] and `i` lies outside `0..len`.
    #[inline]
    #[must_use]
    pub const fn resolve_axis_index(&self, i: isize, len: usize) -> Option<usize> {
        if len == 0 {
            return None;
        }
        let n = len as isize;
        match self {
            Self::Neumann => {
                if i < 0 {
                    Some(0)
                } else if i >= n {
                    Some(len - 1)
                } else {
                    Some(i as usize)
                }
            }
            Self::Periodic => Some(i.rem_euclid(n) as usize),
            Self::SymmetricNeumann => {
                if len == 1 {
                    Some(0)
                } else if i < 0 {
                    Some(1)
                } else if i >= n {
                    Some(len - 2)
                } else {
                    Some(i as usize)
                }
            }
            Self::Dirichlet(_) => {
                if i < 0 || i >= n {
                    None
                } else {
                    Some(i as usize)
                }
            }
        }
    }

    /// Resolves a signed 2D coordinate `(x, y)` into a flattened row-major index on a `width x height` grid.
    #[inline]
    #[must_use]
    pub const fn resolve_2d_index(
        &self,
        x: isize,
        y: isize,
        width: usize,
        height: usize,
    ) -> Option<usize> {
        let Some(rx) = self.resolve_axis_index(x, width) else {
            return None;
        };
        let Some(ry) = self.resolve_axis_index(y, height) else {
            return None;
        };
        Some(flatten_2d_index(rx, ry, width))
    }
}

impl<T: Copy> GridBoundary<T> {
    /// Resolves `(prev_val, curr_val, next_val)` around 1D cell `x` of slice `u` (length `>= n`).
    #[inline]
    #[must_use]
    pub fn sample_1d(&self, u: &[T], n: usize, x: usize) -> (T, T, T) {
        debug_assert!(n > 0 && x < n && u.len() >= n);
        let curr = u[x];
        if n == 1 {
            return match *self {
                Self::Dirichlet(val) => (val, val, val),
                _ => (curr, curr, curr),
            };
        }
        if let Self::Dirichlet(val) = *self {
            let prev = if x > 1 { u[x - 1] } else { val };
            let next = if x + 2 < n { u[x + 1] } else { val };
            let center = if x == 0 || x + 1 == n { val } else { curr };
            return (prev, center, next);
        }
        let (xm, xp) = self.axis_neighbors(x, n);
        (u[xm], curr, u[xp])
    }

    /// Resolves `(curr, left, right, up, down)` around 2D cell `(x, y)` on a `width x height` grid.
    #[inline]
    #[must_use]
    pub fn sample_2d(
        &self,
        u: &[T],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
    ) -> (T, T, T, T, T) {
        debug_assert!(width > 0 && height > 0 && x < width && y < height);
        debug_assert!(u.len() >= width * height);
        if let Self::Dirichlet(val) = *self {
            return sample_dirichlet_2d(u, width, height, x, y, val);
        }
        let curr = u[flatten_2d_index(x, y, width)];
        let (xm, xp) = self.axis_neighbors(x, width);
        let (ym, yp) = self.axis_neighbors(y, height);
        (
            curr,
            u[flatten_2d_index(xm, y, width)],
            u[flatten_2d_index(xp, y, width)],
            u[flatten_2d_index(x, ym, width)],
            u[flatten_2d_index(x, yp, width)],
        )
    }

    /// Resolves `(curr, [xm, xp, ym, yp, zm, zp])` around 3D cell `(x, y, z)` on a `width x height x depth` grid.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[must_use]
    pub fn sample_3d(
        &self,
        u: &[T],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
    ) -> (T, [T; 6]) {
        debug_assert!(width > 0 && height > 0 && depth > 0);
        debug_assert!(x < width && y < height && z < depth);
        debug_assert!(u.len() >= width * height * depth);
        if let Self::Dirichlet(val) = *self {
            return sample_dirichlet_3d(u, width, height, depth, x, y, z, val);
        }
        let curr = u[flatten_3d_index(x, y, z, width, height)];
        let (xm_i, xp_i) = self.axis_neighbors(x, width);
        let (ym_i, yp_i) = self.axis_neighbors(y, height);
        let (zm_i, zp_i) = self.axis_neighbors(z, depth);
        (
            curr,
            [
                u[flatten_3d_index(xm_i, y, z, width, height)],
                u[flatten_3d_index(xp_i, y, z, width, height)],
                u[flatten_3d_index(x, ym_i, z, width, height)],
                u[flatten_3d_index(x, yp_i, z, width, height)],
                u[flatten_3d_index(x, y, zm_i, width, height)],
                u[flatten_3d_index(x, y, zp_i, width, height)],
            ],
        )
    }
}

#[inline]
fn dirichlet_cell_2d<T: Copy>(
    u: &[T],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    val: T,
) -> T {
    if x == 0 || x + 1 == width || y == 0 || y + 1 == height {
        val
    } else {
        u[flatten_2d_index(x, y, width)]
    }
}

#[inline]
fn sample_dirichlet_2d<T: Copy>(
    u: &[T],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    val: T,
) -> (T, T, T, T, T) {
    let center = dirichlet_cell_2d(u, width, height, x, y, val);
    let left = if x > 0 {
        dirichlet_cell_2d(u, width, height, x - 1, y, val)
    } else {
        val
    };
    let right = if x + 1 < width {
        dirichlet_cell_2d(u, width, height, x + 1, y, val)
    } else {
        val
    };
    let up = if y > 0 {
        dirichlet_cell_2d(u, width, height, x, y - 1, val)
    } else {
        val
    };
    let down = if y + 1 < height {
        dirichlet_cell_2d(u, width, height, x, y + 1, val)
    } else {
        val
    };
    (center, left, right, up, down)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dirichlet_cell_3d<T: Copy>(
    u: &[T],
    width: usize,
    height: usize,
    depth: usize,
    x: usize,
    y: usize,
    z: usize,
    val: T,
) -> T {
    if x == 0 || x + 1 == width || y == 0 || y + 1 == height || z == 0 || z + 1 == depth {
        val
    } else {
        u[flatten_3d_index(x, y, z, width, height)]
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sample_dirichlet_3d<T: Copy>(
    u: &[T],
    width: usize,
    height: usize,
    depth: usize,
    x: usize,
    y: usize,
    z: usize,
    val: T,
) -> (T, [T; 6]) {
    let c = dirichlet_cell_3d(u, width, height, depth, x, y, z, val);
    let xm = if x > 0 {
        dirichlet_cell_3d(u, width, height, depth, x - 1, y, z, val)
    } else {
        val
    };
    let xp = if x + 1 < width {
        dirichlet_cell_3d(u, width, height, depth, x + 1, y, z, val)
    } else {
        val
    };
    let ym = if y > 0 {
        dirichlet_cell_3d(u, width, height, depth, x, y - 1, z, val)
    } else {
        val
    };
    let yp = if y + 1 < height {
        dirichlet_cell_3d(u, width, height, depth, x, y + 1, z, val)
    } else {
        val
    };
    let zm = if z > 0 {
        dirichlet_cell_3d(u, width, height, depth, x, y, z - 1, val)
    } else {
        val
    };
    let zp = if z + 1 < depth {
        dirichlet_cell_3d(u, width, height, depth, x, y, z + 1, val)
    } else {
        val
    };
    (c, [xm, xp, ym, yp, zm, zp])
}

/// Validates a pair of 2D Cartesian grid spacings `(dx, dy)` are finite and strictly positive.
#[inline]
pub fn validate_grid_spacing_2d<T: RealField>(
    dx: StepSize<T>,
    dy: StepSize<T>,
) -> Result<(StepSize<T>, StepSize<T>), ScalarError> {
    let vx = StepSize::try_new(dx.value())?;
    let vy = StepSize::try_new(dy.value())?;
    Ok((vx, vy))
}

/// Resolves `(prev, next)` neighbor indices along one axis under symmetric Neumann reflection.
#[inline]
#[must_use]
pub const fn symmetric_neumann_axis_neighbors(i: usize, len: usize) -> (usize, usize) {
    GridBoundary::<f64>::SymmetricNeumann.axis_neighbors(i, len)
}
