// [cite:engine_pde]
use math_scalars::GridBoundary;

/// Spatial boundary condition applied along regular Cartesian grid boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BoundaryCondition {
    /// Periodic wrap-around ($u(-1) = u(N - 1)$, $u(N) = u(0)$).
    #[default]
    Periodic,
    /// Cell-centered zero-flux Neumann boundary ($u(-1) = u(0)$, $u(N) = u(N - 1)$),
    /// strictly conserving discrete finite-volume sums.
    Neumann,
    /// Node-centered symmetric reflection Neumann boundary ($u(-1) = u(1)$, $u(N) = u(N - 2)$).
    SymmetricNeumann,
    /// Fixed exterior/boundary Dirichlet value $u_{\partial\Omega} = c$.
    Dirichlet(f64),
}

impl From<BoundaryCondition> for GridBoundary<f64> {
    #[inline]
    fn from(bc: BoundaryCondition) -> Self {
        match bc {
            BoundaryCondition::Periodic => Self::Periodic,
            BoundaryCondition::Neumann => Self::Neumann,
            BoundaryCondition::SymmetricNeumann => Self::SymmetricNeumann,
            BoundaryCondition::Dirichlet(val) => Self::Dirichlet(val),
        }
    }
}

impl From<GridBoundary<f64>> for BoundaryCondition {
    #[inline]
    fn from(bc: GridBoundary<f64>) -> Self {
        match bc {
            GridBoundary::Periodic => Self::Periodic,
            GridBoundary::Neumann => Self::Neumann,
            GridBoundary::SymmetricNeumann => Self::SymmetricNeumann,
            GridBoundary::Dirichlet(val) => Self::Dirichlet(val),
        }
    }
}

impl BoundaryCondition {
    /// Converts this `f64` boundary condition into the canonical Tier 0 [`GridBoundary<f64>`].
    #[inline]
    #[must_use]
    pub const fn to_grid_boundary(self) -> GridBoundary<f64> {
        match self {
            Self::Periodic => GridBoundary::Periodic,
            Self::Neumann => GridBoundary::Neumann,
            Self::SymmetricNeumann => GridBoundary::SymmetricNeumann,
            Self::Dirichlet(val) => GridBoundary::Dirichlet(val),
        }
    }

    /// Returns `true` when boundary nodes `(0, n - 1)` are pinned to a fixed value.
    #[inline]
    pub const fn is_dirichlet(self) -> bool {
        self.to_grid_boundary().is_dirichlet()
    }

    /// Resolves `(prev_val, curr_val, next_val)` around 1D cell `x` of a slice `u` of length `n`.
    #[inline]
    #[verified_engine::verified]
    pub fn sample_1d(self, u: &[f64], n: usize, x: usize) -> (f64, f64, f64) {
        self.to_grid_boundary().sample_1d(u, n, x)
    }

    /// Resolves `(curr, left, right, up, down)` around 2D cell `(x, y)` on a `width x height` grid.
    #[inline]
    #[verified_engine::verified]
    pub fn sample_2d(
        self,
        u: &[f64],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
    ) -> (f64, f64, f64, f64, f64) {
        self.to_grid_boundary().sample_2d(u, width, height, x, y)
    }

    /// Resolves `(curr, [xm, xp, ym, yp, zm, zp])` around 3D cell `(x, y, z)` on a `width x height x depth` grid.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn sample_3d(
        self,
        u: &[f64],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
    ) -> (f64, [f64; 6]) {
        self.to_grid_boundary()
            .sample_3d(u, width, height, depth, x, y, z)
    }
}
