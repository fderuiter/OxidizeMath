use super::geometry::GeometryStrategy;
use math_commons::math_kernel::types::GridIndex;
use math_scalars::{GridBoundary, flatten_2d_index};

/// Strategy resolving cardinal 2D neighbor grid indices at domain boundaries.
pub trait BoundaryStrategy {
    /// Resolves `(left, right, up, down)` flattened neighbor indices for cell `(x, y)`.
    #[verified_engine::verified]
    fn neighbors<G: GeometryStrategy>(
        &self,
        x: usize,
        y: usize,
        geom: &G,
    ) -> (GridIndex, GridIndex, GridIndex, GridIndex);
}

/// Zero-flux homogeneous Neumann boundary condition ($\partial_n u = 0$) on 2D grids.
#[derive(Debug, Clone, Copy, Default)]
pub struct NeumannBoundary;

impl BoundaryStrategy for NeumannBoundary {
    #[inline(always)]
    #[verified_engine::verified]
    fn neighbors<G: GeometryStrategy>(
        &self,
        x: usize,
        y: usize,
        geom: &G,
    ) -> (GridIndex, GridIndex, GridIndex, GridIndex) {
        let width = *geom.width();
        let height = *geom.height();
        let bc = GridBoundary::<f64>::Neumann;
        let (xm, xp) = bc.axis_neighbors(x, width);
        let (ym, yp) = bc.axis_neighbors(y, height);
        (
            GridIndex(flatten_2d_index(xm, y, width)),
            GridIndex(flatten_2d_index(xp, y, width)),
            GridIndex(flatten_2d_index(x, ym, width)),
            GridIndex(flatten_2d_index(x, yp, width)),
        )
    }
}
