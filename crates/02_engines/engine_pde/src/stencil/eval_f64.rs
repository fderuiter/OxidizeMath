// [cite:engine_pde]
use crate::boundary::BoundaryCondition;
use crate::error::PdeError;
use crate::stencil::StencilOperators;

impl StencilOperators {
    /// Fallibly evaluates the boundary-aware 1D Laplacian $\partial_{xx} u$ at index `x`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_laplacian_1d_at(
        &self,
        u: &[f64],
        n: usize,
        x: usize,
        bc: BoundaryCondition,
    ) -> Result<f64, PdeError> {
        self.try_laplacian_1d_generic(u, n, x, bc.to_grid_boundary())
    }

    /// Evaluates the boundary-aware 1D Laplacian $\partial_{xx} u$ at index `x`; prefer [`Self::try_laplacian_1d_at`].
    #[inline]
    #[verified_engine::verified]
    pub fn laplacian_1d_at(&self, u: &[f64], n: usize, x: usize, bc: BoundaryCondition) -> f64 {
        self.try_laplacian_1d_at(u, n, x, bc)
            .expect("StencilOperators::laplacian_1d_at preconditions violated")
    }

    /// Fallibly evaluates the boundary-aware 2D Laplacian $\nabla^2 u$ at `(x, y)`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_laplacian_2d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        bc: BoundaryCondition,
    ) -> Result<f64, PdeError> {
        self.try_laplacian_2d_generic(u, width, height, x, y, bc.to_grid_boundary())
    }

    /// Evaluates the boundary-aware 2D Laplacian $\nabla^2 u$ at `(x, y)`; prefer [`Self::try_laplacian_2d_at`].
    #[inline]
    #[verified_engine::verified]
    pub fn laplacian_2d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        bc: BoundaryCondition,
    ) -> f64 {
        self.try_laplacian_2d_at(u, width, height, x, y, bc)
            .expect("StencilOperators::laplacian_2d_at preconditions violated")
    }

    /// Fallibly evaluates the boundary-aware 3D Laplacian $\nabla^2 u$ at `(x, y, z)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn try_laplacian_3d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
        bc: BoundaryCondition,
    ) -> Result<f64, PdeError> {
        self.try_laplacian_3d_generic(u, width, height, depth, x, y, z, bc.to_grid_boundary())
    }

    /// Evaluates the boundary-aware 3D Laplacian $\nabla^2 u$ at `(x, y, z)`; prefer [`Self::try_laplacian_3d_at`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn laplacian_3d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
        bc: BoundaryCondition,
    ) -> f64 {
        self.try_laplacian_3d_at(u, width, height, depth, x, y, z, bc)
            .expect("StencilOperators::laplacian_3d_at preconditions violated")
    }

    /// Fallibly evaluates the boundary-aware 1D central gradient $\partial_x u$ at `x`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_gradient_1d_at(
        &self,
        u: &[f64],
        n: usize,
        x: usize,
        bc: BoundaryCondition,
    ) -> Result<f64, PdeError> {
        self.try_gradient_1d_generic(u, n, x, bc.to_grid_boundary())
    }

    /// Evaluates the boundary-aware 1D central gradient $\partial_x u$ at `x`; prefer [`Self::try_gradient_1d_at`].
    #[inline]
    #[verified_engine::verified]
    pub fn gradient_1d_at(&self, u: &[f64], n: usize, x: usize, bc: BoundaryCondition) -> f64 {
        self.try_gradient_1d_at(u, n, x, bc)
            .expect("StencilOperators::gradient_1d_at preconditions violated")
    }

    /// Fallibly evaluates the boundary-aware 2D central gradient $(\partial_x u, \partial_y u)$ at `(x, y)`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_gradient_2d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        bc: BoundaryCondition,
    ) -> Result<(f64, f64), PdeError> {
        self.try_gradient_2d_generic(u, width, height, x, y, bc.to_grid_boundary())
    }

    /// Evaluates the boundary-aware 2D central gradient $(\partial_x u, \partial_y u)$ at `(x, y)`; prefer [`Self::try_gradient_2d_at`].
    #[inline]
    #[verified_engine::verified]
    pub fn gradient_2d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        bc: BoundaryCondition,
    ) -> (f64, f64) {
        self.try_gradient_2d_at(u, width, height, x, y, bc)
            .expect("StencilOperators::gradient_2d_at preconditions violated")
    }

    /// Fallibly evaluates the boundary-aware 3D central gradient $(\partial_x u, \partial_y u, \partial_z u)$ at `(x, y, z)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn try_gradient_3d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
        bc: BoundaryCondition,
    ) -> Result<(f64, f64, f64), PdeError> {
        self.try_gradient_3d_generic(u, width, height, depth, x, y, z, bc.to_grid_boundary())
    }

    /// Evaluates the boundary-aware 3D central gradient $(\partial_x u, \partial_y u, \partial_z u)$ at `(x, y, z)`; prefer [`Self::try_gradient_3d_at`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn gradient_3d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
        bc: BoundaryCondition,
    ) -> (f64, f64, f64) {
        self.try_gradient_3d_at(u, width, height, depth, x, y, z, bc)
            .expect("StencilOperators::gradient_3d_at preconditions violated")
    }

    /// Fallibly evaluates $|\nabla u|^2$ in 1D at cell `x`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_grad_sq_1d_at(
        &self,
        u: &[f64],
        n: usize,
        x: usize,
        bc: BoundaryCondition,
    ) -> Result<f64, PdeError> {
        let g = self.try_gradient_1d_at(u, n, x, bc)?;
        let sq = g * g;
        debug_assert!(!sq.is_finite() || sq >= 0.0);
        Ok(sq)
    }

    /// Evaluates $|\nabla u|^2$ in 1D at cell `x`; prefer [`Self::try_grad_sq_1d_at`].
    #[inline]
    #[verified_engine::verified]
    pub fn grad_sq_1d_at(&self, u: &[f64], n: usize, x: usize, bc: BoundaryCondition) -> f64 {
        self.try_grad_sq_1d_at(u, n, x, bc)
            .expect("StencilOperators::grad_sq_1d_at preconditions violated")
    }

    /// Fallibly evaluates $|\nabla u|^2 = (\partial_x u)^2 + (\partial_y u)^2$ in 2D at `(x, y)`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_grad_sq_2d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        bc: BoundaryCondition,
    ) -> Result<f64, PdeError> {
        let (gx, gy) = self.try_gradient_2d_at(u, width, height, x, y, bc)?;
        let sq = gx * gx + gy * gy;
        debug_assert!(!sq.is_finite() || sq >= 0.0);
        Ok(sq)
    }

    /// Evaluates $|\nabla u|^2 = (\partial_x u)^2 + (\partial_y u)^2$ in 2D at `(x, y)`; prefer [`Self::try_grad_sq_2d_at`].
    #[inline]
    #[verified_engine::verified]
    pub fn grad_sq_2d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        bc: BoundaryCondition,
    ) -> f64 {
        self.try_grad_sq_2d_at(u, width, height, x, y, bc)
            .expect("StencilOperators::grad_sq_2d_at preconditions violated")
    }

    /// Fallibly evaluates 1D upwind advection $\vec{v} \cdot \nabla u$ at `x`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_upwind_1d_at(
        &self,
        u: &[f64],
        n: usize,
        x: usize,
        vx: f64,
        bc: BoundaryCondition,
    ) -> Result<f64, PdeError> {
        self.try_upwind_1d_generic(u, n, x, vx, bc.to_grid_boundary())
    }

    /// Evaluates 1D upwind advection $\vec{v} \cdot \nabla u$ at `x`; prefer [`Self::try_upwind_1d_at`].
    #[inline]
    #[verified_engine::verified]
    pub fn upwind_1d_at(
        &self,
        u: &[f64],
        n: usize,
        x: usize,
        vx: f64,
        bc: BoundaryCondition,
    ) -> f64 {
        self.try_upwind_1d_at(u, n, x, vx, bc)
            .expect("StencilOperators::upwind_1d_at preconditions violated")
    }

    /// Fallibly evaluates 2D directional upwind advection $v_x \partial_x u + v_y \partial_y u$ at `(x, y)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn try_upwind_2d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        vel: (f64, f64),
        bc: BoundaryCondition,
    ) -> Result<f64, PdeError> {
        self.try_upwind_2d_generic(u, width, height, x, y, vel, bc.to_grid_boundary())
    }

    /// Evaluates 2D directional upwind advection $v_x \partial_x u + v_y \partial_y u$ at `(x, y)`; prefer [`Self::try_upwind_2d_at`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn upwind_2d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        vel: (f64, f64),
        bc: BoundaryCondition,
    ) -> f64 {
        self.try_upwind_2d_at(u, width, height, x, y, vel, bc)
            .expect("StencilOperators::upwind_2d_at preconditions violated")
    }

    /// Fallibly evaluates 3D directional upwind advection $\vec{v} \cdot \nabla u$ at `(x, y, z)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn try_upwind_3d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
        vel: (f64, f64, f64),
        bc: BoundaryCondition,
    ) -> Result<f64, PdeError> {
        self.try_upwind_3d_generic(u, width, height, depth, x, y, z, vel, bc.to_grid_boundary())
    }

    /// Evaluates 3D directional upwind advection $\vec{v} \cdot \nabla u$ at `(x, y, z)`; prefer [`Self::try_upwind_3d_at`].
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn upwind_3d_at(
        &self,
        u: &[f64],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
        vel: (f64, f64, f64),
        bc: BoundaryCondition,
    ) -> f64 {
        self.try_upwind_3d_at(u, width, height, depth, x, y, z, vel, bc)
            .expect("StencilOperators::upwind_3d_at preconditions violated")
    }
}
