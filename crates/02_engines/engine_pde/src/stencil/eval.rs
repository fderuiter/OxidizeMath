// [cite:engine_pde]
use crate::error::PdeError;
use crate::stencil::StencilOperators;
use crate::stencil::eval_helpers::{
    check_1d, check_2d, check_3d, dirichlet_axis_grad, dirichlet_ghost_1d, dirichlet_ghost_2d,
    dirichlet_ghost_3d, dirichlet_val_1d, dirichlet_val_2d, dirichlet_val_3d,
};
use math_scalars::{GridBoundary, RealField};

impl StencilOperators {
    /// Generic `<T: RealField>` boundary-aware 1D Laplacian $\partial_{xx} u$ at index `x`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_laplacian_1d_generic<T: RealField>(
        &self,
        u: &[T],
        n: usize,
        x: usize,
        bc: GridBoundary<T>,
    ) -> Result<T, PdeError> {
        check_1d(u, n, x)?;
        assert!(x < n && u.len() >= n);
        if bc.is_dirichlet() && (x == 0 || x + 1 == n) {
            return Ok(T::ZERO);
        }
        let (prev, curr, next) = bc.sample_1d(u, n, x);
        let inv_dx_sq = T::from_f64(self.inv_dx_sq);
        Ok((next - T::TWO * curr + prev) * inv_dx_sq)
    }

    /// Generic `<T: RealField>` boundary-aware 2D Laplacian $\nabla^2 u$ at `(x, y)`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_laplacian_2d_generic<T: RealField>(
        &self,
        u: &[T],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        bc: GridBoundary<T>,
    ) -> Result<T, PdeError> {
        check_2d(u, width, height, x, y)?;
        assert!(x < width && y < height);
        if bc.is_dirichlet() && (x == 0 || x + 1 == width || y == 0 || y + 1 == height) {
            return Ok(T::ZERO);
        }
        let (curr, left, right, up, down) = bc.sample_2d(u, width, height, x, y);
        let d2x = (right - T::TWO * curr + left) * T::from_f64(self.inv_dx_sq);
        let d2y = (down - T::TWO * curr + up) * T::from_f64(self.inv_dy_sq);
        Ok(d2x + d2y)
    }

    /// Generic `<T: RealField>` boundary-aware 3D Laplacian $\nabla^2 u$ at `(x, y, z)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn try_laplacian_3d_generic<T: RealField>(
        &self,
        u: &[T],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
        bc: GridBoundary<T>,
    ) -> Result<T, PdeError> {
        check_3d(u, width, height, depth, x, y, z)?;
        assert!(x < width && y < height && z < depth);
        if bc.is_dirichlet()
            && (x == 0 || x + 1 == width || y == 0 || y + 1 == height || z == 0 || z + 1 == depth)
        {
            return Ok(T::ZERO);
        }
        let (curr, nb) = bc.sample_3d(u, width, height, depth, x, y, z);
        let d2x = (nb[1] - T::TWO * curr + nb[0]) * T::from_f64(self.inv_dx_sq);
        let d2y = (nb[3] - T::TWO * curr + nb[2]) * T::from_f64(self.inv_dy_sq);
        let d2z = (nb[5] - T::TWO * curr + nb[4]) * T::from_f64(self.inv_dz_sq);
        Ok(d2x + d2y + d2z)
    }

    /// Generic `<T: RealField>` boundary-aware 1D central gradient $\partial_x u$ at `x`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_gradient_1d_generic<T: RealField>(
        &self,
        u: &[T],
        n: usize,
        x: usize,
        bc: GridBoundary<T>,
    ) -> Result<T, PdeError> {
        check_1d(u, n, x)?;
        assert!(x < n && u.len() >= n);
        let inv_dx = T::from_f64(self.inv_dx);
        let inv_two_dx = T::from_f64(self.inv_two_dx);
        if let GridBoundary::Dirichlet(val) = bc {
            return Ok(dirichlet_axis_grad(x, n, inv_dx, inv_two_dx, |xi| {
                dirichlet_val_1d(u, n, xi, val)
            }));
        }
        let (prev, _curr, next) = bc.sample_1d(u, n, x);
        Ok((next - prev) * inv_two_dx)
    }

    /// Generic `<T: RealField>` boundary-aware 2D central gradient $(\partial_x u, \partial_y u)$ at `(x, y)`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_gradient_2d_generic<T: RealField>(
        &self,
        u: &[T],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        bc: GridBoundary<T>,
    ) -> Result<(T, T), PdeError> {
        check_2d(u, width, height, x, y)?;
        assert!(x < width && y < height);
        let inv_dx = T::from_f64(self.inv_dx);
        let inv_two_dx = T::from_f64(self.inv_two_dx);
        let inv_dy = T::from_f64(self.inv_dy);
        let inv_two_dy = T::HALF * inv_dy;
        if let GridBoundary::Dirichlet(val) = bc {
            let gx = dirichlet_axis_grad(x, width, inv_dx, inv_two_dx, |xi| {
                dirichlet_val_2d(u, width, height, xi, y, val)
            });
            let gy = dirichlet_axis_grad(y, height, inv_dy, inv_two_dy, |yi| {
                dirichlet_val_2d(u, width, height, x, yi, val)
            });
            return Ok((gx, gy));
        }
        let (_curr, left, right, up, down) = bc.sample_2d(u, width, height, x, y);
        Ok(((right - left) * inv_two_dx, (down - up) * inv_two_dy))
    }

    /// Generic `<T: RealField>` boundary-aware 3D central gradient $(\partial_x u, \partial_y u, \partial_z u)$ at `(x, y, z)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn try_gradient_3d_generic<T: RealField>(
        &self,
        u: &[T],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
        bc: GridBoundary<T>,
    ) -> Result<(T, T, T), PdeError> {
        check_3d(u, width, height, depth, x, y, z)?;
        assert!(x < width && y < height && z < depth);
        let inv_dx = T::from_f64(self.inv_dx);
        let inv_two_dx = T::from_f64(self.inv_two_dx);
        let inv_dy = T::from_f64(self.inv_dy);
        let inv_two_dy = T::HALF * inv_dy;
        let inv_dz = T::from_f64(1.0 / *self.dz);
        let inv_two_dz = T::HALF * inv_dz;
        if let GridBoundary::Dirichlet(val) = bc {
            let gx = dirichlet_axis_grad(x, width, inv_dx, inv_two_dx, |xi| {
                dirichlet_val_3d(u, width, height, depth, xi, y, z, val)
            });
            let gy = dirichlet_axis_grad(y, height, inv_dy, inv_two_dy, |yi| {
                dirichlet_val_3d(u, width, height, depth, x, yi, z, val)
            });
            let gz = dirichlet_axis_grad(z, depth, inv_dz, inv_two_dz, |zi| {
                dirichlet_val_3d(u, width, height, depth, x, y, zi, val)
            });
            return Ok((gx, gy, gz));
        }
        let (_curr, nb) = bc.sample_3d(u, width, height, depth, x, y, z);
        let gx = (nb[1] - nb[0]) * inv_two_dx;
        let gy = (nb[3] - nb[2]) * inv_two_dy;
        let gz = (nb[5] - nb[4]) / T::from_f64(2.0 * *self.dz);
        Ok((gx, gy, gz))
    }

    /// Generic `<T: RealField>` 1D upwind advection $v_x \partial_x u$ at `x`.
    #[inline]
    #[verified_engine::verified]
    pub fn try_upwind_1d_generic<T: RealField>(
        &self,
        u: &[T],
        n: usize,
        x: usize,
        vx: T,
        bc: GridBoundary<T>,
    ) -> Result<T, PdeError> {
        check_1d(u, n, x)?;
        assert!(x < n && u.len() >= n);
        let (prev, curr, next) = match bc {
            GridBoundary::Dirichlet(val) => dirichlet_ghost_1d(u, n, x, val),
            _ => bc.sample_1d(u, n, x),
        };
        let inv_dx = T::from_f64(self.inv_dx);
        Ok(if vx > T::ZERO {
            (curr * vx - prev * vx) * inv_dx
        } else {
            (next * vx - curr * vx) * inv_dx
        })
    }

    /// Generic `<T: RealField>` 2D directional upwind advection $v_x \partial_x u + v_y \partial_y u$ at `(x, y)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn try_upwind_2d_generic<T: RealField>(
        &self,
        u: &[T],
        width: usize,
        height: usize,
        x: usize,
        y: usize,
        vel: (T, T),
        bc: GridBoundary<T>,
    ) -> Result<T, PdeError> {
        check_2d(u, width, height, x, y)?;
        assert!(x < width && y < height);
        let (curr, left, right, up, down) = match bc {
            GridBoundary::Dirichlet(val) => dirichlet_ghost_2d(u, width, height, x, y, val),
            _ => bc.sample_2d(u, width, height, x, y),
        };
        let inv_dx = T::from_f64(self.inv_dx);
        let inv_dy = T::from_f64(self.inv_dy);
        let fx = if vel.0 > T::ZERO {
            (curr * vel.0 - left * vel.0) * inv_dx
        } else {
            (right * vel.0 - curr * vel.0) * inv_dx
        };
        let fy = if vel.1 > T::ZERO {
            (curr - up) * vel.1 * inv_dy
        } else {
            (down - curr) * vel.1 * inv_dy
        };
        Ok(fx + fy)
    }

    /// Generic `<T: RealField>` 3D directional upwind advection $\vec{v} \cdot \nabla u$ at `(x, y, z)`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    #[verified_engine::verified]
    pub fn try_upwind_3d_generic<T: RealField>(
        &self,
        u: &[T],
        width: usize,
        height: usize,
        depth: usize,
        x: usize,
        y: usize,
        z: usize,
        vel: (T, T, T),
        bc: GridBoundary<T>,
    ) -> Result<T, PdeError> {
        check_3d(u, width, height, depth, x, y, z)?;
        assert!(x < width && y < height && z < depth);
        let (curr, nb) = match bc {
            GridBoundary::Dirichlet(val) => {
                dirichlet_ghost_3d(u, width, height, depth, x, y, z, val)
            }
            _ => bc.sample_3d(u, width, height, depth, x, y, z),
        };
        let inv_dx = T::from_f64(self.inv_dx);
        let inv_dy = T::from_f64(self.inv_dy);
        let inv_dz = T::from_f64(1.0 / *self.dz);
        let fx = if vel.0 > T::ZERO {
            (curr * vel.0 - nb[0] * vel.0) * inv_dx
        } else {
            (nb[1] * vel.0 - curr * vel.0) * inv_dx
        };
        let fy = if vel.1 > T::ZERO {
            (curr - nb[2]) * vel.1 * inv_dy
        } else {
            (nb[3] - curr) * vel.1 * inv_dy
        };
        let fz = if vel.2 > T::ZERO {
            (curr - nb[4]) * vel.2 * inv_dz
        } else {
            (nb[5] - curr) * vel.2 * inv_dz
        };
        Ok(fx + fy + fz)
    }
}
