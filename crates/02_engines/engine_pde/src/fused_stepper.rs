// [cite:engine_pde]
mod step_1d;
mod step_2d;
mod step_3d;

use crate::error::PdeError;
use crate::stencil::{StencilNeighbors3D, StencilOperators};
use math_commons::math_kernel::types::StepSize;

#[doc = include_str!("../../../../docs/math_specs/snippets/pde_stepper.md")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FusedStencilStepper {
    /// Precomputed spatial finite-difference operators.
    pub ops: StencilOperators,
}

impl FusedStencilStepper {
    /// Creates a 1D fused stencil stepper after validating `dx > 0.0`.
    #[verified_engine::verified]
    pub fn try_new(dx: StepSize) -> Result<Self, math_commons::error::MathError> {
        debug_assert!(dx.is_finite() || !dx.is_finite());
        Ok(Self {
            ops: StencilOperators::try_new(dx)?,
        })
    }

    /// Creates a 2D fused stencil stepper after validating `dx > 0.0` and `dy > 0.0`.
    #[verified_engine::verified]
    pub fn try_new_2d(dx: StepSize, dy: StepSize) -> Result<Self, math_commons::error::MathError> {
        debug_assert!(dx.is_finite() || !dx.is_finite());
        Ok(Self {
            ops: StencilOperators::try_new_2d(dx, dy)?,
        })
    }

    /// Creates a 3D fused stencil stepper after validating `dx > 0.0`, `dy > 0.0`, and `dz > 0.0`.
    #[verified_engine::verified]
    pub fn try_new_3d(
        dx: StepSize,
        dy: StepSize,
        dz: StepSize,
    ) -> Result<Self, math_commons::error::MathError> {
        debug_assert!(dx.is_finite() || !dx.is_finite());
        Ok(Self {
            ops: StencilOperators::try_new_3d(dx, dy, dz)?,
        })
    }

    /// Constructs a 1D fused stencil stepper, panicking if `*dx <= 0.0`.
    #[verified_engine::verified]
    pub fn new(dx: StepSize) -> Self {
        assert!(*dx > 0.0 && dx.is_finite());
        Self {
            ops: StencilOperators::new(dx),
        }
    }

    /// Constructs a 2D fused stencil stepper, panicking if `*dx <= 0.0` or `*dy <= 0.0`.
    #[verified_engine::verified]
    pub fn new_2d(dx: StepSize, dy: StepSize) -> Self {
        assert!(*dx > 0.0 && *dy > 0.0);
        Self {
            ops: StencilOperators::new_2d(dx, dy),
        }
    }

    /// Constructs a 3D fused stencil stepper for `(dx, dy, dz)`.
    #[verified_engine::verified]
    pub fn new_3d(dx: StepSize, dy: StepSize, dz: StepSize) -> Self {
        assert!(*dx > 0.0 && *dy > 0.0 && *dz > 0.0);
        Self {
            ops: StencilOperators::new_3d(dx, dy, dz),
        }
    }

    /// Applies a 1D interior fused stencil pass (`1..n-1`) over a single array.
    #[verified_engine::verified]
    pub fn step_1d_slice<F>(&self, src: &[f64], dst: &mut [f64], dt: f64, dir: f64, mut op: F)
    where
        F: FnMut(usize, f64, f64, f64, &StencilOperators) -> f64,
    {
        let n = src.len();
        debug_assert!(*self.ops.dx > 0.0);
        if n > 2
            && let Some(dst_inner) = dst.get_mut(1..n - 1)
        {
            let scale = dir * dt;
            for (i, (win, out)) in src.windows(3).zip(dst_inner.iter_mut()).enumerate() {
                let rhs = op(i + 1, win[0], win[1], win[2], &self.ops);
                *out = win[1] + scale * rhs;
            }
        }
    }

    /// Fallibly applies a 1D fused stencil pass over `N` coupled arrays with zero-flux Neumann boundaries.
    #[verified_engine::verified]
    pub fn try_step_1d_coupled_neumann<const N: usize, F>(
        &self,
        n: usize,
        src: [&[f64]; N],
        dst: [&mut [f64]; N],
        dt: f64,
        dir: f64,
        op: F,
    ) -> Result<(), PdeError>
    where
        F: FnMut(usize, [f64; N], [f64; N], [f64; N], &StencilOperators) -> [f64; N],
    {
        step_1d::try_step_1d_coupled_neumann_impl(&self.ops, n, src, dst, dt, dir, op)
    }

    /// Applies a 1D fused stencil pass over `N` coupled arrays with zero-flux Neumann boundaries.
    #[verified_engine::verified]
    pub fn step_1d_coupled_neumann<const N: usize, F>(
        &self,
        n: usize,
        src: [&[f64]; N],
        dst: [&mut [f64]; N],
        dt: f64,
        dir: f64,
        op: F,
    ) where
        F: FnMut(usize, [f64; N], [f64; N], [f64; N], &StencilOperators) -> [f64; N],
    {
        let _ = self.try_step_1d_coupled_neumann(n, src, dst, dt, dir, op);
    }

    /// Fallibly applies a 2D fused stencil pass over `N` coupled arrays with zero-flux Neumann boundaries.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn try_step_2d_coupled_neumann<const N: usize, F>(
        &self,
        dim: (usize, usize),
        src: [&[f64]; N],
        dst: [&mut [f64]; N],
        dt: f64,
        dir: f64,
        op: F,
    ) -> Result<(), PdeError>
    where
        F: FnMut(
            usize,
            [f64; N],
            [f64; N],
            [f64; N],
            [f64; N],
            [f64; N],
            &StencilOperators,
        ) -> [f64; N],
    {
        step_2d::try_step_2d_coupled_neumann_impl(&self.ops, dim, src, dst, dt, dir, op)
    }

    /// Applies a 2D fused stencil pass over `N` coupled arrays with zero-flux Neumann boundaries.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn step_2d_coupled_neumann<const N: usize, F>(
        &self,
        dim: (usize, usize),
        src: [&[f64]; N],
        dst: [&mut [f64]; N],
        dt: f64,
        dir: f64,
        op: F,
    ) where
        F: FnMut(
            usize,
            [f64; N],
            [f64; N],
            [f64; N],
            [f64; N],
            [f64; N],
            &StencilOperators,
        ) -> [f64; N],
    {
        let _ = self.try_step_2d_coupled_neumann(dim, src, dst, dt, dir, op);
    }

    /// Fallibly applies a 3D 7-point fused stencil pass over `N` coupled species with zero-flux Neumann boundaries.
    #[verified_engine::verified]
    pub fn try_step_3d_coupled_neumann<const N: usize, F>(
        &self,
        dim: (usize, usize, usize),
        src: [&[f64]; N],
        dst: [&mut [f64]; N],
        dt: f64,
        dir: f64,
        op: F,
    ) -> Result<(), PdeError>
    where
        F: FnMut(usize, [f64; N], StencilNeighbors3D<N>, &StencilOperators) -> [f64; N],
    {
        step_3d::try_step_3d_coupled_neumann_impl(&self.ops, dim, src, dst, dt, dir, op)
    }

    /// Applies a 3D 7-point fused stencil pass over `N` coupled species with zero-flux Neumann boundaries.
    #[verified_engine::verified]
    pub fn step_3d_coupled_neumann<const N: usize, F>(
        &self,
        dim: (usize, usize, usize),
        src: [&[f64]; N],
        dst: [&mut [f64]; N],
        dt: f64,
        dir: f64,
        op: F,
    ) where
        F: FnMut(usize, [f64; N], StencilNeighbors3D<N>, &StencilOperators) -> [f64; N],
    {
        let _ = self.try_step_3d_coupled_neumann(dim, src, dst, dt, dir, op);
    }
}

#[inline]
pub(super) fn checked_grid_2d(width: usize, height: usize) -> Result<usize, PdeError> {
    width
        .checked_mul(height)
        .ok_or(PdeError::InvalidGridDimension {
            axis: "grid",
            size: width.max(height),
        })
}

#[inline]
pub(super) fn checked_grid_3d(
    width: usize,
    height: usize,
    depth: usize,
) -> Result<(usize, usize), PdeError> {
    let slice_stride = checked_grid_2d(width, height)?;
    let total = slice_stride
        .checked_mul(depth)
        .ok_or(PdeError::InvalidGridDimension {
            axis: "grid",
            size: depth,
        })?;
    Ok((slice_stride, total))
}

#[inline]
pub(super) fn trim_src<const N: usize>(
    mut src: [&[f64]; N],
    required: usize,
) -> Result<[&[f64]; N], PdeError> {
    for slot in &mut src {
        let actual = slot.len();
        *slot = slot.get(..required).ok_or(PdeError::BufferTooSmall {
            buffer: "src",
            required,
            actual,
        })?;
    }
    Ok(src)
}

#[inline]
pub(super) fn trim_dst<const N: usize>(
    mut dst: [&mut [f64]; N],
    required: usize,
) -> Result<[&mut [f64]; N], PdeError> {
    for slot in &mut dst {
        let actual = slot.len();
        let taken = core::mem::take(slot);
        *slot = taken.get_mut(..required).ok_or(PdeError::BufferTooSmall {
            buffer: "dst",
            required,
            actual,
        })?;
    }
    Ok(dst)
}

#[inline]
pub(super) fn subslice_src<'a, const N: usize>(
    src: &[&'a [f64]; N],
    start: usize,
    end: usize,
) -> Result<[&'a [f64]; N], PdeError> {
    let mut out = [&[][..]; N];
    for s in 0..N {
        out[s] = src[s].get(start..end).ok_or(PdeError::BufferTooSmall {
            buffer: "src",
            required: end,
            actual: src[s].len(),
        })?;
    }
    Ok(out)
}

#[inline]
pub(super) fn subslice_dst<'a, const N: usize>(
    dst: &'a mut [&mut [f64]; N],
    start: usize,
    end: usize,
) -> Result<[&'a mut [f64]; N], PdeError> {
    let mut out: [&mut [f64]; N] = core::array::from_fn(|_| &mut [][..]);
    for (slot, target) in out.iter_mut().zip(dst.iter_mut()) {
        let actual = target.len();
        *slot = target.get_mut(start..end).ok_or(PdeError::BufferTooSmall {
            buffer: "dst",
            required: end,
            actual,
        })?;
    }
    Ok(out)
}
