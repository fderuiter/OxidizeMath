// [cite:math_commons]
//! Zero-copy conversions between legacy `math_commons::math_kernel::types` wrappers and
//! canonical Tier 0 [`math_scalars`] primitives.

use super::{Dimension, GridIndex, Scalar, ScalarWorkspace, StepSize};

impl From<StepSize> for math_scalars::StepSize<f64> {
    #[inline]
    fn from(value: StepSize) -> Self {
        Self(value.0)
    }
}

impl From<math_scalars::StepSize<f64>> for StepSize {
    #[inline]
    fn from(value: math_scalars::StepSize<f64>) -> Self {
        Self(value.0)
    }
}

impl From<GridIndex> for math_scalars::GridIndex {
    #[inline]
    fn from(value: GridIndex) -> Self {
        Self(value.0)
    }
}

impl From<math_scalars::GridIndex> for GridIndex {
    #[inline]
    fn from(value: math_scalars::GridIndex) -> Self {
        Self(value.0)
    }
}

impl From<Dimension> for math_scalars::Dimension {
    #[inline]
    fn from(value: Dimension) -> Self {
        Self(value.0)
    }
}

impl From<math_scalars::Dimension> for Dimension {
    #[inline]
    fn from(value: math_scalars::Dimension) -> Self {
        Self(value.0)
    }
}

impl<'a, T: Scalar> From<math_scalars::ScalarWorkspace<'a, T>> for ScalarWorkspace<'a, T> {
    #[inline]
    fn from(workspace: math_scalars::ScalarWorkspace<'a, T>) -> Self {
        Self::new(workspace.into_mut_slice())
    }
}

impl<'a, T: Scalar> From<ScalarWorkspace<'a, T>> for math_scalars::ScalarWorkspace<'a, T> {
    #[inline]
    fn from(workspace: ScalarWorkspace<'a, T>) -> Self {
        let slice =
            bytemuck::pod_align_to_mut::<u8, T>(&mut workspace.bytes[workspace.byte_offset..]).1;
        Self::new(slice)
    }
}

impl<T: Scalar> ScalarWorkspace<'_, T> {
    /// Zero-copy borrowed view of the remaining scalar buffer as a [`math_scalars::ScalarWorkspace`].
    #[inline]
    #[must_use]
    pub fn as_math_scalars(&mut self) -> math_scalars::ScalarWorkspace<'_, T> {
        math_scalars::ScalarWorkspace::new(self.as_mut_slice())
    }
}
