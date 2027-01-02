// [cite:math_scalars]
//! `#![no_std]` stack-allocated 2D, 3D, and 4D geometry primitives.
//!
//! Provides [`Vec2`], [`Vec3`], [`Vec4`], [`Point2`], [`Point3`], [`Mat2`], [`Mat3`], [`Mat4`],
//! and [`Quat`] with `#[repr(C)]` / `#[repr(transparent)]` layouts, `bytemuck` support, and
//! optional `serde` serialization.

/// Fixed-size $2 \times 2$ row-major matrix [`Mat2`].
pub mod mat2;
/// Fixed-size $3 \times 3$ row-major matrix [`Mat3`].
pub mod mat3;
/// Fixed-size $4 \times 4$ row-major matrix [`Mat4`].
pub mod mat4;
/// Fixed-size 2D and 3D affine points [`Point2`] and [`Point3`].
pub mod point;
/// Unit/general quaternion [`Quat`] for 3D rotations and orientation interpolation.
pub mod quat;
/// Fixed-size const-generic stack vector [`StaticVec`] and square matrix [`StaticMat`].
pub mod static_array;
mod static_array_ops;
/// Fixed-size 2D, 3D, and 4D Euclidean vectors [`Vec2`], [`Vec3`], and [`Vec4`].
pub mod vec;
mod vec_ops;

pub use mat2::Mat2;
pub use mat3::Mat3;
pub use mat4::Mat4;
pub use point::{Point2, Point3};
pub use quat::Quat;
pub use static_array::{StaticMat, StaticVec};
pub use vec::{Vec2, Vec3, Vec4};

#[cfg(test)]
mod tests;
