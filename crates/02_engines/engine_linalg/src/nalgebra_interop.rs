#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_linalg]
//! Optional bidirectional conversions between native [`math_scalars`] types and `nalgebra` types.

use math_scalars::{
    DenseMatrix, DenseVector, Mat2, Mat3, Mat4, Point2, Point3, Quat, RealField, Vec2, Vec3, Vec4,
};
use nalgebra::{
    DMatrix, DVector, Matrix2, Matrix3, Matrix4, Point2 as NaPoint2, Point3 as NaPoint3,
    Quaternion, Scalar as NaScalar, UnitQuaternion, Vector2, Vector3, Vector4,
};

/// Converts a native OxidizeMath matrix/vector/geometry value into its `nalgebra` counterpart.
pub trait IntoNalgebra {
    /// Target `nalgebra` type.
    type Target;

    /// Converts `self` into the corresponding `nalgebra` value.
    fn into_nalgebra(self) -> Self::Target;
}

/// Converts a `nalgebra` value into its native OxidizeMath counterpart.
pub trait FromNalgebra<T>: Sized {
    /// Converts `value` from `nalgebra` into `Self`.
    fn from_nalgebra(value: T) -> Self;
}

impl<T: NaScalar + Copy> IntoNalgebra for DenseMatrix<T> {
    type Target = DMatrix<T>;

    #[inline]
    fn into_nalgebra(self) -> DMatrix<T> {
        DMatrix::from_row_slice(self.nrows(), self.ncols(), self.as_slice())
    }
}

impl<T: NaScalar + Copy> FromNalgebra<&DMatrix<T>> for DenseMatrix<T> {
    #[inline]
    fn from_nalgebra(m: &DMatrix<T>) -> Self {
        Self::from_column_slice(m.nrows(), m.ncols(), m.as_slice())
    }
}

impl<T: NaScalar + Copy> FromNalgebra<DMatrix<T>> for DenseMatrix<T> {
    #[inline]
    fn from_nalgebra(m: DMatrix<T>) -> Self {
        Self::from_nalgebra(&m)
    }
}

impl<T: NaScalar + Copy> IntoNalgebra for DenseVector<T> {
    type Target = DVector<T>;

    #[inline]
    fn into_nalgebra(self) -> DVector<T> {
        DVector::from_vec(self.into_vec())
    }
}

impl<T: NaScalar + Copy> FromNalgebra<&DVector<T>> for DenseVector<T> {
    #[inline]
    fn from_nalgebra(v: &DVector<T>) -> Self {
        Self::from_slice(v.as_slice())
    }
}

impl<T: NaScalar + Copy> FromNalgebra<DVector<T>> for DenseVector<T> {
    #[inline]
    fn from_nalgebra(v: DVector<T>) -> Self {
        Self::from_nalgebra(&v)
    }
}

impl<T: NaScalar> IntoNalgebra for Vec2<T> {
    type Target = Vector2<T>;
    #[inline]
    fn into_nalgebra(self) -> Vector2<T> {
        Vector2::new(self.x, self.y)
    }
}

impl<T: NaScalar + Copy> FromNalgebra<Vector2<T>> for Vec2<T> {
    #[inline]
    fn from_nalgebra(v: Vector2<T>) -> Self {
        Self::new(v.x, v.y)
    }
}

impl<T: NaScalar> IntoNalgebra for Vec3<T> {
    type Target = Vector3<T>;
    #[inline]
    fn into_nalgebra(self) -> Vector3<T> {
        Vector3::new(self.x, self.y, self.z)
    }
}

impl<T: NaScalar + Copy> FromNalgebra<Vector3<T>> for Vec3<T> {
    #[inline]
    fn from_nalgebra(v: Vector3<T>) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl<T: NaScalar> IntoNalgebra for Vec4<T> {
    type Target = Vector4<T>;
    #[inline]
    fn into_nalgebra(self) -> Vector4<T> {
        Vector4::new(self.x, self.y, self.z, self.w)
    }
}

impl<T: NaScalar + Copy> FromNalgebra<Vector4<T>> for Vec4<T> {
    #[inline]
    fn from_nalgebra(v: Vector4<T>) -> Self {
        Self::new(v.x, v.y, v.z, v.w)
    }
}

impl<T: NaScalar> IntoNalgebra for Point2<T> {
    type Target = NaPoint2<T>;
    #[inline]
    fn into_nalgebra(self) -> NaPoint2<T> {
        NaPoint2::new(self.coords.x, self.coords.y)
    }
}

impl<T: NaScalar + Copy> FromNalgebra<NaPoint2<T>> for Point2<T> {
    #[inline]
    fn from_nalgebra(p: NaPoint2<T>) -> Self {
        Self::new(p.x, p.y)
    }
}

impl<T: NaScalar> IntoNalgebra for Point3<T> {
    type Target = NaPoint3<T>;
    #[inline]
    fn into_nalgebra(self) -> NaPoint3<T> {
        NaPoint3::new(self.coords.x, self.coords.y, self.coords.z)
    }
}

impl<T: NaScalar + Copy> FromNalgebra<NaPoint3<T>> for Point3<T> {
    #[inline]
    fn from_nalgebra(p: NaPoint3<T>) -> Self {
        Self::new(p.x, p.y, p.z)
    }
}

impl<T: NaScalar + Copy> IntoNalgebra for Mat2<T> {
    type Target = Matrix2<T>;
    #[inline]
    fn into_nalgebra(self) -> Matrix2<T> {
        Matrix2::from_row_slice(self.as_slice())
    }
}

impl<T: NaScalar + Copy> FromNalgebra<Matrix2<T>> for Mat2<T> {
    #[inline]
    fn from_nalgebra(m: Matrix2<T>) -> Self {
        Self::new(m[(0, 0)], m[(0, 1)], m[(1, 0)], m[(1, 1)])
    }
}

impl<T: NaScalar + Copy> IntoNalgebra for Mat3<T> {
    type Target = Matrix3<T>;
    #[inline]
    fn into_nalgebra(self) -> Matrix3<T> {
        Matrix3::from_row_slice(self.as_slice())
    }
}

impl<T: NaScalar + Copy> FromNalgebra<Matrix3<T>> for Mat3<T> {
    #[inline]
    fn from_nalgebra(m: Matrix3<T>) -> Self {
        Self::new(
            m[(0, 0)],
            m[(0, 1)],
            m[(0, 2)],
            m[(1, 0)],
            m[(1, 1)],
            m[(1, 2)],
            m[(2, 0)],
            m[(2, 1)],
            m[(2, 2)],
        )
    }
}

impl<T: NaScalar + Copy> IntoNalgebra for Mat4<T> {
    type Target = Matrix4<T>;
    #[inline]
    fn into_nalgebra(self) -> Matrix4<T> {
        Matrix4::from_row_slice(self.as_slice())
    }
}

impl<T: NaScalar + Copy> FromNalgebra<Matrix4<T>> for Mat4<T> {
    #[inline]
    fn from_nalgebra(m: Matrix4<T>) -> Self {
        Self::new(
            m[(0, 0)],
            m[(0, 1)],
            m[(0, 2)],
            m[(0, 3)],
            m[(1, 0)],
            m[(1, 1)],
            m[(1, 2)],
            m[(1, 3)],
            m[(2, 0)],
            m[(2, 1)],
            m[(2, 2)],
            m[(2, 3)],
            m[(3, 0)],
            m[(3, 1)],
            m[(3, 2)],
            m[(3, 3)],
        )
    }
}

impl<T: nalgebra::RealField + RealField + Copy> IntoNalgebra for Quat<T> {
    type Target = UnitQuaternion<T>;
    #[inline]
    fn into_nalgebra(self) -> UnitQuaternion<T> {
        UnitQuaternion::from_quaternion(Quaternion::new(self.w, self.x, self.y, self.z))
    }
}

impl<T: nalgebra::RealField + Copy> FromNalgebra<UnitQuaternion<T>> for Quat<T> {
    #[inline]
    fn from_nalgebra(q: UnitQuaternion<T>) -> Self {
        let c = q.quaternion().coords;
        Self::new(c.w, c.x, c.y, c.z)
    }
}

impl<T: NaScalar + Copy> FromNalgebra<Quaternion<T>> for Quat<T> {
    #[inline]
    fn from_nalgebra(q: Quaternion<T>) -> Self {
        Self::new(q.coords.w, q.coords.x, q.coords.y, q.coords.z)
    }
}
