use super::traits::VectorOperations;
use std::ops::{Add, AddAssign, Mul, MulAssign};

#[verified_engine::verified]
pub(super) fn fused_rk4_stage1_slice(
    acc: &mut [f64],
    stage: &mut [f64],
    y_n: &[f64],
    k: &[f64],
    acc_scale: f64,
    stage_scale: f64,
) {
    for (((a, s), &y), &kv) in acc
        .iter_mut()
        .zip(stage.iter_mut())
        .zip(y_n.iter())
        .zip(k.iter())
    {
        *a = y + kv * acc_scale;
        *s = y + kv * stage_scale;
    }
}

#[verified_engine::verified]
pub(super) fn fused_rk4_accum_prepare_slice(
    acc: &mut [f64],
    stage: &mut [f64],
    y_n: &[f64],
    k: &[f64],
    acc_scale: f64,
    stage_scale: f64,
) {
    for (((a, s), &y), &kv) in acc
        .iter_mut()
        .zip(stage.iter_mut())
        .zip(y_n.iter())
        .zip(k.iter())
    {
        *a += kv * acc_scale;
        *s = y + kv * stage_scale;
    }
}

/// A wrapper around `Vec<f64>` that implements `VectorOperations`.
/// Use this when you need a heap-allocated state vector.
#[derive(Debug, Clone, PartialEq)]
pub struct VecState(pub Vec<f64>);

impl Add for VecState {
    type Output = Self;

    #[verified_engine::verified]
    fn add(mut self, rhs: Self) -> Self {
        let len = std::cmp::min(self.0.len(), rhs.0.len());
        self.0.truncate(len);
        for (a, b) in self.0.iter_mut().zip(rhs.0.iter()) {
            *a += b;
        }
        self
    }
}

impl AddAssign for VecState {
    #[verified_engine::verified]
    fn add_assign(&mut self, rhs: Self) {
        let len = std::cmp::min(self.0.len(), rhs.0.len());
        // Use zip to avoid bounds checks and handle length mismatch gracefully
        for (a, b) in self.0.iter_mut().zip(rhs.0.iter()).take(len) {
            *a += b;
        }
    }
}

impl Mul<f64> for VecState {
    type Output = Self;

    #[verified_engine::verified]
    fn mul(mut self, scalar: f64) -> Self {
        for val in self.0.iter_mut() {
            *val *= scalar;
        }
        self
    }
}

impl MulAssign<f64> for VecState {
    #[verified_engine::verified]
    fn mul_assign(&mut self, scalar: f64) {
        for val in self.0.iter_mut() {
            *val *= scalar;
        }
    }
}

impl VectorOperations for VecState {
    #[verified_engine::verified]
    fn scale_add(&mut self, other: &Self, scale: f64) {
        let len = std::cmp::min(self.0.len(), other.0.len());
        for (a, b) in self.0.iter_mut().zip(other.0.iter()).take(len) {
            *a += b * scale;
        }
    }

    #[verified_engine::verified(alloc_ok = "workspace_init")]
    fn copy_from(&mut self, other: &Self) {
        // Reuse buffer if possible
        if self.0.len() != other.0.len() {
            self.0.resize(other.0.len(), 0.0);
        }
        self.0.copy_from_slice(&other.0);
    }

    #[verified_engine::verified(alloc_ok = "workspace_init")]
    fn copy_from_scaled(&mut self, source: &Self, other: &Self, scale: f64) {
        if self.0.len() != source.0.len() {
            self.0.resize(source.0.len(), 0.0);
        }
        for ((dst, src), oth) in self.0.iter_mut().zip(source.0.iter()).zip(other.0.iter()) {
            *dst = *src + *oth * scale;
        }
    }

    #[verified_engine::verified(alloc_ok = "workspace_init")]
    fn rk4_stage1_init(
        &mut self,
        y_n: &Self,
        k: &Self,
        acc_scale: f64,
        stage_out: &mut Self,
        stage_scale: f64,
    ) {
        if self.0.len() != y_n.0.len() {
            self.0.resize(y_n.0.len(), 0.0);
        }
        if stage_out.0.len() != y_n.0.len() {
            stage_out.0.resize(y_n.0.len(), 0.0);
        }
        fused_rk4_stage1_slice(
            &mut self.0,
            &mut stage_out.0,
            &y_n.0,
            &k.0,
            acc_scale,
            stage_scale,
        );
    }

    #[verified_engine::verified(alloc_ok = "workspace_init")]
    fn rk4_stage_accum_prepare(
        &mut self,
        y_n: &Self,
        k: &Self,
        acc_scale: f64,
        stage_out: &mut Self,
        stage_scale: f64,
    ) {
        if stage_out.0.len() != y_n.0.len() {
            stage_out.0.resize(y_n.0.len(), 0.0);
        }
        fused_rk4_accum_prepare_slice(
            &mut self.0,
            &mut stage_out.0,
            &y_n.0,
            &k.0,
            acc_scale,
            stage_scale,
        );
    }

    #[verified_engine::verified]
    fn as_f64_slice(&self) -> Option<&[f64]> {
        Some(&self.0)
    }

    #[verified_engine::verified]
    fn as_f64_slice_mut(&mut self) -> Option<&mut [f64]> {
        Some(&mut self.0)
    }
}

/// A zero-overhead wrapper for fixed-size arrays implementing `VectorOperations`.
///
/// Use this for small systems where stack allocation is preferred.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArrayState<const N: usize>(pub [f64; N]);

impl<const N: usize> Default for ArrayState<N> {
    #[verified_engine::verified]
    fn default() -> Self {
        Self([0.0; N])
    }
}

impl<const N: usize> ArrayState<N> {
    /// Constructs a zero-initialized stack state vector of dimension `N`.
    #[must_use]
    #[verified_engine::verified]
    pub fn zeros() -> Self {
        Self([0.0; N])
    }

    /// Computes the $L_\infty$ (maximum absolute component) difference between two states.
    #[must_use]
    #[verified_engine::verified]
    pub fn max_abs_diff(&self, other: &Self) -> f64 {
        let mut max_diff = 0.0_f64;
        for (a, b) in self.0.iter().zip(other.0.iter()) {
            let diff = (*a - *b).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        max_diff
    }

    /// Returns `true` if every component of the state vector is finite (`!NaN && !Infinite`).
    #[must_use]
    #[verified_engine::verified]
    pub fn is_finite(&self) -> bool {
        self.0.iter().all(|v| v.is_finite())
    }
}

impl<const N: usize> Add for ArrayState<N> {
    type Output = Self;
    #[verified_engine::verified]
    fn add(self, rhs: Self) -> Self {
        let mut arr = [0.0; N];
        for (i, val) in arr.iter_mut().enumerate() {
            *val = self.0[i] + rhs.0[i];
        }
        Self(arr)
    }
}

impl<const N: usize> Mul<f64> for ArrayState<N> {
    type Output = Self;
    #[verified_engine::verified]
    fn mul(self, scalar: f64) -> Self {
        let mut arr = [0.0; N];
        for (i, val) in arr.iter_mut().enumerate() {
            *val = self.0[i] * scalar;
        }
        Self(arr)
    }
}

impl<const N: usize> AddAssign for ArrayState<N> {
    #[verified_engine::verified]
    fn add_assign(&mut self, rhs: Self) {
        for (a, b) in self.0.iter_mut().zip(rhs.0.iter()) {
            *a += b;
        }
    }
}

impl<const N: usize> MulAssign<f64> for ArrayState<N> {
    #[verified_engine::verified]
    fn mul_assign(&mut self, scalar: f64) {
        for val in self.0.iter_mut() {
            *val *= scalar;
        }
    }
}

impl<const N: usize> VectorOperations for ArrayState<N> {
    #[verified_engine::verified]
    fn scale_add(&mut self, other: &Self, scale: f64) {
        for (a, b) in self.0.iter_mut().zip(other.0.iter()) {
            *a += b * scale;
        }
    }

    #[verified_engine::verified]
    fn copy_from(&mut self, other: &Self) {
        self.0 = other.0;
    }

    #[verified_engine::verified]
    fn copy_from_scaled(&mut self, source: &Self, other: &Self, scale: f64) {
        for ((dst, src), oth) in self.0.iter_mut().zip(source.0.iter()).zip(other.0.iter()) {
            *dst = *src + *oth * scale;
        }
    }

    #[verified_engine::verified]
    fn rk4_stage1_init(
        &mut self,
        y_n: &Self,
        k: &Self,
        acc_scale: f64,
        stage_out: &mut Self,
        stage_scale: f64,
    ) {
        fused_rk4_stage1_slice(
            &mut self.0,
            &mut stage_out.0,
            &y_n.0,
            &k.0,
            acc_scale,
            stage_scale,
        );
    }

    #[verified_engine::verified]
    fn rk4_stage_accum_prepare(
        &mut self,
        y_n: &Self,
        k: &Self,
        acc_scale: f64,
        stage_out: &mut Self,
        stage_scale: f64,
    ) {
        fused_rk4_accum_prepare_slice(
            &mut self.0,
            &mut stage_out.0,
            &y_n.0,
            &k.0,
            acc_scale,
            stage_scale,
        );
    }

    #[verified_engine::verified]
    fn as_f64_slice(&self) -> Option<&[f64]> {
        Some(&self.0)
    }

    #[verified_engine::verified]
    fn as_f64_slice_mut(&mut self) -> Option<&mut [f64]> {
        Some(&mut self.0)
    }
}
