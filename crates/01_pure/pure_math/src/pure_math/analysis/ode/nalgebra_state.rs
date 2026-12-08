use super::state::{fused_rk4_accum_prepare_slice, fused_rk4_stage1_slice};
use super::traits::VectorOperations;
use nalgebra::{DVector, Vector2, Vector3};

impl VectorOperations for Vector2<f64> {
    #[verified_engine::verified]
    fn scale_add(&mut self, other: &Self, scale: f64) {
        *self += other * scale;
    }

    #[verified_engine::verified]
    fn copy_from(&mut self, other: &Self) {
        *self = *other;
    }

    #[verified_engine::verified]
    fn copy_from_scaled(&mut self, source: &Self, other: &Self, scale: f64) {
        *self = *source + *other * scale;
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
        *self = *y_n + *k * acc_scale;
        *stage_out = *y_n + *k * stage_scale;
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
        *self += *k * acc_scale;
        *stage_out = *y_n + *k * stage_scale;
    }

    #[verified_engine::verified]
    fn as_f64_slice(&self) -> Option<&[f64]> {
        Some(self.as_slice())
    }

    #[verified_engine::verified]
    fn as_f64_slice_mut(&mut self) -> Option<&mut [f64]> {
        Some(self.as_mut_slice())
    }
}

impl VectorOperations for Vector3<f64> {
    #[verified_engine::verified]
    fn scale_add(&mut self, other: &Self, scale: f64) {
        *self += other * scale;
    }

    #[verified_engine::verified]
    fn copy_from(&mut self, other: &Self) {
        *self = *other;
    }

    #[verified_engine::verified]
    fn copy_from_scaled(&mut self, source: &Self, other: &Self, scale: f64) {
        *self = *source + *other * scale;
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
        *self = *y_n + *k * acc_scale;
        *stage_out = *y_n + *k * stage_scale;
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
        *self += *k * acc_scale;
        *stage_out = *y_n + *k * stage_scale;
    }

    #[verified_engine::verified]
    fn as_f64_slice(&self) -> Option<&[f64]> {
        Some(self.as_slice())
    }

    #[verified_engine::verified]
    fn as_f64_slice_mut(&mut self) -> Option<&mut [f64]> {
        Some(self.as_mut_slice())
    }
}

impl VectorOperations for DVector<f64> {
    #[verified_engine::verified]
    fn scale_add(&mut self, other: &Self, scale: f64) {
        // Use slice iteration to avoid temporary allocations from 'other * scale'
        // This assumes DVector storage is contiguous which it is for standard DVector.
        for (a, b) in self.as_mut_slice().iter_mut().zip(other.as_slice().iter()) {
            *a += b * scale;
        }
    }

    #[verified_engine::verified(
        allow_recursion = "delegates trait copy_from to inherent Matrix::copy_from"
    )]
    fn copy_from(&mut self, other: &Self) {
        self.copy_from(other);
    }

    #[verified_engine::verified]
    fn copy_from_scaled(&mut self, source: &Self, other: &Self, scale: f64) {
        if self.len() != source.len() {
            self.copy_from(source);
            self.scale_add(other, scale);
            return;
        }
        for ((dst, src), oth) in self
            .as_mut_slice()
            .iter_mut()
            .zip(source.as_slice().iter())
            .zip(other.as_slice().iter())
        {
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
        if self.len() != y_n.len() || stage_out.len() != y_n.len() {
            self.copy_from_scaled(y_n, k, acc_scale);
            stage_out.copy_from_scaled(y_n, k, stage_scale);
            return;
        }
        fused_rk4_stage1_slice(
            self.as_mut_slice(),
            stage_out.as_mut_slice(),
            y_n.as_slice(),
            k.as_slice(),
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
        if self.len() != y_n.len() || stage_out.len() != y_n.len() {
            self.scale_add(k, acc_scale);
            stage_out.copy_from_scaled(y_n, k, stage_scale);
            return;
        }
        fused_rk4_accum_prepare_slice(
            self.as_mut_slice(),
            stage_out.as_mut_slice(),
            y_n.as_slice(),
            k.as_slice(),
            acc_scale,
            stage_scale,
        );
    }

    #[verified_engine::verified]
    fn as_f64_slice(&self) -> Option<&[f64]> {
        Some(self.as_slice())
    }

    #[verified_engine::verified]
    fn as_f64_slice_mut(&mut self) -> Option<&mut [f64]> {
        Some(self.as_mut_slice())
    }
}
