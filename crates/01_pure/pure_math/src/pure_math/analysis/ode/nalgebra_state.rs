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

    #[verified_engine::verified]
    fn copy_from(&mut self, other: &Self) {
        if self.len() != other.len() {
            self.resize_vertically_mut(other.len(), 0.0);
        }
        self.as_mut_slice().copy_from_slice(other.as_slice());
    }

    #[verified_engine::verified]
    fn copy_from_scaled(&mut self, source: &Self, other: &Self, scale: f64) {
        if self.len() != source.len() {
            self.resize_vertically_mut(source.len(), 0.0);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dvector_copy_from_and_copy_from_scaled_resize_on_mismatch() {
        let mut dst = DVector::from_vec(vec![9.0]);
        let src = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let other = DVector::from_vec(vec![4.0, 5.0, 6.0]);

        VectorOperations::copy_from(&mut dst, &src);
        assert_eq!(dst, src);

        let mut dst_small = DVector::from_vec(vec![0.0]);
        dst_small.copy_from_scaled(&src, &other, 0.5);
        assert_eq!(dst_small, DVector::from_vec(vec![3.0, 4.5, 6.0]));

        let mut dst_large = DVector::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        dst_large.copy_from_scaled(&src, &other, -1.0);
        assert_eq!(dst_large, DVector::from_vec(vec![-3.0, -3.0, -3.0]));

        let mut acc = DVector::zeros(0);
        let mut stage = DVector::zeros(1);
        acc.rk4_stage1_init(&src, &other, 0.5, &mut stage, 0.25);
        assert_eq!(acc, DVector::from_vec(vec![3.0, 4.5, 6.0]));
        assert_eq!(stage, DVector::from_vec(vec![2.0, 3.25, 4.5]));

        let mut stage2 = DVector::zeros(0);
        acc.rk4_stage_accum_prepare(&src, &other, 0.5, &mut stage2, 1.0);
        assert_eq!(acc, DVector::from_vec(vec![5.0, 7.0, 9.0]));
        assert_eq!(stage2, DVector::from_vec(vec![5.0, 7.0, 9.0]));
    }
}
