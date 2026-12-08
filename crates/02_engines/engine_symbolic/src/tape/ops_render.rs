// [cite:engine_symbolic]
//! Differentiable volumetric NeRF ray-marching and 2D Gaussian splatting alpha-compositing on [`ReverseTape`].

use super::wengert::{OP_GAUSSIAN_SPLAT, OP_VOLUME_RAY_MARCH, ReverseTape, TapeSlice};
use crate::error::SymbolicError;
use math_scalars::{ComplexField, RealField};

impl<'a, T: RealField> ReverseTape<'a, T> {
    /// Differentiable volumetric ray-marching quadrature:
    /// $$\hat{\mathbf{C}} = \sum_{i=0}^{S-1} T_i \left(1 - \exp(-\sigma_i \delta_i)\right) \mathbf{c}_i, \qquad T_i = \exp\!\left(-\sum_{j=0}^{i-1} \sigma_j \delta_j\right)$$
    ///
    /// - `densities`: `S` non-negative sample densities $\sigma_i$.
    /// - `colors`: `3 * S` interleaved RGB radiances `[r_0, g_0, b_0, ...]`.
    /// - `deltas`: `S` ray-segment lengths $\delta_i$.
    /// - `transmittance_cutoff`: early-termination threshold (e.g. `1e-4`, or `0.0` to integrate all samples).
    pub fn volume_ray_march(
        &mut self,
        densities: TapeSlice,
        colors: TapeSlice,
        deltas: &[T],
        transmittance_cutoff: T,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(densities)?;
        self.check_slice(colors)?;
        let s = densities.len();
        if deltas.len() != s || colors.len() != s * 3 {
            return Err(SymbolicError::DimensionMismatch {
                expected: s * 3,
                actual: colors.len(),
            });
        }
        let sd = densities.start as usize;
        let sc = colors.start as usize;
        // Store [delta_0..delta_s, T_0..T_{s}] in meta_t:
        let t_off = self.reserve_meta_t(s * 2 + 1)?;
        self.meta_t[t_off..t_off + s].copy_from_slice(deltas);

        let mut trans = T::ONE;
        let mut rgb = [T::ZERO; 3];
        let mut active = 0usize;
        for (i, &delta) in deltas.iter().enumerate() {
            self.meta_t[t_off + s + i] = trans;
            let sigma = self.values[sd + i];
            let tau = (sigma * delta).max(T::ZERO);
            let exp_neg = (-tau).exp();
            let alpha = T::ONE - exp_neg;
            let weight = trans * alpha;
            rgb[0] += weight * self.values[sc + i * 3];
            rgb[1] += weight * self.values[sc + i * 3 + 1];
            rgb[2] += weight * self.values[sc + i * 3 + 2];
            trans *= exp_neg;
            active = i + 1;
            if transmittance_cutoff > T::ZERO && trans < transmittance_cutoff {
                break;
            }
        }
        self.meta_t[t_off + s + active] = trans;

        let out = self.alloc_vars(3)?;
        let so = out.start as usize;
        self.values[so..so + 3].copy_from_slice(&rgb);
        let aux = self.alloc_meta_u32(&[s as u32, active as u32, t_off as u32])?;
        self.push_op(
            OP_VOLUME_RAY_MARCH,
            out.start,
            densities.start,
            colors.start,
            aux,
        )?;
        Ok(out)
    }

    pub(crate) fn pullback_volume_ray_march(
        &mut self,
        out: usize,
        sd: usize,
        sc: usize,
        aux: usize,
    ) {
        let s = self.meta_u32[aux] as usize;
        let active = self.meta_u32[aux + 1] as usize;
        let t_off = self.meta_u32[aux + 2] as usize;
        let gc0 = self.adjoints[out];
        let gc1 = self.adjoints[out + 1];
        let gc2 = self.adjoints[out + 2];

        let mut suffix = [T::ZERO; 3];
        for i in (0..active).rev() {
            let delta = self.meta_t[t_off + i];
            let t_i = self.meta_t[t_off + s + i];
            let sigma = self.values[sd + i];
            let raw_tau = sigma * delta;
            let tau = raw_tau.max(T::ZERO);
            let exp_neg = (-tau).exp();
            let t_next = t_i * exp_neg;
            let weight = t_i * (T::ONE - exp_neg);

            let c0 = self.values[sc + i * 3];
            let c1 = self.values[sc + i * 3 + 1];
            let c2 = self.values[sc + i * 3 + 2];

            self.adjoints[sc + i * 3] += weight * gc0;
            self.adjoints[sc + i * 3 + 1] += weight * gc1;
            self.adjoints[sc + i * 3 + 2] += weight * gc2;

            if raw_tau > T::ZERO {
                let dot_ci = gc0 * c0 + gc1 * c1 + gc2 * c2;
                let dot_suf = gc0 * suffix[0] + gc1 * suffix[1] + gc2 * suffix[2];
                self.adjoints[sd + i] += delta * (t_next * dot_ci - dot_suf);
            }

            suffix[0] += weight * c0;
            suffix[1] += weight * c1;
            suffix[2] += weight * c2;
        }
    }

    /// Differentiable 2D Gaussian splatting front-to-back alpha blending at `pixel = [px, py]`:
    /// $$\hat{\mathbf{C}} = \sum_{i=0}^{M-1} T_i \alpha_i \mathbf{c}_i, \quad \alpha_i = o_i \exp\!\left(a_i \Delta x_i^2 + 2 b_i \Delta x_i \Delta y_i + c_i \Delta y_i^2\right)$$
    ///
    /// - `means`: `2 * M` splat centers `[mx_0, my_0, ...]`.
    /// - `conics`: `3 * M` symmetric conic entries `[a_0, b_0, c_0, ...]` ($\text{Conic} = -\frac{1}{2}\Sigma^{-1}$).
    /// - `opacities`: `M` scalar opacities $o_i$.
    /// - `colors`: `3 * M` RGB colors `[r_0, g_0, b_0, ...]`.
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_splat_alpha_blend(
        &mut self,
        means: TapeSlice,
        conics: TapeSlice,
        opacities: TapeSlice,
        colors: TapeSlice,
        pixel: [T; 2],
        transmittance_cutoff: T,
    ) -> Result<TapeSlice, SymbolicError> {
        self.check_slice(means)?;
        self.check_slice(conics)?;
        self.check_slice(opacities)?;
        self.check_slice(colors)?;
        let m = opacities.len();
        if means.len() != m * 2 || conics.len() != m * 3 || colors.len() != m * 3 {
            return Err(SymbolicError::DimensionMismatch {
                expected: m * 8,
                actual: means.len() + conics.len() + colors.len(),
            });
        }
        // Store [px, py, T_0..T_m, alpha_0..alpha_m, exp_0..exp_m] in meta_t:
        let t_off = self.reserve_meta_t(2 + m * 3)?;
        self.meta_t[t_off] = pixel[0];
        self.meta_t[t_off + 1] = pixel[1];

        let min_pow = <T as ComplexField>::from_f64(-16.0);
        let mut trans = T::ONE;
        let mut rgb = [T::ZERO; 3];
        let mut active = 0usize;
        let (sm, scon, sop, scol) = (
            means.start as usize,
            conics.start as usize,
            opacities.start as usize,
            colors.start as usize,
        );

        for i in 0..m {
            let (ev, alpha) = self.eval_splat_alpha(pixel, sm, scon, sop, i, min_pow);
            self.meta_t[t_off + 2 + i] = trans;
            self.meta_t[t_off + 2 + m + i] = alpha;
            self.meta_t[t_off + 2 + 2 * m + i] = ev;

            let contrib = alpha * trans;
            rgb[0] += contrib * self.values[scol + i * 3];
            rgb[1] += contrib * self.values[scol + i * 3 + 1];
            rgb[2] += contrib * self.values[scol + i * 3 + 2];
            trans *= T::ONE - alpha;
            active = i + 1;
            if transmittance_cutoff > T::ZERO && trans < transmittance_cutoff {
                break;
            }
        }

        let out = self.alloc_vars(3)?;
        let so = out.start as usize;
        self.values[so..so + 3].copy_from_slice(&rgb);
        let aux = self.alloc_meta_u32(&[
            m as u32,
            active as u32,
            means.start,
            conics.start,
            opacities.start,
            colors.start,
            t_off as u32,
        ])?;
        self.push_op(OP_GAUSSIAN_SPLAT, out.start, 0, 0, aux)?;
        Ok(out)
    }

    fn eval_splat_alpha(
        &self,
        pixel: [T; 2],
        sm: usize,
        scon: usize,
        sop: usize,
        i: usize,
        min_pow: T,
    ) -> (T, T) {
        let dx = pixel[0] - self.values[sm + i * 2];
        let dy = pixel[1] - self.values[sm + i * 2 + 1];
        let a = self.values[scon + i * 3];
        let b = self.values[scon + i * 3 + 1];
        let c = self.values[scon + i * 3 + 2];
        let power = a * dx * dx + T::TWO * b * dx * dy + c * dy * dy;
        let max_alpha = <T as ComplexField>::from_f64(0.99);
        if power >= min_pow && power <= T::ZERO {
            let e = power.exp();
            let alpha = (self.values[sop + i] * e).max(T::ZERO).min(max_alpha);
            (e, alpha)
        } else {
            (T::ZERO, T::ZERO)
        }
    }

    pub(crate) fn pullback_gaussian_splat(&mut self, out: usize, aux: usize) {
        let m = self.meta_u32[aux] as usize;
        let active = self.meta_u32[aux + 1] as usize;
        let sm = self.meta_u32[aux + 2] as usize;
        let scon = self.meta_u32[aux + 3] as usize;
        let sop = self.meta_u32[aux + 4] as usize;
        let scol = self.meta_u32[aux + 5] as usize;
        let t_off = self.meta_u32[aux + 6] as usize;

        let px = self.meta_t[t_off];
        let py = self.meta_t[t_off + 1];
        let gc0 = self.adjoints[out];
        let gc1 = self.adjoints[out + 1];
        let gc2 = self.adjoints[out + 2];
        let max_alpha = <T as ComplexField>::from_f64(0.99);
        let mut adj_t = T::ZERO;

        for i in (0..active).rev() {
            let t_i = self.meta_t[t_off + 2 + i];
            let alpha = self.meta_t[t_off + 2 + m + i];
            let ev = self.meta_t[t_off + 2 + 2 * m + i];
            let c0 = self.values[scol + i * 3];
            let c1 = self.values[scol + i * 3 + 1];
            let c2 = self.values[scol + i * 3 + 2];
            let contrib = t_i * alpha;

            self.adjoints[scol + i * 3] += contrib * gc0;
            self.adjoints[scol + i * 3 + 1] += contrib * gc1;
            self.adjoints[scol + i * 3 + 2] += contrib * gc2;

            let dot_c = gc0 * c0 + gc1 * c1 + gc2 * c2;
            let d_alpha = t_i * (dot_c - adj_t);
            adj_t = alpha * dot_c + (T::ONE - alpha) * adj_t;

            let raw_alpha = self.values[sop + i] * ev;
            if ev > T::ZERO && raw_alpha > T::ZERO && raw_alpha < max_alpha {
                self.adjoints[sop + i] += d_alpha * ev;
                let d_pow = d_alpha * alpha;
                let dx = px - self.values[sm + i * 2];
                let dy = py - self.values[sm + i * 2 + 1];
                let a = self.values[scon + i * 3];
                let b = self.values[scon + i * 3 + 1];
                let c = self.values[scon + i * 3 + 2];

                self.adjoints[scon + i * 3] += d_pow * dx * dx;
                self.adjoints[scon + i * 3 + 1] += d_pow * T::TWO * dx * dy;
                self.adjoints[scon + i * 3 + 2] += d_pow * dy * dy;
                self.adjoints[sm + i * 2] -= d_pow * T::TWO * (a * dx + b * dy);
                self.adjoints[sm + i * 2 + 1] -= d_pow * T::TWO * (b * dx + c * dy);
            }
        }
    }
}
