//! Concrete [`DifferentiableNeRF`] neural radiance field backed by [`ReverseTape`] volumetric ray-marching.

// [cite:graph_parameters_rust]
// [cite:engine_symbolic]

use crate::ai::sds::rendering::{NeRFModel, RayBundle};
use crate::ai::sds::training::DifferentiableNeRF;
use engine_linalg::{DenseMatrix as DMatrix, Vec3 as Vector3};
use engine_symbolic::{ReverseTape, SymbolicError, TapeCapacity, TapeSlice, tape_workspace_bytes};
use math_memory::{OwnedByteArena, SolverWorkspace};
use math_scalars::{ComplexField, RealField};

/// Concrete differentiable Neural Radiance Field $(\mathbf{x}, \mathbf{d}) \mapsto (\sigma, \mathbf{c})$
/// trained end-to-end via [`ReverseTape::volume_ray_march`].
///
/// # Mathematical Formulation
/// Parameterizes density and RGB radiance with a smooth two-head MLP over $[\mathbf{x}; \mathbf{d}] \in \mathbb{R}^6$:
/// $$\mathbf{h} = \tanh(W_1 [\mathbf{x}; \mathbf{d}] + \mathbf{b}_1), \quad \sigma = \exp(\mathbf{w}_\sigma^\top \mathbf{h} + b_\sigma), \quad \mathbf{c} = \operatorname{sigmoid}(W_c \mathbf{h} + \mathbf{b}_c)$$
/// integrated along uniform ray segments $[t_{\mathrm{near}}, t_{\mathrm{far}}]$ via classical optical quadrature.
///
/// # Domain & Constraints
/// Requires `hidden_dim >= 1`, `1 <= n_samples <= 32`, and $0 \le t_{\mathrm{near}} < t_{\mathrm{far}}$.
///
/// # Complexity & Numerical Stability
/// Forward and reverse sweeps execute in $O(|\mathcal{R}| \cdot S \cdot H)$ inside a pre-allocated
/// [`SolverWorkspace`] with zero heap allocations.
///
/// # References
/// - Mildenhall et al. (2020), *NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis*, ECCV.
/// - Baydin et al. (2018), *Automatic Differentiation in Machine Learning: a Survey*, JMLR 18(153).
#[derive(Clone, Debug)]
pub struct VolumetricRadianceNeRF {
    /// Flattened `(n_params, 1)` parameter column matrix compatible with [`crate::ai::sds::training::AdamOptimizer`].
    pub params: DMatrix<f64>,
    /// Hidden layer width $H$.
    pub hidden_dim: usize,
    /// Near ray-march bound $t_{\mathrm{near}}$.
    pub t_near: f64,
    /// Far ray-march bound $t_{\mathrm{far}}$.
    pub t_far: f64,
    /// Deterministic midpoint quadrature sample count $S \in [1, 32]$.
    pub n_samples: usize,
}

/// Maximum number of rays recorded onto the [`ReverseTape`] per chunk in [`VolumetricRadianceNeRF::backward_into`].
const MAX_RAY_CHUNK: usize = 256;

impl VolumetricRadianceNeRF {
    /// Total flattened scalar parameter count `11 * H + 4`.
    #[must_use]
    #[verified_engine::verified]
    pub const fn param_count_for(hidden_dim: usize) -> usize {
        hidden_dim * 6 + hidden_dim + hidden_dim + 1 + hidden_dim * 3 + 3
    }

    /// Initializes a deterministic [`VolumetricRadianceNeRF`] on `OxidizeRng` stream `stream`.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(hidden_dim: usize, t_near: f64, t_far: f64, n_samples: usize, stream: u64) -> Self {
        let h = hidden_dim.max(1);
        let total = Self::param_count_for(h);
        let mut rng = oxidize_core::rng::OxidizeRng::default().with_stream(stream);
        let params = DMatrix::from_fn(total, 1, |_, _| {
            (math_rng::sample_closed_open::<f64, _>(&mut rng) - 0.5) * 0.5
        });
        Self {
            params,
            hidden_dim: h,
            t_near,
            t_far,
            n_samples: n_samples.clamp(1, 32),
        }
    }

    /// Computes the [`TapeCapacity`] required to render and differentiate `num_rays` rays
    /// (capped to `256` rays per workspace sweep).
    #[must_use]
    #[verified_engine::verified]
    pub fn tape_capacity(&self, num_rays: usize) -> TapeCapacity {
        let s = self.n_samples.max(1);
        let h = self.hidden_dim.max(1);
        let per_sample = 6 + 2 * h + 16;
        let chunk_rays = num_rays.clamp(1, MAX_RAY_CHUNK);
        let vars = self.params.len() + chunk_rays * (s * per_sample + 12) + 32;
        TapeCapacity::new(vars, vars + 64)
    }

    /// Records `bundle` onto a `RealField`-generic [`ReverseTape`], returning `(params_slice, rgb_pixels_slice)`.
    #[verified_engine::verified]
    pub fn record_bundle_on_tape<'a, T: RealField>(
        tape: &mut ReverseTape<'a, T>,
        params: &[T],
        hidden_dim: usize,
        rays: &[([T; 3], [T; 3])],
        t_near: T,
        t_far: T,
        n_samples: usize,
    ) -> Result<(TapeSlice, TapeSlice), SymbolicError> {
        let h = hidden_dim;
        let p_s = tape.push_inputs(params)?;
        let w1 = TapeSlice {
            start: p_s.start,
            len: (h * 6) as u32,
        };
        let b1 = TapeSlice {
            start: w1.start + w1.len,
            len: h as u32,
        };
        let ws = TapeSlice {
            start: b1.start + b1.len,
            len: h as u32,
        };
        let bs = TapeSlice {
            start: ws.start + ws.len,
            len: 1,
        };
        let wc = TapeSlice {
            start: bs.start + 1,
            len: (3 * h) as u32,
        };
        let bc = TapeSlice {
            start: wc.start + wc.len,
            len: 3,
        };

        let s = n_samples.clamp(1, 32);
        let dt = (t_far - t_near) / T::from_usize(s);
        let half = <T as ComplexField>::from_f64(0.5);
        let deltas = [dt; 32];

        let mut pix_vars = [0_u32; 768];
        if rays.len() * 3 > pix_vars.len() {
            return Err(SymbolicError::CapacityExceeded {
                required: rays.len() * 3,
                capacity: pix_vars.len(),
            });
        }
        for (ri, &(orig, dir)) in rays.iter().enumerate() {
            let rgb = record_single_ray(
                tape,
                w1,
                b1,
                ws,
                bs,
                wc,
                bc,
                h,
                orig,
                dir,
                t_near,
                dt,
                half,
                s,
                &deltas[..s],
            )?;
            pix_vars[ri * 3] = rgb.start;
            pix_vars[ri * 3 + 1] = rgb.start + 1;
            pix_vars[ri * 3 + 2] = rgb.start + 2;
        }
        let mut out = TapeSlice { start: 0, len: 0 };
        for (i, &vid) in pix_vars[..rays.len() * 3].iter().enumerate() {
            let v = tape.scale(engine_symbolic::TapeVar(vid), T::ONE)?;
            if i == 0 {
                out.start = v.0;
            }
        }
        out.len = (rays.len() * 3) as u32;
        Ok((p_s, out))
    }

    /// Evaluates $\nabla_{\boldsymbol{\theta}} \mathcal{L}$ into `grads_out` inside `workspace` with zero heap allocations,
    /// chunking bundles larger than 256 rays across reusable tape sweeps.
    #[verified_engine::verified]
    pub fn backward_into<W: SolverWorkspace + ?Sized>(
        &self,
        bundle: &RayBundle,
        image_grad: &[f64],
        workspace: &mut W,
        grads_out: &mut [f64],
    ) -> Result<(), SymbolicError> {
        let expected_img = bundle.rays.len() * 3;
        if image_grad.len() != expected_img {
            return Err(SymbolicError::DimensionMismatch {
                expected: expected_img,
                actual: image_grad.len(),
            });
        }
        if grads_out.len() != self.params.len() {
            return Err(SymbolicError::DimensionMismatch {
                expected: self.params.len(),
                actual: grads_out.len(),
            });
        }
        grads_out.fill(0.0);
        if bundle.rays.is_empty() {
            return Ok(());
        }
        let mut ray_buf = [([0.0_f64; 3], [0.0_f64; 3]); MAX_RAY_CHUNK];
        let cap = self.tape_capacity(bundle.rays.len());
        let mut tape = ReverseTape::<f64>::new(workspace, cap)?;
        let mut offset = 0usize;
        for chunk in bundle.rays.chunks(MAX_RAY_CHUNK) {
            for (i, r) in chunk.iter().enumerate() {
                ray_buf[i] = (
                    [r.origin.x, r.origin.y, r.origin.z],
                    [r.direction.x, r.direction.y, r.direction.z],
                );
            }
            tape.reset();
            let (p_s, out_s) = Self::record_bundle_on_tape(
                &mut tape,
                self.params.as_slice(),
                self.hidden_dim,
                &ray_buf[..chunk.len()],
                self.t_near,
                self.t_far,
                self.n_samples,
            )?;
            let grad_slice = &image_grad[offset * 3..(offset + chunk.len()) * 3];
            tape.backward_with_grad(out_s, grad_slice)?;
            for (dst, &src) in grads_out.iter_mut().zip(tape.grad_slice(p_s)?) {
                *dst += src;
            }
            offset += chunk.len();
        }
        Ok(())
    }

    /// Fallible variant of [`DifferentiableNeRF::backward`] that surfaces workspace or dimension errors.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn try_backward(
        &self,
        bundle: &RayBundle,
        image_grad: &DMatrix<f64>,
    ) -> Result<DMatrix<f64>, SymbolicError> {
        let cap = self.tape_capacity(bundle.rays.len());
        let mut grads = DMatrix::zeros(self.params.nrows(), self.params.ncols());
        let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap))?;
        self.backward_into(
            bundle,
            image_grad.as_slice(),
            &mut arena,
            grads.as_mut_slice(),
        )?;
        Ok(grads)
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn record_single_ray<'a, T: RealField>(
    tape: &mut ReverseTape<'a, T>,
    w1: TapeSlice,
    b1: TapeSlice,
    ws: TapeSlice,
    bs: TapeSlice,
    wc: TapeSlice,
    bc: TapeSlice,
    h: usize,
    orig: [T; 3],
    dir: [T; 3],
    t_near: T,
    dt: T,
    half: T,
    s: usize,
    deltas: &[T],
) -> Result<TapeSlice, SymbolicError> {
    let mut sig_ids = [0_u32; 32];
    let mut col_ids = [0_u32; 96];
    for i in 0..s {
        let t = t_near + (T::from_usize(i) + half) * dt;
        let q = [
            orig[0] + t * dir[0],
            orig[1] + t * dir[1],
            orig[2] + t * dir[2],
            dir[0],
            dir[1],
            dir[2],
        ];
        let q_s = tape.push_inputs(&q)?;
        let z1 = tape.linear_col_major(w1, q_s, Some(b1), h, 6)?;
        let mut act = TapeSlice { start: 0, len: 0 };
        for k in 0..h {
            let tk = tape.tanh(z1.var(k))?;
            if k == 0 {
                act.start = tk.0;
            }
        }
        act.len = h as u32;
        let raw_sig = tape.linear_col_major(ws, act, Some(bs), 1, h)?;
        let sig = tape.exp(raw_sig.var(0))?;
        sig_ids[i] = sig.0;

        let raw_col = tape.linear_col_major(wc, act, Some(bc), 3, h)?;
        for c in 0..3 {
            let sigm = tape.sigmoid(raw_col.var(c))?;
            col_ids[i * 3 + c] = sigm.0;
        }
    }
    let mut dens_s = TapeSlice {
        start: 0,
        len: s as u32,
    };
    for (i, &id) in sig_ids[..s].iter().enumerate() {
        let v = tape.scale(engine_symbolic::TapeVar(id), T::ONE)?;
        if i == 0 {
            dens_s.start = v.0;
        }
    }
    let mut cols_s = TapeSlice {
        start: 0,
        len: (3 * s) as u32,
    };
    for (i, &id) in col_ids[..3 * s].iter().enumerate() {
        let v = tape.scale(engine_symbolic::TapeVar(id), T::ONE)?;
        if i == 0 {
            cols_s.start = v.0;
        }
    }
    tape.volume_ray_march(dens_s, cols_s, deltas, T::ZERO)
}

impl NeRFModel for VolumetricRadianceNeRF {
    #[verified_engine::verified]
    fn query(&self, pos: &Vector3<f64>, dir: &Vector3<f64>) -> (f64, Vector3<f64>) {
        let h = self.hidden_dim;
        let p = self.params.as_slice();
        let q = [pos.x, pos.y, pos.z, dir.x, dir.y, dir.z];
        let b1_off = h * 6;
        let ws_off = b1_off + h;
        let bs_off = ws_off + h;
        let wc_off = bs_off + 1;
        let bc_off = wc_off + 3 * h;

        let w1 = math_scalars::MatrixView::new(&p[..b1_off], 6, h);
        let wc = math_scalars::MatrixView::new(&p[wc_off..bc_off], h, 3);
        let mut raw_sig = p[bs_off];
        let mut rgb_raw = [p[bc_off], p[bc_off + 1], p[bc_off + 2]];
        for r in 0..h {
            let mut sum = p[b1_off + r];
            for (c, &qc) in q.iter().enumerate() {
                sum += w1[math_scalars::RowCol::new(c, r)] * qc;
            }
            let ar = sum.tanh();
            raw_sig += p[ws_off + r] * ar;
            for (ch, rgb_acc) in rgb_raw.iter_mut().enumerate() {
                *rgb_acc += wc[math_scalars::RowCol::new(r, ch)] * ar;
            }
        }
        let rgb = [
            1.0 / (1.0 + (-rgb_raw[0]).exp()),
            1.0 / (1.0 + (-rgb_raw[1]).exp()),
            1.0 / (1.0 + (-rgb_raw[2]).exp()),
        ];
        (raw_sig.exp(), Vector3::new(rgb[0], rgb[1], rgb[2]))
    }
}

impl DifferentiableNeRF for VolumetricRadianceNeRF {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn backward(&self, bundle: &RayBundle, image_grad: &DMatrix<f64>) -> DMatrix<f64> {
        self.try_backward(bundle, image_grad)
            .unwrap_or_else(|_| DMatrix::zeros(self.params.nrows(), self.params.ncols()))
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn try_backward(
        &self,
        bundle: &RayBundle,
        image_grad: &DMatrix<f64>,
    ) -> Result<DMatrix<f64>, crate::error::AIError> {
        VolumetricRadianceNeRF::try_backward(self, bundle, image_grad)
            .map_err(crate::error::AIError::from)
    }
}
