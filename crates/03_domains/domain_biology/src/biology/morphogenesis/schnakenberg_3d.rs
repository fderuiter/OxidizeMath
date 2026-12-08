//! Zero-allocation periodic 3D Schnakenberg reaction-diffusion `f32` grid stepper.
// [cite:biology]

use math_commons::math_kernel::types::flatten_3d_index;

/// Parameters for a 3D Schnakenberg reaction-diffusion batch step on a cubic `dim^3` grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VolumetricStepJob {
    /// Cubic grid side length (`3..=128`).
    pub dim: usize,
    /// Explicit integration step `dt`.
    pub dt: f32,
    /// Activator diffusion coefficient `D_u`.
    pub du: f32,
    /// Inhibitor diffusion coefficient `D_v`.
    pub dv: f32,
    /// Schnakenberg feed rate `a`.
    pub a: f32,
    /// Schnakenberg feed rate `b`.
    pub b: f32,
    /// Number of explicit substeps executed per dispatch (`1..=8`).
    pub substeps: u32,
}

/// Executes `job.substeps` 7-point periodic 3D Schnakenberg reaction-diffusion sweeps in `f32`
/// using preallocated double buffers (`u_next`, `v_next`) with zero heap allocations.
///
/// ## Mathematical Formulation
/// Integrates the coupled 3D Schnakenberg PDE on a periodic cubic grid $\mathbb{Z}_d^3$
/// via forward Euler with a 7-point discrete Laplacian $\Delta_7$:
/// $$u^{n+1} = \operatorname{clamp}_{[0, 12]}\!\left(u^n + \Delta t\left(D_u \Delta_7 u^n + a - u^n + (u^n)^2 v^n\right)\right),$$
/// $$v^{n+1} = \operatorname{clamp}_{[0, 12]}\!\left(v^n + \Delta t\left(D_v \Delta_7 v^n + b - (u^n)^2 v^n\right)\right).$$
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(\text{substeps} \cdot d^3)$.
/// - **Space**: $\mathcal{O}(1)$ extra memory; reuses caller-supplied `u_next` and `v_next` slices.
///
/// ## Error Bounds & Conditioning
/// Explicit 7-point stencil stability requires $6 \max(D_u, D_v)\,\Delta t \le \frac{1}{2}$;
/// state clamping to $[0, 12]$ bounds transient excursions under stiff parameters.
///
/// # Examples
/// ```rust
/// # use domain_biology::__doctest_facade as math_explorer;
/// use math_explorer::biology::morphogenesis::{VolumetricStepJob, step_schnakenberg_3d_f32};
///
/// let job = VolumetricStepJob {
///     dim: 4,
///     dt: 0.01,
///     du: 0.05,
///     dv: 1.0,
///     a: 0.1,
///     b: 0.9,
///     substeps: 1,
/// };
/// let mut u = vec![1.0_f32; 64];
/// let mut v = vec![0.9_f32; 64];
/// let mut u_next = vec![0.0_f32; 64];
/// let mut v_next = vec![0.0_f32; 64];
/// step_schnakenberg_3d_f32(job, &mut u, &mut v, &mut u_next, &mut v_next);
/// assert!((u[0] - 1.0).abs() < 1e-5);
/// ```
#[verified_engine::verified]
pub fn step_schnakenberg_3d_f32(
    job: VolumetricStepJob,
    u: &mut [f32],
    v: &mut [f32],
    u_next: &mut [f32],
    v_next: &mut [f32],
) {
    let d = job.dim;
    let total = d.saturating_mul(d).saturating_mul(d);
    if d < 3 || u.len() < total || v.len() < total || u_next.len() < total || v_next.len() < total {
        return;
    }
    let steps = job.substeps.clamp(1, 8);
    for _ in 0..steps {
        sweep_single_schnakenberg_substep(job, &u[..total], &v[..total], u_next, v_next);
        u[..total].copy_from_slice(&u_next[..total]);
        v[..total].copy_from_slice(&v_next[..total]);
    }
    debug_assert_eq!(u[..total].len(), total);
}

#[verified_engine::verified]
fn sweep_single_schnakenberg_substep(
    job: VolumetricStepJob,
    u: &[f32],
    v: &[f32],
    u_out: &mut [f32],
    v_out: &mut [f32],
) {
    let d = job.dim;
    for z in 0..d {
        let zm = if z == 0 { d - 1 } else { z - 1 };
        let zp = if z + 1 == d { 0 } else { z + 1 };
        for y in 0..d {
            let ym = if y == 0 { d - 1 } else { y - 1 };
            let yp = if y + 1 == d { 0 } else { y + 1 };
            for x in 0..d {
                let xm = if x == 0 { d - 1 } else { x - 1 };
                let xp = if x + 1 == d { 0 } else { x + 1 };
                let idx = flatten_3d_index(x, y, z, d, d);
                let uc = u[idx];
                let vc = v[idx];
                let lap_u = u[flatten_3d_index(xm, y, z, d, d)]
                    + u[flatten_3d_index(xp, y, z, d, d)]
                    + u[flatten_3d_index(x, ym, z, d, d)]
                    + u[flatten_3d_index(x, yp, z, d, d)]
                    + u[flatten_3d_index(x, y, zm, d, d)]
                    + u[flatten_3d_index(x, y, zp, d, d)]
                    - 6.0 * uc;
                let lap_v = v[flatten_3d_index(xm, y, z, d, d)]
                    + v[flatten_3d_index(xp, y, z, d, d)]
                    + v[flatten_3d_index(x, ym, z, d, d)]
                    + v[flatten_3d_index(x, yp, z, d, d)]
                    + v[flatten_3d_index(x, y, zm, d, d)]
                    + v[flatten_3d_index(x, y, zp, d, d)]
                    - 6.0 * vc;
                let u2v = uc * uc * vc;
                let du_dt = job.du * lap_u + (job.a - uc + u2v);
                let dv_dt = job.dv * lap_v + (job.b - u2v);
                u_out[idx] = (uc + job.dt * du_dt).clamp(0.0, 12.0);
                v_out[idx] = (vc + job.dt * dv_dt).clamp(0.0, 12.0);
            }
        }
    }
}
