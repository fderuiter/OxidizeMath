//! L1-cache-tiled explicit 4th-order Runge-Kutta integrator for decoupled slice ODEs.

/// Decoupled slice-based ODE system $\frac{d\mathbf{y}}{dt} = \mathbf{f}(t, \mathbf{y})$ whose
/// components can be evaluated independently across contiguous slices.
///
/// Reference: Hairer, Nørsett & Wanner (1993), *Solving Ordinary Differential Equations I*,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Inherits classical explicit RK4 absolute stability ($|1 + z + z^2/2 + z^3/6 + z^4/24| \le 1$)
/// per decoupled component.
///
/// # Domain of Validity
/// Valid for decoupled or block-local systems where the derivative at indices `offset..offset + state.len()`
/// depends only on `t`, `offset`, and `state`.
pub trait SliceOdeSystem {
    /// Evaluates $\mathbf{f}(t, \mathbf{y})$ for a contiguous slice starting at `offset`,
    /// writing the result into `out` (`out.len() == state.len()`).
    #[verified_engine::verified]
    fn derivative_slice(&self, t: f64, offset: usize, state: &[f64], out: &mut [f64]);
}

/// Stack-tiled explicit 4th-order Runge-Kutta integrator
/// $\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{\Delta t}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$
/// operating on 256-element `f64` tiles (~8.2 KiB L1d working set with cache-line-padded stack strides, zero heap scratch).
///
/// Reference: Hairer, Nørsett & Wanner (1993), *Solving Ordinary Differential Equations I*,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Global truncation error $O(\Delta t^4)$ with stability polynomial
/// $R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24$ covering imaginary-axis modes up to $|\omega \Delta t| \le 2\sqrt{2}$.
///
/// # Domain of Validity
/// Valid for non-stiff $C^4$ decoupled slice systems where $|\lambda \Delta t| \lesssim 2.78$.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TiledRungeKutta4;

/// Cache-line-padded stack scratch buffers for a single RK4 tile.
///
/// Each `[f64; 8]` (64-byte) pad separates adjacent `[f64; 256]` (2,048-byte) arrays
/// by 2,112 bytes (`2112 % 4096 != 0`), preventing 4K aliasing stalls in L1d.
#[repr(C)]
struct PaddedTileScratch {
    y_acc: [f64; TiledRungeKutta4::TILE],
    _pad0: [f64; 8],
    tmp: [f64; TiledRungeKutta4::TILE],
    _pad1: [f64; 8],
    k: [f64; TiledRungeKutta4::TILE],
}

impl TiledRungeKutta4 {
    /// Number of `f64` scalars per stack tile (`256 * 8 B = 2 KiB` per buffer, `~8.2 KiB` working set).
    pub const TILE: usize = 256;

    /// Constructs a zero-sized `TiledRungeKutta4` solver with zero heap allocation.
    #[must_use]
    #[verified_engine::verified]
    pub const fn new() -> Self {
        Self
    }

    /// Advances `state` in place by one time step `dt` using L1-resident stack tiles of [`Self::TILE`] scalars.
    #[verified_engine::verified]
    pub fn step_slice<S>(&self, system: &S, t: f64, state: &mut [f64], dt: f64)
    where
        S: SliceOdeSystem + ?Sized,
    {
        let mut scratch = PaddedTileScratch {
            y_acc: [0.0_f64; Self::TILE],
            _pad0: [0.0_f64; 8],
            tmp: [0.0_f64; Self::TILE],
            _pad1: [0.0_f64; 8],
            k: [0.0_f64; Self::TILE],
        };

        let (exact_tiles, tail) = state.as_chunks_mut::<{ Self::TILE }>();
        let mut offset = 0usize;
        for chunk in exact_tiles {
            step_tile_exact(
                system,
                t,
                offset,
                dt,
                chunk,
                &mut scratch.y_acc,
                &mut scratch.tmp,
                &mut scratch.k,
            );
            offset = offset.wrapping_add(Self::TILE);
        }

        if !tail.is_empty() {
            let len = tail.len();
            step_tile_tail(
                system,
                t,
                offset,
                dt,
                tail,
                &mut scratch.y_acc[..len],
                &mut scratch.tmp[..len],
                &mut scratch.k[..len],
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
#[verified_engine::verified]
fn step_tile_exact<S>(
    system: &S,
    t: f64,
    offset: usize,
    dt: f64,
    chunk: &mut [f64; TiledRungeKutta4::TILE],
    acc: &mut [f64; TiledRungeKutta4::TILE],
    stage: &mut [f64; TiledRungeKutta4::TILE],
    deriv: &mut [f64; TiledRungeKutta4::TILE],
) where
    S: SliceOdeSystem + ?Sized,
{
    let half_dt = 0.5 * dt;
    let dt_sixth = dt / 6.0;
    let dt_third = dt / 3.0;
    let t_mid = t + half_dt;
    let t_end = t + dt;

    // Stage 1: k1 = f(t, y_n)
    system.derivative_slice(t, offset, chunk, deriv);
    for i in 0..TiledRungeKutta4::TILE {
        let y = chunk[i];
        let k1 = deriv[i];
        acc[i] = y + k1 * dt_sixth;
        stage[i] = y + k1 * half_dt;
    }

    // Stage 2: k2 = f(t + dt/2, y_n + (dt/2)*k1)
    system.derivative_slice(t_mid, offset, stage, deriv);
    for i in 0..TiledRungeKutta4::TILE {
        let y = chunk[i];
        let k2 = deriv[i];
        acc[i] += k2 * dt_third;
        stage[i] = y + k2 * half_dt;
    }

    // Stage 3: k3 = f(t + dt/2, y_n + (dt/2)*k2)
    system.derivative_slice(t_mid, offset, stage, deriv);
    for i in 0..TiledRungeKutta4::TILE {
        let y = chunk[i];
        let k3 = deriv[i];
        acc[i] += k3 * dt_third;
        stage[i] = y + k3 * dt;
    }

    // Stage 4: k4 = f(t + dt, y_n + dt*k3)
    system.derivative_slice(t_end, offset, stage, deriv);
    for i in 0..TiledRungeKutta4::TILE {
        chunk[i] = acc[i] + deriv[i] * dt_sixth;
    }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn step_tile_tail<S>(
    system: &S,
    t: f64,
    offset: usize,
    dt: f64,
    chunk: &mut [f64],
    acc: &mut [f64],
    stage: &mut [f64],
    deriv: &mut [f64],
) where
    S: SliceOdeSystem + ?Sized,
{
    let half_dt = 0.5 * dt;
    let dt_sixth = dt / 6.0;
    let dt_third = dt / 3.0;
    let t_mid = t + half_dt;
    let t_end = t + dt;

    // Stage 1: k1 = f(t, y_n)
    system.derivative_slice(t, offset, chunk, deriv);
    for (((a, s), &y), &k1) in acc
        .iter_mut()
        .zip(stage.iter_mut())
        .zip(chunk.iter())
        .zip(deriv.iter())
    {
        *a = y + k1 * dt_sixth;
        *s = y + k1 * half_dt;
    }

    // Stage 2: k2 = f(t + dt/2, y_n + (dt/2)*k1)
    system.derivative_slice(t_mid, offset, stage, deriv);
    for (((a, s), &y), &k2) in acc
        .iter_mut()
        .zip(stage.iter_mut())
        .zip(chunk.iter())
        .zip(deriv.iter())
    {
        *a += k2 * dt_third;
        *s = y + k2 * half_dt;
    }

    // Stage 3: k3 = f(t + dt/2, y_n + (dt/2)*k2)
    system.derivative_slice(t_mid, offset, stage, deriv);
    for (((a, s), &y), &k3) in acc
        .iter_mut()
        .zip(stage.iter_mut())
        .zip(chunk.iter())
        .zip(deriv.iter())
    {
        *a += k3 * dt_third;
        *s = y + k3 * dt;
    }

    // Stage 4: k4 = f(t + dt, y_n + dt*k3)
    system.derivative_slice(t_end, offset, stage, deriv);
    for ((y, &a), &k4) in chunk.iter_mut().zip(acc.iter()).zip(deriv.iter()) {
        *y = a + k4 * dt_sixth;
    }
}
