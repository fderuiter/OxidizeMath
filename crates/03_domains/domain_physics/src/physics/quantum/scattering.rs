//! # Stationary 1D Transfer-Matrix Scattering & Wavepacket Transmission
//!
//! Zero-allocation unimodular $2 \times 2$ state transfer-matrix propagation across
//! piecewise-constant, double-barrier, sculpted, and bytecode-compiled `V(x)` potentials,
//! paired with stack-resident composite Gauss-Kronrod wavepacket transmission expectations.
//!
//! For incident wave number $k > 0$ with energy $E = \frac{\hbar^2 k^2}{2m}$, each constant
//! potential segment $(V_j, \Delta x_j)$ maps $[\psi, \partial_x \psi]^\top$ via
//! $M_j \in \mathrm{SL}(2, \mathbb{R})$, yielding stationary transmission:
//!
//! $$ T(k) = \frac{4}{(M_{00} + M_{11})^2 + \left(k M_{01} - \frac{M_{10}}{k}\right)^2} \in [0, 1] $$
//!
//! ## Example
//!
//! ```rust
//! # use domain_physics::__doctest_facade as math_explorer;
//! use math_explorer::physics::quantum::symmetric_double_barrier_transmission;
//!
//! // Sub-barrier Fabry-Pérot resonant peak on DoubleBarrier (E0 ≈ 10.76 < V0 = 20.0)
//! let t_res = symmetric_double_barrier_transmission(4.6385, 20.0, 1.0, 1.0, 1.0);
//! assert!(t_res > 0.99);
//! ```

// [cite:quantum_mechanics]

#[path = "scattering_quadrature.rs"]
mod quadrature;

use math_commons::ast::CompiledExpr;
#[cfg(test)]
use quadrature::INV_SQRT_PI;

const TURNING_POINT_EPS: f64 = 1.0e-14;
const MAX_EVANESCENT_ARG: f64 = 300.0;
const MAX_MATRIX_ENTRY: f64 = 1.0e140;
const RESCALE_HI: f64 = 16.0;
const RESCALE_LO: f64 = 0.0625;

/// Real unimodular $2 \times 2$ state transfer matrix $M \in \mathrm{SL}(2, \mathbb{R})$
/// propagating $[\psi(x), \psi'(x)]^\top$ across 1D potential segments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransferMatrix2x2 {
    /// Upper-left entry $\partial \psi(x + \Delta x) / \partial \psi(x)$.
    pub m00: f64,
    /// Upper-right entry $\partial \psi(x + \Delta x) / \partial \psi'(x)$.
    pub m01: f64,
    /// Lower-left entry $\partial \psi'(x + \Delta x) / \partial \psi(x)$.
    pub m10: f64,
    /// Lower-right entry $\partial \psi'(x + \Delta x) / \partial \psi'(x)$.
    pub m11: f64,
}

impl Default for TransferMatrix2x2 {
    #[verified_engine::verified]
    fn default() -> Self {
        Self::identity()
    }
}

impl TransferMatrix2x2 {
    /// Returns the $2 \times 2$ identity transfer matrix.
    #[must_use]
    #[verified_engine::verified]
    pub const fn identity() -> Self {
        Self {
            m00: 1.0,
            m01: 0.0,
            m10: 0.0,
            m11: 1.0,
        }
    }

    /// Builds the unimodular propagator across a constant potential slice $(V, \Delta x)$.
    ///
    /// Returns `None` when evanescent decay exceeds numerical range (`\kappa \Delta x > 300`),
    /// signaling zero transmission.
    #[must_use]
    #[verified_engine::verified]
    pub fn constant_slice(
        energy: f64,
        potential: f64,
        dx: f64,
        mass: f64,
        h_bar: f64,
    ) -> Option<Self> {
        if !energy.is_finite()
            || !potential.is_finite()
            || !dx.is_finite()
            || !mass.is_finite()
            || !h_bar.is_finite()
            || mass <= 0.0
            || h_bar <= 0.0
        {
            return None;
        }
        let width = dx.max(0.0);
        if width == 0.0 {
            return Some(Self::identity());
        }
        let q_sq = (2.0 * mass / (h_bar * h_bar)) * (energy - potential);
        if q_sq > TURNING_POINT_EPS {
            let q = q_sq.sqrt();
            let (sin_qx, cos_qx) = (q * width).sin_cos();
            Some(Self {
                m00: cos_qx,
                m01: sin_qx / q,
                m10: -q * sin_qx,
                m11: cos_qx,
            })
        } else if q_sq >= -TURNING_POINT_EPS {
            Some(Self {
                m00: 1.0,
                m01: width,
                m10: 0.0,
                m11: 1.0,
            })
        } else {
            let kappa = (-q_sq).sqrt();
            let arg = kappa * width;
            if arg > MAX_EVANESCENT_ARG {
                return None;
            }
            let cosh_kx = arg.cosh();
            let sinh_kx = arg.sinh();
            Some(Self {
                m00: cosh_kx,
                m01: sinh_kx / kappa,
                m10: kappa * sinh_kx,
                m11: cosh_kx,
            })
        }
    }

    /// Left-multiplies `self` by `next` (`M_total = next * self`), guarding against overflow.
    #[must_use]
    #[verified_engine::verified]
    pub fn compose(self, next: Self) -> Option<Self> {
        let out = self.mul_unchecked(next);
        let max_abs = out.max_abs_entry();
        if max_abs.is_finite() && max_abs <= MAX_MATRIX_ENTRY {
            Some(out)
        } else {
            None
        }
    }

    /// Evaluates stationary transmission $T(k) \in [0, 1]$ for asymptotic free wave number $k > 0$.
    #[must_use]
    #[verified_engine::verified]
    pub fn transmission_for_wavenumber(self, k: f64) -> f64 {
        scaled_transmission(self, 0.0, k)
    }

    #[inline]
    #[verified_engine::verified]
    fn mul_unchecked(self, next: Self) -> Self {
        Self {
            m00: next.m00 * self.m00 + next.m01 * self.m10,
            m01: next.m00 * self.m01 + next.m01 * self.m11,
            m10: next.m10 * self.m00 + next.m11 * self.m10,
            m11: next.m10 * self.m01 + next.m11 * self.m11,
        }
    }

    #[inline]
    #[verified_engine::verified]
    fn max_abs_entry(self) -> f64 {
        self.m00
            .abs()
            .max(self.m01.abs())
            .max(self.m10.abs())
            .max(self.m11.abs())
    }
}

#[inline]
#[verified_engine::verified]
fn normalize_scaled(mat: TransferMatrix2x2, log_scale: f64) -> Option<(TransferMatrix2x2, f64)> {
    let max_abs = mat.max_abs_entry();
    if !max_abs.is_finite() || max_abs <= 0.0 || !log_scale.is_finite() {
        return None;
    }
    if !(RESCALE_LO..=RESCALE_HI).contains(&max_abs) {
        let inv = 1.0 / max_abs;
        let next_log = log_scale + max_abs.ln();
        if !next_log.is_finite() {
            return None;
        }
        return Some((
            TransferMatrix2x2 {
                m00: mat.m00 * inv,
                m01: mat.m01 * inv,
                m10: mat.m10 * inv,
                m11: mat.m11 * inv,
            },
            next_log,
        ));
    }
    Some((mat, log_scale))
}

#[verified_engine::verified]
fn scaled_constant_slice(
    energy: f64,
    potential: f64,
    dx: f64,
    mass: f64,
    h_bar: f64,
) -> Option<(TransferMatrix2x2, f64)> {
    if !energy.is_finite()
        || !potential.is_finite()
        || !dx.is_finite()
        || dx < 0.0
        || !mass.is_finite()
        || !h_bar.is_finite()
        || mass <= 0.0
        || h_bar <= 0.0
    {
        return None;
    }
    if dx == 0.0 {
        return Some((TransferMatrix2x2::identity(), 0.0));
    }
    let q_sq = (2.0 * mass / (h_bar * h_bar)) * (energy - potential);
    if !q_sq.is_finite() {
        return None;
    }
    if q_sq > TURNING_POINT_EPS {
        let q = q_sq.sqrt();
        let (sin_qx, cos_qx) = (q * dx).sin_cos();
        normalize_scaled(
            TransferMatrix2x2 {
                m00: cos_qx,
                m01: sin_qx / q,
                m10: -q * sin_qx,
                m11: cos_qx,
            },
            0.0,
        )
    } else if q_sq >= -TURNING_POINT_EPS {
        normalize_scaled(
            TransferMatrix2x2 {
                m00: 1.0,
                m01: dx,
                m10: 0.0,
                m11: 1.0,
            },
            0.0,
        )
    } else {
        let kappa = (-q_sq).sqrt();
        let arg = kappa * dx;
        if !arg.is_finite() {
            return None;
        }
        let e2 = (-2.0 * arg).exp();
        let cosh_s = 0.5 * (1.0 + e2);
        let sinh_s = 0.5 * (1.0 - e2);
        normalize_scaled(
            TransferMatrix2x2 {
                m00: cosh_s,
                m01: sinh_s / kappa,
                m10: kappa * sinh_s,
                m11: cosh_s,
            },
            arg,
        )
    }
}

#[inline]
#[verified_engine::verified]
fn compose_scaled(
    acc: (TransferMatrix2x2, f64),
    step: (TransferMatrix2x2, f64),
) -> Option<(TransferMatrix2x2, f64)> {
    normalize_scaled(acc.0.mul_unchecked(step.0), acc.1 + step.1)
}

#[verified_engine::verified]
fn scaled_transmission(mat: TransferMatrix2x2, log_scale: f64, k: f64) -> f64 {
    if !k.is_finite() || k <= 0.0 || !log_scale.is_finite() {
        return 0.0;
    }
    let trace_term = mat.m00 + mat.m11;
    let mismatch_term = k * mat.m01 - mat.m10 / k;
    let denom = trace_term * trace_term + mismatch_term * mismatch_term;
    if !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }
    let val = if log_scale == 0.0 {
        4.0 / denom
    } else {
        let log_t = (4.0_f64).ln() - denom.ln() - 2.0 * log_scale;
        if log_t.is_finite() { log_t.exp() } else { 0.0 }
    };
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[verified_engine::verified]
fn lookup_sparse_override(overrides: &[(u16, f64)], index: usize) -> Option<f64> {
    for &(idx, val) in overrides {
        if usize::from(idx) == index {
            return Some(val);
        }
    }
    None
}

/// Stationary plane-wave transmission $T(k)$ across a single rectangular barrier or well of height `v0` and `width`.
#[must_use]
#[verified_engine::verified]
pub fn rectangular_barrier_transmission(k: f64, v0: f64, width: f64, mass: f64, h_bar: f64) -> f64 {
    if !k.is_finite()
        || k <= 0.0
        || !v0.is_finite()
        || !width.is_finite()
        || !mass.is_finite()
        || !h_bar.is_finite()
        || mass <= 0.0
        || h_bar <= 0.0
    {
        return 0.0;
    }
    let energy = (h_bar * h_bar * k * k) / (2.0 * mass);
    let Some((mat, log_scale)) = scaled_constant_slice(energy, v0, width.max(0.0), mass, h_bar)
    else {
        return 0.0;
    };
    scaled_transmission(mat, log_scale, k)
}

/// Stationary transmission $T(k)$ across a symmetric double barrier enclosing a central zero-potential well.
#[must_use]
#[verified_engine::verified]
pub fn double_barrier_transmission(
    k: f64,
    v0: f64,
    well_width: f64,
    barrier_thickness: f64,
    mass: f64,
    h_bar: f64,
) -> f64 {
    if !k.is_finite()
        || k <= 0.0
        || !v0.is_finite()
        || !well_width.is_finite()
        || !barrier_thickness.is_finite()
        || !mass.is_finite()
        || !h_bar.is_finite()
        || mass <= 0.0
        || h_bar <= 0.0
    {
        return 0.0;
    }
    let energy = (h_bar * h_bar * k * k) / (2.0 * mass);
    let Some(wall) = scaled_constant_slice(energy, v0, barrier_thickness.max(0.0), mass, h_bar)
    else {
        return 0.0;
    };
    let Some(well) = scaled_constant_slice(energy, 0.0, well_width.max(0.0), mass, h_bar) else {
        return 0.0;
    };
    compose_scaled(wall, well)
        .and_then(|mw| compose_scaled(mw, wall))
        .map_or(0.0, |(mat, log_s)| scaled_transmission(mat, log_s, k))
}

/// Stationary transmission $T(k)$ matching `WavePotentialPreset::DoubleBarrier`
/// (`well_width = width` on `[-width/2, width/2]`, outer barriers of thickness `width / 2`).
#[must_use]
#[verified_engine::verified]
pub fn symmetric_double_barrier_transmission(
    k: f64,
    v0: f64,
    width: f64,
    mass: f64,
    h_bar: f64,
) -> f64 {
    let safe_w = if width.is_finite() {
        width.max(0.0)
    } else {
        0.0
    };
    double_barrier_transmission(k, v0, safe_w, 0.5 * safe_w, mass, h_bar)
}

/// Stationary transmission $T(k)$ across uniform-width staircase potential samples `potential_slices`.
#[must_use]
#[verified_engine::verified]
pub fn piecewise_potential_transmission(
    k: f64,
    potential_slices: &[f64],
    dx: f64,
    mass: f64,
    h_bar: f64,
) -> f64 {
    if !k.is_finite() || k <= 0.0 || !dx.is_finite() || dx < 0.0 || mass <= 0.0 || h_bar <= 0.0 {
        return 0.0;
    }
    if potential_slices.is_empty() || dx == 0.0 {
        return 1.0;
    }
    let energy = (h_bar * h_bar * k * k) / (2.0 * mass);
    let mut total = (TransferMatrix2x2::identity(), 0.0);
    for &v_raw in potential_slices {
        let Some(step) = scaled_constant_slice(energy, v_raw, dx, mass, h_bar) else {
            return 0.0;
        };
        let Some(next) = compose_scaled(total, step) else {
            return 0.0;
        };
        total = next;
    }
    scaled_transmission(total.0, total.1, k)
}

/// Zero-allocation transfer-matrix transmission across a bytecode-compiled [`CompiledExpr`] barrier `V(x)`.
///
/// `expr` is evaluated via [`CompiledExpr::eval_1d`] with `params` (e.g. `&[v0, width]`) across
/// `grid = (x_min, x_max, slice_count)` midpoint segments.
#[must_use]
#[verified_engine::verified]
pub fn compiled_barrier_transmission(
    k: f64,
    expr: &CompiledExpr,
    params: &[f64],
    grid: (f64, f64, usize),
    mass: f64,
    h_bar: f64,
) -> f64 {
    compiled_barrier_transmission_with_overrides(k, expr, params, grid, &[], mass, h_bar)
}

/// Zero-allocation transfer-matrix transmission across a [`CompiledExpr`] barrier with optional
/// sparse `(grid_index, potential)` brush overrides across `grid = (x_min, x_max, slice_count)`.
#[must_use]
#[verified_engine::verified]
pub fn compiled_barrier_transmission_with_overrides(
    k: f64,
    expr: &CompiledExpr,
    params: &[f64],
    grid: (f64, f64, usize),
    sparse_overrides: &[(u16, f64)],
    mass: f64,
    h_bar: f64,
) -> f64 {
    let (x_min, x_max, slice_count) = grid;
    if !k.is_finite()
        || k <= 0.0
        || !x_min.is_finite()
        || !x_max.is_finite()
        || x_max <= x_min
        || slice_count == 0
        || mass <= 0.0
        || h_bar <= 0.0
    {
        return 0.0;
    }
    let dx = (x_max - x_min) / (slice_count as f64);
    let energy = (h_bar * h_bar * k * k) / (2.0 * mass);
    let mut total = (TransferMatrix2x2::identity(), 0.0);
    for i in 0..slice_count {
        let x_mid = x_min + (i as f64 + 0.5) * dx;
        let v_sample = lookup_sparse_override(sparse_overrides, i)
            .unwrap_or_else(|| expr.eval_1d(x_mid, params));
        let Some(step) = scaled_constant_slice(energy, v_sample, dx, mass, h_bar) else {
            return 0.0;
        };
        let Some(next) = compose_scaled(total, step) else {
            return 0.0;
        };
        total = next;
    }
    scaled_transmission(total.0, total.1, k)
}

/// Composite Gauss-Kronrod wavepacket transmission expectation
/// $\langle T \rangle_\sigma(k_0, \sigma) = \pi^{-1/2} \int_{-\infty}^{\infty} e^{-u^2} T(\max(k_0 + u / \sigma, 0))\,du$,
/// evaluated with zero heap allocations on a stack-resident adaptive G7-K15 panel queue split at `k0`.
#[must_use]
#[verified_engine::verified]
pub fn gauss_hermite_wavepacket_transmission<F>(k0: f64, sigma: f64, stationary_t: F) -> f64
where
    F: Fn(f64) -> f64,
{
    quadrature::wavepacket_transmission_gk15(k0, sigma, stationary_t)
}

#[cfg(test)]
#[path = "scattering_tests.rs"]
mod tests;
