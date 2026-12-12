//! Zero-allocation Genz (1992) separation-of-variables quasi-Monte Carlo integration
//! for multivariate Gaussian copulas, delegating low-discrepancy radical-inverse draws
//! to [`pure_math::pure_math::statistics::qmc`].

use super::core::{CorrelationMatrix, Probability};
use super::transforms::{fast_norm_cdf, fast_norm_inv};
use crate::error::CopulaError;
use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};
use oxidize_core::rng::OxidizeRng;
use pure_math::pure_math::statistics::qmc::{HaltonView, MAX_HALTON_DIM};
use rand::RngCore;

/// Maximum copula dimension handled purely on the stack with zero heap allocations.
pub const MAX_INLINE_COPULA_LEGS: usize = 12;

/// Default number of antithetic Halton QMC pairs (`2,048` total integrand evaluations).
pub const DEFAULT_COPULA_QMC_PAIRS: usize = 1_024;

const PROB_CLAMP_EPS: f64 = 1e-15;

/// Preallocated workspace for arbitrary-dimension (`d > 12`) zero-allocation Gaussian copula QMC.
#[derive(Debug, Clone)]
pub struct CopulaQmcWorkspace {
    capacity: usize,
    arena: OwnedByteArena,
    z_scores: ArenaRegion<f64>,
    y_state: ArenaRegion<f64>,
    shifts: ArenaRegion<f64>,
}

impl CopulaQmcWorkspace {
    /// Fallibly preallocates scratch buffers in a single [`OwnedByteArena`] for up to `max_legs` dimensions.
    #[verified_engine::verified(alloc_ok = "workspace_init")]
    pub fn try_with_capacity(max_legs: usize) -> Result<Self, math_memory::ArenaError> {
        let cap = max_legs.max(1);
        let mut layout = ArenaLayout::new();
        let z_scores = layout.reserve::<f64>(cap)?;
        let y_state = layout.reserve::<f64>(cap)?;
        let shifts = layout.reserve::<f64>(cap)?;
        Ok(Self {
            capacity: cap,
            arena: OwnedByteArena::try_from_layout(&layout)?,
            z_scores,
            y_state,
            shifts,
        })
    }

    /// Preallocates scratch buffers in a single [`OwnedByteArena`] for up to `max_legs` dimensions.
    #[verified_engine::verified]
    pub fn with_capacity(max_legs: usize) -> Self {
        Self::try_with_capacity(max_legs).expect("CopulaQmcWorkspace::with_capacity failed")
    }

    /// Ensures the workspace can hold at least `dim` legs (allocates only if growing).
    #[verified_engine::verified]
    pub fn ensure_capacity(&mut self, dim: usize) {
        if self.capacity < dim {
            *self = Self::with_capacity(dim);
        }
    }
}

#[inline]
fn richtmyer_tail_coord(sample_idx: usize, dim_idx: usize, shift: f64) -> f64 {
    let alpha = ((dim_idx as f64 + 1.0) * 0.618_033_988_749_894_9).fract();
    let unit = ((sample_idx as f64) * alpha).fract();
    math_rng::torus_shift_open(unit, shift)
}

fn prepare_scramble_and_shifts(shifts: &mut [f64], seed: u64) -> u64 {
    let mut rng = OxidizeRng::new(seed);
    let scramble_seed = rng.next_u64();
    math_rng::fill_cranley_patterson_shifts(shifts, &mut rng);
    scramble_seed
}

#[inline]
fn conditional_leg_cdf(
    chol_l: &engine_linalg::nalgebra::DMatrix<f64>,
    row: usize,
    z_i: f64,
    y: &[f64],
) -> f64 {
    let mut dot = 0.0;
    for (j, &yj) in y.iter().enumerate().take(row) {
        dot += chol_l[(row, j)] * yj;
    }
    let diag = chol_l[(row, row)];
    if diag > 0.0 {
        fast_norm_cdf((z_i - dot) / diag)
    } else if dot <= z_i {
        1.0
    } else {
        0.0
    }
}

struct GenzContext<'a> {
    chol_l: &'a engine_linalg::nalgebra::DMatrix<f64>,
    z_scores: &'a [f64],
    tail_shifts: &'a [f64],
    e0: f64,
}

fn eval_single_genz_point(
    ctx: &GenzContext<'_>,
    halton_pt: &[f64],
    y_state: &mut [f64],
    sample_idx: usize,
    antithetic: bool,
) -> f64 {
    let dim = ctx.z_scores.len();
    let mut prod = ctx.e0;
    for i in 0..(dim - 1) {
        let mut u_q = if let Some(&u_h) = halton_pt.get(i) {
            u_h
        } else {
            richtmyer_tail_coord(sample_idx, i, ctx.tail_shifts[i - halton_pt.len()])
        };
        if antithetic {
            u_q = 1.0 - u_q;
        }
        let ei = if i == 0 {
            ctx.e0
        } else {
            let val = conditional_leg_cdf(ctx.chol_l, i, ctx.z_scores[i], y_state);
            prod *= val;
            val
        };
        if prod <= 0.0 {
            return 0.0;
        }
        if ctx.chol_l[(i, i)] > 0.0 {
            let p = (u_q * ei).clamp(PROB_CLAMP_EPS, 1.0 - PROB_CLAMP_EPS);
            y_state[i] = fast_norm_inv(p);
        } else {
            y_state[i] = 0.0;
        }
    }
    let last = dim - 1;
    prod * conditional_leg_cdf(ctx.chol_l, last, ctx.z_scores[last], y_state)
}

fn fill_z_scores(u: &[Probability], z_scores: &mut [f64]) {
    for (dst, &ui) in z_scores.iter_mut().zip(u.iter()) {
        *dst = if ui.value() >= 1.0 - PROB_CLAMP_EPS {
            8.5
        } else {
            fast_norm_inv(ui.value())
        };
    }
}

fn integrate_genz_slices(
    corr: &CorrelationMatrix,
    u: &[Probability],
    seed: u64,
    n_pairs: usize,
    z_scores: &mut [f64],
    y_state: &mut [f64],
    shifts: &mut [f64],
) -> Result<Probability, CopulaError> {
    let dim = u.len();
    if dim == 0 || u.iter().any(|p| p.value() <= 0.0) {
        return Probability::new(0.0);
    }
    if u.iter().all(|p| p.value() >= 1.0) {
        return Probability::new(1.0);
    }
    if dim == 1 {
        return Ok(u[0]);
    }

    fill_z_scores(u, z_scores);
    let qmc_dim = dim - 1;
    let halton_dim = qmc_dim.min(MAX_HALTON_DIM);
    let pairs = n_pairs.max(1);
    let scramble_seed = prepare_scramble_and_shifts(&mut shifts[..qmc_dim], seed);
    let (halton_shifts, tail_shifts) = shifts[..qmc_dim].split_at_mut(halton_dim);
    let chol_l = corr.cholesky_factor();
    let ctx = GenzContext {
        chol_l,
        z_scores,
        tail_shifts,
        e0: conditional_leg_cdf(chol_l, 0, z_scores[0], &[]),
    };

    let mut halton = HaltonView::from_parts(halton_dim, 1, halton_shifts)
        .expect("validated Halton copula dimension")
        .with_scramble_seed(Some(scramble_seed));
    let mut halton_pt = [0.0_f64; MAX_HALTON_DIM];
    let mut total = 0.0;
    for m in 1..=pairs {
        halton
            .next_point(&mut halton_pt[..halton_dim])
            .expect("validated Halton point slice");
        let h_slice = &halton_pt[..halton_dim];
        total += eval_single_genz_point(&ctx, h_slice, y_state, m, false);
        total += eval_single_genz_point(&ctx, h_slice, y_state, m, true);
    }
    let prob = (total / (2.0 * pairs as f64)).clamp(0.0, 1.0);
    Probability::new(prob)
}

/// Evaluates the multivariate Gaussian copula CDF using stack buffers for `d <= 12`
/// (zero heap allocations) and deterministic Cranley-Patterson Halton QMC.
pub(crate) fn multivariate_cdf_qmc(
    corr: &CorrelationMatrix,
    u: &[Probability],
    seed: u64,
    n_pairs: usize,
) -> Result<Probability, CopulaError> {
    let dim = u.len();
    if dim <= MAX_INLINE_COPULA_LEGS {
        let mut z_buf = [0.0_f64; MAX_INLINE_COPULA_LEGS];
        let mut y_buf = [0.0_f64; MAX_INLINE_COPULA_LEGS];
        let mut shift_buf = [0.0_f64; MAX_INLINE_COPULA_LEGS];
        integrate_genz_slices(
            corr,
            u,
            seed,
            n_pairs,
            &mut z_buf[..dim],
            &mut y_buf[..dim],
            &mut shift_buf[..dim],
        )
    } else {
        let mut ws = CopulaQmcWorkspace::with_capacity(dim);
        multivariate_cdf_with_workspace(corr, u, seed, n_pairs, &mut ws)
    }
}

/// Evaluates the multivariate Gaussian copula CDF using a caller-supplied preallocated workspace.
pub(crate) fn multivariate_cdf_with_workspace(
    corr: &CorrelationMatrix,
    u: &[Probability],
    seed: u64,
    n_pairs: usize,
    workspace: &mut CopulaQmcWorkspace,
) -> Result<Probability, CopulaError> {
    let dim = u.len();
    if workspace.capacity < dim {
        return Err(CopulaError::Math(
            math_commons::error::MathError::DimensionMismatch {
                expected: math_commons::math_kernel::types::Dimension(dim),
                actual: math_commons::math_kernel::types::Dimension(workspace.capacity),
            },
        ));
    }
    let z_reg = workspace.z_scores;
    let y_reg = workspace.y_state;
    let s_reg = workspace.shifts;
    let mut cur = workspace.arena.raw_cursor();
    let z_scores = cur.region_mut(z_reg);
    let y_state = cur.region_mut(y_reg);
    let shifts = cur.region_mut(s_reg);
    integrate_genz_slices(
        corr,
        u,
        seed,
        n_pairs,
        &mut z_scores[..dim],
        &mut y_state[..dim],
        &mut shifts[..dim],
    )
}

// [cite:clinical_trials_statistics]
