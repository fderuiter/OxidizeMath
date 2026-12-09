//! Canonical non-graph bus payloads: [`SharedPointCloud3D`], [`ScalarField2DPayload`],
//! [`EpidemicTraceSignal`], and degree-moment helpers.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::payloads::{MAX_DATAFLOW_FIELD_DIM, SESSION_MAX_BUS_NODES};
use serde::{Deserialize, Serialize};

/// Canonical immutable 3D point-cloud frame shared across chaotic attractors, TDA, and surface views.
#[derive(Debug, Clone, PartialEq)]
pub struct SharedPointCloud3D {
    /// Monotonically increasing revision assigned when published (`>= 1`).
    pub revision: u64,
    /// Finite 3D landmark coordinates `[x, y, z]`.
    pub points: Vec<[f64; 3]>,
    /// Lorenz / flow parameter $\sigma$.
    pub sigma: f64,
    /// Lorenz / flow parameter $\rho$.
    pub rho: f64,
    /// Lorenz / flow parameter $\beta$.
    pub beta: f64,
    /// Integration time step $\Delta t$.
    pub dt: f64,
}

impl SharedPointCloud3D {
    /// Builds a sanitized 3D point cloud capped at `max_points` with finite parameters.
    #[allow(dead_code)]
    #[must_use]
    pub fn sanitized(
        revision: u64,
        points: Vec<[f64; 3]>,
        max_points: usize,
        sigma: f64,
        rho: f64,
        beta: f64,
        dt: f64,
    ) -> Self {
        let clean_points: Vec<[f64; 3]> = points
            .into_iter()
            .filter(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            .take(max_points)
            .collect();
        Self {
            revision: revision.max(1),
            points: clean_points,
            sigma: if sigma.is_finite() { sigma } else { 10.0 },
            rho: if rho.is_finite() { rho } else { 28.0 },
            beta: if beta.is_finite() { beta } else { 8.0 / 3.0 },
            dt: if dt.is_finite() && dt > 0.0 { dt } else { 0.01 },
        }
    }
}

/// Sanitized 2D scalar field payload published by `MorphogenesisTool`.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalarField2DPayload {
    /// Monotonic or state revision token from upstream producer.
    pub revision: u64,
    /// Downsampled grid width (`1..=MAX_DATAFLOW_FIELD_DIM`).
    pub width: usize,
    /// Downsampled grid height (`1..=MAX_DATAFLOW_FIELD_DIM`).
    pub height: usize,
    /// Row-major finite scalar field values (`width * height`).
    pub values: Vec<f64>,
    /// Spatial `u` (`x`) domain bounds `[min, max]`.
    pub u_bounds: [f64; 2],
    /// Spatial `v` (`y`) domain bounds `[min, max]`.
    pub v_bounds: [f64; 2],
}

impl ScalarField2DPayload {
    /// Downsamples a row-major `src_width * src_height` grid to `<= MAX_DATAFLOW_FIELD_DIM`.
    #[allow(dead_code)]
    pub fn from_grid_downsampled(
        revision: u64,
        src_width: usize,
        src_height: usize,
        src_values: &[f64],
        u_bounds: [f64; 2],
        v_bounds: [f64; 2],
    ) -> Option<Self> {
        if src_width == 0
            || src_height == 0
            || src_values.len() < src_width.saturating_mul(src_height)
        {
            return None;
        }
        let dst_w = src_width.min(MAX_DATAFLOW_FIELD_DIM);
        let dst_h = src_height.min(MAX_DATAFLOW_FIELD_DIM);
        let mut values = Vec::with_capacity(dst_w * dst_h);
        for dy in 0..dst_h {
            let sy = (dy * src_height / dst_h).min(src_height - 1);
            for dx in 0..dst_w {
                let sx = (dx * src_width / dst_w).min(src_width - 1);
                let raw = src_values
                    [math_commons::math_kernel::types::flatten_2d_index(sx, sy, src_width)];
                values.push(if raw.is_finite() { raw } else { 0.0 });
            }
        }
        Some(Self {
            revision: revision.max(1),
            width: dst_w,
            height: dst_h,
            values,
            u_bounds,
            v_bounds,
        })
    }
}

/// Immutable empirical compartment trace streamed from `NetworkPropagationTool` to `SirTool`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpidemicTraceSignal {
    /// Monotonically increasing trace revision (`>= 1`).
    pub revision: u64,
    /// Network population size `N` used to normalize or rescale compartments.
    pub population: usize,
    /// Per-contact transmission probability `beta`.
    pub beta: f64,
    /// Per-step recovery probability `gamma`.
    pub gamma: f64,
    /// Analytical heterogeneous basic reproduction number $R_0^{\text{het}}$.
    pub heterogeneous_r0: f64,
    /// Empirical `[step, S(step)]` counts.
    pub susceptible: Vec<[f64; 2]>,
    /// Empirical `[step, I(step)]` counts.
    pub infected: Vec<[f64; 2]>,
    /// Empirical `[step, R(step)]` counts.
    pub recovered: Vec<[f64; 2]>,
}

impl EpidemicTraceSignal {
    /// Validates sample counts and numeric finiteness for session or URL deserialization.
    pub fn validate(&self, max_points: usize) -> Result<(), String> {
        if self.population == 0 || self.population > SESSION_MAX_BUS_NODES {
            return Err("EpidemicTraceSignal has invalid population bound".into());
        }
        if !self.beta.is_finite()
            || !self.gamma.is_finite()
            || !self.heterogeneous_r0.is_finite()
            || self.beta < 0.0
            || self.gamma < 0.0
        {
            return Err("EpidemicTraceSignal has non-finite or negative rate parameters".into());
        }
        for series in [&self.susceptible, &self.infected, &self.recovered] {
            if series.len() > max_points {
                return Err(format!(
                    "EpidemicTraceSignal series length ({}) exceeds limit ({max_points})",
                    series.len()
                ));
            }
            if series
                .iter()
                .any(|p| !p[0].is_finite() || !p[1].is_finite())
            {
                return Err("EpidemicTraceSignal contains non-finite sample point".into());
            }
        }
        Ok(())
    }
}

/// Computes exact population degree mean $\langle k \rangle$ and variance $\operatorname{Var}(k)$
/// for an undirected adjacency list.
#[allow(dead_code)]
#[must_use]
pub fn adjacency_degree_moments(adjacency: &[Vec<usize>]) -> (f64, f64) {
    if adjacency.is_empty() {
        return (0.0, 0.0);
    }
    let n = adjacency.len() as f64;
    let mut sum_k = 0.0_f64;
    let mut sum_k_sq = 0.0_f64;
    for neighbors in adjacency {
        let k = neighbors.len() as f64;
        sum_k += k;
        sum_k_sq += k * k;
    }
    let mean_k = sum_k / n;
    let var_k = (sum_k_sq / n - mean_k * mean_k).max(0.0);
    (mean_k, var_k)
}
