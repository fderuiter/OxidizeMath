//! Age-structured [`LeslieMatrix`] and stage-structured [`LefkovitchMatrix`] population projections.

use crate::error::DemographyError;
use math_memory::{OwnedByteArena, SolverWorkspace, padded_slice_bytes};

/// Dominant eigenvalue ($\lambda = e^r$) and normalized stable age/stage distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PopulationGrowthSummary {
    /// Asymptotic finite rate of increase $\lambda > 0$.
    pub lambda: f64,
    /// Intrinsic rate of natural increase $r = \ln \lambda$.
    pub intrinsic_rate: f64,
    /// Power-iteration steps executed.
    pub iterations: usize,
}

/// Returns the `OwnedByteArena` capacity in bytes required for Leslie/Lefkovitch projection and eigen-analysis.
#[verified_engine::verified]
pub fn leslie_workspace_bytes(dim: usize) -> usize {
    let n = dim.max(2);
    3 * padded_slice_bytes::<f64>(n).unwrap_or(0) + 64
}

/// Age-structured Leslie population projection matrix $\mathbf{L} \in \mathbb{R}^{n \times n}$.
///
/// Evolves an age-class population vector $\mathbf{n}_{t+1} = \mathbf{L}\mathbf{n}_t$ with
/// top-row fertilities $F_0, \dots, F_{n-1} \ge 0$ and subdiagonal survival probabilities
/// $P_0, \dots, P_{n-2} \in [0, 1]$:
/// $$n_{0, t+1} = \sum_{j=0}^{n-1} F_j n_{j, t}, \qquad n_{i+1, t+1} = P_i n_{i, t}$$
///
/// Reference: Leslie, P. H. (1945), *On the Use of Matrices in Certain Population Mathematics*,
/// *Biometrika* 33(3), 183–212, DOI: `10.1093/biomet/33.3.183`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Non-negative matrix-vector products preserve population positivity; power iteration normalizes
/// by $\ell_1$ mass every step to prevent overflow, with zero heap allocations inside `OwnedByteArena`.
///
/// # Domain of Validity
/// Requires $n \ge 2$ age classes, $F_j \ge 0$ finite, and $P_i \in [0, 1]$ finite.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::demography::{LeslieMatrix, leslie_workspace_bytes};
/// use oxidizemath::math_memory::OwnedByteArena;
///
/// let leslie = LeslieMatrix::new(&[0.0, 1.5, 0.8], &[0.8, 0.6]).unwrap();
/// let mut arena = OwnedByteArena::with_capacity(leslie_workspace_bytes(3));
/// let mut stable = [0.0_f64; 3];
/// let summary = leslie.dominant_eigen_into(&mut arena, &mut stable, 200, 1e-12).unwrap();
/// assert!(summary.lambda > 1.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LeslieMatrix {
    fertilities: Vec<f64>,
    survivals: Vec<f64>,
}

impl LeslieMatrix {
    /// Constructs a validated age-structured Leslie matrix.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn new(fertilities: &[f64], survivals: &[f64]) -> Result<Self, DemographyError> {
        let n = fertilities.len();
        if n < 2 {
            return Err(DemographyError::DimensionMismatch {
                expected: 2,
                actual: n,
            });
        }
        if survivals.len() != n - 1 {
            return Err(DemographyError::DimensionMismatch {
                expected: n - 1,
                actual: survivals.len(),
            });
        }
        for &f in fertilities {
            if !f.is_finite() || f < 0.0 {
                return Err(DemographyError::InvalidRate {
                    name: "fertility",
                    value: f,
                });
            }
        }
        for &p in survivals {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(DemographyError::InvalidRate {
                    name: "survival",
                    value: p,
                });
            }
        }
        Ok(Self {
            fertilities: fertilities.to_vec(),
            survivals: survivals.to_vec(),
        })
    }

    /// Number of age classes $n$.
    #[verified_engine::verified]
    pub fn dim(&self) -> usize {
        self.fertilities.len()
    }

    /// Applies one projection step $\mathbf{n}_{t+1} = \mathbf{L}\mathbf{n}_t$ with zero allocations.
    #[verified_engine::verified]
    pub fn step_into(&self, current: &[f64], next_out: &mut [f64]) -> Result<(), DemographyError> {
        let n = self.dim();
        if current.len() != n || next_out.len() != n {
            return Err(DemographyError::DimensionMismatch {
                expected: n,
                actual: current.len().min(next_out.len()),
            });
        }
        let mut births = 0.0;
        for (&f, &c) in self.fertilities.iter().zip(current.iter()).take(n) {
            births += f * c;
        }
        next_out[0] = births;
        for i in 0..(n - 1) {
            next_out[i + 1] = self.survivals[i] * current[i];
        }
        Ok(())
    }

    /// Projects an initial population `steps` time periods forward using `OwnedByteArena`.
    #[verified_engine::verified]
    pub fn project_steps_into(
        &self,
        initial: &[f64],
        steps: usize,
        arena: &mut OwnedByteArena,
        out: &mut [f64],
    ) -> Result<(), DemographyError> {
        let n = self.dim();
        if initial.len() != n || out.len() != n {
            return Err(DemographyError::DimensionMismatch {
                expected: n,
                actual: initial.len().min(out.len()),
            });
        }
        let mut cursor = arena.cursor();
        let buf_a = cursor.alloc_slice::<f64>(n)?;
        let buf_b = cursor.alloc_slice::<f64>(n)?;
        buf_a.copy_from_slice(initial);
        for _ in 0..steps {
            self.step_into(buf_a, buf_b)?;
            buf_a.copy_from_slice(buf_b);
        }
        out.copy_from_slice(buf_a);
        Ok(())
    }

    /// Computes dominant eigenvalue $\lambda$ and stable age distribution via power iteration over `OwnedByteArena`.
    #[verified_engine::verified]
    pub fn dominant_eigen_into(
        &self,
        arena: &mut OwnedByteArena,
        stable_dist_out: &mut [f64],
        max_iterations: usize,
        tolerance: f64,
    ) -> Result<PopulationGrowthSummary, DemographyError> {
        let n = self.dim();
        if stable_dist_out.len() != n {
            return Err(DemographyError::DimensionMismatch {
                expected: n,
                actual: stable_dist_out.len(),
            });
        }
        let mut cursor = arena.cursor();
        let cur = cursor.alloc_slice::<f64>(n)?;
        let nxt = cursor.alloc_slice::<f64>(n)?;
        let init = 1.0 / (n as f64);
        cur.fill(init);

        let mut lambda = 1.0;
        let mut iterations = 0usize;
        for iter in 0..max_iterations.max(1) {
            iterations = iter + 1;
            self.step_into(cur, nxt)?;
            let sum: f64 = nxt.iter().sum();
            if !sum.is_finite() || sum <= 1e-30 {
                return Err(DemographyError::NonPositiveReproduction { r0: 0.0 });
            }
            let mut max_diff = 0.0_f64;
            for i in 0..n {
                let norm = nxt[i] / sum;
                max_diff = max_diff.max((norm - cur[i]).abs());
                cur[i] = norm;
            }
            let lam_diff = (sum - lambda).abs();
            lambda = sum;
            if max_diff <= tolerance && lam_diff <= tolerance {
                break;
            }
        }
        stable_dist_out.copy_from_slice(cur);
        Ok(PopulationGrowthSummary {
            lambda,
            intrinsic_rate: lambda.ln(),
            iterations,
        })
    }
}

/// Stage-structured Lefkovitch population projection matrix with stasis, growth, and fertility.
///
/// Generalizes [`LeslieMatrix`] by allowing diagonal stasis probabilities $P_i$ (remaining in stage $i$)
/// alongside subdiagonal progression probabilities $G_i$ (advancing from stage $i$ to $i + 1$) with $P_i + G_i \le 1$:
/// $$n_{0, t+1} = P_0 n_{0, t} + \sum_{j=1}^{n-1} F_j n_{j, t}, \qquad n_{i, t+1} = G_{i-1} n_{i-1, t} + P_i n_{i, t}$$
///
/// Reference: Lefkovitch, L. P. (1965), *The Study of Population Growth in Organisms Grouped by
/// Stages*, *Biometrics* 21(1), 1–18, DOI: `10.2307/2528348`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Enforces $P_i \ge 0, G_i \ge 0, P_i + G_i \le 1$ so stage survival never exceeds unity,
/// with zero heap allocations inside `OwnedByteArena`.
///
/// # Domain of Validity
/// Requires $n \ge 2$ stages, non-negative fertilities, and valid stage stasis/growth probabilities.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::demography::{LefkovitchMatrix, leslie_workspace_bytes};
/// use oxidizemath::math_memory::OwnedByteArena;
///
/// let mat = LefkovitchMatrix::new(&[0.0, 0.5, 2.0], &[0.3, 0.4, 0.7], &[0.5, 0.4]).unwrap();
/// let mut arena = OwnedByteArena::with_capacity(leslie_workspace_bytes(3));
/// let mut out = [0.0_f64; 3];
/// mat.project_steps_into(&[100.0, 50.0, 20.0], 5, &mut arena, &mut out).unwrap();
/// assert!(out.iter().all(|&x| x.is_finite() && x >= 0.0));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct LefkovitchMatrix {
    fertilities: Vec<f64>,
    stasis: Vec<f64>,
    growth: Vec<f64>,
}

impl LefkovitchMatrix {
    /// Constructs a validated stage-structured Lefkovitch matrix.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn new(
        fertilities: &[f64],
        stasis: &[f64],
        growth: &[f64],
    ) -> Result<Self, DemographyError> {
        let n = fertilities.len();
        if n < 2 {
            return Err(DemographyError::DimensionMismatch {
                expected: 2,
                actual: n,
            });
        }
        if stasis.len() != n {
            return Err(DemographyError::DimensionMismatch {
                expected: n,
                actual: stasis.len(),
            });
        }
        if growth.len() != n - 1 {
            return Err(DemographyError::DimensionMismatch {
                expected: n - 1,
                actual: growth.len(),
            });
        }
        for &f in fertilities {
            if !f.is_finite() || f < 0.0 {
                return Err(DemographyError::InvalidRate {
                    name: "fertility",
                    value: f,
                });
            }
        }
        for i in 0..n {
            let p = stasis[i];
            let g = if i + 1 < n { growth[i] } else { 0.0 };
            if !p.is_finite() || p < 0.0 || !g.is_finite() || g < 0.0 || p + g > 1.0 + 1e-12 {
                return Err(DemographyError::InvalidRate {
                    name: "stasis_plus_growth",
                    value: p + g,
                });
            }
        }
        Ok(Self {
            fertilities: fertilities.to_vec(),
            stasis: stasis.to_vec(),
            growth: growth.to_vec(),
        })
    }

    /// Number of life-history stages $n$.
    #[verified_engine::verified]
    pub fn dim(&self) -> usize {
        self.fertilities.len()
    }

    /// Applies one stage-structured projection step with zero heap allocations.
    #[verified_engine::verified]
    pub fn step_into(&self, current: &[f64], next_out: &mut [f64]) -> Result<(), DemographyError> {
        let n = self.dim();
        if current.len() != n || next_out.len() != n {
            return Err(DemographyError::DimensionMismatch {
                expected: n,
                actual: current.len().min(next_out.len()),
            });
        }
        let mut stage0 = self.stasis[0] * current[0];
        for (&f, &c) in self.fertilities.iter().zip(current.iter()).take(n) {
            stage0 += f * c;
        }
        next_out[0] = stage0;
        for i in 1..n {
            next_out[i] = self.growth[i - 1] * current[i - 1] + self.stasis[i] * current[i];
        }
        Ok(())
    }

    /// Projects stage abundances `steps` periods forward using `OwnedByteArena`.
    #[verified_engine::verified]
    pub fn project_steps_into(
        &self,
        initial: &[f64],
        steps: usize,
        arena: &mut OwnedByteArena,
        out: &mut [f64],
    ) -> Result<(), DemographyError> {
        let n = self.dim();
        if initial.len() != n || out.len() != n {
            return Err(DemographyError::DimensionMismatch {
                expected: n,
                actual: initial.len().min(out.len()),
            });
        }
        let mut cursor = arena.cursor();
        let buf_a = cursor.alloc_slice::<f64>(n)?;
        let buf_b = cursor.alloc_slice::<f64>(n)?;
        buf_a.copy_from_slice(initial);
        for _ in 0..steps {
            self.step_into(buf_a, buf_b)?;
            buf_a.copy_from_slice(buf_b);
        }
        out.copy_from_slice(buf_a);
        Ok(())
    }
}
