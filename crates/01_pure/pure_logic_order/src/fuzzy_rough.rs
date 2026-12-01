// [cite:pure_logic_order]
//! Triangular-norm (`TNorm`) fuzzy sets and Pawlak rough set lower/upper approximations.

use crate::error::{LogicOrderError, LogicResult};

/// Canonical continuous triangular norms ($T$-norms) on $[0, 1]$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TNorm {
    /// Gödel minimum $T_M(a, b) = \min(a, b)$, dual $S_M(a, b) = \max(a, b)$.
    Godel,
    /// Algebraic product $T_P(a, b) = a \cdot b$, dual $S_P(a, b) = a + b - a b$.
    Product,
    /// Łukasiewicz $T_L(a, b) = \max(0, a + b - 1)$, dual $S_L(a, b) = \min(1, a + b)$.
    Lukasiewicz,
}

impl TNorm {
    /// Evaluates the $t$-norm conjunction $T(a, b) \in [0, 1]$.
    #[must_use]
    pub fn conj(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Godel => a.min(b),
            Self::Product => (a * b).clamp(0.0, 1.0),
            Self::Lukasiewicz => (a + b - 1.0).clamp(0.0, 1.0),
        }
    }

    /// Evaluates the dual De Morgan $t$-conorm ($s$-norm) disjunction $S(a, b) = 1 - T(1 - a, 1 - b)$.
    #[must_use]
    pub fn disj(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Godel => a.max(b),
            Self::Product => (a + b - a * b).clamp(0.0, 1.0),
            Self::Lukasiewicz => (a + b).clamp(0.0, 1.0),
        }
    }

    /// Evaluates the residuated implication $a \Rightarrow_T b = \sup \{z \in \[0,1\] : T(a, z) \le b\}$.
    #[must_use]
    pub fn residuum(self, a: f64, b: f64) -> f64 {
        if a <= b {
            return 1.0;
        }
        match self {
            Self::Godel => b,
            Self::Product => (b / a).clamp(0.0, 1.0),
            Self::Lukasiewicz => (1.0 - a + b).clamp(0.0, 1.0),
        }
    }
}

/// Validated finite-universe fuzzy set $\mu_A: \{0, \dots, n-1\} \to [0, 1]$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FuzzySet<'a> {
    grades: &'a [f64],
}

impl<'a> FuzzySet<'a> {
    /// Validates that every membership grade in `grades` is finite and lies in `[0.0, 1.0]`.
    pub fn new(grades: &'a [f64]) -> LogicResult<Self> {
        for (idx, &mu) in grades.iter().enumerate() {
            if !mu.is_finite() || !(0.0..=1.0).contains(&mu) {
                return Err(LogicOrderError::InvalidMembership { index: idx });
            }
        }
        Ok(Self { grades })
    }

    /// Universe cardinality $n$.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.grades.len()
    }

    /// Returns `true` when the universe is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.grades.is_empty()
    }

    /// Membership grade slice $\mu_A$.
    #[must_use]
    pub const fn grades(&self) -> &'a [f64] {
        self.grades
    }

    /// Scalar cardinality $\sum_{i=0}^{n-1} \mu_A(i)$.
    #[must_use]
    pub fn sigma_count(&self) -> f64 {
        self.grades.iter().copied().sum()
    }

    /// Writes standard Zadeh complement $\mu_{\overline{A}}(i) = 1 - \mu_A(i)$ into `out`.
    pub fn complement_into(&self, out: &mut [f64]) -> LogicResult<()> {
        if out.len() != self.grades.len() {
            return Err(LogicOrderError::DimensionMismatch {
                expected: self.grades.len(),
                actual: out.len(),
            });
        }
        for (dst, &mu) in out.iter_mut().zip(self.grades.iter()) {
            *dst = 1.0 - mu;
        }
        Ok(())
    }

    /// Writes $t$-norm intersection $\mu_{A \cap_T B}(i) = T(\mu_A(i), \mu_B(i))$ into `out`.
    pub fn intersect_into(
        &self,
        other: &FuzzySet<'_>,
        norm: TNorm,
        out: &mut [f64],
    ) -> LogicResult<()> {
        let n = self.grades.len();
        if other.len() != n || out.len() != n {
            return Err(LogicOrderError::DimensionMismatch {
                expected: n,
                actual: if other.len() != n {
                    other.len()
                } else {
                    out.len()
                },
            });
        }
        for (dst, (&ga, &gb)) in out
            .iter_mut()
            .zip(self.grades.iter().zip(other.grades.iter()))
        {
            *dst = norm.conj(ga, gb);
        }
        Ok(())
    }

    /// Writes $t$-conorm union $\mu_{A \cup_S B}(i) = S(\mu_A(i), \mu_B(i))$ into `out`.
    pub fn union_into(
        &self,
        other: &FuzzySet<'_>,
        norm: TNorm,
        out: &mut [f64],
    ) -> LogicResult<()> {
        let n = self.grades.len();
        if other.len() != n || out.len() != n {
            return Err(LogicOrderError::DimensionMismatch {
                expected: n,
                actual: if other.len() != n {
                    other.len()
                } else {
                    out.len()
                },
            });
        }
        for (dst, (&ga, &gb)) in out
            .iter_mut()
            .zip(self.grades.iter().zip(other.grades.iter()))
        {
            *dst = norm.disj(ga, gb);
        }
        Ok(())
    }

    /// Writes the crisp $\alpha$-cut $\{i : \mu_A(i) \ge \alpha\}$ indicator into `out`.
    pub fn alpha_cut_into(&self, alpha: f64, out: &mut [bool]) -> LogicResult<()> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(LogicOrderError::InvalidMembership { index: 0 });
        }
        if out.len() != self.grades.len() {
            return Err(LogicOrderError::DimensionMismatch {
                expected: self.grades.len(),
                actual: out.len(),
            });
        }
        for (dst, &mu) in out.iter_mut().zip(self.grades.iter()) {
            *dst = mu >= alpha;
        }
        Ok(())
    }
}

/// Evaluates max-$T$ composition $(R \circ_T S)(i, k) = \max_j T(R_{i,j}, S_{j,k})$ for row-major
/// fuzzy relations $R \in \[0,1\]^{m \times p}$ and $S \in \[0,1\]^{p \times q}$.
pub fn fuzzy_compose_max_tnorm(
    r: &[f64],
    m: usize,
    p: usize,
    s: &[f64],
    q: usize,
    norm: TNorm,
    out: &mut [f64],
) -> LogicResult<()> {
    if r.len() != m * p || s.len() != p * q || out.len() != m * q {
        return Err(LogicOrderError::DimensionMismatch {
            expected: m * q,
            actual: out.len(),
        });
    }
    for i in 0..m {
        for k in 0..q {
            let mut acc = 0.0_f64;
            for j in 0..p {
                let val = norm.conj(r[crate::mat_idx(i, j, p)], s[crate::mat_idx(j, k, q)]);
                if val > acc {
                    acc = val;
                }
            }
            out[crate::mat_idx(i, k, q)] = acc;
        }
    }
    Ok(())
}

/// Summary statistics of a Pawlak rough set approximation $(U, R)$.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RoughStats {
    /// Cardinality $|\underline{R}(X)|$ of the lower approximation.
    pub lower_count: usize,
    /// Cardinality $|\overline{R}(X)|$ of the upper approximation.
    pub upper_count: usize,
    /// Cardinality $|\mathrm{BN}_R(X)| = |\overline{R}(X) \setminus \underline{R}(X)|$.
    pub boundary_count: usize,
    /// Pawlak accuracy measure $\alpha_R(X) = |\underline{R}(X)| / |\overline{R}(X)|$ (`1.0` when both are `0`).
    pub accuracy: f64,
}

/// Computes Pawlak rough set lower ($\underline{R}(X)$), upper ($\overline{R}(X)$), and boundary
/// ($\mathrm{BN}_R(X)$) indicator slices from universe equivalence class labels `class_of`.
pub fn pawlak_rough_approximations(
    class_of: &[usize],
    target: &[bool],
    lower_out: &mut [bool],
    upper_out: &mut [bool],
    boundary_out: &mut [bool],
) -> LogicResult<RoughStats> {
    let n = class_of.len();
    if target.len() != n || lower_out.len() != n || upper_out.len() != n || boundary_out.len() != n
    {
        return Err(LogicOrderError::DimensionMismatch {
            expected: n,
            actual: target.len(),
        });
    }
    let mut lower_count = 0usize;
    let mut upper_count = 0usize;
    let mut boundary_count = 0usize;
    for x in 0..n {
        let cx = class_of[x];
        let mut all_in = true;
        let mut any_in = false;
        for y in 0..n {
            if class_of[y] == cx {
                all_in &= target[y];
                any_in |= target[y];
            }
        }
        lower_out[x] = all_in;
        upper_out[x] = any_in;
        boundary_out[x] = any_in && !all_in;
        if all_in {
            lower_count += 1;
        }
        if any_in {
            upper_count += 1;
        }
        if boundary_out[x] {
            boundary_count += 1;
        }
    }
    let accuracy = if upper_count == 0 {
        1.0
    } else {
        (lower_count as f64) / (upper_count as f64)
    };
    Ok(RoughStats {
        lower_count,
        upper_count,
        boundary_count,
        accuracy,
    })
}
