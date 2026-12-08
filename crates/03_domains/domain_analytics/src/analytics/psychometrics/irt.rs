//! Dichotomous `1PL`, `2PL`, `3PL` IRT items and Samejima Graded Response Model (`GRM`).

use crate::error::PsychometricsError;

/// Dichotomous Item Response Theory (`1PL`, `2PL`, `3PL`) item model.
///
/// The three-parameter logistic item characteristic curve is
/// $$P_j(\theta) = c_j + \frac{1 - c_j}{1 + \exp\bigl(-a_j(\theta - b_j)\bigr)}$$
/// with Fisher item information
/// $$I_j(\theta) = a_j^2 \frac{(P_j(\theta) - c_j)^2}{(1 - c_j)^2} \frac{1 - P_j(\theta)}{P_j(\theta)}$$
///
/// Reference: Birnbaum, A. (1968), *Some Latent Trait Models and Their Use in Inferring an
/// Examinee's Ability*; Lord, F. M. (1980), *Applications of Item Response Theory to Practical
/// Testing Problems*, DOI: `10.4324/9780203056615`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Evaluates the logistic kernel via clamped exponents to prevent overflow while keeping
/// $P_j(\theta) \in [c_j, 1]$ and $I_j(\theta) \ge 0$ finite for all real $\theta$.
///
/// # Domain of Validity
/// Requires discrimination $a_j > 0$, finite difficulty $b_j$, and guessing asymptote $c_j \in [0, 1)$.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::psychometrics::IrtItem;
///
/// let item = IrtItem::three_pl(1.6, 0.2, 0.25).unwrap();
/// assert!((item.probability(0.2) - 0.625).abs() < 1e-12);
/// assert!(item.fisher_information(0.2) > 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrtItem {
    /// Item discrimination $a_j > 0$.
    pub discrimination: f64,
    /// Item difficulty $b_j \in \mathbb{R}$.
    pub difficulty: f64,
    /// Pseudo-guessing lower asymptote $c_j \in [0, 1)$.
    pub guessing: f64,
}

impl IrtItem {
    /// Constructs a Rasch / `1PL` item with $a = 1, c = 0$.
    #[verified_engine::verified]
    pub fn one_pl(difficulty: f64) -> Result<Self, PsychometricsError> {
        Self::three_pl(1.0, difficulty, 0.0)
    }

    /// Constructs a `2PL` item with $c = 0$.
    #[verified_engine::verified]
    pub fn two_pl(discrimination: f64, difficulty: f64) -> Result<Self, PsychometricsError> {
        Self::three_pl(discrimination, difficulty, 0.0)
    }

    /// Constructs a validated `3PL` item with discrimination $a > 0$, difficulty $b$, and guessing $c \in [0, 1)$.
    #[verified_engine::verified]
    pub fn three_pl(
        discrimination: f64,
        difficulty: f64,
        guessing: f64,
    ) -> Result<Self, PsychometricsError> {
        if !discrimination.is_finite() || discrimination <= 0.0 {
            return Err(PsychometricsError::InvalidItemParameter {
                name: "discrimination",
                value: discrimination,
            });
        }
        if !difficulty.is_finite() {
            return Err(PsychometricsError::InvalidItemParameter {
                name: "difficulty",
                value: difficulty,
            });
        }
        if !guessing.is_finite() || !(0.0..1.0).contains(&guessing) {
            return Err(PsychometricsError::InvalidItemParameter {
                name: "guessing",
                value: guessing,
            });
        }
        Ok(Self {
            discrimination,
            difficulty,
            guessing,
        })
    }

    /// Evaluates the probability of a correct response $P_j(\theta)$.
    #[inline]
    #[verified_engine::verified]
    pub fn probability(&self, theta: f64) -> f64 {
        let z = (self.discrimination * (theta - self.difficulty)).clamp(-40.0, 40.0);
        let logistic = 1.0 / (1.0 + (-z).exp());
        self.guessing + (1.0 - self.guessing) * logistic
    }

    /// Evaluates the first derivative $\partial P_j(\theta) / \partial \theta$.
    #[inline]
    #[verified_engine::verified]
    pub fn derivative(&self, theta: f64) -> f64 {
        let z = (self.discrimination * (theta - self.difficulty)).clamp(-40.0, 40.0);
        let s = 1.0 / (1.0 + (-z).exp());
        self.discrimination * (1.0 - self.guessing) * s * (1.0 - s)
    }

    /// Evaluates exact Fisher item information $I_j(\theta)$.
    #[inline]
    #[verified_engine::verified]
    pub fn fisher_information(&self, theta: f64) -> f64 {
        let p = self.probability(theta).clamp(1e-12, 1.0 - 1e-12);
        let dp = self.derivative(theta);
        (dp * dp) / (p * (1.0 - p))
    }
}

/// Samejima (1969) Graded Response Model (`GRM`) for polytomous ordered items.
///
/// For strictly increasing category thresholds $b_1 < \dots < b_{K-1}$, cumulative boundary
/// probabilities are $P_k^*(\theta) = \bigl(1 + \exp(-a(\theta - b_k))\bigr)^{-1}$ with
/// $P_0^*(\theta) = 1$, $P_K^*(\theta) = 0$, and category probability $P_k(\theta) = P_k^*(\theta) - P_{k+1}^*(\theta)$.
///
/// Reference: Samejima, F. (1969), *Estimation of Latent Ability Using a Response Pattern of
/// Graded Scores*, *Psychometrika Monograph Supplement* 17, DOI: `10.1007/BF03372160`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Enforces strictly increasing finite thresholds so every category probability $P_k(\theta) \in [0, 1]$
/// and $\sum_{k=0}^{K-1} P_k(\theta) = 1$.
///
/// # Domain of Validity
/// Requires $a > 0$ and at least one finite strictly increasing threshold ($K \ge 2$ categories).
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::psychometrics::GradedResponseItem;
///
/// let grm = GradedResponseItem::new(1.4, &[-1.0, 0.0, 1.0]).unwrap();
/// let mut probs = [0.0_f64; 4];
/// grm.category_probabilities_into(0.0, &mut probs).unwrap();
/// let sum: f64 = probs.iter().sum();
/// assert!((sum - 1.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GradedResponseItem {
    discrimination: f64,
    thresholds: Vec<f64>,
}

impl GradedResponseItem {
    /// Constructs a validated Samejima GRM item with strictly increasing thresholds.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn new(discrimination: f64, thresholds: &[f64]) -> Result<Self, PsychometricsError> {
        if !discrimination.is_finite() || discrimination <= 0.0 {
            return Err(PsychometricsError::InvalidItemParameter {
                name: "discrimination",
                value: discrimination,
            });
        }
        if thresholds.is_empty() {
            return Err(PsychometricsError::InvalidThresholds);
        }
        for (idx, &t) in thresholds.iter().enumerate() {
            if !t.is_finite() || (idx > 0 && t <= thresholds[idx - 1]) {
                return Err(PsychometricsError::InvalidThresholds);
            }
        }
        Ok(Self {
            discrimination,
            thresholds: thresholds.to_vec(),
        })
    }

    /// Number of ordered response categories $K = |\text{thresholds}| + 1$.
    #[verified_engine::verified]
    pub fn num_categories(&self) -> usize {
        self.thresholds.len() + 1
    }

    /// Evaluates category probability $P_k(\theta)$ for `category` in `0..num_categories()`.
    #[verified_engine::verified]
    pub fn category_probability(
        &self,
        theta: f64,
        category: usize,
    ) -> Result<f64, PsychometricsError> {
        let k = self.num_categories();
        if category >= k {
            return Err(PsychometricsError::CategoryOutOfBounds {
                category,
                num_categories: k,
            });
        }
        let upper = if category == 0 {
            1.0
        } else {
            logistic(self.discrimination * (theta - self.thresholds[category - 1]))
        };
        let lower = if category + 1 == k {
            0.0
        } else {
            logistic(self.discrimination * (theta - self.thresholds[category]))
        };
        Ok((upper - lower).max(0.0))
    }

    /// Writes all $K$ category probabilities $P_0(\theta), \dots, P_{K-1}(\theta)$ into `out`.
    #[verified_engine::verified]
    pub fn category_probabilities_into(
        &self,
        theta: f64,
        out: &mut [f64],
    ) -> Result<(), PsychometricsError> {
        let k = self.num_categories();
        if out.len() != k {
            return Err(PsychometricsError::DimensionMismatch {
                expected: k,
                actual: out.len(),
            });
        }
        for (cat, slot) in out.iter_mut().enumerate() {
            *slot = self.category_probability(theta, cat)?;
        }
        Ok(())
    }

    /// Evaluates exact Samejima GRM item Fisher information $\sum_{k=0}^{K-1} \frac{(P_k'(\theta))^2}{P_k(\theta)}$.
    #[verified_engine::verified]
    pub fn fisher_information(&self, theta: f64) -> f64 {
        let k = self.num_categories();
        let mut info = 0.0;
        for cat in 0..k {
            let p_hi = if cat == 0 {
                1.0
            } else {
                logistic(self.discrimination * (theta - self.thresholds[cat - 1]))
            };
            let p_lo = if cat + 1 == k {
                0.0
            } else {
                logistic(self.discrimination * (theta - self.thresholds[cat]))
            };
            let pk = (p_hi - p_lo).max(1e-12);
            let d_hi = if cat == 0 {
                0.0
            } else {
                self.discrimination * p_hi * (1.0 - p_hi)
            };
            let d_lo = if cat + 1 == k {
                0.0
            } else {
                self.discrimination * p_lo * (1.0 - p_lo)
            };
            let dpk = d_hi - d_lo;
            info += (dpk * dpk) / pk;
        }
        info
    }
}

#[inline]
#[verified_engine::verified]
fn logistic(z: f64) -> f64 {
    1.0 / (1.0 + (-z.clamp(-40.0, 40.0)).exp())
}
