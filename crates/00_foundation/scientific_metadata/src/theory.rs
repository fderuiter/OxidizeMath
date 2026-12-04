#![cfg_attr(any(), verified(opt_out = "metadata"))]

use core::fmt;
#[cfg(feature = "std")]
use std::collections::HashMap;
#[cfg(feature = "std")]
use std::str::FromStr;

/// Verification and API stability lifecycle tier for mathematical modules and models.
///
/// Defaults to [`MaturityTier::Experimental`] so prototypes never claim empirical
/// validation or zero-allocation certification without passing automated gates.
///
/// # Example
///
/// ```rust
/// use scientific_metadata::theory::MaturityTier;
///
/// assert_eq!(MaturityTier::default(), MaturityTier::Experimental);
/// assert!(MaturityTier::Experimental < MaturityTier::Validated);
/// assert!(MaturityTier::Validated < MaturityTier::Certified);
/// assert_eq!(MaturityTier::parse_label("Certified"), Some(MaturityTier::Certified));
/// #[cfg(feature = "std")]
/// assert_eq!("Certified".parse::<MaturityTier>(), Ok(MaturityTier::Certified));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum MaturityTier {
    /// Rapid-iteration research or prototype module with verified compile health.
    #[default]
    Experimental,
    /// Empirically validated module backed by assertion density, seeded determinism, and golden fixtures.
    Validated,
    /// Production-locked deterministic module backed by zero-allocation proofs and SemVer API locks.
    Certified,
}

impl MaturityTier {
    /// Canonical PascalCase tier identifier used in manifests and badges.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Experimental => "Experimental",
            Self::Validated => "Validated",
            Self::Certified => "Certified",
        }
    }

    /// Human-facing badge title for UI pills, tables, and documentation headers.
    #[must_use]
    pub const fn badge_label(self) -> &'static str {
        self.as_str()
    }

    /// Compact uppercase token for narrow UI rails and dense tool lists.
    #[must_use]
    pub const fn short_badge(self) -> &'static str {
        match self {
            Self::Experimental => "EXP",
            Self::Validated => "VAL",
            Self::Certified => "CERT",
        }
    }

    /// Accessible screen-reader announcement describing the verification guarantees of the tier.
    #[must_use]
    pub const fn screen_reader_label(self) -> &'static str {
        match self {
            Self::Experimental => {
                "Maturity tier: Experimental — prototype module under fluid API evolution"
            }
            Self::Validated => {
                "Maturity tier: Validated — empirically tested with seeded determinism and golden fixtures"
            }
            Self::Certified => {
                "Maturity tier: Certified — deterministic zero-allocation proofs and SemVer signature lock"
            }
        }
    }

    /// Parses a case-insensitive tier label (`"Experimental"`, `"Validated"`, `"Certified"`)
    /// without heap allocation.
    #[must_use]
    pub fn parse_label(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("experimental") {
            Some(Self::Experimental)
        } else if trimmed.eq_ignore_ascii_case("validated") {
            Some(Self::Validated)
        } else if trimmed.eq_ignore_ascii_case("certified") {
            Some(Self::Certified)
        } else {
            None
        }
    }
}

impl fmt::Display for MaturityTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(feature = "std")]
impl FromStr for MaturityTier {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_label(s).ok_or_else(|| {
            format!(
                "invalid maturity tier `{}`; expected `Experimental`, `Validated`, or `Certified`",
                s.trim()
            )
        })
    }
}

/// A structured representation of mathematical constraints for a parameter.
///
/// Encapsulates numeric ranges and adjustment steps used by user interfaces
/// and simulation solvers to validate parameter inputs.
///
/// # Example
///
/// ```rust
/// use scientific_metadata::theory::ParameterConstraint;
///
/// let constraint = ParameterConstraint {
///     min: 0.0,
///     max: 10.0,
///     step: 0.1,
/// };
/// assert_eq!(constraint.min, 0.0);
/// assert_eq!(constraint.max, 10.0);
/// assert_eq!(constraint.step, 0.1);
/// assert!(constraint.min <= constraint.max);
/// assert!(constraint.step > 0.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterConstraint {
    /// Minimum allowable numerical value for the parameter.
    pub min: f64,
    /// Maximum allowable numerical value for the parameter.
    pub max: f64,
    /// Recommended adjustment step size for interactive UI controls.
    pub step: f64,
}

/// Compile-time static, zero-allocation metadata descriptor for `#![no_std]` and
/// memory-locked mathematical models.
///
/// # Example
///
/// ```rust
/// use scientific_metadata::theory::{MaturityTier, ParameterConstraint, StaticTheoryDescriptor};
///
/// const PARAMS: &[(&str, ParameterConstraint)] = &[(
///     "stiffness",
///     ParameterConstraint {
///         min: 0.1,
///         max: 100.0,
///         step: 0.5,
///     },
/// )];
///
/// const DESC: StaticTheoryDescriptor = StaticTheoryDescriptor {
///     description: "Hookean linear spring",
///     phonetic: "Hookean linear spring",
///     citation: "Hooke (1678)",
///     parameters: PARAMS,
///     latex_equation: Some("F = -k x"),
///     maturity: MaturityTier::Certified,
/// };
///
/// assert_eq!(DESC.description, "Hookean linear spring");
/// assert_eq!(DESC.parameters.len(), 1);
/// assert_eq!(DESC.maturity, MaturityTier::Certified);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticTheoryDescriptor {
    /// Verified human-readable description for accessibility and UI tooltips.
    pub description: &'static str,
    /// Human-verified phonetic string for screen readers and speech synthesis.
    pub phonetic: &'static str,
    /// Academic or bibliographic citation for the mathematical model.
    pub citation: &'static str,
    /// Static `(parameter_name, constraint)` slice describing tunable parameter bounds.
    pub parameters: &'static [(&'static str, ParameterConstraint)],
    /// Optional static LaTeX formula string representing the governing equation.
    pub latex_equation: Option<&'static str>,
    /// Verification and API stability lifecycle tier for this model.
    pub maturity: MaturityTier,
}

/// Zero-allocation `#![no_std]` trait exposing static compile-time theory descriptors and
/// parameter constraints without heap allocations.
///
/// # Example
///
/// ```rust
/// use scientific_metadata::theory::{
///     MaturityTier, ParameterConstraint, StaticTheoryDescribable, StaticTheoryDescriptor,
/// };
///
/// struct HarmonicSpring {
///     pub k: f64,
/// }
///
/// impl StaticTheoryDescribable for HarmonicSpring {
///     fn static_theory_descriptor(&self) -> StaticTheoryDescriptor {
///         const PARAMS: &[(&str, ParameterConstraint)] = &[(
///             "k",
///             ParameterConstraint {
///                 min: 0.1,
///                 max: 50.0,
///                 step: 0.1,
///             },
///         )];
///         StaticTheoryDescriptor {
///             description: "Harmonic spring",
///             phonetic: "Harmonic spring",
///             citation: "Hooke (1678)",
///             parameters: PARAMS,
///             latex_equation: None,
///             maturity: MaturityTier::Validated,
///         }
///     }
/// }
///
/// let spring = HarmonicSpring { k: 4.0 };
/// assert_eq!(spring.static_theory_description(), "Harmonic spring");
/// assert_eq!(spring.static_theory_parameters()[0].0, "k");
/// assert_eq!(spring.static_maturity_tier(), MaturityTier::Validated);
/// ```
pub trait StaticTheoryDescribable {
    /// Returns the complete static theory descriptor for this model.
    fn static_theory_descriptor(&self) -> StaticTheoryDescriptor;

    /// Returns the verified static human-readable description without heap allocation.
    fn static_theory_description(&self) -> &'static str {
        self.static_theory_descriptor().description
    }

    /// Returns the static phonetic string for screen readers without heap allocation.
    fn static_phonetic_description(&self) -> &'static str {
        self.static_theory_descriptor().phonetic
    }

    /// Returns the static academic or bibliographic citation without heap allocation.
    fn static_theory_citation(&self) -> &'static str {
        self.static_theory_descriptor().citation
    }

    /// Returns the static slice of `(parameter_name, constraint)` pairs without heap allocation.
    fn static_theory_parameters(&self) -> &'static [(&'static str, ParameterConstraint)] {
        self.static_theory_descriptor().parameters
    }

    /// Returns an optional static LaTeX governing equation string without heap allocation.
    fn static_theory_latex_equation(&self) -> Option<&'static str> {
        self.static_theory_descriptor().latex_equation
    }

    /// Returns the verification and API stability lifecycle tier without heap allocation.
    fn static_maturity_tier(&self) -> MaturityTier {
        self.static_theory_descriptor().maturity
    }
}

/// A standardized trait for exporting human-readable, verified descriptions
/// and parameter metadata for mathematical models.
///
/// Implementing this trait allows simulation models across the workspace to expose
/// verified descriptions, phonetic representations for accessibility, literature citations,
/// and parameter constraint metadata without coupling calculation routines to UI or database dependencies.
///
/// # Example
///
/// ```rust
/// use scientific_metadata::theory::{ParameterConstraint, TheoryDescribable};
/// use std::collections::HashMap;
///
/// struct Pendulum {
///     length: f64,
/// }
///
/// impl TheoryDescribable for Pendulum {
///     fn theory_description(&self) -> String {
///         format!("Simple pendulum of length {:.2} meters", self.length)
///     }
///
///     fn phonetic_description(&self) -> String {
///         "Simple pendulum".to_string()
///     }
///
///     fn theory_citation(&self) -> String {
///         "Landau, L. D., & Lifshitz, E. M. (1976). Mechanics.".to_string()
///     }
///
///     fn available_descriptions(&self) -> HashMap<String, String> {
///         let mut descs = HashMap::new();
///         descs.insert("default".to_string(), "Pendulum oscillation".to_string());
///         descs
///     }
///
///     fn theory_parameters(&self) -> HashMap<String, ParameterConstraint> {
///         let mut params = HashMap::new();
///         params.insert(
///             "length".to_string(),
///             ParameterConstraint {
///                 min: 0.1,
///                 max: 10.0,
///                 step: 0.1,
///             },
///         );
///         params
///     }
/// }
///
/// let pendulum = Pendulum { length: 2.0 };
/// assert_eq!(pendulum.theory_description(), "Simple pendulum of length 2.00 meters");
/// assert_eq!(pendulum.phonetic_description(), "Simple pendulum");
/// assert_eq!(pendulum.theory_citation(), "Landau, L. D., & Lifshitz, E. M. (1976). Mechanics.");
/// assert_eq!(pendulum.theory_latex_equation(), None);
/// assert_eq!(pendulum.theory_parameters()["length"].min, 0.1);
/// assert_eq!(pendulum.theory_parameters()["length"].max, 10.0);
/// ```
#[cfg(feature = "std")]
pub trait TheoryDescribable {
    /// Returns the verified human-readable description for accessibility and UI tooltips.
    fn theory_description(&self) -> String;

    /// Returns the human-verified phonetic string for screen readers and speech synthesis.
    fn phonetic_description(&self) -> String;

    /// Returns the academic or bibliographic citation for the mathematical model.
    fn theory_citation(&self) -> String;

    /// Returns a list of all available descriptions for a given mathematical state, regime, or operation.
    fn available_descriptions(&self) -> HashMap<String, String>;

    /// Returns theoretical constraints for parameter fields of the model.
    ///
    /// By default, returns an empty map for models without exposed parameters.
    fn theory_parameters(&self) -> HashMap<String, ParameterConstraint> {
        HashMap::new()
    }

    /// Returns an optional LaTeX formula string representing the model's governing equation.
    ///
    /// By default, returns `None` to maintain backwards compatibility for models without explicit equations.
    fn theory_latex_equation(&self) -> Option<String> {
        None
    }

    /// Returns the verification and API stability lifecycle tier for this model.
    ///
    /// Defaults to [`MaturityTier::Experimental`] as a safe baseline for uncertified models.
    fn maturity_tier(&self) -> MaturityTier {
        MaturityTier::Experimental
    }
}

#[cfg(test)]
#[path = "theory_tests.rs"]
mod tests;
