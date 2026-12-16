use super::{KellyError, MarkovError, NumberTheoryError, OuError, TdaError, ZipError};
#[cfg(feature = "analysis")]
use crate::pure_math::analysis::{
    evolution::EvolutionError, evolutionary::GameTheoryError, optimization::OptimizationError,
    roots::AnalysisError, stochastic::StochasticError,
};
#[cfg(feature = "discrete")]
use crate::pure_math::graph_theory::{GraphTheoryError, wardrop::WardropError};
#[cfg(feature = "topology")]
use crate::pure_math::knot_theory::KnotError;
#[cfg(feature = "statistics")]
use crate::pure_math::statistics::{
    monte_carlo::MonteCarloError, poisson::PoissonError, queueing::QueueingError,
};
#[cfg(feature = "algebra")]
use crate::pure_math::{
    algebra::{BraidError, LaurentError},
    elliptic_curves::EllipticCurveError,
    number_theory::ambs::AmbsError,
};
#[cfg(feature = "geometry")]
use crate::pure_math::{hyperbolic::HyperbolicError, tensor::types::TensorError};
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};

#[verified_engine::verified]
fn visit_named_error<D: core::fmt::Display>(
    visitor: &mut dyn DiagnosticVisitor,
    error_type: &'static str,
    err: &D,
) {
    visitor.record_str("error_type", error_type);
    visitor.record_display("description", err);
}

impl Diagnostic for NumberTheoryError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "NumberTheoryError", self);
    }
}

impl Diagnostic for KellyError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "KellyError", self);
    }
}

impl Diagnostic for MarkovError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Math(math_err) = self {
            math_err.visit_fields(visitor);
        }
        visit_named_error(visitor, "MarkovError", self);
    }
}

impl Diagnostic for OuError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "OuError", self);
    }
}

impl Diagnostic for ZipError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "ZipError", self);
    }
}

impl Diagnostic for TdaError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "TdaError", self);
    }
}

#[cfg(feature = "algebra")]
impl Diagnostic for AmbsError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "AmbsError", self);
    }
}

#[cfg(feature = "analysis")]
impl Diagnostic for AnalysisError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "AnalysisError", self);
    }
}

#[cfg(feature = "algebra")]
impl Diagnostic for EllipticCurveError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "EllipticCurveError", self);
    }
}

#[cfg(feature = "discrete")]
impl Diagnostic for GraphTheoryError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "GraphTheoryError", self);
    }
}

#[cfg(feature = "discrete")]
impl Diagnostic for WardropError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "WardropError", self);
    }
}

#[cfg(feature = "analysis")]
impl Diagnostic for EvolutionError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "EvolutionError", self);
    }
}

#[cfg(feature = "analysis")]
impl Diagnostic for OptimizationError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "OptimizationError", self);
    }
}

#[cfg(feature = "analysis")]
impl Diagnostic for StochasticError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "StochasticError", self);
    }
}

#[cfg(feature = "geometry")]
impl Diagnostic for TensorError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        if let Self::Math(math_err) = self {
            math_err.visit_fields(visitor);
        }
        visit_named_error(visitor, "TensorError", self);
    }
}

#[cfg(feature = "algebra")]
impl Diagnostic for BraidError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "BraidError", self);
    }
}

#[cfg(feature = "algebra")]
impl Diagnostic for LaurentError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "LaurentError", self);
    }
}

#[cfg(feature = "geometry")]
impl Diagnostic for HyperbolicError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "HyperbolicError", self);
    }
}

#[cfg(feature = "topology")]
impl Diagnostic for KnotError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "KnotError", self);
    }
}

#[cfg(feature = "statistics")]
impl Diagnostic for MonteCarloError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "MonteCarloError", self);
    }
}

#[cfg(feature = "statistics")]
impl Diagnostic for PoissonError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "PoissonError", self);
    }
}

#[cfg(feature = "statistics")]
impl Diagnostic for QueueingError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        Severity::Error
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visit_named_error(visitor, "QueueingError", self);
    }
}

#[cfg(feature = "analysis")]
impl Diagnostic for GameTheoryError {
    #[verified_engine::verified]
    fn severity(&self) -> Severity {
        match self {
            Self::Math(err) => err.severity(),
            #[cfg(feature = "statistics")]
            Self::MonteCarlo(err) => err.severity(),
            _ => Severity::Error,
        }
    }

    #[verified_engine::verified]
    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        match self {
            Self::Math(math_err) => math_err.visit_fields(visitor),
            #[cfg(feature = "statistics")]
            Self::MonteCarlo(mc_err) => mc_err.visit_fields(visitor),
            _ => {}
        }
        visit_named_error(visitor, "GameTheoryError", self);
    }
}
