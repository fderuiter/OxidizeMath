use super::*;

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for RiemannIntegrationTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn theory_description(&self) -> String {
        format!(
            "Numerical approximation of the definite integral $\\int_a^b f(x) dx$ for {} using {} over interval [{:.2}, {:.2}] (estimated error {:.2e}).",
            self.preset.name(),
            self.quadrature_method.name(),
            self.min_x,
            self.max_x,
            self.error_estimate
        )
    }
    fn phonetic_description(&self) -> String {
        "Riemann integration, composite trapezoidal, and Clenshaw-Curtis Chebyshev quadrature theory"
            .into()
    }
    fn theory_citation(&self) -> String {
        "Calculus, Vol. 1 (Apostol, 1967); Clenshaw & Curtis (1960), Numerische Mathematik".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        crate::theory_descriptions! {
            "SinX" => "Integral of sin(x) showing oscillatory area cancellation",
            "XSquared" => "Integral of x^2 demonstrating parabolic quadrature",
            "EToX" => "Integral of e^x demonstrating exponential growth integration",
            "Custom" => "Composite trapezoidal and Clenshaw-Curtis quadrature over compiled formulas",
        }
    }
}
