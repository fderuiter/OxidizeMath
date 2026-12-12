use super::*;

impl TheoryDescribable for BifurcationDiagram {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn theory_description(&self) -> String {
        match self.map_mode {
            BifurcationMapMode::Logistic => format!(
                "Logistic map bifurcation diagram, r range: {:.2} to {:.2}, selected r: {:.3}",
                self.r_min, self.r_max, self.selected_r
            ),
            BifurcationMapMode::Custom => format!(
                "Custom 1D map bifurcation x_{{n+1}} = {}, r range: {:.2} to {:.2}, selected r: {:.3}",
                self.math_input.raw_text, self.r_min, self.r_max, self.selected_r
            ),
        }
    }

    fn phonetic_description(&self) -> String {
        self.theory_description()
    }

    fn theory_citation(&self) -> String {
        "May, R. M. (1976). Simple mathematical models with very complicated dynamics. Nature, 261(5560), 459-467; Feigenbaum, M. J. (1978). Quantitative universality for a class of nonlinear transformations. Journal of Statistical Physics, 19(1), 25-52.".to_string()
    }

    fn available_descriptions(&self) -> HashMap<String, String> {
        HashMap::from([(
            "default".to_string(),
            "Logistic map bifurcation diagram".to_string(),
        )])
    }

    fn theory_parameters(&self) -> HashMap<String, ParameterConstraint> {
        self.build_theory_parameters()
    }
}
