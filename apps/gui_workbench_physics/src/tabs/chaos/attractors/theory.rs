use super::AttractorMode;

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for super::AttractorPlotter {
    #[oxidizemath::verified_engine::verified(alloc_ok = "GUI state and presentation plumbing")]
    fn theory_description(&self) -> String {
        match self.mode {
            AttractorMode::Lorenz => format!(
                "Lorenz attractor dynamical system: $\\dot{{x}} = \\sigma(y - x)$, $\\dot{{y}} = x(\\rho - z) - y$, $\\dot{{z}} = xy - \\beta z$ with parameters $\\sigma = {:.2}$, $\\rho = {:.2}$, $\\beta = {:.2}$.",
                self.system.sigma, self.system.rho, self.system.beta
            ),
            AttractorMode::Custom => {
                let exprs = self.flow_bank.expressions();
                format!(
                    "Custom 3D dynamical flow: dx/dt = {}, dy/dt = {}, dz/dt = {}.",
                    exprs[0], exprs[1], exprs[2]
                )
            }
        }
    }
    fn phonetic_description(&self) -> String {
        "3D strange attractor dynamical system theory".into()
    }
    fn theory_citation(&self) -> String {
        "Deterministic Nonperiodic Flow (Lorenz, 1963); Nonlinear Dynamics and Chaos (Strogatz, 2014)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        self.system.available_descriptions()
    }
    fn theory_parameters(
        &self,
    ) -> std::collections::HashMap<
        String,
        oxidizemath::scientific_metadata::theory::ParameterConstraint,
    > {
        use oxidizemath::scientific_metadata::theory::ParameterConstraint;
        std::collections::HashMap::from([
            (
                "sigma".to_string(),
                ParameterConstraint {
                    min: 0.0,
                    max: 50.0,
                    step: 0.1,
                },
            ),
            (
                "rho".to_string(),
                ParameterConstraint {
                    min: 0.0,
                    max: 100.0,
                    step: 0.5,
                },
            ),
            (
                "beta".to_string(),
                ParameterConstraint {
                    min: 0.0,
                    max: 10.0,
                    step: 0.1,
                },
            ),
            (
                "dt".to_string(),
                ParameterConstraint {
                    min: 0.001,
                    max: 0.05,
                    step: 0.001,
                },
            ),
            (
                "param_0".to_string(),
                ParameterConstraint {
                    min: 0.0,
                    max: 10.0,
                    step: 0.05,
                },
            ),
            (
                "param_1".to_string(),
                ParameterConstraint {
                    min: 0.0,
                    max: 10.0,
                    step: 0.05,
                },
            ),
        ])
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "3d_attractor",
        title: "3D Attractor",
        description: "ẋ=σ(y-x), ẏ=x(ρ-z)-y, ż=xy-βz: Canonical 3D chaotic strange attractor trajectory.",
        category: "Chaos Theory",
        icon: "🦋",
        domain: "chaos",
        tool_name: Some("AttractorPlotter"),
        preset_generator: || crate::starter_gallery::PRESET_3D_ATTRACTOR,
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "3d_attractor_twin",
        title: "Lorenz Butterfly Twin",
        description: "Δx₀=10⁻⁹: Twin Lorenz trajectories diverging exponentially across butterfly lobes at Wolf rate λ₁.",
        category: "Chaos Theory",
        icon: "🦋",
        domain: "chaos",
        tool_name: Some("AttractorPlotter"),
        preset_generator: || crate::starter_gallery::PRESET_3D_ATTRACTOR_TWIN,
    }
}

// [cite:algorithmic_information_rust]
