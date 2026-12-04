use super::*;

struct StaticOscillator;

impl StaticTheoryDescribable for StaticOscillator {
    fn static_theory_descriptor(&self) -> StaticTheoryDescriptor {
        const PARAMS: &[(&str, ParameterConstraint)] = &[(
            "omega",
            ParameterConstraint {
                min: 0.5,
                max: 20.0,
                step: 0.25,
            },
        )];
        StaticTheoryDescriptor {
            description: "Undamped oscillator",
            phonetic: "Undamped oscillator",
            citation: "Rayleigh (1877)",
            parameters: PARAMS,
            latex_equation: Some("x'' + \\omega^2 x = 0"),
            maturity: MaturityTier::Certified,
        }
    }
}

#[test]
fn test_static_theory_descriptor_and_zero_alloc_label_parse() {
    let osc = StaticOscillator;
    assert_eq!(osc.static_theory_description(), "Undamped oscillator");
    assert_eq!(osc.static_phonetic_description(), "Undamped oscillator");
    assert_eq!(osc.static_theory_citation(), "Rayleigh (1877)");
    assert_eq!(osc.static_theory_parameters().len(), 1);
    assert_eq!(osc.static_theory_parameters()[0].0, "omega");
    assert_eq!(osc.static_theory_parameters()[0].1.min, 0.5);
    assert_eq!(
        osc.static_theory_latex_equation(),
        Some("x'' + \\omega^2 x = 0")
    );
    assert_eq!(osc.static_maturity_tier(), MaturityTier::Certified);

    assert_eq!(
        MaturityTier::parse_label(" experimental "),
        Some(MaturityTier::Experimental)
    );
    assert_eq!(
        MaturityTier::parse_label("VALIDATED"),
        Some(MaturityTier::Validated)
    );
    assert_eq!(
        MaturityTier::parse_label("Certified"),
        Some(MaturityTier::Certified)
    );
    assert_eq!(MaturityTier::parse_label("unknown"), None);
}

#[cfg(feature = "std")]
#[test]
fn test_theory_describable_defaults() {
    struct MockModel {
        description: String,
        phonetic: String,
        citation: String,
    }

    impl TheoryDescribable for MockModel {
        fn theory_description(&self) -> String {
            self.description.clone()
        }
        fn phonetic_description(&self) -> String {
            self.phonetic.clone()
        }
        fn theory_citation(&self) -> String {
            self.citation.clone()
        }
        fn available_descriptions(&self) -> HashMap<String, String> {
            let mut map = HashMap::new();
            map.insert("default".to_string(), self.description.clone());
            map
        }
    }

    let model = MockModel {
        description: "Verified test description".to_string(),
        phonetic: "test model".to_string(),
        citation: "Author et al. (2026)".to_string(),
    };
    assert_eq!(model.theory_description(), "Verified test description");
    assert_eq!(model.phonetic_description(), "test model");
    assert_eq!(model.theory_citation(), "Author et al. (2026)");
    assert_eq!(
        model
            .available_descriptions()
            .get("default")
            .map(String::as_str),
        Some("Verified test description")
    );
    assert!(model.theory_parameters().is_empty());
    assert_eq!(model.theory_latex_equation(), None);
    assert_eq!(model.maturity_tier(), MaturityTier::Experimental);
}

#[cfg(feature = "std")]
#[test]
fn test_theory_latex_equation_override() {
    struct ModelWithEq;
    impl TheoryDescribable for ModelWithEq {
        fn theory_description(&self) -> String {
            "Description".into()
        }
        fn phonetic_description(&self) -> String {
            "Description".into()
        }
        fn theory_citation(&self) -> String {
            "Citation".into()
        }
        fn available_descriptions(&self) -> HashMap<String, String> {
            HashMap::new()
        }
        fn theory_latex_equation(&self) -> Option<String> {
            Some(r"E = m c^2".into())
        }
    }

    let model_eq = ModelWithEq;
    assert_eq!(
        model_eq.theory_latex_equation(),
        Some("E = m c^2".to_string())
    );
}

#[cfg(feature = "std")]
#[test]
fn test_maturity_tier_parsing_ordering_and_override() {
    assert_eq!(MaturityTier::default(), MaturityTier::Experimental);
    assert!(MaturityTier::Experimental < MaturityTier::Validated);
    assert!(MaturityTier::Validated < MaturityTier::Certified);
    assert_eq!(MaturityTier::Experimental.short_badge(), "EXP");
    assert_eq!(MaturityTier::Validated.short_badge(), "VAL");
    assert_eq!(MaturityTier::Certified.short_badge(), "CERT");
    assert_eq!(
        MaturityTier::parse_label(" certified "),
        Some(MaturityTier::Certified)
    );
    assert_eq!(
        MaturityTier::parse_label("VALIDATED"),
        Some(MaturityTier::Validated)
    );
    assert_eq!(MaturityTier::parse_label("unknown"), None);
    assert!("invalid".parse::<MaturityTier>().is_err());

    struct CertifiedSolver;
    impl TheoryDescribable for CertifiedSolver {
        fn theory_description(&self) -> String {
            "Zero-allocation solver".into()
        }
        fn phonetic_description(&self) -> String {
            "Zero allocation solver".into()
        }
        fn theory_citation(&self) -> String {
            "Press et al. (2007)".into()
        }
        fn available_descriptions(&self) -> HashMap<String, String> {
            HashMap::new()
        }
        fn maturity_tier(&self) -> MaturityTier {
            MaturityTier::Certified
        }
    }
    let solver = CertifiedSolver;
    assert_eq!(solver.maturity_tier(), MaturityTier::Certified);
    assert!(
        solver
            .maturity_tier()
            .screen_reader_label()
            .contains("Certified")
    );
}
