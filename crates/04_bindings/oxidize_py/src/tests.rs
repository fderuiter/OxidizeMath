use crate::{extract_diagnostic_summary, parse_boundary_condition, parse_fit_model};
use oxidizemath::engine_opt::fit::FitModel;
use oxidizemath::engine_pde::BoundaryCondition;
use oxidizemath::solvers::solve_lu_f64;

#[test]
fn test_parse_helpers_and_diagnostic_extraction() {
    assert_eq!(parse_fit_model("linear").unwrap(), FitModel::Linear);
    assert_eq!(parse_fit_model("QUADRATIC").unwrap(), FitModel::Quadratic);
    assert_eq!(parse_fit_model("power_law").unwrap(), FitModel::PowerLaw);
    assert!(parse_fit_model("bogus").is_err());

    assert_eq!(
        parse_boundary_condition("periodic", 0.0).unwrap(),
        BoundaryCondition::Periodic
    );
    assert_eq!(
        parse_boundary_condition("Neumann", 0.0).unwrap(),
        BoundaryCondition::Neumann
    );
    assert_eq!(
        parse_boundary_condition("dirichlet", 2.5).unwrap(),
        BoundaryCondition::Dirichlet(2.5)
    );
    assert!(parse_boundary_condition("dirichlet", f64::NAN).is_err());
    assert!(parse_boundary_condition("robin", 0.0).is_err());

    let err = solve_lu_f64(&[1.0, 2.0, 2.0, 4.0], &[1.0, 2.0], &mut [0.0; 2], 2).unwrap_err();
    let (sev, meta) = extract_diagnostic_summary(&err);
    assert_eq!(sev, "ERROR");
    assert!(meta.contains_key("umbrella_type"));
}
