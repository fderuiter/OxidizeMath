// [cite:engine_graph]
use crate::{extract_diagnostic_summary, parse_boundary_condition, parse_fit_model};
use oxidizemath::engine_graph::GraphError;
use oxidizemath::engine_opt::fit::FitModel;
use oxidizemath::engine_pde::BoundaryCondition;
use oxidizemath::error::Error;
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

    let neg_cycle = Error::Graph(GraphError::NegativeCycle);
    let (g_sev, g_meta) = extract_diagnostic_summary(&neg_cycle);
    assert_eq!(g_sev, "ERROR");
    assert_eq!(
        g_meta.get("umbrella_type").map(String::as_str),
        Some("oxidizemath::error::Error")
    );

    let invalid_param = Error::Graph(GraphError::InvalidParameter {
        name: "damping",
        value: 1.5,
    });
    let (p_sev, p_meta) = extract_diagnostic_summary(&invalid_param);
    assert_eq!(p_sev, "ERROR");
    assert_eq!(
        p_meta.get("umbrella_type").map(String::as_str),
        Some("oxidizemath::error::Error")
    );

    let bad_vertex = Error::Graph(GraphError::InvalidVertex {
        vertex: 9,
        num_nodes: 3,
    });
    let (v_sev, v_meta) = extract_diagnostic_summary(&bad_vertex);
    assert_eq!(v_sev, "ERROR");
    assert_eq!(
        v_meta.get("umbrella_type").map(String::as_str),
        Some("oxidizemath::error::Error")
    );

    let ws_err = Error::Graph(GraphError::InsufficientOutput {
        required: 256,
        available: 16,
    });
    let (w_sev, w_meta) = extract_diagnostic_summary(&ws_err);
    assert_eq!(w_sev, "ERROR");
    assert_eq!(
        w_meta.get("umbrella_type").map(String::as_str),
        Some("oxidizemath::error::Error")
    );
}
