//! Integration tests for router tests.
#[cfg(feature = "pure_math")]
#[test]
fn test_primality_routing() {
    use oxidizemath::pure_math::number_theory::primes::is_prime;
    assert!(is_prime(2));
    assert!(is_prime(3));
    assert!(is_prime(5));
    assert!(is_prime(7));
    assert!(!is_prime(4));
    assert!(!is_prime(9));
}

#[cfg(feature = "quantum")]
#[test]
fn test_physics_coefficient_routing() {
    use oxidizemath::physics::quantum::clebsch_gordan;
    let cg = clebsch_gordan(1.5, -0.5, 1.0, 1.0, 2.5, 0.5);
    let expected = (0.3f64).sqrt();
    assert!((cg - expected).abs() < 1e-9);
}

#[test]
fn test_default_no_std_exposes_rng_and_core_error() {
    use oxidizemath::error::{Error, LinalgError};
    use oxidizemath::prelude::{Diagnostic, Severity};
    use oxidizemath::rng::{BASE_SEED, OxidizeRng, sample_closed_open};

    let mut rng = OxidizeRng::new(BASE_SEED);
    let u: f64 = sample_closed_open(&mut rng);
    assert!((0.0..1.0).contains(&u));

    let err = Error::from(LinalgError::SingularMatrix);
    assert_eq!(err.severity(), Severity::Error);
}

#[cfg(feature = "std")]
#[test]
fn test_std_feature_exposes_diagnostics_boundary_mesh_rng_and_io() {
    use oxidizemath::boundary::NeumannBoundary;
    use oxidizemath::diagnostics::DiagnosticBus;
    use oxidizemath::error::Error;
    use oxidizemath::mesh::Point3D;
    use oxidizemath::rng::{BASE_SEED, OxidizeRng};

    let _bus = DiagnosticBus::new();
    let _bc = NeumannBoundary;
    let pt = Point3D::new(1.0, 2.0, 3.0);
    assert_eq!(pt.x, 1.0);
    let _rng = OxidizeRng::new(BASE_SEED);
    let io_err = Error::from(std::io::Error::other("io probe"));
    assert!(matches!(io_err, Error::Io(_)));
}
