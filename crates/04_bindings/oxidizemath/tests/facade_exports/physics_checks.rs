use oxidizemath::diagnostics::{Diagnostic, Severity};
use oxidizemath::error::{
    ChaosError, DoseFluenceError, Error, FluidError, GatingError, HighEnergyError,
    MedicalPhysicsError, MriError, NuclearError, PhysicsError, QuantumDomainError, QuantumError,
    SandpileError, SolidStateError, StandardModelError, StatMechError,
};
use oxidizemath::physics::error as inner_error;

pub(super) fn assert_all_physics_errors_and_umbrella() {
    let _facade: Error = PhysicsError::from(ChaosError::InvalidParameter("dt".to_string())).into();
    let _facade_q: Error = QuantumDomainError::from(NuclearError::VolumeZero).into();
    let _facade_m: Error = MedicalPhysicsError::from(DoseFluenceError::Singularity).into();
    let severities = [
        ChaosError::InvalidParameter("dt".to_string()).severity(),
        DoseFluenceError::Singularity.severity(),
        FluidError::InvalidDensity { value: 0.0 }.severity(),
        GatingError::NotInterlocked.severity(),
        HighEnergyError::InvalidMomentum.severity(),
        MriError::InvalidTemperature(0.0).severity(),
        NuclearError::InvalidVelocity.severity(),
        QuantumError::InvalidPrincipalQuantumNumber {
            n: 0,
            min: 1,
            max: 6,
        }
        .severity(),
        SandpileError::InvalidDimensions {
            width: 0,
            height: 8,
            max_dim: 128,
        }
        .severity(),
        SolidStateError::InvalidParameter("gap".to_string()).severity(),
        StandardModelError::LandauPole { scale: 1e12 }.severity(),
        StatMechError::InvalidTemperature(-1.0).severity(),
        inner_error::DoseFluenceError::NegativeRadius.severity(),
    ];
    assert!(severities.iter().all(|s| *s == Severity::Error));
}
