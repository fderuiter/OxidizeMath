use oxidizemath::cs::systems::VectorClock;
use oxidizemath::diagnostics::{Diagnostic, Severity};
use oxidizemath::error::{
    CsDomainError, DspError, Error, IsosurfaceError, StreamingError, SystemsError, VisionError,
    VoxelGridError,
};

pub fn assert_cs_facade_exports() {
    let mut clk = VectorClock::<2>::new();
    assert_eq!(clk.tick(0).expect("tick"), 1);

    let umbrella = CsDomainError::from(VoxelGridError::InvalidDimensions);
    let _facade: Error = umbrella.into();
    let severities = [
        IsosurfaceError::InvalidGrid("too small".to_string()).severity(),
        VoxelGridError::DataSizeMismatch.severity(),
        VisionError::DegenerateGeometry {
            reason: "collinear",
        }
        .severity(),
        DspError::UnstableSystem { reason: "singular" }.severity(),
        StreamingError::BuildFailed { attempts: 1 }.severity(),
        SystemsError::UnstableNetwork {
            node: 0,
            utilization: 1.2,
        }
        .severity(),
    ];
    assert!(severities.iter().all(|s| *s == Severity::Error));
}
