//! Integration tests for typed FreeSurfer GLM and MRI volume `EngineeringError` returns.

use domain_medicine::error::EngineeringError;
use domain_medicine::medicine::freesurfer::glm::{estimate_beta, t_statistic};
use domain_medicine::medicine::freesurfer::surface::MriVolume;
use engine_linalg::{DenseMatrix, DenseVector};

#[test]
fn glm_estimators_return_typed_engineering_errors() {
    let singular_x = DenseMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 4.0]);
    let y2 = DenseVector::from_vec(vec![1.0, 2.0]);
    let y3 = DenseVector::from_vec(vec![1.0, 2.0, 3.0]);

    assert!(matches!(
        estimate_beta(&singular_x, &y3),
        Err(EngineeringError::DimensionMismatch {
            expected: 2,
            actual: 3,
            ..
        })
    ));
    assert_eq!(
        estimate_beta(&singular_x, &y2),
        Err(EngineeringError::SingularDesignMatrix)
    );

    let x = DenseMatrix::from_row_slice(3, 2, &[1.0, 0.0, 1.0, 1.0, 1.0, 2.0]);
    let beta = DenseVector::from_vec(vec![1.0, 0.5]);
    let c = DenseVector::from_vec(vec![0.0, 1.0]);
    assert_eq!(
        t_statistic(&c, &beta, &x, 0.0),
        Err(EngineeringError::ZeroContrastVariance)
    );
}

#[test]
fn mri_volume_new_returns_typed_engineering_errors_across_all_preconditions() {
    assert_eq!(
        MriVolume::new([0, 2, 2], [0.0; 3], 1.0, vec![]),
        Err(EngineeringError::ZeroVolumeDimension { dims: [0, 2, 2] })
    );
    assert_eq!(
        MriVolume::new([2, 2, 2], [0.0; 3], 0.0, vec![0.0; 8]),
        Err(EngineeringError::InvalidVoxelSize { voxel_size: 0.0 })
    );
    assert!(matches!(
        MriVolume::new([2, 2, 2], [0.0, f64::INFINITY, 0.0], 1.0, vec![0.0; 8]),
        Err(EngineeringError::NonFiniteOrigin { .. })
    ));
    assert_eq!(
        MriVolume::new([usize::MAX, 2, 2], [0.0; 3], 1.0, vec![]),
        Err(EngineeringError::VolumeDimensionsOverflow {
            dims: [usize::MAX, 2, 2],
        })
    );
    assert_eq!(
        MriVolume::new([2, 2, 2], [0.0; 3], 1.0, vec![0.0; 7]),
        Err(EngineeringError::DimensionMismatch {
            context: "MRI volume intensities length",
            expected: 8,
            actual: 7,
        })
    );
    assert!(MriVolume::new([2, 2, 2], [0.0; 3], 1.0, vec![1.0; 8]).is_ok());
}
