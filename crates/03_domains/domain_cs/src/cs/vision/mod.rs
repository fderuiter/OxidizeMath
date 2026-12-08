// [cite:cs]
//! 3D registration and multi-view computer vision solvers: Kabsch-Umeyama alignment,
//! `FlatBvh`-backed point-to-plane `ICP`, pinhole camera calibration, RANSAC homographies,
//! 8-point fundamental/essential matrices, and linear DLT triangulation.

/// Pinhole camera projection, distortion, and DLT calibration.
pub mod camera;
/// Homographies (DLT + RANSAC), fundamental/essential matrices, and epipolar triangulation.
pub mod epipolar;
/// `FlatBvh`-backed zero-allocation point-to-plane Iterative Closest Point (`ICP`).
pub mod icp;
/// Kabsch-Umeyama rigid and similarity 3D point-cloud registration.
pub mod registration;

pub use camera::{CameraCalibration, PinholeCamera, calibrate_pinhole_dlt_into};
pub use epipolar::{
    HomographyRansacConfig, HomographyResult, decompose_essential_into, essential_from_fundamental,
    estimate_fundamental_8pt_into, estimate_homography_dlt_into, estimate_homography_ransac_into,
    triangulate_point_dlt_into, triangulate_points_into,
};
pub use icp::{IcpConfig, IcpResult, icp_point_to_plane_into};
pub use registration::{RigidTransform3D, kabsch_umeyama_into};
