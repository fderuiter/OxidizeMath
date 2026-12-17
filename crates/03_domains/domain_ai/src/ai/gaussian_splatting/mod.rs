//! # 3D Gaussian Splatting
//!
//! A rasterization-based technique for real-time rendering of radiance fields.
//!
//! Unlike **NeRF** (which uses ray-marching to query a neural network at many points along a ray),
//! **Gaussian Splatting** represents the scene as a collection of explicitly stored 3D Gaussians.
//! These Gaussians are projected onto the 2D image plane ("splatted") and blended to form the image.
//!
//! ##  The Rendering Pipeline
//!
//! ```mermaid
//! graph TD
//!     subgraph Scene
//!     G3D[3D Gaussians] -->|View Transform| Cam[Camera Space]
//!     end
//!
//!     subgraph Projection
//!     Cam -->|Jacobian J| Cov2D[2D Covariance]
//!     Cov2D -->|Filter| G2D[2D Gaussians]
//!     end
//!
//!     subgraph Rasterization
//!     G2D -->|Sort by Depth| Sorted[Sorted Splats]
//!     Sorted -->|Alpha Blend| Image[Final Pixel Color]
//!     end
//!
//!     subgraph "Adaptive Density Control"
//!     Image -->|Loss Gradient| Grad[Positional Gradients]
//!     Grad -->|Thresholds| Action{Action?}
//!     Action -->|Large Grad + Large Scale| Split[Split Gaussian]
//!     Action -->|Large Grad + Small Scale| Clone[Clone Gaussian]
//!     Action -->|Low Opacity| Prune[Prune Gaussian]
//!     Split --> G3D
//!     Clone --> G3D
//!     Prune --> G3D
//!     end
//!
//!     style Scene fill:#e1f5fe,stroke:#01579b
//!     style Projection fill:#fff3e0,stroke:#e65100
//!     style Rasterization fill:#f3e5f5,stroke:#4a148c
//!     style Action fill:#ffebee,stroke:#b71c1c
//! ```
//!
//! ##  Quick Start: Blending Splats
//!
//! Create a scene with two Gaussians (Red and Green) and simulate the blending process at a specific pixel.
//!
//! ```rust
//! # use domain_ai::__doctest_facade as math_explorer;
//! use math_explorer::ai::gaussian_splatting::{Gaussian2D, rendering};
//! use math_explorer::engine_linalg::{Point2, Vec3 as Vector3, Mat2 as Matrix2};
//!
//! // 1. Define pre-projected 2D Gaussians
//! // In a full pipeline, these come from projecting Gaussian3D objects.
//!
//! // Red Gaussian at (0,0) with high opacity
//! let red_splat = Gaussian2D {
//!     mean: Point2::new(0.0, 0.0),
//!     conic: Matrix2::from_diagonal_element(-0.5), // Standard covariance
//!     opacity: 0.8,
//!     color: Vector3::new(1.0, 0.0, 0.0),
//!     depth: 1.0, // Closer
//! };
//!
//! // Green Gaussian at (0,0) (behind red)
//! let green_splat = Gaussian2D {
//!     mean: Point2::new(0.0, 0.0),
//!     conic: Matrix2::from_diagonal_element(-0.5),
//!     opacity: 0.8,
//!     color: Vector3::new(0.0, 1.0, 0.0),
//!     depth: 2.0, // Further
//! };
//!
//! // 2. Sort by depth (Front-to-Back for some algorithms, Back-to-Front for standard alpha blending)
//! // This module uses a specific blending implementation (see rendering::blend_gaussians)
//! let scene = vec![red_splat, green_splat];
//!
//! // 3. Render pixel at (0,0)
//! let pixel_color = rendering::blend_gaussians(&scene, &Point2::new(0.0, 0.0));
//!
//! println!("Pixel Color: {:.2}, {:.2}, {:.2}", pixel_color.x, pixel_color.y, pixel_color.z);
//! // Expect a mix dominated by Red.
//! ```
//!
//! ## Modules
//!
//! *   **[structs]**: Core data structures (`Gaussian3D`, `Gaussian2D`, `Scene`).
//! *   **[projection]**: Math for projecting 3D covariance to 2D using the Jacobian of the view transform.
//! *   **[rendering]**: Alpha blending and opacity evaluation logic.
//! *   **[optimization]**: Adaptive density control strategies (Split vs Clone).

/// Analytical reverse-mode gradients for alpha blending and 3D covariance projection.
pub mod backward;
/// Adaptive density control heuristics (clone, split, prune) for 3D Gaussians.
pub mod optimization;
/// EWA camera-space and gravitational-lensing covariance projection routines.
pub mod projection;
/// Pre-allocated `OwnedByteArena`-backed workspace for 16x16 tiled splat rasterization.
pub mod raster_workspace;
/// Zero-allocation 16x16 tiled 2D Gaussian splat rasterizer with Schur scanline recurrence.
pub mod rasterizer;
/// Front-to-back alpha compositing and 2D Gaussian evaluation kernels.
pub mod rendering;
/// Degree-0 to degree-3 Spherical Harmonics radiance evaluation and view-dependent projection.
pub mod sh;
/// Core `Gaussian3D`, `Gaussian2D`, and `Scene` data structures.
pub mod structs;
/// Zero-allocation volumetric `Gaussian3D` extraction from 3D scalar voxel slices.
pub mod volumetric;

pub use backward::{
    Gaussian2DGradient, Gaussian3DGradient, blend_gaussians_backward,
    blend_gaussians_backward_into, project_splat_backward,
    project_splat_backward_with_pixel_spacing,
};
pub use optimization::{DensityControlConfig, DensityControlSummary};
pub use projection::{
    EWA_LOW_PASS_VARIANCE, LensedProjectionOutcome, LensedSplatImageSpec, NEAR_PLANE_Z,
    SplatCameraProjection, ewa_low_pass_covariance, invert_covariance_2d,
    project_lensed_covariance, project_scene_into, project_scene_lensed_into,
    project_scene_lensed_with_pixel_spacing_into, project_scene_with_pixel_spacing_into,
};
pub use raster_workspace::{SPLAT_TILE_DIM, SplatRasterGrid, SplatRasterWorkspace};
pub use rasterizer::rasterize_gaussians_into;
pub use rendering::{MAX_SPLAT_ALPHA, blend_gaussians_rgba};
pub use sh::{
    SH_NUM_COEFFS, SphericalHarmonics, project_scene_sh_into,
    project_scene_sh_with_pixel_spacing_into,
};
pub use structs::{Gaussian2D, Gaussian3D, Scene};

// [cite:gaussian_splatting]
