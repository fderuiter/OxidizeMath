//! Integration tests verifying zero-allocation 3D Gaussian splatting projection and blending.
use domain_ai::ai::gaussian_splatting::{
    Gaussian2D, Gaussian3D, Scene, SplatRasterGrid, SplatRasterWorkspace,
    optimization::{DensityAction, determine_density_action},
    projection::{
        LensedProjectionOutcome, LensedSplatImageSpec, SplatCameraProjection, project_scene_into,
        project_scene_lensed_into,
    },
    rasterize_gaussians_into,
    rendering::blend_gaussians,
};
use engine_linalg::{
    Mat2 as Matrix2, Mat4 as Matrix4, Point2, Point3, Quat as UnitQuaternion, Vec3 as Vector3,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn test_project_scene_into_and_blend_zero_allocation_hot_path() {
    let scene = Scene {
        gaussians: vec![
            Gaussian3D {
                mean: Point3::new(-0.4, 0.2, -0.5),
                scale: Vector3::new(0.25, 0.18, 0.12),
                rotation: UnitQuaternion::identity(),
                opacity: 0.85,
                color: Vector3::new(0.9, 0.3, 0.2),
            },
            Gaussian3D {
                mean: Point3::new(0.3, -0.1, 0.4),
                scale: Vector3::new(0.55, 0.30, 0.20),
                rotation: {
                    let axis = Vector3::new(0.1, 0.2, -0.3);
                    let angle = axis.norm();
                    UnitQuaternion::from_axis_angle(axis / angle, angle)
                },
                opacity: 0.75,
                color: Vector3::new(0.2, 0.7, 0.95),
            },
        ],
    };
    let mut view = Matrix4::identity();
    view[(2, 3)] = 5.0;
    let cam = SplatCameraProjection {
        view_matrix: view,
        focal: (5.0, 5.0),
        scale_multiplier: 1.1,
    };
    let mut projected: Vec<Gaussian2D> = Vec::with_capacity(8);
    let mut blended = Vector3::zeros();
    let mut action = DensityAction::Keep;

    VerifiedEngine::run_verified(|| {
        project_scene_into(&scene, &cam, &mut projected);
        blended = blend_gaussians(&projected, &Point2::new(0.0, 0.0));
        action = determine_density_action(0.22, 0.6, 0.75, 0.1, 0.45, 0.05);
    });

    assert_eq!(projected.len(), 2);
    assert!(projected[0].depth <= projected[1].depth);
    assert!(blended.iter().all(|c| c.is_finite() && *c >= 0.0));
    assert_eq!(action, DensityAction::Split);
}

#[test]
fn test_project_scene_lensed_into_dual_images_384_splats_zero_alloc() {
    let mut gaussians = Vec::with_capacity(384);
    for i in 0..384 {
        let angle = (i as f64) * 0.049;
        gaussians.push(Gaussian3D {
            mean: Point3::new(angle.cos(), 0.25 * angle.sin(), 4.0 + 0.3 * angle.sin()),
            scale: Vector3::new(0.18, 0.09, 0.12),
            rotation: UnitQuaternion::identity(),
            opacity: 0.72,
            color: Vector3::new(0.85, 0.52, 0.22),
        });
    }
    let scene = Scene { gaussians };
    let cam = SplatCameraProjection {
        view_matrix: Matrix4::identity(),
        focal: (3.2, 3.2),
        scale_multiplier: 1.0,
    };
    let mut projected = Vec::with_capacity(2 * 384);
    let mut sample_color = Vector3::zeros();
    let grid = SplatRasterGrid::centered_viewport(96, 96, 2.5, 2.5, [0.0, 0.0]);
    let mut raster_ws = SplatRasterWorkspace::new(96, 96, 2 * 384);

    VerifiedEngine::run_verified(|| {
        project_scene_lensed_into(
            &scene,
            &cam,
            |_idx, _g, _cam_vec, beta| LensedProjectionOutcome {
                primary: Some(LensedSplatImageSpec {
                    mean: Point2::new(beta.x * 1.25, beta.y * 1.25),
                    lens_jacobian: Matrix2::new(1.6, 0.2, 0.2, 0.7),
                    radiance_weight: 1.4,
                    opacity_weight: 1.0,
                }),
                secondary: Some(LensedSplatImageSpec {
                    mean: Point2::new(-beta.x * 0.55, -beta.y * 0.55),
                    lens_jacobian: Matrix2::new(-0.5, 0.0, 0.0, 1.3),
                    radiance_weight: 0.65,
                    opacity_weight: 0.75,
                }),
            },
            &mut projected,
        );
        sample_color = blend_gaussians(&projected, &Point2::new(0.3, 0.0));
        rasterize_gaussians_into(&projected, grid, &mut raster_ws);
    });

    assert_eq!(projected.len(), 768);
    assert!(sample_color.iter().all(|c| c.is_finite() && *c >= 0.0));
    assert_eq!(raster_ws.rgba_pixels().len(), 96 * 96);
    for (gx, gy) in [(0, 0), (15, 16), (47, 48), (64, 31), (95, 95)] {
        let px = grid.origin_x + (gx as f64) * grid.step_x;
        let py = grid.origin_y + (gy as f64) * grid.step_y;
        let ref_rgb = blend_gaussians(&projected, &Point2::new(px, py));
        let got_rgb = raster_ws.pixel_rgb(gx, gy);
        assert!((got_rgb.x - ref_rgb.x).abs() < 1.0e-7);
        assert!((got_rgb.y - ref_rgb.y).abs() < 1.0e-7);
        assert!((got_rgb.z - ref_rgb.z).abs() < 1.0e-7);
    }
}

fn build_culling_and_heap_test_scene() -> Scene {
    let make = |z: f64, scale: f64, opacity: f64, color: [f64; 3]| Gaussian3D {
        mean: Point3::new(0.0, 0.0, z),
        scale: Vector3::new(scale, scale, scale),
        rotation: UnitQuaternion::identity(),
        opacity,
        color: Vector3::new(color[0], color[1], color[2]),
    };
    Scene {
        gaussians: vec![
            make(-2.0, 0.2, 0.9, [1.0, 0.0, 0.0]), // behind camera -> culled
            make(0.15, 0.2, 0.9, [1.0, 0.0, 0.0]), // inside near plane <= 0.2 -> culled
            make(8.0, 1e-4, 1.5, [0.2, 0.4, 0.8]), // sub-pixel splat stabilized by 0.3 EWA
            make(2.0, 1e-4, 1.5, [0.9, 0.1, 0.1]), // opacity > 1.0 -> clamped to 0.99
            make(5.0, 1e-4, 0.6, [0.1, 0.8, 0.2]),
            make(1.0, 1e-4, 0.8, [0.4, 0.4, 0.9]),
        ],
    }
}

#[test]
fn test_near_plane_culling_max_heap_eviction_ewa_and_alpha_clamp_zero_alloc() {
    use domain_ai::ai::gaussian_splatting::{
        Gaussian2DGradient, MAX_SPLAT_ALPHA, SphericalHarmonics, blend_gaussians_backward_into,
        blend_gaussians_rgba, project_scene_sh_into, rendering::evaluate_gaussian_opacity,
    };

    let scene = build_culling_and_heap_test_scene();
    let cam = SplatCameraProjection {
        view_matrix: Matrix4::identity(),
        focal: (100.0, 100.0),
        scale_multiplier: 1.0,
    };
    let sh_coeffs: Vec<SphericalHarmonics> = scene
        .gaussians
        .iter()
        .map(|g| SphericalHarmonics::from_rgb(g.color))
        .collect();

    // Capacity = 2: max-heap must evict farther splats (5.0, 8.0) and keep closest (1.0, 2.0)
    let mut projected = Vec::with_capacity(2);
    let mut grads = [Gaussian2DGradient::default(); 2];
    let mut rgba = (Vector3::zeros(), 0.0);
    let mut subpixel_alpha = 0.0;
    let mut clamped_alpha = 0.0;

    VerifiedEngine::run_verified(|| {
        project_scene_sh_into(&scene, &sh_coeffs, 3, &cam, &mut projected);
        rgba = blend_gaussians_rgba(&projected, &Point2::new(0.0, 0.0));
        subpixel_alpha = evaluate_gaussian_opacity(&projected[0], &Point2::new(0.5, 0.0));
        clamped_alpha = evaluate_gaussian_opacity(&projected[1], &Point2::new(0.0, 0.0));
        blend_gaussians_backward_into(
            &projected,
            &Point2::new(0.2, -0.1),
            &Vector3::new(0.3, -0.5, 0.2),
            0.1,
            &mut grads,
        );
    });

    assert_eq!(projected.len(), 2);
    assert!((projected[0].depth - 1.0).abs() < 1e-12);
    assert!((projected[1].depth - 2.0).abs() < 1e-12);
    assert!(
        subpixel_alpha > 0.1,
        "0.3 EWA dilation must keep sub-pixel splats continuous"
    );
    assert!((clamped_alpha - MAX_SPLAT_ALPHA).abs() < 1e-12);
    assert!(rgba.1 > 0.9 && rgba.1 <= 1.0);
    assert!(grads.iter().all(|g| g.d_mean.iter().all(|v| v.is_finite())));
}
