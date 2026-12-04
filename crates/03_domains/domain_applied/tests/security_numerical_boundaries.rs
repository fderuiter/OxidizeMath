//! Tier 5 numerical security suite for `domain_applied`: `checked_mul` overflow, zero/unit
//! dimensions, `NaN`/`±Inf` rejection, and IEEE-754 subnormal stability under `VerifiedEngine::run_verified`.

use domain_applied::applied::isosurface::{
    IsosurfaceWorkspace, Mesh, Point3D, VoxelGrid, extract_capped_isosurface,
    extract_isosurface_into,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_checked_mul_and_voxel_capacity_overflow_rejected() {
    let overflow_grid = VoxelGrid::builder()
        .dimensions(usize::MAX, 2, 2)
        .data(vec![0.0; 8])
        .voxel_size(Point3D::new(1.0, 1.0, 1.0))
        .origin(Point3D::new(0.0, 0.0, 0.0))
        .build();
    assert!(overflow_grid.is_err());

    let short_grid = VoxelGrid::builder()
        .dimensions(4, 4, 4)
        .data(vec![0.0; 16])
        .voxel_size(Point3D::new(1.0, 1.0, 1.0))
        .origin(Point3D::new(0.0, 0.0, 0.0))
        .build();
    assert!(short_grid.is_err());
}

#[test]
#[verified_engine::verified]
fn security_zero_and_unit_grid_dimensions_rejected() {
    let zero_grid = VoxelGrid::builder()
        .dimensions(0, 2, 2)
        .data(Vec::new())
        .voxel_size(Point3D::new(1.0, 1.0, 1.0))
        .origin(Point3D::new(0.0, 0.0, 0.0))
        .build();
    assert!(zero_grid.is_err());

    let unit_grid = VoxelGrid::builder()
        .dimensions(1, 1, 1)
        .data(vec![0.0])
        .voxel_size(Point3D::new(1.0, 1.0, 1.0))
        .origin(Point3D::new(0.0, 0.0, 0.0))
        .build();
    if let Ok(g) = unit_grid {
        assert!(extract_capped_isosurface(&g, 0.0, true, None).is_err());
    }
}

#[test]
#[verified_engine::verified]
fn security_nan_and_infinity_rejected_in_isosurface_and_voxel_grid() {
    let nan_spacing = VoxelGrid::builder()
        .dimensions(2, 2, 2)
        .data(vec![0.0; 8])
        .voxel_size(Point3D::new(f32::NAN, 1.0, 1.0))
        .origin(Point3D::new(0.0, 0.0, 0.0))
        .build();
    assert!(nan_spacing.is_err());

    let valid_grid = VoxelGrid::builder()
        .dimensions(2, 2, 2)
        .data(vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
        .voxel_size(Point3D::new(1.0, 1.0, 1.0))
        .origin(Point3D::new(0.0, 0.0, 0.0))
        .build()
        .expect("valid 2x2x2 voxel grid");
    assert!(extract_capped_isosurface(&valid_grid, f32::NAN, true, None).is_err());
    assert!(extract_capped_isosurface(&valid_grid, f32::INFINITY, true, None).is_err());
}

#[test]
#[verified_engine::verified]
fn security_subnormal_stability_and_zero_heap_allocations() {
    let sub = f32::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let grid = VoxelGrid::builder()
        .dimensions(2, 2, 2)
        .data(vec![-sub, sub, -sub, sub, -sub, sub, -sub, sub])
        .voxel_size(Point3D::new(1.0, 1.0, 1.0))
        .origin(Point3D::new(0.0, 0.0, 0.0))
        .build()
        .expect("subnormal voxel grid");
    let mut ws = IsosurfaceWorkspace::with_locked_capacity(2, 2);
    let mut mesh = Mesh::with_capacity(64, 192);
    // Warm up workspace capacities before locked run.
    extract_isosurface_into(&grid, 0.0, &mut ws, &mut mesh).expect("warmup extraction");

    let (res, metrics) =
        VerifiedEngine::run_verified(|| extract_isosurface_into(&grid, 0.0, &mut ws, &mut mesh));

    assert!(res.is_ok());
    assert!(
        mesh.vertices
            .iter()
            .all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite())
    );
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
