//! Integration tests verifying zero dynamic heap allocations across 100 consecutive
//! 2D Verlet wave/plate, Chladni sand particle, and Marching-Squares steps
//! under `VerifiedAllocator::lock_allocations()`.

// [cite:advanced_linear_algebra]

use math_commons::math_kernel::types::flatten_2d_index;
use pure_math::pure_math::analysis::pde::wave_2d::particles_and_contours::DEFAULT_SAND_PARTICLES;
use pure_math::pure_math::analysis::pde::wave_2d::{
    BoundaryMode2D, ChladniSandSystem, DriverConfig2D, MarchingSquares2D, Wave2DMedium,
    Wave2DParams, Wave2DSolver, apply_point_clamp,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

fn build_verified_fixture(
    grid_n: usize,
) -> (
    Wave2DSolver,
    Wave2DParams,
    DriverConfig2D,
    ChladniSandSystem,
) {
    let mut solver = Wave2DSolver::new_unit_square(grid_n);
    apply_point_clamp(&mut solver.wall_mask, grid_n, grid_n, 0.5, 0.5, 2.0);
    solver.inject_gaussian_pulse(0.32, 0.68, 0.06, 0.5);

    let params = Wave2DParams {
        medium: Wave2DMedium::BiharmonicPlate,
        boundary: BoundaryMode2D::Neumann,
        wave_speed: 0.05,
        plate_stiffness: 1.0e-4,
        damping: 0.1,
    };
    let driver = DriverConfig2D {
        enabled: true,
        line_source: false,
        x_norm: 0.25,
        y_norm: 0.35,
        frequency: 14.0,
        amplitude: 30.0,
        radius_cells: 2.0,
    };
    let sand = ChladniSandSystem::new(
        DEFAULT_SAND_PARTICLES,
        0xC41A_D210,
        grid_n,
        grid_n,
        &solver.wall_mask,
    );
    (solver, params, driver, sand)
}

#[test]
fn test_100_wave_sand_and_contour_steps_zero_allocations() {
    let grid_n = 128_usize;
    let (mut solver, params, driver, mut sand) = build_verified_fixture(grid_n);
    let mut contours = MarchingSquares2D::new(8_192);
    let mut detector_line = vec![0.0; grid_n];

    let (seg_count, _metrics) = VerifiedEngine::run_verified(|| {
        let mut latest_segs = 0_usize;
        for _ in 0..100 {
            solver.step_driven(&params, &driver, 2.0e-4, Some(grid_n / 2));
            sand.step(
                solver.energy_field(),
                &solver.wall_mask,
                grid_n,
                grid_n,
                10.0,
                0.25,
                0.08,
            );
            latest_segs = contours
                .extract_zero_contours(
                    solver.modal_field(),
                    &solver.wall_mask,
                    grid_n,
                    grid_n,
                    1.0e-5,
                )
                .len();
            solver.read_detector_profile(grid_n / 2, &mut detector_line);
        }
        latest_segs
    });

    assert!(seg_count > 0);
    assert!(solver.displacement().iter().all(|v| v.is_finite()));
}

#[test]
fn test_fast_metamaterial_effective_courant_and_100_steps_zero_allocations() {
    let grid_n = 128_usize;
    let mut solver = Wave2DSolver::new(grid_n, grid_n, 1.0, 1.0);
    solver.wave_speed_mask[flatten_2d_index(44, grid_n / 2, grid_n)] = 1.0 / 0.6;
    let params = Wave2DParams {
        medium: Wave2DMedium::AcousticWave,
        boundary: BoundaryMode2D::Sponge,
        wave_speed: 1.0,
        plate_stiffness: 0.0,
        damping: 0.002,
    };
    let driver = DriverConfig2D {
        enabled: true,
        line_source: true,
        x_norm: 16.0 / 127.0,
        y_norm: 0.5,
        frequency: 0.14,
        amplitude: 2.8,
        radius_cells: 2.0,
    };

    let ((cfl, total_substeps), _metrics) = VerifiedEngine::run_verified(|| {
        let cfl_now = solver.effective_courant(&params, 0.40);
        let mut sub_sum = 0_usize;
        for _ in 0..100 {
            sub_sum += solver.step_driven(&params, &driver, 0.40, Some(92));
        }
        (cfl_now, sub_sum)
    });

    assert!((cfl - (1.0 / 3.0)).abs() < 1.0e-6);
    assert_eq!(total_substeps, 200);
    assert!(solver.displacement().iter().all(|v| v.is_finite()));
}
