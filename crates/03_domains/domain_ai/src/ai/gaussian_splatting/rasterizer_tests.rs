//! Unit tests verifying 16x16 tiled rasterizer parity, signed grid steps, culling, and termination.

use super::*;
use crate::ai::gaussian_splatting::rendering::{blend_gaussians, blend_gaussians_rgba};
use engine_linalg::{Mat2 as Matrix2, Point2, Vec3 as Vector3};

fn sample_anisotropic_splats() -> Vec<Gaussian2D> {
    vec![
        Gaussian2D {
            mean: Point2::new(-0.35, 0.25),
            conic: Matrix2::new(-1.8, 0.45, 0.45, -1.2),
            opacity: 0.85,
            color: Vector3::new(0.95, 0.25, 0.15),
            depth: 1.0,
        },
        Gaussian2D {
            mean: Point2::new(0.4, -0.3),
            conic: Matrix2::new(-0.9, -0.35, -0.35, -2.4),
            opacity: 0.72,
            color: Vector3::new(0.15, 0.85, 0.35),
            depth: 2.0,
        },
        Gaussian2D {
            mean: Point2::new(0.05, 0.05),
            conic: Matrix2::new(-3.2, 0.6, 0.6, -1.5),
            opacity: 0.99,
            color: Vector3::new(0.2, 0.35, 0.95),
            depth: 3.0,
        },
        Gaussian2D {
            mean: Point2::new(25.0, -25.0),
            conic: Matrix2::from_diagonal_element(-2.0),
            opacity: 0.9,
            color: Vector3::new(1.0, 1.0, 1.0),
            depth: 4.0,
        },
    ]
}

fn assert_grid_matches_reference(splats: &[Gaussian2D], grid: SplatRasterGrid) {
    let mut ws = SplatRasterWorkspace::new(grid.width, grid.height, splats.len().max(1));
    rasterize_gaussians_into(splats, grid, &mut ws);
    assert_eq!(ws.active_width(), grid.width);
    assert_eq!(ws.active_height(), grid.height);
    assert_eq!(ws.rgba_pixels().len(), grid.pixel_count());

    let mut max_err = 0.0_f64;
    for y in 0..grid.height {
        let py = grid.origin_y + (y as f64) * grid.step_y;
        for x in 0..grid.width {
            let px = grid.origin_x + (x as f64) * grid.step_x;
            let (ref_rgb, ref_a) = blend_gaussians_rgba(splats, &Point2::new(px, py));
            let ref_c = blend_gaussians(splats, &Point2::new(px, py));
            let got = ws.pixel_rgba(x, y);
            let err = (got[0] - ref_rgb.x)
                .abs()
                .max((got[1] - ref_rgb.y).abs())
                .max((got[2] - ref_rgb.z).abs())
                .max((got[3] - ref_a).abs());
            max_err = max_err.max(err);
            assert!((got[0] - ref_c.x).abs() < 1.0e-7);
            assert!((got[1] - ref_c.y).abs() < 1.0e-7);
            assert!((got[2] - ref_c.z).abs() < 1.0e-7);
            assert!((got[3] - ref_a).abs() < 1.0e-7);
        }
    }
    assert!(max_err < 1.0e-7, "max_err = {max_err}");
}

#[test]
#[verified_engine::verified]
fn test_rasterize_parity_positive_and_negative_grid_steps() {
    let splats = sample_anisotropic_splats();
    let pos_grid = SplatRasterGrid {
        width: 37,
        height: 29,
        origin_x: -2.0,
        origin_y: -1.8,
        step_x: 0.11,
        step_y: 0.13,
    };
    assert_grid_matches_reference(&splats, pos_grid);

    let neg_y_grid = SplatRasterGrid::centered_viewport(35, 35, 2.5, 2.5, [0.15, -0.2]);
    assert_grid_matches_reference(&splats, neg_y_grid);

    let neg_both_grid = SplatRasterGrid {
        width: 21,
        height: 19,
        origin_x: 1.8,
        origin_y: 1.6,
        step_x: -0.17,
        step_y: -0.18,
    };
    assert_grid_matches_reference(&splats, neg_both_grid);
}

#[test]
#[verified_engine::verified]
fn test_rasterize_early_ray_termination_and_fallback_conics() {
    let mut splats = Vec::new();
    for i in 0..8 {
        splats.push(Gaussian2D {
            mean: Point2::new(0.0, 0.0),
            conic: Matrix2::from_diagonal_element(-0.8),
            opacity: 0.95,
            color: Vector3::new(0.1 * (i as f64 + 1.0), 0.4, 0.7),
            depth: (i as f64) + 1.0,
        });
    }
    // Degenerate zero conic (non-negative-definite fallback) and invalid NaN splat
    splats.push(Gaussian2D {
        mean: Point2::new(0.0, 0.0),
        conic: Matrix2::zeros(),
        opacity: 0.25,
        color: Vector3::new(0.2, 0.9, 0.3),
        depth: 9.0,
    });
    splats.push(Gaussian2D {
        mean: Point2::new(f64::NAN, 0.0),
        conic: Matrix2::from_diagonal_element(-0.5),
        opacity: 0.8,
        color: Vector3::new(1.0, 0.0, 0.0),
        depth: 10.0,
    });

    let grid = SplatRasterGrid::centered_viewport(24, 24, 1.5, 1.5, [0.0, 0.0]);
    assert_grid_matches_reference(&splats, grid);
}

#[test]
#[verified_engine::verified]
fn test_rasterize_empty_and_invalid_grids_clear_safely() {
    let grid = SplatRasterGrid::centered_viewport(18, 18, 2.0, 2.0, [0.0, 0.0]);
    let mut ws = SplatRasterWorkspace::new(18, 18, 4);
    rasterize_gaussians_into(&[], grid, &mut ws);
    assert_eq!(ws.rgba_pixels().len(), 18 * 18);
    assert!(ws.rgba_pixels().iter().all(|px| *px == [0.0; 4]));
    assert_eq!(ws.pixel_rgb(0, 0), Vector3::zeros());
    assert_eq!(ws.pixel_rgba(99, 99), [0.0; 4]);

    let invalid = SplatRasterGrid {
        width: 0,
        height: 18,
        origin_x: 0.0,
        origin_y: 0.0,
        step_x: 0.1,
        step_y: 0.1,
    };
    rasterize_gaussians_into(&[], invalid, &mut ws);
    assert_eq!(ws.active_width(), 0);
    assert_eq!(ws.active_height(), 0);
    assert!(ws.rgba_pixels().is_empty());

    ws.ensure_capacity(32, 32, 16);
    assert_eq!(ws.max_width(), 32);
    assert_eq!(ws.max_height(), 32);
    assert_eq!(ws.max_splats(), 16);
}

#[test]
#[verified_engine::verified]
fn test_tilted_anisotropic_corner_tile_culling_and_negative_steps() {
    // Strongly tilted 45-degree needle ellipse whose AABB spans multiple tiles
    // while its off-diagonal corners lie outside Q >= -16.
    let needle = Gaussian2D {
        mean: Point2::new(0.0, 0.0),
        conic: Matrix2::new(-5.0, 4.6, 4.6, -5.0),
        opacity: 0.9,
        color: Vector3::new(0.8, 0.4, 0.2),
        depth: 1.0,
    };
    let grid = SplatRasterGrid::centered_viewport(64, 64, 4.0, 4.0, [0.0, 0.0]);
    let rec = prepare_single_splat(&needle, grid).expect("prepared tilted needle");
    assert_eq!(rec.is_neg_def, 1);
    assert_eq!(rec.can_recur, 1);

    let tx0 = (rec.px_x0 as usize) / SPLAT_TILE_DIM;
    let tx1 = (rec.px_x1 as usize) / SPLAT_TILE_DIM;
    let ty0 = (rec.px_y0 as usize) / SPLAT_TILE_DIM;
    let ty1 = (rec.px_y1 as usize) / SPLAT_TILE_DIM;
    let mut aabb_tiles = 0usize;
    let mut kept_tiles = 0usize;
    for ty in ty0..=ty1 {
        for tx in tx0..=tx1 {
            aabb_tiles += 1;
            if tile_intersects_splat_ellipse(&rec, grid, tx, ty) {
                kept_tiles += 1;
            }
        }
    }
    assert!(
        kept_tiles < aabb_tiles,
        "expected corner tiles to be culled: kept={kept_tiles}, aabb={aabb_tiles}"
    );
    assert_grid_matches_reference(std::slice::from_ref(&needle), grid);

    let neg_both = SplatRasterGrid {
        width: 53,
        height: 49,
        origin_x: 3.8,
        origin_y: 3.6,
        step_x: -0.14,
        step_y: -0.15,
    };
    assert_grid_matches_reference(&[needle], neg_both);
}

#[test]
#[verified_engine::verified]
fn test_partial_edge_tiles_and_early_ray_termination_rows() {
    let mut splats = Vec::new();
    for i in 0..10 {
        splats.push(Gaussian2D {
            mean: Point2::new(0.35, -0.25),
            conic: Matrix2::new(-2.2, 0.9, 0.9, -1.8),
            opacity: 0.92,
            color: Vector3::new(0.1 * ((i % 5) as f64 + 1.0), 0.6, 0.3),
            depth: (i as f64) + 1.0,
        });
    }
    // Partial edge tiles: 19x21 (tile_w=3, tile_h=5) and 17x17 (tile_w=1, tile_h=1)
    let grid_partial = SplatRasterGrid {
        width: 19,
        height: 21,
        origin_x: -1.6,
        origin_y: -1.8,
        step_x: 0.18,
        step_y: 0.17,
    };
    assert_grid_matches_reference(&splats, grid_partial);

    let grid_single_px_edge = SplatRasterGrid::centered_viewport(17, 17, 1.8, 1.8, [0.1, -0.1]);
    assert_grid_matches_reference(&splats, grid_single_px_edge);
}
