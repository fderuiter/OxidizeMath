//! Example target for bench gaussian.
#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]
mod common;
use oxidizemath::ai::gaussian_splatting::{
    Gaussian2D, SplatRasterGrid, SplatRasterWorkspace, rasterize_gaussians_into,
};
use oxidizemath::engine_linalg::{Mat2 as Matrix2, Point2, Vec3 as Vector3};
use std::time::Instant;

fn main() {
    let io = common::ExampleIo::from_args();
    let smoke = std::env::var("MATH_EXPLORER_SMOKE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let (num_gaussians, width, height, frames) = if smoke {
        (16, 16, 16, 2)
    } else {
        (100, 100, 100, 100)
    };
    let mut gaussians = Vec::with_capacity(num_gaussians);

    // Create gaussians
    // We use identity covariance for simplicity as it's invertible.
    for i in 0..num_gaussians {
        gaussians.push(Gaussian2D {
            mean: Point2::new((i as f64) % 10.0, (i as f64) / 10.0),
            conic: Matrix2::from_diagonal_element(-0.5),
            opacity: 0.5,
            color: Vector3::new(1.0, 0.0, 0.0),
            depth: 1.0,
        });
    }

    let grid = SplatRasterGrid {
        width,
        height,
        origin_x: 0.0,
        origin_y: 0.0,
        step_x: 0.1,
        step_y: 0.1,
    };
    let mut workspace = SplatRasterWorkspace::new(width, height, num_gaussians);

    let start = Instant::now();

    let mut black_hole: Vector3<f64> = Vector3::zeros();

    for _ in 0..frames {
        rasterize_gaussians_into(&gaussians, grid, &mut workspace);
        for px in workspace.rgba_pixels() {
            black_hole.x += px[0];
            black_hole.y += px[1];
            black_hole.z += px[2];
        }
    }

    let duration = start.elapsed();
    println!("Time: {:?}", duration);
    // Prevent optimization
    if black_hole.x > 1e9 {
        println!("Overflow");
    }
    io.finish("bench_gaussian", serde_json::json!({ "status": "ok" }));
}
