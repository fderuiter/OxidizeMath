//! Example target for isosurface torus.
mod common;
use oxidizemath::cs::geometry::isosurface::{Point3D, VoxelGrid, extract_isosurface};
use std::fmt;
use std::fs::File;
use std::io::Write;

// Simple ANSI color wrapper for better UX
enum Color {
    Cyan,
    Green,
    Yellow,
    Magenta,
    Bold,
    Reset,
}

impl fmt::Display for Color {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let code = match self {
            Color::Cyan => "\x1b[36m",
            Color::Green => "\x1b[32m",
            Color::Yellow => "\x1b[33m",
            Color::Magenta => "\x1b[35m",
            Color::Bold => "\x1b[1m",
            Color::Reset => "\x1b[0m",
        };
        write!(f, "{}", code)
    }
}

fn generate_torus_sdf(
    width: usize,
    height: usize,
    depth: usize,
    major_radius: f32,
    minor_radius: f32,
) -> oxidizemath::error::Result<VoxelGrid> {
    let min_bound = -4.0;
    let max_bound = 4.0;
    let range = max_bound - min_bound;
    let step = range / (width as f32);

    let mut data = Vec::with_capacity(width * height * depth);

    for z in 0..depth {
        let z_coord = min_bound + (z as f32) * step;
        for y in 0..height {
            let y_coord = min_bound + (y as f32) * step;
            for x in 0..width {
                let x_coord = min_bound + (x as f32) * step;
                let len_xy = (x_coord * x_coord + y_coord * y_coord).sqrt();
                let dist =
                    ((len_xy - major_radius).powi(2) + z_coord * z_coord).sqrt() - minor_radius;
                data.push(dist);
            }
        }
    }

    let grid = VoxelGrid::builder()
        .dimensions(width, height, depth)
        .data(data)
        .voxel_size(Point3D::new(step, step, step))
        .origin(Point3D::new(min_bound, min_bound, min_bound))
        .build()?;
    Ok(grid)
}

fn print_torus_banner(dim: usize, major_radius: f32, minor_radius: f32) {
    println!();
    println!("{}🍩 Torus Generator 3000{}", Color::Magenta, Color::Reset);
    println!("{}======================={}", Color::Magenta, Color::Reset);
    println!();
    println!(
        "{}⚙️  Generating Torus Signed Distance Field (SDF)...{}",
        Color::Yellow,
        Color::Reset
    );
    println!(
        "   Dimensions: {}{}x{}x{}{}",
        Color::Bold,
        dim,
        dim,
        dim,
        Color::Reset
    );
    println!(
        "   Radii:      Major={}{:.1}{}, Minor={}{:.1}{}",
        Color::Cyan,
        major_radius,
        Color::Reset,
        Color::Cyan,
        minor_radius,
        Color::Reset
    );
    println!();
}

fn parse_torus_params(io: &common::ExampleIo) -> (usize, f32, f32) {
    let default_dim = if io.smoke { 24 } else { 64 };
    let dim = io
        .input
        .as_ref()
        .and_then(|v| v.get("dim").and_then(serde_json::Value::as_u64))
        .map_or(default_dim, |d| (d as usize).clamp(6, 128));
    let major = io
        .input
        .as_ref()
        .and_then(|v| v.get("major_radius").and_then(serde_json::Value::as_f64))
        .map_or(2.0_f32, |r| r as f32);
    let minor = io
        .input
        .as_ref()
        .and_then(|v| v.get("minor_radius").and_then(serde_json::Value::as_f64))
        .map_or(0.8_f32, |r| r as f32);
    (dim, major, minor)
}

/// This example generates a mesh for a Torus using the Marching Cubes algorithm
/// and exports it to a Wavefront OBJ file.
fn main() -> oxidizemath::error::Result<()> {
    let io = common::ExampleIo::from_args();
    let (dim, major_radius, minor_radius) = parse_torus_params(&io);
    print_torus_banner(dim, major_radius, minor_radius);

    let grid = generate_torus_sdf(dim, dim, dim, major_radius, minor_radius)?;

    println!(
        "{}⛏️  Extracting Isosurface using Marching Cubes...{}",
        Color::Yellow,
        Color::Reset
    );
    let mesh = extract_isosurface(&grid, 0.0)?;
    let triangles = mesh.indices.len() / 3;
    println!(
        "   Generated {}{}{} triangles.",
        Color::Bold,
        triangles,
        Color::Reset
    );
    println!();

    let obj_str = oxidizemath::mesh::export_mesh_to_obj_string(&mesh)?;
    let filename = io
        .output
        .as_ref()
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("obj")))
        .map_or_else(|| "torus.obj".to_string(), |p| p.display().to_string());
    let mut file = File::create(&filename)?;
    file.write_all(obj_str.as_bytes())?;
    if io
        .output
        .as_ref()
        .is_some_and(|p| !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("obj")))
    {
        io.finish(
            "isosurface_torus",
            serde_json::json!({ "dim": dim, "triangles": triangles, "obj_file": filename }),
        );
    }

    println!("{}✅ Success!{}", Color::Green, Color::Reset);
    println!(
        "   Mesh saved to: {}{}{}",
        Color::Cyan,
        filename,
        Color::Reset
    );
    println!("   You can view this file in Blender, MeshLab, or any 3D viewer.");
    println!();

    Ok(())
}
