use super::*;
use oxidize_core::mesh::{Mesh, Point3D};

#[test]
fn test_volumetric_wgsl_emitters() {
    let turing = emit_turing_3d_compute_wgsl(&Turing3DComputeSpec {
        grid_resolution: 32,
        dt: 0.01,
        du: 0.16,
        dv: 0.08,
        rate_a: 0.1,
        rate_b: 0.9,
    });
    assert!(turing.contains("@compute @workgroup_size(4, 4, 4)"));
    assert!(turing.contains("TuringParams"));

    let quantum = emit_quantum_3d_compute_wgsl(&Quantum3DComputeSpec {
        grid_resolution: 24,
        extent: 12.0,
        probability_density: true,
        state_1: [2, 1, 0],
        state_2: [3, 2, 1],
    });
    assert!(quantum.contains("OrbitalParams"));
    assert!(quantum.contains("DEFAULT_PROB_MODE: u32 = 1u"));

    let implicit = emit_implicit_cad_compute_wgsl(&ImplicitCadComputeSpec {
        expr: "x^2 + y^2 + z^2 - 1.0",
        level: 0.0,
        closure: VolumetricClosureMode::HalfSpaceSolid,
        wall_thickness: 0.2,
        grid_resolution: 16,
        x_bounds: [-2.0, 2.0],
        y_bounds: [-2.0, 2.0],
        z_bounds: [-2.0, 2.0],
        params: vec![],
    })
    .expect("implicit wgsl");
    assert!(implicit.contains("@compute"));

    let frag = build_volumetric_fragment_wgsl(&VolumetricFragmentSpec {
        grid_resolution: 32,
        iso_threshold: 0.15,
        viewport_extent: VOLUMETRIC_STUDIO_VIEWPORT_EXTENT,
        source_label: "Quantum",
    });
    assert!(frag.contains("@fragment"));
}

#[test]
fn test_volumetric_mesh_ops_and_radial_nodes() {
    let mut dst = Mesh::new();
    let src = Mesh {
        vertices: vec![
            Point3D::new(0.0, 0.0, 0.0),
            Point3D::new(1.0, 0.0, 0.0),
            Point3D::new(0.0, 1.0, 0.0),
        ],
        normals: vec![Point3D::new(0.0, 0.0, 1.0); 3],
        indices: vec![0, 1, 2],
    };
    let mut colors = Vec::new();
    append_colored_mesh_component(&src, POS_LOW_RGB, POS_HIGH_RGB, 2.5, &mut dst, &mut colors);
    assert_eq!(dst.vertices.len(), 3);
    assert_eq!(colors.len(), 3);
    assert_eq!(count_radial_nodes_1d(&[1.0, 0.2, -0.5, -0.1, 0.4], 1e-5), 2);
}
