//! Shared dynamic volumetric `Scene` builders for `AiTab` and cross-workbench presets.
// [cite:gaussian_splatting]
// [cite:quantum_mechanics]
// [cite:favorite_child]

pub use super::accretion_preset::{build_relativistic_accretion_disk_scene, ACCRETION_WORLD_RS};
use super::{
    extract_voxel_splats_into, extrude_2d_slice_to_3d_voxels, fill_3d_turing_gyroid_slices,
    VolumetricSplatWorkspace, MAX_DYNAMIC_SPLATS,
};
pub use gui_framework::volumetric_scene::SimpleRng;
use oxidizemath::ai::gaussian_splatting::{Gaussian3D, Scene};
use oxidizemath::biology::morphogenesis::{DiffusionCoeff, SchnakenbergKinetics, TuringSystem};
use oxidizemath::cs::geometry::isosurface::{Point3D, VoxelGrid};
use oxidizemath::engine_linalg::{Point3, Quat as UnitQuaternion, Vec3 as Vector3};
use oxidizemath::math_kernel::types::{Dimension, StepSize};
use oxidizemath::physics::quantum::{
    HydrogenicSuperposition3D, OrbitalQuantumNumbers, QuantumFieldObservable,
};
use serde::{Deserialize, Serialize};

type SplatSpec = ([f64; 3], [f64; 3], [f64; 3], f64, [f64; 3], f64);

const CANONICAL_SCENE: [SplatSpec; 8] = [
    (
        [-0.65, 0.45, -0.70],
        [0.28, 0.16, 0.20],
        [0.0, 0.0, 0.45],
        0.90,
        [0.96, 0.32, 0.28],
        0.24,
    ),
    (
        [0.60, 0.42, -0.50],
        [0.18, 0.30, 0.22],
        [0.2, -0.1, -0.55],
        0.86,
        [0.22, 0.82, 0.56],
        0.19,
    ),
    (
        [0.0, -0.15, -1.00],
        [0.36, 0.24, 0.26],
        [0.15, 0.25, 0.10],
        0.82,
        [0.28, 0.58, 0.98],
        0.31,
    ),
    (
        [-0.48, -0.58, -0.10],
        [0.58, 0.32, 0.28],
        [-0.2, 0.1, 0.35],
        0.78,
        [0.95, 0.76, 0.22],
        0.16,
    ),
    (
        [0.55, -0.52, 0.10],
        [0.25, 0.22, 0.20],
        [0.0, 0.2, -0.30],
        0.80,
        [0.78, 0.36, 0.94],
        0.06,
    ),
    (
        [0.02, 0.68, 0.40],
        [0.34, 0.20, 0.24],
        [0.1, -0.15, 0.05],
        0.74,
        [0.20, 0.86, 0.90],
        0.04,
    ),
    (
        [-0.15, 0.08, 0.80],
        [0.65, 0.52, 0.40],
        [0.05, 0.1, -0.20],
        0.52,
        [0.92, 0.46, 0.68],
        0.07,
    ),
    (
        [0.85, 0.82, 1.30],
        [0.22, 0.18, 0.18],
        [0.0, 0.0, 0.0],
        0.02,
        [0.50, 0.55, 0.65],
        0.14,
    ),
];

/// Selectable 3D Gaussian splat scene source shared across `GaussianSplattingTool` and studio views.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VolumetricSplatPreset {
    /// Classic 8-Gaussian benchmark radiance field.
    #[default]
    Canonical,
    /// Dynamic 3D `1s + 2pz` hydrogenic dipole superposition cloud.
    HydrogenDipole1s2pz,
    /// Dynamic 3D `3dz²` polar-cone & equatorial-ring orbital cloud.
    HydrogenCone3dz2,
    /// Dynamic 3D Schnakenberg Turing reaction-diffusion gyroid cloud.
    TuringGyroid3d,
    /// Relativistic Shakura-Sunyaev accretion disk & coronal funnel outside $3 R_s$.
    RelativisticAccretionDisk,
}

impl VolumetricSplatPreset {
    /// Returns `true` when set to the default 8-splat canonical scene.
    #[oxidizemath::verified_engine::verified]
    pub fn is_canonical(&self) -> bool {
        matches!(self, Self::Canonical)
    }

    /// Human-readable label for UI combo boxes.
    pub fn label(self) -> &'static str {
        match self {
            Self::Canonical => "Canonical 8-Splat Radiance",
            Self::HydrogenDipole1s2pz => "Quantum 1s + 2pz Dipole Cloud",
            Self::HydrogenCone3dz2 => "Quantum 3dz² Nodal Cloud",
            Self::TuringGyroid3d => "3D Turing Gyroid Morphogenesis",
            Self::RelativisticAccretionDisk => "Relativistic Accretion Disk (3 R_s ISCO)",
        }
    }

    /// Ordered preset list for UI iteration.
    pub const ALL: [Self; 5] = [
        Self::Canonical,
        Self::HydrogenDipole1s2pz,
        Self::HydrogenCone3dz2,
        Self::TuringGyroid3d,
        Self::RelativisticAccretionDisk,
    ];
}

/// Builds the `(Scene, grad_magnitudes)` pair for any [`VolumetricSplatPreset`], normalized into `[-1.8, 1.8]^3`.
pub fn build_preset_scene_and_gradients(preset: VolumetricSplatPreset) -> (Scene, Vec<f64>) {
    match preset {
        VolumetricSplatPreset::Canonical => build_canonical_scene(),
        VolumetricSplatPreset::HydrogenDipole1s2pz => {
            let a = OrbitalQuantumNumbers::clamped(1, 0, 0);
            let b = OrbitalQuantumNumbers::clamped(2, 1, 0);
            build_orbital_splat_scene(a, b, 0.5, 6.0, 1.75)
        }
        VolumetricSplatPreset::HydrogenCone3dz2 => {
            let a = OrbitalQuantumNumbers::clamped(3, 2, 0);
            let b = OrbitalQuantumNumbers::clamped(3, 2, 0);
            build_orbital_splat_scene(a, b, 0.0, 11.5, 1.75)
        }
        VolumetricSplatPreset::TuringGyroid3d => build_turing_gyroid_splat_scene(20, 1.75),
        VolumetricSplatPreset::RelativisticAccretionDisk => {
            build_relativistic_accretion_disk_scene()
        }
    }
}

fn build_canonical_scene() -> (Scene, Vec<f64>) {
    let mut gaussians = Vec::with_capacity(CANONICAL_SCENE.len());
    let mut grads = Vec::with_capacity(CANONICAL_SCENE.len());
    for &(pos, base_scale, axis_angle, opacity, color, grad_mag) in &CANONICAL_SCENE {
        gaussians.push(Gaussian3D {
            mean: Point3::new(pos[0], pos[1], pos[2]),
            scale: Vector3::new(base_scale[0], base_scale[1], base_scale[2]),
            rotation: {
                let axis = Vector3::new(axis_angle[0], axis_angle[1], axis_angle[2]);
                let angle = axis.norm();
                if angle > 1e-12 {
                    UnitQuaternion::from_axis_angle(axis / angle, angle)
                } else {
                    UnitQuaternion::identity()
                }
            },
            opacity,
            color: Vector3::new(color[0], color[1], color[2]),
        });
        grads.push(grad_mag);
    }
    (Scene { gaussians }, grads)
}

fn build_orbital_splat_scene(
    orb_a: OrbitalQuantumNumbers,
    orb_b: OrbitalQuantumNumbers,
    mix: f64,
    phys_extent: f64,
    target_extent: f64,
) -> (Scene, Vec<f64>) {
    let dim = 22;
    let mut engine = HydrogenicSuperposition3D::new(orb_a, orb_b, dim, dim, phys_extent, 0.1);
    engine.set_superposition(mix, 0.0);
    let mut voxels = vec![0.0_f32; dim * dim * dim];
    engine.write_field_into(QuantumFieldObservable::SignedRealWavefunction, &mut voxels);
    let step = (2.0 * target_extent / ((dim - 1) as f64)) as f32;
    let orig = -(target_extent as f32);
    let grid = VoxelGrid::builder()
        .dimensions(dim, dim, dim)
        .data(voxels)
        .voxel_size(Point3D::new(step, step, step))
        .origin(Point3D::new(orig, orig, orig))
        .build()
        .expect("valid orbital voxel grid");
    let mut ws = VolumetricSplatWorkspace::with_capacity(MAX_DYNAMIC_SPLATS);
    extract_voxel_splats_into(&grid, 1e-4, true, None, &mut ws);
    (ws.scene, ws.grad_magnitudes)
}

/// Seeds a deterministic 3D Schnakenberg gyroid field using [`SimpleRng`] and triply periodic harmonics.
pub fn seed_3d_turing_gyroid(
    sys: &mut TuringSystem<
        2,
        SchnakenbergKinetics,
        oxidizemath::biology::diffusion::FiniteDifference3D,
    >,
    dim: usize,
    a: f64,
    b: f64,
    seed: u64,
) {
    let n = dim * dim * dim;
    let mut u_buf = vec![0.0_f64; n];
    let mut v_buf = vec![0.0_f64; n];
    fill_3d_turing_gyroid_slices(&mut u_buf, &mut v_buf, dim, a, b, seed);
    sys.u_mut()[..n].copy_from_slice(&u_buf);
    sys.v_mut()[..n].copy_from_slice(&v_buf);
    for _ in 0..6 {
        sys.step(0.008);
    }
}

fn build_turing_gyroid_splat_scene(dim: usize, target_extent: f64) -> (Scene, Vec<f64>) {
    let a = 0.10;
    let b = 0.90;
    let mut sys = TuringSystem::new_3d(
        (Dimension(dim), Dimension(dim), Dimension(dim)),
        DiffusionCoeff(1.0),
        DiffusionCoeff(18.0),
        StepSize(1.0),
        SchnakenbergKinetics::new(a, b),
    );
    seed_3d_turing_gyroid(&mut sys, dim, a, b, 0x517C_C1B7_2722_0A95);
    let u_ss = (a + b) as f32;
    let mut voxels = vec![0.0_f32; dim * dim * dim];
    sys.write_activator_f32_into(&mut voxels);
    for v in &mut voxels {
        *v -= u_ss;
    }
    let step = (2.0 * target_extent / ((dim - 1) as f64)) as f32;
    let orig = -(target_extent as f32);
    let grid = VoxelGrid::builder()
        .dimensions(dim, dim, dim)
        .data(voxels)
        .voxel_size(Point3D::new(step, step, step))
        .origin(Point3D::new(orig, orig, orig))
        .build()
        .expect("valid Turing gyroid voxel grid");
    let mut ws = VolumetricSplatWorkspace::with_capacity(MAX_DYNAMIC_SPLATS);
    extract_voxel_splats_into(&grid, 0.05, false, None, &mut ws);
    (ws.scene, ws.grad_magnitudes)
}

/// Converts a 2D `MorphogenesisTab` activator concentration slice into a 3D extruded `Gaussian3D` `Scene`.
pub fn build_scene_from_2d_morphogenesis_slice(
    u_slice: &[f64],
    width: usize,
    height: usize,
) -> Scene {
    if width < 2 || height < 2 || u_slice.len() < width * height {
        return Scene {
            gaussians: Vec::new(),
        };
    }
    let depth = 5usize;
    let data = extrude_2d_slice_to_3d_voxels(u_slice, width, height, depth);
    let sx = 3.2 / ((width - 1) as f32);
    let sy = 3.2 / ((height - 1) as f32);
    let Ok(grid) = VoxelGrid::builder()
        .dimensions(width, height, depth)
        .data(data)
        .voxel_size(Point3D::new(sx, sy, 0.35))
        .origin(Point3D::new(-1.6, -1.6, -0.7))
        .build()
    else {
        return Scene {
            gaussians: Vec::new(),
        };
    };
    let mut ws = VolumetricSplatWorkspace::with_capacity(192);
    extract_voxel_splats_into(&grid, 0.02, false, None, &mut ws);
    ws.scene
}
