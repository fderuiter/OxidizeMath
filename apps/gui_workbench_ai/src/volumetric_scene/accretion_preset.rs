//! Thin adapter mapping verified relativistic accretion disk specs from `domain_physics`
//! into `domain_ai::ai::gaussian_splatting::Scene` without any peer domain dependency.
// [cite:gaussian_splatting]
// [cite:general_relativity_geodesics]

use oxidizemath::ai::gaussian_splatting::{Gaussian3D, Scene};
use oxidizemath::engine_linalg::{Point3, Quat as UnitQuaternion, Vec3 as Vector3};
use oxidizemath::physics::astrophysics::build_relativistic_accretion_disk_specs;
pub use oxidizemath::physics::astrophysics::ACCRETION_WORLD_RS;

/// Builds a 320-splat ($\le 384$) tilted relativistic accretion disk and coronal ring outside $3 R_s$.
#[oxidizemath::verified_engine::verified]
pub fn build_relativistic_accretion_disk_scene() -> (Scene, Vec<f64>) {
    let specs = build_relativistic_accretion_disk_specs();
    let mut gaussians = Vec::with_capacity(specs.len());
    let mut grads = Vec::with_capacity(specs.len());
    for s in specs {
        let [qx, qy, qz, qw] = s.rotation_xyzw;
        let q_norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
        let rotation = if q_norm > 1e-12 {
            UnitQuaternion::new(qw / q_norm, qx / q_norm, qy / q_norm, qz / q_norm)
        } else {
            UnitQuaternion::identity()
        };
        gaussians.push(Gaussian3D {
            mean: Point3::new(s.mean[0], s.mean[1], s.mean[2]),
            scale: Vector3::new(s.scale[0], s.scale[1], s.scale[2]),
            rotation,
            opacity: s.opacity,
            color: Vector3::new(s.color[0], s.color[1], s.color[2]),
        });
        grads.push(s.grad_magnitude);
    }
    (Scene { gaussians }, grads)
}
