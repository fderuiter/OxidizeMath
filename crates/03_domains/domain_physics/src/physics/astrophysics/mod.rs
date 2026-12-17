//! # Astrophysics & Dwarf Galaxy Dynamics
//!
//! Empirical dwarf-galaxy regressions from Tillaboev, Tadjibaev & Otojanova (2025)
//! (`tillaboev2025`), radially decomposed baryonic and dark-matter (`NfwCusp`,
//! `BurkertCore`) circular rotation curves, closed-form gravitational thin-lens
//! shear Jacobians (`lensing`, `halo_lensing`), zero-allocation kick-drift-kick
//! symplectic planar disk and Paczyński-Wiita relativistic orbits (`orbits`,
//! `paczynski_wiita`), and planar 3-body gravitational choreographies (`nbody`).

/// Relativistic Shakura-Sunyaev accretion disk splat specs and Keplerian beaming weights.
pub mod accretion_disk;
pub mod galaxies;
pub mod halo_lensing;
pub mod lensing;
pub mod nbody;
pub mod orbits;
mod orbits_slingshot;
pub mod paczynski_wiita;
pub mod rotation_curves;

pub use accretion_disk::{
    ACCRETION_WORLD_RS, AccretionSplatSpec, build_relativistic_accretion_disk_specs,
    compute_splat_beaming_weight_rs,
};

pub use galaxies::{
    GalaxyModel, GeneralIrregular, Magnitude, Mpc, Redshift, SolarMassLog, TypeCode10,
    TypeCode95To99,
};
pub use lensing::{
    EINSTEIN_SEPARATION_REL_FLOOR, JACOBIAN_EIGEN_FLOOR, SchwarzschildDualImages,
    SchwarzschildLensImage, ThinLensSample, axisymmetric_lens_jacobian, clamp_einstein_separation,
    halo_lens_deflection_and_jacobian, halo_thin_lens_sample, sample_halo_lensing_into,
    schwarzschild_deflection_angle_rs, schwarzschild_thin_lens_images_rs,
    tangential_critical_radius_kpc,
};
pub use orbits::{
    GalacticDiskSystem, KPC_PER_MYR_PER_KMS, OrbitParticleKind, OrbitPopulationConfig,
    OrbitalInvariants, OrbitalState, SECONDS_PER_MYR, SLINGSHOT_RING_CAPACITY, planar_acceleration,
};
pub use paczynski_wiita::{
    CentralBlackHoleConfig, HORIZON_CLEARANCE_FACTOR, MAX_RELATIVISTIC_BETA,
    RelativisticBeamingSample, evaluate_relativistic_beaming_rs, is_captured_at_isco,
    paczynski_wiita_acceleration_kpc, paczynski_wiita_circular_speed_kms,
    paczynski_wiita_potential_kpc, validate_christoffel_radial_connection_rs,
};
pub use rotation_curves::{
    BaryonicDiskConfig, DwarfMorphology, G_KPC_KMS2_PER_SOLAR_MASS, HaloProfile, METERS_PER_KPC,
    MIN_GALACTOCENTRIC_RADIUS_KPC, TillaboevScalingSummary, VelocityDecomposition,
    baryons_from_absolute_magnitude, baryons_from_distance, clamp_radius_kpc,
    decompose_rotation_curve, sample_rotation_curve_into, total_gravitational_potential,
};

// [cite:dwarf_galaxy_empirical_dependencies]

use pure_math::theory_verification;

theory_verification!(
    module = "astrophysics",
    constants = {
        V_DISK_KMS = 30.0;
        V_GAS_KMS = 40.0;
        V_HALO_KMS = 120.0;
        EXPECTED_V_CIRC_KMS = 130.0;
    },
    test = {
        use approx::assert_relative_eq;
        let v_circ =
            (V_DISK_KMS * V_DISK_KMS + V_GAS_KMS * V_GAS_KMS + V_HALO_KMS * V_HALO_KMS).sqrt();
        assert_relative_eq!(
            v_circ,
            EXPECTED_V_CIRC_KMS,
            epsilon = math_commons::registry::TOLERANCE_FAST
        );
    }
);
