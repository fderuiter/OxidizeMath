//! Pure-math domain zero-allocation [`crate::audio::SonificationFrame`] extractors.

#[cfg(feature = "pure_math")]
pub mod acoustics;
pub mod number_theory;
#[cfg(all(feature = "pure_math", feature = "biology"))]
pub mod surface_morphogenesis;
#[cfg(feature = "pure_math")]
pub mod wave_plate;

#[cfg(feature = "pure_math")]
pub use acoustics::chladni_plate_frame;
pub use number_theory::{
    elliptic_torsion_frame, fractran_register_frame, just_intonation_ratio, prime_chord_frame,
    ulam_spiral_frame, EllipticTorsionSample, UlamPolySample,
};
#[cfg(all(feature = "pure_math", feature = "biology"))]
pub use surface_morphogenesis::surface_morphogenesis_frame;
#[cfg(feature = "pure_math")]
pub use wave_plate::chladni_wave_tank_frame;

#[cfg(all(test, feature = "pure_math"))]
mod acoustics_tests;
#[cfg(all(test, feature = "pure_math"))]
mod chladni_tests;
#[cfg(test)]
mod number_theory_tests;
