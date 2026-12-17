//! Physics, quantum, chaos, medical, MRI, and relativity zero-allocation
//! [`crate::audio::SonificationFrame`] extractors.

pub mod medical;
#[cfg(all(feature = "physics", feature = "engineering"))]
pub mod medical_radar;
pub mod quantum_chaos;
#[cfg(feature = "physics")]
pub mod relativity_astrophysics;
pub mod spin_resonance;

pub use medical::{imrt_delivery_frame, radar_linac_frame, LinacGatePhase};
#[cfg(all(feature = "physics", feature = "engineering"))]
pub use medical_radar::{
    doppler_shift_60ghz_hz, medical_radar_frame, RadarDopplerAudioInput, RADAR_CARRIER_60GHZ_HZ,
};
pub use quantum_chaos::{attractor_frame, bifurcation_frame, quantum_wavepacket_frame};
#[cfg(feature = "physics")]
pub use relativity_astrophysics::{
    galactic_orbits_frame, geodesic_bundle_frame, GeodesicVoiceSample,
};
pub use spin_resonance::{
    bloch_fid_frame, hahn_echo_isochromat_frame, kspace_voxel_ensemble_frame, zeeman_bloch_frame,
};

#[cfg(test)]
mod medical_tests;
#[cfg(test)]
mod quantum_chaos_tests;
#[cfg(test)]
mod spin_resonance_tests;
