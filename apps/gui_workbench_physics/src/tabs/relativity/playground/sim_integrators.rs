#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Relativistic Doppler three-velocity helper and polyphonic [`SonificationFrame`] builder
//! for [`GeodesicPlaygroundTool`].

use crate::audio::frame::{SonificationFrame, WaveformPreset};
use crate::audio::mappings::{geodesic_bundle_frame, GeodesicVoiceSample};
use crate::framework::InteractiveToolExt;

use super::sim::MAX_BUNDLE_RAYS;
use super::{GeodesicMode, GeodesicPlaygroundTool};

pub(super) fn build_audio_frame(tool: &GeodesicPlaygroundTool) -> SonificationFrame {
    let mut voices = [GeodesicVoiceSample {
        clock_rate: 0.0,
        source_beta: [0.0; 3],
        line_of_sight: [1.0, 0.0, 0.0],
        magnetic_u_b: 0.0,
        pan: 0.0,
        halted: true,
    }; MAX_BUNDLE_RAYS];
    let count = tool.active_ray_count.clamp(1, MAX_BUNDLE_RAYS);
    let rs = tool.state.scale_radius.max(0.5);
    for (slot, ray) in tool.bundle_rays.iter().take(count).enumerate() {
        if ray.samples.is_empty() {
            continue;
        }
        let idx = tool.state.scrub_index.min(ray.samples.len() - 1);
        let sample = ray.samples[idx];
        let at_end_halted = ray.halted && idx + 1 >= ray.samples.len();
        let proj = tool.state.camera.project(&sample.embed_xyz);
        let r_eff = sample.radial_coord.abs().max(0.5 * rs);
        let audio_clock = match tool.state.mode {
            GeodesicMode::NullPhoton => sample.grav_dilation.clamp(0.05, 1.0),
            GeodesicMode::TimelikeParticle => sample.clock_rate,
        };
        voices[slot] = GeodesicVoiceSample {
            clock_rate: audio_clock,
            source_beta: sample.velocity_beta,
            line_of_sight: [0.85, 0.0, 0.526],
            magnetic_u_b: 4.0 * (rs / r_eff).powi(3),
            pan: (proj[0] / 12.0).clamp(-1.0, 1.0) as f32,
            halted: at_end_halted,
        };
    }
    let waveform = match tool.state.mode {
        GeodesicMode::NullPhoton => WaveformPreset::QuantumModal,
        GeodesicMode::TimelikeParticle => WaveformPreset::FourierWarm,
    };
    geodesic_bundle_frame(&voices[..count], waveform)
}

pub(super) fn sample_geodesic_wav_frames(
    tool: &mut GeodesicPlaygroundTool,
    num_frames: usize,
) -> Vec<SonificationFrame> {
    if !tool.has_finite_parameters() {
        return Vec::new();
    }
    if tool.samples.is_empty() {
        tool.rebuild_trajectory(560);
    }
    let count = num_frames.max(1);
    let len = tool.samples.len();
    let prev_scrub = tool.state.scrub_index;
    let denom = count.saturating_sub(1).max(1);
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        tool.state.scrub_index = if len <= 1 {
            0
        } else {
            (idx * (len - 1)) / denom
        };
        out.push(build_audio_frame(tool).sanitize());
    }
    tool.state.scrub_index = prev_scrub;
    out
}
