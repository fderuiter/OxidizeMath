//! Zero-allocation 3D chaotic attractor stereo pan and FM sonification helpers
//! for [`crate::tabs::chaos::attractors::AttractorPlotter`].

use super::{AttractorMode, AttractorPlotter, CompiledFlowJob};
use crate::audio::mappings::attractor_frame;
use crate::audio::SonificationFrame;
use oxidizemath::physics::chaos::lorenz::{LorenzBuilder, LorenzState};

#[inline]
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub(super) fn current_sonification_frame(tool: &AttractorPlotter) -> SonificationFrame {
    if tool.diverged() || !tool.is_finite_state() {
        return SonificationFrame::silent();
    }
    let v = tool.system.state.vec;
    let deriv = match tool.mode {
        AttractorMode::Lorenz => [
            tool.system.sigma * (v.y - v.x),
            v.x * (tool.system.rho - v.z) - v.y,
            v.x * v.y - tool.system.beta * v.z,
        ],
        AttractorMode::Custom => {
            let compiled = tool.flow_bank.active_compiled();
            let (params, len) = tool.flow_bank.inline_params();
            let p = &params[..len];
            [
                compiled[0].eval_3d(v.x, v.y, v.z, p),
                compiled[1].eval_3d(v.x, v.y, v.z, p),
                compiled[2].eval_3d(v.x, v.y, v.z, p),
            ]
        }
    };
    attractor_frame([v.x, v.y, v.z], deriv, false)
}

pub(super) fn render_wav_frames(
    tool: &AttractorPlotter,
    frame_count: usize,
) -> Vec<SonificationFrame> {
    let count = frame_count.max(1);
    if tool.diverged() || !tool.is_finite_state() {
        return vec![SonificationFrame::silent(); count];
    }
    let v = tool.system.state.vec;
    let mut sys = LorenzBuilder::new()
        .sigma(tool.system.sigma)
        .rho(tool.system.rho)
        .beta(tool.system.beta)
        .build(LorenzState::new(v.x, v.y, v.z));
    let dt = tool.dt.clamp(0.001, 0.05);
    let substeps = tool.simulation_speed.clamp(1, super::MAX_SIMULATION_SPEED);
    let custom_job =
        (tool.mode == AttractorMode::Custom).then(|| CompiledFlowJob::from_bank(&tool.flow_bank));
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let mut bad = false;
        for _ in 0..substeps {
            if let Some(ref job) = custom_job {
                sys.state.vec = job.rk4_step(sys.state.vec, dt);
            } else {
                sys.step(dt);
            }
            let sv = sys.state.vec;
            if !sv.x.is_finite() || !sv.y.is_finite() || !sv.z.is_finite() {
                bad = true;
                break;
            }
        }
        let sv = sys.state.vec;
        let deriv = if bad {
            [0.0, 0.0, 0.0]
        } else if let Some(ref job) = custom_job {
            let rhs = job.eval_rhs(sv);
            [rhs.x, rhs.y, rhs.z]
        } else {
            [
                sys.sigma * (sv.y - sv.x),
                sv.x * (sys.rho - sv.z) - sv.y,
                sv.x * sv.y - sys.beta * sv.z,
            ]
        };
        out.push(attractor_frame([sv.x, sv.y, sv.z], deriv, bad));
    }
    out
}
