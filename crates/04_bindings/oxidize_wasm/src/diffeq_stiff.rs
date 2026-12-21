//! Feature-gated (`stiff-ode`) `#[wasm_bindgen]` BDF (orders 1–5) and Hermite/Brent event
//! detection entry points wrapping `engine_diffeq`.
// [cite:engine_diffeq]

use crate::diffeq::MAX_SDE_DIM;
use crate::error::WasmSdkError;
use crate::memory::try_alloc_vec;
use engine_diffeq::{
    BdfStepper, EventDetector, EventDirection, EventFunction, MAX_BDF_ORDER, OdeSystem,
    OwnedByteArena, try_hermite_interpolate,
};
use math_scalars::ArenaLayout;
use wasm_bindgen::prelude::*;

struct StiffLinearDecayOde {
    dim: usize,
    lambda: f64,
}

impl OdeSystem<f64> for StiffLinearDecayOde {
    fn state_dim(&self) -> usize {
        self.dim
    }

    fn rhs(&self, _t: f64, y: &[f64], dy_dt: &mut [f64]) {
        for (dy, &yi) in dy_dt.iter_mut().zip(y.iter()).take(self.dim) {
            *dy = -self.lambda * yi;
        }
    }
}

struct ThresholdEvent {
    component: usize,
    threshold: f64,
}

impl EventFunction<f64> for ThresholdEvent {
    fn eval(&self, _t: f64, y: &[f64]) -> f64 {
        y[self.component] - self.threshold
    }
}

/// Optional feature-gated (`stiff-ode`) WebAssembly workspace exposing stiff Nordsieck BDF1–BDF5
/// stepping and Hermite/Brent zero-crossing event detection from `engine_diffeq`.
#[wasm_bindgen]
#[derive(Debug)]
pub struct WasmStiffOdeWorkspace {
    dim: usize,
    max_order: usize,
    stepper: BdfStepper<f64>,
    history: Vec<f64>,
    scratch: OwnedByteArena,
    state_buf: Vec<f64>,
}

#[wasm_bindgen]
impl WasmStiffOdeWorkspace {
    /// Pre-allocates a stiff BDF/event workspace for `dim` and `max_order` (`1..=5`).
    #[wasm_bindgen(js_name = tryNew)]
    pub fn try_new(dim: usize, max_order: usize) -> Result<Self, WasmSdkError> {
        if dim == 0 || dim > MAX_SDE_DIM {
            return Err(WasmSdkError::invalid_argument(
                "E_STIFF_ODE_DIM",
                format!("ODE dimension {dim} must be within 1..={MAX_SDE_DIM}"),
                MAX_SDE_DIM,
                dim,
            ));
        }
        if max_order == 0 || max_order > MAX_BDF_ORDER {
            return Err(WasmSdkError::invalid_argument(
                "E_BDF_ORDER",
                format!("BDF max_order {max_order} must be within 1..={MAX_BDF_ORDER}"),
                MAX_BDF_ORDER,
                max_order,
            ));
        }
        let stepper = BdfStepper::try_new(max_order, 1e-10, 12)?;
        let cap = BdfStepper::<f64>::scratch_len(dim).max(EventDetector::<f64>::scratch_len(dim));
        let mut layout = ArenaLayout::new();
        layout.reserve::<f64>(cap + 16)?;
        let scratch = OwnedByteArena::try_with_capacity(layout.total_bytes())?;
        let history = try_alloc_vec(
            BdfStepper::<f64>::history_len(dim, max_order),
            0.0_f64,
            "E_STIFF_ODE_ALLOC",
            "Failed to reserve BDF Nordsieck history buffer",
        )?;
        let state_buf = try_alloc_vec(
            dim,
            0.0_f64,
            "E_STIFF_ODE_ALLOC",
            "Failed to reserve stiff ODE state buffer",
        )?;
        Ok(Self {
            dim,
            max_order,
            stepper,
            history,
            scratch,
            state_buf,
        })
    }

    /// Configured state dimension.
    #[wasm_bindgen(js_name = dim)]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Active BDF integration order (`1..=max_order`).
    #[wasm_bindgen(js_name = activeOrder)]
    #[must_use]
    pub fn active_order(&self) -> usize {
        self.stepper.order()
    }

    /// Resets the internal Nordsieck history so the next step restarts at BDF1.
    #[wasm_bindgen(js_name = resetHistory)]
    pub fn reset_history(&mut self) {
        self.stepper.reset();
        self.history.fill(0.0);
    }

    /// Advances stiff linear decay $y' = -\lambda y$ by `dt` using Nordsieck BDF (orders 1–5).
    /// Returns the scaled local error norm.
    #[wasm_bindgen(js_name = stepBdfDecay)]
    pub fn step_bdf_decay(
        &mut self,
        lambda: f64,
        t: f64,
        dt: f64,
        state: &mut [f64],
    ) -> Result<f64, WasmSdkError> {
        let d = state.len();
        if d == 0 || d > self.dim {
            return Err(WasmSdkError::invalid_argument(
                "E_STIFF_ODE_STATE_LEN",
                "ODE state slice length must be within 1..=dim",
                self.dim,
                d,
            ));
        }
        let sys = StiffLinearDecayOde { dim: d, lambda };
        let hist_len = BdfStepper::<f64>::history_len(d, self.max_order);
        let mut ws = self.scratch.as_arena();
        let outcome =
            self.stepper
                .try_step(&sys, t, dt, state, &mut self.history[..hist_len], &mut ws)?;
        self.state_buf[..d].copy_from_slice(state);
        Ok(outcome.error_norm)
    }

    /// Locates the first zero crossing of `y[component] - threshold = 0` on `[t0, t0 + dt]`
    /// using Brent's method over cubic Hermite dense output.
    /// Returns `Some(t_event)` and writes the interpolated state into `out_state`, or `None` if uncrossed.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = detectThresholdEvent)]
    pub fn detect_threshold_event(
        &mut self,
        t0: f64,
        dt: f64,
        y0: &[f64],
        f0: &[f64],
        y1: &[f64],
        f1: &[f64],
        component: usize,
        threshold: f64,
        tol: f64,
        out_state: &mut [f64],
    ) -> Result<Option<f64>, WasmSdkError> {
        let d = y0.len();
        if d == 0 || d > self.dim || component >= d {
            return Err(WasmSdkError::invalid_argument(
                "E_EVENT_COMPONENT",
                "component index must be < y0.len() <= dim",
                d.saturating_sub(1),
                component,
            ));
        }
        let detector = EventDetector::try_new(tol, 64, EventDirection::Both)?;
        let ev = ThresholdEvent {
            component,
            threshold,
        };
        let mut ws = self.scratch.as_arena();
        let loc = detector.try_detect_event(&ev, t0, dt, y0, f0, y1, f1, out_state, &mut ws)?;
        if let Some(found) = loc {
            // Re-verify Hermite continuity into internal state buffer.
            try_hermite_interpolate(y0, f0, y1, f1, dt, found.theta, &mut self.state_buf[..d])?;
            Ok(Some(found.t))
        } else {
            Ok(None)
        }
    }
}
