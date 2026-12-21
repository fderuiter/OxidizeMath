//! Zero-allocation `#[wasm_bindgen]` SDE and BAOAB Langevin workspace wrapping `engine_diffeq`.
// [cite:engine_diffeq]

use crate::error::WasmSdkError;
use crate::memory::try_alloc_vec;
use engine_diffeq::{
    BaoabLangevinSolver, BaoabParams, Dopri5Stepper, EulerMaruyamaSolver, LangevinSystem,
    OdeSystem, OwnedByteArena, OxidizeRng, SdeSystem, Sdirk2Stepper, StochasticCalculus,
};
use math_commons::math_kernel::types::flatten_2d_index;
use math_scalars::ArenaLayout;
use wasm_bindgen::prelude::*;

/// Maximum state or Wiener dimension supported by `WasmSdeWorkspace`.
pub const MAX_SDE_DIM: usize = 4_096;

struct DiagonalOuSystem {
    dim: usize,
    theta: f64,
    mu: f64,
    sigma: f64,
}

impl SdeSystem<f64> for DiagonalOuSystem {
    fn state_dim(&self) -> usize {
        self.dim
    }

    fn wiener_dim(&self) -> usize {
        self.dim
    }

    fn drift(&self, _t: f64, x: &[f64], out_drift: &mut [f64]) {
        for (y, &xi) in out_drift.iter_mut().zip(x.iter()).take(self.dim) {
            *y = self.theta * (self.mu - xi);
        }
    }

    fn diffusion(&self, _t: f64, _x: &[f64], out_diffusion: &mut [f64]) {
        let n = self.dim;
        out_diffusion[..n * n].fill(0.0);
        for i in 0..n {
            out_diffusion[flatten_2d_index(i, i, n)] = self.sigma;
        }
    }
}

struct GeometricBrownianSystem {
    dim: usize,
    mu: f64,
    sigma: f64,
}

impl SdeSystem<f64> for GeometricBrownianSystem {
    fn state_dim(&self) -> usize {
        self.dim
    }

    fn wiener_dim(&self) -> usize {
        self.dim
    }

    fn drift(&self, _t: f64, x: &[f64], out_drift: &mut [f64]) {
        for (y, &xi) in out_drift.iter_mut().zip(x.iter()).take(self.dim) {
            *y = self.mu * xi;
        }
    }

    fn diffusion(&self, _t: f64, x: &[f64], out_diffusion: &mut [f64]) {
        let n = self.dim;
        out_diffusion[..n * n].fill(0.0);
        for (i, &xi) in x.iter().enumerate().take(n) {
            out_diffusion[flatten_2d_index(i, i, n)] = self.sigma * xi;
        }
    }
}

struct HarmonicPotential {
    dim: usize,
    omega_sq: f64,
}

impl LangevinSystem<f64> for HarmonicPotential {
    fn dim(&self) -> usize {
        self.dim
    }

    fn grad_potential(&self, q: &[f64], out_grad: &mut [f64]) {
        for (g, &qi) in out_grad.iter_mut().zip(q.iter()).take(self.dim) {
            *g = self.omega_sq * qi;
        }
    }
}

/// Reusable zero-allocation stochastic differential equation and BAOAB Langevin workspace.
#[wasm_bindgen]
#[derive(Debug)]
pub struct WasmSdeWorkspace {
    state_dim: usize,
    wiener_dim: usize,
    rng: OxidizeRng,
    scratch: OwnedByteArena,
    state_buf: Vec<f64>,
    momentum_buf: Vec<f64>,
}

#[wasm_bindgen]
impl WasmSdeWorkspace {
    /// Pre-allocates an SDE & Langevin workspace for `(state_dim, wiener_dim)` seeded deterministically.
    #[wasm_bindgen(js_name = tryNew)]
    pub fn try_new(state_dim: usize, wiener_dim: usize, seed: u64) -> Result<Self, WasmSdkError> {
        if state_dim == 0 || wiener_dim == 0 || state_dim > MAX_SDE_DIM || wiener_dim > MAX_SDE_DIM
        {
            return Err(WasmSdkError::invalid_argument(
                "E_SDE_DIM",
                format!(
                    "SDE dimensions ({state_dim}, {wiener_dim}) must be within 1..={MAX_SDE_DIM}"
                ),
                MAX_SDE_DIM,
                state_dim.max(wiener_dim),
            ));
        }
        let strat = EulerMaruyamaSolver::new(StochasticCalculus::Stratonovich);
        let sde_cap = strat.scratch_len(state_dim, wiener_dim);
        let baoab_cap = BaoabLangevinSolver::<f64>::scratch_len(state_dim);
        let mut layout = ArenaLayout::new();
        layout.reserve::<f64>(sde_cap.max(baoab_cap))?;
        let scratch = OwnedByteArena::try_with_capacity(layout.total_bytes())?;
        let state_buf = try_alloc_vec(
            state_dim,
            0.0_f64,
            "E_SDE_ALLOC",
            "Failed to reserve SDE state buffer",
        )?;
        let momentum_buf = try_alloc_vec(
            state_dim,
            0.0_f64,
            "E_SDE_ALLOC",
            "Failed to reserve SDE momentum buffer",
        )?;
        Ok(Self {
            state_dim,
            wiener_dim,
            rng: OxidizeRng::from_seed(seed),
            scratch,
            state_buf,
            momentum_buf,
        })
    }

    /// Reseeds the deterministic `OxidizeRng` stream in place without allocating.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = OxidizeRng::from_seed(seed);
    }

    /// Configured state vector dimension.
    #[wasm_bindgen(js_name = stateDim)]
    #[must_use]
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Byte offset of the internal `state_dim` position/state buffer in WASM linear memory.
    #[wasm_bindgen(js_name = statePtr)]
    #[must_use]
    pub fn state_ptr(&self) -> usize {
        self.state_buf.as_ptr() as usize
    }

    /// Byte offset of the internal `state_dim` momentum buffer in WASM linear memory.
    #[wasm_bindgen(js_name = momentumPtr)]
    #[must_use]
    pub fn momentum_ptr(&self) -> usize {
        self.momentum_buf.as_ptr() as usize
    }

    /// Advances an Itô Ornstein-Uhlenbeck process $dX = \theta(\mu - X)dt + \sigma dW$ in place on `state`.
    #[wasm_bindgen(js_name = stepOu)]
    pub fn step_ou(
        &mut self,
        t: f64,
        dt: f64,
        theta: f64,
        mu: f64,
        sigma: f64,
        state: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        let d = state.len();
        if d == 0 || d > self.state_dim || d > self.wiener_dim {
            return Err(WasmSdkError::invalid_argument(
                "E_SDE_STATE_LEN",
                "state slice length must be within 1..=min(state_dim, wiener_dim)",
                self.state_dim.min(self.wiener_dim),
                d,
            ));
        }
        let sys = DiagonalOuSystem {
            dim: d,
            theta,
            mu,
            sigma,
        };
        let solver = EulerMaruyamaSolver::new(StochasticCalculus::Ito);
        let mut ws = self.scratch.as_arena();
        solver.try_step(&sys, t, dt, state, &mut ws, &mut self.rng)?;
        self.state_buf[..d].copy_from_slice(state);
        Ok(())
    }

    /// Advances geometric Brownian motion $dS = \mu S\,dt + \sigma S\,dW$ (Itô or Stratonovich) in place.
    #[wasm_bindgen(js_name = stepGeometricBrownian)]
    pub fn step_geometric_brownian(
        &mut self,
        t: f64,
        dt: f64,
        mu: f64,
        sigma: f64,
        stratonovich: bool,
        state: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        let d = state.len();
        if d == 0 || d > self.state_dim || d > self.wiener_dim {
            return Err(WasmSdkError::invalid_argument(
                "E_SDE_STATE_LEN",
                "state slice length must be within 1..=min(state_dim, wiener_dim)",
                self.state_dim.min(self.wiener_dim),
                d,
            ));
        }
        let calc = if stratonovich {
            StochasticCalculus::Stratonovich
        } else {
            StochasticCalculus::Ito
        };
        let sys = GeometricBrownianSystem { dim: d, mu, sigma };
        let solver = EulerMaruyamaSolver::new(calc);
        let mut ws = self.scratch.as_arena();
        solver.try_step(&sys, t, dt, state, &mut ws, &mut self.rng)?;
        self.state_buf[..d].copy_from_slice(state);
        Ok(())
    }

    /// Advances underdamped BAOAB Langevin dynamics in a harmonic potential $V(q) = \frac{1}{2}\omega^2 \|q\|^2$.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen(js_name = stepBaoabHarmonic)]
    pub fn step_baoab_harmonic(
        &mut self,
        mass: f64,
        friction: f64,
        temperature: f64,
        dt: f64,
        omega_sq: f64,
        steps: usize,
        q: &mut [f64],
        p: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        let d = q.len();
        if d == 0 || d > self.state_dim || p.len() != d {
            return Err(WasmSdkError::invalid_argument(
                "E_BAOAB_DIM",
                "q and p slices must have matching length within 1..=state_dim",
                self.state_dim,
                p.len(),
            ));
        }
        let solver = BaoabLangevinSolver::try_new(BaoabParams {
            mass,
            friction,
            temperature,
            dt,
        })?;
        let sys = HarmonicPotential { dim: d, omega_sq };
        for _ in 0..steps.max(1) {
            let mut ws = self.scratch.as_arena();
            solver.try_step(&sys, q, p, &mut ws, &mut self.rng)?;
        }
        self.state_buf[..d].copy_from_slice(q);
        self.momentum_buf[..d].copy_from_slice(p);
        Ok(())
    }
}

struct HarmonicOde2d {
    dim: usize,
    omega_sq: f64,
}

impl OdeSystem<f64> for HarmonicOde2d {
    fn state_dim(&self) -> usize {
        self.dim
    }

    fn rhs(&self, _t: f64, y: &[f64], dy_dt: &mut [f64]) {
        let pairs = self.dim / 2;
        for p in 0..pairs {
            let idx = 2 * p;
            dy_dt[idx] = y[idx + 1];
            dy_dt[idx + 1] = -self.omega_sq * y[idx];
        }
    }
}

struct LinearDecayOde {
    dim: usize,
    lambda: f64,
}

impl OdeSystem<f64> for LinearDecayOde {
    fn state_dim(&self) -> usize {
        self.dim
    }

    fn rhs(&self, _t: f64, y: &[f64], dy_dt: &mut [f64]) {
        for (dy, &yi) in dy_dt.iter_mut().zip(y.iter()).take(self.dim) {
            *dy = -self.lambda * yi;
        }
    }
}

/// Reusable zero-allocation deterministic ODE workspace exposing adaptive Dormand-Prince 5(4)
/// and L-stable SDIRK2 integrators from `engine_diffeq`.
#[wasm_bindgen]
#[derive(Debug)]
pub struct WasmOdeWorkspace {
    dim: usize,
    scratch: OwnedByteArena,
    state_buf: Vec<f64>,
}

#[wasm_bindgen]
impl WasmOdeWorkspace {
    /// Pre-allocates a deterministic ODE workspace for state dimension `dim`.
    #[wasm_bindgen(js_name = tryNew)]
    pub fn try_new(dim: usize) -> Result<Self, WasmSdkError> {
        if dim == 0 || dim > MAX_SDE_DIM {
            return Err(WasmSdkError::invalid_argument(
                "E_ODE_DIM",
                format!("ODE dimension {dim} must be within 1..={MAX_SDE_DIM}"),
                MAX_SDE_DIM,
                dim,
            ));
        }
        let dopri_cap = Dopri5Stepper::<f64>::scratch_len(dim);
        let sdirk_cap = Sdirk2Stepper::<f64>::scratch_len(dim);
        let mut layout = ArenaLayout::new();
        layout.reserve::<f64>(dopri_cap.max(sdirk_cap) + 16)?;
        let scratch = OwnedByteArena::try_with_capacity(layout.total_bytes())?;
        let state_buf = try_alloc_vec(
            dim,
            0.0_f64,
            "E_ODE_ALLOC",
            "Failed to reserve ODE state buffer",
        )?;
        Ok(Self {
            dim,
            scratch,
            state_buf,
        })
    }

    /// Configured ODE state dimension.
    #[wasm_bindgen(js_name = dim)]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Byte offset of the internal `dim`-element state buffer in WASM linear memory.
    #[wasm_bindgen(js_name = statePtr)]
    #[must_use]
    pub fn state_ptr(&self) -> usize {
        self.state_buf.as_ptr() as usize
    }

    /// Advances coupled 2D harmonic oscillator pairs using adaptive Dormand-Prince 5(4).
    /// Returns the controller's recommended next step size `dt_next`.
    #[wasm_bindgen(js_name = stepDopri5Harmonic)]
    pub fn step_dopri5_harmonic(
        &mut self,
        omega_sq: f64,
        t: f64,
        dt: f64,
        rtol: f64,
        atol: f64,
        state: &mut [f64],
    ) -> Result<f64, WasmSdkError> {
        let d = state.len();
        if d < 2 || d > self.dim || !d.is_multiple_of(2) {
            return Err(WasmSdkError::invalid_argument(
                "E_ODE_STATE_LEN",
                "Harmonic ODE state slice length must be an even integer within 2..=dim",
                self.dim,
                d,
            ));
        }
        let mut stepper = Dopri5Stepper::try_new(rtol, atol)?;
        let sys = HarmonicOde2d { dim: d, omega_sq };
        let mut ws = self.scratch.as_arena();
        let outcome = stepper.try_step(&sys, t, dt, state, &mut ws)?;
        self.state_buf[..d].copy_from_slice(state);
        Ok(outcome.dt_next)
    }

    /// Advances stiff linear decay $y' = -\lambda y$ using L-stable 2-stage SDIRK2.
    #[wasm_bindgen(js_name = stepSdirk2Decay)]
    pub fn step_sdirk2_decay(
        &mut self,
        lambda: f64,
        t: f64,
        dt: f64,
        state: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        let d = state.len();
        if d == 0 || d > self.dim {
            return Err(WasmSdkError::invalid_argument(
                "E_ODE_STATE_LEN",
                "ODE state slice length must be within 1..=dim",
                self.dim,
                d,
            ));
        }
        let stepper = Sdirk2Stepper::try_new(1e-10, 12)?;
        let sys = LinearDecayOde { dim: d, lambda };
        let mut ws = self.scratch.as_arena();
        stepper.try_step(&sys, t, dt, state, &mut ws)?;
        self.state_buf[..d].copy_from_slice(state);
        Ok(())
    }
}

impl WasmOdeWorkspace {
    /// Immutable Rust slice view of the internal ODE state buffer.
    #[must_use]
    pub fn state_slice(&self) -> &[f64] {
        &self.state_buf
    }
}
