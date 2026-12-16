// [cite:engine_diffeq]
pub use super::symplectic::{GaussLegendre4, ImplicitMidpoint, MAX_FIXED_POINT_ITERS};
use super::traits::{OdeSystem, Solver, VectorOperations};
use core::cell::RefCell;
use engine_diffeq::{EulerStepper, HeunStepper, Rk4Stepper, ScalarWorkspace};

const MAX_ENGINE_STACK_DIM: usize = 16;

struct SliceOdeAdapter<'a, State, S: ?Sized> {
    system: &'a S,
    dim: usize,
    scratch: RefCell<(&'a mut State, &'a mut State)>,
}

impl<State, S> engine_diffeq::OdeSystem<f64> for SliceOdeAdapter<'_, State, S>
where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    fn state_dim(&self) -> usize {
        self.dim
    }

    fn rhs(&self, t: f64, y: &[f64], out: &mut [f64]) {
        let mut guard = self.scratch.borrow_mut();
        let (st_in, st_out) = &mut *guard;
        if let Some(s) = st_in.as_f64_slice_mut() {
            s[..self.dim].copy_from_slice(&y[..self.dim]);
        }
        self.system.derivative_in_place(t, st_in, st_out);
        if let Some(d) = st_out.as_f64_slice() {
            out[..self.dim].copy_from_slice(&d[..self.dim]);
        }
    }
}

/// Shared fallible kernel for fused Runge-Kutta 4th Order stages 1–4.
///
/// Reads `y_n` without mutating it, accumulates stages 1–3 into `y_acc`, and
/// leaves stage 4 derivative `k4` in `k`. Aborts immediately and returns `false`
/// if any of the four stages returns `false`.
#[verified_engine::verified]
fn try_rk4_stages<State, F>(
    mut eval_rhs: F,
    t: f64,
    dt: f64,
    y_n: &State,
    y_acc: &mut State,
    k: &mut State,
    tmp: &mut State,
) -> bool
where
    State: VectorOperations,
    F: FnMut(f64, &State, &mut State) -> bool,
{
    let half_dt = 0.5 * dt;

    // Stage 1: k1 = f(t, y_n); y_acc = y_n + (dt/6)*k1; tmp = y_n + (dt/2)*k1
    if !eval_rhs(t, y_n, k) {
        return false;
    }
    y_acc.rk4_stage1_init(y_n, k, dt / 6.0, tmp, half_dt);

    // Stage 2: k2 = f(t + dt/2, tmp); y_acc += (dt/3)*k2; tmp = y_n + (dt/2)*k2
    if !eval_rhs(t + half_dt, tmp, k) {
        return false;
    }
    y_acc.rk4_stage_accum_prepare(y_n, k, dt / 3.0, tmp, half_dt);

    // Stage 3: k3 = f(t + dt/2, tmp); y_acc += (dt/3)*k3; tmp = y_n + dt*k3
    if !eval_rhs(t + half_dt, tmp, k) {
        return false;
    }
    y_acc.rk4_stage_accum_prepare(y_n, k, dt / 3.0, tmp, dt);

    // Stage 4: k4 = f(t + dt, tmp)
    eval_rhs(t + dt, tmp, k)
}

/// Shared kernel for fused Runge-Kutta 4th Order stages 1–4.
#[verified_engine::verified]
fn rk4_stages<State, S>(
    system: &S,
    t: f64,
    dt: f64,
    y_n: &State,
    y_acc: &mut State,
    k: &mut State,
    tmp: &mut State,
) where
    State: VectorOperations,
    S: OdeSystem<State> + ?Sized,
{
    let _ = try_rk4_stages(
        |tau, stage_state, out| {
            system.derivative_in_place(tau, stage_state, out);
            true
        },
        t,
        dt,
        y_n,
        y_acc,
        k,
        tmp,
    );
}

/// Explicit first-order forward Euler integrator $\mathbf{y}_{n+1} = \mathbf{y}_n + \Delta t\,\mathbf{f}(t_n, \mathbf{y}_n)$.
///
/// Reference: Hairer, Norsett & Wanner (1993), DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Conditionally A-stable inside the unit disk $|1 + \lambda \Delta t| \le 1$; unconditionally unstable for purely imaginary eigenvalues $\lambda = i\omega \neq 0$.
///
/// # Domain of Validity
/// Valid for non-stiff dissipative systems with small time steps $\Delta t < 2 / |\lambda|_{\max}$.
#[derive(Debug, Clone)]
pub struct Euler<State> {
    buffer: State,
    tmp: State,
}

impl<State: Clone> Euler<State> {
    /// Creates a new Euler solver.
    ///
    /// # Arguments
    /// * `example_state` - A reference to a state vector used to determine buffer size/type.
    #[verified_engine::verified]
    pub fn new(example_state: &State) -> Self {
        Self {
            buffer: example_state.clone(),
            tmp: example_state.clone(),
        }
    }
}

impl<State: VectorOperations> Solver<State> for Euler<State> {
    #[verified_engine::verified]
    fn step<S>(&mut self, system: &S, t: f64, state: &mut State, dt: f64)
    where
        S: OdeSystem<State> + ?Sized,
    {
        if dt > 0.0
            && dt.is_finite()
            && let Some(y_slice) = state.as_f64_slice_mut()
            && (1..=MAX_ENGINE_STACK_DIM).contains(&y_slice.len())
            && self.buffer.as_f64_slice().is_some()
        {
            let dim = y_slice.len();
            let mut stage_buf = [0.0_f64; MAX_ENGINE_STACK_DIM];
            let mut ws = ScalarWorkspace::new(&mut stage_buf);
            let adapter = SliceOdeAdapter {
                system,
                dim,
                scratch: RefCell::new((&mut self.tmp, &mut self.buffer)),
            };
            if EulerStepper::new()
                .try_step(&adapter, t, dt, y_slice, &mut ws)
                .is_ok()
            {
                return;
            }
        }
        system.derivative_in_place(t, state, &mut self.buffer);
        state.scale_add(&self.buffer, dt);
    }

    #[verified_engine::verified]
    fn step_from<S>(&mut self, system: &S, t: f64, state: &State, next_state: &mut State, dt: f64)
    where
        S: OdeSystem<State> + ?Sized,
    {
        system.derivative_in_place(t, state, &mut self.buffer);
        next_state.copy_from_scaled(state, &self.buffer, dt);
    }
}

/// Explicit second-order Heun predictor-corrector (RK2) solver $\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{\Delta t}{2}\bigl(\mathbf{k}_1 + \mathbf{f}(t_n + \Delta t, \mathbf{y}_n + \Delta t\,\mathbf{k}_1)\bigr)$.
///
/// Reference: Hairer, Norsett & Wanner (1993), DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Strong-stability-preserving (SSP) 2-stage Runge-Kutta method with stability polynomial $R(z) = 1 + z + z^2/2$ ($|R(z)| \le 1$).
///
/// # Domain of Validity
/// Valid for non-stiff ODEs with $C^2$ solutions and step sizes within $|1 + z + z^2/2| \le 1$.
#[derive(Debug, Clone)]
pub struct Heun<State> {
    k: State,
    tmp: State,
    initial_state: State,
}

impl<State: Clone> Heun<State> {
    /// Creates a new Heun solver.
    ///
    /// # Arguments
    /// * `example_state` - A reference to a state vector used to size scratch buffers.
    #[verified_engine::verified]
    pub fn new(example_state: &State) -> Self {
        Self {
            k: example_state.clone(),
            tmp: example_state.clone(),
            initial_state: example_state.clone(),
        }
    }
}

impl<State: VectorOperations> Solver<State> for Heun<State> {
    #[verified_engine::verified]
    fn step<S>(&mut self, system: &S, t: f64, state: &mut State, dt: f64)
    where
        S: OdeSystem<State> + ?Sized,
    {
        if dt > 0.0
            && dt.is_finite()
            && let Some(y_slice) = state.as_f64_slice_mut()
            && (1..=MAX_ENGINE_STACK_DIM).contains(&y_slice.len())
            && self.k.as_f64_slice().is_some()
        {
            let dim = y_slice.len();
            let mut stage_buf = [0.0_f64; 3 * MAX_ENGINE_STACK_DIM];
            let mut ws = ScalarWorkspace::new(&mut stage_buf);
            let adapter = SliceOdeAdapter {
                system,
                dim,
                scratch: RefCell::new((&mut self.tmp, &mut self.k)),
            };
            if HeunStepper::new()
                .try_step(&adapter, t, dt, y_slice, &mut ws)
                .is_ok()
            {
                return;
            }
        }
        system.derivative_in_place(t, state, &mut self.k);
        self.initial_state
            .rk4_stage1_init(state, &self.k, dt * 0.5, &mut self.tmp, dt);
        system.derivative_in_place(t + dt, &self.tmp, &mut self.k);
        state.copy_from_scaled(&self.initial_state, &self.k, dt * 0.5);
    }

    #[verified_engine::verified]
    fn step_from<S>(&mut self, system: &S, t: f64, state: &State, next_state: &mut State, dt: f64)
    where
        S: OdeSystem<State> + ?Sized,
    {
        system.derivative_in_place(t, state, &mut self.k);
        next_state.rk4_stage1_init(state, &self.k, dt * 0.5, &mut self.tmp, dt);
        system.derivative_in_place(t + dt, &self.tmp, &mut self.k);
        next_state.scale_add(&self.k, dt * 0.5);
    }
}

/// Classical explicit 4-stage 4th-order Runge-Kutta integrator $\mathbf{y}_{n+1} = \mathbf{y}_n + \frac{\Delta t}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$.
///
/// Reference: Hairer, Norsett & Wanner (1993), DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Global truncation error $O(\Delta t^4)$ with stability polynomial $R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24$ covering imaginary-axis modes up to $|\omega \Delta t| \le 2\sqrt{2}$.
///
/// # Domain of Validity
/// Valid for non-stiff $C^4$ dynamical systems where $|\lambda \Delta t| \lesssim 2.78$.
#[derive(Debug, Clone)]
pub struct RungeKutta4<State> {
    k: State,
    tmp: State,
    initial_state: State,
}

impl<State: Clone> RungeKutta4<State> {
    /// Creates a new Runge-Kutta 4 solver.
    ///
    /// # Arguments
    /// * `example_state` - A reference to a state vector used to determine buffer size/type.
    #[verified_engine::verified]
    pub fn new(example_state: &State) -> Self {
        Self {
            k: example_state.clone(),
            tmp: example_state.clone(),
            initial_state: example_state.clone(),
        }
    }
}

impl<State: VectorOperations> RungeKutta4<State> {
    /// Advances `state` by one fused 8-pass RK4 step, writing the result directly into
    /// `next_state` without mutating `state` or performing an extra pre-stage copy.
    #[verified_engine::verified]
    pub fn step_from<S>(
        &mut self,
        system: &S,
        t: f64,
        state: &State,
        next_state: &mut State,
        dt: f64,
    ) where
        S: OdeSystem<State> + ?Sized,
    {
        rk4_stages(system, t, dt, state, next_state, &mut self.k, &mut self.tmp);
        next_state.scale_add(&self.k, dt / 6.0);
    }

    /// Advances `state` by one RK4 step using a fallible stage evaluator, aborting and leaving
    /// `state` unmodified if any stage returns `false`.
    #[verified_engine::verified]
    pub(crate) fn try_step_with<F>(
        &mut self,
        t: f64,
        state: &mut State,
        dt: f64,
        eval_rhs: F,
    ) -> bool
    where
        F: FnMut(f64, &State, &mut State) -> bool,
    {
        if try_rk4_stages(
            eval_rhs,
            t,
            dt,
            state,
            &mut self.initial_state,
            &mut self.k,
            &mut self.tmp,
        ) {
            state.copy_from_scaled(&self.initial_state, &self.k, dt / 6.0);
            true
        } else {
            false
        }
    }
}

impl<State: VectorOperations> Solver<State> for RungeKutta4<State> {
    #[verified_engine::verified]
    fn step<S>(&mut self, system: &S, t: f64, state: &mut State, dt: f64)
    where
        S: OdeSystem<State> + ?Sized,
    {
        if dt > 0.0
            && dt.is_finite()
            && let Some(y_slice) = state.as_f64_slice_mut()
            && (1..=MAX_ENGINE_STACK_DIM).contains(&y_slice.len())
            && self.k.as_f64_slice().is_some()
        {
            let dim = y_slice.len();
            let mut stage_buf = [0.0_f64; 5 * MAX_ENGINE_STACK_DIM];
            let mut ws = ScalarWorkspace::new(&mut stage_buf);
            let adapter = SliceOdeAdapter {
                system,
                dim,
                scratch: RefCell::new((&mut self.tmp, &mut self.k)),
            };
            if Rk4Stepper::new()
                .try_step(&adapter, t, dt, y_slice, &mut ws)
                .is_ok()
            {
                return;
            }
        }
        // Keep `state` read-only as y_n while accumulating stages 1-3 into `self.initial_state`
        rk4_stages(
            system,
            t,
            dt,
            state,
            &mut self.initial_state,
            &mut self.k,
            &mut self.tmp,
        );
        // Pass 8: write y_{n+1} = y_acc + (dt/6) * k4 directly into `state`
        state.copy_from_scaled(&self.initial_state, &self.k, dt / 6.0);
    }

    #[verified_engine::verified]
    fn step_from<S>(&mut self, system: &S, t: f64, state: &State, next_state: &mut State, dt: f64)
    where
        S: OdeSystem<State> + ?Sized,
    {
        rk4_stages(system, t, dt, state, next_state, &mut self.k, &mut self.tmp);
        next_state.scale_add(&self.k, dt / 6.0);
    }
}
