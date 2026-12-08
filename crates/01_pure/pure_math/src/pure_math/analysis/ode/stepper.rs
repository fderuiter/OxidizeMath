use super::traits::{OdeSystem, Solver, SolverExt, VectorOperations};

/// Trait for autonomous initial-value ODE systems $\dot{y} = f(t, y)$ that advance state in time.
///
/// Abstracts single-step propagation (`step` defaulting to classical [`RungeKutta4`](super::solvers::RungeKutta4)
/// and `step_with` for caller-selected [`Solver`] strategies).
/// Reference: Hairer, Nørsett, & Wanner (1993), *Solving Ordinary Differential Equations I*,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Default `step` inherits classical RK4 absolute stability ($|1 + z + z^2/2 + z^3/6 + z^4/24| \le 1$,
/// requiring $|h\lambda| \lesssim 2.785$ along the negative real axis).
///
/// # Domain of Validity
/// Requires locally Lipschitz right-hand side `f(t, y)` and finite step size `dt` within the
/// stability region of the active [`Solver`].
pub trait TimeStepper<State: VectorOperations>: OdeSystem<State> {
    /// Returns a reference to the current state.
    #[verified_engine::verified]
    fn get_state(&self) -> &State;

    /// Returns a mutable reference to the current state.
    #[verified_engine::verified]
    fn get_state_mut(&mut self) -> &mut State;

    /// Returns the current simulation clock $t$ passed to `OdeSystem::derivative(t, state)`.
    #[verified_engine::verified]
    fn current_time(&self) -> f64 {
        0.0
    }

    /// Advances the simulation clock by `dt` after a time step completes.
    #[verified_engine::verified]
    fn advance_time(&mut self, _dt: f64) {}

    /// Advances the system by `dt` using a default strategy.
    ///
    /// The default implementation uses Runge-Kutta 4 (RK4).
    #[verified_engine::verified]
    fn step(&mut self, dt: f64) {
        use super::solvers::RungeKutta4;
        use super::traits::SolverExt;
        let t = self.current_time();
        let mut solver = RungeKutta4::new(self.get_state());
        let new_state = solver.solve(self, t, self.get_state(), dt);
        *self.get_state_mut() = new_state;
        self.advance_time(dt);
    }

    /// Advances the system by `dt` using a provided solver.
    fn step_with<S: Solver<State>>(&mut self, solver: &mut S, dt: f64) {
        let t = self.current_time();
        let current_state = self.get_state().clone();
        let new_state = solver.solve(self, t, &current_state, dt);
        *self.get_state_mut() = new_state;
        self.advance_time(dt);
    }
}

/// Extension trait for [`TimeStepper`] systems $\dot{\mathbf{y}} = \mathbf{f}(t, \mathbf{y})$
/// whose dynamics and state reside in disjoint fields.
///
/// Enables zero-allocation, in-place stepping $\mathbf{y}_{n+1} = \Phi_{\Delta t}(t_n, \mathbf{y}_n)$
/// with external [`Solver`] instances for heap-backed state vectors (such as
/// [`VecState`](super::state::VecState) or `DVector<f64>`) without cloning.
/// Reference: Hairer, Nørsett, & Wanner (1993), *Solving Ordinary Differential Equations I*,
/// DOI: 10.1007/978-3-540-78862-1; [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Inherits the absolute stability region $\mathcal{S}$ of the caller-supplied [`Solver`]
/// (e.g., $|1 + z + z^2/2 + z^3/6 + z^4/24| \le 1$ for classical RK4).
///
/// # Domain of Validity
/// Requires locally Lipschitz dynamics $\mathbf{f}(t, \mathbf{y})$, disjoint storage for dynamics
/// and state, and finite step size $\Delta t$ within the active solver's stability limit.
pub trait SplitTimeStepper<State: VectorOperations>: TimeStepper<State> {
    /// Disjoint dynamics component implementing [`OdeSystem<State>`].
    type Dynamics: OdeSystem<State>;

    /// Returns simultaneous immutable access to the dynamics and mutable access to the state.
    #[verified_engine::verified]
    fn split_dynamics_and_state(&mut self) -> (&Self::Dynamics, &mut State);

    /// Advances the system in-place using `solver` with zero state clones or heap allocations.
    #[verified_engine::verified]
    fn step_split_with<S: Solver<State>>(&mut self, solver: &mut S, dt: f64) {
        let t = self.current_time();
        let (dynamics, state) = self.split_dynamics_and_state();
        solver.step(dynamics, t, state, dt);
        self.advance_time(dt);
    }
}

/// Advances a stack-resident `Copy` state by one classical 4th-order Runge-Kutta step in place
/// using only stack scratch variables (zero heap allocations).
#[verified_engine::verified]
pub fn rk4_step_copy<State, S>(system: &S, t: f64, state: &mut State, dt: f64)
where
    State: VectorOperations + Copy,
    S: OdeSystem<State> + ?Sized,
{
    let y_n = *state;
    let mut k = y_n;
    let mut tmp = y_n;
    let mut y_acc = y_n;
    let half_dt = 0.5 * dt;

    system.derivative_in_place(t, &y_n, &mut k);
    y_acc.rk4_stage1_init(&y_n, &k, dt / 6.0, &mut tmp, half_dt);

    system.derivative_in_place(t + half_dt, &tmp, &mut k);
    y_acc.rk4_stage_accum_prepare(&y_n, &k, dt / 3.0, &mut tmp, half_dt);

    system.derivative_in_place(t + half_dt, &tmp, &mut k);
    y_acc.rk4_stage_accum_prepare(&y_n, &k, dt / 3.0, &mut tmp, dt);

    system.derivative_in_place(t + dt, &tmp, &mut k);
    state.copy_from_scaled(&y_acc, &k, dt / 6.0);
}
