//! Solvers for Fluid Dynamics.
//!
//! This module adapts fluid dynamics equations (PDEs) into ODE systems that can be
//! solved using standard integrators like Euler or Runge-Kutta.

use super::analysis::bernoulli_constant;
use super::conservation::{Euler as InviscidEuler, MomentumEquation};
use super::potential_flow::{FlowElement, PotentialFlowField};
use super::types::{FlowState, FluidProperties, SpatialGradients};
use engine_linalg::{Mat3 as Matrix3, Vec2 as Vector2, Vec3 as Vector3};
use engine_pde::{
    BoundaryCondition, PdeError, PoissonMethod, PoissonReport, PoissonSolver, SolverWorkspace,
};
use math_commons::math_kernel::types::flatten_2d_index;
use pure_math::pure_math::analysis::ode::{OdeSystem, Solver, TimeStepper, rk4_step_copy};

/// A Lagrangian particle in a flow field.
///
/// Tracks the state of a fluid element as it moves through space and time.
/// The `OdeSystem` implementation computes the acceleration (change in velocity)
/// based on the provided momentum equation and spatial gradients.
///
/// **Note:** This is a simplified model where spatial gradients are provided externally
/// or assumed constant during the time step. In a full simulation, gradients would be
/// re-evaluated at each step based on the particle's new position relative to neighbors.
pub struct FluidParticleSystem<'a, M: MomentumEquation> {
    /// Fluid properties (density, viscosity).
    pub properties: &'a FluidProperties,
    /// The momentum equation strategy (Navier-Stokes, Euler).
    pub momentum_equation: M,
    /// Spatial gradients at the particle's location.
    pub gradients: SpatialGradients,
    /// External body force acceleration (e.g., gravity).
    pub body_force: Vector3<f64>,
    /// Current state.
    pub state: FlowState,
}

impl<'a, M: MomentumEquation> FluidParticleSystem<'a, M> {
    /// Creates a new fluid particle system.
    #[verified_engine::verified]
    pub fn new(
        properties: &'a FluidProperties,
        momentum_equation: M,
        gradients: SpatialGradients,
        body_force: Vector3<f64>,
        initial_state: FlowState,
    ) -> Self {
        Self {
            properties,
            momentum_equation,
            gradients,
            body_force,
            state: initial_state,
        }
    }

    /// Solves the 2D incompressible pressure-Poisson equation $\nabla^2 p = \text{rhs}$ via
    /// [`PoissonSolver`] and updates `self.state.pressure` and `self.gradients.pressure_gradient`
    /// at `probe_cell = (px, py)`.
    ///
    /// Reference: Chorin (1968), *Numerical Solution of the Navier-Stokes Equations*,
    /// Math. Comp. 22, DOI: 10.1090/S0025-5718-1968-0242392-2.
    ///
    /// # Stability
    /// Uses symmetric positive-definite conjugate-gradient iteration with zero-mean projection
    /// for Neumann/Periodic boundaries and finite central-difference pressure gradient sampling.
    ///
    /// # Domain of Validity
    /// Requires `dims = (nx, ny)` with `nx >= 3`, `ny >= 3`, positive spacings `(dx, dy)`,
    /// `rhs.len() == pressure_field.len() == nx * ny`, and `probe_cell` inside `[1..nx-1, 1..ny-1]`.
    ///
    /// # Example
    ///
    /// ```
    /// # use domain_physics as math_explorer;
    /// use math_explorer::physics::fluid_dynamics::conservation::Euler;
    /// use math_explorer::physics::fluid_dynamics::solver::FluidParticleSystem;
    /// use math_explorer::physics::fluid_dynamics::types::{
    ///     FlowState, FluidProperties, SpatialGradients,
    /// };
    /// use engine_pde::{BoundaryCondition, OwnedByteArena, PoissonSolver};
    /// use engine_linalg::{Mat3 as Matrix3, Vec3 as Vector3};
    ///
    /// let props = FluidProperties::water();
    /// let mut sys = FluidParticleSystem::new(
    ///     &props,
    ///     Euler,
    ///     SpatialGradients::new(Matrix3::zeros(), Vector3::zeros(), Vector3::zeros()),
    ///     Vector3::zeros(),
    ///     FlowState::new(Vector3::zeros(), 0.0),
    /// );
    /// let (nx, ny) = (9, 9);
    /// let mut rhs = vec![0.0_f64; nx * ny];
    /// rhs[4 * nx + 4] = -1.0;
    /// let mut p = vec![0.0_f64; nx * ny];
    /// let mut ws = OwnedByteArena::try_with_capacity(
    ///     4 * nx * ny * core::mem::size_of::<f64>() + 128,
    /// )
    /// .unwrap();
    /// let report = sys
    ///     .project_pressure_2d(
    ///         (nx, ny),
    ///         (0.125, 0.125),
    ///         BoundaryCondition::Dirichlet(0.0),
    ///         &rhs,
    ///         &mut p,
    ///         (4, 4),
    ///         &mut ws.as_arena(),
    ///     )
    ///     .unwrap();
    /// assert!(report.residual_norm < 1e-9);
    /// assert!(sys.state.pressure.is_finite());
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn project_pressure_2d<W: SolverWorkspace + ?Sized>(
        &mut self,
        dims: (usize, usize),
        spacing: (f64, f64),
        boundary: BoundaryCondition,
        rhs: &[f64],
        pressure_field: &mut [f64],
        probe_cell: (usize, usize),
        workspace: &mut W,
    ) -> Result<PoissonReport, PdeError> {
        let (nx, ny) = dims;
        let (dx, dy) = spacing;
        let (px, py) = probe_cell;
        if px == 0 || px + 1 >= nx || py == 0 || py + 1 >= ny {
            return Err(PdeError::InvalidParameter {
                parameter: "probe_cell",
            });
        }
        let solver = PoissonSolver::try_new(PoissonMethod::ConjugateGradient {
            tol: 1e-10,
            max_iters: 400,
        })?;
        let report = solver.solve_2d(rhs, pressure_field, nx, ny, dx, dy, boundary, workspace)?;
        let center_idx = flatten_2d_index(px, py, nx);
        let dp_dx = (pressure_field[flatten_2d_index(px + 1, py, nx)]
            - pressure_field[flatten_2d_index(px - 1, py, nx)])
            / (2.0 * dx);
        let dp_dy = (pressure_field[flatten_2d_index(px, py + 1, nx)]
            - pressure_field[flatten_2d_index(px, py - 1, nx)])
            / (2.0 * dy);
        self.state.pressure = pressure_field[center_idx];
        self.gradients.pressure_gradient = Vector3::new(dp_dx, dp_dy, 0.0);
        Ok(report)
    }
}

impl<'a, M: MomentumEquation> OdeSystem<FlowState> for FluidParticleSystem<'a, M> {
    #[verified_engine::verified]
    fn derivative(&self, _t: f64, state: &FlowState) -> FlowState {
        // Compute acceleration d(velocity)/dt
        let acceleration = self.momentum_equation.acceleration(
            self.properties,
            state,
            &self.gradients,
            self.body_force,
        );

        // Pressure evolution is not modeled here (requires Poisson solver).
        // We return 0 for pressure change, treating it as constant for the ODE step.
        FlowState {
            velocity: acceleration,
            pressure: 0.0,
        }
    }
}

impl<'a, M: MomentumEquation> TimeStepper<FlowState> for FluidParticleSystem<'a, M> {
    #[verified_engine::verified]
    fn get_state(&self) -> &FlowState {
        &self.state
    }

    #[verified_engine::verified]
    fn get_state_mut(&mut self) -> &mut FlowState {
        &mut self.state
    }

    #[verified_engine::verified]
    fn step(&mut self, dt: f64) {
        let t = self.current_time();
        let mut state = self.state;
        rk4_step_copy(self, t, &mut state, dt);
        self.state = state;
        self.advance_time(dt);
    }

    #[verified_engine::verified]
    fn step_with<S: Solver<FlowState>>(&mut self, solver: &mut S, dt: f64) {
        let t = self.current_time();
        let mut state = self.state;
        solver.step(self, t, &mut state, dt);
        self.state = state;
        self.advance_time(dt);
    }
}

/// Instantaneous Lagrangian probe readout coupling [`PotentialFlowField`] with [`FluidParticleSystem`].
#[derive(Debug, Clone, Copy)]
pub struct TracerProbeReadout {
    /// Probe coordinates `(x, y)`.
    pub position: Vector2<f64>,
    /// Local Eulerian velocity `(u, v)`.
    pub velocity: Vector2<f64>,
    /// Material acceleration $D\mathbf{u}/Dt = -\nabla p / \rho$ evaluated via [`InviscidEuler`].
    pub convective_acceleration: Vector2<f64>,
    /// Static pressure $p$ from steady Bernoulli balance relative to freestream.
    pub bernoulli_pressure: f64,
    /// Dimensionless pressure coefficient $C_p = 1 - (|\mathbf{u}| / U_\infty)^2$.
    pub pressure_coefficient: f64,
    /// Predicted next [`FlowState`] after advancing [`FluidParticleSystem`] one `RungeKutta4` step.
    pub predicted_state: FlowState,
}

/// Lagrangian dye tracer advected through a 2D [`PotentialFlowField`] via fourth-order `RungeKutta4`,
/// coupling irrotational kinematics with steady Bernoulli pressure and inviscid Euler acceleration:
/// $$\frac{d\mathbf{x}}{dt} = \mathbf{u}(\mathbf{x}) = \nabla\phi(\mathbf{x}) = \left(\frac{\partial\psi}{\partial y}, -\frac{\partial\psi}{\partial x}\right), \qquad p + \frac{1}{2}\rho|\mathbf{u}|^2 = H_0.$$
///
/// Reference: Batchelor (2000), *An Introduction to Fluid Dynamics*, Cambridge Univ. Press,
/// DOI: 10.1017/CBO9780511800955;
/// [`docs/math_specs/domain_physics.md`](../../../../../../docs/math_specs/domain_physics.md).
///
/// # Stability
/// Halts advection inside singularity exclusion cores (`is_near_singularity`) and clamps speed to
/// `max_speed >= 1e-3`, preventing `RungeKutta4` overshoot near $O(1/r)$ vortex/source poles and
/// $O(1/r^2)$ doublet cores while retaining $O(\Delta t^4)$ accuracy on smooth streamlines.
///
/// # Domain of Validity
/// Models steady, inviscid, incompressible, irrotational 2D potential flow away from point
/// singularities, requiring finite tracer coordinates, finite `dt`, and positive fluid density
/// $\rho > 0$ when evaluating Bernoulli/Euler probe readouts.
pub struct PotentialTracerSystem<'a> {
    /// Underlying potential flow superposition field.
    pub field: &'a PotentialFlowField,
    /// Current 2D tracer position.
    pub position: Vector2<f64>,
    /// Maximum speed clamp guarding singularity cores (`TOLERANCE_HIGH`).
    pub max_speed: f64,
}

impl<'a> PotentialTracerSystem<'a> {
    /// Creates a new Lagrangian tracer at `position` with singularity speed clamp `max_speed`.
    #[verified_engine::verified]
    pub fn new(field: &'a PotentialFlowField, position: Vector2<f64>, max_speed: f64) -> Self {
        Self {
            field,
            position,
            max_speed: max_speed.max(1e-3),
        }
    }

    /// Evaluates velocity at `pos`, clamping magnitude near singularity cores.
    #[verified_engine::verified]
    pub fn clamped_velocity(&self, pos: Vector2<f64>) -> Vector2<f64> {
        if !pos.x.is_finite()
            || !pos.y.is_finite()
            || self.field.is_near_singularity(
                pos.x,
                pos.y,
                math_commons::registry::TOLERANCE_HIGH * 16.0,
            )
        {
            return Vector2::zeros();
        }
        let vel = self.field.velocity(pos.x, pos.y);
        let speed = vel.norm();
        if !speed.is_finite() {
            Vector2::zeros()
        } else if speed > self.max_speed {
            vel * (self.max_speed / speed)
        } else {
            vel
        }
    }

    /// Couples local potential-flow kinematics with [`FluidParticleSystem`] and [`InviscidEuler`].
    #[verified_engine::verified]
    pub fn evaluate_probe(
        &self,
        properties: &FluidProperties,
        freestream_speed: f64,
        freestream_pressure: f64,
        dt: f64,
    ) -> TracerProbeReadout {
        let p = self.position;
        let vel = self.clamped_velocity(p);
        let h = 1e-4;
        let vx_p = self.clamped_velocity(Vector2::new(p.x + h, p.y));
        let vx_m = self.clamped_velocity(Vector2::new(p.x - h, p.y));
        let vy_p = self.clamped_velocity(Vector2::new(p.x, p.y + h));
        let vy_m = self.clamped_velocity(Vector2::new(p.x, p.y - h));
        let du_dx = (vx_p - vx_m) / (2.0 * h);
        let du_dy = (vy_p - vy_m) / (2.0 * h);

        let rho = properties.density();
        let ref_state = FlowState::new(
            Vector3::new(freestream_speed, 0.0, 0.0),
            freestream_pressure,
        );
        let total_head = bernoulli_constant(&ref_state, properties, 0.0, 0.0);
        let static_p = total_head - 0.5 * rho * vel.norm_squared();
        let cp = if freestream_speed.abs() > 1e-6 {
            1.0 - vel.norm_squared() / (freestream_speed * freestream_speed)
        } else {
            0.0
        };

        // Steady inviscid Euler balance: grad(p) = -rho * (u . grad) u
        let conv = Vector2::new(
            vel.x * du_dx.x + vel.y * du_dy.x,
            vel.x * du_dx.y + vel.y * du_dy.y,
        );
        let vel_grad = Matrix3::new(du_dx.x, du_dy.x, 0.0, du_dx.y, du_dy.y, 0.0, 0.0, 0.0, 0.0);
        let p_grad = Vector3::new(-rho * conv.x, -rho * conv.y, 0.0);
        let gradients = SpatialGradients::new(vel_grad, p_grad, Vector3::zeros());
        let state = FlowState::new(Vector3::new(vel.x, vel.y, 0.0), static_p);
        let mut particle = FluidParticleSystem::new(
            properties,
            InviscidEuler,
            gradients,
            Vector3::zeros(),
            state,
        );
        let accel3 = particle.derivative(0.0, &state).velocity;
        if dt.is_finite() && dt.abs() > 0.0 {
            particle.step(dt);
        }

        TracerProbeReadout {
            position: p,
            velocity: vel,
            convective_acceleration: Vector2::new(accel3.x, accel3.y),
            bernoulli_pressure: static_p,
            pressure_coefficient: cp,
            predicted_state: particle.state,
        }
    }
}

impl OdeSystem<Vector2<f64>> for PotentialTracerSystem<'_> {
    #[verified_engine::verified]
    fn derivative(&self, _t: f64, state: &Vector2<f64>) -> Vector2<f64> {
        self.clamped_velocity(*state)
    }
}

impl TimeStepper<Vector2<f64>> for PotentialTracerSystem<'_> {
    #[verified_engine::verified]
    fn get_state(&self) -> &Vector2<f64> {
        &self.position
    }

    #[verified_engine::verified]
    fn get_state_mut(&mut self) -> &mut Vector2<f64> {
        &mut self.position
    }

    #[verified_engine::verified]
    fn step(&mut self, dt: f64) {
        if !dt.is_finite() || dt.abs() < math_commons::registry::TOLERANCE_HIGH {
            return;
        }
        let t = self.current_time();
        let mut pos = self.position;
        rk4_step_copy(self, t, &mut pos, dt);
        self.position = pos;
        self.advance_time(dt);
    }

    #[verified_engine::verified]
    fn step_with<S: Solver<Vector2<f64>>>(&mut self, solver: &mut S, dt: f64) {
        if !dt.is_finite() || dt.abs() < math_commons::registry::TOLERANCE_HIGH {
            return;
        }
        let t = self.current_time();
        let mut pos = self.position;
        solver.step(self, t, &mut pos, dt);
        self.position = pos;
        self.advance_time(dt);
    }
}
