// [cite:pure_math]
use super::strategies::MatrixPayoff;
use super::traits::{FitnessStrategy, GameTheoryError};
use crate::pure_math::analysis::ode::{OdeSystem, RungeKutta4, Solver};
use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Continuous-time evolutionary game ODE system governed by **Replicator Dynamics**.
///
/// Evolves strategy frequencies $\mathbf{x}(t) \in \Delta^{n-1}$ according to excess fitness over the
/// population mean $\bar{f}(\mathbf{x}) = \mathbf{x}^\top \mathbf{f}(\mathbf{x})$:
///
/// $$\dot{x}_i = x_i \left( f_i(\mathbf{x}) - \bar{f}(\mathbf{x}) \right), \quad \bar{f}(\mathbf{x}) = \sum_{j=1}^{n} x_j f_j(\mathbf{x})$$
///
/// Reference: Taylor & Jonker (1978), *Math. Biosci.* 40(1–2), 145–156, DOI: 10.1016/0025-5564(78)90077-9; see
/// [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// The probability simplex $\Delta^{n-1} = \{\mathbf{x} \ge 0 : \sum_i x_i = 1\}$ and its faces are
/// forward-invariant; explicit RK4 stepping re-normalizes $\sum_i x_i = 1$ when rounding drift exceeds
/// `TOLERANCE_STANDARD` and caps total steps at `200_000`.
///
/// # Domain of Validity
/// Non-negative population vector $\mathbf{x} \in \Delta^{n-1}$ summing to $1$ with finite fitness
/// evaluations and positive finite `time_horizon` and `dt`.
pub struct ReplicatorDynamics<S: FitnessStrategy = MatrixPayoff> {
    strategy: S,
}

impl ReplicatorDynamics<MatrixPayoff> {
    /// Creates a [`ReplicatorDynamics`] system backed by a linear [`MatrixPayoff`] matrix $\mathbf{A}$.
    ///
    /// # Errors
    /// Returns [`GameTheoryError::NonSquarePayoffMatrix`] if `payoff_matrix` is not square.
    #[verified_engine::verified]
    pub fn new(payoff_matrix: DMatrix<f64>) -> Result<Self, GameTheoryError> {
        Ok(Self {
            strategy: MatrixPayoff::new(payoff_matrix)?,
        })
    }

    /// Returns a reference to the underlying payoff matrix $\mathbf{A}$.
    #[must_use]
    #[verified_engine::verified]
    pub fn payoff_matrix(&self) -> &DMatrix<f64> {
        self.strategy.payoff_matrix()
    }
}

const MAX_REPLICATOR_STEPS: usize = 200_000;

/// Validates `time_horizon` and `dt`, returning the bounded RK4 step count without overflowing `steps + 1`.
///
/// # Errors
/// Returns [`GameTheoryError::InvalidParameter`] when `dt <= 0.0`, `time_horizon <= 0.0`, either
/// parameter is non-finite, or `ceil(time_horizon / dt)` exceeds `200_000`.
#[verified_engine::verified]
pub fn checked_step_count(time_horizon: f64, dt: f64) -> Result<usize, GameTheoryError> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(GameTheoryError::InvalidParameter {
            name: "dt".to_string(),
            value: dt,
        });
    }
    if !time_horizon.is_finite() || time_horizon <= 0.0 {
        return Err(GameTheoryError::InvalidParameter {
            name: "time_horizon".to_string(),
            value: time_horizon,
        });
    }
    let raw_steps = (time_horizon / dt).ceil();
    if !raw_steps.is_finite() || raw_steps <= 0.0 || raw_steps > MAX_REPLICATOR_STEPS as f64 {
        return Err(GameTheoryError::InvalidParameter {
            name: "steps".to_string(),
            value: raw_steps,
        });
    }
    let steps = raw_steps as usize;
    if steps.checked_add(1).is_none() {
        return Err(GameTheoryError::InvalidParameter {
            name: "steps".to_string(),
            value: raw_steps,
        });
    }
    Ok(steps)
}

#[verified_engine::verified]
fn validate_initial_population(initial_population: &DVector<f64>) -> Result<(), GameTheoryError> {
    if initial_population.is_empty() {
        return Err(GameTheoryError::InvalidParameter {
            name: "initial_population_len".to_string(),
            value: 0.0,
        });
    }
    for &val in initial_population.iter() {
        if !val.is_finite() || val < 0.0 {
            return Err(GameTheoryError::InvalidParameter {
                name: "initial_population".to_string(),
                value: val,
            });
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn clamped_step_count(time_horizon: f64, dt: f64) -> usize {
    match checked_step_count(time_horizon, dt) {
        Ok(valid) => valid,
        Err(_) => {
            if time_horizon.is_finite()
                && time_horizon > 0.0
                && dt.is_finite()
                && dt > 0.0
                && (time_horizon / dt).ceil() > MAX_REPLICATOR_STEPS as f64
            {
                MAX_REPLICATOR_STEPS
            } else {
                0
            }
        }
    }
}

#[verified_engine::verified]
fn renormalize_simplex(state: &mut DVector<f64>) {
    let sum = state.sum();
    if sum.is_finite()
        && sum > 0.0
        && (sum - 1.0).abs() > math_commons::registry::TOLERANCE_STANDARD
    {
        *state /= sum;
    }
}

impl<S: FitnessStrategy> ReplicatorDynamics<S> {
    /// Creates a [`ReplicatorDynamics`] system with a custom [`FitnessStrategy`].
    #[must_use]
    #[verified_engine::verified]
    pub fn new_with_fitness(strategy: S) -> Self {
        Self { strategy }
    }

    /// Computes the instantaneous replicator time derivative $\dot{\mathbf{x}}$ at state `x`.
    #[must_use]
    #[verified_engine::verified]
    pub fn derivative(&self, x: &DVector<f64>) -> DVector<f64> {
        <Self as OdeSystem<DVector<f64>>>::derivative(self, 0.0, x)
    }

    /// Writes the instantaneous replicator time derivative $\dot{\mathbf{x}}$ into caller-owned `out`.
    ///
    /// Evaluates the excess-fitness replicator flow without heap allocation:
    ///
    /// $$\dot{x}_i = x_i \left( f_i(\mathbf{x}) - \sum_{j=1}^{n} x_j f_j(\mathbf{x}) \right)$$
    ///
    /// Reference: Taylor & Jonker (1978), *Math. Biosci.* 40(1–2), 145–156, DOI: 10.1016/0025-5564(78)90077-9; see
    /// [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
    ///
    /// # Stability
    /// Performs zero dynamic heap allocation when `S::fitness` is zero-allocation, writing directly
    /// into `out` via contiguous slice loops.
    ///
    /// # Domain of Validity
    /// Population vector `x` and output buffer `out` must have equal dimension $n$ with finite entries.
    ///
    /// # Panics
    /// Panics if `x.len() != out.len()` or if the underlying [`FitnessStrategy`] rejects mismatched dimensions.
    #[verified_engine::verified]
    pub fn derivative_in_place(&self, x: &DVector<f64>, out: &mut DVector<f64>) {
        <Self as OdeSystem<DVector<f64>>>::derivative_in_place(self, 0.0, x, out);
    }

    /// Fallibly simulates replicator trajectories over `time_horizon` with step `dt` using 4th-order Runge-Kutta,
    /// rejecting non-positive/non-finite `dt`, non-positive/non-finite `time_horizon`, invalid initial states,
    /// and step counts exceeding `200_000` before allocating trajectory storage.
    ///
    /// # Errors
    /// Returns [`GameTheoryError::InvalidParameter`] if `initial_population`, `time_horizon`, or `dt` is invalid.
    #[verified_engine::verified]
    pub fn try_simulate(
        &self,
        initial_population: DVector<f64>,
        time_horizon: f64,
        dt: f64,
    ) -> Result<Vec<(f64, DVector<f64>)>, GameTheoryError> {
        validate_initial_population(&initial_population)?;
        let _ = checked_step_count(time_horizon, dt)?;
        let mut solver = RungeKutta4::new(&initial_population);
        self.try_simulate_with_strategy(initial_population, time_horizon, dt, &mut solver)
    }

    /// Fallibly simulates replicator trajectories over `time_horizon` with step `dt` using `solver`,
    /// validating parameters and `steps + 1` capacity bounds prior to allocation.
    ///
    /// # Errors
    /// Returns [`GameTheoryError::InvalidParameter`] if `initial_population`, `time_horizon`, or `dt` is invalid.
    #[verified_engine::verified]
    pub fn try_simulate_with_strategy<Solve>(
        &self,
        initial_population: DVector<f64>,
        time_horizon: f64,
        dt: f64,
        solver: &mut Solve,
    ) -> Result<Vec<(f64, DVector<f64>)>, GameTheoryError>
    where
        Solve: Solver<DVector<f64>>,
    {
        validate_initial_population(&initial_population)?;
        let steps = checked_step_count(time_horizon, dt)?;
        let capacity = steps
            .checked_add(1)
            .ok_or_else(|| GameTheoryError::InvalidParameter {
                name: "steps".to_string(),
                value: steps as f64,
            })?;
        Ok(self.integrate_checked_steps(initial_population, steps, capacity, dt, solver))
    }

    /// Simulates replicator trajectories over `time_horizon` with step `dt` using 4th-order Runge-Kutta.
    #[must_use]
    #[verified_engine::verified]
    pub fn simulate(
        &self,
        initial_population: DVector<f64>,
        time_horizon: f64,
        dt: f64,
    ) -> Vec<(f64, DVector<f64>)> {
        let mut solver = RungeKutta4::new(&initial_population);
        self.simulate_with_strategy(initial_population, time_horizon, dt, &mut solver)
    }

    /// Simulates replicator trajectories over `time_horizon` with step `dt` using `solver`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn simulate_with_strategy<Solve>(
        &self,
        initial_population: DVector<f64>,
        time_horizon: f64,
        dt: f64,
        solver: &mut Solve,
    ) -> Vec<(f64, DVector<f64>)>
    where
        Solve: Solver<DVector<f64>>,
    {
        let steps = clamped_step_count(time_horizon, dt);
        let capacity = steps.saturating_add(1);
        self.integrate_checked_steps(initial_population, steps, capacity, dt, solver)
    }

    /// Fallibly simulates replicator trajectories into preallocated timestamp and flat state buffers using `solver`,
    /// validating parameters and `(steps + 1) * n` capacity bounds prior to allocation.
    ///
    /// # Errors
    /// Returns [`GameTheoryError::InvalidParameter`] if `initial_population`, `time_horizon`, or `dt` is invalid,
    /// or if `(steps + 1) * initial_population.len()` overflows `usize`.
    #[verified_engine::verified]
    pub fn try_simulate_flat_with_strategy<Solve>(
        &self,
        initial_population: DVector<f64>,
        time_horizon: f64,
        dt: f64,
        solver: &mut Solve,
    ) -> Result<(Vec<f64>, Vec<f64>), GameTheoryError>
    where
        Solve: Solver<DVector<f64>>,
    {
        validate_initial_population(&initial_population)?;
        let steps = checked_step_count(time_horizon, dt)?;
        let capacity = steps
            .checked_add(1)
            .ok_or_else(|| GameTheoryError::InvalidParameter {
                name: "steps".to_string(),
                value: steps as f64,
            })?;
        let flat_len = capacity
            .checked_mul(initial_population.len())
            .ok_or_else(|| GameTheoryError::InvalidParameter {
                name: "flat_len".to_string(),
                value: (capacity as f64) * (initial_population.len() as f64),
            })?;
        Ok(self.integrate_flat_checked_steps(
            initial_population,
            steps,
            capacity,
            flat_len,
            dt,
            solver,
        ))
    }

    /// Simulates replicator trajectories into preallocated timestamp and flat state buffers using `solver`.
    ///
    /// Integrates the replicator ODE $\dot{x}_i = x_i (f_i(\mathbf{x}) - \bar{f}(\mathbf{x}))$ over
    /// `steps + 1` time points, returning `(times, states)` where `times.len() == steps + 1` and
    /// `states.len() == (steps + 1) * n` stores step `k` at `&states[k * n..(k + 1) * n]`.
    ///
    /// Reference: Taylor & Jonker (1978), *Math. Biosci.* 40(1–2), 145–156, DOI: 10.1016/0025-5564(78)90077-9; see
    /// [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
    ///
    /// # Stability
    /// Eliminates per-step `DVector` heap clones by preallocating two contiguous buffers once before stepping,
    /// preserving identical simplex re-normalization (`TOLERANCE_STANDARD`) and `200_000`-step capping as
    /// [`Self::simulate_with_strategy`].
    ///
    /// # Domain of Validity
    /// Non-negative initial population vector `initial_population` of length $n$ with finite `time_horizon` and `dt`;
    /// non-positive or non-finite `dt` or `time_horizon` clamps to `0` integration steps.
    ///
    /// # Panics
    /// Panics if `(steps + 1) * initial_population.len()` overflows `usize`.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn simulate_flat_with_strategy<Solve>(
        &self,
        initial_population: DVector<f64>,
        time_horizon: f64,
        dt: f64,
        solver: &mut Solve,
    ) -> (Vec<f64>, Vec<f64>)
    where
        Solve: Solver<DVector<f64>>,
    {
        let steps = clamped_step_count(time_horizon, dt);
        let capacity = steps.saturating_add(1);
        let flat_len = capacity
            .checked_mul(initial_population.len())
            .expect("flat replicator trajectory capacity overflow");
        self.integrate_flat_checked_steps(initial_population, steps, capacity, flat_len, dt, solver)
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn integrate_flat_checked_steps<Solve>(
        &self,
        initial_population: DVector<f64>,
        steps: usize,
        capacity: usize,
        flat_len: usize,
        dt: f64,
        solver: &mut Solve,
    ) -> (Vec<f64>, Vec<f64>)
    where
        Solve: Solver<DVector<f64>>,
    {
        let mut times = Vec::with_capacity(capacity);
        let mut states = Vec::with_capacity(flat_len);
        let mut current_x = initial_population;
        let mut current_t = 0.0;

        times.push(current_t);
        states.extend_from_slice(current_x.as_slice());

        for _ in 0..steps {
            solver.step(self, current_t, &mut current_x, dt);
            current_t += dt;
            renormalize_simplex(&mut current_x);
            times.push(current_t);
            states.extend_from_slice(current_x.as_slice());
        }

        (times, states)
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn integrate_checked_steps<Solve>(
        &self,
        initial_population: DVector<f64>,
        steps: usize,
        capacity: usize,
        dt: f64,
        solver: &mut Solve,
    ) -> Vec<(f64, DVector<f64>)>
    where
        Solve: Solver<DVector<f64>>,
    {
        let mut trajectory = Vec::with_capacity(capacity);
        let mut current_x = initial_population;
        let mut current_t = 0.0;

        trajectory.push((current_t, current_x.clone()));

        for _ in 0..steps {
            solver.step(self, current_t, &mut current_x, dt);
            current_t += dt;
            renormalize_simplex(&mut current_x);
            trajectory.push((current_t, current_x.clone()));
        }

        trajectory
    }
}

impl<S: FitnessStrategy> OdeSystem<DVector<f64>> for ReplicatorDynamics<S> {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn derivative(&self, t: f64, x: &DVector<f64>) -> DVector<f64> {
        let mut out = DVector::zeros(x.len());
        <Self as OdeSystem<DVector<f64>>>::derivative_in_place(self, t, x, &mut out);
        out
    }

    #[verified_engine::verified]
    fn derivative_in_place(&self, _t: f64, x: &DVector<f64>, out: &mut DVector<f64>) {
        assert_eq!(
            x.len(),
            out.len(),
            "ReplicatorDynamics::derivative_in_place expected matching lengths, got {} and {}",
            x.len(),
            out.len()
        );
        self.strategy.fitness(x, out);
        let xs = x.as_slice();
        let os = out.as_mut_slice();
        let average_fitness = dot_product_4way(xs, os);
        for (&xi, oi) in xs.iter().zip(os.iter_mut()) {
            *oi = xi * (*oi - average_fitness);
        }
    }
}

#[inline]
#[verified_engine::verified]
fn dot_product_4way(xs: &[f64], os: &[f64]) -> f64 {
    let (x_chunks, x_rem) = xs.as_chunks::<4>();
    let (o_chunks, o_rem) = os.as_chunks::<4>();
    let mut s0 = 0.0;
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    for (xc, oc) in x_chunks.iter().zip(o_chunks.iter()) {
        s0 += xc[0] * oc[0];
        s1 += xc[1] * oc[1];
        s2 += xc[2] * oc[2];
        s3 += xc[3] * oc[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&xi, &fi) in x_rem.iter().zip(o_rem.iter()) {
        sum += xi * fi;
    }
    sum
}

#[cfg(test)]
#[path = "replicator_tests.rs"]
mod tests;
