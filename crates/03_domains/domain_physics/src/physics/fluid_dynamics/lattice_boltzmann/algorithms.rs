#[path = "algorithms_d2q9.rs"]
mod step_d2q9;
#[path = "algorithms_generic.rs"]
mod step_generic;

use super::model::*;
use super::state::LatticeState;
use pure_math::pure_math::analysis::evolution::{EvolutionEngine, EvolutionError};
use rand::RngCore;
use std::any::TypeId;
use std::marker::PhantomData;

impl LatticeBoltzmannD2Q9<BgkCollision> {
    /// Creates a new solver with the given dimensions and relaxation time.
    ///
    /// * `tau`: Relaxation time. Must be > 0.5 for stability.
    #[verified_engine::verified]
    pub fn new(width: usize, height: usize, tau: f64) -> Self {
        Self::new_with_model(width, height, BgkCollision { tau: tau.max(0.51) })
    }
}

impl<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>> LatticeBoltzmann<Q, L, C> {
    /// Fallibly creates a new solver with a specific collision model after validating lattice stencils.
    #[verified_engine::verified]
    pub fn try_new_with_model(
        width: usize,
        height: usize,
        collision_model: C,
    ) -> Result<Self, crate::error::FluidError> {
        if width.checked_mul(height).is_none() {
            return Err(crate::error::FluidError::GridDimensionsOverflow { width, height });
        }
        for &dx in &L::directions_x() {
            if dx.abs() > 1 {
                return Err(crate::error::FluidError::Math(
                    math_commons::error::MathError::NumericalError {
                        reason: "Lattice directions must be within [-1, 1]",
                    },
                ));
            }
        }
        for &dy in &L::directions_y() {
            if dy.abs() > 1 {
                return Err(crate::error::FluidError::Math(
                    math_commons::error::MathError::NumericalError {
                        reason: "Lattice directions must be within [-1, 1]",
                    },
                ));
            }
        }

        let mut solver = Self {
            state: LatticeState::new(width, height),
            collision_model,
            _marker: PhantomData,
        };
        solver.init_equilibrium();
        Ok(solver)
    }

    /// Creates a new solver with a specific collision model; prefer [`Self::try_new_with_model`].
    #[verified_engine::verified]
    pub fn new_with_model(width: usize, height: usize, collision_model: C) -> Self {
        Self::try_new_with_model(width, height, collision_model)
            .expect("Lattice directions and grid dimensions must be valid")
    }

    /// Initializes the grid to a uniform equilibrium state (rho=1, u=0).
    #[verified_engine::verified]
    pub fn init_equilibrium(&mut self) {
        self.state.rho.fill(1.0);
        self.state.ux.fill(0.0);
        self.state.uy.fill(0.0);
        let eq = L::equilibrium(1.0, 0.0, 0.0);
        self.state.fill_f(eq);
        self.state.is_finite = true;
        self.state.last_drag_force = 0.0;
        self.state.last_lift_force = 0.0;
        self.state.has_stepped_forces = false;
    }

    /// Sets a rectangular region of velocity (e.g., inlet).
    #[verified_engine::verified]
    pub fn set_inlet(&mut self, x: usize, y: usize, w: usize, h: usize, u_x: f64, u_y: f64) {
        let eq = L::equilibrium(1.0, u_x, u_y);
        if !u_x.is_finite() || !u_y.is_finite() {
            self.state.is_finite = false;
        }
        let y_end = (y + h).min(self.state.height);
        let x_end = (x + w).min(self.state.width);
        for j in y..y_end {
            for i in x..x_end {
                let idx = self.state.cell_index(i, j);
                if !self.state.obstacles[idx] {
                    self.state.ux[idx] = u_x;
                    self.state.uy[idx] = u_y;
                    self.state.set_f(idx, eq);
                }
            }
        }
    }

    /// Sets an obstacle at (x, y).
    #[verified_engine::verified]
    pub fn set_obstacle(&mut self, x: usize, y: usize, is_obstacle: bool) {
        self.state.set_obstacle_at(x, y, is_obstacle);
    }

    /// Performs one simulation step (Fused Pull-Stream & Collision -> Buffer Swap).
    #[verified_engine::verified]
    pub fn step(&mut self) {
        self.step_unswapped();
        std::mem::swap(&mut self.state.f, &mut self.state.f_new);
    }

    #[verified_engine::verified]
    fn step_unswapped(&mut self) {
        let required_len = self.state.width * self.state.height;
        assert_eq!(
            self.state.obstacles.len(),
            required_len,
            "LatticeState invariant violated: obstacles.len() != width * height"
        );
        if required_len == 0 {
            return;
        }
        for plane in &self.state.f {
            assert_eq!(
                plane.len(),
                required_len,
                "LatticeState invariant violated: f plane len != width * height"
            );
        }
        for plane in &self.state.f_new {
            assert_eq!(
                plane.len(),
                required_len,
                "LatticeState invariant violated: f_new plane len != width * height"
            );
        }

        let (f_drag, f_lift, all_finite) = if Q == 9 && TypeId::of::<L>() == TypeId::of::<D2Q9>() {
            step_d2q9::step_d2q9_fused(&mut self.state, &self.collision_model)
        } else {
            step_generic::step_generic_fused(&mut self.state, &self.collision_model)
        };

        self.state.is_finite = all_finite;
        if all_finite {
            self.state.last_drag_force = f_drag;
            self.state.last_lift_force = f_lift;
        } else {
            self.state.last_drag_force = f64::NAN;
            self.state.last_lift_force = f64::NAN;
        }
        self.state.has_stepped_forces = true;
    }

    // --- Accessors ---

    /// Retrieves the number of grid points along the horizontal (X) axis.
    ///
    /// # Returns
    ///
    /// The width of the simulation domain.
    #[verified_engine::verified]
    pub fn width(&self) -> usize {
        self.state.width
    }

    /// Retrieves the number of grid points along the vertical (Y) axis.
    ///
    /// # Returns
    ///
    /// The height of the simulation domain.
    #[verified_engine::verified]
    pub fn height(&self) -> usize {
        self.state.height
    }

    /// Retrieves the macroscopic fluid density ($\rho$) at the specified coordinates.
    ///
    /// # Arguments
    ///
    /// * `x` - The horizontal coordinate.
    /// * `y` - The vertical coordinate.
    ///
    /// # Returns
    ///
    /// A `f64` representing the macroscopic fluid density at the cell.
    ///
    /// # Panics
    ///
    /// Panics if `x >= width` or `y >= height` due to out-of-bounds flat array indexing.
    #[verified_engine::verified]
    pub fn get_density(&self, x: usize, y: usize) -> f64 {
        self.state.rho[self.state.cell_index(x, y)]
    }

    /// Retrieves the macroscopic fluid velocity $(u_x, u_y)$ at the specified coordinates.
    ///
    /// # Arguments
    ///
    /// * `x` - The horizontal coordinate.
    /// * `y` - The vertical coordinate.
    ///
    /// # Returns
    ///
    /// A tuple `(f64, f64)` containing the horizontal and vertical velocity components.
    ///
    /// # Panics
    ///
    /// Panics if `x >= width` or `y >= height` due to out-of-bounds flat array indexing.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use domain_physics::__doctest_facade as math_explorer;
    /// use math_explorer::physics::fluid_dynamics::lattice_boltzmann::LatticeBoltzmannD2Q9;
    ///
    /// let solver = LatticeBoltzmannD2Q9::new(10, 10, 1.0);
    /// let (ux, uy) = solver.get_velocity(5, 5);
    ///
    /// // The simulation initializes at rest (equilibrium).
    /// assert_eq!(ux, 0.0);
    /// assert_eq!(uy, 0.0);
    /// ```
    #[verified_engine::verified]
    pub fn get_velocity(&self, x: usize, y: usize) -> (f64, f64) {
        let idx = self.state.cell_index(x, y);
        (self.state.ux[idx], self.state.uy[idx])
    }

    /// Calculates the magnitude of the macroscopic fluid velocity at the specified coordinates.
    ///
    /// Computes the Euclidean norm of the velocity vector: $\sqrt{u_x^2 + u_y^2}$.
    ///
    /// # Arguments
    ///
    /// * `x` - The horizontal coordinate.
    /// * `y` - The vertical coordinate.
    ///
    /// # Returns
    ///
    /// A `f64` representing the total speed of the fluid at the cell.
    ///
    /// # Panics
    ///
    /// Panics if `x >= width` or `y >= height` due to out-of-bounds flat array indexing.
    #[verified_engine::verified]
    pub fn get_velocity_magnitude(&self, x: usize, y: usize) -> f64 {
        let idx = self.state.cell_index(x, y);
        (self.state.ux[idx].powi(2) + self.state.uy[idx].powi(2)).sqrt()
    }

    /// Checks if a given cell is marked as an obstacle.
    ///
    /// Obstacles enforce the bounce-back boundary condition during the collision step,
    /// driving the fluid velocity at their coordinates to exactly zero.
    ///
    /// # Arguments
    ///
    /// * `x` - The horizontal coordinate.
    /// * `y` - The vertical coordinate.
    ///
    /// # Returns
    ///
    /// `true` if the cell is an obstacle, `false` otherwise.
    ///
    /// # Panics
    ///
    /// Panics if `x >= width` or `y >= height` due to out-of-bounds flat array indexing.
    #[verified_engine::verified]
    pub fn is_obstacle(&self, x: usize, y: usize) -> bool {
        self.state.obstacles[self.state.cell_index(x, y)]
    }

    /// Clears all obstacles from the lattice.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use domain_physics::__doctest_facade as math_explorer;
    /// use math_explorer::physics::fluid_dynamics::lattice_boltzmann::LatticeBoltzmannD2Q9;
    ///
    /// let mut solver = LatticeBoltzmannD2Q9::new(10, 10, 1.0);
    /// solver.set_obstacle(5, 5, true);
    /// assert!(solver.is_obstacle(5, 5));
    ///
    /// solver.clear_obstacles();
    /// assert!(!solver.is_obstacle(5, 5));
    /// ```
    #[verified_engine::verified]
    pub fn clear_obstacles(&mut self) {
        self.state.clear_obstacles_flags();
    }
}

impl<const Q: usize, L: Lattice2D<Q>, C: CollisionModel<Q, L>> EvolutionEngine<LatticeState<Q>, ()>
    for LatticeBoltzmann<Q, L, C>
{
    fn step<R: RngCore + ?Sized>(
        &mut self,
        state: &mut LatticeState<Q>,
        _aux: &mut (),
        _rng: &mut R,
        _dt: f64,
    ) -> Result<(), EvolutionError> {
        std::mem::swap(&mut self.state, state);
        self.step_unswapped();
        std::mem::swap(&mut self.state, state);
        Ok(())
    }
}
