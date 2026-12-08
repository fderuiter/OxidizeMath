//! Ising Model Simulation.
//!
//! This module provides the [`SpinLattice`] struct to simulate a 2D Ising Model
//! using the Metropolis-Hastings algorithm. The Ising model is a mathematical model
//! of ferromagnetism in statistical mechanics. It consists of discrete variables (spins)
//! that can be in one of two states (+1 or -1), arranged in a graph lattice.
//!
//! # Phase Transitions
//!
//! The model exhibits a phase transition at the critical temperature $T_c$.
//! - **$T < T_c$**: Ferromagnetic phase (Spontaneous Magnetization).
//! - **$T > T_c$**: Paramagnetic phase (Disordered spins).

use super::KB;
pub use super::graph_ising::GraphSpinSystem;
use math_commons::math_kernel::types::flatten_2d_index;
use pure_math::pure_math::analysis::evolutionary::MatrixPayoff;
use rand::Rng;

#[inline]
#[verified_engine::verified]
fn build_fermi_lut(r: f64, s: f64, t: f64, p: f64, inv_temp: f64) -> [[[f64; 5]; 5]; 2] {
    let mut lut = [[[0.0_f64; 5]; 5]; 2];
    let mut c_pay = [0.0_f64; 5];
    let mut d_pay = [0.0_f64; 5];
    for nc in 0..5 {
        let (nc_f, nd_f) = (nc as f64, (4 - nc) as f64);
        c_pay[nc] = (nc_f + 1.0) * r + nd_f * s;
        d_pay[nc] = nc_f * t + (nd_f + 1.0) * p;
    }
    for nc_i in 0..5 {
        for mc_j in 0..5 {
            let d_to_c = ((d_pay[nc_i] - c_pay[mc_j]) * inv_temp).clamp(-500.0, 500.0);
            let c_to_d = ((c_pay[nc_i] - d_pay[mc_j]) * inv_temp).clamp(-500.0, 500.0);
            lut[0][nc_i][mc_j] = 1.0 / (1.0 + d_to_c.exp());
            lut[1][nc_i][mc_j] = 1.0 / (1.0 + c_to_d.exp());
        }
    }
    lut
}

/// A 2D Spin Lattice for the Ising Model.
///
/// # Examples
///
/// ```
/// # use domain_physics::__doctest_facade as math_explorer;
/// use math_explorer::physics::stat_mech::ising::SpinLattice;
/// use math_explorer::physics::stat_mech::KB;
///
/// let (width, height, j_coupling, h_field) = (10, 10, 1.0, 0.0);
/// let temp = 1.0 * j_coupling / KB;
/// let mut lattice = SpinLattice::new(width, height, None);
/// lattice.evolve(500_000, temp, j_coupling, h_field);
/// let magnetization_ratio = (lattice.magnetization() as f64).abs() / ((width * height) as f64);
/// assert!(magnetization_ratio > 0.8, "System did not magnetize! Ratio: {}", magnetization_ratio);
/// ```
pub struct SpinLattice {
    width: usize,
    height: usize,
    degree: usize,
    spins: Vec<i8>,             // Flattened 2D grid
    pinned: Vec<bool>,          // Preallocated pin mask (true = held fixed during sweeps)
    neighbors: Vec<[usize; 4]>, // Precomputed neighbor indices in 0..degree
    rng: oxidize_core::rng::OxidizeRng,
}

impl SpinLattice {
    /// Returns the width of the lattice.
    #[inline]
    #[verified_engine::verified]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Returns the height of the lattice.
    #[inline]
    #[verified_engine::verified]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Creates a new random spin lattice. Optionally provide a seed.
    #[verified_engine::verified]
    pub fn new(width: usize, height: usize, seed: Option<u64>) -> Self {
        let rng = if let Some(s) = seed {
            oxidize_core::rng::OxidizeRng::new(s)
        } else {
            oxidize_core::rng::OxidizeRng::default()
        };
        Self::new_with_rng(width, height, rng)
    }

    /// Creates a new random spin lattice using the provided RNG.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new_with_rng(
        width: usize,
        height: usize,
        mut rng: oxidize_core::rng::OxidizeRng,
    ) -> Self {
        let count = width * height;
        let degree = if count == 0 {
            0
        } else {
            usize::from(width > 1) * 2 + usize::from(height > 1) * 2
        };
        let spins = (0..count)
            .map(|_| if rng.gen_bool(0.5) { 1 } else { -1 })
            .collect();
        let pinned = vec![false; count];

        // Precompute degree-aware neighbor indices without self-loops
        let mut neighbors = vec![[0; 4]; count];
        for y in 0..height {
            for x in 0..width {
                let idx = flatten_2d_index(x, y, width);
                let mut slot = 0;
                if width > 1 {
                    neighbors[idx][slot] = if x == 0 { idx + width - 1 } else { idx - 1 };
                    neighbors[idx][slot + 1] = if x == width - 1 {
                        idx + 1 - width
                    } else {
                        idx + 1
                    };
                    slot += 2;
                }
                if height > 1 {
                    neighbors[idx][slot] = if y == 0 {
                        idx + (height - 1) * width
                    } else {
                        idx - width
                    };
                    neighbors[idx][slot + 1] = if y == height - 1 {
                        idx - (height - 1) * width
                    } else {
                        idx + width
                    };
                }
            }
        }
        SpinLattice {
            width,
            height,
            degree,
            spins,
            pinned,
            neighbors,
            rng,
        }
    }

    /// Re-seeds the internal RNG of the lattice.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = oxidize_core::rng::OxidizeRng::new(seed);
    }

    /// Gets the spin at (x, y).
    #[verified_engine::verified]
    pub fn get(&self, x: usize, y: usize) -> i8 {
        self.spins[y * self.width + x]
    }

    /// Sets the spin at (x, y).
    #[verified_engine::verified]
    pub fn set(&mut self, x: usize, y: usize, val: i8) {
        self.spins[y * self.width + x] = val;
    }

    /// Returns whether the spin site `(x, y)` is pinned against Metropolis flips.
    #[inline]
    #[verified_engine::verified]
    pub fn is_pinned(&self, x: usize, y: usize) -> bool {
        self.pinned[y * self.width + x]
    }

    /// Pins or unpins the spin site `(x, y)` in the preallocated mask.
    #[inline]
    #[verified_engine::verified]
    pub fn set_pinned(&mut self, x: usize, y: usize, is_pinned: bool) {
        self.pinned[y * self.width + x] = is_pinned;
    }

    /// Returns a slice of the flattened spin-pinning mask (`true` = pinned).
    #[inline]
    #[verified_engine::verified]
    pub fn pinned(&self) -> &[bool] {
        &self.pinned
    }

    /// Unpins all sites in place without reallocating.
    #[verified_engine::verified]
    pub fn clear_pinned(&mut self) {
        self.pinned.fill(false);
    }

    /// Returns a reference to the flattened spins array.
    #[inline]
    #[verified_engine::verified]
    pub fn spins(&self) -> &[i8] {
        &self.spins
    }

    /// Resets all spins in place to `spin` (`+1` or `-1`), clears pins, and reseeds the RNG with zero allocations.
    #[inline]
    #[verified_engine::verified]
    pub fn reset_uniform_with_seed(&mut self, spin: i8, seed: u64) {
        let val = if spin >= 0 { 1 } else { -1 };
        self.spins.fill(val);
        self.pinned.fill(false);
        self.rng = oxidize_core::rng::OxidizeRng::new(seed);
    }

    /// Calculates the total energy (Hamiltonian) of the lattice.
    ///
    /// Formula: H = -J * sum_<i,j> s_i s_j - h * sum_i s_i
    /// Uses Periodic Boundary Conditions.
    #[verified_engine::verified]
    pub fn hamiltonian(&self, j_coupling: f64, h_field: f64) -> f64 {
        let mut interaction_sum = 0.0;
        let mut field_sum = 0.0;
        for y in 0..self.height {
            for x in 0..self.width {
                let s = self.get(x, y);
                field_sum += s as f64;
                let right_s = self.get((x + 1) % self.width, y);
                let down_s = self.get(x, (y + 1) % self.height);
                interaction_sum += (s * right_s) as f64 + (s * down_s) as f64;
            }
        }
        -j_coupling * interaction_sum - h_field * field_sum
    }

    /// Calculates the total Magnetization.
    ///
    /// Formula: M = sum_i s_i
    #[verified_engine::verified]
    pub fn magnetization(&self) -> i64 {
        self.spins.iter().map(|&s| s as i64).sum()
    }

    /// Calculates the checkerboard staggered magnetization for antiferromagnetic order ($J < 0$).
    ///
    /// Formula: $M_{\text{stag}} = \sum_{x, y} (-1)^{x + y} s_{x, y}$
    ///
    /// # Examples
    ///
    /// ```
    /// # use domain_physics::__doctest_facade as math_explorer;
    /// use math_explorer::physics::stat_mech::ising::SpinLattice;
    ///
    /// let mut lattice = SpinLattice::new(8, 8, Some(1));
    /// for y in 0..8 {
    ///     for x in 0..8 {
    ///         lattice.set(x, y, if (x + y) % 2 == 0 { 1 } else { -1 });
    ///     }
    /// }
    /// assert_eq!(lattice.magnetization(), 0);
    /// assert_eq!(lattice.staggered_magnetization(), 64);
    /// ```
    #[verified_engine::verified]
    pub fn staggered_magnetization(&self) -> i64 {
        let mut total = 0_i64;
        for y in 0..self.height {
            let row_offset = y * self.width;
            for x in 0..self.width {
                let sign = if (x + y) & 1 == 0 { 1_i64 } else { -1_i64 };
                total += sign * i64::from(self.spins[row_offset + x]);
            }
        }
        total
    }

    /// Performs one Metropolis algorithm step (one attempt).
    ///
    /// 1. Select a random site.
    /// 2. Calculate energy cost to flip Delta E.
    /// 3. Accept flip if Delta E < 0 OR with probability e^(-beta * Delta E).
    #[verified_engine::verified]
    pub fn metropolis_step(&mut self, temperature: f64, j_coupling: f64, h_field: f64) {
        if self.spins.is_empty()
            || !temperature.is_finite()
            || !j_coupling.is_finite()
            || !h_field.is_finite()
        {
            return;
        }
        let idx = self.rng.gen_range(0..self.spins.len());
        if self.pinned[idx] {
            return;
        }
        let s = self.spins[idx];
        let sum_neighbors = f64::from(self.neighbor_sum_i32(idx));
        let delta_e = 2.0 * f64::from(s) * (j_coupling * sum_neighbors + h_field);
        let kbt = KB * temperature;
        let should_flip = if delta_e <= 0.0 {
            true
        } else if kbt > 0.0 && kbt.is_finite() {
            let exponent = (-delta_e / kbt).clamp(-500.0, 0.0);
            self.rng.r#gen::<f64>() < exponent.exp()
        } else {
            false
        };
        if should_flip {
            self.spins[idx] = -s;
        }
    }

    /// Performs multiple Metropolis steps efficiently using a lookup table and batching.
    #[verified_engine::verified]
    pub fn evolve(&mut self, steps: usize, temperature: f64, j_coupling: f64, h_field: f64) {
        if steps == 0
            || self.spins.is_empty()
            || !temperature.is_finite()
            || !j_coupling.is_finite()
            || !h_field.is_finite()
        {
            return;
        }
        let kbt = KB * temperature;
        let inv_kbt = if kbt > 0.0 && kbt.is_finite() {
            1.0 / kbt
        } else {
            0.0
        };
        let deg = self.degree;
        let mut lut = [[0.0; 5]; 2];
        for (s_idx, lut_row) in lut.iter_mut().enumerate() {
            let s_val = if s_idx == 0 { -1.0 } else { 1.0 };
            for (sum_idx, entry) in lut_row.iter_mut().enumerate().take(deg + 1) {
                let sum_val = (sum_idx as f64 * 2.0) - (deg as f64);
                let delta_e = 2.0 * s_val * (j_coupling * sum_val + h_field);
                *entry = if delta_e <= 0.0 {
                    1.1
                } else if inv_kbt > 0.0 {
                    (-inv_kbt * delta_e).clamp(-500.0, 0.0).exp()
                } else {
                    0.0
                };
            }
        }
        let count = self.spins.len();
        for _ in 0..steps {
            let idx = self.rng.gen_range(0..count);
            if self.pinned[idx] {
                continue;
            }
            let s = self.spins[idx];
            let s_idx = usize::from(s > 0);
            let sum_idx = self.neighbor_cooperators(idx);
            let prob = lut[s_idx][sum_idx];
            if prob > 1.0 || (prob > 0.0 && self.rng.r#gen::<f64>() < prob) {
                self.spins[idx] = -s;
            }
        }
    }

    #[inline]
    #[verified_engine::verified]
    fn neighbor_sum_i32(&self, idx: usize) -> i32 {
        let n = self.neighbors[idx];
        let mut sum = 0_i32;
        for &nbr in &n[..self.degree] {
            sum += i32::from(self.spins[nbr]);
        }
        sum
    }

    #[inline]
    #[verified_engine::verified]
    fn neighbor_cooperators(&self, idx: usize) -> usize {
        ((self.neighbor_sum_i32(idx) + self.degree as i32) / 2) as usize
    }

    /// Evolves a spatial 2x2 evolutionary game on the lattice via pairwise Fermi imitation.
    ///
    /// Spin `+1` represents Strategy `0` (Cooperator) and spin `-1` represents Strategy `1`
    /// (Defector), with 2x2 [`MatrixPayoff`] entries `(R, S; T, P)`. Each elementary trial picks
    /// a random focal site $i$ and a random von Neumann neighbor $j \in \mathcal{N}(i)$,
    /// adopting $s_j$ with probability $W = [1 + \exp((\pi_i - \pi_j) / T)]^{-1}$ using a
    /// stack-allocated `2x5x5` lookup table and zero heap allocations.
    ///
    /// # Examples
    ///
    /// ```
    /// # use domain_physics::__doctest_facade as math_explorer;
    /// use math_explorer::nalgebra::DMatrix;
    /// use math_explorer::physics::stat_mech::ising::SpinLattice;
    /// use math_explorer::pure_math::analysis::evolutionary::MatrixPayoff;
    ///
    /// let payoff = MatrixPayoff::new(DMatrix::from_row_slice(2, 2, &[1.0, -0.1, 1.25, 0.0])).unwrap();
    /// let mut lattice = SpinLattice::new(20, 20, Some(42));
    /// lattice.evolve_fermi_game(4_000, 0.08, &payoff);
    /// assert!(lattice.magnetization().abs() <= 400);
    /// ```
    #[verified_engine::verified]
    pub fn evolve_fermi_game(&mut self, steps: usize, temperature: f64, payoff: &MatrixPayoff) {
        self.evolve_fermi_game_with_mutation(steps, temperature, payoff, 0.0);
    }

    /// Evolves a spatial 2x2 evolutionary game via pairwise Fermi imitation with spontaneous
    /// strategy mutation (`mutation_prob` clamped to `[0.0, 0.05]`).
    ///
    /// When `mutation_prob > 0.0`, each trial flips the focal spin spontaneously with probability
    /// `mutation_prob` before attempting neighbor imitation, allowing absorbed all-`-1` or all-`+1`
    /// lattices to recover via rare mutant nucleation with zero heap allocations.
    ///
    /// # Examples
    ///
    /// ```
    /// # use domain_physics::__doctest_facade as math_explorer;
    /// use math_explorer::nalgebra::DMatrix;
    /// use math_explorer::physics::stat_mech::ising::SpinLattice;
    /// use math_explorer::pure_math::analysis::evolutionary::MatrixPayoff;
    ///
    /// let harmony = MatrixPayoff::new(DMatrix::from_row_slice(2, 2, &[1.5, 0.5, 0.5, 0.0])).unwrap();
    /// let mut lattice = SpinLattice::new(16, 16, Some(9));
    /// for y in 0..16 {
    ///     for x in 0..16 {
    ///         lattice.set(x, y, -1);
    ///     }
    /// }
    /// lattice.evolve_fermi_game_with_mutation(4_000, 0.1, &harmony, 0.02);
    /// assert!(lattice.magnetization() > -256);
    /// ```
    #[verified_engine::verified]
    pub fn evolve_fermi_game_with_mutation(
        &mut self,
        steps: usize,
        temperature: f64,
        payoff: &MatrixPayoff,
        mutation_prob: f64,
    ) {
        let mat = payoff.payoff_matrix();
        if steps == 0
            || self.spins.is_empty()
            || mat.nrows() != 2
            || mat.ncols() != 2
            || !temperature.is_finite()
        {
            return;
        }
        let (r, s, t, p) = (mat[(0, 0)], mat[(0, 1)], mat[(1, 0)], mat[(1, 1)]);
        if !r.is_finite() || !s.is_finite() || !t.is_finite() || !p.is_finite() {
            return;
        }
        let mu = if mutation_prob.is_finite() {
            mutation_prob.clamp(0.0, 0.05)
        } else {
            0.0
        };
        let lut = build_fermi_lut(r, s, t, p, 1.0 / temperature.max(1e-3));
        let count = self.width * self.height;

        for _ in 0..steps {
            let idx = self.rng.gen_range(0..count);
            if self.pinned[idx] {
                continue;
            }
            if mu > 0.0 && self.rng.r#gen::<f64>() < mu {
                self.spins[idx] = -self.spins[idx];
                continue;
            }
            if self.degree == 0 {
                continue;
            }
            let s_i = self.spins[idx];
            let j_idx = self.neighbors[idx][self.rng.gen_range(0..self.degree)];
            let s_j = self.spins[j_idx];
            if s_i != s_j {
                let nc_i = self.neighbor_cooperators(idx);
                let mc_j = self.neighbor_cooperators(j_idx);
                if self.rng.r#gen::<f64>() < lut[usize::from(s_i > 0)][nc_i][mc_j] {
                    self.spins[idx] = s_j;
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "ising_tests.rs"]
mod tests;
