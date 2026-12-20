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

mod evolution;
mod sweep;

use super::KB;
pub use super::graph_ising::GraphSpinSystem;
use math_rng::RngCore;
use pure_math::pure_math::analysis::evolutionary::MatrixPayoff;

/// Precomputed multiply-shift divisor for fast row-major `(x, y)` decoding.
#[derive(Clone, Copy)]
pub(super) struct WidthDivisor {
    width: usize,
    recip_u64: u64,
}

impl WidthDivisor {
    #[inline]
    pub(super) const fn new(width: usize) -> Self {
        let recip_u64 = if width >= 2 && (width as u64) <= (u32::MAX as u64) {
            (u64::MAX / (width as u64)) + 1
        } else {
            0
        };
        Self { width, recip_u64 }
    }

    #[inline]
    pub(super) fn decode_xy(self, idx: usize, count: usize) -> (usize, usize) {
        if self.width <= 1 {
            return (0, idx);
        }
        if (count as u64) <= u64::from(u32::MAX) && self.recip_u64 != 0 {
            let y = ((u128::from(idx as u32) * u128::from(self.recip_u64)) >> 64) as usize;
            let x = idx - y * self.width;
            (x, y)
        } else {
            (idx % self.width, idx / self.width)
        }
    }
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
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) width_div: WidthDivisor,
    pub(super) degree: usize,
    pub(super) spins: Vec<i8>,    // Flattened 2D grid
    pub(super) pinned: Vec<bool>, // Preallocated pin mask (true = held fixed during sweeps)
    pub(super) pinned_count: usize,
    pub(super) rng: oxidize_core::rng::OxidizeRng,
    pub(super) metropolis_cache_key: Option<(u64, u64, u64)>,
    pub(super) metropolis_lut_u32: [[u32; 5]; 2],
    pub(super) fermi_cache_key: Option<(u64, u64, u64, u64, u64)>,
    pub(super) fermi_lut: [[[u64; 5]; 5]; 2],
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
            .map(|_| if (rng.next_u32() as i32) < 0 { 1 } else { -1 })
            .collect();
        let pinned = vec![false; count];
        SpinLattice {
            width,
            height,
            width_div: WidthDivisor::new(width),
            degree,
            spins,
            pinned,
            pinned_count: 0,
            rng,
            metropolis_cache_key: None,
            metropolis_lut_u32: [[0; 5]; 2],
            fermi_cache_key: None,
            fermi_lut: [[[0; 5]; 5]; 2],
        }
    }

    /// Re-seeds the internal RNG of the lattice.
    pub fn reseed(&mut self, seed: u64) {
        self.rng = oxidize_core::rng::OxidizeRng::new(seed);
    }

    /// Gets the spin at (x, y).
    #[verified_engine::verified]
    pub fn get(&self, x: usize, y: usize) -> i8 {
        self.spins[math_scalars::flatten_2d_index(x, y, self.width)]
    }

    /// Sets the spin at (x, y).
    #[verified_engine::verified]
    pub fn set(&mut self, x: usize, y: usize, val: i8) {
        let idx = math_scalars::flatten_2d_index(x, y, self.width);
        self.spins[idx] = val;
    }

    /// Returns whether the spin site `(x, y)` is pinned against Metropolis flips.
    #[inline]
    #[verified_engine::verified]
    pub fn is_pinned(&self, x: usize, y: usize) -> bool {
        self.pinned[math_scalars::flatten_2d_index(x, y, self.width)]
    }

    /// Pins or unpins the spin site `(x, y)` in the preallocated mask.
    #[inline]
    #[verified_engine::verified]
    pub fn set_pinned(&mut self, x: usize, y: usize, is_pinned: bool) {
        let idx = math_scalars::flatten_2d_index(x, y, self.width);
        let was_pinned = self.pinned[idx];
        if was_pinned != is_pinned {
            self.pinned[idx] = is_pinned;
            if is_pinned {
                self.pinned_count += 1;
            } else {
                self.pinned_count = self.pinned_count.saturating_sub(1);
            }
        }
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
        self.pinned_count = 0;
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
        self.pinned_count = 0;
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
    #[inline]
    #[verified_engine::verified]
    pub fn metropolis_step(&mut self, temperature: f64, j_coupling: f64, h_field: f64) {
        use math_rng::RngCore;
        let count = self.spins.len();
        if count == 0 || !temperature.is_finite() || !j_coupling.is_finite() || !h_field.is_finite()
        {
            return;
        }
        self.ensure_metropolis_lut(temperature, j_coupling, h_field);
        let idx = self.rng.bounded_usize(count);
        if self.pinned_count > 0 && self.pinned[idx] {
            return;
        }
        let (x, y) = self.width_div.decode_xy(idx, count);
        let s = self.spins[idx];
        let sum_idx = self.neighbor_cooperators_xy(x, y, idx);
        let thresh = self.metropolis_lut_u32[usize::from(s > 0)][sum_idx];
        if thresh == u32::MAX || (thresh > 0 && self.rng.next_u32() < thresh) {
            self.spins[idx] = s.wrapping_neg();
        }
    }

    /// Performs multiple Metropolis steps efficiently using a lookup table and batching.
    #[verified_engine::verified]
    pub fn evolve(&mut self, steps: usize, temperature: f64, j_coupling: f64, h_field: f64) {
        self.evolve_inner(steps, temperature, j_coupling, h_field);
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
    /// use math_explorer::physics::stat_mech::ising::SpinLattice;
    /// use math_explorer::prelude::DenseMatrix;
    /// use math_explorer::pure_math::analysis::evolutionary::MatrixPayoff;
    ///
    /// let payoff = MatrixPayoff::new(DenseMatrix::from_row_slice(2, 2, &[1.0, -0.1, 1.25, 0.0])).unwrap();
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
    /// use math_explorer::physics::stat_mech::ising::SpinLattice;
    /// use math_explorer::prelude::DenseMatrix;
    /// use math_explorer::pure_math::analysis::evolutionary::MatrixPayoff;
    ///
    /// let harmony = MatrixPayoff::new(DenseMatrix::from_row_slice(2, 2, &[1.5, 0.5, 0.5, 0.0])).unwrap();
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
        self.evolve_fermi_inner(steps, temperature, payoff, mutation_prob);
    }
}

#[cfg(test)]
#[path = "ising_tests.rs"]
mod tests;
