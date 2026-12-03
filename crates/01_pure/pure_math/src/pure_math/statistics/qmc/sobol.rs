//! 64-dimensional 53-bit Joe-Kuo Gray-code Sobol sequence delegating to [`math_rng::SobolView`].

use crate::pure_math::statistics::monte_carlo::MonteCarloError;
use math_rng::{MAX_SOBOL_DIM, SobolView, fill_cranley_patterson_shifts};
use oxidize_core::rng::OxidizeRng;
use rand::RngCore;

/// Preallocated 64D 53-bit Joe-Kuo Sobol low-discrepancy generator backed by [`math_rng::SobolView`].
///
/// Direction tables live in Tier 0 `.rodata`; only the `d`-element state and shift slices are
/// allocated in [`SobolSequence::new`], keeping [`Self::next_point`], [`Self::seek`], and
/// [`Self::point_at_u64`] strictly zero-allocation.
#[derive(Debug, Clone)]
pub struct SobolSequence {
    state: Vec<u64>,
    shift: Vec<f64>,
    scramble_seed: Option<u64>,
    index: u64,
}

impl SobolSequence {
    /// Constructs an unshifted `dimension`-dimensional 53-bit Joe-Kuo Sobol sequence (`1..=64`).
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(dimension: usize) -> Result<Self, MonteCarloError> {
        if dimension == 0 || dimension > MAX_SOBOL_DIM {
            return Err(MonteCarloError::InvalidDimension {
                dimension,
                max_dimension: MAX_SOBOL_DIM,
            });
        }
        Ok(Self {
            state: vec![0_u64; dimension],
            shift: vec![0.0_f64; dimension],
            scramble_seed: None,
            index: 0,
        })
    }

    /// Configures stateless 53-bit nested hash Owen scrambling (`Some(seed)`) or disables it (`None`).
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn with_scramble_seed(mut self, seed: Option<u64>) -> Self {
        self.scramble_seed = seed;
        self
    }

    /// Coordinate dimensionality of the sequence (`1..=64`).
    #[inline]
    #[verified_engine::verified]
    pub fn dimension(&self) -> usize {
        self.state.len()
    }

    /// Lower 32 bits of the current Gray-code sequence cursor (use [`Self::index_u64`] past `u32::MAX`).
    #[inline]
    #[verified_engine::verified]
    pub fn index(&self) -> u32 {
        self.index as u32
    }

    /// Full 64-bit Gray-code sequence index $k \in \[0, 2^{64})$ to be emitted on the next [`Self::next_point`] call.
    ///
    /// Reference: Joe & Kuo (2008), *Constructing Sobol sequences with better two-dimensional projections*,
    /// SIAM J. Sci. Comput. 30(5), 2635–2654, DOI: 10.1137/070709359.
    ///
    /// # Stability
    ///
    /// Exact integer read in $O(1)$ time with zero floating-point rounding or heap allocation.
    ///
    /// # Domain of Validity
    ///
    /// Valid for all active sequence states; distinct 53-bit direction columns span $0 \le k < 2^{53}$.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn index_u64(&self) -> u64 {
        self.index
    }

    /// Repositions the 64-bit Gray-code cursor to $k = \text{index}$ while preserving active shifts and scramble seed.
    ///
    /// Populates the internal state with $0$ for $k = 0$ and $\bigoplus_{b : g_b(k-1)=1} v_{j,b}$ for
    /// $g(k - 1) = (k - 1) \oplus ((k - 1) \gg 1)$ when $k > 0$ via [`math_rng::SobolView::from_parts`]
    /// (Joe & Kuo 2008, DOI: 10.1137/070709359).
    ///
    /// # Stability
    ///
    /// Exact bitwise `GF(2)` XOR synthesis in $O(d \cdot \operatorname{popcnt}(g(k-1)))$ with zero heap allocations.
    ///
    /// # Domain of Validity
    ///
    /// Valid for all $k \in \[0, 2^{64})$; full 53-bit dyadic stratification holds for $0 \le k < 2^{53}$,
    /// including seamless traversal across `u32::MAX` using direction column $32$.
    #[verified_engine::verified]
    pub fn seek(&mut self, index: u64) {
        let dim = self.state.len();
        if let Ok(mut view) =
            SobolView::from_parts(dim, self.index, &mut self.state, &mut self.shift)
        {
            view.seek(index);
            self.index = view.current_index();
        }
    }

    /// Repositions the Gray-code state cursor to `start_index` while preserving the active shift.
    #[verified_engine::verified]
    pub fn reset_index(&mut self, start_index: u32) {
        self.seek(start_index as u64);
    }

    /// Resets the sequence cursor to index `0` and clears any Cranley-Patterson shift.
    #[verified_engine::verified]
    pub fn reset(&mut self) {
        self.shift.fill(0.0);
        self.state.fill(0);
        self.index = 0;
    }

    /// Draws an independent Cranley-Patterson shift in `[0, 1)^d` from `rng` and rewinds to index `0`.
    #[verified_engine::verified]
    pub fn apply_cranley_patterson_shift(&mut self, rng: &mut OxidizeRng) {
        if self.scramble_seed.is_some() {
            self.scramble_seed = Some(rng.next_u64());
        }
        fill_cranley_patterson_shifts(&mut self.shift, rng);
        self.state.fill(0);
        self.index = 0;
    }

    /// Evaluates the 53-bit Gray-code Sobol point $x_k \in (0, 1)^d$ at 64-bit `index` into `out` without mutating state.
    ///
    /// Evaluates $g(k) = k \oplus (k \gg 1)$ across all $d$ Joe-Kuo direction vectors (Joe & Kuo 2008,
    /// DOI: 10.1137/070709359) and applies nested Owen scrambling plus error-free `TwoSum` torus shifts.
    ///
    /// # Stability
    ///
    /// Bitwise-exact `GF(2)` direction XORs followed by `TwoSum` boundary-safe `(0, 1)` mapping; zero heap allocations.
    ///
    /// # Domain of Validity
    ///
    /// Requires `out.len() == self.dimension()` (`1..=64`); distinct 53-bit points span $0 \le k < 2^{53}$.
    ///
    /// # Errors
    ///
    /// Returns [`MonteCarloError::BufferLengthMismatch`] if `out.len() != self.dimension()`.
    #[verified_engine::verified]
    pub fn point_at_u64(&self, index: u64, out: &mut [f64]) -> Result<(), MonteCarloError> {
        let dim = self.state.len();
        if out.len() != dim {
            return Err(MonteCarloError::BufferLengthMismatch {
                expected: dim,
                actual: out.len(),
            });
        }
        let mut tmp_state = [0_u64; MAX_SOBOL_DIM];
        let mut tmp_shifts = [0.0_f64; MAX_SOBOL_DIM];
        tmp_shifts[..dim].copy_from_slice(&self.shift);
        let view = SobolView::from_parts(dim, 0, &mut tmp_state[..dim], &mut tmp_shifts[..dim])
            .expect("validated Sobol dimension")
            .with_scramble_seed(self.scramble_seed);
        view.point_at(index, out)
            .map_err(|_| MonteCarloError::BufferLengthMismatch {
                expected: dim,
                actual: out.len(),
            })
    }

    /// Evaluates the 53-bit Sobol point at `index` into `out` without mutating the sequence cursor.
    #[verified_engine::verified]
    pub fn point_at(&self, index: u32, out: &mut [f64]) -> Result<(), MonteCarloError> {
        self.point_at_u64(index as u64, out)
    }

    /// Emits the next 53-bit Sobol point in `(0, 1)^d` and advances in $O(d)$ via Gray-code XOR stepping.
    #[verified_engine::verified]
    pub fn next_point(&mut self, out: &mut [f64]) -> Result<(), MonteCarloError> {
        let dim = self.state.len();
        if out.len() != dim {
            return Err(MonteCarloError::BufferLengthMismatch {
                expected: dim,
                actual: out.len(),
            });
        }
        let mut view = SobolView::from_parts(dim, self.index, &mut self.state, &mut self.shift)
            .expect("validated Sobol dimension")
            .with_scramble_seed(self.scramble_seed);
        view.next_point(out)
            .map_err(|_| MonteCarloError::BufferLengthMismatch {
                expected: dim,
                actual: out.len(),
            })?;
        self.index = view.current_index();
        Ok(())
    }
}

// [cite:clinical_trials_statistics]
