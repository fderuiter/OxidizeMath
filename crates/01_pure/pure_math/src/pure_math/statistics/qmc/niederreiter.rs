//! 64-dimensional 53-bit base-2 Niederreiter `(t, s)`-sequence delegating to [`math_rng::NiederreiterView`].

use crate::pure_math::statistics::monte_carlo::MonteCarloError;
use math_rng::{BASE_SEED, MAX_NIEDERREITER_DIM, NiederreiterView, fill_cranley_patterson_shifts};
use oxidize_core::rng::OxidizeRng;
use rand::RngCore;

/// Preallocated 64D 53-bit base-2 Niederreiter generator with Gray-code stepping,
/// nested 53-bit hash Owen scrambling, and Cranley-Patterson shifts.
#[derive(Debug, Clone)]
pub struct NiederreiterSequence {
    state: Vec<u64>,
    shift: Vec<f64>,
    scramble_seed: Option<u64>,
    index: u64,
}

impl NiederreiterSequence {
    /// Constructs a 64D base-2 Niederreiter sequence (`1..=64`) with default hash Owen scrambling.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(dimension: usize) -> Result<Self, MonteCarloError> {
        if dimension == 0 || dimension > MAX_NIEDERREITER_DIM {
            return Err(MonteCarloError::InvalidDimension {
                dimension,
                max_dimension: MAX_NIEDERREITER_DIM,
            });
        }
        Ok(Self {
            state: vec![0_u64; dimension],
            shift: vec![0.0_f64; dimension],
            scramble_seed: Some(BASE_SEED),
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

    /// Disables nested 53-bit hash Owen scrambling so raw base-2 Niederreiter `(t, s)` coordinates
    /// $x_{k, j} = (2^{-53} (C^{(j)} g(k) + \tfrac{1}{2}) + \Delta_j) \bmod 1$ match unscrambled
    /// [`math_rng::NiederreiterView::new`] (Bratley, Fox & Niederreiter 1992, DOI: 10.1145/146342.146349).
    ///
    /// # Stability
    ///
    /// Exact configuration toggle in $O(1)$ time with zero heap allocations.
    ///
    /// # Domain of Validity
    ///
    /// Valid for all dimensions $1 \le d \le 64$ and sequence indices $0 \le k < 2^{53}$.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn unscrambled(mut self) -> Self {
        self.scramble_seed = None;
        self
    }

    /// Coordinate dimensionality of the sequence (`1..=64`).
    #[inline]
    #[verified_engine::verified]
    pub fn dimension(&self) -> usize {
        self.state.len()
    }

    /// Current Gray-code sequence index to be emitted on the next [`Self::next_point`] call.
    #[inline]
    #[verified_engine::verified]
    pub fn index(&self) -> u64 {
        self.index
    }

    /// Repositions the Gray-code state cursor to $k = \text{index}$ while preserving active shifts and scramble seed.
    ///
    /// Synthesizes $0$ at $k = 0$ and $C^{(j)} g(k - 1) \pmod 2$ for $k > 0$ via bit-parallel `GF(2)`
    /// row dot products in [`math_rng::NiederreiterView::from_parts`] (Bratley, Fox & Niederreiter 1992,
    /// DOI: 10.1145/146342.146349).
    ///
    /// # Stability
    ///
    /// Exact bitwise `GF(2)` polynomial LFSR synthesis in `u64` registers with zero heap allocations.
    ///
    /// # Domain of Validity
    ///
    /// Valid for all $k \in \[0, 2^{64})$; distinct 53-bit base-2 `(t, s)` points span $0 \le k < 2^{53}$.
    #[verified_engine::verified]
    pub fn seek(&mut self, index: u64) {
        let dim = self.state.len();
        if let Ok(mut view) =
            NiederreiterView::from_parts(dim, self.index, &mut self.state, &mut self.shift)
        {
            view.seek(index);
            self.index = view.current_index();
        }
    }

    /// Repositions the Gray-code state cursor to `start_index` while preserving active shifts.
    #[verified_engine::verified]
    pub fn reset_index(&mut self, start_index: u64) {
        self.seek(start_index);
    }

    /// Resets the sequence cursor to index `0` and clears any Cranley-Patterson shift.
    #[verified_engine::verified]
    pub fn reset(&mut self) {
        self.shift.fill(0.0);
        self.state.fill(0);
        self.index = 0;
    }

    /// Draws fresh Cranley-Patterson shifts (and refreshes any active Owen scramble seed) and rewinds to `0`.
    #[verified_engine::verified]
    pub fn apply_cranley_patterson_shift(&mut self, rng: &mut OxidizeRng) {
        if self.scramble_seed.is_some() {
            self.scramble_seed = Some(rng.next_u64());
        }
        fill_cranley_patterson_shifts(&mut self.shift, rng);
        self.state.fill(0);
        self.index = 0;
    }

    /// Evaluates the 53-bit base-2 Niederreiter point at `index` into `out` without mutating state.
    #[verified_engine::verified]
    pub fn point_at(&self, index: u64, out: &mut [f64]) -> Result<(), MonteCarloError> {
        let dim = self.state.len();
        if out.len() != dim {
            return Err(MonteCarloError::BufferLengthMismatch {
                expected: dim,
                actual: out.len(),
            });
        }
        let mut tmp_state = [0_u64; MAX_NIEDERREITER_DIM];
        let mut tmp_shifts = [0.0_f64; MAX_NIEDERREITER_DIM];
        tmp_shifts[..dim].copy_from_slice(&self.shift);
        let view =
            NiederreiterView::from_parts(dim, 0, &mut tmp_state[..dim], &mut tmp_shifts[..dim])
                .expect("validated Niederreiter dimension")
                .with_scramble_seed(self.scramble_seed);
        view.point_at(index, out)
            .map_err(|_| MonteCarloError::BufferLengthMismatch {
                expected: dim,
                actual: out.len(),
            })
    }

    /// Emits the next 53-bit base-2 Niederreiter point in `(0, 1)^d` in $O(d)$ Gray-code XOR operations.
    #[verified_engine::verified]
    pub fn next_point(&mut self, out: &mut [f64]) -> Result<(), MonteCarloError> {
        let dim = self.state.len();
        if out.len() != dim {
            return Err(MonteCarloError::BufferLengthMismatch {
                expected: dim,
                actual: out.len(),
            });
        }
        let mut view =
            NiederreiterView::from_parts(dim, self.index, &mut self.state, &mut self.shift)
                .expect("validated Niederreiter dimension")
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
