// [cite:cs]
//! Bounded-size vector clocks for causal partial ordering in distributed systems.
//!
//! # Mathematical Definition
//!
//! For $N$ processes, a vector clock $\mathbf{v} \in \mathbb{N}^N$ tracks causal history.
//! Comparing $\mathbf{a}$ and $\mathbf{b}$ induces the product partial order:
//! - $\mathbf{a} = \mathbf{b}$ iff $\forall i, a_i = b_i$,
//! - $\mathbf{a} \prec \mathbf{b}$ (happens-before) iff $\forall i, a_i \le b_i$ and $\exists j, a_j < b_j$,
//! - $\mathbf{a} \parallel \mathbf{b}$ (concurrent) iff neither $\mathbf{a} \le \mathbf{b}$ nor $\mathbf{b} \le \mathbf{a}$.
//!
//! # Algorithm
//!
//! Fixed-size `[u64; N]` stack storage ensures zero heap allocation across `tick`,
//! elementwise-maximum `merge`, and single-pass `compare`.
//!
//! # Complexity
//!
//! - `tick`: $O(1)$ time, $O(1)$ space.
//! - `merge` / `compare`: $O(N)$ time, $O(1)$ space.
//!
//! # Examples
//!
//! ```rust
//! # use domain_cs::__doctest_facade as oxidizemath;
//! use oxidizemath::cs::systems::{CausalOrder, VectorClock};
//!
//! let mut a = VectorClock::<3>::new();
//! let mut b = VectorClock::<3>::new();
//! a.tick(0).expect("valid node");
//! b.tick(1).expect("valid node");
//! assert_eq!(a.compare(&b), CausalOrder::Concurrent);
//! b.merge(&a);
//! assert_eq!(a.compare(&b), CausalOrder::Before);
//! ```

use crate::error::SystemsError;

/// Result of comparing two vector clocks under the Lamport/Fidge-Mattern partial order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CausalOrder {
    /// Left clock strictly happens-before right clock ($\mathbf{a} \prec \mathbf{b}$).
    Before,
    /// Left clock strictly happens-after right clock ($\mathbf{a} \succ \mathbf{b}$).
    After,
    /// Clocks are identical ($\mathbf{a} = \mathbf{b}$).
    Equal,
    /// Clocks are causally incomparable / concurrent ($\mathbf{a} \parallel \mathbf{b}$).
    Concurrent,
}

/// Fixed-capacity vector clock over $N$ distributed processes with zero heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VectorClock<const N: usize> {
    entries: [u64; N],
}

impl<const N: usize> Default for VectorClock<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> VectorClock<N> {
    /// Creates a zero-initialized vector clock.
    #[must_use]
    pub const fn new() -> Self {
        Self { entries: [0; N] }
    }

    /// Creates a vector clock from explicit logical timestamps.
    #[must_use]
    pub const fn from_entries(entries: [u64; N]) -> Self {
        Self { entries }
    }

    /// Returns the underlying logical timestamp array.
    #[must_use]
    pub const fn entries(&self) -> &[u64; N] {
        &self.entries
    }

    /// Increments the local logical clock for `node` and returns the new timestamp.
    #[verified_engine::verified]
    pub fn tick(&mut self, node: usize) -> Result<u64, SystemsError> {
        if node >= N {
            return Err(SystemsError::DimensionMismatch {
                expected: N,
                actual: node,
            });
        }
        self.entries[node] = self.entries[node].saturating_add(1);
        debug_assert!(self.entries[node] >= 1);
        Ok(self.entries[node])
    }

    /// Merges `other` into `self` by taking the componentwise maximum.
    #[verified_engine::verified]
    pub fn merge(&mut self, other: &Self) {
        for i in 0..N {
            if other.entries[i] > self.entries[i] {
                self.entries[i] = other.entries[i];
            }
            debug_assert!(self.entries[i] >= other.entries[i]);
        }
    }

    /// Compares `self` against `other` in the causal partial order.
    #[must_use]
    #[verified_engine::verified]
    pub fn compare(&self, other: &Self) -> CausalOrder {
        let mut less = false;
        let mut greater = false;
        for i in 0..N {
            if self.entries[i] < other.entries[i] {
                less = true;
            } else if self.entries[i] > other.entries[i] {
                greater = true;
            }
        }
        match (less, greater) {
            (false, false) => {
                debug_assert_eq!(self.entries, other.entries);
                CausalOrder::Equal
            }
            (true, false) => CausalOrder::Before,
            (false, true) => CausalOrder::After,
            (true, true) => CausalOrder::Concurrent,
        }
    }

    /// Returns `true` iff `self` strictly happens-before `other` ($\mathbf{a} \prec \mathbf{b}$).
    #[must_use]
    #[verified_engine::verified]
    pub fn happens_before(&self, other: &Self) -> bool {
        self.compare(other) == CausalOrder::Before
    }

    /// Returns `true` iff `self` and `other` are concurrent ($\mathbf{a} \parallel \mathbf{b}$).
    #[must_use]
    #[verified_engine::verified]
    pub fn is_concurrent(&self, other: &Self) -> bool {
        self.compare(other) == CausalOrder::Concurrent
    }
}
