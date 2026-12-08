// [cite:or]
//! Operations Research submodules and reusable [`OrScratch`](crate::or::OrScratch) arena workspace.

use math_memory::{ArenaError, ByteArena, ByteCursor, OwnedByteArena, SolverWorkspace};

/// Preallocated single-buffer scratch workspace over [`OwnedByteArena`] for zero-allocation OR solvers.
///
/// Callers allocate one `OrScratch` up front and reuse it across routing, network flow,
/// scheduling, and inventory solver invocations with zero heap allocations in hot loops.
#[derive(Clone, Debug, Default)]
pub struct OrScratch {
    arena: OwnedByteArena,
}

impl OrScratch {
    /// Creates an empty zero-capacity [`OrScratch`] without heap allocation.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            arena: OwnedByteArena::new(),
        }
    }

    /// Preallocates `byte_capacity` bytes of 16-byte aligned scratch memory.
    #[inline]
    #[must_use]
    #[verified_engine::verified(alloc_ok = "workspace_constructor")]
    pub fn with_capacity(byte_capacity: usize) -> Self {
        Self {
            arena: OwnedByteArena::with_capacity(byte_capacity),
        }
    }

    /// Fallibly preallocates `byte_capacity` bytes of 16-byte aligned scratch memory.
    ///
    /// # Errors
    /// Returns [`ArenaError::AllocationFailed`] if allocation fails.
    #[inline]
    #[verified_engine::verified(alloc_ok = "workspace_constructor")]
    pub fn try_with_capacity(byte_capacity: usize) -> Result<Self, ArenaError> {
        Ok(Self {
            arena: OwnedByteArena::try_with_capacity(byte_capacity)?,
        })
    }

    /// Ensures at least `min_bytes` of backing capacity without shrinking.
    ///
    /// # Errors
    /// Returns [`ArenaError::AllocationFailed`] if reallocation fails.
    #[inline]
    #[verified_engine::verified(alloc_ok = "workspace_prepare")]
    pub fn ensure_capacity(&mut self, min_bytes: usize) -> Result<(), ArenaError> {
        self.arena.try_ensure_capacity(min_bytes)
    }

    /// Returns total usable byte capacity of the underlying [`OwnedByteArena`].
    #[inline]
    #[must_use]
    pub const fn byte_capacity(&self) -> usize {
        self.arena.byte_capacity()
    }

    /// Resets the internal bump cursor to byte `0` for zero-allocation reuse.
    #[inline]
    #[verified_engine::verified]
    pub fn reset(&mut self) {
        self.arena.reset();
    }

    /// Resets and borrows the backing buffer as a fresh [`ByteArena`].
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn as_arena(&mut self) -> ByteArena<'_> {
        self.arena.reset();
        self.arena.as_arena()
    }

    /// Resets and borrows the backing buffer as a [`ByteCursor`] for carving multiple disjoint slices.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn cursor(&mut self) -> ByteCursor<'_> {
        self.arena.reset();
        self.arena.cursor()
    }
}

/// Typed Operations Research domain errors.
pub use crate::error;
/// Stochastic and dynamic-programming inventory control (`EOQ`, `(Q, R)`, Wagner-Whitin, `(s, S)` MDP, newsvendor, bullwhip).
pub mod inventory;
/// Combinatorial network optimization (Hungarian assignment, min-cost flow, 0-1 knapsack, facility location).
pub mod network;
/// Vehicle routing solvers (Held-Karp TSP, Clarke-Wright CVRP, Solomon VRPTW, 2-opt/relocate).
pub mod routing;
/// Deterministic shop and project scheduling (Johnson's rule, CPM, disjunctive job-shop, serial RCPSP).
pub mod scheduling;

use pure_math::theory_verification;

theory_verification!(
    module = "or",
    constants = {},
    test = {
        use approx::assert_relative_eq;
        let mut scratch = OrScratch::with_capacity(64 * 1024);
        // Exact Held-Karp TSP optimum on canonical 4-city symmetric instance (optimal cost = 80.0).
        let dist = [
            0.0, 10.0, 15.0, 20.0, 10.0, 0.0, 35.0, 25.0, 15.0, 35.0, 0.0, 30.0, 20.0, 25.0, 30.0,
            0.0,
        ];
        let tsp = routing::solve_tsp_held_karp(4, &dist, &mut scratch).unwrap();
        assert_relative_eq!(tsp.total_cost, 80.0, epsilon = 1e-12);
        // Exact EOQ optimality: sqrt(2 K D / h) and total cost sqrt(2 K D h).
        let eoq = inventory::solve_eoq(1000.0, 50.0, 2.0).unwrap();
        assert_relative_eq!(eoq.order_quantity, 50_000.0_f64.sqrt(), epsilon = 1e-10);
        assert_relative_eq!(eoq.total_cost, 200_000.0_f64.sqrt(), epsilon = 1e-10);
    }
);
