// [cite:cs]
//! Computer Science domain solvers: 3D geometry/isosurface, computer vision, DSP,
//! sublinear streaming sketches, and distributed systems.

use math_memory::{OwnedByteArena, SolverWorkspace};

/// Reusable zero-allocation scratch workspace backed by [`OwnedByteArena`] for `domain_cs` solvers.
#[derive(Debug, Clone, Default)]
pub struct CsScratch {
    arena: OwnedByteArena,
}

impl CsScratch {
    /// Creates a new scratch workspace preallocated with `capacity_bytes` bytes.
    #[must_use]
    pub fn with_capacity(capacity_bytes: usize) -> Self {
        Self {
            arena: OwnedByteArena::with_capacity(capacity_bytes),
        }
    }

    /// Ensures at least `capacity_bytes` bytes are available in the backing arena.
    pub fn ensure_capacity(&mut self, capacity_bytes: usize) {
        let _ = self.arena.try_ensure_capacity(capacity_bytes);
    }

    /// Resets the scratch bump pointer to zero without freeing memory.
    #[verified_engine::verified]
    pub fn reset(&mut self) {
        self.arena.reset();
    }

    /// Borrows the underlying [`OwnedByteArena`] mutably.
    #[must_use]
    #[verified_engine::verified]
    pub fn arena_mut(&mut self) -> &mut OwnedByteArena {
        &mut self.arena
    }
}

/// Digital signal processing: STFT/ISTFT, MFCC, Audio EQ Cookbook biquads, Butterworth, FIR, LPC.
pub mod dsp;
/// Typed Computer Science domain error hierarchy (`CsDomainError` and leaf errors).
pub use crate::error;
/// 3D computational geometry, `FlatBvh` re-exports, and Marching Cubes `isosurface` extraction.
pub mod geometry;
/// Sublinear streaming sketches: HyperLogLog, Count-Min, Bloom, XorFilter, t-digest, and KLL.
pub mod streaming;
/// Distributed systems & queueing networks: open/closed Jackson networks, VectorClock, QuorumSystem.
pub mod systems;
/// 3D registration & multi-view computer vision: Kabsch-Umeyama, ICP, pinhole calibration, homography, epipolar.
pub mod vision;
