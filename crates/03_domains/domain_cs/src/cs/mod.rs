// [cite:cs]
//! Computer Science submodules and reusable `CsScratch` arena workspace.

use math_memory::{
    ArenaError, ByteArena, ByteCursor, OwnedByteArena, Pod, SolverWorkspace, Zeroable,
};

/// Preallocated single-buffer scratch workspace over [`OwnedByteArena`] for zero-allocation CS solvers.
///
/// Callers allocate one `CsScratch` up front and reuse it across 3D geometry, computer vision,
/// DSP, streaming sketches, distributed systems, post-quantum cryptography, channel/entropy
/// coding, and formal verification hot loops with zero heap allocations.
#[derive(Clone, Debug, Default)]
pub struct CsScratch {
    arena: OwnedByteArena,
}

impl CsScratch {
    /// Creates an empty zero-capacity [`CsScratch`] without heap allocation.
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

    /// Borrows the underlying [`OwnedByteArena`] mutably.
    #[inline]
    #[must_use]
    #[verified_engine::verified]
    pub fn arena_mut(&mut self) -> &mut OwnedByteArena {
        &mut self.arena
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

impl SolverWorkspace for CsScratch {
    #[inline]
    fn byte_capacity(&self) -> usize {
        self.arena.byte_capacity()
    }

    #[inline]
    fn remaining_bytes(&self) -> usize {
        self.arena.remaining_bytes()
    }

    #[inline]
    fn reset(&mut self) {
        self.arena.reset();
    }

    #[inline]
    fn reborrow(&mut self) -> ByteArena<'_> {
        self.arena.reborrow()
    }

    #[inline]
    fn alloc_slice<T: Pod + Zeroable>(&mut self, len: usize) -> Result<&mut [T], ArenaError> {
        self.arena.alloc_slice(len)
    }
}

/// Instrumented general-purpose algorithms (`sorting`).
pub mod algorithms;
/// Channel error-correction and entropy codecs (`CRC-32`, Hamming `SECDED`, `GF(2^8)` Reed-Solomon, `LDPC`, Polar, `rANS`, `tANS`).
pub mod coding;
/// Post-quantum cryptography (`ML-KEM`, `ML-DSA`), constant-time `ECDSA`/`EdDSA`, and bilinear pairings.
pub mod cryptography;
/// Digital signal processing: STFT/ISTFT, MFCC, Audio EQ Cookbook biquads, Butterworth, FIR, LPC.
pub mod dsp;
/// Typed Computer Science domain error hierarchy (`CsDomainError` and leaf errors).
pub use crate::error;
/// Formal verification solvers (Tseitin `CNF`, watched-literal `CDCL` `SAT`, difference-logic `SMT`, automata, `CTL`/`LTL`).
pub mod formal_verification;
/// 3D computational geometry, `FlatBvh` re-exports, and Marching Cubes `isosurface` extraction.
pub mod geometry;
/// Sublinear streaming sketches: HyperLogLog, Count-Min, Bloom, XorFilter, t-digest, and KLL.
pub mod streaming;
/// Distributed systems & queueing networks: open/closed Jackson networks, VectorClock, QuorumSystem.
pub mod systems;
/// 3D registration & multi-view computer vision: Kabsch-Umeyama, ICP, pinhole calibration, homography, epipolar.
pub mod vision;

use pure_math::theory_verification;

theory_verification!(
    module = "cs",
    constants = {},
    test = {
        let mut scratch = CsScratch::with_capacity(256 * 1024);
        assert_eq!(coding::crc32_ieee(b"123456789"), 0xCBF4_3926);
        let cw = coding::hamming_secded_encode(0x0A).unwrap();
        let dec = coding::hamming_secded_decode(cw ^ 0x10).unwrap();
        assert_eq!(dec.data, 0x0A);
        let cnf =
            formal_verification::CnfView::try_new(2, &[1, 2, -1, 2, 1, -2], &[0, 2, 4, 6]).unwrap();
        let sat =
            formal_verification::solve_sat_in_place(&cnf, 128, &mut [0_i8; 2], None, &mut scratch)
                .unwrap();
        assert_eq!(sat, formal_verification::SatStatus::Sat);
    }
);
