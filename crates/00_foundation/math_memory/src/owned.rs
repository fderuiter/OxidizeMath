#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
//! Single-buffer `alloc`-backed [`OwnedByteArena`] aligned to [`MAX_ARENA_ALIGN`].

use crate::arena::{ArenaCheckpoint, ByteArena, ByteCursor, next_arena_id, plan_slice_bytes};
use crate::error::ArenaError;
use crate::region::{
    AlignedBytes, ArenaLayout, ArenaRegion, BitRegion, FlagRegion, MAX_ARENA_ALIGN, RawByteCursor,
};
use crate::views::{BitSlice, FlagSlice};
use crate::workspace::SolverWorkspace;
use alloc::vec::Vec;
use bytemuck::{Pod, Zeroable};

const WORD_BYTES: usize = core::mem::size_of::<u128>();
const MAX_BASE_PAD: usize = MAX_ARENA_ALIGN.saturating_sub(core::mem::align_of::<u128>());

#[inline]
const fn words_for_bytes(bytes: usize) -> Option<usize> {
    if bytes == 0 {
        return Some(0);
    }
    let Some(padded) = bytes.checked_add(MAX_BASE_PAD) else {
        return None;
    };
    Some(padded.div_ceil(WORD_BYTES))
}

#[inline]
fn aligned_base_pad(words: &[u128]) -> usize {
    if words.is_empty() {
        return 0;
    }
    let addr = words.as_ptr() as usize;
    let rem = addr & (MAX_ARENA_ALIGN - 1);
    if rem == 0 { 0 } else { MAX_ARENA_ALIGN - rem }
}

/// Heap-allocated byte arena backed by one buffer aligned to [`MAX_ARENA_ALIGN`] (`16` bytes)
/// across 64-bit, `wasm32-unknown-unknown`, and 32-bit ARM targets (`alloc` feature).
#[derive(Debug)]
pub struct OwnedByteArena {
    words: Vec<u128>,
    byte_len: usize,
    reserved_bytes: usize,
    offset: usize,
    arena_id: usize,
    empty: AlignedBytes<0>,
}

impl Default for OwnedByteArena {
    #[inline]
    fn default() -> Self {
        Self {
            words: Vec::new(),
            byte_len: 0,
            reserved_bytes: 0,
            offset: 0,
            arena_id: next_arena_id(),
            empty: AlignedBytes::new(),
        }
    }
}

impl Clone for OwnedByteArena {
    fn clone(&self) -> Self {
        if self.byte_len == 0 {
            return Self {
                words: Vec::new(),
                byte_len: 0,
                reserved_bytes: self.reserved_bytes,
                offset: self.offset,
                arena_id: next_arena_id(),
                empty: AlignedBytes::new(),
            };
        }
        let mut cloned = Self::with_capacity(self.byte_len);
        cloned.as_bytes_mut().copy_from_slice(self.as_bytes());
        cloned.reserved_bytes = self.reserved_bytes;
        cloned.offset = self.offset;
        cloned
    }
}

impl PartialEq for OwnedByteArena {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.reserved_bytes == other.reserved_bytes
            && self.offset == other.offset
            && self.as_bytes() == other.as_bytes()
    }
}

impl Eq for OwnedByteArena {}

impl OwnedByteArena {
    /// Creates an empty zero-capacity [`OwnedByteArena`] without heap allocation.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            words: Vec::new(),
            byte_len: 0,
            reserved_bytes: 0,
            offset: 0,
            arena_id: 0,
            empty: AlignedBytes::new(),
        }
    }

    /// Fallibly allocates a zero-initialized arena with at least `byte_capacity` bytes.
    ///
    /// # Errors
    /// Returns [`ArenaError::AllocationFailed`] if the allocator rejects the reservation.
    pub fn try_with_capacity(byte_capacity: usize) -> Result<Self, ArenaError> {
        let word_count = words_for_bytes(byte_capacity).ok_or(ArenaError::AllocationFailed {
            requested_bytes: byte_capacity,
        })?;
        let mut words = Vec::new();
        if word_count > 0 {
            words
                .try_reserve_exact(word_count)
                .map_err(|_| ArenaError::AllocationFailed {
                    requested_bytes: byte_capacity,
                })?;
            words.resize(word_count, 0_u128);
        }
        Ok(Self {
            words,
            byte_len: byte_capacity,
            reserved_bytes: 0,
            offset: 0,
            arena_id: next_arena_id(),
            empty: AlignedBytes::new(),
        })
    }

    /// Allocates a zero-initialized arena with `byte_capacity` usable bytes.
    #[must_use]
    pub fn with_capacity(byte_capacity: usize) -> Self {
        Self::try_with_capacity(byte_capacity).expect("OwnedByteArena::with_capacity failed")
    }

    /// Allocates a zero-initialized arena sized for `layout`, reserving `0..layout.total_bytes()`
    /// as a persistent layout floor protected from [`SolverWorkspace`] scratch operations.
    ///
    /// # Errors
    /// Returns [`ArenaError::AllocationFailed`] if the allocator rejects `layout.total_bytes()`.
    #[inline]
    pub fn try_from_layout(layout: &ArenaLayout) -> Result<Self, ArenaError> {
        let reserved = layout.total_bytes();
        let mut arena = Self::try_with_capacity(reserved)?;
        arena.reserved_bytes = reserved;
        arena.offset = reserved;
        Ok(arena)
    }

    /// Allocates a zero-initialized arena sized for `layout`, reserving `0..layout.total_bytes()`
    /// as a persistent layout floor protected from [`SolverWorkspace`] scratch operations.
    #[inline]
    #[must_use]
    pub fn from_layout(layout: &ArenaLayout) -> Self {
        Self::try_from_layout(layout).expect("OwnedByteArena::from_layout failed")
    }

    /// Fallibly grows this arena to at least `min_bytes` usable bytes without shrinking,
    /// preserving `16`-byte backing slice alignment across reallocations on 32-bit targets.
    ///
    /// # Errors
    /// Returns [`ArenaError::AllocationFailed`] if reallocation fails.
    pub fn try_ensure_capacity(&mut self, min_bytes: usize) -> Result<(), ArenaError> {
        if self.arena_id == 0 {
            self.arena_id = next_arena_id();
        }
        if min_bytes <= self.byte_len {
            return Ok(());
        }
        let needed_words = words_for_bytes(min_bytes).ok_or(ArenaError::AllocationFailed {
            requested_bytes: min_bytes,
        })?;
        let old_len = self.byte_len;
        let old_pad = aligned_base_pad(&self.words);
        if needed_words > self.words.len() {
            let extra = needed_words - self.words.len();
            self.words
                .try_reserve(extra)
                .map_err(|_| ArenaError::AllocationFailed {
                    requested_bytes: min_bytes,
                })?;
            self.words.resize(needed_words, 0_u128);
            let new_pad = aligned_base_pad(&self.words);
            if old_len > 0 && new_pad != old_pad {
                let raw = bytemuck::cast_slice_mut::<u128, u8>(&mut self.words);
                raw.copy_within(old_pad..old_pad + old_len, new_pad);
                raw[..new_pad].fill(0);
                raw[new_pad + old_len..].fill(0);
            }
        }
        self.byte_len = min_bytes;
        Ok(())
    }

    /// Grows this arena to at least `min_bytes` usable bytes (no-op if `min_bytes <= byte_capacity()`).
    pub fn ensure_capacity(&mut self, min_bytes: usize) {
        self.try_ensure_capacity(min_bytes)
            .expect("OwnedByteArena::ensure_capacity failed");
    }

    /// Fallibly ensures capacity for `layout` and updates the persistent layout floor to `layout.total_bytes()`.
    ///
    /// # Errors
    /// Returns [`ArenaError::AllocationFailed`] if reallocation fails.
    pub fn try_ensure_layout(&mut self, layout: &ArenaLayout) -> Result<(), ArenaError> {
        let reserved = layout.total_bytes();
        self.try_ensure_capacity(reserved)?;
        self.reserved_bytes = reserved;
        if self.offset < reserved {
            self.offset = reserved;
        }
        Ok(())
    }

    /// Ensures capacity for `layout` and updates the persistent layout floor to `layout.total_bytes()`.
    pub fn ensure_layout(&mut self, layout: &ArenaLayout) {
        self.try_ensure_layout(layout)
            .expect("OwnedByteArena::ensure_layout failed");
    }

    /// Total usable byte capacity of this arena (persistent layout regions plus trailing scratch).
    #[inline]
    #[must_use]
    pub const fn byte_capacity(&self) -> usize {
        self.byte_len
    }

    /// Persistent layout byte floor (`0` unless constructed or updated from an [`ArenaLayout`]).
    #[inline]
    #[must_use]
    pub const fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    /// Current cursor byte offset (`>= self.reserved_bytes()`).
    #[inline]
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.offset
    }

    /// Unallocated scratch bytes remaining from the current cursor to `self.byte_capacity()`.
    #[inline]
    #[must_use]
    pub const fn remaining_bytes(&self) -> usize {
        self.byte_len.saturating_sub(self.offset)
    }

    /// Immutable `16`-byte aligned view of all `self.byte_capacity()` bytes.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        if self.byte_len == 0 {
            return self.empty.as_slice();
        }
        let pad = aligned_base_pad(&self.words);
        &bytemuck::cast_slice::<u128, u8>(&self.words)[pad..pad + self.byte_len]
    }

    /// Mutable `16`-byte aligned view of all `self.byte_capacity()` bytes.
    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        if self.byte_len == 0 {
            return self.empty.as_mut_slice();
        }
        let len = self.byte_len;
        let pad = aligned_base_pad(&self.words);
        &mut bytemuck::cast_slice_mut::<u128, u8>(&mut self.words)[pad..pad + len]
    }

    /// Zeroes all bytes in the backing buffer and resets the cursor to `self.reserved_bytes()`.
    #[inline]
    pub fn clear_zero(&mut self) {
        self.words.fill(0);
        self.offset = self.reserved_bytes;
    }

    /// Captures the current bump cursor offset and arena identity.
    #[inline]
    #[must_use]
    pub const fn checkpoint(&self) -> ArenaCheckpoint {
        ArenaCheckpoint {
            offset: self.offset,
            arena_id: self.arena_id,
        }
    }

    /// Rewinds the bump cursor to `checkpoint`.
    ///
    /// # Errors
    /// Returns [`ArenaError::InvalidCheckpoint`] if `checkpoint` belongs to another arena,
    /// falls below `self.reserved_bytes()`, or exceeds `self.used_bytes()`.
    #[inline]
    pub fn rewind(&mut self, checkpoint: ArenaCheckpoint) -> Result<(), ArenaError> {
        if checkpoint.arena_id != self.arena_id
            || checkpoint.offset > self.offset
            || checkpoint.offset < self.reserved_bytes
        {
            return Err(ArenaError::InvalidCheckpoint {
                checkpoint_offset: checkpoint.offset,
                current_offset: self.offset,
            });
        }
        self.offset = checkpoint.offset;
        Ok(())
    }

    /// Borrows all unreserved bytes above `self.reserved_bytes()` as a fresh [`ByteArena`].
    #[inline]
    #[must_use]
    pub fn as_arena(&mut self) -> ByteArena<'_> {
        let floor = self.reserved_bytes;
        ByteArena::new(&mut self.as_bytes_mut()[floor..])
    }

    /// Creates a non-zeroing [`RawByteCursor`] for simultaneous mutable access to [`ArenaRegion`]s.
    #[inline]
    #[must_use]
    pub fn raw_cursor(&mut self) -> RawByteCursor<'_> {
        RawByteCursor::new(self.as_bytes_mut())
    }

    /// Immutable slice view of a reserved [`ArenaRegion`].
    #[inline]
    #[must_use]
    pub fn region_slice<T: Pod>(&self, region: ArenaRegion<T>) -> &[T] {
        let byte_len = region.byte_len();
        if byte_len == 0 {
            return &[];
        }
        let end = region.byte_offset + byte_len;
        bytemuck::cast_slice(&self.as_bytes()[region.byte_offset..end])
    }

    /// Mutable slice view of a reserved [`ArenaRegion`].
    #[inline]
    pub fn region_slice_mut<T: Pod>(&mut self, region: ArenaRegion<T>) -> &mut [T] {
        let byte_len = region.byte_len();
        if byte_len == 0 {
            return &mut [];
        }
        let end = region.byte_offset + byte_len;
        bytemuck::cast_slice_mut(&mut self.as_bytes_mut()[region.byte_offset..end])
    }

    /// Reads a single boolean flag from a reserved [`FlagRegion`].
    #[inline]
    #[must_use]
    pub fn flag_get(&self, region: FlagRegion, index: usize) -> bool {
        self.region_slice(region.inner)[index] != 0
    }

    /// Mutable [`FlagSlice`] view of a reserved [`FlagRegion`].
    #[inline]
    pub fn flags_mut(&mut self, region: FlagRegion) -> FlagSlice<'_> {
        FlagSlice::from_existing_bytes(self.region_slice_mut(region.inner))
    }

    /// Immutable word view of a reserved [`BitRegion`].
    #[inline]
    #[must_use]
    pub fn bit_words(&self, region: BitRegion) -> &[u64] {
        self.region_slice(region.words)
    }

    /// Mutable [`BitSlice`] view of a reserved [`BitRegion`].
    #[inline]
    pub fn bits_mut(&mut self, region: BitRegion) -> BitSlice<'_> {
        BitSlice::from_existing_words(self.region_slice_mut(region.words), region.bit_len)
    }
}

impl SolverWorkspace for OwnedByteArena {
    #[inline]
    fn byte_capacity(&self) -> usize {
        self.byte_len.saturating_sub(self.reserved_bytes)
    }

    #[inline]
    fn remaining_bytes(&self) -> usize {
        OwnedByteArena::remaining_bytes(self)
    }

    #[inline]
    fn reset(&mut self) {
        self.offset = self.reserved_bytes;
    }

    #[inline]
    fn reborrow(&mut self) -> ByteArena<'_> {
        let start = self.offset;
        ByteArena::new(&mut self.as_bytes_mut()[start..])
    }

    #[inline]
    fn cursor(&mut self) -> ByteCursor<'_> {
        let start = self.offset;
        ByteCursor::new(&mut self.as_bytes_mut()[start..])
    }

    fn alloc_slice<T: Pod + Zeroable>(&mut self, len: usize) -> Result<&mut [T], ArenaError> {
        let start_off = self.offset;
        let full = self.as_bytes_mut();
        let tail = &full[start_off..];
        let addr = tail.as_ptr() as usize;
        let (pad, byte_len, total) = plan_slice_bytes::<T>(addr, tail.len(), len)?;
        if byte_len == 0 {
            return Ok(&mut []);
        }
        let slice_start = start_off + pad;
        let slice_end = slice_start + byte_len;
        self.offset = start_off + total;
        let raw = &mut self.as_bytes_mut()[slice_start..slice_end];
        raw.fill(0);
        let align = core::mem::align_of::<T>();
        let rem = (raw.as_ptr() as usize) & (align - 1);
        bytemuck::try_cast_slice_mut(raw).map_err(|_| ArenaError::UnalignedBuffer {
            align,
            misalignment: rem,
        })
    }
}
