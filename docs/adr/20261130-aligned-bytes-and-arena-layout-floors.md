# ADR 20261130: 16-Byte `AlignedBytes` Stack Buffers and Reserved `ArenaLayout` Floors

## Status
Accepted (2026-11-30)

## Context

`math_memory` provides `#![no_std]`, `#![forbid(unsafe_code)]` deterministic layout planning (`ArenaLayout` / `RawByteCursor`) and dynamic bump arenas (`ByteArena` / `OwnedByteArena`). Six structural gaps existed across the memory foundation and its `SolverWorkspace` wrappers:

1. `MAX_ARENA_ALIGN` was set to `align_of::<u128>()` (`8` on `wasm32-unknown-unknown` and `thumbv7em-none-eabihf`) and stack callers passed raw `[u8; N]` (`align == 1`) into `ByteArena::new` or `RawByteCursor::new`, while `OwnedByteArena` relied solely on `Vec<u128>` whose alignment drops to `8` bytes on 32-bit targets.
2. `RawByteCursor::try_region_mut` split its underlying byte tail and mutated `base_offset` before checking target pointer alignment, leaving cursor state corrupted on misaligned buffers and reporting `InvalidAlignment` instead of a buffer misalignment diagnostic.
3. Downstream workspace sizers appended ad-hoc `+ 64`, `+ 128`, or `.saturating_add(16)` byte/element slack constants instead of querying `ArenaLayout` for exact worst-case unaligned padding.
4. `OwnedByteArena` constructed from an `ArenaLayout` initialized `offset = 0` and reset `SolverWorkspace` cursors to byte `0`, allowing transient `SolverWorkspace` calls to overwrite persistent `ArenaRegion` state.
5. All three slice-backed `SolverWorkspace` wrappers (`math_scalars::ScalarWorkspace`, `engine_linalg::LinalgWorkspace`, and `math_commons::math_kernel::types::ScalarWorkspace`) destructively shortened their backing slice in `alloc_slice` with an empty `reset()`, while `math_scalars::ScalarWorkspace::alloc_slice` over-estimated alignment padding on already-aligned slices and rejected `0`-length allocations on empty workspaces.
6. `Dual<T>` lacked `#[repr(C)]` and `bytemuck::{Pod, Zeroable}` implementations, `FlagSlice` / `BitSlice` derived raw slice equality (exposing non-canonical `true` bytes and unused trailing bit positions), and `ArenaCheckpoint` validated only numeric offsets without checking arena or reborrow frame identity.

## Decision

1. Set `MAX_ARENA_ALIGN = 16` across all targets and export `#[repr(C, align(16))] pub struct AlignedBytes<const N: usize>(pub [u8; N])` from `math_memory` (and `math_scalars`) for deterministic 16-byte aligned stack buffers.
2. Over-allocate `MAX_ARENA_ALIGN.saturating_sub(align_of::<u128>())` (`0` bytes on 64-bit targets, `8` bytes on 32-bit targets) inside `OwnedByteArena` (using `AlignedBytes<0>` when empty) so `as_bytes` / `as_bytes_mut` always start on a `16`-byte boundary across `x86_64`, `wasm32-unknown-unknown`, and `thumbv7em-none-eabihf`, realigning preserved bytes when `try_ensure_capacity` shifts pointer alignment mod 16 on 32-bit targets.
3. Add `ArenaError::UnalignedBuffer { align, misalignment }` (`MEM-008`), map it in `math_commons::error::MathError`, and validate pointer alignment in `RawByteCursor::try_region_mut` before mutating `tail` or `base_offset`.
4. Track `max_align` on `ArenaLayout`, expose `ArenaLayout::padded_bytes_for_unaligned()`, and replace hardcoded `+ 64`, `+ 128`, and `.saturating_add(16)` padding across all 7 workspace sizers (`glm_workspace_bytes`, `radar_surface_workspace_bytes`, `svd_decomposition_workspace_bytes`, `linalg_solve_workspace_bytes`, `CorrelationMatrix::workspace_bytes`, `WasmLinalgWorkspace::try_new`, and `WasmSdeWorkspace::try_new`).
5. Track `reserved_bytes` on `OwnedByteArena` (`from_layout`, `try_from_layout`, `ensure_layout`, `try_ensure_layout`) so `SolverWorkspace` operations (`byte_capacity`, `remaining_bytes`, `alloc_slice`, `reborrow`, `cursor`, `reset`), `as_arena`, `clear_zero`, and `rewind` operate strictly at or above `reserved_bytes`, leaving persistent `ArenaRegion` data intact.
6. Replace destructive slice shortening with non-destructive `byte_offset` cursors in all 3 `SolverWorkspace` wrappers so `reset()` restores full `byte_capacity`, and add a zero-length fast path plus exact runtime pointer alignment calculation to `math_scalars::ScalarWorkspace::alloc_slice`.
7. Mark `Dual<T>` `#[repr(C)]` with generic `Zeroable` and `Pod` implementations, implement observational `PartialEq` / `Eq` on `FlagSlice` and `BitSlice`, and attach monotonic `AtomicUsize` arena IDs to `ByteArena`, `OwnedByteArena`, and `ArenaCheckpoint` so cross-arena or cross-reborrow `rewind` fails closed with `ArenaError::InvalidCheckpoint`.

## Consequences

- **Positive:** 16-byte alignment is guaranteed safely without `unsafe` in `math_memory` across host, WASM, and Cortex-M targets; persistent `ArenaLayout` regions cannot be overwritten by `SolverWorkspace` scratch calls; `reset()` restores full capacity across all workspace types; and `Dual<f32>` / `Dual<f64>` work natively with `ByteArena::alloc_slice`.
- **Neutral:** Additive methods in `math_memory` and `math_scalars` require regenerating `apps/unified_verification/api_baseline.json` while preserving all existing signatures in `Certified` crates.
