//! Safe `#![no_std]`, `#![forbid(unsafe_code)]` memory zeroization helpers and RAII drop guards.

use core::hint::black_box;
use core::sync::atomic::{Ordering, compiler_fence};

/// Overwrites every byte in `buf` with zero and emits an optimization barrier so the compiler
/// does not elide the clearing stores.
pub fn zeroize_bytes(buf: &mut [u8]) {
    for slot in buf.iter_mut() {
        *slot = black_box(0u8);
    }
    black_box(buf);
    compiler_fence(Ordering::SeqCst);
}

/// Overwrites every `u32` word in `buf` with zero with an optimization barrier.
pub(crate) fn zeroize_u32s(buf: &mut [u32]) {
    for slot in buf.iter_mut() {
        *slot = black_box(0u32);
    }
    black_box(buf);
    compiler_fence(Ordering::SeqCst);
}

/// Overwrites every `u64` word in `buf` with zero with an optimization barrier.
pub(crate) fn zeroize_u64s(buf: &mut [u64]) {
    for slot in buf.iter_mut() {
        *slot = black_box(0u64);
    }
    black_box(buf);
    compiler_fence(Ordering::SeqCst);
}

/// Stack-allocated secret byte buffer that zeroizes its contents when dropped.
pub struct SecretBytes<const N: usize>([u8; N]);

impl<const N: usize> SecretBytes<N> {
    /// Wraps `bytes` in a zeroizing guard.
    #[must_use]
    pub const fn new(bytes: [u8; N]) -> Self {
        Self(bytes)
    }

    /// Borrows the underlying byte array.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; N] {
        &self.0
    }

    /// Borrows the underlying byte array mutably.
    #[must_use]
    pub const fn as_bytes_mut(&mut self) -> &mut [u8; N] {
        &mut self.0
    }
}

impl<const N: usize> Drop for SecretBytes<N> {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}
