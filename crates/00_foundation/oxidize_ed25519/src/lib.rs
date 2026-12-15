#![no_std]
#![forbid(unsafe_code)]
#![doc = include_str!("../README.md")]

#[cfg(feature = "alloc")]
extern crate alloc;

mod ed25519;
mod field;
/// Fixed-length hexadecimal encoding and decoding helpers.
pub mod hex;
mod point;
mod scalar;
/// Pure-Rust `#![no_std]` zero-allocation FIPS 180-4 SHA-512 implementation.
pub mod sha512;
/// Safe `#![no_std]` `#![forbid(unsafe_code)]` secret zeroization helpers.
pub mod zeroize;

pub use ed25519::{ed25519_public_key, ed25519_sign, ed25519_verify};
#[cfg(feature = "alloc")]
pub use hex::encode_hex_lower;
pub use hex::{decode_hex_fixed, encode_hex_lower_32, encode_hex_lower_64, encode_hex_lower_buf};
pub use sha512::{Sha512, sha512, sha512_slices};
pub use zeroize::{SecretBytes, zeroize_bytes};
