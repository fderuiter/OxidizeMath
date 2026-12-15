//! Fixed-length hexadecimal encoding and decoding helpers for Ed25519 keys and signatures.

const HEX_LOWER: &[u8; 16] = b"0123456789abcdef";

/// Encodes `bytes` as lowercase ASCII hex into `out`, returning the number of bytes written
/// (`bytes.len() * 2`) or `None` if `out.len() < bytes.len() * 2`.
#[must_use]
pub fn encode_hex_lower_buf(bytes: &[u8], out: &mut [u8]) -> Option<usize> {
    let needed = bytes.len().checked_mul(2)?;
    if out.len() < needed {
        return None;
    }
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX_LOWER[usize::from(b >> 4)];
        out[i * 2 + 1] = HEX_LOWER[usize::from(b & 0x0f)];
    }
    Some(needed)
}

/// Encodes a 32-byte array as 64 lowercase ASCII hex bytes without heap allocation.
#[must_use]
pub fn encode_hex_lower_32(bytes: &[u8; 32]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX_LOWER[usize::from(b >> 4)];
        out[i * 2 + 1] = HEX_LOWER[usize::from(b & 0x0f)];
    }
    out
}

/// Encodes a 64-byte array as 128 lowercase ASCII hex bytes without heap allocation.
#[must_use]
pub fn encode_hex_lower_64(bytes: &[u8; 64]) -> [u8; 128] {
    let mut out = [0u8; 128];
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX_LOWER[usize::from(b >> 4)];
        out[i * 2 + 1] = HEX_LOWER[usize::from(b & 0x0f)];
    }
    out
}

/// Encodes `bytes` as a lowercase hexadecimal `String`.
#[cfg(feature = "alloc")]
#[must_use]
pub fn encode_hex_lower(bytes: &[u8]) -> alloc::string::String {
    let mut out = alloc::string::String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(char::from(HEX_LOWER[usize::from(b >> 4)]));
        out.push(char::from(HEX_LOWER[usize::from(b & 0x0f)]));
    }
    out
}

/// Decodes an exact-length lowercase or uppercase hexadecimal string into `[u8; N]`.
#[must_use]
pub fn decode_hex_fixed<const N: usize>(hex: &str) -> Option<[u8; N]> {
    if hex.len() != N * 2 || !hex.is_ascii() {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; N];
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
