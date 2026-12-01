# `pure_coding`

`#![no_std]` zero-allocation finite field arithmetic ($\mathbb{F}_p$, $\mathbb{F}_{p^m}$, $\mathbb{F}_{2^m}$), polynomials over finite fields, $[n, k, d]_q$ linear block codes, cyclic codes, and Berlekamp-Massey Reed-Solomon error-correcting decoders in Tier 1 (`crates/01_pure`).

## 1. Overview & Architecture

- **Prime & Extension Finite Fields (`gf_prime`, `gf_ext`)**: Generic `FiniteField` trait, prime fields `GfPrime<P>` ($\mathbb{F}_p$) with extended-Euclidean inversion, polynomial quotient extension fields `GfExtField<P, M>` ($\mathbb{F}_{p^m} \cong \mathbb{F}_p\[x\]/(f(x))$), and carry-less binary extension scalars `Gf2m<M, POLY>` (`Gf4`, `Gf8`, `Gf16`, `Gf256Prim`).
- **Finite-Field Polynomials (`gf_poly`)**: Slice-backed polynomial addition, subtraction, Cauchy multiplication, Euclidean division with remainder, monic GCD, Horner evaluation, and characteristic-aware formal derivatives.
- **Linear Block & Syndrome Codes (`linear_code`)**: Validated $[n, k, d]_q$ generator $G$ and parity-check $H$ matrices ($G H^\top = 0$), bounded-weight coset-leader syndrome decoding (`solve_syndrome_decode`), and exact single-error-correcting **Hamming $[7, 4, 3]_2$** (`Hamming74Code`).
- **Cyclic & Binary Golay Codes (`cyclic`)**: Polynomial quotient codes over $\mathbb{F}_q\[x\]/(x^n - 1)$ and the perfect 3-error-correcting **Binary Golay $[23, 12, 7]_2$** code (`Golay23Code`).
- **Reed-Solomon Codes (`reed_solomon`)**: Narrow-sense Reed-Solomon systematic encoding and Berlekamp-Massey + Chien + Forney decoding (`solve_berlekamp_massey`), including **`Rs1511Gf16`** ($[15, 11, 5]_{16}$).

## 2. Developer Instructions

```rust
use pure_coding::{Gf16, Golay23Code, Hamming74Code, Rs1511Gf16};

let cw = Hamming74Code::encode_bits([1, 0, 1, 1]).unwrap();
let mut noisy = cw;
noisy[2] ^= 1;
let (msg, errs) = Hamming74Code::decode_bits(noisy).unwrap();
assert_eq!((msg, errs), ([1, 0, 1, 1], 1));

let g_cw = Golay23Code::encode_u32(0xA5B).unwrap();
let (g_msg, g_errs) = Golay23Code::decode_u32(g_cw ^ (1 << 0) ^ (1 << 11) ^ (1 << 22)).unwrap();
assert_eq!((g_msg, g_errs), (0xA5B, 3));

let rs = Rs1511Gf16::new();
let rs_msg = [Gf16::new(3); 11];
let mut rs_cw = rs.encode(&rs_msg).unwrap();
rs_cw[1] = rs_cw[1] + Gf16::new(9);
rs_cw[13] = rs_cw[13] + Gf16::new(5);
let (decoded, count) = rs.decode(&rs_cw).unwrap();
assert_eq!((decoded, count), (rs_msg, 2));
```
