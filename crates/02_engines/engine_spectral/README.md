# `engine_spectral` — `#![no_std]` Bluestein Spectral, Time-Frequency & Wavelet Engine

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated-1f6feb.svg)

> **Maturity Tier:** `Validated` — `#![no_std]` arbitrary-length Fourier, packed Hermitian RFFT, Bluestein Chirp Z-Transform, STFT, cross-correlation, and orthogonal discrete wavelet engine verified against exact DFT benchmarks, Parseval invariants, and zero-allocation runtime gates.

## 1. Overview & Architecture

`engine_spectral` is OxidizeMath's Tier 2 `#![no_std]` spectral, time-frequency, and discrete wavelet solver crate. It unifies power-of-two Cooley-Tukey radix-2 fast paths with Rabiner, Schafer & Rader (1969) Bluestein chirp-convolution transforms over generic [`math_scalars::RealField`] scalars and caller-owned [`math_memory::SolverWorkspace`] arenas, executing arbitrary-length 1D and 2D transforms with zero heap allocations.

Core capabilities:
- **Arbitrary-Length 1D & 2D FFT / IFFT**: Iterative in-place radix-2 butterflies ($N = 2^p$, `0` scratch bytes) composed with modular-phase Bluestein chirp convolution ($N \ne 2^p$) in [`try_fft_1d_inplace`], [`try_ifft_1d_inplace`], [`try_fft_2d_inplace`], and [`try_ifft_2d_inplace`].
- **Packed Hermitian 1D & 2D RFFT / IRFFT**: Conjugate-symmetric real-to-complex ($N \to \lfloor N/2 \rfloor + 1$) and complex-to-real transforms ([`try_rfft_1d`], [`try_irfft_1d`], [`try_rfft_2d`], [`try_irfft_2d`]) for even and odd dimensions.
- **Exact Even/Odd Spectral Shifts, Windows & STFT**: Bijective [`fftshift_index`] and [`ifftshift_index`] mappings, symmetric and DFT-even periodic Hann and Blackman tapers ([`WindowKind`]), and zero-allocation STFT spectrograms ([`try_stft`], [`try_stft_power`]).
- **Zoom Spectra, Lag Estimation & Wavelets**: Arbitrary-spiral and zoom-band Bluestein Chirp Z-Transforms ([`try_czt`], [`try_czt_zoom_band`]), zero-padded linear cross-correlation and delay estimation ([`try_cross_correlate_real`], [`try_estimate_time_delay`]), and orthogonal 1D Haar and Daubechies-4 (`db4`) Mallat pyramids ([`try_dwt_1d`], [`try_idwt_1d`]).
- **Optional `alloc` Convenience Workspaces**: Reusable `FastFourierTransform` and pre-allocated `SpectralAnalyzer2D` workspaces executing post-initialization hot loops with zero dynamic allocations.

```rust
use engine_spectral::{try_fft_1d_inplace, try_ifft_1d_inplace};
use math_memory::ByteArena;
use math_scalars::{Complex, ComplexField};

let mut storage = [0u8; 4096];
let mut ws = ByteArena::new(&mut storage);
let mut signal = [Complex::new(1.0_f64, 0.0); 7];
signal[3] = Complex::new(-2.0, 0.5);
let expected = signal;
try_fft_1d_inplace(&mut signal, &mut ws).unwrap();
try_ifft_1d_inplace(&mut signal, &mut ws).unwrap();
assert!((signal[3] - expected[3]).modulus() < 1.0e-12);
```

## 2. Developer Instructions

Verify bare-metal `#![no_std]`, zero-alloc `serde`, `alloc`, native `std`, and WebAssembly builds from the workspace root:

```bash
cargo run -p xtask -- check-no-std -p engine_spectral
cargo check -p engine_spectral --no-default-features --features serde
cargo check -p engine_spectral --no-default-features --features alloc
cargo check -p engine_spectral --target wasm32-unknown-unknown --all-features
cargo test -p engine_spectral --all-features
```
