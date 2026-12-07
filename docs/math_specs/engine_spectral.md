# Canonical Mathematical Specification: `engine_spectral`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/02_engines/engine_spectral`](../../crates/02_engines/engine_spectral/README.md), linked to [`papers/references.bib`](../../papers/references.bib).

## 1. Arbitrary-Length 1D & 2D DFT via Cooley-Tukey and Bluestein Chirp Convolution (`radix2`, `bluestein`, `fft2d`)

### Governing Equations

For $x \in \mathbb{C}^N$ over a `RealField` scalar type $T \in \{\text{f32}, \text{f64}\}$, the forward and $1/N$-normalized inverse Discrete Fourier Transforms are:

$$
X_k = \sum_{n=0}^{N-1} x_n e^{-i 2\pi k n / N}, \qquad x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k e^{+i 2\pi k n / N}
$$

When $N = 2^p$, iterative bit-reversal permutation and $\log_2 N$ Cooley-Tukey butterfly stages execute in-place with zero scratch storage. For arbitrary non-power-of-two $N$ (primes, odd grids, composites), Bluestein's identity $2 k n = k^2 + n^2 - (k - n)^2$ reduces the transform to a radix-2 cyclic convolution of length $M = 2^{\lceil \log_2(2N - 1) \rceil}$ with modulo-$2N$ phase reduction $w_n = \exp(\mp i \pi (n^2 \bmod 2N) / N)$.

### Citations

- Literature: Cooley & Tukey (1965), *An Algorithm for the Machine Calculation of Complex Fourier Series*, Math. Comp. `19(90)`, DOI: `10.1090/S0025-5718-1965-0178586-1`; Rabiner, Schafer & Rader (1969), *The Chirp z-Transform Algorithm*, IEEE Trans. Audio Electroacoust. `17(2)`, DOI: `10.1109/TAU.1969.1162034`; Bluestein (1970), DOI: `10.1109/TAU.1970.1162132`.

### Stability

Modulo-$2N$ chirp exponent reduction $(n^2 \bmod 2N)$ keeps trigonometric arguments bounded in $[0, 2\pi)$ without $n^2$ precision loss, bounding backward relative error to $\mathcal{O}(\varepsilon_{\text{mach}} \log N)$.

### Domain of Validity

Requires $N \ge 1$ (`SpectralError::EmptyInput`), finite inputs, and `SolverWorkspace` byte capacity at least `fft_1d_workspace_bytes::<T>(N)` (`0` bytes for $N = 2^p$).

```rust
use engine_spectral::{fft_1d_workspace_bytes, try_fft_1d_inplace, try_ifft_1d_inplace};
use math_memory::OwnedByteArena;
use math_scalars::Complex;

let mut buf: Vec<Complex<f64>> = (0..17)
    .map(|k| Complex::new((k as f64 * 0.3).cos(), (k as f64 * 0.2).sin()))
    .collect();
let orig = buf.clone();
let mut ws = OwnedByteArena::try_with_capacity(fft_1d_workspace_bytes::<f64>(17)).unwrap();
try_fft_1d_inplace(&mut buf, &mut ws).unwrap();
try_ifft_1d_inplace(&mut buf, &mut ws).unwrap();
assert!((buf[5] - orig[5]).norm() < 1e-12);
```

## 2. Packed Hermitian `RFFT`/`IRFFT`, `fftshift`/`ifftshift`, `CZT`, and Cross-Correlation (`rfft`, `shift`, `czt`, `correlation`)

### Governing Equations

Real sequences $x \in \mathbb{R}^N$ satisfy conjugate symmetry $X_{N-k} = \overline{X_k}$, storing $\lfloor N/2 \rfloor + 1$ bins in 1D and $H \times (\lfloor W/2 \rfloor + 1)$ bins in 2D. Exact zero-frequency centering on even and odd grids satisfies the bijection $\operatorname{ifftshift}(\operatorname{fftshift}(k, N), N) = k$ with $\operatorname{fftshift}(k, N) = (k + \lfloor N/2 \rfloor) \bmod N$ and $\operatorname{ifftshift}(d, N) = (d + N - \lfloor N/2 \rfloor) \bmod N$. General $M$-bin Chirp Z-Transforms evaluate $X_k = \sum_{n=0}^{N-1} x_n A^{-n} W^{nk}$, and zero-padded linear cross-correlation evaluates:

$$
R_{12}[\ell] = \mathcal{F}^{-1}\!\left\{\overline{\mathcal{F}(\tilde{s}_1)} \odot \mathcal{F}(\tilde{s}_2)\right\}[\ell \bmod L], \qquad L = 2^{\lceil \log_2(2N - 1) \rceil}, \qquad \Delta t = \frac{\arg\max_{\ell} R_{12}[\ell]}{f_s}
$$

### Citations

- Literature: Rabiner, Schafer & Rader (1969), DOI: `10.1109/TAU.1969.1162034`; Oppenheim & Schafer (2009), *Discrete-Time Signal Processing* (3rd ed.), Prentice Hall.

### Stability

Zero-padding to $L \ge 2N - 1$ eliminates circular wrap-around lag aliasing across $[-(N-1), N-1]$; unit-circle zoom CZT ($|A| = |W| = 1$) maintains $\mathcal{O}(\varepsilon_{\text{mach}} \log(N + M))$ relative accuracy.

### Domain of Validity

Requires finite signal samples, strictly positive finite `sample_rate > 0` and spiral radii $|A|, |W| > 0$ (`SpectralError::InvalidParameter` / `SpectralError::NonFiniteInput`), and matching slice capacities.

```rust
use engine_spectral::{fftshift_index, ifftshift_index};

for len in [5_usize, 32, 33] {
    for k in 0..len {
        assert_eq!(ifftshift_index(fftshift_index(k, len), len), k);
    }
    assert_eq!(ifftshift_index(len / 2, len), 0);
}
```

## 3. Apodization Windows, `STFT` Spectrograms, and Orthogonal Wavelets (`windows`, `stft`, `wavelet`)

### Governing Equations

Windowed Short-Time Fourier Transforms evaluate $S[m, k] = \sum_{n=0}^{W-1} x[mH + n]\, w[n]\, e^{-i 2\pi k n / W}$ using symmetric or DFT-even Hann and three-term Blackman tapers. Periodic orthogonal 1D Discrete Wavelet Transforms (`Haar` and 4-tap Daubechies-4 `Db4`) apply quadrature mirror filterbanks $(h, g)$ with $g_m = (-1)^m h_{L - 1 - m}$:

$$
a_i = \sum_{m=0}^{L-1} h_m\, x_{(2i + m) \bmod N}, \qquad d_i = \sum_{m=0}^{L-1} g_m\, x_{(2i + m) \bmod N}, \qquad \|a\|_2^2 + \|d\|_2^2 = \|x\|_2^2
$$

### Citations

- Literature: Harris (1978), *On the Use of Windows for Harmonic Analysis with the Discrete Fourier Transform*, Proc. IEEE `66(1)`, DOI: `10.1109/PROC.1978.10837`; Daubechies (1988), *Orthonormal Bases of Compactly Supported Wavelets*, Comm. Pure Appl. Math. `41(7)`, DOI: `10.1002/cpa.3160410705`.

### Stability

Orthogonal QMF banks satisfy $\kappa_2(W) = 1$, preserving $\ell_2$ energy and reconstructing signals within $\mathcal{O}(J \varepsilon_{\text{mach}})$ across $J$ Mallat decomposition levels.

### Domain of Validity

`STFT` requires $L \ge W \ge 1$ and $H \ge 1$ (`SpectralError::InvalidWindowConfig`); $J$-level `DWT`/`IDWT` requires $N \ge 2^J$ divisible by $2^J$ (`SpectralError::InvalidWaveletLevel`).

```rust
use engine_spectral::{WaveletKind, dwt_1d_workspace_bytes, try_dwt_1d, try_idwt_1d};
use math_memory::OwnedByteArena;

let mut x = [1.0_f64, -0.5, 2.0, 0.25, -1.25, 0.75, 1.5, -0.25];
let orig = x;
let mut ws = OwnedByteArena::try_with_capacity(dwt_1d_workspace_bytes::<f64>(8)).unwrap();
try_dwt_1d(&mut x, 2, WaveletKind::Db4, &mut ws).unwrap();
try_idwt_1d(&mut x, 2, WaveletKind::Db4, &mut ws).unwrap();
assert!((x[3] - orig[3]).abs() < 1e-13);
```
