# Canonical Mathematical Specification: `domain_cs`

This specification documents the governing equations, peer-reviewed literature references, numerical stability guarantees, and domains of validity for `domain_cs` (`oxidizemath::cs`).

## 1. Computational Geometry & Isosurface Extraction (`cs::geometry`)

- **Governing Equation**: Level-set surface $S_c = \{\mathbf{x} \in \mathbb{R}^3 : f(\mathbf{x}) = c\}$ extracted via trilinear edge interpolation $\mathbf{p} = \mathbf{p}_a + \frac{c - f_a}{f_b - f_a}(\mathbf{p}_b - \mathbf{p}_a)$ over Marching Cubes LUTs, with cutting-plane cap closure and outward-oriented manifold winding.
- **Substrate**: `oxidize_core::mesh::FlatBvh` (iterative SAH bounding-volume hierarchy over `OwnedByteArena` SoA regions) for $O(\log N)$ nearest-point queries.
- **References**: Lorensen & Cline (1987), DOI `10.1145/37401.37422`; Wald (2007), DOI `10.1109/RT.2007.4342588`.
- **Stability & Domain of Validity**: Rejects non-finite spacings/isovalues and grids smaller than $2 \times 2 \times 2$; `extract_*_into` runs with zero heap allocations after workspace warmup.

## 2. 3D Registration & Multi-View Computer Vision (`cs::vision`)

- **Kabsch-Umeyama**: Minimizes $\sum_i \| s R \mathbf{p}_i + \mathbf{t} - \mathbf{q}_i \|_2^2$ via $3 \times 3$ Jacobi SVD of the cross-covariance matrix $\Sigma = U D V^T$, setting $R = U \operatorname{diag}(1, 1, \det(UV^T)) V^T \in SO(3)$ (Umeyama 1991, DOI `10.1109/34.88573`).
- **Point-to-Plane ICP**: Minimizes $\sum_i ((\mathbf{R}\mathbf{p}_i + \mathbf{t} - \mathbf{q}_i) \cdot \mathbf{n}_i)^2$ via damped $6 \times 6$ linearized Gauss-Newton updates mapped onto $SO(3)$ with exact Rodrigues exponentials and `FlatBvh` nearest-neighbor lookups (Chen & Medioni 1992).
- **Pinhole Calibration, Homography, Epipolar & Triangulation**: Normalized DLT ($2N \times 12$ / $2N \times 9$ / $N \times 9$ SVD via `engine_linalg::svd_jacobi`), RQ decomposition into $K[R \mid \mathbf{t}]$, deterministic `OxidizeRng` RANSAC homography, rank-2 enforced 8-point fundamental matrix $F$ (Hartley 1997, DOI `10.1109/34.601246`), essential decomposition $E = K_2^T F K_1$, and 4-row linear DLT triangulation (Hartley & Zisserman 2004).

## 3. Digital Signal Processing (`cs::dsp`)

- **STFT / COLA ISTFT & MFCC**: Arena-backed `engine_spectral` STFT/IRFFT with periodic Hann/Hamming/Blackman-Harris/Kaiser windows and squared-window overlap-add normalization $\hat{x}[t] = \frac{\sum_m w_{t-mH} \operatorname{IRFFT}(S_m)[t-mH]}{\sum_m w_{t-mH}^2}$ (Griffin & Lim 1984, DOI `10.1109/TASSP.1984.1164317`), followed by triangular Mel filterbanks and Type-II DCT.
- **Audio EQ Cookbook Biquads & Butterworth IIR**: Bilinear-transform direct-form-II transposed biquads (`lowpass`, `highpass`, `bandpass`, `notch`, `peaking_eq`, `low_shelf`, `high_shelf`) and cascaded $N$-th order Butterworth sections (Bristow-Johnson 2005).
- **Windowed-Sinc FIR & Levinson-Durbin LPC**: Linear-phase windowed-sinc FIR convolution and $O(p^2)$ Levinson-Durbin recursion with Schur-Cohn stability check $|k_m| < 1$ (Makhoul 1975, DOI `10.1109/PROC.1975.9792`).

## 4. Sublinear Streaming Sketches (`cs::streaming`)

- **HyperLogLog**: Harmonic-mean cardinality estimator over $m = 2^p$ registers backed by `OwnedByteArena` with small-range LinearCounting and large-range corrections, relative standard error $\approx 1.04/\sqrt{m}$ (Flajolet et al. 2007).
- **Count-Min Sketch**: $d \times w$ conservative point-frequency estimator with additive error $\le \varepsilon \|\mathbf{a}\|_1$ with probability $\ge 1 - \delta$ (Cormode & Muthukrishnan 2005, DOI `10.1016/j.jalgor.2003.12.001`).
- **Bloom & Static XorFilter**: Double-hashed bitset `BloomFilter` and 3-wise peeling `XorFilter` (~1.23 bytes/key, zero false negatives; Graf & Lemire 2020, DOI `10.1145/3376122`).
- **t-digest & KLL Sketch**: Scale-function $k_1(q) = \frac{\delta}{2\pi}\arcsin(2q - 1)$ centroid clustering (`TDigest`, Dunning & Ertl 2019) and deterministic compactor hierarchy (`KllSketch`, Karnin, Lang & Liberty 2016).

## 5. Distributed Systems & Queueing Networks (`cs::systems`)

- **Open & Closed Jackson Networks**: Open traffic equations $(I - P^T)\boldsymbol{\lambda} = \boldsymbol{\gamma}$ solved via `engine_linalg` partial-pivoting LU in `CsScratch`, rejecting $\rho_i \ge 1$; closed single-server networks solved via exact $O(KN)$ Mean Value Analysis (Jackson 1957; Reiser & Lavenberg 1980, DOI `10.1145/322186.322195`). Re-exports Tier-1 `ErlangBTrunk`, `Mg1Queue`, and `MmcQueue`.
- **Vector Clocks & Quorum Systems**: Fixed-capacity `VectorClock<const N: usize>` partial-order comparison (Mattern 1989) and 64-bit bitmask `QuorumSystem` intersection, minimality, Gifford $R + W > N \land 2W > N$ checks, and exact availability evaluation.
