# Canonical Mathematical Specifications

This directory provides canonical 4-part mathematical contracts (governing equations, peer-reviewed bibliography citations, numerical stability bounds, and domains of validity) for public mathematical models, steppers, and solvers across all 18 mathematical and solver crates in OxidizeMath, linked directly to [`papers/references.bib`](../../papers/references.bib) and the LaTeX manuscripts in `papers/`.

## Crate Specifications

- [`math_commons`](math_commons.md): Polynomial and damped Levenberg-Marquardt least-squares curve fitting, stack-compiled AST expressions, exact Bareiss determinant elimination, and Wigner $3j$ / Clebsch-Gordan coupling.
- [`engine_linalg`](engine_linalg.md): `#![no_std]` zero-allocation LU, Cholesky, pivoted Householder QR, Golub-Kahan SVD, Tikhonov regularization, and sparse CSR Conjugate Gradient / restarted GMRES solvers.
- [`engine_diffeq`](engine_diffeq.md): `#![no_std]` deterministic ODE steppers (`Euler`, `RK4`, `Heun`, `Dopri5`, `ImplicitMidpoint`, `GaussLegendre4`, `Sdirk2`), stack `FastEkf` / `KalmanFilter`, multivariate Itô/Stratonovich Euler-Maruyama, Milstein, strong-order-$1.5$ `SRIW1` Stochastic Runge-Kutta, and geometric `B-A-O-A-B` Langevin solvers.
- [`engine_pde`](engine_pde.md): `#![no_std]` 1D/2D/3D fused finite-difference stencils, explicit/Strang-split SPDE steppers, and radix-2 Orszag $2/3$-dealiased semi-implicit Fourier SPDE steppers.
- [`engine_spectral`](engine_spectral.md): `#![no_std]` radix-2 Cooley-Tukey and Bluestein arbitrary-length 1D/2D FFTs, packed Hermitian 1D/2D `RFFT`/`IRFFT`, exact odd/even `fftshift`/`ifftshift`, Bluestein `CZT`, zero-padded cross-correlation, Hann/Blackman `STFT` spectrograms, and orthogonal Haar/Daubechies-4 (`db4`) discrete wavelets.
- [`engine_symbolic`](engine_symbolic.md): `#![no_std]` hash-consed `ByteArena` expression DAGs, memoized higher-order symbolic differentiation, univariate polynomial algebra (Yun square-free factorization, Sturm isolation, resultants), and zero-allocation flat Wengert `ReverseTape<T>` automatic differentiation.
- [`pure_math`](pure_math.md): Arbitrary-precision modular arithmetic, dense linear systems, ODE/PDE solvers, discrete Kalman state estimation, evolutionary replicator dynamics, triangulated cortical surface meshes, symplectic/Langevin momentum dynamics, stochastic/Markov dynamics, optimization (`SGD`, `Adam`, $L_1$ least squares), and partition/quasiperfect number theory.
- [`domain_ai`](domain_ai.md): Multi-layer perceptrons, Transformer multi-head attention, 3D Gaussian Splatting, Score Distillation Sampling, self-calibration, LoRAHub adapter ensembles, GRPO policy optimization, and tabular reinforcement learning.
- [`domain_analytics`](domain_analytics.md): Plackett-Luce and Bradley-Terry rankings, 1PL/2PL/3PL IRT and Samejima GRM psychometrics with Fisher CAT, Leslie/Lefkovitch/Euler-Lotka/Lee-Carter demography, Burrows's Delta and Zipf-Mandelbrot stylometry, prime-limit/Tonnetz/Bjorklund/Plomp-Levelt music theory, and Elo/Glicko-2/market pricing/Dixon-Coles match models.
- [`domain_applied`](domain_applied.md): Spatial/mean-field games, mechanism design, Marching Cubes isosurfaces, closed-loop control plants, favoritism models, and core applied algorithms.
- [`domain_biology`](domain_biology.md): Hodgkin-Huxley membrane excitability, Kuramoto phase synchronization, Turing reaction-diffusion morphogenesis, 2D finite-difference diffusion, FFT Lenia, age-structured cannibalism PDEs, and enzyme kinetics.
- [`domain_climate`](domain_climate.md): Climate-Invariant Encoding and Representation Alignment (`Cera`, `AutoencoderModel`, `PredictorModel`) with Earth Mover's Distance alignment.
- [`domain_cs`](domain_cs.md): Post-quantum cryptography (FIPS 203 `ML-KEM`, FIPS 204 `ML-DSA`, constant-time P-256 `ECDSA`, Ed25519 `EdDSA`, bilinear Tate pairings), channel & entropy coding (`CRC-32`, Hamming `SECDED`, `GF(2^8)` Reed-Solomon, `LDPC`, Arıkan `Polar`, Duda `rANS`/`tANS`), and formal verification (Tseitin `CNF`, watched-literal `CDCL` `SAT`, `QF_IDL` `SMT`, `DFA`/`NFA` automata, and `CTL`/`LTL` Kripke model checkers).
- [`domain_engineering`](domain_engineering.md): Millimeter-wave FMCW radar signal processing, Bluestein Chirp Z-Transform, MIMO/MUSIC estimation, Kalman motion tracking, coupled electrochemical battery degradation, Taylor CNC tool life, and UART frame throughput.
- [`domain_epidemiology`](domain_epidemiology.md): Deterministic compartmental `SIRModel` / `SEIRModel` systems and heterogeneous `NetworkEpidemicModel` contagion dynamics.
- [`domain_finance`](domain_finance.md): Markowitz mean-variance portfolio optimization, Kelly criterion sizing, Black-Scholes-Merton option pricing, Gaussian copulas, market overround/devigging/hedging, and Elo/Glicko-2 competitive ratings.
- [`domain_medicine`](domain_medicine.md): Clinical trial design and Kaplan-Meier/log-rank survival analysis, hierarchical Win Ratio U-statistics, one/two-compartment pharmacokinetics and EKF dosing twins, and FreeSurfer cortical morphometry/GLM.
- [`domain_or`](domain_or.md): Combinatorial vehicle routing (Held-Karp TSP, Clarke-Wright CVRP, Solomon VRPTW), network optimization (Hungarian assignment, CSR min-cost flow, 0-1 knapsack, 1-swap facility location), scheduling (Johnson's rule, CPM, disjunctive job-shop, serial RCPSP), and inventory control (EOQ, `(Q, R)`, Wagner-Whitin, `DiscreteMdp` `(s, S)`, newsvendor, bullwhip effect).
- [`domain_physics`](domain_physics.md): 1D Crank-Nicolson quantum Cayley propagation, non-equilibrium continuum SPDEs (Allen-Cahn, Cahn-Hilliard, Edwards-Wilkinson, KPZ), BCS superconductivity, D2Q9 Lattice Boltzmann, galactic potentials, nuclear mass models, clinical radiotherapy beam gating, and general relativity geodesics.

## 4-Part Docstring Contract

Every public mathematical solver, stepper, or model across the 18 mathematical and solver crates satisfies four verifiable docstring sections (inline or via `#[doc = include_str!("...")]`):

1. **Governing Equation**: Display (`$$...$$`) or inline (`$...$`) LaTeX equation, or compile-time `#[embed_theory("papers/...", label = "...")]` extraction.
2. **Citation**: Peer-reviewed `DOI` / `arXiv` identifier or relative link to the canonical `docs/math_specs/<crate>.md` specification anchored in [`papers/references.bib`](../../papers/references.bib).
3. **`# Stability`**: Algorithmic conditioning, step-size CFL or Lipschitz bounds, damping safeguards, and floating-point precision guarantees.
4. **`# Domain of Validity`**: Admissible parameter ranges, dimensionality invariants, positivity/finiteness preconditions, and typed error boundaries.
