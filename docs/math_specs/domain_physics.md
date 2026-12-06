# Canonical Mathematical Specification: `domain_physics`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/domain_physics`](../../crates/03_domains/domain_physics/README.md), linked to [`papers/references.bib`](../../papers/references.bib) and workspace physics manuscripts.

## 1. BCS Superconductivity, Lattice Boltzmann & Galactic/Nuclear Models (`solid_state`, `fluid_dynamics`, `astrophysics`, `nuclear`)

### Governing Equations

Self-consistent finite-temperature $s$-wave BCS pairing (`BcsGapSolver`, `IsotropicBCSModel`) iterates the damped gap operator over single-particle states $|\xi_k| \le \hbar\omega_D$ at bath temperature $T \ge 0\,\text{K}$:

$$
\Delta_{n+1} = (1 - \alpha)\Delta_n + \alpha \sum_{|\xi_k| \le \hbar\omega_D} \frac{V\,\Delta_n}{2\sqrt{\xi_k^2 + \Delta_n^2}} \tanh\!\left(\frac{\sqrt{\xi_k^2 + \Delta_n^2}}{2 k_B T}\right)
$$

Discrete-velocity BGK Lattice Boltzmann (`D2Q9Model`, `CollisionModel`) relaxes populations $f_i^{\text{out}} = f_i - \frac{1}{\tau}(f_i - f_i^{\text{eq}}(\rho, \mathbf{u}))$, `PotentialTracerSystem` advects Lagrangian streamlines $\dot{\mathbf{x}} = \nabla\phi(\mathbf{x})$ via fourth-order `RungeKutta4` coupled to steady Bernoulli head $p + \frac{1}{2}\rho|\mathbf{u}|^2 = H_0$, `GalaxyModel` evaluates axisymmetric/spherical circular velocity profiles $v_c^2(R) = R\,\partial_R \Phi(R, 0)$, `SchwarzschildBlackHole` and `SchwarzschildGeodesicBundle` integrate relativistic 4D Schwarzschild geodesics $\ddot{x}^\mu + \Gamma^\mu_{\alpha\beta}\dot{x}^\alpha\dot{x}^\beta = 0$ against Newtonian orbits, and Bethe-Weizsaecker `LiquidDropModel` (`BindingEnergyModel`) computes nuclear binding energy $B(A, Z)$.

### Citations

- BibTeX keys: [`misner1973gravitation`](../../papers/references.bib#misner1973gravitation), [`schwarzschild1916`](../../papers/references.bib#schwarzschild1916), [`orszag1972numerical`](../../papers/references.bib#orszag1972numerical) (DOI: `10.1103/PhysRevLett.28.76`), [`Rosner`](../../papers/references.bib#Rosner).
- Manuscripts: [`papers/quantum_mechanics.tex`](../../papers/quantum_mechanics.tex), [`papers/dwarf_galaxy_empirical_dependencies.tex`](../../papers/dwarf_galaxy_empirical_dependencies.tex), [`papers/general_relativity_geodesics.tex`](../../papers/general_relativity_geodesics.tex), [`papers/chaos_theory.tex`](../../papers/chaos_theory.tex).

### Stability

Linear mixing $\alpha \in (0, 1]$ damps fixed-point oscillations in `BcsGapSolver`; D2Q9 BGK relaxation requires $\tau > 0.5$ and low Mach number $|\mathbf{u}| \ll c_s = 1/\sqrt{3}$ for positivity and $L^2$ stability.

### Domain of Validity

Requires attractive pairing potential $V > 0$, Debye cutoff $\hbar\omega_D > 0$, tolerance $> 0$, relaxation time $\tau > 0.5$, positive galactic mass/scale radii ($R > 0$), and nucleon counts $A \ge 1$, $0 \le Z \le A$ (`NuclearError`).

```rust
use math_explorer::physics::nuclear::models::{BindingEnergyModel, LiquidDropModel};
use math_explorer::physics::nuclear::types::{AtomicNumber, MassNumber};

let model = LiquidDropModel::new();
let fe56 = model
    .binding_energy_per_nucleon(AtomicNumber::new(26), MassNumber::new(56).unwrap())
    .unwrap();
assert!(fe56 > 8.0 && fe56 < 9.5);
```

## 2. Clinical Respiratory Beam Gating, Optical Motion & Radiotherapy Dose Kernels (`medical`)

### Governing Equations

Clinical linear-accelerator respiratory gating (`GatingLogic`, `BeamState`, `GatingError`) predicts latency-compensated chest-wall excursion $\hat{A}(t + \tau_{\text{lat}})$ and applies Schmidt-trigger hysteresis around threshold $A_{\text{th}}$ with safety interlocks, alongside TERMA/point-spread dose convolution (`dose`), stereoscopic SGRT optical flow (`optical_motion`), and non-negative L-BFGS-B / Augmented Lagrangian IMRT beamlet fluence optimization and PTV-vs-OAR Pareto frontier sweeps (`ImrtProblem`, `solve_imrt_weights_with_workspace`, `sweep_imrt_pareto_frontier`, Bortfeld 2006 DOI: `10.1088/0031-9155/51/13/R21`):

$$
\hat{A}(t + \tau_{\text{lat}}) = A(t) + v(t)\,\tau_{\text{lat}}, \qquad \min_{\mathbf{0} \le \mathbf{w} \le \mathbf{w}_{\max}} \sum_{i \in \mathcal{T}} \alpha_i (D_i(\mathbf{w}) - p_i)^2 + \sum_{j \in \mathcal{O}} \beta_j \max(0, D_j(\mathbf{w}) - u_j)^2\ \text{s.t.}\ D_j(\mathbf{w}) \le d_j^{\max}
$$

Raw millimeter-wave FMCW radar physics, Bluestein Chirp Z-Transform zoom spectra, MIMO/MUSIC super-resolution, and Kalman tracking reside in [`domain_engineering`](domain_engineering.md).

### Citations

- BibTeX keys: [`kammler2007first`](../../papers/references.bib#kammler2007first), [`parseval1806memoire`](../../papers/references.bib#parseval1806memoire), [`pushpa2022eisenstein`](../../papers/references.bib#pushpa2022eisenstein) (DOI: `10.1007/s40065-022-00360-6`).
- Manuscript: [`papers/mmwave_radiotherapy_setup.tex`](../../papers/mmwave_radiotherapy_setup.tex).

### Stability

Schmidt-trigger deadband $h \ge 0$ prevents chattering across noisy respiratory zero-crossings, while non-finite (`NaN`/`Inf`) amplitude or velocity samples immediately latch `BeamState::SafetyInterlock` until an explicit clinical reset.

### Domain of Validity

Requires positive gating window $A_{\text{th}} > 0$, non-negative hysteresis band $h \ge 0$, non-negative hardware latency $\tau_{\text{lat}} \ge 0$, and an explicit `GatingLogic::arm()` transition prior to beam activation.

## 3. Unitary 1D Quantum Cayley Propagation & Continuum Statistical Mechanics SPDEs (`quantum`, `stat_mech`)

### Governing Equations

1D Schrödinger propagation (`CrankNicolson1D`, `CrankNicolsonPropagator1D`) advances wavefunctions via the $O(N)$ tridiagonal Cayley transform, while non-equilibrium statistical mechanics solvers evolve Model A (`AllenCahn2D`), conserved Model B (`CahnHilliard2D`), linear `EdwardsWilkinson1D`/`EdwardsWilkinson2D`, and nonlinear `KpzModel1D`/`KpzModel2D` fields:

$$
\left(I + \frac{i\Delta t}{2\hbar}\hat{H}\right)\psi^{n+1} = \left(I - \frac{i\Delta t}{2\hbar}\hat{H}\right)\psi^n, \qquad \partial_t h = \nu \nabla^2 h + \frac{\lambda}{2}|\nabla h|^2 + \eta, \qquad \partial_t \phi = M \nabla^2(\phi^3 - \phi - \kappa \nabla^2 \phi) + \nabla \cdot \vec{\eta}
$$

### Citations

- BibTeX keys: [`orszag1972numerical`](../../papers/references.bib#orszag1972numerical) (DOI: `10.1103/PhysRevLett.28.76`), [`orszag1979spectral`](../../papers/references.bib#orszag1979spectral), [`Rosner`](../../papers/references.bib#Rosner).
- Literature: Crank & Nicolson (1947), DOI: `10.1017/S0305004100023197`; Hohenberg & Halperin (1977), DOI: `10.1103/RevModPhys.49.435`; Kardar, Parisi, & Zhang (1986), DOI: `10.1103/PhysRevLett.56.889`.
- Manuscripts: [`papers/quantum_mechanics.tex`](../../papers/quantum_mechanics.tex), [`papers/generative_turbulence.tex`](../../papers/generative_turbulence.tex).

### Stability

Cayley propagation is unconditionally unitary ($\|\psi^{n+1}\|_2 = \|\psi^n\|_2$) for real symmetric $\hat{H}$ and $\Delta t > 0$; radix-2 `step_fourier_dealiased` treats $+\nu|\mathbf{k}|^2$ and $+M\kappa|\mathbf{k}|^4$ implicitly with $2/3$-rule dealiasing, while explicit stencil stepping obeys parabolic/biharmonic CFL bounds.

### Domain of Validity

Requires finite potentials $V(x_i)$ and strictly positive `(dx, dt, mass, h_bar)` for `CrankNicolson1D`; `AllenCahn2D` requires `width, height >= 3`, $M > 0$, $\kappa \ge 0$; `CahnHilliard2D`, `EdwardsWilkinson*`, and `KpzModel*` require grid sizes $\ge 4$ (power-of-two with `BoundaryCondition::Periodic` for Fourier stepping), positive spacings, and $M, \kappa, \nu > 0$.

## 4. Canonical Eikonal Ray Tracing, Caustic Envelopes & Fraunhofer Diffraction (`optics`)

### Governing Equations

Graded-index geometric ray tracing (`EikonalRaySystem`, `HamiltonianRayTracer`) integrates canonical optical path flow $d\tau = ds / n(\mathbf{r})$ with optical momentum $\mathbf{p} = n\frac{d\mathbf{r}}{ds}$ alongside polarized Fresnel interface equations and far-field Fraunhofer diffraction:

$$
\frac{d\mathbf{r}}{d\tau} = \mathbf{p}, \qquad \frac{d\mathbf{p}}{d\tau} = \frac{1}{2}\nabla\bigl(n^2(\mathbf{r})\bigr), \qquad I_{\text{Airy}}(\theta) = I_0 \left(\frac{2 J_1(\pi D \sin\theta / \lambda)}{\pi D \sin\theta / \lambda}\right)^2
$$

### Citations

- BibTeX keys: [`born1999principles`](../../papers/references.bib#born1999principles), [`luneburg1964mathematical`](../../papers/references.bib#luneburg1964mathematical), [`berry1980catastrophe`](../../papers/references.bib#berry1980catastrophe) (DOI: `10.1016/S0079-6638(08)70215-4`).
- Manuscript: [`papers/geometric_optics_and_caustics.tex`](../../papers/geometric_optics_and_caustics.tex).

### Stability

Fourth-order `RungeKutta4<ArrayState<4>>` preserves the optical Hamiltonian $H(\mathbf{r}, \mathbf{p}) = |\mathbf{p}|^2 - n^2(\mathbf{r}) = 0$ to $O(\Delta\tau^4)$ with regularized Eaton cores ($\epsilon \in [0.03, 0.5]$), while `airy_normalized_intensity` switches smoothly between a near-axis Taylor expansion, `bessel_j`, and Hankel's asymptotic series.

### Domain of Validity

Valid in the short-wavelength eikonal limit ($\lambda \ll R$) for geometric ray bundles with positive scale radii $R > 0$ and in the Fraunhofer far-field regime ($L \gg D^2 / \lambda$) with strictly positive wavelength $\lambda > 0$ and aperture dimensions.


