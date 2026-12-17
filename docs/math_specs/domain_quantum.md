# Canonical Mathematical Specification: `domain_quantum`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/03_domains/domain_quantum`](../../crates/03_domains/domain_quantum/README.md), linked to [`papers/references.bib`](../../papers/references.bib) and workspace physics manuscripts.

## 1. Unitary 1D Quantum Cayley Propagation (`quantum`)

### Governing Equations

1D Schrödinger propagation (`CrankNicolson1D`, `CrankNicolsonPropagator1D`) advances wavefunctions via the $O(N)$ tridiagonal Cayley transform:

$$
\left(I + \frac{i\Delta t}{2\hbar}\hat{H}\right)\psi^{n+1} = \left(I - \frac{i\Delta t}{2\hbar}\hat{H}\right)\psi^n
$$

### Citations

- BibTeX keys: [`orszag1972numerical`](../../papers/references.bib#orszag1972numerical) (DOI: `10.1103/PhysRevLett.28.76`), [`Rosner`](../../papers/references.bib#Rosner).
- Literature: Crank & Nicolson (1947), DOI: `10.1017/S0305004100023197`.
- Manuscript: [`papers/quantum_mechanics.tex`](../../papers/quantum_mechanics.tex).

### Stability

Cayley propagation is unconditionally unitary ($\|\psi^{n+1}\|_2 = \|\psi^n\|_2$) for real symmetric $\hat{H}$ and $\Delta t > 0$.

### Domain of Validity

Requires finite potentials $V(x_i)$ and strictly positive `(dx, dt, mass, h_bar)` for `CrankNicolson1D`.

## 2. BCS Superconductivity, Relativistic Geodesics & Nuclear Binding (`solid_state`, `high_energy`, `nuclear`, `standard_model`)

### Governing Equations

Self-consistent finite-temperature $s$-wave BCS pairing (`BcsGapSolver`, `IsotropicBCSModel`) iterates the damped gap operator over single-particle states $|\xi_k| \le \hbar\omega_D$ at bath temperature $T \ge 0\,\text{K}$:

$$
\Delta_{n+1} = (1 - \alpha)\Delta_n + \alpha \sum_{|\xi_k| \le \hbar\omega_D} \frac{V\,\Delta_n}{2\sqrt{\xi_k^2 + \Delta_n^2}} \tanh\!\left(\frac{\sqrt{\xi_k^2 + \Delta_n^2}}{2 k_B T}\right)
$$

`SchwarzschildBlackHole` and `SchwarzschildGeodesicBundle` integrate relativistic 4D Schwarzschild geodesics $\ddot{x}^\mu + \Gamma^\mu_{\alpha\beta}\dot{x}^\alpha\dot{x}^\beta = 0$, and Bethe-Weizsäcker `LiquidDropModel` (`BindingEnergyModel`) computes nuclear binding energy $B(A, Z)$.

### Citations

- BibTeX keys: [`misner1973gravitation`](../../papers/references.bib#misner1973gravitation), [`schwarzschild1916`](../../papers/references.bib#schwarzschild1916), [`Rosner`](../../papers/references.bib#Rosner).
- Manuscripts: [`papers/quantum_mechanics.tex`](../../papers/quantum_mechanics.tex), [`papers/general_relativity_geodesics.tex`](../../papers/general_relativity_geodesics.tex).

### Stability

Linear mixing $\alpha \in (0, 1]$ damps fixed-point oscillations in `BcsGapSolver`; geodesic RK4 integration preserves the metric norm invariant away from the event horizon $r > r_s$.

### Domain of Validity

Requires attractive pairing potential $V > 0$, Debye cutoff $\hbar\omega_D > 0$, tolerance $> 0$, positive black-hole mass $M > 0$, and nucleon counts $A \ge 1$, $0 \le Z \le A$ (`NuclearError`).

```rust
use math_explorer::physics::nuclear::models::{BindingEnergyModel, LiquidDropModel};
use math_explorer::physics::nuclear::types::{AtomicNumber, MassNumber};

let model = LiquidDropModel::new();
let fe56 = model
    .binding_energy_per_nucleon(AtomicNumber::new(26), MassNumber::new(56).unwrap())
    .unwrap();
assert!(fe56 > 8.0 && fe56 < 9.5);
```
