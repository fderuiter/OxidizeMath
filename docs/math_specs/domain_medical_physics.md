# Canonical Mathematical Specification: `domain_medical_physics`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/03_domains/domain_medical_physics`](../../crates/03_domains/domain_medical_physics/README.md), linked to [`papers/references.bib`](../../papers/references.bib) and workspace physics manuscripts.

## 1. Clinical Respiratory Beam Gating, Optical Motion & Radiotherapy Dose Kernels (`medical`)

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

## 2. MRI Bloch Dynamics & k-Space Reconstruction (`mri`)

### Governing Equations

Nuclear spin magnetization (`BlochSimulator`) evolves under an external magnetic field $\mathbf{B}(t)$ with longitudinal ($T_1$) and transverse ($T_2$) relaxation, coupled to gradient k-space phase encoding (`k_space_coordinate`, `accumulated_phase`) and 2D inverse FFT image reconstruction (`reconstruct_2d_image`):

$$
\frac{d\mathbf{M}}{dt} = \gamma \mathbf{M} \times \mathbf{B}(t) - \frac{M_x \hat{\mathbf{x}} + M_y \hat{\mathbf{y}}}{T_2} - \frac{(M_z - M_0)\hat{\mathbf{z}}}{T_1}
$$

### Citations

- BibTeX keys: [`kammler2007first`](../../papers/references.bib#kammler2007first), [`parseval1806memoire`](../../papers/references.bib#parseval1806memoire).
- Literature: Bloch (1946), DOI: `10.1103/PhysRev.70.460`.

### Stability

Fourth-order Runge-Kutta integration of the Bloch equations is $O(\Delta t^4)$ accurate for step sizes satisfying $\gamma |\mathbf{B}| \Delta t \ll 1$ and $\Delta t \ll \min(T_1, T_2)$.

### Domain of Validity

Requires finite magnetic fields, strictly positive relaxation constants $T_1 > 0$, $T_2 > 0$, and positive thermodynamic temperature $T > 0\,\text{K}$ for `boltzmann_ratio`.
