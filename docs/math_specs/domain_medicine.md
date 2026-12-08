# Canonical Mathematical Specification: `domain_medicine`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/03_domains/domain_medicine`](../../crates/03_domains/domain_medicine/README.md), linked to peer-reviewed biostatistics, clinical pharmacology, and neuroimaging literature.

## 1. Clinical Trials & Win Ratio (`medicine::clinical_trials`, `medicine::win_ratio`)

### Governing Equations

Kaplan-Meier survival estimation, Mantel-Haenszel log-rank testing, and Finkelstein-Schoenfeld / Pocock hierarchical Win Ratio U-statistics evaluate treatment superiority across prioritized clinical endpoints:

$$
\hat{S}(t) = \prod_{t_i \le t} \left(1 - \frac{d_i}{n_i}\right), \qquad
\widehat{\text{WR}} = \frac{N_w}{N_l}, \qquad
\text{NB} = \frac{N_w - N_l}{N_T N_C}
$$

### Citations

- Kaplan, E. L. & Meier, P. (1958), *Nonparametric Estimation from Incomplete Observations*, *J. Amer. Statist. Assoc.* 53(282), 457–481, DOI: `10.1080/01621459.1958.10501452`.
- Pocock, S. J., Ariti, C. A., Collier, T. J., & Wang, D. (2012), *The win ratio: a new approach to the analysis of composite endpoints in clinical trials based on clinical priorities*, *European Heart Journal* 33(2), 176–182, DOI: `10.1093/eurheartj/ehr352`.
- Bebu, I. & Lachin, J. M. (2016), *Large sample inference for a win ratio analysis of a composite outcome based on prioritized components*, *Biostatistics* 17(1), 178–187, DOI: `10.1093/biostatistics/kxv032`.

### Stability

All survival and win-ratio p-values and confidence intervals are computed via pure-Rust `pure_math::pure_math::special_functions::gamma_beta` (`erfc`, `erfc_inv`, `regularized_gamma_q`) without external `statrs` dependencies, guarding against zero-variance denominators and tied event timestamps.

### Domain of Validity

Requires finite nonnegative survival times $t \ge 0$, non-empty treatment and control cohorts, and strictly positive sample sizes for power/sample-size calculations.

## 2. Pharmacokinetics & Cortical Morphometry (`medicine::pharmacokinetics`, `medicine::freesurfer`)

### Governing Equations

One- and two-compartment oral/IV pharmacokinetics solve linear absorption-elimination ODEs and closed-loop EKF digital-twin dosing (`engine_diffeq::ekf::FastEkf`), while FreeSurfer cortical morphometry computes symmetric white-to-pial surface thickness and mass-univariate GLM vertex inference:

$$
C(t) = \frac{F D k_a}{V_d (k_a - k_e)} \bigl(e^{-k_e t} - e^{-k_a t}\bigr), \qquad
\hat{\boldsymbol{\beta}} = (X^\top X)^{-1} X^\top \mathbf{y}, \qquad
t_c = \frac{\mathbf{c}^\top \hat{\boldsymbol{\beta}}}{\sqrt{\hat{\sigma}^2 \mathbf{c}^\top (X^\top X)^{-1} \mathbf{c}}}
$$

### Citations

- Rowland, M. & Tozer, T. N. (2011), *Clinical Pharmacokinetics and Pharmacodynamics: Concepts and Applications*, 4th ed., Lippincott Williams & Wilkins.
- Fischl, B. & Dale, A. M. (2000), *Measuring the thickness of the human cerebral cortex from magnetic resonance images*, *PNAS* 97(20), 11050–11055, DOI: `10.1073/pnas.200033797`.

### Stability

The `k_a -> k_e` resonance limit in one-compartment absorption transitions smoothly to the analytical $t e^{-k_e t}$ form, and closed-loop EKF estimation uses `#![no_std]` `engine_diffeq::ekf::FastEkf` with Joseph-form covariance updates.

### Domain of Validity

Requires strictly positive rate constants ($k_a, k_e > 0$), volume of distribution $V_d > 0$, bioavailability $F \in (0, 1]$, and full-rank GLM design matrices with $n > p$ residual degrees of freedom.
