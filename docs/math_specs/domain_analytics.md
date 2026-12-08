# `domain_analytics` Canonical Mathematical Specification (`spec:domain_analytics_v1`)

This specification documents the governing equations, peer-reviewed bibliography citations, numerical stability bounds, and domains of validity for every public mathematical model and solver in `crates/03_domains/domain_analytics`.

## 1. Multi-Competitor Rankings (`analytics::rankings`)

### Plackett-Luce Stagewise Choice Model

- **Governing Equations**: For worth vector $\boldsymbol{\gamma} \in \mathbb{R}_{>0}^m$ and an observed partial or complete ranking $\pi = (\pi_1, \dots, \pi_k)$ of length $k \ge 2$:
  $$P(\pi \mid \boldsymbol{\gamma}) = \prod_{j=1}^{k-1} \frac{\gamma_{\pi_j}}{\sum_{r=j}^{k} \gamma_{\pi_r}}, \qquad \ell(\boldsymbol{\gamma}) = \sum_{\pi} \sum_{j=1}^{k_\pi - 1} \left(\ln \gamma_{\pi_j} - \ln \sum_{r=j}^{k_\pi} \gamma_{\pi_r}\right).$$
  In log-worth coordinates $\theta_i = \ln \gamma_i$, the Fisher information matrix has entries
  $$I_{ab}(\boldsymbol{\theta}) = \sum_{\pi} \sum_{j=1}^{k_\pi - 1} p_{j,a}(\delta_{ab} - p_{j,b}), \qquad p_{j,a} = \frac{\gamma_a}{\sum_{r=j}^{k_\pi} \gamma_{\pi_r}} \mathbf{1}[a \in S_{\pi,j}].$$
  At equal skill ($\gamma_1 = \dots = \gamma_4 = 1$) for a 4-way ranking, the mean diagonal Fisher information per competitor is $\frac{23}{48} \approx 0.47916667$.
- **Estimation**:
  - **Hunter's MM algorithm**: $\gamma_i^{(t+1)} = \frac{W_i + \lambda}{\sum_\pi \sum_{j=1}^{k_\pi - 1} \mathbf{1}[i \in S_{\pi,j}] / (\sum_{r=j}^{k_\pi} \gamma_{\pi_r}^{(t)}) + \lambda}$, normalized to $\frac{1}{m}\sum_i \gamma_i = 1$.
  - **Damped Newton-Raphson**: solves $(I(\boldsymbol{\theta}) + \lambda I)\,\Delta \boldsymbol{\theta} = \nabla \ell(\boldsymbol{\theta})$ via `engine_linalg::cholesky_factor` with backtracking line search.
- **References**: Plackett (1975), DOI `10.2307/2346567`; Hunter (2004), DOI `10.1214/aos/1079120141`; Bradley & Terry (1952), DOI `10.1093/biomet/39.3-4.324`.
- **Stability**: Log-worth centering and ridge damping $\lambda \ge 0$ prevent overflow and singular Hessians on weakly connected graphs; zero heap allocations inside `OwnedByteArena`.
- **Domain of Validity**: $m \ge 2$, $\gamma_i > 0$ finite, rankings of length $\ge 2$ with distinct competitor indices in `0..m`.

## 2. Psychometrics (`analytics::psychometrics`)

### Item Response Theory (`1PL`, `2PL`, `3PL`) and Samejima GRM

- **Governing Equations**:
  - Dichotomous `3PL` probability and Fisher information:
    $$P(\theta) = c + \frac{1 - c}{1 + e^{-a(\theta - b)}}, \qquad I(\theta) = a^2 \frac{(P(\theta) - c)^2}{(1 - c)^2} \frac{1 - P(\theta)}{P(\theta)}.$$
  - Samejima Graded Response Model (`GRM`) for strictly increasing thresholds $b_1 < \dots < b_{K-1}$:
    $$P_k^*(\theta) = \frac{1}{1 + e^{-a(\theta - b_k)}}, \qquad P_k(\theta) = P_k^*(\theta) - P_{k+1}^*(\theta).$$
  - **EAP Scoring**: Gauss-grid posterior mean and SD under prior $\mathcal{N}(\mu_0, \sigma_0^2)$ with log-sum-exp stabilization.
  - **MAP Scoring**: Damped Fisher-scoring Newton-Raphson maximizing $\ell(\theta) - \frac{(\theta - \mu_0)^2}{2\sigma_0^2}$.
  - **Computerized Adaptive Testing (`CAT`)**: Maximum Fisher information item selection $j^* = \arg\max_{j \notin \mathcal{A}} I_j(\hat{\theta})$ until $\text{SE}(\hat{\theta}) \le \text{target\_se}$.
  - **Reliability**: Cronbach's $\alpha = \frac{K}{K - 1}\bigl(1 - \frac{\sum_j \sigma_j^2}{\sigma_T^2}\bigr)$ and McDonald's $\omega = \frac{(\sum_j \lambda_j)^2}{(\sum_j \lambda_j)^2 + \sum_j \psi_j}$.
- **References**: Birnbaum (1968); Samejima (1969), DOI `10.1007/BF03372160`; Lord (1980), DOI `10.4324/9780203056615`; Cronbach (1951), DOI `10.1007/BF02310555`; McDonald (1999).
- **Stability**: Log-sum-exp shift prevents underflow on long item banks; probability clamping to $[10^{-12}, 1 - 10^{-12}]$ guards log-likelihoods; zero heap allocations per CAT step.
- **Domain of Validity**: $a > 0$, $b \in \mathbb{R}$, $c \in [0, 1)$, strictly increasing GRM thresholds, $\sigma_0 > 0$, $K \ge 2$ items.

## 3. Mathematical Demography (`analytics::demography`)

### Leslie / Lefkovitch Matrices, Euler-Lotka Renewal, and SVD Lee-Carter

- **Governing Equations**:
  - Age-structured projection $\mathbf{n}_{t+1} = \mathbf{L}\,\mathbf{n}_t$ with top-row fertilities $F_i \ge 0$ and subdiagonal survivals $P_i \in [0, 1]$ (plus diagonal stasis $G_i$ for Lefkovitch stage matrices).
  - Discrete Euler-Lotka characteristic equation:
    $$R_0 = \sum_x l_x m_x, \qquad \sum_x e^{-r x} l_x m_x = 1, \qquad \lambda = e^r, \qquad T = \frac{\ln R_0}{r}.$$
  - Lee-Carter log-mortality bilinear SVD:
    $$\ln m_{x,t} = a_x + b_x k_t + \varepsilon_{x,t}, \qquad \sum_x b_x = 1, \quad \sum_t k_t = 0.$$
  - Cohort survival over age widths $\Delta_x$: $S = \exp\bigl(-\sum_x m_x \Delta_x\bigr)$.
- **References**: Leslie (1945), DOI `10.1093/biomet/33.3.183`; Lefkovitch (1965), DOI `10.2307/2528348`; Lotka (1922); Lee & Carter (1992), DOI `10.1080/01621459.1992.10475265`.
- **Stability**: Power iteration with $L_1$-normalization, strictly monotone bisection on Euler-Lotka, and thin Jacobi SVD via `engine_linalg::svd_jacobi_thin`; zero heap allocations on hot paths.
- **Domain of Validity**: $n \ge 2$ age/stage classes, $m_{x,t} > 0$, $R_0 > 0$, $P_i \in [0, 1]$, $F_i \ge 0$.

## 4. Quantitative Stylometry (`analytics::stylometry`)

### Burrows's Delta, Yule's $K$, Zipf-Mandelbrot, and N-Gram Attribution

- **Governing Equations**:
  - Burrows's Delta over $F$ z-scored word frequencies: $\Delta(\mathbf{z}^{(q)}, \mathbf{z}^{(c)}) = \frac{1}{F}\sum_{j=1}^F |z_j^{(q)} - z_j^{(c)}|$.
  - Yule's characteristic $K$: $K = 10^4 \frac{\sum_i f_i^2 - N}{N^2}$ where $N = \sum_i f_i$.
  - Zipf-Mandelbrot law: $f(r) = \frac{C}{(r + q)^s}$, fitted in log-frequency space via `engine_opt::fit::levenberg_marquardt`.
  - Preallocated FNV-1a hashed character and word $n$-gram histograms with cosine similarity.
- **References**: Burrows (2002), DOI `10.1093/llc/17.3.267`; Yule (1944); Mandelbrot (1953).
- **Stability**: Zero-variance feature guard ($\sigma_j \le 10^{-15}$) prevents z-score blowup; Levenberg-Marquardt damping guarantees finite convergence; zero heap allocations.
- **Domain of Validity**: $\ge 2$ reference profiles for z-score standardization, $\ge 4$ positive rank-frequency pairs for Zipf-Mandelbrot, $N > 0$ tokens for Yule's $K$.

## 5. Mathematical Music Theory (`analytics::music_theory`)

### Prime-Limit Tuning, Tonnetz Operators, Bjorklund Rhythms, and Plomp-Levelt Roughness

- **Governing Equations**:
  - Rational frequency ratio $r = p/q \in \mathbb{Q}_{>0}$ in cents: $c(r) = 1200 \log_2(p/q)$.
  - Pythagorean comma $\kappa_P = \frac{3^{12}}{2^{19}} = \frac{531441}{524288} \approx +23.46001$ cents; syntonic comma $\kappa_S = \frac{81}{80} \approx +21.50629$ cents (harmonic cycle drift $-21.50629$ cents).
  - Neo-Riemannian involutions $P, L, R$ acting on $\mathbb{Z}_{12} \times \{M, m\}$ generating $D_{12}$.
  - Bjorklund Euclidean rhythms $E(k, n)$ via Euclid's recurrence (`E(5, 8)`, `E(5, 16)`).
  - Plomp-Levelt / Sethares sensory roughness: $R = \min(a_1, a_2)\bigl(e^{-3.5 s \Delta f} - e^{-5.75 s \Delta f}\bigr)$ with $s = \frac{0.24}{0.0207 f_{\min} + 18.96}$.
- **References**: Cohn (1998); Toussaint (2005); Plomp & Levelt (1965), DOI `10.1121/1.1909741`; Sethares (2005).
- **Stability**: Cross-cancellation before `u128` multiplication prevents overflow; zero heap allocations across all four modules.
- **Domain of Validity**: $p, q > 0$, $0 \le k \le n$ with $n > 0$, $f_i > 0$ finite, $a_i \ge 0$ finite.

## 6. Relocated Sports Ratings, Market Pricing, Match Models & Favoritism

- **`analytics::elo`**, **`analytics::glicko2`**, **`analytics::market_pricing`**, **`analytics::match_models`**, and **`analytics::favoritism`** (`Experimental`):
  - Relocated into `domain_analytics` with compatibility shims under `oxidizemath::pure_math::statistics::{elo, glicko2, market_pricing, match_models}` and `oxidizemath::applied::favoritism` gated by `#[cfg(feature = "analytics")]`.
  - **Dixon-Coles $\rho$ Feasibility Fix**: The exact non-negativity bounds for $\tau_{\lambda,\mu}(x, y; \rho) \ge 0$ on $(x, y) \in \{0, 1\}^2$ are
    $$\rho_{\min} = \max\!\left(-\frac{1}{\lambda}, -\frac{1}{\mu}\right) = -\frac{1}{\max(\lambda, \mu)}, \qquad \rho_{\max} = \min\!\left(\frac{1}{\lambda\mu}, 1\right).$$
    At $(\lambda, \mu) = (2.5, 2.0)$, this yields $(-0.40, 0.20)$ (correcting the prior swapped bounds) and removes the artificial `[-0.129476, 0.129476]` clamp in MLE calibration.
