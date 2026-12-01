# Pure Math

![Maturity: Certified](https://img.shields.io/badge/maturity-Certified%20Core%20%2F%20Validated%20Statistics-2ea44f.svg)

Rigorous abstract algebra, number theory, differential geometry, and statistical algorithms.

> **Maturity Tier:** Crate `Certified` — `Certified` core solvers (`analysis::ode`, `analysis::roots`, `analysis::pde::wave_2d`, `algebra`, `number_theory`, `elliptic_curves`, `statistics::market_pricing`, `statistics::black_scholes`), `Validated` geometry/statistics modules, and `Experimental` algorithmic-information prototypes.

## 1. Overview & Architecture

The `pure_math` crate provides rigorous algorithmic implementations of foundational mathematical structures. Unlike domain crates that focus on applied physical phenomena, `pure_math` develops the core mathematical machinery from abstract algebra, analysis, and topology.

Implementations prioritize mathematical correctness, transparent algorithmic structure, and educational clarity, serving as canonical reference implementations across the OxidizeMath ecosystem.

### Module Structure

- **`algebra`**: Abstract algebraic structures and type hierarchies:
  - Semigroups, monoids, groups (`Group`, `AbelianGroup`, `Zn<N>`, `is_subgroup`, `generate_left_coset`), infinite Artin braid groups (`BraidWord`) with word reduction, Yang-Baxter braid relations, and smooth 3D Alexander closures, rings, and finite fields (`Fp`).
  - Polynomial rings (`Polynomial`) over arbitrary fields and signed-exponent Laurent polynomial rings (`LaurentPolynomial<T>`) with reciprocal checks and Alexander canonical normalization.
- **`number_theory`**: Prime number generation (`primes_up_to`), primality testing, integer partition theory, and Q-series.
- **`analysis`**: Differential equation solvers (`OdeSystem`, explicit Runge-Kutta and zero-allocation symplectic `ImplicitMidpoint`, `StormerVerlet`, `Yoshida4`, and `GaussLegendre4` steppers), zero-allocation bracketed and derivative root-finding (`roots::Bisection`, `roots::NewtonRaphson`, `roots::Brent`), 1D and zero-allocation 2D partial differential equation solvers (`pde::tridiagonal` for `core`-slice complex Thomas sweeps, `pde::wave_2d::Wave2DSolver` for hyperbolic wave tanks, Kirchhoff-Love biharmonic Chladni plates, Chladni sand drift, Marching-Squares nodal contours, and pre-planned 2D FFT spectra), numerical integration (`Integrator` with Richardson trapezoidal error estimates and preallocated hyperrectangle `MultivariateIntegrator`), and calculus algorithms.
- **`differential_geometry`**: Manifolds, metric tensors, Riemannian curvature, and intrinsic $\mathrm{SU}(1,1)$ hyperbolic geometry (`hyperbolic` Poincaré/Klein disk models, Fuchsian $\{p, q\}$ tilings, and geodesic billiards).
- **`hyperbolic`**: Poincaré disk and upper half-plane models, `PSU(1,1)` / `PSL(2,R)` Möbius isometries, `{p,q}` / `{infinity,q}` tilings, and chaotic geodesic billiards.
- **`elliptic_curves`**: Zero-allocation short-Weierstrass curve group arithmetic ($P + Q$, $\[k\]P$, cyclic orbits) over $\mathbb{R}$ and prime fields $\mathbb{F}_p$, Frobenius traces $a_p$, Hasse-Weil verification, Breuer modular polynomial valuation bounds, and bridges to binary quadratic forms (`BQF`), Hurwitz-Kronecker class numbers, and modular $q$-series (`QSeries<i64>`).
- **`graph_theory`**: Network graph structures, centrality metrics, structural parameters (`degeneracy`, 2-approx `vertex_cover`, and exact bitmask branch-and-bound elimination `treewidth` for `|V| <= 24` with preallocated min-fill fallback), traversal and combinatorial optimization solvers (`dijkstra`, `bfs`, `dfs`, zero-allocation Edmonds-Karp `max_flow_min_cut`, and Kruskal `minimum_spanning_tree`), and deterministic `.dot`, `.graphml`, and `.csv` graph interchange codecs.
- **`knot_theory`**: Parametric 3D knots and multi-component links (torus knots, Lissajous knots, figure-eight, Hopf link, Borromean rings), rotation-minimizing Bishop parallel-transport frames and watertight tubular meshes, zero-allocation Gauss writhe and pairwise Gauss linking integrals, oriented planar link diagrams (`PlanarDiagram`) with validated Reidemeister I/II/III ambient isotopy moves, Fox and reduced Burau Alexander polynomials, and state-sum Kauffman/Jones skein invariants.
- **`statistics`**: Proper scoring rules and probabilistic calibration (`calibration`: Brier score with Murphy decomposition, dataset `log_loss`, Gaussian and ensemble `CRPS`, `ECE`/`MCE`, `ROC`/`PR-AUC`, Platt/temperature/`PAVA` recalibrators), preallocated Monte Carlo and variance-reduction workspaces (`monte_carlo::MonteCarloWorkspace` with antithetic, optimal-beta control variates, Kong-`ESS` self-normalized importance sampling, and Latin Hypercube), low-discrepancy quasi-Monte Carlo (`qmc::HaltonSequence` and Joe-Kuo `qmc::SobolSequence` with Cranley-Patterson shifts), nonparametric `Percentile` and jackknife-accelerated `BCa` bootstrap (`bootstrap::BootstrapWorkspace`), multivariate Gaussian copula integration (`copula::GaussianCopula::multivariate_cdf` and `cdf_with_seed`), closed-form Black-Scholes-Merton option pricing and Greeks (`black_scholes`), stochastic processes (Markov chains, Parrondo ensembles, Ornstein-Uhlenbeck), rating systems (Glicko-2, venue-adjusted sports Elo), calibrated 2D match score grids (Maher Poisson, Karlis-Ntzoufras bivariate Poisson, Dixon-Coles MLE), single-wager, multi-state, and multi-asset covariance Kelly criterion models with `VaR`/`CVaR` tail risk (`kelly`), univariate Historical/Gaussian/Cornish-Fisher tail risk, `Sharpe`/`Sortino`/`Calmar` ratios, and underwater drawdowns (`risk`), solvency and drawdown ruin bounds (`ruin`), CLV and calibration validation (`validation`), and zero-allocation bookmaker market pricing (`market_pricing` for Multiplicative, Additive, Power, and Shin devigging, `+EV`, arbitrage, Dutching, middles, and hedging).
- **`special_functions`**: Classical mathematical functions (Bessel functions, Legendre polynomials).
- **`logic` / `pure_logic_order` (`#![no_std]` Tier 1)**: Arena-indexed propositional and first-order ASTs, Tseitin CNF conversion, watched-literal DPLL and conflict-budgeted 1-UIP CDCL SAT solvers, Martelli-Montanari unification, SKI combinators, finite posets (Hasse diagrams, Dilworth chains/antichains), bounded/distributive/complete lattices, Galois connections, Knaster-Tarski fixed points, and t-norm fuzzy / Pawlak rough sets.
- **`combinatorics` / `pure_combinatorics` (`#![no_std]` Tier 1)**: Slice-backed `CsrGraph` and `CsrHypergraph`, `#![no_std]` BFS centrality/diameter/clustering metrics, combinatorial ($L = D - A$) and symmetric normalized ($\mathcal{L} = I - D^{-1/2} A D^{-1/2}$) Laplacians, cyclic Jacobi spectral Fiedler $\lambda_2$ & Cheeger conductance bounds, matroids (uniform, graphic, linear) with greedy and two-matroid intersection, exact Catalan/Stirling/Bell/binomial sequences, truncated OGF/EGF series, Ramsey witness search, and Steiner/BIBD designs.
- **`coding` / `pure_coding` (`#![no_std]` Tier 1)**: Prime $\mathbb{F}_p$ and extension $\mathbb{F}_{p^m}$ / $\mathbb{F}_{2^m}$ finite fields, polynomials over finite fields, $\[n, k, d\]_q$ linear codes (generator/parity matrices, syndrome decoding, Hamming $\[7, 4, 3\]_2$), cyclic codes and Binary Golay $\[23, 12, 7\]_2$, and Reed-Solomon $\[15, 11, 5\]_{16}$ Berlekamp-Massey + Chien + Forney decoding.

---

## 2. Developer Instructions

### Prime Number Sieve and Finite Field Arithmetic

Generate prime sequences and compute polynomial arithmetic over finite fields:

```rust
# use pure_math::__doctest_facade as math_explorer;
use math_explorer::pure_math::algebra::fields::Fp;
use math_explorer::pure_math::algebra::polynomial::Polynomial;
use math_explorer::pure_math::number_theory::primes::primes_up_to;

// Generate prime numbers up to a specified limit
let primes = primes_up_to(20);
assert_eq!(primes, vec![2, 3, 5, 7, 11, 13, 17, 19]);

// Perform arithmetic in the finite field F_7
let a = Fp::<7>::new(3);
let b = Fp::<7>::new(5);
assert_eq!(a + b, Fp::<7>::new(1)); // (3 + 5) % 7 = 1
assert_eq!(a * b, Fp::<7>::new(1)); // (3 * 5) % 7 = 15 % 7 = 1

// Construct and sum polynomials over F_7
let p1 = Polynomial::new(vec![b, Fp::<7>::new(0), a]);
let q1 = Polynomial::new(vec![Fp::<7>::new(1), Fp::<7>::new(2)]);
let sum = p1 + q1;

assert_eq!(sum.coeffs[0], Fp::<7>::new(6));
assert_eq!(sum.coeffs[1], Fp::<7>::new(2));
assert_eq!(sum.coeffs[2], Fp::<7>::new(3));
```

### Zero-Allocation `#![no_std]` Discrete Math Re-exports

Run CDCL SAT, spectral Cheeger bounds, and Reed-Solomon error correction through `pure_math`:

```rust
# use pure_math::__doctest_facade as math_explorer;
use math_explorer::pure_math::{coding, combinatorics, logic};

// 1. Exact enumerative combinatorics & Fano (7, 3, 1) Steiner triple system
assert_eq!(combinatorics::catalan(5).unwrap(), 42);
let fano = combinatorics::fano_plane_bibd().unwrap();
assert_eq!(fano.params().b, 7);

// 2. Knaster-Tarski least fixed point over a finite powerset lattice
let lat = logic::PowersetLattice::new(3).unwrap();
assert_eq!(logic::solve_tarski_lfp(&lat, |&s| s | 0b010, 8).unwrap(), 0b010);

// 3. Reed-Solomon [15, 11, 5]_16 two-symbol burst error correction
let rs = coding::Rs1511Gf16::new();
let msg = [coding::Gf16::new(5); 11];
let mut codeword = rs.encode(&msg).unwrap();
codeword[2] = codeword[2] + coding::Gf16::new(9);
codeword[3] = codeword[3] + coding::Gf16::new(12);
let (decoded, count) = rs.decode(&codeword).unwrap();
assert_eq!((decoded, count), (msg, 2));
```

---

## 3. Ecosystem Integration

The abstract structures in `pure_math` supply algorithms to domain engines (e.g., differential equation integrators in `domain_physics` and statistics in `domain_applied`) and interactive educational visualizers in `math_explorer_gui`.
