# `pure_combinatorics`

`#![no_std]` zero-allocation discrete combinatorics, slice-backed CSR graphs and hypergraphs, spectral graph theory, matroid optimization and intersection, exact enumerative sequences, generating functions, Ramsey witnesses, and combinatorial block designs in Tier 1 (`crates/01_pure`).

## 1. Overview & Architecture

- **CSR Graphs, Hypergraphs & Network Metrics (`csr`, `metrics`)**: Slice-backed `CsrGraph` and `CsrHypergraph` incidence structures, canonical constructors ($P_n$, $C_n$, $K_n$, Petersen graph), BFS shortest-path distances, degree/closeness centrality, graph diameter, and local/average clustering coefficients without `petgraph` or `HashMap`.
- **Spectral Graph Theory (`laplacian`, `spectral`)**: Combinatorial ($L = D - A$) and symmetric normalized ($\mathcal{L} = I - D^{-1/2} A D^{-1/2}$) Laplacians (dense and CSR), `#![no_std]` cyclic Jacobi symmetric eigensolver (`solve_symmetric_jacobi`), Fiedler algebraic connectivity $\lambda_2$ and Fiedler vectors, graph conductance $h(G)$, and Cheeger inequality bounds $\frac{\lambda_2}{2} \le h(G) \le \sqrt{2\lambda_2}$.
- **Matroids (`matroid`)**: `Matroid` rank and independence oracles for `UniformMatroid`, `GraphicMatroid`, and binary `LinearMatroid`, Rado-Edmonds greedy maximization (`solve_matroid_greedy`), and Edmonds' augmenting-path two-matroid intersection (`solve_matroid_intersection`).
- **Enumerative Combinatorics & Generating Functions (`enumerative`, `generating_functions`)**: Exact checked `u128` binomial, Catalan, Stirling (first and second kind), Bell, and derangement sequences, plus truncated ordinary (`ogf_*`) and exponential (`egf_*`) power-series arithmetic.
- **Ramsey Theory & Block Designs (`ramsey_designs`)**: Step-bounded 2-coloring Ramsey witness verification and search (`find_ramsey_coloring`) and balanced incomplete block design (`BlockDesign`) / Steiner triple system constructors including the Fano plane $\mathrm{STS}(7) = (7, 3, 1)$.

## 2. Developer Instructions

```rust
use pure_combinatorics::{
    JacobiConfig, build_cycle_graph, combinatorial_laplacian_dense, solve_symmetric_jacobi,
};

let mut row_ptr = [0usize; 5];
let mut col_ind = [0usize; 8];
let mut cursor = [0usize; 4];
let c4 = build_cycle_graph(4, &mut row_ptr, &mut col_ind, &mut cursor).unwrap();

let mut lap = [0.0f64; 16];
let mut eigvals = [0.0f64; 4];
let mut eigvecs = [0.0f64; 16];
combinatorial_laplacian_dense(&c4, &mut lap).unwrap();
solve_symmetric_jacobi(4, &mut lap, &mut eigvals, &mut eigvecs, JacobiConfig::default()).unwrap();
assert!((eigvals[1] - 2.0).abs() < 1e-9);
```
