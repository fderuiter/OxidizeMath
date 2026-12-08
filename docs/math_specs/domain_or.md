# Canonical Mathematical Specification: `domain_or`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/03_domains/domain_or`](../../crates/03_domains/domain_or/README.md), linked to peer-reviewed Operations Research literature and workspace solvers.

## 1. Vehicle Routing (`or::routing`)

### Governing Equations

Exact Traveling Salesman Problem (`solve_tsp_held_karp`) evaluates Bellman bitmask transitions over visited subsets $S \subseteq \{1, \dots, n-1\}$ and terminal vertex $j \in S$, while Clarke-Wright parallel savings (`solve_cvrp_savings`) merges capacity-constrained routes and Solomon I1 insertion (`solve_vrptw_solomon`) schedules customers within time windows $[e_i, l_i]$:

$$
C(S, j) = \min_{i \in S \setminus \{j\}} \bigl[C(S \setminus \{j\}, i) + d_{ij}\bigr], \qquad
s(i, j) = d_{0i} + d_{0j} - d_{ij}, \qquad
c_1(i, u, j) = \alpha_1 (d_{iu} + d_{uj} - \mu d_{ij}) + \alpha_2 (b_{ju} - b_j)
$$

### Citations

- Held, M. & Karp, R. M. (1962), *A Dynamic Programming Approach to Sequencing Problems*, *J. Soc. Ind. Appl. Math.* 10(1), 196–210, DOI: `10.1137/0110015`.
- Croes, G. A. (1958), *A Method for Solving Traveling-Salesman Problems*, *Operations Research* 6(6), 791–812, DOI: `10.1287/opre.6.6.791`.
- Clarke, G. & Wright, J. W. (1964), *Scheduling of Vehicles from a Central Depot to a Number of Delivery Points*, *Operations Research* 12(4), 568–581, DOI: `10.1287/opre.12.4.568`.
- Solomon, M. M. (1987), *Algorithms for the Vehicle Routing and Scheduling Problems with Time Window Constraints*, *Operations Research* 35(2), 254–265, DOI: `10.1287/opre.35.2.254`.

### Stability

Held-Karp uses nonnegative additive transitions inside preallocated `OrScratch` buffers without subtractive cancellation; 2-opt and relocate local search enforce strict descent ($\Delta < -10^{-12}$) for deterministic finite termination; Solomon insertion validates capacity and $[e_i, l_i]$ time-window feasibility including depot return on every candidate move with zero heap allocations.

### Domain of Validity

Requires finite nonnegative distance matrices of length $n^2$ (`1 <= n <= 20` for Held-Karp), strictly positive vehicle capacity $Q > 0$, customer demands $0 \le q_i \le Q$, and depot-reachable time windows $e_i \le l_i$.

```rust
use oxidizemath::or::OrScratch;
use oxidizemath::or::routing::solve_tsp_held_karp;

let mut scratch = OrScratch::with_capacity(16 * 1024);
let dist = [
    0.0, 10.0, 15.0, 20.0,
    10.0, 0.0, 35.0, 25.0,
    15.0, 35.0, 0.0, 30.0,
    20.0, 25.0, 30.0, 0.0,
];
let sol = solve_tsp_held_karp(4, &dist, &mut scratch).unwrap();
assert!((sol.total_cost - 80.0).abs() < 1e-12);
```

## 2. Network Optimization (`or::network`)

### Governing Equations

Exact bipartite assignment (`solve_hungarian_assignment`) maintains dual potentials $u_i + v_j \le c_{ij}$; minimum-cost flow (`solve_min_cost_flow`) routes flow along minimum-cost augmenting paths over CSR residual graphs; exact 0-1 knapsack (`solve_knapsack_01`) evaluates Bellman capacity states; and uncapacitated facility location (`solve_facility_location_1swap`) minimizes opening plus assignment costs via add/drop/1-swap moves:

$$
\min_{f} \sum_{(u,v) \in E} c_{uv} f_{uv}, \qquad
V(i, w) = \max\bigl(V(i-1, w),\; v_i + V(i-1, w - w_i)\bigr), \qquad
\min_{S \ne \emptyset} \left(\sum_{i \in S} f_i + \sum_{j \in C} \min_{i \in S} c_{ij}\right)
$$

### Citations

- Kuhn, H. W. (1955), *The Hungarian Method for the Assignment Problem*, *Naval Research Logistics Quarterly* 2(1–2), 83–97, DOI: `10.1002/nav.3800020109`.
- Munkres, J. (1957), *Algorithms for the Assignment and Transportation Problems*, *J. Soc. Ind. Appl. Math.* 5(1), 32–38, DOI: `10.1137/0105003`.
- Ahuja, R. K., Magnanti, T. L. & Orlin, J. B. (1993), *Network Flows: Theory, Algorithms, and Applications*, DOI: `10.1287/opre.41.4.623`.
- Kellerer, H., Pferschy, U. & Pisinger, D. (2004), *Knapsack Problems*, Springer, DOI: `10.1007/978-3-540-24777-7`.
- Arya, V. et al. (2004), *Local Search Heuristics for $k$-Median and Facility Location Problems*, *SIAM J. Comput.* 33(3), 544–562, DOI: `10.1137/S0097539702416402`.

### Stability

All four `*_in_place` network kernels allocate working arrays exclusively from `OrScratch` with zero heap allocations. Successive shortest paths detects negative-cost residual cycles deterministically and returns `NetworkFlowError::Infeasible`.

### Domain of Validity

Requires `1 <= rows <= cols` with finite costs for Hungarian assignment, distinct `source != sink < num_nodes` and nonnegative capacities for min-cost flow, nonnegative finite item values for 0-1 knapsack, and nonnegative finite opening/assignment costs for facility location.

```rust
use oxidizemath::or::OrScratch;
use oxidizemath::or::network::solve_hungarian_assignment;

let mut scratch = OrScratch::with_capacity(16 * 1024);
let costs = [4.0, 1.0, 3.0, 2.0, 0.0, 5.0, 3.0, 2.0, 2.0];
let sol = solve_hungarian_assignment(3, 3, &costs, &mut scratch).unwrap();
assert!((sol.total_cost - 5.0).abs() < 1e-12);
```

## 3. Deterministic Shop & Project Scheduling (`or::scheduling`)

### Governing Equations

Two-machine flow-shop sequencing (`solve_johnson_flow_shop`) partitions jobs by $p_{j1} \le p_{j2}$; Critical Path Method (`solve_cpm`) computes earliest/latest start times over a DAG; disjunctive job-shop scheduling (`solve_job_shop`) minimizes makespan across conjunctive and machine-disjunctive arcs; and serial RCPSP (`solve_rcpsp_serial`) schedules activities subject to renewable resource caps $R_k$:

$$
C_{\max}(\pi) = \max_{1 \le k \le n} \left(\sum_{i=1}^{k} p_{\pi(i),1} + \sum_{i=k}^{n} p_{\pi(i),2}\right), \qquad
ES_v = \max_{(u,v) \in E} (ES_u + d_u), \qquad
\sum_{i : S_i \le t < S_i + d_i} r_{ik} \le R_k
$$

### Citations

- Johnson, S. M. (1954), *Optimal Two- and Three-Stage Production Schedules with Setup Times Included*, *Naval Research Logistics Quarterly* 1(1), 61–68, DOI: `10.1002/nav.3800010110`.
- Kelley, J. E. & Walker, M. R. (1959), *Critical-Path Planning and Scheduling*, *Proc. Eastern Joint Computer Conf.*, 160–173, DOI: `10.1145/1460299.1460318`.
- Van Laarhoven, P. J. M., Aarts, E. H. L. & Lenstra, J. K. (1992), *Job Shop Scheduling by Simulated Annealing*, *Operations Research* 40(1), 113–125, DOI: `10.1287/opre.40.1.113`.
- Kolisch, R. (1996), *Serial and Parallel Resource-Constrained Project Scheduling Methods Revisited*, *European J. Operational Research* 90(2), 320–333, DOI: `10.1016/0377-2217(95)00357-6`.

### Stability

Kahn topological sorting detects precedence cycles in $O(V + E)$ (`SchedulingError::CyclicPrecedence`). Disjunctive job-shop swaps reject cyclic machine orderings before accepting makespan improvements, and all `*_in_place` scheduling routines perform zero heap allocations.

### Domain of Validity

Requires non-empty job/activity lists, finite nonnegative durations, acyclic precedence edges with indices `< n`, valid machine indices `< num_machines`, and per-activity resource demands `<= resource_capacities`.

```rust
use oxidizemath::or::OrScratch;
use oxidizemath::or::scheduling::{FlowShopJob, solve_johnson_flow_shop};

let mut scratch = OrScratch::with_capacity(8 * 1024);
let jobs = [
    FlowShopJob { machine1: 3.0, machine2: 6.0 },
    FlowShopJob { machine1: 5.0, machine2: 2.0 },
    FlowShopJob { machine1: 1.0, machine2: 4.0 },
];
let sol = solve_johnson_flow_shop(&jobs, &mut scratch).unwrap();
assert!((sol.makespan - 13.0).abs() < 1e-12);
```

## 4. Stochastic & Dynamic-Programming Inventory Control (`or::inventory`)

### Governing Equations

Closed-form EOQ (`solve_eoq`), continuous-review `(Q, R)` (`solve_qr_policy`), exact Wagner-Whitin lot sizing (`solve_wagner_whitin`), infinite-horizon discounted `(s, S)` MDP (`solve_ss_policy_mdp` over `engine_opt::dp::DiscreteMdp`), critical-fractile newsvendor (`solve_newsvendor_normal`, `solve_newsvendor_empirical`), and AR(1) bullwhip variance amplification (`compute_bullwhip_ratio`, `compute_multi_echelon_bullwhip`) satisfy:

$$
Q^\star = \sqrt{\frac{2 D K}{h}}, \qquad
\alpha^\star = \frac{c_u}{c_u + c_o}, \qquad
\frac{\operatorname{Var}(q)}{\operatorname{Var}(D)} \ge 1 + \left(\frac{2L}{p} + \frac{2L^2}{p^2}\right)(1 - \rho^p)
$$

### Citations

- Wagner, H. M. & Whitin, T. M. (1958), *Dynamic Version of the Economic Lot Size Model*, *Management Science* 5(1), 89–96, DOI: `10.1287/mnsc.5.1.89`.
- Arrow, K. J., Harris, T. & Marschak, J. (1951), *Optimal Inventory Policy*, *Econometrica* 19(3), 250–272, DOI: `10.2307/1906813`.
- Puterman, M. L. (1994), *Markov Decision Processes*, Wiley, DOI: `10.1002/9780470316887`.
- Chen, F., Drezner, Z., Ryan, J. K. & Simchi-Levi, D. (2000), *Quantifying the Bullwhip Effect in a Simple Supply Chain*, *Management Science* 46(3), 436–443, DOI: `10.1287/mnsc.46.3.436.12069`.

### Stability

Normal quantiles use Acklam's minimax rational approximation (relative error $< 1.15 \times 10^{-9}$). Infinite-horizon `(s, S)` policy evaluation delegates directly to `engine_opt::dp::solve_infinite_horizon_dp` over a `ScalarWorkspace` carved from `OrScratch` with zero heap allocations.

### Domain of Validity

Requires strictly positive finite $D, K, h > 0$ for EOQ/`(Q, R)`, service levels $\alpha \in (0, 1)$, nonnegative demands for Wagner-Whitin, valid probability distributions summing to $1$ with $\gamma \in [0, 1)$ for `InventoryMdp`, $c_u, c_o > 0$ for newsvendor, and $|\rho| < 1$, $p \ge 1$, $L \ge 0$ for bullwhip bounds.

```rust
use oxidizemath::or::inventory::{compute_bullwhip_ratio, solve_newsvendor_normal};

let nv = solve_newsvendor_normal(100.0, 20.0, 9.0, 1.0).unwrap();
assert!((nv.critical_fractile - 0.9).abs() < 1e-12);
assert!((nv.optimal_quantity - (100.0 + 20.0 * 1.2815515655446004)).abs() < 1e-6);

let bw = compute_bullwhip_ratio(2.0, 0.0, 4).unwrap();
assert!((bw.variance_ratio - 2.5).abs() < 1e-12);
```
