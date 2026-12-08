# Domain Operations Research (`domain_or`)

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated-2f81f7.svg)

Combinatorial vehicle routing, network flow optimization, deterministic shop/project scheduling, and stochastic/dynamic-programming inventory control over preallocated `OwnedByteArena` and `ScalarWorkspace` buffers.

> **Maturity Tier:** `Validated` — deterministic combinatorial and dynamic-programming Operations Research solvers backed by canonical mathematical specifications (`docs/math_specs/domain_or.md`), zero-allocation hot paths under `VerifiedAllocator`, and exact benchmark optimality tests.

## 1. Overview & Architecture

The `domain_or` crate provides an isolated Tier 3 Operations Research library depending strictly on Tier 0–2 engines (`math_memory`, `math_scalars`, `engine_opt`, `math_commons`) and `pure_math`, with zero peer `domain_*` dependencies.

### Module Structure

- **`or::routing`**: Exact Held-Karp bitmask DP `TSP`, 2-opt tour improvement, Clarke-Wright savings + 2-opt/relocate `CVRP`, and Solomon I1 insertion `VRPTW`.
- **`or::network`**: Exact $O(n^3)$ Hungarian/Kuhn-Munkres bipartite assignment, successive shortest paths minimum-cost flow over CSR residual networks, exact 0-1 knapsack DP, and 1-swap uncapacitated facility location.
- **`or::scheduling`**: Exact 2-machine flow-shop sequencing via Johnson's rule, topological Critical Path Method (`CPM`), disjunctive job-shop scheduling (`J || C_max`), and Serial Schedule Generation Scheme (`RCPSP`).
- **`or::inventory`**: Economic Order Quantity (`EOQ`), continuous-review `(Q, R)`, exact Wagner-Whitin dynamic lot-sizing, `DiscreteMdp`-backed `(s, S)` replenishment over `engine_opt::dp`, critical-fractile newsvendor quantiles, and multi-echelon bullwhip variance amplification.

---

## 2. Developer Instructions

```rust
# use domain_or::__doctest_facade as oxidizemath;
use oxidizemath::or::OrScratch;
use oxidizemath::or::inventory::{solve_eoq, solve_wagner_whitin};
use oxidizemath::or::routing::solve_tsp_held_karp;
use oxidizemath::or::scheduling::{FlowShopJob, solve_johnson_flow_shop};

let mut scratch = OrScratch::with_capacity(64 * 1024);

// 1. Exact Held-Karp TSP on a 4-node symmetric metric
let dist = [
    0.0, 10.0, 15.0, 20.0,
    10.0, 0.0, 35.0, 25.0,
    15.0, 35.0, 0.0, 30.0,
    20.0, 25.0, 30.0, 0.0,
];
let tsp = solve_tsp_held_karp(4, &dist, &mut scratch).unwrap();
assert!((tsp.total_cost - 80.0).abs() < 1e-12);

// 2. Exact 2-machine Johnson's rule flow-shop makespan
let jobs = [
    FlowShopJob { machine1: 3.0, machine2: 6.0 },
    FlowShopJob { machine1: 5.0, machine2: 2.0 },
    FlowShopJob { machine1: 1.0, machine2: 4.0 },
];
let sched = solve_johnson_flow_shop(&jobs, &mut scratch).unwrap();
assert!((sched.makespan - 13.0).abs() < 1e-12);

// 3. EOQ and Wagner-Whitin dynamic lot-sizing
let eoq = solve_eoq(1000.0, 50.0, 2.0).unwrap();
assert!((eoq.order_quantity - 223.60679774997897).abs() < 1e-9);

let ww = solve_wagner_whitin(&[20.0, 50.0, 10.0, 50.0], 100.0, 1.0, &mut scratch).unwrap();
assert!(ww.total_cost > 0.0);
```

---

## 3. Ecosystem Integration

`domain_or` is re-exported through `oxidizemath::or` and `math_explorer::or` under the isolated `or` Cargo feature flag.
