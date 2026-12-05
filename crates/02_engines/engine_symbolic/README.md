# `engine_symbolic`

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated-1f6feb.svg)

> **Maturity Tier:** `Validated` — `#![no_std]` zero-allocation hash-consed symbolic DAG, univariate polynomial algebra, and flat Wengert reverse-mode automatic differentiation engine verified under `VerifiedAllocator`.

## 1. Overview & Architecture

`engine_symbolic` (`crates/02_engines/engine_symbolic`) is OxidizeMath's Tier 2 `#![no_std]` symbolic computation, univariate polynomial algebra, and reverse-mode automatic differentiation engine. All algorithms execute iteratively over caller-owned [`SolverWorkspace`] / [`ByteArena`] memory slabs without call-stack recursion or hidden heap allocations.

### Key Capabilities

- **Hash-Consed Symbolic DAG (`dag`)**:
  - Structural hash-consing over [`ArenaDag`] deduplicates shared subexpressions in $O(1)$ expected probes.
  - Canonicalizes commutative `Add` / `Mul` chains, folds constants, cancels identities ($0 \cdot x + 1 \cdot x \to x$, $x - x \to 0$, $x^0 \to 1$, $x^1 \to x$), merges powers, and extracts common multiplicative factors.
  - Iterative memoized partial differentiation (`ArenaDag::differentiate`) avoids exponential expression swell.
  - With `feature = "alloc"`, bridges cleanly to `math_commons::ast::Expr` and `math_commons::ast::CompiledExpr` (`simplify_expr`, `differentiate_expr`, `compile_simplified_with_vars`).
- **Univariate Polynomial Algebra (`poly`)**:
  - Euclidean division with remainder (`poly_div_rem_into`), max-norm stabilized monic and extended Euclidean GCD (`poly_gcd_into`, `poly_extended_gcd_into`), Yun characteristic-0 square-free decomposition (`yun_square_free_into`), Sturm real-root counting and interval isolation (`sturm_root_count`, `isolate_real_roots_into`), and partially pivoted Sylvester resultants and discriminants (`poly_resultant`, `poly_discriminant`).
- **Flat Wengert Reverse-Mode AD Tape (`tape`)**:
  - `RealField`-generic [`ReverseTape`] following Baydin et al. (JMLR 2018) inside pre-allocated [`SolverWorkspace`] slabs.
  - Supports elementary scalar operations, dense column/row-major affine layers and matrix products, ReLU / Leaky-ReLU, `LayerNorm`, max-shifted `Softmax` / scaled dot-product attention, volumetric NeRF ray-marching quadrature, and 2D Gaussian splatting alpha blending.

### Example

```rust
use engine_symbolic::{
    ArenaDag, ByteArena, ReverseTape, TapeCapacity, dag_workspace_bytes, poly_div_rem_into,
    tape_workspace_bytes,
};

// 1. Canonicalize 0 * x + 1 * x -> x in a stack-backed ArenaDag
let mut dag_buf = [0_u8; 4096];
assert!(dag_buf.len() >= dag_workspace_bytes(32));
let mut arena = ByteArena::new(&mut dag_buf);
let mut dag = ArenaDag::new(&mut arena, 32).unwrap();
let zero = dag.zero();
let one = dag.one();
let x = dag.variable(0).unwrap();
let z_mul = dag.mul(zero, x).unwrap();
let o_mul = dag.mul(one, x).unwrap();
let simplified = dag.add(z_mul, o_mul).unwrap();
assert_eq!(simplified, x);

// 2. Exact univariate polynomial division (x^2 - 1) / (x - 1) = x + 1
let dividend = [-1.0_f64, 0.0, 1.0];
let divisor = [-1.0_f64, 1.0];
let mut q = [0.0_f64; 3];
let mut r = [0.0_f64; 3];
let (nq, nr) = poly_div_rem_into(&dividend, &divisor, &mut q, &mut r, 1e-12).unwrap();
assert_eq!(&q[..nq], &[1.0, 1.0]);
assert_eq!(nr, 0);

// 3. Reverse-mode AD on a flat Wengert tape
let cap = TapeCapacity::new(16, 16);
let mut tape_buf = [0_u8; 4096];
assert!(tape_buf.len() >= tape_workspace_bytes::<f64>(cap));
let mut ws = ByteArena::new(&mut tape_buf);
let mut tape = ReverseTape::<f64>::new(&mut ws, cap).unwrap();
let u = tape.push_input(2.0).unwrap();
let v = tape.push_input(3.0).unwrap();
let prod = tape.mul(u, v).unwrap();
let out = tape.sin(prod).unwrap();
tape.backward(out).unwrap();
assert!((tape.grad(u).unwrap() - 3.0 * (6.0_f64).cos()).abs() < 1e-12);
```

## 2. Developer Instructions

Verify `#![no_std]` bare-metal checks and run the full unit and zero-allocation test suite:

```bash
cargo run -p xtask -- check-no-std -p engine_symbolic
cargo test -p engine_symbolic --all-features
```
