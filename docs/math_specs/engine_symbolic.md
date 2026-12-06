# Canonical Mathematical Specification: `engine_symbolic`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/02_engines/engine_symbolic`](../../crates/02_engines/engine_symbolic/README.md), linked to [`papers/references.bib`](../../papers/references.bib).

## 1. Hash-Consed Symbolic Expression DAG & Memoized Differentiation (`dag`)

### Governing Equations

`ArenaDag<'a>` interns scalar expressions into an open-addressed hash-consed Directed Acyclic Graph inside a caller-owned `ByteArena` (`SolverWorkspace`). Bottom-up algebraic simplification folds finite constants, cancels identities ($0 + u \to u$, $0 \cdot u \to 0$, $1 \cdot u \to u$, $u - u \to 0$, $u^0 \to 1$, $u^1 \to u$), orders commutative operands canonically, and merges linear/power terms ($c_1 u + c_2 u \to (c_1 + c_2) u$). Iterative topological partial differentiation evaluates exact symbolic derivatives with per-node memoization $(v, x_k) \mapsto \partial v / \partial x_k$:

$$
\frac{\partial (u \cdot w)}{\partial x} = \frac{\partial u}{\partial x} w + u \frac{\partial w}{\partial x}, \qquad \frac{\partial (u / w)}{\partial x} = \frac{\frac{\partial u}{\partial x} w - u \frac{\partial w}{\partial x}}{w^2}, \qquad \frac{\partial f(u)}{\partial x} = f'(u) \frac{\partial u}{\partial x}
$$

### Citations

- Literature: Griewank & Walther (2008), *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation* (2nd ed.), SIAM, DOI: `10.1137/1.9780898717761`; Ershov (1958), *On Programming of Arithmetic Operations*, CACM `1(8)`, DOI: `10.1145/368892.368907`.

### Stability

Canonical `f64::to_bits()` hashing normalizes `-0.0` to `+0.0` and rejects non-finite constant folding (`NaN` / `±Inf`) so singular expressions remain symbolic rather than folding into poisoned constants. Memoized DAG sharing prevents exponential tree blow-up across repeated higher-order derivatives, keeping 3rd-order differentiation of products of elementary functions well within `MAX_INSTRUCTIONS = 256`.

### Domain of Validity

Requires pre-allocated `ByteArena` capacity (`dag_workspace_bytes`), expression nesting depth $\le 64$ (`MAX_EVAL_DEPTH`), and lowered `Expr` / `CompiledExpr` node and instruction budgets $\le 256$.

```rust
use engine_symbolic::{compile_simplified_with_vars, differentiate_expr};
use math_commons::ast::parse;

let expr = parse("0 * x + 1 * x").unwrap();
let compiled = compile_simplified_with_vars(&expr, &["x"]).unwrap();
assert_eq!(compiled.instructions().len(), 1);
assert!((compiled.eval_slice(&[3.5]) - 3.5).abs() < 1e-12);

let prod = parse("sin(x) * cos(x) * exp(x) * ln(x)").unwrap();
let d3 = differentiate_expr(&prod, "x", 3).unwrap();
let d3_compiled = compile_simplified_with_vars(&d3, &["x"]).unwrap();
assert!(d3_compiled.instructions().len() <= 256);
```

## 2. Univariate Polynomial Algebra, Yun Factorization & Sturm Isolation (`poly`)

### Governing Equations

Over a `RealField` scalar type $T$, univariate polynomials $p(x) = \sum_{k=0}^d c_k x^k$ support Euclidean division $a(x) = q(x) b(x) + r(x)$ ($\deg r < \deg b$), monic Euclidean $\gcd(a, b)$, Yun's square-free decomposition $f(x) = c \prod_{i=1}^m g_i(x)^i$, Sylvester resultants $\operatorname{Res}(f, g) = \det S(f, g)$, and Sturm real-root isolation via sign-variation differences $V(a) - V(b)$ along $p_0 = f/\gcd(f, f')$, $p_1 = p_0'$, $p_{k+1} = -\operatorname{rem}(p_{k-1}, p_k)$:

$$
\#\{\xi \in (a, b] : f(\xi) = 0\} = V(p_0(a), \dots, p_s(a)) - V(p_0(b), \dots, p_s(b))
$$

### Citations

- Literature: Yun (1976), *On Square-Free Decomposition Algorithms*, SYMSAC '76, DOI: `10.1145/800205.806320`; von zur Gathen & Gerhard (2013), *Modern Computer Algebra* (3rd ed.), Cambridge University Press, DOI: `10.1017/CBO9781139856065`.

### Stability

Leading-coefficient trimming uses explicit scale-aware tolerance $\tau \ge 0$, monic normalization prevents intermediate coefficient overflow in Euclidean remainder sequences, and Cauchy root bounds $B = 1 + \max_{k < d} |c_k / c_d|$ bracket all real roots prior to dyadic bisection.

### Domain of Validity

Requires finite polynomial coefficients, non-zero divisor for `poly_div_rem_into` (`SymbolicError::DivisionByZero`), and sufficient `SolverWorkspace` capacity (`SymbolicError::Arena`).

```rust
use engine_symbolic::{RootInterval, isolate_real_roots_into};
use math_memory::OwnedByteArena;

let mut arena = OwnedByteArena::try_with_capacity(16 * 1024).unwrap();
// (x + 2)(x - 1)(x - 3) = x^3 - 2x^2 - 5x + 6 -> [6, -5, -2, 1]
let p = [6.0_f64, -5.0, -2.0, 1.0];
let mut roots = [RootInterval { low: 0.0_f64, high: 0.0 }; 8];
let count = isolate_real_roots_into(&p, &mut roots, 1e-9, 1e-10, &mut arena).unwrap();
assert_eq!(count, 3);
assert!(((roots[0].low + roots[0].high) * 0.5 + 2.0).abs() < 1e-8);
```

## 3. Zero-Allocation Flat Wengert Reverse-Mode AD Tape (`tape`)

### Governing Equations

`ReverseTape<'a, T>` records forward primal evaluations $v_i = \varphi_i(v_{\pi(i)})$ and local Jacobians onto flat `ByteArena` slabs (`values`, `adjoints`, `ops`, `meta_t`, `meta_u32`). A single reverse topological sweep propagates exact vector-Jacobian products $\bar{v}_j \mathrel{+}= \bar{v}_i^\top \frac{\partial \varphi_i}{\partial v_j}$ across scalar intrinsics, dense linear/matmul blocks, `LayerNorm`, stabilized `Softmax`, scaled dot-product attention, volumetric NeRF emission-absorption ray marching, and 2D Gaussian splatting alpha compositing:

$$
\bar{v}_N = \mathbf{g}_{\text{out}}, \qquad \bar{v}_j = \sum_{i : j \in \pi(i)} \left(\frac{\partial \varphi_i}{\partial v_j}\right)^{\!\top} \bar{v}_i \quad (i = N, N-1, \dots, 1)
$$

### Citations

- Literature: Wengert (1964), *A Simple Automatic Derivative Evaluation Program*, CACM `7(8)`, DOI: `10.1145/355586.364791`; Linnainmaa (1976), *Taylor Expansion of the Accumulated Rounding Error*, BIT `16(2)`, DOI: `10.1007/BF01931367`; Baydin et al. (2018), JMLR `18(153)`.

### Stability

`Softmax` subtracts $\max_k z_k$ prior to exponentiation to prevent overflow, `LayerNorm` guards variance inversion with $\varepsilon > 0$, volumetric ray marching clamps negative optical depth steps, and Gaussian splatting clamps per-splat opacity $\alpha_i \le 0.99$ with early transmittance termination $T_i < 10^{-4}$.

### Domain of Validity

Generic over `T: RealField` (`f32`, `f64`) inside any pre-allocated `SolverWorkspace` sized via `tape_workspace_bytes::<T>(cap)` with zero heap allocations during recording and backpropagation.

```rust
use engine_symbolic::{ReverseTape, TapeCapacity, tape_workspace_bytes};
use math_memory::OwnedByteArena;

let cap = TapeCapacity::new(32, 32);
let mut arena = OwnedByteArena::try_with_capacity(tape_workspace_bytes::<f64>(cap)).unwrap();
let mut tape = ReverseTape::<f64>::new(&mut arena, cap).unwrap();
let x = tape.push_input(2.0).unwrap();
let s = tape.sin(x).unwrap();
let y = tape.mul(x, s).unwrap();
tape.backward(y).unwrap();
let expected = 2.0_f64.sin() + 2.0 * 2.0_f64.cos();
assert!((tape.grad(x).unwrap() - expected).abs() < 1e-12);
```
