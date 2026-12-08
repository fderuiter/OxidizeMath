# Domain Applied

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated-0969da.svg)

Applied mathematical modeling for closed-loop control plants, instrumented algorithms, and socio-mathematical scoring.

> **Maturity Tier:** Crate `Validated` — control plants (`engineering`), instrumented sorting & Kalman models (`algorithms`), and satirical socio-mathematical scoring (`favoritism`). Specialized verticals formerly housed here now live in dedicated Tier 3 crates (`domain_medicine`, `domain_biology`, `domain_finance`, `domain_engineering`, `domain_ai`, `domain_cs`, `domain_economics`).

## 1. Overview & Architecture

The `domain_applied` crate translates theoretical mathematics—including control theory, filtering, and algorithmic analysis—into clean, modular Rust interfaces.

### Module Structure

- **`engineering`**: Closed-loop stabilization and unstable periodic orbit (UPO) control primitives (`upo_control`).
- **`algorithms`**: Instrumented comparison and linear-time sorting algorithms (`bubble_sort`, `insertion_sort`, `heap_sort`, `merge_sort`, `quick_sort`, `radix_sort`) plus nonlinear Kalman filter models (`LorenzKalmanModel`, `SeirKalmanModel`, `PkKalmanModel`).
- **`favoritism`**: Socio-mathematical quadrature scoring functions (`UnifiedFavoritismModel`, `calculate_favoritism_score`).

---

## 2. Developer Instructions

### Instrumented Sorting Algorithms

Run comparison- and assignment-instrumented sorting algorithms and inspect operational costs:

```rust
# use domain_applied::__doctest_facade as math_explorer;
use math_explorer::applied::algorithms::sorting::{merge_sort, radix_sort};

let merged = merge_sort(&[5, 2, 9, 1, 5, 6]);
assert_eq!(merged.sorted_data, vec![1, 2, 5, 5, 6, 9]);
assert!(merged.stats.comparisons > 0);

let radix = radix_sort(&[42_u64, 7, 19, 3]);
assert_eq!(radix.sorted_data, vec![3, 7, 19, 42]);
```

---

## 3. Ecosystem Integration

Algorithms from `domain_applied` feed interactive simulation workbenches in `math_explorer_gui` (including UPO control stabilization, instrumented sorting visualizers, and favoritism scoring labs) and are re-exported alongside compatibility shims through the `oxidizemath::applied` facade.
