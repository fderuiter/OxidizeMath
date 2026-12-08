# Domain Computer Science (`domain_cs`)

[![OxidizeMath Architecture](https://img.shields.io/badge/tier-03__domains-blue)](../../README.md)
[![Maturity](https://img.shields.io/badge/maturity-Validated-brightgreen)](../../../traceability.toml)

> **Maturity Tier:** `Validated` — zero-allocation 3D geometry & isosurface extraction, computer vision, digital signal processing, sublinear streaming sketches, and distributed systems solvers backed by canonical mathematical specifications (`docs/math_specs/domain_cs.md`) and `VerifiedAllocator` proofs.

## 1. Overview & Architecture

The `domain_cs` crate provides an isolated Tier 3 Computer Science library depending strictly on Tier 0–2 substrates (`math_memory`, `math_rng`, `math_scalars`, `oxidize_core`, `math_commons`, `pure_math`, `engine_linalg`, `engine_spectral`), with zero sideways peer `domain_*` edges.

### Module Structure

- **`cs::geometry`**: Volumetric Marching Cubes `isosurface` extraction (`MarchingCubes`, `VoxelGrid`, `IsosurfaceWorkspace`, capped/solid closure) alongside `FlatBvh` re-exports from `oxidize_core::mesh`.
- **`cs::vision`**: Kabsch-Umeyama alignment, `FlatBvh`-backed point-to-plane `ICP`, pinhole camera calibration, DLT + RANSAC homographies, 8-point fundamental/essential matrices, and linear DLT triangulation.
- **`cs::dsp`**: Arena-backed `StftWorkspace` (`stft_into`, COLA `istft_into`), `MelFilterbank` & `MFCC`, Audio EQ Cookbook `BiquadFilter`, `ButterworthIir`, windowed-sinc `FirFilter`, and Levinson-Durbin `LPC`.
- **`cs::streaming`**: Deterministic `HyperLogLog`, `CountMinSketch`, `BloomFilter`, static `XorFilter`, `TDigest`, and `KllSketch` over `OwnedByteArena`.
- **`cs::systems`**: Open and closed Jackson networks (`engine_linalg`), bounded `VectorClock` partial orders, and `QuorumSystem` intersection analyzers.

## 2. Developer Instructions

```rust
# use domain_cs::__doctest_facade as oxidizemath;
use oxidizemath::cs::streaming::HyperLogLog;

let mut hll = HyperLogLog::new(10).expect("valid HLL precision");
for i in 0..1000_u64 {
    hll.insert_u64(i);
}
let est = hll.estimate();
assert!((est - 1000.0).abs() / 1000.0 < 0.15);
```

## Facade Wiring

`domain_cs` is re-exported through `oxidizemath::cs` and `math_explorer::cs` under the isolated `cs` Cargo feature flag.
