# Physics

![Status](https://img.shields.io/badge/status-stable-brightgreen)
![Domain](https://img.shields.io/badge/domain-physics-blue)

The `domain_physics` crate implements classical, continuum, statistical, and astrophysical models,
complemented by `domain_quantum` (quantum, high-energy, nuclear, solid-state, Standard Model) and
`domain_medical_physics` (medical dosimetry, MRI).

> **"Code explains HOW; Docs explain WHY."**

---

## Install

This module is part of the `math_explorer` core library. To use it, include the library in your `Cargo.toml`.

```toml
[dependencies]
math_explorer = { path = "path/to/math_explorer", features = ["physics"] }
```

---

## Usage

### Quick Start: The Butterfly Effect

Simulate the Lorenz Attractor to observe deterministic chaos and the exponential divergence of nearby trajectories.

```rust
# use domain_physics::__doctest_facade as math_explorer;
use math_explorer::physics::chaos::lorenz::{LorenzBuilder, LorenzState};

// 1. Initialize the system state close to the attractor
let state = LorenzState::new(10.0, 10.0, 10.0);

// 2. Build the system with standard chaotic parameters
let mut lorenz = LorenzBuilder::new()
    .sigma(10.0)
    .rho(28.0)
    .beta(8.0 / 3.0)
    .build(state);

// 3. Step forward in time (dt = 0.01)
lorenz.step(0.01);

let new_state = lorenz.state.vec;
println!("New State: ({:.2}, {:.2}, {:.2})", new_state.x, new_state.y, new_state.z);
```

---

## Config

### Architecture

The domains within `domain_physics` are categorized as follows:

```mermaid
graph TD
    Phys[Physics]

    subgraph "Macro & Continuum"
    Astro[astrophysics]
    Fluid[fluid_dynamics]
    Chaos[chaos]
    Optics[optics]
    end

    subgraph "Statistical"
    StatMech[stat_mech]
    end

    Phys --> Astro
    Phys --> Fluid
    Phys --> Chaos
    Phys --> Optics
    Phys --> StatMech
```

### Submodules
- **[astrophysics](astrophysics)**: Dwarf-galaxy scaling laws, dark-matter rotation curves, symplectic Galactic & Paczyński-Wiita relativistic orbits (`3 R_s` ISCO capture), and closed-form Schwarzschild / NFW / Burkert gravitational thin-lens shear Jacobians.
- **[chaos](chaos)**: Non-linear dynamics, Lorenz attractors, Lyapunov exponents.
- **[fluid_dynamics](fluid_dynamics)**: Lattice Boltzmann, potential flow.
- **[optics](optics)**: Ray tracing, caustics, diffraction.
- **[stat_mech](stat_mech)**: Ising models, partition functions, sandpiles, SPDE phase fields.

---

## Contributing

See the [Project Contributing Guide](../../../../../CONTRIBUTING.md) for details on adding new architectures, models, or algorithms.
