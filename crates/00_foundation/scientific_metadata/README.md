# Scientific Metadata

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated-0969da.svg)

Standardized `#![no_std]` metadata contracts, maturity tier descriptors, static parameter constraints, and academic citation registries for the OxidizeMath ecosystem.

> **Maturity Tier:** `Validated` — empirically verified metadata contracts, zero-allocation static descriptors, and citation registries.

## 1. Overview & Architecture

The `scientific_metadata` crate defines decoupled contracts for mathematical model introspection, maturity tier classification, accessibility representations, literature citations, and parameter boundary constraints across both `#![no_std]` bare-metal targets and hosted `std` environments.

By isolating these contracts into a lightweight, standalone library, mathematical simulation kernels remain completely stateless during calculation routines, while graphical user interfaces and verification test suites can query model properties without introducing global runtime locks or circular dependencies.

### Module Structure

- **`theory`**: Defines `MaturityTier` (`Experimental`, `Validated`, `Certified` — safe default `Experimental`), `ParameterConstraint`, zero-allocation `StaticTheoryDescriptor` and `StaticTheoryDescribable` (`#![no_std]`), and `std`-gated `TheoryDescribable`:
  - Verified human-readable descriptions of states and operational regimes.
  - Explicit `MaturityTier` badges and screen-reader accessible qualification labels (`MaturityTier::screen_reader_label`).
  - Screen-reader phonetic strings for accessible scientific computing.
  - Literature citations for underlying mathematical formulations.
  - Parameter boundary constraints (`min`, `max`, `step`) for UI controls and numerical validity guards.
- **`citation_registry`** (`feature = "std"`): Provides `CitationRegistry`, a thread-safe global catalog for storing and looking up academic citations across the workspace.

---

## 2. Developer Instructions

### Implementing `StaticTheoryDescribable` (`#![no_std]` & Zero-Allocation)

To expose metadata usable in `#![no_std]` kernels and memory-locked `VerifiedEngine::run_verified` blocks without heap allocation, implement `StaticTheoryDescribable`:

```rust
use scientific_metadata::theory::{
    MaturityTier, ParameterConstraint, StaticTheoryDescribable, StaticTheoryDescriptor,
};

pub struct StaticOscillator {
    pub frequency: f64,
}

impl StaticTheoryDescribable for StaticOscillator {
    fn static_theory_descriptor(&self) -> StaticTheoryDescriptor {
        const PARAMS: &[(&str, ParameterConstraint)] = &[(
            "frequency",
            ParameterConstraint {
                min: 0.1,
                max: 1000.0,
                step: 0.5,
            },
        )];
        StaticTheoryDescriptor {
            description: "Harmonic oscillator",
            phonetic: "Harmonic oscillator",
            citation: "Landau, L. D., & Lifshitz, E. M. (1976). Mechanics.",
            parameters: PARAMS,
            latex_equation: None,
            maturity: MaturityTier::Validated,
        }
    }
}

let oscillator = StaticOscillator { frequency: 440.0 };
assert_eq!(oscillator.static_theory_description(), "Harmonic oscillator");
assert_eq!(oscillator.static_theory_parameters()[0].1.min, 0.1);
```

### Implementing `TheoryDescribable` (`feature = "std"`)

To expose dynamic formatted strings and `HashMap` parameter catalogs on hosted targets, implement the `TheoryDescribable` trait:

```rust
# #[cfg(feature = "std")]
use scientific_metadata::theory::{ParameterConstraint, TheoryDescribable};
# #[cfg(feature = "std")]
use std::collections::HashMap;

/// A simple harmonic oscillator with adjustable frequency.
pub struct SimpleOscillator {
    pub frequency: f64,
}

# #[cfg(feature = "std")]
impl TheoryDescribable for SimpleOscillator {
    fn theory_description(&self) -> String {
        format!("Harmonic oscillator with frequency {:.2} Hz", self.frequency)
    }

    fn phonetic_description(&self) -> String {
        "Harmonic oscillator with frequency in hertz".to_string()
    }

    fn theory_citation(&self) -> String {
        "Landau, L. D., & Lifshitz, E. M. (1976). Mechanics. Pergamon Press.".to_string()
    }

    fn available_descriptions(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();
        map.insert(
            "frequency".to_string(),
            "Oscillation frequency in Hertz".to_string(),
        );
        map
    }

    fn theory_parameters(&self) -> HashMap<String, ParameterConstraint> {
        let mut params = HashMap::new();
        params.insert(
            "frequency".to_string(),
            ParameterConstraint {
                min: 0.1,
                max: 1000.0,
                step: 0.5,
            },
        );
        params
    }
}

# fn main() {
# #[cfg(feature = "std")]
# {
let oscillator = SimpleOscillator { frequency: 440.0 };
assert_eq!(
    oscillator.theory_description(),
    "Harmonic oscillator with frequency 440.00 Hz"
);
let params = oscillator.theory_parameters();
assert_eq!(params["frequency"].min, 0.1);
assert_eq!(params["frequency"].max, 1000.0);
assert_eq!(params["frequency"].step, 0.5);
# }
# }
```

### Using `CitationRegistry` (`feature = "std"`)

The `CitationRegistry` provides centralized, thread-safe access to bibliographic references without requiring calculation kernels to maintain persistent state:

```rust
# #[cfg(feature = "std")]
use scientific_metadata::citation_registry::CitationRegistry;

# fn main() {
# #[cfg(feature = "std")]
# {
// Register a theoretical citation
CitationRegistry::register(
    "simple_oscillator".to_string(),
    "Landau, L. D., & Lifshitz, E. M. (1976). Mechanics. Pergamon Press.".to_string(),
);

// Retrieve the citation
let citation = CitationRegistry::get("simple_oscillator");
assert_eq!(
    citation.as_deref(),
    Some("Landau, L. D., & Lifshitz, E. M. (1976). Mechanics. Pergamon Press.")
);
# }
# }
```

---

## 3. Integration with Macro Derivations

In domain and `#![no_std]` engine crates, mathematical models derive `Theory` via `verified_engine_macros`, which unconditionally generates `StaticTheoryDescribable` with `const` parameter slices alongside `TheoryDescribable` when `std` is enabled.
