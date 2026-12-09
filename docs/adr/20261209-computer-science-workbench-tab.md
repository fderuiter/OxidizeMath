# Add Computer Science Domain Bar Entry and Unified Workbench Tab

## Status

Accepted

## Context

`apps/math_explorer_gui` already links `domain_cs` via the default `cs` Cargo feature, yet `AcademicDomain::ALL` omitted Computer Science and `apps/math_explorer_gui/src/tabs/mod.rs` registered no `cs` tab. Seven validated backend modules (`coding`, `cryptography`, `dsp`, `formal_verification`, `streaming`, `systems`, and `vision`) were therefore unreachable in the interactive desktop and WebAssembly GUI.

## Decision

1. **Top Domain Switcher & Catalog Integration**:
   - Added `AcademicDomain::ComputerScience` (`"Computer Science"`) to `AcademicDomain::ALL`, `name()`, `active_name()`, and `from_str()` in `apps/math_explorer_gui/src/app/domain_bar.rs`.
   - Because `render_domain_button` omits domains with zero registered tabs, disabling the `cs` feature hides the `Computer Science` button automatically while keeping builds green.
2. **Unified Feature-Gated `ComputerScienceTab`**:
   - Registered `#[cfg(feature = "cs")] pub mod computer_science;` in `apps/math_explorer_gui/src/tabs/mod.rs` with a `TabDescriptor` (`id: "cs"`, `display_name: "Computer Science"`, `academic_domain: AcademicDomain::ComputerScience`, `module_tokens: &["cs"]`) backed by `SimulationFramework::new("cs")`.
3. **Seven Zero-Duplication Interactive Workbenches**:
   - Implemented `CodingLabTool`, `CryptographyLabTool`, `DspLabTool`, `FormalVerificationTool`, `StreamingSketchesTool`, `SystemsQueueingTool`, and `VisionRegistrationTool` under `apps/math_explorer_gui/src/tabs/computer_science/`.
   - Every tool delegates all numerical, cryptographic, coding, DSP, verification, streaming, queueing, and vision computations to `math_explorer::cs::*`, reuses a preallocated `math_explorer::cs::CsScratch` workspace across frames, implements `TheoryDescribable` and `InteractiveTool` JSON/URL state persistence, and registers a curated `StarterPresetMetadata` card under `domain: "cs"`.

## Consequences

- All seven previously unsurfaced `domain_cs` modules are now interactively accessible in two clicks from the top domain bar and via `Explore Catalog`.
- Every Computer Science tool resolves to the `Validated` maturity badge via `traceability.toml` (`cs = "Validated"`).
- Disabling the `cs` Cargo feature continues to compile cleanly without exposing the Computer Science domain button.
