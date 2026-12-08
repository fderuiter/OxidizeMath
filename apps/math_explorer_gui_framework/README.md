# math_explorer_gui_framework

## 1. Overview

`math_explorer_gui_framework` is the domain-agnostic UI framework library crate for OxidizeMath's desktop and WebAssembly interactive explorer (`apps/math_explorer_gui`).

It isolates reusable GUI infrastructure with **zero dependencies on `crates/03_domains/*`**, allowing framework tests, capability traits, export pipelines, accessibility bridges, cross-platform file I/O, and bounded data parsers to compile and run independently of any domain solver crate.

### Core Modules

- **`framework`**: Decomposed `InteractiveTool` core rendering trait (<= 8 methods) plus 7 opt-in capability subtraits (`ToolInputTarget`, `ToolPersistence`, `ToolAtlasProvider`, `ToolChallengeHost`, `ToolExporter`, `ToolStepping`, `ToolSonifier`), focused `SimulationFramework` sub-structs, and mock `InteractiveTool` test fixtures.
- **`web_io`**: Cross-platform `PlatformInstant`, `FileDialogChannel<T>` for non-blocking native (`rfd`) and WebAssembly file dialogs, and sanitized download/picker helpers.
- **`csv_parser`**: Bounded CSV/TSV row and numeric-column parser with deterministic row/field limits and UTF-8 BOM stripping.
- **`macros`**: Declarative `theory_descriptions!`, `atlas_legend!`, and `impl_default_tool_capabilities!` macros.
- **`accessibility`**: WCAG 2.2 AA live-region announcements, focus rings, canvas accessibility registration, and accessible theory tooltips.
- **`camera`**: 3D orbit/pan/zoom camera, projection modes, and `Scene3DBuilder` helpers.
- **`audio`**: Domain-agnostic real-time sonification engine (`AudioEngineController`, `AcousticSettings`, `SonificationFrame`, Fourier synthesis, and UI controls).
- **`url_state`**: Bounded URL hash codec, JSON validation, and workspace layout/pipeline encoding.
- **`async_sim`**: Background simulation runner, parameter atlas controller, snapshot history, and unified simulation host.

## 2. Developer Instructions

Run framework unit tests with zero domain feature dependencies:

```bash
cargo test -p math_explorer_gui_framework
```

Verify that `math_explorer_gui_framework` has zero dependencies on `crates/03_domains/*`:

```bash
cargo tree -p math_explorer_gui_framework
```

Verify WebAssembly compilation:

```bash
cargo check -p math_explorer_gui_framework --target wasm32-unknown-unknown
```
