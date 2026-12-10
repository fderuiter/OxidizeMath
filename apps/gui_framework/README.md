# `gui_framework`

Shared GUI application framework for the OxidizeMath scientific workbench ecosystem.

## 1. Overview & Architecture

`gui_framework` (`tier = "apps"`) isolates the domain-agnostic UI infrastructure shared across all six `AcademicDomain` workbench crates (`gui_workbench_physics`, `gui_workbench_pure_math`, `gui_workbench_applied`, `gui_workbench_biology`, `gui_workbench_climate`, and `gui_workbench_ai`) and the thin `math_explorer_gui` binary shell:

- **Minimal `InteractiveTool` & Capability Sub-Traits (`framework`)**: Core rendering trait (`<= 8` methods) paired with optional capability interfaces (`ToolInputTarget`, `ToolPersistence`, `ToolAtlasProvider`, `ToolChallengeHost`, `ToolExporter`, `ToolStepping`, `ToolSonifier`) exposed via `ToolCapabilities` / `ToolCapabilitiesMut`.
- **Decomposed `SimulationFramework` Controllers**: Dedicated sub-controllers for export queues, state recovery, challenge HUDs, and URL hash synchronization.
- **Async Simulation Runtime (`async_sim`)**: Cooperative background runners, snapshot ring-buffer history, counterfactual twins, parameter atlases, and `inventory`-registered `SnapshotAdapter` hooks.
- **Cross-Platform I/O & Utilities (`web_io`, `csv_reader`, `macros`)**: Reusable `FileDialogChannel` polling helper, bounded CSV/TSV parser, and `theory_descriptions!` / `atlas_legend!` metadata macros.
- **Navigation, Handoffs & Accessibility (`app`, `tabs`, `handoffs`, `accessibility`, `url_state`, `starter_gallery`)**: `AcademicDomain`, `ExplorerTab`, `TabDescriptor`, `WorkspaceBus`, `PanePipelineDag`, WCAG 2.2 AA palettes/focus rings, and lossless URL state codecs.

### Feature Isolation

`gui_framework` enables **zero** `crates/03_domains/*` crates under default features, allowing `cargo test -p gui_framework` to execute its mock-tool unit test suite without compiling any domain workbench crates.

```text
use gui_framework::framework::{InteractiveTool, SimulationFramework};
```

## 2. Developer Instructions

Run the framework unit tests and Clippy lints directly without building domain crates:

```bash
cargo test -p gui_framework
cargo clippy -p gui_framework --all-targets -- -D warnings
cargo doc -p gui_framework --no-deps
```
