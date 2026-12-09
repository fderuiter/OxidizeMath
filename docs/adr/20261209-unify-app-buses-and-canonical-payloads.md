# ADR: Unify App-Level GUI Buses and Canonical Graph/Point-Cloud Payloads

- **Date**: 2026-12-09
- **Status**: Accepted
- **Scope**: `apps/math_explorer_gui`

## Context

`apps/math_explorer_gui` previously maintained three overlapping app-level cross-pane communication buses inside `AppBusHub`:

1. `WorkspaceDataBus` (`src/app/data_bus/`) — persisted `.mws` / `#state=` `SharedGraph` and `EpidemicTraceSignal` snapshots, projected onto `egui::Context`.
2. `SharedSimulationBus` (`src/app/sim_bus/`) — ephemeral copy-on-write `SharedGraphSnapshot` (with CSR view) and `SharedPointCloud3D` live/handoff frames, separately installed onto `egui::Context`.
3. `PaneDataflowBus` (`src/app/dataflow_bus.rs`) — cycle-checked `PanePipelineDag` plus per-pane staged `GraphTopologyPayload`, `LandmarkCloud3DPayload`, and `ScalarField2DPayload` buffers, separately staged/committed per pane around every `show_inside` call.

Because each bus defined its own graph and 3D point-cloud structs (`SharedGraph`, `SharedGraphSnapshot`, `GraphTopologyPayload`; `SharedPointCloud3D`, `LandmarkCloud3DPayload`), producer and consumer tools had to maintain parallel adapter files (`bus_bridge.rs`, `bus_sync.rs`, `dataflow.rs`, `topology_sync.rs`, `topology.rs`) and perform redundant conversions and `egui::Context` temp-storage projections on every frame.

## Decision

1. **Canonical Payloads (`src/app/bus/payloads.rs`)**:
   - Consolidate all graph bus payloads into a single canonical `SharedGraphSnapshot` (retaining `csr_view() -> GraphCsrView`, bounded/sanitized constructors, budget clamping, and backwards-compatible `SharedGraph` serde layout for `.mws` and `#state=` JSON).
   - Consolidate all 3D landmark payloads into a single canonical `SharedPointCloud3D`.
   - Keep `ScalarField2DPayload` and `EpidemicTraceSignal` alongside them in `src/app/bus/`.
   - Refactor `tabs/graph_theory/shared_topology.rs` so `SharedGraphTopology` wraps `SharedGraphSnapshot` instead of duplicating graph fields.

2. **Single `WorkspaceBus` + `PanePipelineDag` (`src/app/bus/`)**:
   - Replace `WorkspaceDataBus`, `SharedSimulationBus`, and `PaneDataflowBus` with a single workspace-scoped `WorkspaceBus` paired with `PanePipelineDag` inside `AppBusHub`.
   - Preserve exact `.mws` session and `#state=` / `&pipe=` URL serialization formats via `WorkspaceDataBusSnapshot` (`AppState::data_bus`) and `AppState::pipeline_links`, keeping `validate_embedded_url_bus_json` and `workspace_url_pipeline.rs` backwards compatible.

3. **Single Per-Frame Projection (`FrameBusContext`)**:
   - Project one typed `FrameBusContext` onto `egui::Context` once before viewport rendering (`project_frame_bus_context`) and commit once after viewport rendering (`commit_frame_bus_context`), eliminating per-pane `stage_pane_inputs` / `commit_pane_outputs` and triple `egui::Context` temp-key lookups.
   - Keep `ExplorerTab` and `InteractiveTool` trait signatures completely unchanged.

4. **Consolidated Per-Tool Bus Adapters**:
   - Replace parallel per-tool bus adapter files with a single `bus_adapter.rs` module per tool (`graph_editor`, `algorithm_visualizer`, `network_metrics`, `network_propagation`, `neural_network_viz`).

5. **Intentional Domain Separation (`MEDICAL_LINK_BUS`)**:
   - Leave `tabs/medical/link_bus.rs` (`MEDICAL_LINK_BUS`) untouched. It coordinates tight domain-local medical imaging slices and annotations rather than cross-domain workspace graph/point-cloud/field pipelines.

## Consequences

- **Positive**: Eliminates three-way payload translation, removes ~1,500 lines of duplicated bus/adapter plumbing, guarantees single-projection frame semantics, and reduces `egui::Context` temp-map churn.
- **Negative / Trade-offs**: Tests that previously accessed `app.buses.data_bus` or `app.buses.sim_bus` directly now target `app.buses.workspace_bus`.
- **Compatibility**: Existing `.mws` session files, `#state=` URLs, `&pipe=` pipeline URLs, and all `ExplorerTab`/`InteractiveTool` implementations remain wire-compatible.
