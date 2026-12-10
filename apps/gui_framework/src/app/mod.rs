//! Shared application-shell primitives (`AcademicDomain`, WCAG palettes, theme state,
//! cross-pane buses, viewport sync state, and history bridge) used by `gui_framework`
//! and all `gui_workbench_*` crates.

pub mod academic_domain;
pub mod bus;
pub mod palette;
pub mod preferences;
pub mod session;
pub mod theme;
pub mod viewport;

pub use academic_domain::AcademicDomain;
pub use bus::{
    render_follow_workspace_toggle, render_topology_source_bar, DataflowStreamKind,
    EpidemicTraceSignal, FrameBusContext, GraphCsrView, PanePipelineDag, ScalarField2DPayload,
    SharedGraphSnapshot, SharedNode, SharedPointCloud3D, TopologySource, WorkspaceBus,
    WorkspaceDataBusSnapshot, MAX_DATAFLOW_GRAPH_NODES, MAX_DATAFLOW_PANES,
    MAX_NEURAL_SHARED_NODES, MAX_SHARED_GRAPH_EDGES, MAX_SHARED_GRAPH_NODES, SESSION_MAX_BUS_EDGES,
    SESSION_MAX_BUS_NODES, SESSION_MAX_TRACE_POINTS, URL_MAX_BUS_EDGES, URL_MAX_BUS_NODES,
    URL_MAX_TRACE_POINTS,
};
pub use palette::{SemanticPalette, DARK_PALETTE, LIGHT_PALETTE};
pub use preferences::{
    are_character_shortcuts_enabled, is_reduced_motion_active, MotionPreference,
};
pub use theme::{
    contrast_ratio, contrasting_text_color, focus_outline_color, paint_focus_outline, ThemeMode,
};
pub use viewport::{ComparisonSyncConfig, ViewportLayout};
