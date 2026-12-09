//! Shared application-shell primitives (`AcademicDomain`, WCAG palettes, theme state,
//! cross-pane buses, viewport sync state, and history bridge) used by `gui_framework`
//! and all `gui_workbench_*` crates.

pub mod academic_domain;
pub mod data_bus;
pub mod dataflow_bus;
pub mod palette;
pub mod preferences;
pub mod session;
pub mod sim_bus;
pub mod theme;
pub mod viewport;

pub use academic_domain::AcademicDomain;
pub use data_bus::{
    EpidemicTraceSignal, SharedGraph, SharedNode, WorkspaceDataBus, SESSION_MAX_BUS_EDGES,
    SESSION_MAX_BUS_NODES, SESSION_MAX_TRACE_POINTS, URL_MAX_BUS_EDGES, URL_MAX_BUS_NODES,
    URL_MAX_TRACE_POINTS,
};
pub use dataflow_bus::{
    DataflowStreamKind, GraphTopologyPayload, LandmarkCloud3DPayload, PaneDataflowBus, PaneLink,
    PanePipelineDag, ScalarField2DPayload, MAX_DATAFLOW_GRAPH_NODES, MAX_DATAFLOW_PANES,
};
pub use palette::{SemanticPalette, DARK_PALETTE, LIGHT_PALETTE};
pub use preferences::{are_character_shortcuts_enabled, is_reduced_motion_active, MotionPreference};
pub use sim_bus::*;
pub use theme::{contrast_ratio, contrasting_text_color, paint_focus_outline, ThemeMode};
pub use viewport::{ComparisonSyncConfig, ViewportLayout};
