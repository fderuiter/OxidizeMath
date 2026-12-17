//! Unified workspace bus (`WorkspaceBus`), canonical payloads, cycle-checked `PanePipelineDag`,
//! single-projection `FrameBusContext`, and backwards-compatible session/URL serde adapters.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

pub mod csr;
pub mod pane_io;
pub mod payloads;
pub mod pipeline;
pub mod signals;
pub mod staging;
pub mod ui;

#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub use csr::GraphCsrView;
#[allow(unused_imports)]
pub use pane_io::{
    commit_frame_bus_context_parts, poll_pane_graph, poll_pane_landmarks, poll_pane_scalar_field,
    project_frame_bus_context_parts, publish_epidemic_trace, publish_pane_graph,
    publish_pane_landmarks, publish_pane_scalar_field, publish_shared_graph, read_epidemic_trace,
    read_shared_graph, seed_shared_graph_if_empty, sync_link_topology_flag_parts,
};
#[allow(unused_imports)]
pub use payloads::{
    SharedGraphSnapshot, SharedNode, TopologySource, MAX_DATAFLOW_FIELD_DIM,
    MAX_DATAFLOW_GRAPH_EDGES, MAX_DATAFLOW_GRAPH_NODES, MAX_DATAFLOW_LANDMARKS,
    MAX_EPIDEMIC_NODE_BUDGET, MAX_GAME_NODE_BUDGET, MAX_HH_NEURON_BUDGET, MAX_NEURAL_SHARED_NODES,
    MAX_SHARED_GRAPH_EDGES, MAX_SHARED_GRAPH_NODES, MAX_SHARED_LANDMARKS, MAX_SPIN_NODE_BUDGET,
    SESSION_MAX_BUS_EDGES, SESSION_MAX_BUS_NODES, SESSION_MAX_TRACE_POINTS, URL_MAX_BUS_EDGES,
    URL_MAX_BUS_NODES, URL_MAX_TRACE_POINTS,
};
#[allow(unused_imports)]
pub use pipeline::{
    compatible_stream_kind, tool_accepted_streams, tool_produced_stream, DagLinkError,
    DataflowStreamKind, PaneLink, PanePipelineDag, MAX_DATAFLOW_PANES,
};
#[allow(unused_imports)]
pub use signals::{
    adjacency_degree_moments, EpidemicTraceSignal, ScalarField2DPayload, SharedPointCloud3D,
};
#[allow(unused_imports)]
pub use staging::{FrameBusContext, WorkspaceBus};
#[allow(unused_imports)]
pub use ui::{
    render_follow_workspace_toggle, render_node_budget_banner, render_topology_source_bar,
    sync_consumer_follow_flag,
};

use crate::framework::ToolStateBounds;
use crate::url_state::URL_JSON_BOUNDS;
use eframe::egui as _;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

mod serde_opt_arc {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::sync::Arc;

    pub(super) fn serialize<S, T>(val: &Option<Arc<T>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        T: Serialize,
    {
        match val {
            Some(arc) => serializer.serialize_some(arc.as_ref()),
            None => serializer.serialize_none(),
        }
    }

    pub(super) fn deserialize<'de, D, T>(deserializer: D) -> Result<Option<Arc<T>>, D::Error>
    where
        D: Deserializer<'de>,
        T: Deserialize<'de>,
    {
        Option::<T>::deserialize(deserializer).map(|opt| opt.map(Arc::new))
    }
}

/// Backwards-compatible serializable snapshot of `AppState::data_bus` for `.mws` and `#state=` JSON.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceDataBusSnapshot {
    /// Latest shared signed-weight graph snapshot (`None` until published or loaded).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_opt_arc"
    )]
    pub shared_graph: Option<Arc<SharedGraphSnapshot>>,
    /// Latest empirical network epidemic trace (`None` until `NetworkPropagationTool` publishes).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_opt_arc"
    )]
    pub epidemic_trace: Option<Arc<EpidemicTraceSignal>>,
}

impl WorkspaceDataBusSnapshot {
    /// Returns `true` when neither a shared graph nor an epidemic trace is present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.shared_graph.is_none() && self.epidemic_trace.is_none()
    }

    /// Validates `.mws` session payload limits on all carried signals.
    pub fn validate_session_bounds(&self) -> Result<(), crate::GuiError> {
        if let Some(ref graph) = self.shared_graph {
            graph.validate(SESSION_MAX_BUS_NODES, SESSION_MAX_BUS_EDGES)?;
        }
        if let Some(ref trace) = self.epidemic_trace {
            trace.validate(SESSION_MAX_TRACE_POINTS)?;
        }
        Ok(())
    }

    /// Validates `#state=` URL payload limits on all carried signals.
    pub fn validate_url_bounds(&self) -> Result<(), crate::GuiError> {
        if let Some(ref graph) = self.shared_graph {
            graph.validate(URL_MAX_BUS_NODES, URL_MAX_BUS_EDGES)?;
        }
        if let Some(ref trace) = self.epidemic_trace {
            trace.validate(URL_MAX_TRACE_POINTS)?;
        }
        Ok(())
    }

    /// Parses a standalone serialized `data_bus` JSON string with `.mws` `ToolStateBounds`.
    #[cfg(test)]
    pub fn from_session_json(raw: &str) -> Result<Self, String> {
        let cleaned = plot_workbench::export::strip_utf8_bom(raw);
        ToolStateBounds::SESSION.validate_json(cleaned)?;
        let bus: Self =
            serde_json::from_str(cleaned).map_err(|e| format!("Invalid WorkspaceDataBus: {e}"))?;
        bus.validate_session_bounds()?;
        Ok(bus)
    }

    /// Parses a standalone serialized `data_bus` JSON string with `URL_JSON_BOUNDS`.
    #[cfg(test)]
    pub fn from_url_json(raw: &str) -> Result<Self, String> {
        let cleaned = plot_workbench::export::strip_utf8_bom(raw);
        URL_JSON_BOUNDS.validate_json(cleaned)?;
        let bus: Self = serde_json::from_str(cleaned)
            .map_err(|e| format!("Invalid URL WorkspaceDataBus: {e}"))?;
        bus.validate_url_bounds()?;
        Ok(bus)
    }
}

/// Validates any embedded `data_bus`, `seeded_graph`, or `frozen_graph` payloads inside a `#state=` JSON string.
///
/// Fast-paths without heap allocation when none of the embedded graph-bus keys appear in `json_str`.
pub fn validate_embedded_url_bus_json(json_str: &str) -> Result<(), crate::GuiError> {
    let cleaned = plot_workbench::export::strip_utf8_bom(json_str);
    if !cleaned.contains("\"data_bus\"")
        && !cleaned.contains("\"seeded_graph\"")
        && !cleaned.contains("\"frozen_graph\"")
    {
        return Ok(());
    }
    let parsed: serde_json::Value =
        serde_json::from_str(cleaned).map_err(|e| format!("Invalid URL state JSON: {e}"))?;
    validate_embedded_url_bus_fields(&parsed)
}

/// Validates any embedded `data_bus`, `seeded_graph`, or `frozen_graph` payloads inside a `#state=` JSON document.
pub fn validate_embedded_url_bus_fields(parsed: &serde_json::Value) -> Result<(), crate::GuiError> {
    let _ = (ToolStateBounds::DEFAULT, URL_JSON_BOUNDS);
    let Some(obj) = parsed.as_object() else {
        return Ok(());
    };
    if let Some(bus_val) = obj.get("data_bus") {
        let bus: WorkspaceDataBusSnapshot = serde_json::from_value(bus_val.clone())
            .map_err(|e| format!("Invalid URL data_bus payload: {e}"))?;
        bus.validate_url_bounds()?;
    }
    if let Some(cfg) = obj.get("config").and_then(serde_json::Value::as_object) {
        for key in ["seeded_graph", "frozen_graph"] {
            if let Some(sg_val) = cfg.get(key).filter(|v| !v.is_null()) {
                let graph: SharedGraphSnapshot = serde_json::from_value(sg_val.clone())
                    .map_err(|e| format!("Invalid URL {key} payload: {e}"))?;
                graph.validate(URL_MAX_BUS_NODES, URL_MAX_BUS_EDGES)?;
            }
        }
    }
    for key in ["seeded_graph", "frozen_graph"] {
        if let Some(sg_root) = obj.get(key).filter(|v| !v.is_null()) {
            let graph: SharedGraphSnapshot = serde_json::from_value(sg_root.clone())
                .map_err(|e| format!("Invalid URL {key} payload: {e}"))?;
            graph.validate(URL_MAX_BUS_NODES, URL_MAX_BUS_EDGES)?;
        }
    }
    Ok(())
}
