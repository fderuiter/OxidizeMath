//! Single-projection [`FrameBusContext`] lifecycle and `egui::Context` publish/poll helpers.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::payloads::{SharedGraphSnapshot, TopologySource};
use super::pipeline::{DataflowStreamKind, PanePipelineDag, MAX_DATAFLOW_PANES};
use super::signals::{EpidemicTraceSignal, ScalarField2DPayload, SharedPointCloud3D};
use super::staging::{FrameBusContext, WorkspaceBus, WorkspaceBusState, FRAME_BUS_CONTEXT_ID};
use crate::app::viewport::focus::CURRENT_RENDERING_PANE_KEY;
use eframe::egui;
use std::sync::Arc;

impl WorkspaceBus {
    /// Installs this workspace bus with an explicit [`PanePipelineDag`] for unit tests.
    #[cfg(test)]
    pub(crate) fn install_with_dag(
        &self,
        ctx: &egui::Context,
        pipeline_dag: PanePipelineDag,
        link_topology: bool,
    ) {
        ctx.data_mut(|d| {
            d.insert_temp(
                egui::Id::new(FRAME_BUS_CONTEXT_ID),
                FrameBusContext {
                    bus: self.clone(),
                    pipeline_dag,
                    link_topology,
                    pane_count: MAX_DATAFLOW_PANES,
                    start_graph_rev: self.graph_revision(),
                    start_trace_rev: self.trace_revision(),
                },
            );
        });
    }

    /// Installs this workspace bus into `ctx` for standalone unit tests or link-topology toggles.
    #[allow(dead_code)]
    pub fn install_in_context(&self, ctx: &egui::Context, link_topology: bool) {
        let prior = ctx.data_mut(|d| {
            let prev = d.get_temp::<FrameBusContext>(egui::Id::new(FRAME_BUS_CONTEXT_ID));
            let dag = prev
                .as_ref()
                .map(|p| p.pipeline_dag.clone())
                .unwrap_or_default();
            let pane_count = prev.as_ref().map_or(1, |p| p.pane_count);
            d.insert_temp(
                egui::Id::new(FRAME_BUS_CONTEXT_ID),
                FrameBusContext {
                    bus: self.clone(),
                    pipeline_dag: dag,
                    link_topology,
                    pane_count,
                    start_graph_rev: self.graph_revision(),
                    start_trace_rev: self.trace_revision(),
                },
            );
            prev
        });
        if let Some(prev_ctx) = prior {
            if !self.ptr_eq(&prev_ctx.bus) {
                self.absorb_ephemeral_bus(&prev_ctx.bus);
            }
        }
    }

    /// Retrieves the workspace [`WorkspaceBus`] bound to `ctx`, if projected.
    #[allow(dead_code)]
    #[must_use]
    pub fn from_context(ctx: &egui::Context) -> Option<Self> {
        ctx.data(|d| {
            d.get_temp::<FrameBusContext>(egui::Id::new(FRAME_BUS_CONTEXT_ID))
                .map(|f| f.bus)
        })
    }

    /// Retrieves the workspace [`WorkspaceBus`] from `ctx`, inserting a context-local bus if absent.
    #[allow(dead_code)]
    #[must_use]
    pub fn from_context_or_insert(ctx: &egui::Context) -> Self {
        ctx.data_mut(|d| {
            let id = egui::Id::new(FRAME_BUS_CONTEXT_ID);
            if let Some(existing) = d.get_temp::<FrameBusContext>(id) {
                existing.bus
            } else {
                let bus = Self::new();
                d.insert_temp(
                    id,
                    FrameBusContext {
                        bus: bus.clone(),
                        pipeline_dag: PanePipelineDag::default(),
                        link_topology: false,
                        pane_count: 1,
                        start_graph_rev: 0,
                        start_trace_rev: 0,
                    },
                );
                bus
            }
        })
    }

    /// Returns `true` when workspace `Link Topology` synchronization is enabled on `ctx`.
    #[allow(dead_code)]
    #[must_use]
    pub fn is_link_topology_enabled(ctx: &egui::Context) -> bool {
        ctx.data(|d| {
            d.get_temp::<FrameBusContext>(egui::Id::new(FRAME_BUS_CONTEXT_ID))
                .is_some_and(|f| f.link_topology)
        })
    }

    /// Resolves the active [`SharedGraphSnapshot`] for a consumer pane given its [`TopologySource`].
    #[allow(dead_code)]
    #[must_use]
    pub fn active_graph_for(
        ctx: &egui::Context,
        source: TopologySource,
    ) -> Option<Arc<SharedGraphSnapshot>> {
        if source != TopologySource::SharedBus || !Self::is_link_topology_enabled(ctx) {
            return None;
        }
        Self::from_context(ctx)?.latest_graph()
    }
}

/// Projects a single [`FrameBusContext`] onto `egui::Context` once before viewport rendering.
pub(crate) fn project_frame_bus_context(app: &crate::app::MathExplorerApp, ctx: &egui::Context) {
    let bus = app.buses.workspace_bus.clone();
    let frame_ctx = FrameBusContext {
        start_graph_rev: bus.graph_revision(),
        start_trace_rev: bus.trace_revision(),
        bus: bus.clone(),
        pipeline_dag: app.buses.pipeline_dag.clone(),
        link_topology: app.layout.compare_sync.link_topology,
        pane_count: app.viewport_layout.pane_count(),
    };
    let prior = ctx.data_mut(|d| {
        let id = egui::Id::new(FRAME_BUS_CONTEXT_ID);
        let prev = d.get_temp::<FrameBusContext>(id);
        d.insert_temp(id, frame_ctx);
        prev
    });
    if let Some(prev_ctx) = prior {
        if !bus.ptr_eq(&prev_ctx.bus) {
            bus.absorb_ephemeral_bus(&prev_ctx.bus);
        }
    }
}

/// Commits per-frame bus publication effects once after viewport rendering, requesting a repaint
/// when a mid-frame revision advance requires earlier-rendered panes to refresh.
pub(crate) fn commit_frame_bus_context(app: &crate::app::MathExplorerApp, ctx: &egui::Context) {
    let frame_ctx =
        ctx.data(|d| d.get_temp::<FrameBusContext>(egui::Id::new(FRAME_BUS_CONTEXT_ID)));
    let Some(frame_ctx) = frame_ctx else {
        return;
    };
    let graph_advanced = app.buses.workspace_bus.graph_revision() > frame_ctx.start_graph_rev;
    let trace_advanced = app.buses.workspace_bus.trace_revision() > frame_ctx.start_trace_rev;
    let backward_pipeline = app.buses.workspace_bus.take_backward_repaint();
    if ((graph_advanced || trace_advanced) && frame_ctx.pane_count > 1) || backward_pipeline {
        ctx.request_repaint();
    }
}

/// Updates the `link_topology` flag on the currently projected [`FrameBusContext`], if present.
pub(crate) fn sync_link_topology_flag(
    app: &crate::app::MathExplorerApp,
    ctx: &egui::Context,
    enabled: bool,
) {
    app.buses.workspace_bus.install_in_context(ctx, enabled);
}

/// Reads the current workspace [`Arc<SharedGraphSnapshot>`] from `egui::Context` in $O(1)$.
#[allow(dead_code)]
#[must_use]
pub fn read_shared_graph(ctx: &egui::Context) -> Option<Arc<SharedGraphSnapshot>> {
    WorkspaceBus::from_context(ctx)?.latest_graph()
}

/// Publishes a new workspace [`SharedGraphSnapshot`] onto `egui::Context`, advancing revision monotonically.
#[allow(dead_code)]
pub fn publish_shared_graph(
    ctx: &egui::Context,
    graph: SharedGraphSnapshot,
) -> Arc<SharedGraphSnapshot> {
    WorkspaceBus::from_context_or_insert(ctx).publish_shared_graph(graph)
}

/// Seeds `egui::Context` with `graph` only if no shared graph is currently published on the bus.
#[allow(dead_code)]
pub fn seed_shared_graph_if_empty(
    ctx: &egui::Context,
    graph: &SharedGraphSnapshot,
) -> Arc<SharedGraphSnapshot> {
    if let Some(existing) = read_shared_graph(ctx) {
        return existing;
    }
    publish_shared_graph(ctx, graph.clone())
}

/// Reads the current [`Arc<EpidemicTraceSignal>`] from `egui::Context`.
#[allow(dead_code)]
#[must_use]
pub fn read_epidemic_trace(ctx: &egui::Context) -> Option<Arc<EpidemicTraceSignal>> {
    WorkspaceBus::from_context(ctx)?.latest_epidemic_trace()
}

/// Publishes a new [`EpidemicTraceSignal`] onto `egui::Context`, advancing its revision monotonically.
#[allow(dead_code)]
pub fn publish_epidemic_trace(
    ctx: &egui::Context,
    trace: EpidemicTraceSignal,
) -> Arc<EpidemicTraceSignal> {
    WorkspaceBus::from_context_or_insert(ctx).publish_epidemic_trace(trace)
}

fn active_pane_index(ctx: &egui::Context) -> Option<usize> {
    ctx.data(|d| d.get_temp::<usize>(egui::Id::new(CURRENT_RENDERING_PANE_KEY)))
}

fn record_pane_output(
    ctx: &egui::Context,
    slot_fn: impl FnOnce(&mut WorkspaceBusState, usize) -> bool,
) {
    let Some(pane_idx) = active_pane_index(ctx).filter(|&p| p < MAX_DATAFLOW_PANES) else {
        return;
    };
    let Some(frame_ctx) =
        ctx.data(|d| d.get_temp::<FrameBusContext>(egui::Id::new(FRAME_BUS_CONTEXT_ID)))
    else {
        return;
    };
    frame_ctx
        .bus
        .record_pane_slot(pane_idx, &frame_ctx.pipeline_dag, slot_fn);
}

/// Publishes a canonical [`SharedGraphSnapshot`] from the currently rendering pane for pipeline routing.
#[allow(dead_code)]
pub fn publish_pane_graph(ctx: &egui::Context, payload: Arc<SharedGraphSnapshot>) {
    record_pane_output(ctx, |guard, pane_idx| {
        let changed = guard.pane_graphs[pane_idx]
            .as_ref()
            .is_none_or(|prev| prev.revision != payload.revision);
        guard.pane_graphs[pane_idx] = Some(payload);
        changed
    });
}

/// Publishes a canonical [`SharedPointCloud3D`] from the currently rendering pane for pipeline routing.
#[allow(dead_code)]
pub fn publish_pane_landmarks(ctx: &egui::Context, payload: SharedPointCloud3D) {
    let arc = Arc::new(payload);
    record_pane_output(ctx, |guard, pane_idx| {
        let changed = guard.pane_clouds[pane_idx]
            .as_ref()
            .is_none_or(|prev| prev.revision != arc.revision);
        guard.pane_clouds[pane_idx] = Some(arc);
        changed
    });
}

/// Publishes a [`ScalarField2DPayload`] from the currently rendering pane for pipeline routing.
#[allow(dead_code)]
pub fn publish_pane_scalar_field(ctx: &egui::Context, payload: ScalarField2DPayload) {
    let arc = Arc::new(payload);
    record_pane_output(ctx, |guard, pane_idx| {
        let changed = guard.pane_fields[pane_idx]
            .as_ref()
            .is_none_or(|prev| prev.revision != arc.revision);
        guard.pane_fields[pane_idx] = Some(arc);
        changed
    });
}

/// Polls any upstream [`SharedGraphSnapshot`] routed to the currently rendering pane via [`PanePipelineDag`].
#[allow(dead_code)]
pub fn poll_pane_graph(ctx: &egui::Context) -> Option<Arc<SharedGraphSnapshot>> {
    let pane_idx = active_pane_index(ctx)?;
    let frame_ctx =
        ctx.data(|d| d.get_temp::<FrameBusContext>(egui::Id::new(FRAME_BUS_CONTEXT_ID)))?;
    let link = frame_ctx.pipeline_dag.upstream_for(pane_idx)?;
    (link.kind == DataflowStreamKind::GraphTopology)
        .then(|| frame_ctx.bus.latest_pane_graph(link.from_pane))
        .flatten()
}

/// Polls any upstream [`SharedPointCloud3D`] routed to the currently rendering pane via [`PanePipelineDag`].
#[allow(dead_code)]
pub fn poll_pane_landmarks(ctx: &egui::Context) -> Option<Arc<SharedPointCloud3D>> {
    let pane_idx = active_pane_index(ctx)?;
    let frame_ctx =
        ctx.data(|d| d.get_temp::<FrameBusContext>(egui::Id::new(FRAME_BUS_CONTEXT_ID)))?;
    let link = frame_ctx.pipeline_dag.upstream_for(pane_idx)?;
    (link.kind == DataflowStreamKind::Landmarks3D)
        .then(|| frame_ctx.bus.latest_pane_landmarks(link.from_pane))
        .flatten()
}

/// Polls any upstream [`ScalarField2DPayload`] routed to the currently rendering pane via [`PanePipelineDag`].
#[allow(dead_code)]
pub fn poll_pane_scalar_field(ctx: &egui::Context) -> Option<Arc<ScalarField2DPayload>> {
    let pane_idx = active_pane_index(ctx)?;
    let frame_ctx =
        ctx.data(|d| d.get_temp::<FrameBusContext>(egui::Id::new(FRAME_BUS_CONTEXT_ID)))?;
    let link = frame_ctx.pipeline_dag.upstream_for(pane_idx)?;
    (link.kind == DataflowStreamKind::ScalarField2D)
        .then(|| frame_ctx.bus.latest_pane_field(link.from_pane))
        .flatten()
}
