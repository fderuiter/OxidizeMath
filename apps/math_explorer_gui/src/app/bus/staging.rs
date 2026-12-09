//! Unified [`WorkspaceBus`] storage and single-projection [`FrameBusContext`] lifecycle.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::payloads::{
    SharedGraphSnapshot, MAX_SHARED_GRAPH_EDGES, MAX_SHARED_GRAPH_NODES, MAX_SHARED_LANDMARKS,
};
use super::pipeline::{PanePipelineDag, MAX_DATAFLOW_PANES};
use super::signals::{EpidemicTraceSignal, ScalarField2DPayload, SharedPointCloud3D};
use super::WorkspaceDataBusSnapshot;
use std::sync::{Arc, RwLock};

pub(super) const FRAME_BUS_CONTEXT_ID: &str = "oxidize_frame_bus_context";

#[derive(Debug)]
pub(super) struct WorkspaceBusState {
    next_revision: u64,
    graph_fingerprint: Option<u64>,
    shared_graph: Option<Arc<SharedGraphSnapshot>>,
    epidemic_trace: Option<Arc<EpidemicTraceSignal>>,
    point_cloud_3d: Option<Arc<SharedPointCloud3D>>,
    pending_vr_handoff: Option<Arc<SharedPointCloud3D>>,
    pending_open_vr: bool,
    pub(super) pane_graphs: [Option<Arc<SharedGraphSnapshot>>; MAX_DATAFLOW_PANES],
    pub(super) pane_clouds: [Option<Arc<SharedPointCloud3D>>; MAX_DATAFLOW_PANES],
    pub(super) pane_fields: [Option<Arc<ScalarField2DPayload>>; MAX_DATAFLOW_PANES],
    pending_backward_repaint: bool,
}

impl Default for WorkspaceBusState {
    fn default() -> Self {
        Self {
            next_revision: 1,
            graph_fingerprint: None,
            shared_graph: None,
            epidemic_trace: None,
            point_cloud_3d: None,
            pending_vr_handoff: None,
            pending_open_vr: false,
            pane_graphs: Default::default(),
            pane_clouds: Default::default(),
            pane_fields: Default::default(),
            pending_backward_repaint: false,
        }
    }
}

/// Unified workspace-scoped bus owned by `MathExplorerApp` carrying both workspace snapshots
/// and per-pane staged pipeline payloads over canonical types.
#[derive(Clone, Debug, Default)]
pub struct WorkspaceBus {
    inner: Arc<RwLock<WorkspaceBusState>>,
}

/// Single typed per-frame bus handle projected once onto `egui::Context` before viewport rendering
/// and committed once after viewport rendering.
#[derive(Clone, Debug)]
pub struct FrameBusContext {
    pub(crate) bus: WorkspaceBus,
    pub(crate) pipeline_dag: PanePipelineDag,
    pub(crate) link_topology: bool,
    pub(crate) pane_count: usize,
    pub(crate) start_graph_rev: u64,
    pub(crate) start_trace_rev: u64,
}

impl WorkspaceBus {
    /// Creates an isolated workspace-scoped [`WorkspaceBus`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when both handles reference the same underlying workspace bus allocation.
    #[allow(dead_code)]
    #[must_use]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Returns `true` when neither a workspace shared graph nor an epidemic trace is present.
    #[allow(dead_code)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        let Ok(guard) = self.inner.read() else {
            return true;
        };
        guard.shared_graph.is_none() && guard.epidemic_trace.is_none()
    }

    /// Returns the monotonic revision of the current workspace [`SharedGraphSnapshot`], or `0`.
    #[must_use]
    pub fn graph_revision(&self) -> u64 {
        self.inner
            .read()
            .ok()
            .and_then(|g| g.shared_graph.as_ref().map(|s| s.revision))
            .unwrap_or(0)
    }

    /// Returns the monotonic revision of the current [`EpidemicTraceSignal`], or `0`.
    #[must_use]
    pub fn trace_revision(&self) -> u64 {
        self.inner
            .read()
            .ok()
            .and_then(|g| g.epidemic_trace.as_ref().map(|t| t.revision))
            .unwrap_or(0)
    }

    /// Extracts the serializable session/URL bus snapshot (`shared_graph` + `epidemic_trace`).
    #[must_use]
    pub fn snapshot_data_bus(&self) -> WorkspaceDataBusSnapshot {
        let Ok(guard) = self.inner.read() else {
            return WorkspaceDataBusSnapshot::default();
        };
        WorkspaceDataBusSnapshot {
            shared_graph: guard.shared_graph.clone(),
            epidemic_trace: guard.epidemic_trace.clone(),
        }
    }

    /// Replaces the workspace `shared_graph` and `epidemic_trace` from a deserialized snapshot.
    pub fn restore_data_bus(&self, snap: WorkspaceDataBusSnapshot) {
        let Ok(mut guard) = self.inner.write() else {
            return;
        };
        if let Some(ref g) = snap.shared_graph {
            guard.next_revision = guard.next_revision.max(g.revision.saturating_add(1));
        }
        if let Some(ref t) = snap.epidemic_trace {
            guard.next_revision = guard.next_revision.max(t.revision.saturating_add(1));
        }
        guard.shared_graph = snap.shared_graph;
        guard.epidemic_trace = snap.epidemic_trace;
        guard.graph_fingerprint = None;
    }

    /// Clears persisted workspace snapshots (`shared_graph` and `epidemic_trace`).
    pub fn clear_data_bus(&self) {
        self.restore_data_bus(WorkspaceDataBusSnapshot::default());
    }

    /// Directly sets the workspace shared graph snapshot (used by tests and hydration).
    #[allow(dead_code)]
    pub fn set_shared_graph(&self, graph: Option<Arc<SharedGraphSnapshot>>) {
        let Ok(mut guard) = self.inner.write() else {
            return;
        };
        if let Some(ref g) = graph {
            guard.next_revision = guard.next_revision.max(g.revision.saturating_add(1));
        }
        guard.shared_graph = graph;
        guard.graph_fingerprint = None;
    }

    /// Returns the latest workspace [`SharedGraphSnapshot`], if any.
    #[must_use]
    pub fn latest_graph(&self) -> Option<Arc<SharedGraphSnapshot>> {
        self.inner.read().ok()?.shared_graph.clone()
    }

    /// Returns the latest [`EpidemicTraceSignal`], if any.
    #[allow(dead_code)]
    #[must_use]
    pub fn latest_epidemic_trace(&self) -> Option<Arc<EpidemicTraceSignal>> {
        self.inner.read().ok()?.epidemic_trace.clone()
    }

    /// Publishes a workspace [`SharedGraphSnapshot`], advancing revision monotonically.
    pub fn publish_shared_graph(&self, mut graph: SharedGraphSnapshot) -> Arc<SharedGraphSnapshot> {
        let Ok(mut guard) = self.inner.write() else {
            return Arc::new(graph);
        };
        let cur_rev = guard.shared_graph.as_ref().map_or(0, |g| g.revision);
        let next_rev = cur_rev
            .saturating_add(1)
            .max(guard.next_revision)
            .max(graph.revision.max(1));
        graph.revision = next_rev;
        guard.next_revision = next_rev.saturating_add(1);
        guard.graph_fingerprint = None;
        let arc = Arc::new(graph);
        guard.shared_graph = Some(Arc::clone(&arc));
        arc
    }

    /// Publishes a copy-on-write [`SharedGraphSnapshot`] when `fingerprint` differs from the current revision.
    #[allow(dead_code)]
    pub fn publish_graph_if_changed(
        &self,
        fingerprint: u64,
        directed: bool,
        raw_nodes: &[(usize, [f32; 2])],
        raw_edges: &[(usize, usize, f64)],
    ) -> Option<(Arc<SharedGraphSnapshot>, bool)> {
        let mut guard = self.inner.write().ok()?;
        if guard.graph_fingerprint == Some(fingerprint) {
            if let Some(ref existing) = guard.shared_graph {
                return Some((Arc::clone(existing), false));
            }
        }
        let cur_rev = guard.shared_graph.as_ref().map_or(0, |g| g.revision);
        let rev = guard.next_revision.max(cur_rev.saturating_add(1)).max(1);
        guard.next_revision = rev.saturating_add(1);
        let snap = Arc::new(SharedGraphSnapshot::from_raw_bounded(
            rev,
            directed,
            raw_nodes,
            raw_edges,
            MAX_SHARED_GRAPH_NODES,
            MAX_SHARED_GRAPH_EDGES,
        ));
        guard.graph_fingerprint = Some(fingerprint);
        guard.shared_graph = Some(Arc::clone(&snap));
        Some((snap, true))
    }

    /// Publishes a new [`EpidemicTraceSignal`], advancing its revision monotonically.
    #[allow(dead_code)]
    pub fn publish_epidemic_trace(
        &self,
        mut trace: EpidemicTraceSignal,
    ) -> Arc<EpidemicTraceSignal> {
        let Ok(mut guard) = self.inner.write() else {
            return Arc::new(trace);
        };
        let cur_rev = guard.epidemic_trace.as_ref().map_or(0, |t| t.revision);
        let next_rev = cur_rev.saturating_add(1).max(trace.revision.max(1));
        trace.revision = next_rev;
        let arc = Arc::new(trace);
        guard.epidemic_trace = Some(Arc::clone(&arc));
        arc
    }

    /// Publishes a live 3D landmark point-cloud frame into this workspace bus.
    #[allow(dead_code)]
    pub fn publish_point_cloud_3d(
        &self,
        points: Vec<[f64; 3]>,
        sigma: f64,
        rho: f64,
        beta: f64,
        dt: f64,
    ) -> Option<Arc<SharedPointCloud3D>> {
        let mut guard = self.inner.write().ok()?;
        let rev = guard.next_revision.max(1);
        guard.next_revision = rev.saturating_add(1);
        let cloud = Arc::new(SharedPointCloud3D::sanitized(
            rev,
            points,
            MAX_SHARED_LANDMARKS,
            sigma,
            rho,
            beta,
            dt,
        ));
        guard.point_cloud_3d = Some(Arc::clone(&cloud));
        Some(cloud)
    }

    /// Returns the latest live 3D point cloud if newer than `after_revision`.
    #[allow(dead_code)]
    #[must_use]
    pub fn latest_point_cloud_3d_since(
        &self,
        after_revision: u64,
    ) -> Option<Arc<SharedPointCloud3D>> {
        let guard = self.inner.read().ok()?;
        let cloud = guard.point_cloud_3d.as_ref()?;
        (cloud.revision > after_revision).then(|| Arc::clone(cloud))
    }

    /// Submits a one-click 3D landmark handoff payload and optionally requests opening `VietorisRipsTool`.
    #[allow(dead_code)]
    pub fn submit_vr_handoff(
        &self,
        points: Vec<[f64; 3]>,
        sigma: f64,
        rho: f64,
        beta: f64,
        dt: f64,
        request_open: bool,
    ) -> Option<Arc<SharedPointCloud3D>> {
        let mut guard = self.inner.write().ok()?;
        let rev = guard.next_revision.max(1);
        guard.next_revision = rev.saturating_add(1);
        let cloud = Arc::new(SharedPointCloud3D::sanitized(
            rev,
            points,
            MAX_SHARED_LANDMARKS,
            sigma,
            rho,
            beta,
            dt,
        ));
        guard.pending_vr_handoff = Some(Arc::clone(&cloud));
        guard.point_cloud_3d = Some(Arc::clone(&cloud));
        if request_open {
            guard.pending_open_vr = true;
        }
        Some(cloud)
    }

    /// Consumes a pending one-click `VietorisRipsTool` landmark handoff payload.
    #[allow(dead_code)]
    #[must_use]
    pub fn take_vr_handoff(&self) -> Option<Arc<SharedPointCloud3D>> {
        self.inner.write().ok()?.pending_vr_handoff.take()
    }

    /// Marks a pending cross-tab navigation request to open `VietorisRipsTool`.
    #[allow(dead_code)]
    pub fn request_open_vietoris_rips(&self) {
        if let Ok(mut guard) = self.inner.write() {
            guard.pending_open_vr = true;
        }
    }

    /// Consumes any pending request to open `VietorisRipsTool`.
    #[allow(dead_code)]
    #[must_use]
    pub fn take_open_vietoris_rips_request(&self) -> bool {
        let Ok(mut guard) = self.inner.write() else {
            return false;
        };
        let requested = guard.pending_open_vr;
        guard.pending_open_vr = false;
        requested
    }

    /// Swaps cached per-pane pipeline payload slots when two panes exchange positions.
    pub fn swap_panes(&self, pane_a: usize, pane_b: usize) {
        if pane_a < MAX_DATAFLOW_PANES && pane_b < MAX_DATAFLOW_PANES && pane_a != pane_b {
            if let Ok(mut guard) = self.inner.write() {
                guard.pane_graphs.swap(pane_a, pane_b);
                guard.pane_clouds.swap(pane_a, pane_b);
                guard.pane_fields.swap(pane_a, pane_b);
            }
        }
    }

    /// Drops cached per-pane pipeline payloads on inactive panes (`>= active_pane_count`).
    pub fn prune_inactive(&self, active_pane_count: usize) {
        for idx in active_pane_count..MAX_DATAFLOW_PANES {
            self.clear_pane(idx);
        }
    }

    /// Clears all per-pane pipeline payloads published by `pane_idx`.
    pub fn clear_pane(&self, pane_idx: usize) {
        if pane_idx < MAX_DATAFLOW_PANES {
            if let Ok(mut guard) = self.inner.write() {
                guard.pane_graphs[pane_idx] = None;
                guard.pane_clouds[pane_idx] = None;
                guard.pane_fields[pane_idx] = None;
            }
        }
    }

    /// Returns the latest per-pane graph snapshot published by `pane_idx`.
    #[allow(dead_code)]
    #[must_use]
    pub fn latest_pane_graph(&self, pane_idx: usize) -> Option<Arc<SharedGraphSnapshot>> {
        self.inner
            .read()
            .ok()?
            .pane_graphs
            .get(pane_idx)
            .and_then(Clone::clone)
    }

    /// Returns the latest per-pane 3D point cloud published by `pane_idx`.
    #[allow(dead_code)]
    #[must_use]
    pub fn latest_pane_landmarks(&self, pane_idx: usize) -> Option<Arc<SharedPointCloud3D>> {
        self.inner
            .read()
            .ok()?
            .pane_clouds
            .get(pane_idx)
            .and_then(Clone::clone)
    }

    /// Returns the latest per-pane 2D scalar field published by `pane_idx`.
    #[allow(dead_code)]
    #[must_use]
    pub fn latest_pane_field(&self, pane_idx: usize) -> Option<Arc<ScalarField2DPayload>> {
        self.inner
            .read()
            .ok()?
            .pane_fields
            .get(pane_idx)
            .and_then(Clone::clone)
    }

    pub(super) fn absorb_ephemeral_bus(&self, other: &Self) {
        let Ok(mut other_guard) = other.inner.write() else {
            return;
        };
        let Ok(mut self_guard) = self.inner.write() else {
            return;
        };
        if self_guard.shared_graph.is_none() && other_guard.shared_graph.is_some() {
            self_guard.shared_graph = other_guard.shared_graph.take();
            self_guard.graph_fingerprint = other_guard.graph_fingerprint.take();
        }
        if other_guard.point_cloud_3d.is_some() {
            self_guard.point_cloud_3d = other_guard.point_cloud_3d.take();
        }
        if other_guard.pending_vr_handoff.is_some() {
            self_guard.pending_vr_handoff = other_guard.pending_vr_handoff.take();
        }
        if other_guard.pending_open_vr {
            self_guard.pending_open_vr = true;
            other_guard.pending_open_vr = false;
        }
        self_guard.next_revision = self_guard.next_revision.max(other_guard.next_revision);
    }

    pub(super) fn take_backward_repaint(&self) -> bool {
        self.inner
            .write()
            .ok()
            .is_some_and(|mut g| std::mem::take(&mut g.pending_backward_repaint))
    }

    pub(super) fn record_pane_slot(
        &self,
        pane_idx: usize,
        pipeline_dag: &PanePipelineDag,
        slot_fn: impl FnOnce(&mut WorkspaceBusState, usize) -> bool,
    ) {
        let Ok(mut guard) = self.inner.write() else {
            return;
        };
        let advanced = slot_fn(&mut guard, pane_idx);
        if advanced
            && pipeline_dag
                .links()
                .iter()
                .any(|l| l.from_pane == pane_idx && l.to_pane < pane_idx)
        {
            guard.pending_backward_repaint = true;
        }
    }
}
