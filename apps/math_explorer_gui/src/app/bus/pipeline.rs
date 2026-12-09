//! Cycle-checked cross-pane routing table (`PanePipelineDag`) over canonical bus streams.

#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use serde::{Deserialize, Serialize};

/// Maximum number of viewport panes supported by `ViewportLayout::QuadGrid`.
pub const MAX_DATAFLOW_PANES: usize = 4;

/// Typed cross-pane stream families routed by [`PanePipelineDag`] over [`super::WorkspaceBus`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DataflowStreamKind {
    /// Canonical weighted graph snapshot (`SharedGraphSnapshot`).
    GraphTopology,
    /// Canonical 3D point cloud (`SharedPointCloud3D`).
    Landmarks3D,
    /// Row-major 2D scalar field grid (`ScalarField2DPayload`).
    ScalarField2D,
}

impl DataflowStreamKind {
    /// Human-readable label for UI menus and ARIA live announcements.
    pub const fn label(self) -> &'static str {
        match self {
            Self::GraphTopology => "graph topology",
            Self::Landmarks3D => "3D landmarks",
            Self::ScalarField2D => "2D scalar field",
        }
    }
}

/// Returns the stream kind emitted by `tool_id`, if it acts as a bus producer.
#[verified_engine::verified]
pub fn tool_produced_stream(tool_id: Option<&str>) -> Option<DataflowStreamKind> {
    match tool_id {
        Some("GraphEditorTool") => Some(DataflowStreamKind::GraphTopology),
        Some("AttractorPlotter") => Some(DataflowStreamKind::Landmarks3D),
        Some("MorphogenesisTool") => Some(DataflowStreamKind::ScalarField2D),
        _ => None,
    }
}

/// Returns stream kinds consumed by `tool_id`, if it acts as a bus sink.
pub fn tool_accepted_streams(tool_id: Option<&str>) -> &'static [DataflowStreamKind] {
    match tool_id {
        Some("NetworkPropagationTool" | "NeuralNetworkVizTool") => {
            &[DataflowStreamKind::GraphTopology]
        }
        Some("VietorisRipsTool") => &[
            DataflowStreamKind::Landmarks3D,
            DataflowStreamKind::ScalarField2D,
        ],
        Some("SurfaceViewer") => &[
            DataflowStreamKind::ScalarField2D,
            DataflowStreamKind::Landmarks3D,
        ],
        _ => &[],
    }
}

/// Resolves the compatible [`DataflowStreamKind`] between a producer tool and consumer tool.
pub fn compatible_stream_kind(
    producer_tool_id: Option<&str>,
    consumer_tool_id: Option<&str>,
) -> Option<DataflowStreamKind> {
    let produced = tool_produced_stream(producer_tool_id)?;
    tool_accepted_streams(consumer_tool_id)
        .contains(&produced)
        .then_some(produced)
}

/// Directed dataflow edge connecting an upstream source pane to a downstream sink pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PaneLink {
    /// Upstream producer pane index (`0..MAX_DATAFLOW_PANES`).
    pub from_pane: usize,
    /// Downstream consumer pane index (`0..MAX_DATAFLOW_PANES`).
    pub to_pane: usize,
    /// Routed payload stream kind.
    pub kind: DataflowStreamKind,
}

/// Validation failure returned when mutating [`PanePipelineDag`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DagLinkError {
    /// Pane index exceeds `MAX_DATAFLOW_PANES - 1` or active pane count.
    OutOfBounds,
    /// Source and destination pane indices are identical (`from_pane == to_pane`).
    SelfLoop,
    /// Adding the edge would introduce a directed cycle (`A -> ... -> A`).
    CycleDetected,
    /// Source and destination tools do not share a compatible stream type.
    IncompatibleStream,
}

impl DagLinkError {
    /// Accessible diagnostic message suitable for `TwinSlotLiveRegion` assertive announcements.
    pub const fn message(self) -> &'static str {
        match self {
            Self::OutOfBounds => "Pipeline link rejected: pane index is inactive.",
            Self::SelfLoop => "Pipeline link rejected: a pane cannot stream into itself.",
            Self::CycleDetected => "Pipeline link rejected: connection would create a cycle.",
            Self::IncompatibleStream => {
                "Pipeline link rejected: upstream and downstream tools are incompatible."
            }
        }
    }
}

/// Cycle-checked directed acyclic graph of active cross-pane dataflow links.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PanePipelineDag {
    links: Vec<PaneLink>,
}

impl PanePipelineDag {
    /// Returns `true` when no cross-pane pipeline links are active.
    pub fn is_empty(&self) -> bool {
        self.links.is_empty()
    }

    /// Returns active links sorted deterministically by `(to_pane, from_pane)`.
    pub fn links(&self) -> &[PaneLink] {
        &self.links
    }

    /// Returns the active upstream link feeding `to_pane`, if connected.
    pub fn upstream_for(&self, to_pane: usize) -> Option<PaneLink> {
        self.links.iter().copied().find(|l| l.to_pane == to_pane)
    }

    /// Returns `true` if `from_pane` feeds at least one downstream pane.
    pub fn has_downstream(&self, from_pane: usize) -> bool {
        self.links.iter().any(|l| l.from_pane == from_pane)
    }

    /// Checks whether routing `from_pane -> to_pane` (replacing any prior input on `to_pane`) forms a cycle.
    pub fn would_create_cycle(&self, from_pane: usize, to_pane: usize) -> bool {
        if from_pane == to_pane {
            return true;
        }
        let mut visited = [false; MAX_DATAFLOW_PANES];
        let mut stack = [0usize; MAX_DATAFLOW_PANES];
        let mut top = 0usize;
        if to_pane < MAX_DATAFLOW_PANES {
            visited[to_pane] = true;
            stack[top] = to_pane;
            top += 1;
        }
        while top > 0 {
            top -= 1;
            let curr = stack[top];
            if curr == from_pane {
                return true;
            }
            for link in &self.links {
                if link.to_pane == to_pane {
                    continue;
                }
                if link.from_pane == curr
                    && link.to_pane < MAX_DATAFLOW_PANES
                    && !visited[link.to_pane]
                {
                    visited[link.to_pane] = true;
                    stack[top] = link.to_pane;
                    top += 1;
                }
            }
        }
        false
    }

    /// Connects `from_pane -> to_pane` after validating bounds, self-loops, and DAG acyclicity.
    pub fn connect(
        &mut self,
        from_pane: usize,
        to_pane: usize,
        kind: DataflowStreamKind,
    ) -> Result<(), DagLinkError> {
        if from_pane >= MAX_DATAFLOW_PANES || to_pane >= MAX_DATAFLOW_PANES {
            return Err(DagLinkError::OutOfBounds);
        }
        if from_pane == to_pane {
            return Err(DagLinkError::SelfLoop);
        }
        if self.would_create_cycle(from_pane, to_pane) {
            return Err(DagLinkError::CycleDetected);
        }
        self.links.retain(|l| l.to_pane != to_pane);
        self.links.push(PaneLink {
            from_pane,
            to_pane,
            kind,
        });
        self.sort_canonical();
        Ok(())
    }

    /// Disconnects any upstream feed targeting `to_pane`.
    pub fn disconnect_target(&mut self, to_pane: usize) -> Option<PaneLink> {
        let pos = self.links.iter().position(|l| l.to_pane == to_pane)?;
        Some(self.links.remove(pos))
    }

    /// Clears all pipeline links.
    pub fn clear(&mut self) {
        self.links.clear();
    }

    /// Remaps endpoint pane indices when `pane_a` and `pane_b` swap slots.
    pub fn swap_panes(&mut self, pane_a: usize, pane_b: usize) {
        if pane_a == pane_b {
            return;
        }
        let remap = |idx: usize| {
            if idx == pane_a {
                pane_b
            } else if idx == pane_b {
                pane_a
            } else {
                idx
            }
        };
        for link in &mut self.links {
            link.from_pane = remap(link.from_pane);
            link.to_pane = remap(link.to_pane);
        }
        self.sort_canonical();
    }

    /// Mirrors an upstream feed when cloning `src_pane` into `dst_pane` if valid and acyclic.
    pub fn on_clone_pane(&mut self, src_pane: usize, dst_pane: usize) {
        self.disconnect_target(dst_pane);
        if let Some(up) = self.upstream_for(src_pane) {
            if up.from_pane != dst_pane {
                let _ = self.connect(up.from_pane, dst_pane, up.kind);
            }
        }
    }

    /// Prunes links whose source or target exceeds `active_pane_count - 1`.
    pub fn prune_inactive(&mut self, active_pane_count: usize) {
        self.links
            .retain(|l| l.from_pane < active_pane_count && l.to_pane < active_pane_count);
    }

    /// Prunes links whose current pane tools no longer match `link.kind`.
    pub fn prune_incompatible<'a, F>(&mut self, active_pane_count: usize, tool_id_at: F)
    where
        F: Fn(usize) -> Option<&'a str>,
    {
        self.prune_inactive(active_pane_count);
        self.links.retain(|l| {
            compatible_stream_kind(tool_id_at(l.from_pane), tool_id_at(l.to_pane)) == Some(l.kind)
        });
    }

    /// Atomically validates and restores a slice of links for `active_pane_count` panes.
    pub fn restore_links(
        &mut self,
        links: &[PaneLink],
        active_pane_count: usize,
    ) -> Result<(), DagLinkError> {
        let mut next = Self::default();
        for link in links {
            if link.from_pane >= active_pane_count || link.to_pane >= active_pane_count {
                return Err(DagLinkError::OutOfBounds);
            }
            next.connect(link.from_pane, link.to_pane, link.kind)?;
        }
        *self = next;
        Ok(())
    }

    fn sort_canonical(&mut self) {
        self.links
            .sort_by_key(|l| (l.to_pane, l.from_pane, l.kind as u8));
    }
}
