//! Arena layout planning and flow extraction helpers for Edmonds-Karp max-flow/min-cut.

use super::super::error::GraphTheoryError;
use super::EdmondsKarpScratch;
use math_memory::{ArenaLayout, ArenaRegion};

pub(super) struct EdmondsKarpRegions {
    pub(super) layout: ArenaLayout,
    pub(super) edge_u: ArenaRegion<usize>,
    pub(super) edge_v: ArenaRegion<usize>,
    pub(super) edge_cap: ArenaRegion<f64>,
    pub(super) head_offsets: ArenaRegion<usize>,
    pub(super) csr_arcs: ArenaRegion<usize>,
    pub(super) write_cursor: ArenaRegion<usize>,
    pub(super) residual: ArenaRegion<f64>,
    pub(super) bfs_queue: ArenaRegion<usize>,
    pub(super) parent_arc: ArenaRegion<usize>,
}

impl EdmondsKarpRegions {
    pub(super) fn plan(n: usize, m: usize) -> Option<Self> {
        let mut layout = ArenaLayout::new();
        let edge_u = layout.reserve::<usize>(m).ok()?;
        let edge_v = layout.reserve::<usize>(m).ok()?;
        let edge_cap = layout.reserve::<f64>(m).ok()?;
        let head_offsets = layout.reserve::<usize>(n.checked_add(1)?).ok()?;
        let arc_len = m.checked_mul(2)?;
        let csr_arcs = layout.reserve::<usize>(arc_len).ok()?;
        let write_cursor = layout.reserve::<usize>(n).ok()?;
        let residual = layout.reserve::<f64>(arc_len).ok()?;
        let bfs_queue = layout.reserve::<usize>(n).ok()?;
        let parent_arc = layout.reserve::<usize>(n).ok()?;
        Some(Self {
            layout,
            edge_u,
            edge_v,
            edge_cap,
            head_offsets,
            csr_arcs,
            write_cursor,
            residual,
            bfs_queue,
            parent_arc,
        })
    }
}

#[verified_engine::verified]
pub(super) fn extract_flows_and_cut_capacity(
    scratch: &EdmondsKarpScratch,
    source_side: &[bool],
    out_edge_flows: &mut [f64],
) -> f64 {
    let edge_u = scratch.edge_u_slice();
    let edge_v = scratch.edge_v_slice();
    let edge_cap = scratch.arena.region_slice(scratch.edge_cap);
    let residual = scratch.arena.region_slice(scratch.residual);
    let mut cut_cap = 0.0;
    for e in 0..scratch.num_edges {
        let (u, v, cap) = (edge_u[e], edge_v[e], edge_cap[e]);
        out_edge_flows[e] = if u == v {
            0.0
        } else if scratch.directed {
            (cap - residual[2 * e]).clamp(0.0, cap)
        } else {
            (cap - residual[2 * e]).clamp(-cap, cap)
        };
        let crosses = if scratch.directed {
            source_side[u] && !source_side[v]
        } else {
            source_side[u] != source_side[v]
        };
        if crosses {
            cut_cap += cap;
        }
    }
    assert!(cut_cap >= 0.0);
    cut_cap
}

#[verified_engine::verified]
pub(super) fn validate_in_place_buffers(
    scratch: &EdmondsKarpScratch,
    source: usize,
    sink: usize,
    out_edge_flows: &[f64],
    out_source_side: &[bool],
) -> Result<(), GraphTheoryError> {
    if source >= scratch.num_nodes {
        return Err(GraphTheoryError::InvalidTerminal {
            node: source,
            vertex_count: scratch.num_nodes,
        });
    }
    if sink >= scratch.num_nodes {
        return Err(GraphTheoryError::InvalidTerminal {
            node: sink,
            vertex_count: scratch.num_nodes,
        });
    }
    if source == sink {
        return Err(GraphTheoryError::SourceEqualsSink { node: source });
    }
    if out_edge_flows.len() != scratch.num_edges {
        return Err(GraphTheoryError::ScratchBufferMismatch {
            expected: scratch.num_edges,
            actual: out_edge_flows.len(),
        });
    }
    if out_source_side.len() != scratch.num_nodes {
        return Err(GraphTheoryError::ScratchBufferMismatch {
            expected: scratch.num_nodes,
            actual: out_source_side.len(),
        });
    }
    assert!(source != sink && source < scratch.num_nodes && sink < scratch.num_nodes);
    Ok(())
}
