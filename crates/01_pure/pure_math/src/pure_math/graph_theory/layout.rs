use crate::pure_math::graph_theory::error::GraphTheoryError;
use crate::pure_math::graph_theory::graph::Graph;
use petgraph::graph::NodeIndex;
use petgraph::visit::EdgeRef;
use std::collections::HashMap;

/// Bounding box representation: (min_x, min_y, max_x, max_y)
pub type LayoutBounds = (f32, f32, f32, f32);

#[verified_engine::verified]
fn sanitize_bounds(bounds: LayoutBounds) -> (f32, f32, f32, f32) {
    let (x0, y0, x1, y1) = bounds;
    let sx0 = if x0.is_finite() { x0 } else { 0.0 };
    let sy0 = if y0.is_finite() { y0 } else { 0.0 };
    let sx1 = if x1.is_finite() { x1 } else { sx0 + 100.0 };
    let sy1 = if y1.is_finite() { y1 } else { sy0 + 100.0 };
    (sx0.min(sx1), sy0.min(sy1), sx0.max(sx1), sy0.max(sy1))
}

#[verified_engine::verified]
fn clamp_or_midpoint(val: f32, min_bound: f32, max_bound: f32) -> f32 {
    let mid = 0.5 * min_bound + 0.5 * max_bound;
    if !val.is_finite() || min_bound > max_bound {
        if mid.is_finite() { mid } else { 0.0 }
    } else {
        val.clamp(min_bound, max_bound)
    }
}

/// Computes a circular layout for the nodes in the graph inside the given bounds.
///
/// Nodes are placed evenly along the perimeter of a circle centered within the bounds.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn circular_layout<N, E>(
    graph: &Graph<N, E>,
    bounds: LayoutBounds,
) -> HashMap<NodeIndex, (f32, f32)> {
    let mut positions = HashMap::new();
    let nodes: Vec<NodeIndex> = graph.graph.node_indices().collect();
    let n = nodes.len();

    if n == 0 {
        return positions;
    }

    let (min_x, min_y, max_x, max_y) = sanitize_bounds(bounds);
    let width = (max_x - min_x).max(0.0);
    let height = (max_y - min_y).max(0.0);
    let center_x = 0.5 * min_x + 0.5 * max_x;
    let center_y = 0.5 * min_y + 0.5 * max_y;

    if n == 1 {
        positions.insert(nodes[0], (center_x, center_y));
        return positions;
    }

    let radius = (width.min(height) * 0.35).max(0.0);
    let step = 2.0 * std::f32::consts::PI / (n as f32);

    for (i, &node) in nodes.iter().enumerate() {
        let angle = (i as f32) * step;
        let x = clamp_or_midpoint(center_x + radius * angle.cos(), min_x, max_x);
        let y = clamp_or_midpoint(center_y + radius * angle.sin(), min_y, max_y);
        positions.insert(node, (x, y));
    }

    positions
}

/// Computes a grid layout for the nodes in the graph inside the given bounds.
///
/// Nodes are arranged in a 2D rectangular grid.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn grid_layout<N, E>(
    graph: &Graph<N, E>,
    bounds: LayoutBounds,
) -> HashMap<NodeIndex, (f32, f32)> {
    let mut positions = HashMap::new();
    let nodes: Vec<NodeIndex> = graph.graph.node_indices().collect();
    let n = nodes.len();

    if n == 0 {
        return positions;
    }

    let (min_x, min_y, max_x, max_y) = sanitize_bounds(bounds);
    let width = (max_x - min_x).max(0.0);
    let height = (max_y - min_y).max(0.0);
    let center_x = 0.5 * min_x + 0.5 * max_x;
    let center_y = 0.5 * min_y + 0.5 * max_y;

    if n == 1 {
        positions.insert(nodes[0], (center_x, center_y));
        return positions;
    }

    let cols = (n as f32).sqrt().ceil() as usize;
    let rows = n.div_ceil(cols);

    let margin_x = width * 0.1;
    let margin_y = height * 0.1;
    let usable_w = (width - 2.0 * margin_x).max(0.0);
    let usable_h = (height - 2.0 * margin_y).max(0.0);

    let col_step = if cols > 1 {
        usable_w / ((cols - 1) as f32)
    } else {
        0.0
    };
    let row_step = if rows > 1 {
        usable_h / ((rows - 1) as f32)
    } else {
        0.0
    };

    let start_x = if cols > 1 { min_x + margin_x } else { center_x };
    let start_y = if rows > 1 { min_y + margin_y } else { center_y };

    for (i, &node) in nodes.iter().enumerate() {
        let r = i / cols;
        let c = i % cols;
        let x = clamp_or_midpoint(start_x + (c as f32) * col_step, min_x, max_x);
        let y = clamp_or_midpoint(start_y + (r as f32) * row_step, min_y, max_y);
        positions.insert(node, (x, y));
    }

    positions
}

#[verified_engine::verified]
fn compute_repulsive_forces(positions: &[(f32, f32)], k2: f32, disp: &mut [(f32, f32)]) {
    let n = positions.len();
    for i in 0..n {
        let pos_u = positions[i];

        for j in (i + 1)..n {
            let pos_v = positions[j];

            let mut dx = pos_u.0 - pos_v.0;
            let mut dy = pos_u.1 - pos_v.1;
            let mut dist = (dx * dx + dy * dy).sqrt();

            if !dist.is_finite() || dist < 0.001 {
                dx = 0.01;
                dy = 0.01;
                dist = 0.01414;
            }

            let fr = k2 / dist;
            let fx = (dx / dist) * fr;
            let fy = (dy / dist) * fr;

            disp[i].0 += fx;
            disp[i].1 += fy;
            disp[j].0 -= fx;
            disp[j].1 -= fy;
        }
    }
}

#[verified_engine::verified]
fn compute_attractive_forces(
    edges: &[(usize, usize)],
    positions: &[(f32, f32)],
    k: f32,
    disp: &mut [(f32, f32)],
) {
    for &(u, v) in edges {
        if u == v {
            continue;
        }
        let pos_u = positions[u];
        let pos_v = positions[v];

        let mut dx = pos_u.0 - pos_v.0;
        let mut dy = pos_u.1 - pos_v.1;
        let mut dist = (dx * dx + dy * dy).sqrt();

        if !dist.is_finite() || dist < 0.001 {
            dx = 0.01;
            dy = 0.01;
            dist = 0.01414;
        }

        let fa = (dist * dist) / k;
        let fx = (dx / dist) * fa;
        let fy = (dy / dist) * fa;

        disp[u].0 -= fx;
        disp[u].1 -= fy;
        disp[v].0 += fx;
        disp[v].1 += fy;
    }
}

#[verified_engine::verified]
fn apply_displacements(
    positions: &mut [(f32, f32)],
    disp: &[(f32, f32)],
    temp: f32,
    bounds: (f32, f32, f32, f32),
) {
    let (min_bound_x, min_bound_y, max_bound_x, max_bound_y) = bounds;
    for (pos, d) in positions.iter_mut().zip(disp.iter()) {
        let d_len = (d.0 * d.0 + d.1 * d.1).sqrt();
        if d_len.is_finite() && d_len > 0.0001 {
            let cap = d_len.min(temp);
            pos.0 += (d.0 / d_len) * cap;
            pos.1 += (d.1 / d_len) * cap;
        }
        pos.0 = clamp_or_midpoint(pos.0, min_bound_x, max_bound_x);
        pos.1 = clamp_or_midpoint(pos.1, min_bound_y, max_bound_y);
    }
}

/// Fallible Fruchterman-Reingold spring-electrical layout inside validated `bounds`.
///
/// Evolves pairwise repulsive forces and edge spring attractions with equilibrium spacing
/// $$f_a(d) = \frac{d^2}{k}, \quad f_r(d) = -\frac{k^2}{d}, \quad k = \max\!\left(\sqrt{\frac{W H}{|V|}},\, 10^{-4}\right)$$
/// per Fruchterman & Reingold (1991), *Software: Practice and Experience* 21(11), 1129-1164
/// (`DOI: 10.1002/spe.4380211102`).
///
/// # Stability
/// Floors $k \ge 10^{-4}$ to prevent zero-area division by zero, scales interior margins via
/// $\min(0.05\,\text{span}, 20)$, and applies midpoint fallback when interior bounds collapse.
///
/// # Domain of Validity
/// Requires finite bounding coordinates `(min_x, min_y, max_x, max_y)` satisfying
/// `min_x <= max_x` and `min_y <= max_y`; returns [`GraphTheoryError::InvalidLayoutBounds`] otherwise.
///
/// # Examples
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::graph_theory::{
///     graph::Graph,
///     layout::try_force_directed_layout,
/// };
///
/// let mut g = Graph::<(), ()>::new();
/// let u = g.add_node(());
/// let v = g.add_node(());
/// g.add_edge(u, v, ());
/// let pos = try_force_directed_layout(&g, (0.0, 0.0, 1.0, 1.0), 25)?;
/// assert!(pos[&u].0 >= 0.0 && pos[&u].0 <= 1.0);
/// # Ok::<(), math_explorer::error::Error>(())
/// ```
#[verified_engine::verified]
pub fn try_force_directed_layout<N, E>(
    graph: &Graph<N, E>,
    bounds: LayoutBounds,
    iterations: usize,
) -> Result<HashMap<NodeIndex, (f32, f32)>, GraphTheoryError> {
    let (min_x, min_y, max_x, max_y) = bounds;
    if !min_x.is_finite()
        || !min_y.is_finite()
        || !max_x.is_finite()
        || !max_y.is_finite()
        || min_x > max_x
        || min_y > max_y
    {
        return Err(GraphTheoryError::InvalidLayoutBounds {
            min_x,
            min_y,
            max_x,
            max_y,
        });
    }
    Ok(run_force_directed_sanitized(graph, bounds, iterations))
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn run_force_directed_sanitized<N, E>(
    graph: &Graph<N, E>,
    bounds: LayoutBounds,
    iterations: usize,
) -> HashMap<NodeIndex, (f32, f32)> {
    let initial_positions = circular_layout(graph, bounds);
    let nodes: Vec<NodeIndex> = graph.graph.node_indices().collect();
    let n = nodes.len();
    if n <= 1 || iterations == 0 {
        return initial_positions;
    }

    let (min_x, min_y, max_x, max_y) = bounds;
    let width = (max_x - min_x).max(0.0);
    let height = (max_y - min_y).max(0.0);
    let area = (width * height).max(0.0);
    let k = if area.is_finite() {
        (area / (n as f32)).sqrt().max(1e-4)
    } else {
        1.0
    };
    let k2 = k * k;

    let mut node_to_idx = HashMap::with_capacity(n);
    let mut pos = Vec::with_capacity(n);
    for (i, &node) in nodes.iter().enumerate() {
        node_to_idx.insert(node, i);
        pos.push(initial_positions[&node]);
    }
    let edges: Vec<(usize, usize)> = graph
        .graph
        .edge_references()
        .filter_map(|e| {
            Some((
                *node_to_idx.get(&e.source())?,
                *node_to_idx.get(&e.target())?,
            ))
        })
        .collect();

    let margin_x = (0.05 * width).min(20.0);
    let margin_y = (0.05 * height).min(20.0);
    let clamp_bounds = (
        min_x + margin_x,
        min_y + margin_y,
        max_x - margin_x,
        max_y - margin_y,
    );

    let span_min = width.min(height);
    let mut temp = if span_min.is_finite() {
        (span_min * 0.1).max(1e-4)
    } else {
        10.0
    };
    let dt = temp / (iterations as f32);
    let mut disp = vec![(0.0f32, 0.0f32); n];
    for _step in 0..iterations {
        disp.fill((0.0, 0.0));
        compute_repulsive_forces(&pos, k2, &mut disp);
        compute_attractive_forces(&edges, &pos, k, &mut disp);
        apply_displacements(&mut pos, &disp, temp, clamp_bounds);
        temp = (temp - dt).max(1e-5);
    }
    nodes.into_iter().zip(pos).collect()
}

/// Computes a force-directed layout (Fruchterman-Reingold) for the nodes in the graph inside the given bounds.
///
/// Simulates repulsive forces between nodes and attractive spring forces along edges over `iterations` steps,
/// sanitizing inverted or non-finite bounds without panicking. Prefer [`try_force_directed_layout`] for explicit error handling.
#[verified_engine::verified]
pub fn force_directed_layout<N, E>(
    graph: &Graph<N, E>,
    bounds: LayoutBounds,
    iterations: usize,
) -> HashMap<NodeIndex, (f32, f32)> {
    match try_force_directed_layout(graph, bounds, iterations) {
        Ok(positions) => positions,
        Err(_) => run_force_directed_sanitized(graph, sanitize_bounds(bounds), iterations),
    }
}

// [cite:graph_parameters_rust]
