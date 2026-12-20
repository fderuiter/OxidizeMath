//! Non-crossing 2D polyline overlap detection and Tutte barycentric planar fallback for 3D lifts.

// [cite:knot_braid_topology]

use super::lift_spline::CrossingFrame;
use crate::pure_math::knot_theory::diagram::PlanarDiagram;
use std::f64::consts::TAU;

#[verified_engine::verified]
pub(super) fn has_planar_overlap(
    diagram: &PlanarDiagram,
    polylines: &[Vec<[f64; 2]>],
    frames: &[CrossingFrame],
) -> bool {
    let m = polylines.len();
    debug_assert_eq!(m, diagram.segments.len());
    debug_assert_eq!(frames.len(), diagram.crossings.len());
    if crossings_too_close_or_inverted(diagram, frames) {
        return true;
    }
    for i in 0..m {
        if polyline_self_intersects_2d(&polylines[i]) {
            return true;
        }
        for j in (i + 1)..m {
            if polylines_intersect_2d(&polylines[i], &polylines[j]) {
                return true;
            }
        }
        let seg = &diagram.segments[i];
        for (ci, f) in frames.iter().enumerate() {
            if ci != seg.tail.crossing
                && ci != seg.head.crossing
                && polyline_near_point(&polylines[i], f.pos, 1.15 * f.collar)
            {
                return true;
            }
        }
    }
    false
}

#[verified_engine::verified]
fn crossings_too_close_or_inverted(diagram: &PlanarDiagram, frames: &[CrossingFrame]) -> bool {
    for i in 0..frames.len() {
        for j in (i + 1)..frames.len() {
            let d =
                (frames[i].pos[0] - frames[j].pos[0]).hypot(frames[i].pos[1] - frames[j].pos[1]);
            if d < 1e-3 {
                return true;
            }
        }
        if !crossing_slots_ccw(diagram, i) {
            return true;
        }
    }
    false
}

#[verified_engine::verified]
fn crossing_slots_ccw(diagram: &PlanarDiagram, ci: usize) -> bool {
    let cr = &diagram.crossings[ci];
    let pos = cr.position;
    let mut angles = [0.0_f64; 4];
    for s in 0..4_u8 {
        let seg = &diagram.segments[cr.slots[s as usize]];
        let is_tail = seg.tail.crossing == ci && seg.tail.slot == s;
        let target = if is_tail {
            seg.waypoints
                .first()
                .copied()
                .unwrap_or(diagram.crossings[seg.head.crossing].position)
        } else {
            seg.waypoints
                .last()
                .copied()
                .unwrap_or(diagram.crossings[seg.tail.crossing].position)
        };
        let (dx, dy) = (target[0] - pos[0], target[1] - pos[1]);
        if dx.hypot(dy) <= 1e-9 {
            return false;
        }
        angles[s as usize] = dy.atan2(dx);
    }
    let mut total = 0.0_f64;
    for s in 0..4 {
        let delta = (angles[(s + 1) % 4] - angles[s]).rem_euclid(TAU);
        if delta < 0.06 {
            return false;
        }
        total += delta;
    }
    (total - TAU).abs() < 1e-3
}

struct ComponentEmbedding {
    crossing_pos: Vec<[f64; 2]>,
    seg_waypoints: Vec<(usize, [f64; 2], [f64; 2])>,
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub(super) fn tutte_planar_embedding(diagram: &PlanarDiagram) -> PlanarDiagram {
    let mut out = diagram.clone();
    if diagram.crossings.is_empty() {
        return out;
    }
    let comps = crossing_components(diagram);
    let num_comps = comps.len();
    for (comp_idx, comp_crossings) in comps.iter().enumerate() {
        let emb = embed_component_tutte(diagram, comp_crossings);
        let x_shift = ((comp_idx as f64) - 0.5 * ((num_comps - 1) as f64)) * 2.4;
        for (&global_c, &p) in comp_crossings.iter().zip(emb.crossing_pos.iter()) {
            out.crossings[global_c].position = [p[0] + x_shift, p[1]];
        }
        for (seg_id, m0, m1) in emb.seg_waypoints {
            out.segments[seg_id].waypoints =
                vec![[m0[0] + x_shift, m0[1]], [m1[0] + x_shift, m1[1]]];
        }
    }
    out
}

fn crossing_components(diagram: &PlanarDiagram) -> Vec<Vec<usize>> {
    let c = diagram.crossings.len();
    let mut visited = vec![false; c];
    let mut comps = Vec::new();
    let mut stack = Vec::new();
    for start in 0..c {
        if visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        visited[start] = true;
        stack.push(start);
        while let Some(v) = stack.pop() {
            comp.push(v);
            for &seg_id in &diagram.crossings[v].slots {
                let seg = &diagram.segments[seg_id];
                for nbr in [seg.tail.crossing, seg.head.crossing] {
                    if !visited[nbr] {
                        visited[nbr] = true;
                        stack.push(nbr);
                    }
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

fn embed_component_tutte(diagram: &PlanarDiagram, comp_crossings: &[usize]) -> ComponentEmbedding {
    let vc = comp_crossings.len();
    let mut c_to_local = vec![usize::MAX; diagram.crossings.len()];
    for (lv, &gc) in comp_crossings.iter().enumerate() {
        c_to_local[gc] = lv;
    }
    let mut comp_segs = Vec::with_capacity(2 * vc);
    let mut s_to_local = vec![usize::MAX; diagram.segments.len()];
    for (sid, seg) in diagram.segments.iter().enumerate() {
        if c_to_local[seg.tail.crossing] != usize::MAX {
            s_to_local[sid] = comp_segs.len();
            comp_segs.push(sid);
        }
    }
    let es = comp_segs.len();
    debug_assert_eq!(es, 2 * vc);

    let faces = build_subdivided_faces(diagram, comp_crossings, &s_to_local, es);
    let outer_idx = select_outer_face(&faces);
    let (adj, outer_face) =
        triangulate_subdivided_map(diagram, &comp_segs, &c_to_local, vc, &faces, outer_idx);
    let mut pos = solve_tutte_barycentric(&adj, &outer_face);
    ensure_ccw_crossing_orientation(diagram, comp_crossings, &s_to_local, vc, &mut pos);
    normalize_disk_positions(&mut pos);

    let crossing_pos = pos[..vc].to_vec();
    let seg_waypoints = comp_segs
        .iter()
        .enumerate()
        .map(|(le, &sid)| (sid, pos[vc + 2 * le], pos[vc + 2 * le + 1]))
        .collect();
    ComponentEmbedding {
        crossing_pos,
        seg_waypoints,
    }
}

fn build_subdivided_faces(
    diagram: &PlanarDiagram,
    comp_crossings: &[usize],
    s_to_local: &[usize],
    es: usize,
) -> Vec<Vec<usize>> {
    let vc = comp_crossings.len();
    let mut slot_half = vec![[usize::MAX; 4]; vc];
    let mut half_loc = vec![(0_usize, 0_u8); 2 * es];
    for (lv, &gc) in comp_crossings.iter().enumerate() {
        let cr = &diagram.crossings[gc];
        for s in 0..4_u8 {
            let sid = cr.slots[s as usize];
            let le = s_to_local[sid];
            let seg = &diagram.segments[sid];
            let h = if seg.tail.crossing == gc && seg.tail.slot == s {
                2 * le
            } else {
                2 * le + 1
            };
            slot_half[lv][s as usize] = h;
            half_loc[h] = (lv, s);
        }
    }
    let mut visited = vec![false; 2 * es];
    let mut faces = Vec::new();
    for start_h in 0..(2 * es) {
        if visited[start_h] {
            continue;
        }
        let mut face = Vec::new();
        let mut cur = start_h;
        while !visited[cur] {
            visited[cur] = true;
            let (lv, _) = half_loc[cur];
            let le = cur / 2;
            face.push(lv);
            if cur % 2 == 0 {
                face.push(vc + 2 * le);
                face.push(vc + 2 * le + 1);
            } else {
                face.push(vc + 2 * le + 1);
                face.push(vc + 2 * le);
            }
            let (nv, ns) = half_loc[cur ^ 1];
            cur = slot_half[nv][((ns + 1) % 4) as usize];
        }
        faces.push(face);
    }
    faces
}

#[verified_engine::verified]
fn select_outer_face(faces: &[Vec<usize>]) -> usize {
    let mut best_simple: Option<(usize, usize)> = None;
    for (idx, face) in faces.iter().enumerate() {
        let mut simple = true;
        for i in 0..face.len() {
            if face[(i + 1)..].contains(&face[i]) {
                simple = false;
                break;
            }
        }
        if simple && best_simple.is_none_or(|(_, len)| face.len() > len) {
            best_simple = Some((idx, face.len()));
        }
    }
    best_simple.map_or(0, |(idx, _)| idx)
}

fn triangulate_subdivided_map(
    diagram: &PlanarDiagram,
    comp_segs: &[usize],
    c_to_local: &[usize],
    vc: usize,
    faces: &[Vec<usize>],
    outer_idx: usize,
) -> (Vec<Vec<usize>>, Vec<usize>) {
    let n_base = vc + 2 * comp_segs.len();
    let mut adj = vec![Vec::new(); n_base];
    for (le, &sid) in comp_segs.iter().enumerate() {
        let seg = &diagram.segments[sid];
        let u = c_to_local[seg.tail.crossing];
        let v = c_to_local[seg.head.crossing];
        let m0 = vc + 2 * le;
        let m1 = vc + 2 * le + 1;
        add_undirected_edge(&mut adj, u, m0);
        add_undirected_edge(&mut adj, m0, m1);
        add_undirected_edge(&mut adj, m1, v);
    }
    for (f_idx, face) in faces.iter().enumerate() {
        if f_idx == outer_idx || face.len() <= 3 {
            continue;
        }
        let flen = face.len();
        for k in 0..(flen / 3) {
            let prev = face[(3 * k + flen - 1) % flen];
            let next = face[(3 * k + 1) % flen];
            add_undirected_edge(&mut adj, prev, next);
        }
        let u_f = adj.len();
        adj.push(Vec::new());
        for (i, &v) in face.iter().enumerate() {
            if i % 3 != 0 {
                add_undirected_edge(&mut adj, u_f, v);
            }
        }
    }
    (adj, faces[outer_idx].clone())
}

#[verified_engine::verified]
fn add_undirected_edge(adj: &mut [Vec<usize>], a: usize, b: usize) {
    if a != b && !adj[a].contains(&b) {
        adj[a].push(b);
        adj[b].push(a);
    }
}

fn solve_tutte_barycentric(adj: &[Vec<usize>], outer_face: &[usize]) -> Vec<[f64; 2]> {
    let n = adj.len();
    let mut pos = vec![[0.0_f64; 2]; n];
    let mut pinned = vec![false; n];
    let k = outer_face.len().max(1);
    for (i, &v) in outer_face.iter().enumerate() {
        let ang = TAU * (i as f64) / (k as f64);
        pos[v] = [ang.cos(), ang.sin()];
        pinned[v] = true;
    }
    let omega = 1.55_f64;
    for _ in 0..800 {
        let mut max_delta = 0.0_f64;
        for v in 0..n {
            if pinned[v] || adj[v].is_empty() {
                continue;
            }
            let (mut sx, mut sy) = (0.0_f64, 0.0_f64);
            for &nbr in &adj[v] {
                sx += pos[nbr][0];
                sy += pos[nbr][1];
            }
            let inv = 1.0 / (adj[v].len() as f64);
            let dx = omega * (sx * inv - pos[v][0]);
            let dy = omega * (sy * inv - pos[v][1]);
            pos[v][0] += dx;
            pos[v][1] += dy;
            max_delta = max_delta.max(dx.hypot(dy));
        }
        if max_delta < 1e-11 {
            break;
        }
    }
    pos
}

#[verified_engine::verified]
fn ensure_ccw_crossing_orientation(
    diagram: &PlanarDiagram,
    comp_crossings: &[usize],
    s_to_local: &[usize],
    vc: usize,
    pos: &mut [[f64; 2]],
) {
    let mut vote = 0_i64;
    for (lv, &gc) in comp_crossings.iter().enumerate() {
        let cr = &diagram.crossings[gc];
        let p = pos[lv];
        let mut angles = [0.0_f64; 4];
        for s in 0..4_u8 {
            let sid = cr.slots[s as usize];
            let le = s_to_local[sid];
            let seg = &diagram.segments[sid];
            let nbr_v = if seg.tail.crossing == gc && seg.tail.slot == s {
                vc + 2 * le
            } else {
                vc + 2 * le + 1
            };
            angles[s as usize] = (pos[nbr_v][1] - p[1]).atan2(pos[nbr_v][0] - p[0]);
        }
        let sum: f64 = (0..4)
            .map(|s| (angles[(s + 1) % 4] - angles[s]).rem_euclid(TAU))
            .sum();
        vote += if (sum - TAU).abs() < 0.5 { 1 } else { -1 };
    }
    if vote < 0 {
        for p in pos.iter_mut() {
            p[1] = -p[1];
        }
    }
}

#[verified_engine::verified]
fn normalize_disk_positions(pos: &mut [[f64; 2]]) {
    let max_r = pos
        .iter()
        .map(|p| p[0].hypot(p[1]))
        .fold(1e-6_f64, f64::max);
    let scale = 0.92 / max_r;
    for p in pos.iter_mut() {
        p[0] *= scale;
        p[1] *= scale;
    }
}

#[verified_engine::verified]
fn polyline_self_intersects_2d(poly: &[[f64; 2]]) -> bool {
    let segs = poly.len().saturating_sub(1);
    for i in 0..segs {
        for j in (i + 2)..segs {
            if segments_cross_2d(poly[i], poly[i + 1], poly[j], poly[j + 1]) {
                return true;
            }
        }
    }
    false
}

#[verified_engine::verified]
fn polylines_intersect_2d(a: &[[f64; 2]], b: &[[f64; 2]]) -> bool {
    debug_assert!(a.len() >= 2 && b.len() >= 2);
    for w1 in a.windows(2) {
        for w2 in b.windows(2) {
            if segments_cross_2d(w1[0], w1[1], w2[0], w2[1]) {
                return true;
            }
        }
    }
    false
}

#[verified_engine::verified]
fn segments_cross_2d(a0: [f64; 2], a1: [f64; 2], b0: [f64; 2], b1: [f64; 2]) -> bool {
    debug_assert!(a0[0].is_finite() && b0[0].is_finite());
    let (dax, day) = (a1[0] - a0[0], a1[1] - a0[1]);
    let (dbx, dby) = (b1[0] - b0[0], b1[1] - b0[1]);
    let denom = dax * dby - day * dbx;
    if denom.abs() <= 1e-12 {
        return false;
    }
    let (rx, ry) = (b0[0] - a0[0], b0[1] - a0[1]);
    let s = (rx * dby - ry * dbx) / denom;
    let t = (rx * day - ry * dax) / denom;
    (-1e-4..=1.0 + 1e-4).contains(&s) && (-1e-4..=1.0 + 1e-4).contains(&t)
}

#[verified_engine::verified]
fn polyline_near_point(poly: &[[f64; 2]], pt: [f64; 2], tol: f64) -> bool {
    debug_assert!(tol >= 0.0);
    let tol2 = tol * tol;
    for w in poly.windows(2) {
        let (dx, dy) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        let l2 = dx * dx + dy * dy;
        let u = if l2 <= 1e-24 {
            0.0
        } else {
            (((pt[0] - w[0][0]) * dx + (pt[1] - w[0][1]) * dy) / l2).clamp(0.0, 1.0)
        };
        let (qx, qy) = (w[0][0] + u * dx - pt[0], w[0][1] + u * dy - pt[1]);
        if qx * qx + qy * qy <= tol2 {
            return true;
        }
    }
    false
}
