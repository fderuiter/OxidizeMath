//! Intrinsic Delaunay triangulation (Bobenko & Springborn 2007) for discrete Laplace-Beltrami assembly.
//!
//! Unfolds non-Delaunay interior edge-sharing triangle pairs isometrically into $\mathbb{R}^2$
//! and flips negative-cotangent interior diagonals before assembling mixed Voronoi areas and
//! non-negative CSR cotangent weights.

const MIN_DENOM: f64 = 1e-12;
const DELAUNAY_FLIP_TOL: f64 = -1e-5;

#[derive(Clone, Copy, Debug)]
struct IntrinsicFace {
    verts: [usize; 3],
    /// Intrinsic edge lengths opposite local corners `[0, 1, 2]`.
    len: [f64; 3],
    /// Twin half-edge `3 * face + corner`, or `usize::MAX` on boundary / non-manifold seams.
    twin: [usize; 3],
}

pub(super) struct AssembledIntrinsicMesh {
    pub(super) row_ptr: Vec<usize>,
    pub(super) col_idx: Vec<usize>,
    pub(super) weights: Vec<f64>,
    pub(super) areas: Vec<f64>,
    pub(super) inv_areas: Vec<f64>,
    pub(super) ext_row_ptr: Vec<usize>,
    pub(super) ext_col_idx: Vec<usize>,
    pub(super) ext_weights: Vec<f64>,
    pub(super) ext_inv_areas: Vec<f64>,
    pub(super) mean_edge_length: f64,
    pub(super) is_boundary: Vec<bool>,
    pub(super) has_boundary: bool,
    pub(super) has_interior: bool,
    pub(super) max_cfl_rate: f64,
}

#[verified_engine::verified]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// Evaluates $2 \cdot \text{Area}$ from intrinsic side lengths using Kahan's sorted Heron formula.
#[verified_engine::verified]
fn kahan_double_area(len: [f64; 3]) -> f64 {
    let mut s = len;
    if s[0] < s[1] {
        s.swap(0, 1);
    }
    if s[1] < s[2] {
        s.swap(1, 2);
    }
    if s[0] < s[1] {
        s.swap(0, 1);
    }
    let (x, y, z) = (s[0], s[1], s[2]);
    let gap = z - (x - y);
    if !gap.is_finite() || gap <= 0.0 {
        return 0.0;
    }
    let four_area_sq = (x + (y + z)) * gap * (z + (x - y)) * (x + (y - z));
    0.5 * four_area_sq.max(0.0).sqrt()
}

#[verified_engine::verified]
fn corner_cotangents(len: [f64; 3], double_area: f64) -> [f64; 3] {
    let l2 = [len[0] * len[0], len[1] * len[1], len[2] * len[2]];
    let denom = (2.0 * double_area).max(MIN_DENOM);
    [
        (l2[1] + l2[2] - l2[0]) / denom,
        (l2[2] + l2[0] - l2[1]) / denom,
        (l2[0] + l2[1] - l2[2]) / denom,
    ]
}

#[verified_engine::verified]
fn corner_cotangent(face: &IntrinsicFace, corner: usize) -> Option<(f64, f64)> {
    let da = kahan_double_area(face.len);
    if da < MIN_DENOM {
        return None;
    }
    let cots = corner_cotangents(face.len, da);
    Some((cots[corner], da))
}

fn build_initial_faces(
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> (Vec<IntrinsicFace>, Vec<bool>, bool) {
    let n = positions.len();
    let mut faces = Vec::with_capacity(triangles.len());
    let mut has_incident = vec![false; n];
    for &[i0, i1, i2] in triangles {
        if i0 >= n || i1 >= n || i2 >= n || i0 == i1 || i1 == i2 || i2 == i0 {
            continue;
        }
        let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
        let len = [dist3(p1, p2), dist3(p2, p0), dist3(p0, p1)];
        if !len.iter().all(|l| l.is_finite()) || kahan_double_area(len) < MIN_DENOM {
            continue;
        }
        has_incident[i0] = true;
        has_incident[i1] = true;
        has_incident[i2] = true;
        faces.push(IntrinsicFace {
            verts: [i0, i1, i2],
            len,
            twin: [usize::MAX; 3],
        });
    }
    let is_boundary = link_twins_and_mark_boundary(n, &mut faces);
    let has_interior = (0..n).any(|v| has_incident[v] && !is_boundary[v]);
    (faces, is_boundary, has_interior)
}

fn link_twins_and_mark_boundary(num_vertices: usize, faces: &mut [IntrinsicFace]) -> Vec<bool> {
    let mut directed = Vec::with_capacity(faces.len() * 3);
    for (f_idx, face) in faces.iter().enumerate() {
        for c in 0..3 {
            let org = face.verts[(c + 1) % 3];
            let dst = face.verts[(c + 2) % 3];
            let (lo, hi) = if org < dst { (org, dst) } else { (dst, org) };
            directed.push((lo, hi, org, dst, 3 * f_idx + c));
        }
    }
    directed.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut is_boundary = vec![false; num_vertices];
    let mut idx = 0;
    while idx < directed.len() {
        let (lo, hi) = (directed[idx].0, directed[idx].1);
        let mut end = idx + 1;
        while end < directed.len() && directed[end].0 == lo && directed[end].1 == hi {
            end += 1;
        }
        if end - idx == 2 && directed[idx].2 == directed[idx + 1].3 {
            let (he_a, he_b) = (directed[idx].4, directed[idx + 1].4);
            faces[he_a / 3].twin[he_a % 3] = he_b;
            faces[he_b / 3].twin[he_b % 3] = he_a;
        } else if end - idx == 1 {
            is_boundary[lo] = true;
            is_boundary[hi] = true;
        }
        idx = end;
    }
    is_boundary
}

#[verified_engine::verified]
fn unfolded_quad_faces(
    e: f64,
    da0: f64,
    da1: f64,
    adj0: (f64, f64),
    adj1: (f64, f64),
) -> Option<([f64; 3], [f64; 3])> {
    if e <= MIN_DENOM {
        return None;
    }
    let (a_v, a_u) = adj0;
    let (b_u, b_v) = adj1;
    let x_p = (a_u * a_u + e * e - a_v * a_v) / (2.0 * e);
    let y_p = da0 / e;
    let x_q = (b_u * b_u + e * e - b_v * b_v) / (2.0 * e);
    let h_q = da1 / e;
    let y_sum = y_p + h_q;
    let x_cross_num = h_q * x_p + y_p * x_q;
    if y_sum <= MIN_DENOM
        || x_cross_num <= MIN_DENOM * y_sum
        || x_cross_num >= (e - MIN_DENOM) * y_sum
    {
        return None;
    }
    let l_pq = (x_p - x_q).hypot(y_sum);
    let (len_new0, len_new1) = ([l_pq, a_u, b_u], [l_pq, b_v, a_v]);
    if !l_pq.is_finite()
        || kahan_double_area(len_new0) < MIN_DENOM
        || kahan_double_area(len_new1) < MIN_DENOM
    {
        return None;
    }
    Some((len_new0, len_new1))
}

fn try_flip_half_edge(faces: &mut [IntrinsicFace], he0: usize) -> Option<[usize; 4]> {
    let (f0, c0) = (he0 / 3, he0 % 3);
    let he1 = faces[f0].twin[c0];
    if he1 == usize::MAX {
        return None;
    }
    let (f1, c1) = (he1 / 3, he1 % 3);
    if f0 == f1 {
        return None;
    }
    let (p, u, v) = (
        faces[f0].verts[c0],
        faces[f0].verts[(c0 + 1) % 3],
        faces[f0].verts[(c0 + 2) % 3],
    );
    let q = faces[f1].verts[c1];
    if p == q {
        return None;
    }
    let ((cot_p, da0), (cot_q, da1)) = (
        corner_cotangent(&faces[f0], c0)?,
        corner_cotangent(&faces[f1], c1)?,
    );
    if cot_p + cot_q >= DELAUNAY_FLIP_TOL {
        return None;
    }
    let (len_new0, len_new1) = unfolded_quad_faces(
        faces[f0].len[c0],
        da0,
        da1,
        (faces[f0].len[(c0 + 1) % 3], faces[f0].len[(c0 + 2) % 3]),
        (faces[f1].len[(c1 + 1) % 3], faces[f1].len[(c1 + 2) % 3]),
    )?;
    let (t_vp, t_pu) = (faces[f0].twin[(c0 + 1) % 3], faces[f0].twin[(c0 + 2) % 3]);
    let (t_uq, t_qv) = (faces[f1].twin[(c1 + 1) % 3], faces[f1].twin[(c1 + 2) % 3]);
    faces[f0] = IntrinsicFace {
        verts: [u, q, p],
        len: len_new0,
        twin: [3 * f1, t_pu, t_uq],
    };
    faces[f1] = IntrinsicFace {
        verts: [v, p, q],
        len: len_new1,
        twin: [3 * f0, t_qv, t_vp],
    };
    for (ext, target) in [
        (t_pu, 3 * f0 + 1),
        (t_uq, 3 * f0 + 2),
        (t_qv, 3 * f1 + 1),
        (t_vp, 3 * f1 + 2),
    ] {
        if ext != usize::MAX {
            faces[ext / 3].twin[ext % 3] = target;
        }
    }
    Some([3 * f0 + 1, 3 * f0 + 2, 3 * f1 + 1, 3 * f1 + 2])
}

fn flip_to_intrinsic_delaunay(faces: &mut [IntrinsicFace]) {
    let total_he = faces.len() * 3;
    let mut stack: Vec<usize> = (0..total_he)
        .filter(|&he| {
            let t = faces[he / 3].twin[he % 3];
            t != usize::MAX && he < t
        })
        .collect();
    let max_flips = (faces.len() * 6).max(64);
    let mut flips = 0;
    while let Some(he) = stack.pop() {
        if flips >= max_flips {
            break;
        }
        if let Some(adj) = try_flip_half_edge(faces, he) {
            flips += 1;
            stack.extend_from_slice(&adj);
        }
    }
}

#[verified_engine::verified]
fn accumulate_mixed_voronoi_area(
    areas: &mut [f64],
    tri: [usize; 3],
    len: [f64; 3],
    cot: [f64; 3],
    tri_area: f64,
) {
    let [i0, i1, i2] = tri;
    let l_sq = [len[0] * len[0], len[1] * len[1], len[2] * len[2]];
    if cot[0] < 0.0 {
        areas[i0] += 0.5 * tri_area;
        areas[i1] += 0.25 * tri_area;
        areas[i2] += 0.25 * tri_area;
    } else if cot[1] < 0.0 {
        areas[i1] += 0.5 * tri_area;
        areas[i0] += 0.25 * tri_area;
        areas[i2] += 0.25 * tri_area;
    } else if cot[2] < 0.0 {
        areas[i2] += 0.5 * tri_area;
        areas[i0] += 0.25 * tri_area;
        areas[i1] += 0.25 * tri_area;
    } else {
        areas[i0] += 0.125 * (l_sq[1] * cot[1] + l_sq[2] * cot[2]);
        areas[i1] += 0.125 * (l_sq[2] * cot[2] + l_sq[0] * cot[0]);
        areas[i2] += 0.125 * (l_sq[0] * cot[0] + l_sq[1] * cot[1]);
    }
}

fn coalesce_csr_entries(
    num_vertices: usize,
    mut half_edges: Vec<(usize, usize, f64, f64)>,
    clamp_non_negative: bool,
) -> (Vec<usize>, Vec<usize>, Vec<f64>, f64) {
    half_edges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut row_ptr = vec![0_usize; num_vertices + 1];
    let mut col_idx = Vec::with_capacity(half_edges.len() / 2);
    let mut weights = Vec::with_capacity(half_edges.len() / 2);
    let mut edge_len_sum = 0.0;
    let mut edge_count = 0_usize;

    for (r, c, w, len) in half_edges {
        if r == c || r >= num_vertices || c >= num_vertices {
            continue;
        }
        if let Some(&last_c) = col_idx.last()
            && weights.len() > row_ptr[r]
            && last_c == c
        {
            if let Some(last_w) = weights.last_mut() {
                *last_w += w;
            }
        } else {
            col_idx.push(c);
            weights.push(w);
            row_ptr[r + 1] += 1;
            if r < c {
                edge_len_sum += len;
                edge_count += 1;
            }
        }
    }
    for w in &mut weights {
        *w = if !w.is_finite() {
            0.0
        } else if clamp_non_negative {
            (*w).max(0.0)
        } else {
            *w
        };
    }
    for r in 0..num_vertices {
        row_ptr[r + 1] += row_ptr[r];
    }
    let mean_len = if edge_count > 0 {
        (edge_len_sum / edge_count as f64).max(1e-6)
    } else {
        1.0
    };
    (row_ptr, col_idx, weights, mean_len)
}

struct FaceCsrStencil {
    row_ptr: Vec<usize>,
    col_idx: Vec<usize>,
    weights: Vec<f64>,
    areas: Vec<f64>,
    inv_areas: Vec<f64>,
    mean_edge_length: f64,
}

fn assemble_face_stencil(
    num_vertices: usize,
    faces: &[IntrinsicFace],
    clamp_non_negative: bool,
) -> FaceCsrStencil {
    let mut areas = vec![0.0_f64; num_vertices];
    let mut half_edges = Vec::with_capacity(faces.len() * 6);
    for face in faces {
        let da = kahan_double_area(face.len);
        if da < MIN_DENOM {
            continue;
        }
        let cots = corner_cotangents(face.len, da);
        accumulate_mixed_voronoi_area(&mut areas, face.verts, face.len, cots, 0.5 * da);
        let [i0, i1, i2] = face.verts;
        let [l0, l1, l2] = face.len;
        let (w12, w20, w01) = (0.5 * cots[0], 0.5 * cots[1], 0.5 * cots[2]);
        half_edges.extend([
            (i1, i2, w12, l0),
            (i2, i1, w12, l0),
            (i2, i0, w20, l1),
            (i0, i2, w20, l1),
            (i0, i1, w01, l2),
            (i1, i0, w01, l2),
        ]);
    }
    let (row_ptr, col_idx, weights, mean_edge_length) =
        coalesce_csr_entries(num_vertices, half_edges, clamp_non_negative);
    let mut inv_areas = vec![0.0_f64; num_vertices];
    for (area, inv) in areas.iter_mut().zip(inv_areas.iter_mut()) {
        let clamped = if area.is_finite() {
            (*area).max(MIN_DENOM)
        } else {
            MIN_DENOM
        };
        *area = clamped;
        *inv = 1.0 / clamped;
    }
    FaceCsrStencil {
        row_ptr,
        col_idx,
        weights,
        areas,
        inv_areas,
        mean_edge_length,
    }
}

pub(super) fn assemble_intrinsic_delaunay(
    positions: &[[f64; 3]],
    triangles: &[[usize; 3]],
) -> AssembledIntrinsicMesh {
    let n = positions.len();
    let (mut faces, is_boundary, has_interior) = build_initial_faces(positions, triangles);
    let extrinsic = assemble_face_stencil(n, &faces, false);
    flip_to_intrinsic_delaunay(&mut faces);
    let intrinsic = assemble_face_stencil(n, &faces, true);

    let mut max_cfl_rate = 0.0_f64;
    for v in 0..n {
        let row_sum: f64 = intrinsic.weights[intrinsic.row_ptr[v]..intrinsic.row_ptr[v + 1]]
            .iter()
            .sum();
        max_cfl_rate = max_cfl_rate.max(row_sum * intrinsic.inv_areas[v]);
    }
    let has_boundary = is_boundary.iter().any(|&b| b);

    AssembledIntrinsicMesh {
        row_ptr: intrinsic.row_ptr,
        col_idx: intrinsic.col_idx,
        weights: intrinsic.weights,
        areas: intrinsic.areas,
        inv_areas: intrinsic.inv_areas,
        ext_row_ptr: extrinsic.row_ptr,
        ext_col_idx: extrinsic.col_idx,
        ext_weights: extrinsic.weights,
        ext_inv_areas: extrinsic.inv_areas,
        mean_edge_length: intrinsic.mean_edge_length,
        is_boundary,
        has_boundary,
        has_interior,
        max_cfl_rate,
    }
}
