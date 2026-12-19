// [cite:engine_graph]
//! Internal Demoucron-Malgrange-Pertuiset (DMP) face-embedding kernel for biconnected simple graphs.

use crate::csr::NO_VERTEX;
use crate::error::GraphError;
use math_memory::{ArenaLayout, ByteCursor};
use math_scalars::csr::csr_prefix_sum_and_cursors;

pub(crate) fn dmp_workspace_bytes(max_n: usize, max_m: usize) -> usize {
    let max_half = max_m.saturating_mul(2);
    let max_faces = max_m.saturating_add(2);
    let max_pool = max_half.saturating_add(4);
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(max_n + 1).is_ok()
        && layout.reserve::<usize>(max_n).is_ok()
        && layout.reserve::<usize>(max_half).is_ok()
        && layout.reserve::<usize>(max_half).is_ok()
        && layout.reserve::<u8>(max_n).is_ok()
        && layout.reserve::<u8>(max_m).is_ok()
        && layout.reserve::<usize>(max_faces).is_ok()
        && layout.reserve::<usize>(max_pool).is_ok()
        && layout.reserve::<usize>(max_pool).is_ok()
        && layout.reserve::<usize>(max_n).is_ok()
        && layout.reserve::<usize>(max_n).is_ok()
        && layout.reserve::<usize>(max_n).is_ok()
        && layout.reserve::<usize>(max_n).is_ok()
        && layout.reserve::<usize>(max_n).is_ok()
        && layout.reserve::<usize>(max_n).is_ok()
        && layout.reserve::<usize>(max_n).is_ok()
        && layout.reserve::<usize>(max_n).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

pub(crate) struct DmpScratch<'a> {
    b_ptr: &'a mut [usize],
    b_cur: &'a mut [usize],
    b_col: &'a mut [usize],
    b_eid: &'a mut [usize],
    v_in_h: &'a mut [u8],
    e_in_h: &'a mut [u8],
    face_head: &'a mut [usize],
    node_vert: &'a mut [usize],
    node_next: &'a mut [usize],
    face_stamp: &'a mut [usize],
    comp_vis: &'a mut [usize],
    att_stamp: &'a mut [usize],
    att_list: &'a mut [usize],
    queue: &'a mut [usize],
    parent_v: &'a mut [usize],
    parent_e: &'a mut [usize],
    path_v: &'a mut [usize],
}

impl<'a> DmpScratch<'a> {
    pub(crate) fn carve(
        cur: &mut ByteCursor<'a>,
        max_n: usize,
        max_m: usize,
    ) -> Result<Self, GraphError> {
        let max_half = max_m * 2;
        let max_faces = max_m + 2;
        let max_pool = max_half + 4;
        Ok(Self {
            b_ptr: cur.alloc_slice::<usize>(max_n + 1)?,
            b_cur: cur.alloc_slice::<usize>(max_n)?,
            b_col: cur.alloc_slice::<usize>(max_half)?,
            b_eid: cur.alloc_slice::<usize>(max_half)?,
            v_in_h: cur.alloc_slice::<u8>(max_n)?,
            e_in_h: cur.alloc_slice::<u8>(max_m)?,
            face_head: cur.alloc_slice::<usize>(max_faces)?,
            node_vert: cur.alloc_slice::<usize>(max_pool)?,
            node_next: cur.alloc_slice::<usize>(max_pool)?,
            face_stamp: cur.alloc_slice::<usize>(max_n)?,
            comp_vis: cur.alloc_slice::<usize>(max_n)?,
            att_stamp: cur.alloc_slice::<usize>(max_n)?,
            att_list: cur.alloc_slice::<usize>(max_n)?,
            queue: cur.alloc_slice::<usize>(max_n)?,
            parent_v: cur.alloc_slice::<usize>(max_n)?,
            parent_e: cur.alloc_slice::<usize>(max_n)?,
            path_v: cur.alloc_slice::<usize>(max_n)?,
        })
    }

    fn build_block_csr(&mut self, nb: usize, bu: &[usize], bv: &[usize]) {
        self.b_ptr[..=nb].fill(0);
        for (&u, &v) in bu.iter().zip(bv.iter()) {
            self.b_ptr[u + 1] += 1;
            self.b_ptr[v + 1] += 1;
        }
        csr_prefix_sum_and_cursors(&mut self.b_ptr[..=nb], &mut self.b_cur[..nb]);
        for (eid, (&u, &v)) in bu.iter().zip(bv.iter()).enumerate() {
            let pu = self.b_cur[u];
            self.b_col[pu] = v;
            self.b_eid[pu] = eid;
            self.b_cur[u] = pu + 1;

            let pv = self.b_cur[v];
            self.b_col[pv] = u;
            self.b_eid[pv] = eid;
            self.b_cur[v] = pv + 1;
        }
    }

    fn find_initial_cycle(&mut self, nb: usize) -> usize {
        self.parent_v[..nb].fill(NO_VERTEX);
        self.parent_e[..nb].fill(NO_VERTEX);
        self.comp_vis[..nb].fill(0);
        self.comp_vis[0] = 1;
        self.queue[0] = 0;
        let mut sp = 1usize;

        let mut cyc_u = NO_VERTEX;
        let mut cyc_v = NO_VERTEX;
        let mut back_eid = NO_VERTEX;
        while sp > 0 && back_eid == NO_VERTEX {
            let u = self.queue[sp - 1];
            let mut pushed = false;
            for idx in self.b_ptr[u]..self.b_ptr[u + 1] {
                let v = self.b_col[idx];
                let eid = self.b_eid[idx];
                if eid == self.parent_e[u] {
                    continue;
                }
                if self.comp_vis[v] == 0 {
                    self.comp_vis[v] = 1;
                    self.parent_v[v] = u;
                    self.parent_e[v] = eid;
                    self.queue[sp] = v;
                    sp += 1;
                    pushed = true;
                    break;
                } else if self.comp_vis[v] == 1 {
                    cyc_u = u;
                    cyc_v = v;
                    back_eid = eid;
                    break;
                }
            }
            if !pushed && back_eid == NO_VERTEX {
                self.comp_vis[u] = 2;
                sp -= 1;
            }
        }
        let mut len = 0usize;
        let mut cur = cyc_u;
        self.e_in_h[back_eid] = 1;
        loop {
            self.path_v[len] = cur;
            self.v_in_h[cur] = 1;
            len += 1;
            if cur == cyc_v {
                break;
            }
            self.e_in_h[self.parent_e[cur]] = 1;
            cur = self.parent_v[cur];
        }
        len
    }

    fn init_two_faces(&mut self, cyc_len: usize) -> (usize, usize) {
        for i in 0..cyc_len {
            self.node_vert[i] = self.path_v[i];
            self.node_next[i] = (i + 1) % cyc_len;
        }
        for i in 0..cyc_len {
            let rev = cyc_len - 1 - i;
            self.node_vert[cyc_len + i] = self.path_v[rev];
            self.node_next[cyc_len + i] = cyc_len + ((i + 1) % cyc_len);
        }
        self.face_head[0] = 0;
        self.face_head[1] = cyc_len;
        (2, 2 * cyc_len)
    }

    fn count_admissible_faces(
        &mut self,
        num_faces: usize,
        att_len: usize,
        stamp_id: &mut usize,
    ) -> (usize, usize) {
        let mut count = 0usize;
        let mut first_face = NO_VERTEX;
        for f in 0..num_faces {
            *stamp_id += 1;
            let sid = *stamp_id;
            let head = self.face_head[f];
            let mut cur = head;
            loop {
                self.face_stamp[self.node_vert[cur]] = sid;
                cur = self.node_next[cur];
                if cur == head {
                    break;
                }
            }
            let mut ok = true;
            for i in 0..att_len {
                if self.face_stamp[self.att_list[i]] != sid {
                    ok = false;
                    break;
                }
            }
            if ok {
                if first_face == NO_VERTEX {
                    first_face = f;
                }
                count += 1;
            }
        }
        (count, first_face)
    }

    fn collect_type2_attachments(
        &mut self,
        start_w: usize,
        step_id: usize,
        frag_id: usize,
    ) -> (usize, usize) {
        self.comp_vis[start_w] = step_id;
        self.queue[0] = start_w;
        let mut qh = 0usize;
        let mut qt = 1usize;
        let mut att_len = 0usize;
        let mut border_w = start_w;
        while qh < qt {
            let u = self.queue[qh];
            qh += 1;
            for idx in self.b_ptr[u]..self.b_ptr[u + 1] {
                let v = self.b_col[idx];
                if self.v_in_h[v] == 1 {
                    border_w = u;
                    if self.att_stamp[v] != frag_id {
                        self.att_stamp[v] = frag_id;
                        self.att_list[att_len] = v;
                        att_len += 1;
                    }
                } else if self.comp_vis[v] != step_id {
                    self.comp_vis[v] = step_id;
                    self.queue[qt] = v;
                    qt += 1;
                }
            }
        }
        (att_len, border_w)
    }

    fn extract_type2_path(&mut self, seed_w: usize, step_id: usize) -> usize {
        let mut a = NO_VERTEX;
        let mut first_eid = NO_VERTEX;
        for idx in self.b_ptr[seed_w]..self.b_ptr[seed_w + 1] {
            if self.v_in_h[self.b_col[idx]] == 1 {
                a = self.b_col[idx];
                first_eid = self.b_eid[idx];
                break;
            }
        }
        let search_tag = step_id + 1;
        self.comp_vis[seed_w] = search_tag;
        self.parent_v[seed_w] = a;
        self.parent_e[seed_w] = first_eid;
        self.queue[0] = seed_w;
        let mut qh = 0usize;
        let mut qt = 1usize;
        let mut b = NO_VERTEX;
        let mut last_u = NO_VERTEX;
        let mut last_eid = NO_VERTEX;
        while qh < qt && b == NO_VERTEX {
            let u = self.queue[qh];
            qh += 1;
            for idx in self.b_ptr[u]..self.b_ptr[u + 1] {
                let v = self.b_col[idx];
                let eid = self.b_eid[idx];
                if self.v_in_h[v] == 1 {
                    if v != a {
                        b = v;
                        last_u = u;
                        last_eid = eid;
                        break;
                    }
                } else if self.comp_vis[v] != search_tag {
                    self.comp_vis[v] = search_tag;
                    self.parent_v[v] = u;
                    self.parent_e[v] = eid;
                    self.queue[qt] = v;
                    qt += 1;
                }
            }
        }
        let mut len = 0usize;
        self.path_v[len] = b;
        len += 1;
        self.e_in_h[last_eid] = 1;
        let mut cur = last_u;
        while cur != a {
            self.path_v[len] = cur;
            self.v_in_h[cur] = 1;
            len += 1;
            self.e_in_h[self.parent_e[cur]] = 1;
            cur = self.parent_v[cur];
        }
        self.path_v[len] = a;
        len += 1;
        len
    }

    fn embed_path_into_face(
        &mut self,
        face_idx: usize,
        path_len: usize,
        num_faces: &mut usize,
        pool_len: &mut usize,
    ) {
        let a = self.path_v[0];
        let b = self.path_v[path_len - 1];
        let head = self.face_head[face_idx];
        let mut cur = head;
        let mut na = NO_VERTEX;
        let mut nb_node = NO_VERTEX;
        let mut prev_na = NO_VERTEX;
        loop {
            let nxt = self.node_next[cur];
            if self.node_vert[nxt] == a {
                prev_na = cur;
                na = nxt;
            }
            if self.node_vert[cur] == b {
                nb_node = cur;
            }
            cur = nxt;
            if cur == head {
                break;
            }
        }

        let na_dup = *pool_len;
        self.node_vert[na_dup] = a;
        let nb_dup = *pool_len + 1;
        self.node_vert[nb_dup] = b;
        *pool_len += 2;

        let next_nb = self.node_next[nb_node];
        if next_nb == na {
            self.node_next[nb_dup] = na_dup;
        } else {
            self.node_next[nb_dup] = next_nb;
            self.node_next[prev_na] = na_dup;
        }

        let mut tail_f1 = nb_node;
        let mut tail_f2 = na_dup;
        for i in 1..(path_len - 1) {
            let v_fwd = self.path_v[i];
            let v_rev = self.path_v[path_len - 1 - i];
            let n1 = *pool_len;
            self.node_vert[n1] = v_rev;
            self.node_next[tail_f1] = n1;
            tail_f1 = n1;

            let n2 = *pool_len + 1;
            self.node_vert[n2] = v_fwd;
            self.node_next[tail_f2] = n2;
            tail_f2 = n2;
            *pool_len += 2;
        }
        self.node_next[tail_f1] = na;
        self.node_next[tail_f2] = nb_dup;

        self.face_head[face_idx] = na;
        self.face_head[*num_faces] = nb_dup;
        *num_faces += 1;
    }
}

struct ChosenFragment {
    face: usize,
    is_chord: bool,
    id: usize,
}

struct BlockEdges<'a> {
    nb: usize,
    mb: usize,
    bu: &'a [usize],
    bv: &'a [usize],
}

struct DmpCounters {
    num_faces: usize,
    step_id: usize,
    stamp_id: usize,
    frag_id: usize,
}

fn pick_next_fragment(
    blk: &BlockEdges<'_>,
    ctr: &mut DmpCounters,
    s: &mut DmpScratch<'_>,
) -> Option<ChosenFragment> {
    let mut best_cnt = usize::MAX;
    let mut best = ChosenFragment {
        face: NO_VERTEX,
        is_chord: false,
        id: NO_VERTEX,
    };
    for eid in 0..blk.mb {
        if s.e_in_h[eid] == 1 {
            continue;
        }
        let (u, v) = (blk.bu[eid], blk.bv[eid]);
        if s.v_in_h[u] == 1 && s.v_in_h[v] == 1 {
            s.att_list[0] = u;
            s.att_list[1] = v;
            let (cnt, f) = s.count_admissible_faces(ctr.num_faces, 2, &mut ctr.stamp_id);
            if cnt == 0 {
                return None;
            }
            if cnt < best_cnt {
                best_cnt = cnt;
                best = ChosenFragment {
                    face: f,
                    is_chord: true,
                    id: eid,
                };
                if cnt == 1 {
                    return Some(best);
                }
            }
        }
    }
    for w in 0..blk.nb {
        if s.v_in_h[w] == 1 || s.comp_vis[w] == ctr.step_id {
            continue;
        }
        ctr.frag_id += 1;
        let (att_len, border_w) = s.collect_type2_attachments(w, ctr.step_id, ctr.frag_id);
        let (cnt, f) = s.count_admissible_faces(ctr.num_faces, att_len, &mut ctr.stamp_id);
        if cnt == 0 {
            return None;
        }
        if cnt < best_cnt {
            best_cnt = cnt;
            best = ChosenFragment {
                face: f,
                is_chord: false,
                id: border_w,
            };
            if cnt == 1 {
                return Some(best);
            }
        }
    }
    Some(best)
}

pub(crate) fn dmp_biconnected_is_planar(
    nb: usize,
    mb: usize,
    bu: &[usize],
    bv: &[usize],
    s: &mut DmpScratch<'_>,
) -> Result<bool, GraphError> {
    s.v_in_h[..nb].fill(0);
    s.e_in_h[..mb].fill(0);
    s.face_stamp[..nb].fill(0);
    s.comp_vis[..nb].fill(0);
    s.att_stamp[..nb].fill(0);
    s.build_block_csr(nb, bu, bv);

    let blk = BlockEdges { nb, mb, bu, bv };
    let cyc_len = s.find_initial_cycle(nb);
    let (num_faces, mut pool_len) = s.init_two_faces(cyc_len);
    let mut embedded_edges = cyc_len;
    let mut ctr = DmpCounters {
        num_faces,
        step_id: 10,
        stamp_id: 0,
        frag_id: 0,
    };

    while embedded_edges < mb {
        ctr.step_id += 4;
        let Some(chosen) = pick_next_fragment(&blk, &mut ctr, s) else {
            return Ok(false);
        };
        let path_len = if chosen.is_chord {
            s.e_in_h[chosen.id] = 1;
            s.path_v[0] = bu[chosen.id];
            s.path_v[1] = bv[chosen.id];
            2
        } else {
            s.extract_type2_path(chosen.id, ctr.step_id)
        };
        s.embed_path_into_face(chosen.face, path_len, &mut ctr.num_faces, &mut pool_len);
        embedded_edges += path_len - 1;
    }
    Ok(true)
}
