//! Exact zero-allocation $\mathbb{Z}_2$ persistence interval pairing for [`TdaFiltrationWorkspace`].

use super::persistence::PersistenceInterval;
use super::workspace::TdaFiltrationWorkspace;
use crate::error::TdaError;

impl TdaFiltrationWorkspace {
    #[verified_engine::verified]
    pub(super) fn collect_persistence_for_sorted_radii(
        &mut self,
        n: usize,
        sorted_radii: &[f64],
        out: &mut Vec<PersistenceInterval>,
    ) -> Result<(), TdaError> {
        let final_radius = sorted_radii[sorted_radii.len() - 1];
        let _ = self.evaluate_radius(n, final_radius)?;
        let r = self.regions;
        let edges_len = self.edges_len;
        let uf_components = self.uf_components;
        let mut cur = self.arena.raw_cursor();
        let sorted_edges = &cur.region_mut(r.sorted_edges)[..edges_len];
        let pivot_for_row = &cur.region_mut(r.pivot_for_row)[..edges_len];
        let tree_edge_words = cur.region_mut(r.tree_edge_words);
        let row_death_diam = &cur.region_mut(r.row_death_diam)[..edges_len];
        emit_mapped_intervals(
            sorted_edges,
            tree_edge_words,
            pivot_for_row,
            row_death_diam,
            uf_components,
            sorted_radii,
            out,
        )
    }

    #[verified_engine::verified]
    pub(super) fn collect_persistence_for_scratch_radii(
        &mut self,
        n: usize,
        len: usize,
        out: &mut Vec<PersistenceInterval>,
    ) -> Result<(), TdaError> {
        let final_radius = self.arena.region_slice(self.regions.radii_scratch)[len - 1];
        let _ = self.evaluate_radius(n, final_radius)?;
        let r = self.regions;
        let edges_len = self.edges_len;
        let uf_components = self.uf_components;
        let mut cur = self.arena.raw_cursor();
        let sorted_edges = &cur.region_mut(r.sorted_edges)[..edges_len];
        let pivot_for_row = &cur.region_mut(r.pivot_for_row)[..edges_len];
        let tree_edge_words = cur.region_mut(r.tree_edge_words);
        let row_death_diam = &cur.region_mut(r.row_death_diam)[..edges_len];
        let sorted_radii = &cur.region_mut(r.radii_scratch)[..len];
        emit_mapped_intervals(
            sorted_edges,
            tree_edge_words,
            pivot_for_row,
            row_death_diam,
            uf_components,
            sorted_radii,
            out,
        )
    }
}

#[verified_engine::verified]
fn emit_mapped_intervals(
    sorted_edges: &[[u64; 2]],
    tree_edge_words: &[u64],
    pivot_for_row: &[usize],
    row_death_diam: &[f64],
    uf_components: usize,
    sorted_radii: &[f64],
    out: &mut Vec<PersistenceInterval>,
) -> Result<(), TdaError> {
    let first_r = sorted_radii[0];
    let final_r = sorted_radii[sorted_radii.len() - 1];

    for (e, &[diam_bits, _]) in sorted_edges.iter().enumerate() {
        let is_tree = (tree_edge_words[e >> 6] & (1_u64 << (e & 63))) != 0;
        if is_tree {
            let death = f64::from_bits(diam_bits);
            let death_idx = sorted_radii.partition_point(|&r| r < death);
            let mapped_death = sorted_radii.get(death_idx).copied().unwrap_or(final_r);
            if first_r < mapped_death {
                out.push(PersistenceInterval::new(first_r, mapped_death, 0)?);
            }
        }
    }
    if first_r < final_r {
        for _ in 0..uf_components {
            out.push(PersistenceInterval::new(first_r, final_r, 0)?);
        }
    }

    for (e, &[diam_bits, _]) in sorted_edges.iter().enumerate() {
        let is_tree = (tree_edge_words[e >> 6] & (1_u64 << (e & 63))) != 0;
        if is_tree {
            continue;
        }
        let birth = f64::from_bits(diam_bits);
        let birth_idx = sorted_radii.partition_point(|&r| r < birth);
        if birth_idx >= sorted_radii.len() {
            continue;
        }
        let mapped_birth = sorted_radii[birth_idx];
        let mapped_death = if pivot_for_row[e] == usize::MAX {
            final_r
        } else {
            let death = row_death_diam[e];
            let death_idx = sorted_radii.partition_point(|&r| r < death);
            sorted_radii.get(death_idx).copied().unwrap_or(final_r)
        };
        if mapped_birth < mapped_death {
            out.push(PersistenceInterval::new(mapped_birth, mapped_death, 1)?);
        }
    }
    Ok(())
}

// [cite:clinical_trials_statistics]
