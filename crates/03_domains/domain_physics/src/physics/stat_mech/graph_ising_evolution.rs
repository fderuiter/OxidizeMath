//! Metropolis-Hastings and pairwise Fermi evolutionary game kernels for [`super::GraphSpinSystem`].

use super::{GraphSpinSystem, KB};
use math_rng::{sample_bounded_usize, sample_closed_open};
use pure_math::pure_math::analysis::evolutionary::MatrixPayoff;

impl GraphSpinSystem {
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub(super) fn build_cached_fields(
        n_nodes: usize,
        spins: &[i8],
        row_ptr: &[usize],
        col_idx: &[usize],
        weights: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut local_fields = vec![0.0_f64; n_nodes];
        let mut coop_weight_sum = vec![0.0_f64; n_nodes];
        let mut pos_weight_sum = vec![0.0_f64; n_nodes];
        for i in 0..n_nodes {
            let start = row_ptr[i];
            let end = row_ptr[i + 1];
            let mut field = 0.0_f64;
            let mut coop_w = 0.0_f64;
            let mut pos_w = 0.0_f64;
            for k in start..end {
                let w = weights[k];
                let s_nbr = spins[col_idx[k]];
                field += w * f64::from(s_nbr);
                if w > 0.0 {
                    pos_w += w;
                    if s_nbr > 0 {
                        coop_w += w;
                    }
                }
            }
            local_fields[i] = field;
            coop_weight_sum[i] = coop_w;
            pos_weight_sum[i] = pos_w;
        }
        (local_fields, coop_weight_sum, pos_weight_sum)
    }

    #[verified_engine::verified]
    pub(super) fn check_csr_symmetric(
        n_nodes: usize,
        row_ptr: &[usize],
        col_idx: &[usize],
        weights: &[f64],
    ) -> bool {
        for i in 0..n_nodes {
            let start = row_ptr[i];
            let end = row_ptr[i + 1];
            for k in start..end {
                let j = col_idx[k];
                let w_ij = weights[k];
                let j_start = row_ptr[j];
                let j_end = row_ptr[j + 1];
                let mut found = false;
                for m in j_start..j_end {
                    if col_idx[m] == i && weights[m].to_bits() == w_ij.to_bits() {
                        found = true;
                        break;
                    }
                }
                if !found {
                    return false;
                }
            }
        }
        true
    }

    #[verified_engine::verified]
    pub(super) fn recompute_cached_fields(&mut self) {
        for i in 0..self.n_nodes {
            let start = self.graph.row_ptr[i];
            let end = self.graph.row_ptr[i + 1];
            let mut field = 0.0_f64;
            let mut coop_w = 0.0_f64;
            let mut pos_w = 0.0_f64;
            for k in start..end {
                let w = self.graph.values[k];
                let s_nbr = self.spins[self.graph.col_ind[k]];
                field += w * f64::from(s_nbr);
                if w > 0.0 {
                    pos_w += w;
                    if s_nbr > 0 {
                        coop_w += w;
                    }
                }
            }
            self.local_fields[i] = field;
            self.coop_weight_sum[i] = coop_w;
            self.pos_weight_sum[i] = pos_w;
        }
    }

    #[inline]
    #[verified_engine::verified]
    pub(super) fn scatter_spin_flip(&mut self, node: usize, old_spin: i8) {
        let delta_s = if old_spin > 0 { -2.0_f64 } else { 2.0_f64 };
        let delta_coop = if old_spin > 0 { -1.0_f64 } else { 1.0_f64 };
        let start = self.graph.row_ptr[node];
        let end = self.graph.row_ptr[node + 1];
        for k in start..end {
            let nbr = self.graph.col_ind[k];
            let w = self.graph.values[k];
            self.local_fields[nbr] += delta_s * w;
            if w > 0.0 {
                self.coop_weight_sum[nbr] += delta_coop * w;
            }
        }
    }

    #[inline]
    #[verified_engine::verified]
    pub(super) fn weighted_neighbor_sum(&self, node: usize) -> f64 {
        let (cols, vals) = self.graph.row_entries(node);
        let mut acc = 0.0_f64;
        for (&nbr, &w) in cols.iter().zip(vals.iter()) {
            acc += w * f64::from(self.spins[nbr]);
        }
        acc
    }

    #[verified_engine::verified]
    pub(super) fn mean_game_payoff_inner(&self, payoff: &MatrixPayoff) -> f64 {
        let mat = payoff.payoff_matrix();
        if self.n_nodes == 0 || mat.nrows() != 2 || mat.ncols() != 2 {
            return 0.0;
        }
        let (r, s, t, p) = (mat[(0, 0)], mat[(0, 1)], mat[(1, 0)], mat[(1, 1)]);
        let mut total = 0.0_f64;
        for i in 0..self.n_nodes {
            total += self.node_game_payoff(i, r, s, t, p);
        }
        total / (self.n_nodes as f64)
    }

    #[inline]
    #[verified_engine::verified]
    fn node_game_payoff(&self, node: usize, r: f64, s: f64, t: f64, p: f64) -> f64 {
        let s_i = self.spins[node];
        if self.is_symmetric {
            let coop_w = self.coop_weight_sum[node];
            let def_w = (self.pos_weight_sum[node] - coop_w).max(0.0);
            return if s_i > 0 {
                r + coop_w * r + def_w * s
            } else {
                p + coop_w * t + def_w * p
            };
        }
        let (cols, vals) = self.graph.row_entries(node);
        let mut acc = if s_i > 0 { r } else { p };
        for (&nbr, &raw_w) in cols.iter().zip(vals.iter()) {
            let w = raw_w.max(0.0);
            let s_nbr = self.spins[nbr];
            let pair = match (s_i > 0, s_nbr > 0) {
                (true, true) => r,
                (true, false) => s,
                (false, true) => t,
                (false, false) => p,
            };
            acc += w * pair;
        }
        acc
    }

    #[verified_engine::verified]
    pub(super) fn evolve_inner(
        &mut self,
        steps: usize,
        temperature: f64,
        j_coupling: f64,
        h_field: f64,
    ) {
        if steps == 0
            || self.n_nodes == 0
            || !temperature.is_finite()
            || !j_coupling.is_finite()
            || !h_field.is_finite()
        {
            return;
        }
        let kbt = KB * temperature;
        let inv_kbt = if kbt > 0.0 && kbt.is_finite() {
            1.0 / kbt
        } else {
            0.0
        };
        let symmetric = self.is_symmetric;
        for _ in 0..steps {
            let idx = sample_bounded_usize(&mut self.rng, self.n_nodes);
            let s_i = self.spins[idx];
            let nbr_sum = if symmetric {
                self.local_fields[idx]
            } else {
                self.weighted_neighbor_sum(idx)
            };
            let delta_e = 2.0 * f64::from(s_i) * (j_coupling * nbr_sum + h_field);
            let accept = if delta_e <= 0.0 {
                true
            } else if inv_kbt > 0.0 {
                let exponent = (-inv_kbt * delta_e).clamp(-500.0, 0.0);
                sample_closed_open::<f64, _>(&mut self.rng) < exponent.exp()
            } else {
                false
            };
            if accept {
                self.spins[idx] = s_i.wrapping_neg();
                if symmetric {
                    self.scatter_spin_flip(idx, s_i);
                }
            }
        }
    }

    #[verified_engine::verified]
    pub(super) fn evolve_fermi_game_inner(
        &mut self,
        steps: usize,
        temperature: f64,
        payoff: &MatrixPayoff,
    ) {
        let mat = payoff.payoff_matrix();
        if steps == 0
            || self.n_nodes == 0
            || mat.nrows() != 2
            || mat.ncols() != 2
            || !temperature.is_finite()
        {
            return;
        }
        let (r, s, t, p) = (mat[(0, 0)], mat[(0, 1)], mat[(1, 0)], mat[(1, 1)]);
        if !r.is_finite() || !s.is_finite() || !t.is_finite() || !p.is_finite() {
            return;
        }
        let inv_temp = 1.0 / temperature.max(1e-3);
        let symmetric = self.is_symmetric;
        for _ in 0..steps {
            let i = sample_bounded_usize(&mut self.rng, self.n_nodes);
            let start = self.graph.row_ptr[i];
            let end = self.graph.row_ptr[i + 1];
            if start == end {
                continue;
            }
            let j = self.graph.col_ind[start + sample_bounded_usize(&mut self.rng, end - start)];
            let s_i = self.spins[i];
            let s_j = self.spins[j];
            if s_i != s_j {
                let pi_i = self.node_game_payoff(i, r, s, t, p);
                let pi_j = self.node_game_payoff(j, r, s, t, p);
                let arg = ((pi_i - pi_j) * inv_temp).clamp(-500.0, 500.0);
                let adopt_prob = 1.0 / (1.0 + arg.exp());
                if sample_closed_open::<f64, _>(&mut self.rng) < adopt_prob {
                    self.spins[i] = s_j;
                    if symmetric {
                        self.scatter_spin_flip(i, s_i);
                    }
                }
            }
        }
    }
}
