//! Metropolis-Hastings red-black stencil sweeps and Fermi evolutionary game kernels for [`super::SpinLattice`].

use super::{KB, SpinLattice};
use math_rng::RngCore;
use pure_math::pure_math::analysis::evolutionary::MatrixPayoff;

const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;

#[inline]
#[verified_engine::verified]
pub(super) fn prob_to_u64_threshold(prob: f64) -> u64 {
    if prob <= 0.0 || !prob.is_finite() {
        0
    } else if prob >= 1.0 {
        u64::MAX
    } else {
        (prob * TWO_POW_64) as u64
    }
}

#[cold]
#[verified_engine::verified]
fn build_metropolis_lut(
    degree: usize,
    temperature: f64,
    j_coupling: f64,
    h_field: f64,
) -> [[u64; 5]; 2] {
    let kbt = KB * temperature;
    let inv_kbt = if kbt > 0.0 && kbt.is_finite() {
        1.0 / kbt
    } else {
        0.0
    };
    let mut lut = [[0_u64; 5]; 2];
    for (s_idx, lut_row) in lut.iter_mut().enumerate() {
        let s_val = if s_idx == 0 { -1.0 } else { 1.0 };
        for (sum_idx, entry) in lut_row.iter_mut().enumerate().take(degree + 1) {
            let sum_val = (sum_idx as f64 * 2.0) - (degree as f64);
            let delta_e = 2.0 * s_val * (j_coupling * sum_val + h_field);
            *entry = if delta_e <= 0.0 {
                u64::MAX
            } else if inv_kbt > 0.0 {
                let prob = (-inv_kbt * delta_e).clamp(-500.0, 0.0).exp();
                prob_to_u64_threshold(prob)
            } else {
                0
            };
        }
    }
    lut
}

#[cold]
#[verified_engine::verified]
fn build_fermi_lut(r: f64, s: f64, t: f64, p: f64, inv_temp: f64) -> [[[u64; 5]; 5]; 2] {
    let mut lut = [[[0_u64; 5]; 5]; 2];
    let mut c_pay = [0.0_f64; 5];
    let mut d_pay = [0.0_f64; 5];
    for nc in 0..5 {
        let (nc_f, nd_f) = (nc as f64, (4 - nc) as f64);
        c_pay[nc] = (nc_f + 1.0) * r + nd_f * s;
        d_pay[nc] = nc_f * t + (nd_f + 1.0) * p;
    }
    for nc_i in 0..5 {
        for mc_j in 0..5 {
            let d_to_c = ((d_pay[nc_i] - c_pay[mc_j]) * inv_temp).clamp(-500.0, 500.0);
            let c_to_d = ((c_pay[nc_i] - d_pay[mc_j]) * inv_temp).clamp(-500.0, 500.0);
            lut[0][nc_i][mc_j] = prob_to_u64_threshold(1.0 / (1.0 + d_to_c.exp()));
            lut[1][nc_i][mc_j] = prob_to_u64_threshold(1.0 / (1.0 + c_to_d.exp()));
        }
    }
    lut
}

#[inline]
fn try_flip_site_4(
    spins: &mut [i8],
    rng: &mut oxidize_core::rng::OxidizeRng,
    lut: &[[u64; 5]; 2],
    idx: usize,
    nbrs: [usize; 4],
) {
    let s = spins[idx];
    let nbr_sum = i32::from(spins[nbrs[0]])
        .wrapping_add(i32::from(spins[nbrs[1]]))
        .wrapping_add(i32::from(spins[nbrs[2]]))
        .wrapping_add(i32::from(spins[nbrs[3]]));
    let sum_idx = ((nbr_sum.wrapping_add(4)) >> 1).clamp(0, 4) as usize;
    let thresh = lut[usize::from(s > 0)][sum_idx];
    if thresh == u64::MAX || (thresh > 0 && rng.next_u64() < thresh) {
        spins[idx] = s.wrapping_neg();
    }
}

impl SpinLattice {
    #[inline]
    pub(super) fn ensure_metropolis_lut(
        &mut self,
        temperature: f64,
        j_coupling: f64,
        h_field: f64,
    ) {
        let key = (
            temperature.to_bits(),
            j_coupling.to_bits(),
            h_field.to_bits(),
        );
        if self.metropolis_cache_key != Some(key) {
            self.metropolis_lut =
                build_metropolis_lut(self.degree, temperature, j_coupling, h_field);
            self.metropolis_cache_key = Some(key);
        }
    }

    #[inline]
    fn ensure_fermi_lut(&mut self, r: f64, s: f64, t: f64, p: f64, temperature: f64) {
        let key = (
            r.to_bits(),
            s.to_bits(),
            t.to_bits(),
            p.to_bits(),
            temperature.to_bits(),
        );
        if self.fermi_cache_key != Some(key) {
            self.fermi_lut = build_fermi_lut(r, s, t, p, 1.0 / temperature.max(1e-3));
            self.fermi_cache_key = Some(key);
        }
    }

    #[inline]
    pub(super) fn neighbor_sum_xy(&self, x: usize, y: usize, idx: usize) -> i32 {
        let w = self.width;
        let h = self.height;
        if self.degree == 4 {
            let left = if x == 0 { idx + w - 1 } else { idx - 1 };
            let right = if x + 1 == w { idx + 1 - w } else { idx + 1 };
            let up = if y == 0 { idx + (h - 1) * w } else { idx - w };
            let down = if y + 1 == h {
                idx - (h - 1) * w
            } else {
                idx + w
            };
            return i32::from(self.spins[left])
                .wrapping_add(i32::from(self.spins[right]))
                .wrapping_add(i32::from(self.spins[up]))
                .wrapping_add(i32::from(self.spins[down]));
        }
        let mut sum = 0_i32;
        if w > 1 {
            let left = if x == 0 { idx + w - 1 } else { idx - 1 };
            let right = if x + 1 == w { idx + 1 - w } else { idx + 1 };
            sum = sum
                .wrapping_add(i32::from(self.spins[left]))
                .wrapping_add(i32::from(self.spins[right]));
        }
        if h > 1 {
            let up = if y == 0 { idx + (h - 1) * w } else { idx - w };
            let down = if y + 1 == h {
                idx - (h - 1) * w
            } else {
                idx + w
            };
            sum = sum
                .wrapping_add(i32::from(self.spins[up]))
                .wrapping_add(i32::from(self.spins[down]));
        }
        sum
    }

    #[inline]
    pub(super) fn neighbor_cooperators_xy(&self, x: usize, y: usize, idx: usize) -> usize {
        ((self
            .neighbor_sum_xy(x, y, idx)
            .wrapping_add(self.degree as i32))
            >> 1)
            .clamp(0, 4) as usize
    }

    #[inline]
    fn neighbor_index_xy(&self, x: usize, y: usize, idx: usize, dir: usize) -> usize {
        if self.width > 1 {
            match dir {
                0 => {
                    if x == 0 {
                        idx + self.width - 1
                    } else {
                        idx - 1
                    }
                }
                1 => {
                    if x + 1 == self.width {
                        idx + 1 - self.width
                    } else {
                        idx + 1
                    }
                }
                2 => {
                    if y == 0 {
                        idx + (self.height - 1) * self.width
                    } else {
                        idx - self.width
                    }
                }
                _ => {
                    if y + 1 == self.height {
                        idx - (self.height - 1) * self.width
                    } else {
                        idx + self.width
                    }
                }
            }
        } else if dir == 0 {
            if y == 0 {
                idx + (self.height - 1) * self.width
            } else {
                idx - self.width
            }
        } else if y + 1 == self.height {
            idx - (self.height - 1) * self.width
        } else {
            idx + self.width
        }
    }

    #[verified_engine::verified]
    fn sweep_red_black_unpinned(&mut self, parity: usize, lut: &[[u64; 5]; 2]) {
        let w = self.width;
        let h = self.height;
        let spins = &mut self.spins;
        if spins.len() < h * w {
            return;
        }
        let rng = &mut self.rng;
        for y in 0..h {
            let row = y * w;
            let up_row = if y == 0 { (h - 1) * w } else { row - w };
            let down_row = if y + 1 == h { 0 } else { row + w };
            if ((y ^ parity) & 1) == 0 {
                try_flip_site_4(
                    spins,
                    rng,
                    lut,
                    row,
                    [row + w - 1, row + 1, up_row, down_row],
                );
                let mut x = 2;
                while x < w {
                    let idx = row + x;
                    try_flip_site_4(
                        spins,
                        rng,
                        lut,
                        idx,
                        [idx - 1, idx + 1, up_row + x, down_row + x],
                    );
                    x += 2;
                }
            } else {
                let mut x = 1;
                while x + 1 < w {
                    let idx = row + x;
                    try_flip_site_4(
                        spins,
                        rng,
                        lut,
                        idx,
                        [idx - 1, idx + 1, up_row + x, down_row + x],
                    );
                    x += 2;
                }
                let last = w - 1;
                let last_idx = row + last;
                try_flip_site_4(
                    spins,
                    rng,
                    lut,
                    last_idx,
                    [last_idx - 1, row, up_row + last, down_row + last],
                );
            }
        }
    }

    #[verified_engine::verified]
    fn sweep_red_black_pinned(&mut self, parity: usize, lut: &[[u64; 5]; 2]) {
        let w = self.width;
        let h = self.height;
        let spins = &mut self.spins;
        let pinned = &self.pinned;
        let rng = &mut self.rng;
        for y in 0..h {
            let row = y * w;
            let up_row = if y == 0 { (h - 1) * w } else { row - w };
            let down_row = if y + 1 == h { 0 } else { row + w };
            if ((y ^ parity) & 1) == 0 {
                if !pinned[row] {
                    try_flip_site_4(
                        spins,
                        rng,
                        lut,
                        row,
                        [row + w - 1, row + 1, up_row, down_row],
                    );
                }
                let mut x = 2;
                while x < w {
                    let idx = row + x;
                    if !pinned[idx] {
                        try_flip_site_4(
                            spins,
                            rng,
                            lut,
                            idx,
                            [idx - 1, idx + 1, up_row + x, down_row + x],
                        );
                    }
                    x += 2;
                }
            } else {
                let mut x = 1;
                while x + 1 < w {
                    let idx = row + x;
                    if !pinned[idx] {
                        try_flip_site_4(
                            spins,
                            rng,
                            lut,
                            idx,
                            [idx - 1, idx + 1, up_row + x, down_row + x],
                        );
                    }
                    x += 2;
                }
                let last = w - 1;
                let last_idx = row + last;
                if !pinned[last_idx] {
                    try_flip_site_4(
                        spins,
                        rng,
                        lut,
                        last_idx,
                        [last_idx - 1, row, up_row + last, down_row + last],
                    );
                }
            }
        }
    }

    #[inline]
    #[verified_engine::verified]
    fn sweep_red_black_parity(&mut self, parity: usize, lut: &[[u64; 5]; 2]) {
        if self.pinned_count == 0 {
            self.sweep_red_black_unpinned(parity, lut);
        } else {
            self.sweep_red_black_pinned(parity, lut);
        }
    }

    #[verified_engine::verified]
    fn evolve_random_sites(&mut self, steps: usize, lut: &[[u64; 5]; 2]) {
        let count = self.spins.len();
        let w = self.width;
        for _ in 0..steps {
            let idx = self.rng.bounded_usize(count);
            if self.pinned[idx] {
                continue;
            }
            let x = idx % w;
            let y = idx / w;
            let s = self.spins[idx];
            let sum_idx = self.neighbor_cooperators_xy(x, y, idx);
            let thresh = lut[usize::from(s > 0)][sum_idx];
            if thresh == u64::MAX || (thresh > 0 && self.rng.next_u64() < thresh) {
                self.spins[idx] = s.wrapping_neg();
            }
        }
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
            || self.spins.is_empty()
            || !temperature.is_finite()
            || !j_coupling.is_finite()
            || !h_field.is_finite()
        {
            return;
        }
        self.ensure_metropolis_lut(temperature, j_coupling, h_field);
        let lut = self.metropolis_lut;
        let count = self.spins.len();
        let even_2d =
            self.width >= 2 && self.height >= 2 && (self.width & 1) == 0 && (self.height & 1) == 0;
        if even_2d && steps >= count {
            let full_sweeps = steps / count;
            for _ in 0..full_sweeps {
                self.sweep_red_black_parity(0, &lut);
                self.sweep_red_black_parity(1, &lut);
            }
            let rem = steps % count;
            if rem > 0 {
                self.evolve_random_sites(rem, &lut);
            }
        } else {
            self.evolve_random_sites(steps, &lut);
        }
    }

    #[verified_engine::verified]
    pub(super) fn evolve_fermi_inner(
        &mut self,
        steps: usize,
        temperature: f64,
        payoff: &MatrixPayoff,
        mutation_prob: f64,
    ) {
        let mat = payoff.payoff_matrix();
        if steps == 0
            || self.spins.is_empty()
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
        let mu = if mutation_prob.is_finite() {
            mutation_prob.clamp(0.0, 0.05)
        } else {
            0.0
        };
        let mu_thresh = prob_to_u64_threshold(mu);
        self.ensure_fermi_lut(r, s, t, p, temperature);
        let lut = self.fermi_lut;
        let count = self.spins.len();
        let w = self.width;

        for _ in 0..steps {
            let idx = math_rng::sample_bounded_usize(&mut self.rng, count);
            if self.pinned[idx] {
                continue;
            }
            if mu_thresh > 0 && self.rng.next_u64() < mu_thresh {
                self.spins[idx] = self.spins[idx].wrapping_neg();
                continue;
            }
            if self.degree == 0 {
                continue;
            }
            let x = idx % w;
            let y = idx / w;
            let s_i = self.spins[idx];
            let dir = math_rng::sample_bounded_usize(&mut self.rng, self.degree);
            let j_idx = self.neighbor_index_xy(x, y, idx, dir);
            let s_j = self.spins[j_idx];
            if s_i != s_j {
                let nc_i = self.neighbor_cooperators_xy(x, y, idx);
                let mc_j = self.neighbor_cooperators_xy(j_idx % w, j_idx / w, j_idx);
                let thresh = lut[usize::from(s_i > 0)][nc_i][mc_j];
                if thresh == u64::MAX || (thresh > 0 && self.rng.next_u64() < thresh) {
                    self.spins[idx] = s_j;
                }
            }
        }
    }
}
