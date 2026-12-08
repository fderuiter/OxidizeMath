#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

// [cite:graph_parameters_rust]

use std::f64::consts::{PI, TAU};

use eframe::egui;
use math_explorer::math_kernel::types::flatten_2d_index;
use math_explorer::pure_math::analysis::pde::wave_2d::masks::clamped_beam_eigenfunction;
use math_explorer::pure_math::analysis::pde::wave_2d::{
    analytic_clamped_square_omega, bessel_jn, bessel_jn_zero, BoundaryMode2D, Wave2DMedium,
    Wave2DSolver,
};

use super::{ChladniWaveTankState, ChladniWaveTankTool, TankPreset, FREQ_MAX, FREQ_MIN, GRID_SIZE};
use crate::accessibility::AccessibleHoverText;

const DRUM_RADIUS_NORM: f64 = 0.45;

pub(crate) fn default_mode_for_preset(preset: TankPreset) -> (usize, usize) {
    match preset {
        TankPreset::SquareChladniPlate => (1, 3),
        TankPreset::CircularDrumhead => (2, 2),
        TankPreset::DoubleSlitInterference | TankPreset::AcousticLens => (1, 1),
    }
}

pub(crate) fn bessel_j_zero(m: usize, n: usize) -> f64 {
    bessel_jn_zero(m.min(5), n.clamp(1, 6))
}

fn domain_length(dx: f64) -> f64 {
    (((GRID_SIZE - 1) as f64) * dx).max(1.0e-3)
}

pub(crate) fn lattice_axes(state: &ChladniWaveTankState) -> ([usize; 6], [usize; 6]) {
    if state.preset == TankPreset::CircularDrumhead {
        ([0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6])
    } else {
        ([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6])
    }
}

pub(crate) fn normalized_mode(
    state: &ChladniWaveTankState,
    mode: (usize, usize),
) -> (usize, usize) {
    if state.preset == TankPreset::CircularDrumhead {
        (mode.0.min(5), mode.1.clamp(1, 6))
    } else {
        (mode.0.clamp(1, 6), mode.1.clamp(1, 6))
    }
}

pub(crate) fn mode_metric_label(state: &ChladniWaveTankState, m: usize, n: usize) -> String {
    let (mc, nc) = normalized_mode(state, (m, n));
    if state.preset == TankPreset::CircularDrumhead {
        format!("Bessel f({mc},{nc})")
    } else {
        match state.boundary {
            BoundaryMode2D::Clamped => format!("Clamped f({mc},{nc})"),
            BoundaryMode2D::Neumann => format!("Neumann f({mc},{nc})"),
            BoundaryMode2D::Dirichlet => format!("Dirichlet f({mc},{nc})"),
            BoundaryMode2D::Sponge => format!("Sponge f({mc},{nc})"),
        }
    }
}

pub(crate) fn mode_frequency_hz(state: &ChladniWaveTankState, dx: f64, m: usize, n: usize) -> f64 {
    let (mc, nc) = normalized_mode(state, (m, n));
    let len = domain_length(dx);
    if state.preset == TankPreset::CircularDrumhead {
        let radius = (DRUM_RADIUS_NORM * len).max(1.0e-4);
        let j_mn = bessel_j_zero(mc, nc);
        if state.medium == Wave2DMedium::BiharmonicPlate {
            let d = state.plate_stiffness.max(1.0e-9);
            d.sqrt() * (j_mn / radius).powi(2) / TAU
        } else {
            state.wave_speed.max(1.0e-4) * j_mn / (TAU * radius)
        }
    } else if state.medium == Wave2DMedium::BiharmonicPlate {
        let d = state.plate_stiffness.max(1.0e-9);
        if state.boundary == BoundaryMode2D::Clamped {
            analytic_clamped_square_omega(mc, nc, len, d) / TAU
        } else {
            let modal_sum = (mc * mc + nc * nc) as f64;
            d.sqrt() * PI * modal_sum / (2.0 * len * len)
        }
    } else {
        let modal_hypot = ((mc * mc + nc * nc) as f64).sqrt();
        state.wave_speed.max(1.0e-4) * modal_hypot / (2.0 * len)
    }
}

pub(crate) fn eigenmode_sample(
    state: &ChladniWaveTankState,
    m: usize,
    n: usize,
    xn: f64,
    yn: f64,
) -> f64 {
    let (mc, nc) = normalized_mode(state, (m, n));
    if state.preset == TankPreset::CircularDrumhead {
        let (dx, dy) = (xn - 0.5, yn - 0.5);
        let r_norm = (dx * dx + dy * dy).sqrt() / DRUM_RADIUS_NORM;
        if r_norm >= 1.0 {
            return 0.0;
        }
        let j_mn = bessel_j_zero(mc, nc);
        let theta = dy.atan2(dx);
        return 0.55 * bessel_jn(mc, j_mn * r_norm) * ((mc as f64) * theta).cos();
    }
    match state.boundary {
        BoundaryMode2D::Clamped => clamped_square_sample(mc, nc, xn, yn),
        BoundaryMode2D::Neumann => trig_square_sample(mc, nc, xn, yn, true),
        BoundaryMode2D::Dirichlet | BoundaryMode2D::Sponge => {
            trig_square_sample(mc, nc, xn, yn, false)
        }
    }
}

fn clamped_square_sample(m: usize, n: usize, xn: f64, yn: f64) -> f64 {
    let xm = clamped_beam_eigenfunction(m, xn);
    let ym = clamped_beam_eigenfunction(m, yn);
    if m == n {
        return 0.30 * xm * ym;
    }
    let xn_mode = clamped_beam_eigenfunction(n, xn);
    let yn_mode = clamped_beam_eigenfunction(n, yn);
    if m < n {
        0.24 * (xn_mode * ym - xm * yn_mode)
    } else {
        0.24 * (xm * yn_mode + xn_mode * ym)
    }
}

fn trig_square_sample(m: usize, n: usize, xn: f64, yn: f64, use_cos: bool) -> f64 {
    let f = |k: usize, u: f64| -> f64 {
        let arg = (k as f64) * PI * u;
        if use_cos {
            arg.cos()
        } else {
            arg.sin()
        }
    };
    if m == n {
        0.45 * f(m, xn) * f(n, yn)
    } else if m < n {
        0.45 * (f(n, xn) * f(m, yn) - f(m, xn) * f(n, yn))
    } else {
        0.45 * (f(m, xn) * f(n, yn) + f(n, xn) * f(m, yn))
    }
}

pub(crate) fn seed_eigenmode_field(
    solver: &mut Wave2DSolver,
    state: &ChladniWaveTankState,
    m: usize,
    n: usize,
) {
    if state.line_source {
        return;
    }
    let (w, h) = (solver.width(), solver.height());
    let (denom_x, denom_y) = ((w - 1).max(1) as f64, (h - 1).max(1) as f64);
    let mut init = vec![0.0; w * h];
    for y in 0..h {
        let yn = (y as f64) / denom_y;
        for x in 0..w {
            let idx = flatten_2d_index(x, y, w);
            if solver.wall_mask[idx] > 0.5 {
                init[idx] = eigenmode_sample(state, m, n, (x as f64) / denom_x, yn);
            }
        }
    }
    if init.iter().any(|&v| v.abs() > 1.0e-9) {
        solver.set_stationary_displacement(&init);
    } else {
        solver.inject_gaussian_pulse(state.driver_x, state.driver_y, 0.07, 0.45);
    }
}

pub(crate) fn find_antinode_driver_coords(
    solver: &Wave2DSolver,
    state: &ChladniWaveTankState,
    m: usize,
    n: usize,
) -> (f64, f64) {
    let (w, h) = (solver.width(), solver.height());
    let (denom_x, denom_y) = ((w - 1).max(1) as f64, (h - 1).max(1) as f64);
    let margin = 6.min(w / 4);
    let mut best = (0.35_f64, 0.08_f64);
    let mut best_score = -1.0_f64;

    for y in margin..(h.saturating_sub(margin)) {
        let yn = (y as f64) / denom_y;
        for x in margin..(w.saturating_sub(margin)) {
            let idx = flatten_2d_index(x, y, w);
            if solver.wall_mask[idx] <= 0.5
                || solver.wall_mask[flatten_2d_index(x - 2, y, w)] <= 0.5
                || solver.wall_mask[flatten_2d_index(x + 2, y, w)] <= 0.5
                || solver.wall_mask[flatten_2d_index(x, y - 2, w)] <= 0.5
                || solver.wall_mask[flatten_2d_index(x, y + 2, w)] <= 0.5
            {
                continue;
            }
            let xn = (x as f64) / denom_x;
            let amp = eigenmode_sample(state, m, n, xn, yn).abs();
            let tie_break = 1.0 - 0.015 * ((xn - 0.35).abs() + (yn - 0.08).abs());
            let score = amp * tie_break;
            if score > best_score {
                best_score = score;
                best = (xn.clamp(0.04, 0.96), yn.clamp(0.04, 0.96));
            }
        }
    }
    best
}

impl ChladniWaveTankTool {
    pub(crate) fn select_eigenmode(&mut self, m: usize, n: usize) {
        let (mc, nc) = normalized_mode(&self.state, (m, n));
        self.active_mode = (mc, nc);
        self.state.driver_enabled = true;
        self.state.line_source = false;
        self.rebuild_masks();
        let freq =
            mode_frequency_hz(&self.state, self.solver.dx(), mc, nc).clamp(FREQ_MIN, FREQ_MAX);
        self.state.driver_frequency = (freq * 10_000.0).round() / 10_000.0;
        let (nx, ny) = find_antinode_driver_coords(&self.solver, &self.state, mc, nc);
        self.state.driver_x = (nx * 1_000.0).round() / 1_000.0;
        self.state.driver_y = (ny * 1_000.0).round() / 1_000.0;
        self.solver.reset_all();
        self.rebuild_masks();
        seed_eigenmode_field(&mut self.solver, &self.state, mc, nc);
        self.sand.reseed(
            self.state.rng_seed,
            GRID_SIZE,
            GRID_SIZE,
            &self.solver.wall_mask,
        );
        self.playback.state_rev = self.playback.state_rev.wrapping_add(1);
        self.refresh_analysis_outputs();
    }

    pub(super) fn draw_eigenmode_lattice_ui(&mut self, ui: &mut egui::Ui) {
        let (m_vals, n_vals) = lattice_axes(&self.state);
        let active = normalized_mode(&self.state, self.active_mode);
        let axis_hint = if self.state.preset == TankPreset::CircularDrumhead {
            "Bessel Modes"
        } else {
            "Eigenmode Lattice"
        };
        let mut clicked_mode: Option<(usize, usize)> = None;
        egui::CollapsingHeader::new(format!("{axis_hint} ({}, {})", active.0, active.1))
            .id_salt("chladni_eigenmode_lattice")
            .default_open(false)
            .show(ui, |ui| {
                egui::Grid::new("chladni_eigenmode_6x6_grid")
                    .spacing([2.0, 2.0])
                    .show(ui, |ui| {
                        for &m in &m_vals {
                            for &n in &n_vals {
                                let hz = mode_frequency_hz(&self.state, self.solver.dx(), m, n);
                                let selected = active == (m, n);
                                let resp = ui
                                    .selectable_label(selected, format!("{m},{n}"))
                                    .accessible_hover_text_with(|| {
                                        format!(
                                            "{} = {hz:.4} Hz (click to tune & seed antinode)",
                                            mode_metric_label(&self.state, m, n)
                                        )
                                    });
                                if resp.clicked() {
                                    clicked_mode = Some((m, n));
                                }
                            }
                            ui.end_row();
                        }
                    });
            });
        if let Some((m, n)) = clicked_mode {
            self.select_eigenmode(m, n);
        }
    }
}
