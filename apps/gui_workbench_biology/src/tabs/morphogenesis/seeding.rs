//! Grid seeding, preset transitions, and concentration colormap helpers for [`super::MorphogenesisTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

#[cfg(all(test, feature = "physics"))]
use super::advection::MorphogenesisAdvectionState;
#[cfg(all(test, feature = "physics"))]
use crate::framework::InteractiveToolExt;
use super::presets::MorphogenesisToolState;
use super::runner::{MorphogenesisKineticsAdapter, MorphogenesisKineticsRunner};
#[cfg(test)]
use super::runner::{MorphogenesisKineticsState, MorphogenesisSharedParams};
use super::{MorphogenesisTool, SimpleRng};
use crate::async_sim::{SculptStatePayload, SimCommand, SimWorkerState};
use crate::framework::InteractiveTool;
use crate::presets::MorphogenesisKineticsMode;
#[cfg(test)]
use eframe::egui;
#[cfg(test)]
use eframe::egui::ColorImage;
#[cfg(test)]
use crate::math_commons::math_kernel::colormap::{heatmap_color, heatmap_color_high_contrast};
use crate::math_commons::math_kernel::types::flatten_2d_index;
#[cfg(test)]
use oxidizemath::biology::diffusion::FiniteDifference2D;
use oxidizemath::biology::diffusion::SpatialDiffusion;
#[cfg(test)]
use oxidizemath::biology::morphogenesis::ReactionKinetics;
use oxidizemath::biology::morphogenesis::TuringSystem;
use oxidizemath::rand::Rng;
use oxidizemath::rng::OxidizeRng;
use std::sync::Arc;

impl MorphogenesisTool {
    pub(super) fn sync_suspended(&mut self, suspended: bool) {
        self.worker.set_suspended(suspended);
        self.atlas.set_suspended(suspended);
    }

    #[cfg(test)]
    pub(crate) fn create_runner(
        params: &Arc<std::sync::RwLock<MorphogenesisSharedParams>>,
        width: usize,
        height: usize,
    ) -> MorphogenesisKineticsRunner {
        MorphogenesisKineticsRunner::new_seeded(params, width, height)
    }

    #[cfg(test)]
    pub(crate) fn create_kinetics_runner(
        params: &Arc<std::sync::RwLock<MorphogenesisSharedParams>>,
        kinetics_state: &Arc<std::sync::RwLock<MorphogenesisKineticsState>>,
        mask_rle: &Arc<std::sync::RwLock<Vec<[u32; 2]>>>,
        width: usize,
        height: usize,
    ) -> MorphogenesisKineticsRunner {
        MorphogenesisKineticsRunner::new_with_kinetics(
            params,
            kinetics_state,
            mask_rle,
            width,
            height,
        )
    }

    #[cfg(all(test, feature = "physics"))]
    pub(crate) fn create_kinetics_runner_with_advection(
        params: &Arc<std::sync::RwLock<MorphogenesisSharedParams>>,
        kinetics_state: &Arc<std::sync::RwLock<MorphogenesisKineticsState>>,
        advection_state: &Arc<std::sync::RwLock<MorphogenesisAdvectionState>>,
        mask_rle: &Arc<std::sync::RwLock<Vec<[u32; 2]>>>,
        width: usize,
        height: usize,
    ) -> MorphogenesisKineticsRunner {
        MorphogenesisKineticsRunner::new_with_advection(
            params,
            kinetics_state,
            advection_state,
            mask_rle,
            width,
            height,
        )
    }

    pub(crate) fn create_live_runner(&self) -> MorphogenesisKineticsRunner {
        MorphogenesisKineticsRunner::new_with_advection_and_cfl(
            &self.params,
            &self.kinetics_state,
            &self.advection_state,
            &self.auto_dt,
            &self.mask_rle,
            (self.width, self.height),
        )
    }

    pub(super) fn stage_loaded_params(
        &mut self,
        parsed: &MorphogenesisToolState,
        decoded_mask: Vec<u8>,
    ) {
        self.theory.mode = parsed.kinetics_mode;
        {
            let mut ks = self
                .kinetics_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            ks.mode = parsed.kinetics_mode;
            ks.f = parsed.f;
            ks.k = parsed.k;
        }
        {
            let mut p = self.params.write().unwrap_or_else(|e| e.into_inner());
            p.a = parsed.a;
            p.b = parsed.b;
            p.d_u = parsed.d_u;
            p.d_v = parsed.d_v;
            p.dt = parsed.dt;
            p.mask_rle = parsed.kinetics_mask_rle.clone();
            p.heatmap_mode = parsed.fork.map_or(
                super::counterfactual::MorphogenesisHeatmapMode::ActiveUb,
                |fk| fk.heatmap_mode,
            );
        }
        {
            let mut adv = self
                .advection_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            adv.enabled = parsed.advection_enabled;
            adv.inlet_u = parsed.inlet_u;
            adv.viscosity = parsed.viscosity;
        }
        self.auto_dt
            .store(parsed.auto_dt, std::sync::atomic::Ordering::Relaxed);
        self.mask_cells = decoded_mask;
    }

    /// Resets the worker in place (or respawns if disconnected) and clears any active fork.
    pub fn reset(&mut self) {
        let params = Arc::clone(&self.params);
        let ks = Arc::clone(&self.kinetics_state);
        let adv = Arc::clone(&self.advection_state);
        let auto_dt = Arc::clone(&self.auto_dt);
        let mask = Arc::clone(&self.mask_rle);
        let dims = (self.width, self.height);
        self.local_runner = self.create_live_runner();
        self.branch_engine.clear();
        self.worker.reset_or_respawn(|| {
            MorphogenesisKineticsRunner::new_with_advection_and_cfl(
                &params, &ks, &adv, &auto_dt, &mask, dims,
            )
        });
        self.stepped_pixels = None;
        self.step_runner = None;
        self.live_velocity_peaks = [0.0, 0.0];
        self.pending_initial_start = false;
        self.dirty = true;
        self.invalidate_scalar_field_cache();
    }

    pub(crate) fn sync_worker_or_recover(&mut self, cmd: Option<SimCommand>) {
        let params = Arc::clone(&self.params);
        let ks = Arc::clone(&self.kinetics_state);
        let adv = Arc::clone(&self.advection_state);
        let auto_dt = Arc::clone(&self.auto_dt);
        let mask = Arc::clone(&self.mask_rle);
        let dims = (self.width, self.height);
        if self
            .worker
            .sync_or_recover(cmd, || {
                MorphogenesisKineticsRunner::new_with_advection_and_cfl(
                    &params, &ks, &adv, &auto_dt, &mask, dims,
                )
            })
            .unwrap_or(false)
        {
            self.local_runner = self.create_live_runner();
            self.stepped_pixels = None;
            self.step_runner = None;
            self.dirty = true;
            self.invalidate_scalar_field_cache();
        }
    }

    pub(crate) fn reset_system(&mut self) {
        self.reset();
        let _ = self.worker.send_command(SimCommand::Start);
    }

    pub(crate) fn apply_named_preset(&mut self, a: f64, b: f64, d_u: f64, d_v: f64, dt: f64) {
        let (f, k) = {
            let ks = self
                .kinetics_state
                .read()
                .unwrap_or_else(|e| e.into_inner());
            (ks.f, ks.k)
        };
        self.apply_full_preset(
            MorphogenesisKineticsMode::Schnakenberg,
            a,
            b,
            f,
            k,
            d_u,
            d_v,
            dt,
        );
    }

    pub(crate) fn apply_gray_scott_preset(&mut self, f: f64, k: f64) {
        let (a, b) = {
            let p = self.params.read().unwrap_or_else(|e| e.into_inner());
            (p.a, p.b)
        };
        self.apply_full_preset(
            MorphogenesisKineticsMode::GrayScott,
            a,
            b,
            f,
            k,
            0.16,
            0.08,
            1.0,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_full_preset(
        &mut self,
        kinetics_mode: MorphogenesisKineticsMode,
        a: f64,
        b: f64,
        f: f64,
        k: f64,
        d_u: f64,
        d_v: f64,
        dt: f64,
    ) {
        let target_state = if self.worker.is_running() {
            SimWorkerState::Running
        } else {
            SimWorkerState::Ready
        };
        let adv = *self
            .advection_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let current_mode = self
            .kinetics_state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .mode;
        let atlas_axes =
            if current_mode != kinetics_mode || self.atlas.has_default_persisted_state() {
                super::atlas::default_morpho_atlas_axes()
            } else {
                let (xk, yk) = self.atlas.axis_keys();
                [xk.to_string(), yk.to_string()]
            };
        let preset_state = MorphogenesisToolState {
            a,
            b,
            d_u,
            d_v,
            dt,
            auto_dt: self.auto_dt.load(std::sync::atomic::Ordering::Relaxed),
            width: self.width,
            height: self.height,
            kinetics_mode,
            f,
            k,
            state: Some(target_state),
            paused: None,
            pending_initial_start: false,
            fork: None,
            mask_rle: self
                .mask_rle
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            kinetics_mask_rle: None,
            atlas_visible: self.atlas.is_visible(),
            atlas_axes,
            advection_enabled: adv.enabled,
            inlet_u: adv.inlet_u,
            viscosity: adv.viscosity,
        };
        if let Ok(json) = serde_json::to_string(&preset_state) {
            let _ = crate::framework::ToolPersistence::try_load_state(self, &json);
        }
    }

    pub(super) fn apply_dimensions_and_target_state(
        &mut self,
        width: usize,
        height: usize,
        target_state: SimWorkerState,
        pending_initial_start: bool,
    ) {
        if width != self.width || height != self.height {
            self.width = width;
            self.height = height;
            self.local_runner = self.create_live_runner();
            let runner = self.create_live_runner();
            self.worker.replace_runner(runner);
            self.branch_engine.clear();
            self.stepped_pixels = None;
            self.step_runner = None;
            self.live_velocity_peaks = [0.0, 0.0];
            self.dirty = true;
            self.invalidate_scalar_field_cache();
        } else {
            self.reset();
            let rle_mask = self
                .mask_rle
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let _ = self
                .worker
                .send_command(SimCommand::SyncSculptState(SculptStatePayload {
                    rle_mask,
                    sparse_potential: Vec::new(),
                }));
        }
        if target_state == SimWorkerState::Running {
            self.pending_initial_start = false;
            if !self.worker.is_running() {
                let _ = self.worker.send_command(SimCommand::Start);
            }
        } else {
            self.pending_initial_start = pending_initial_start;
            if self.worker.is_running() {
                let _ = self.worker.send_command(SimCommand::Pause);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn initialize_system<K: ReactionKinetics<2>>(
        system: &mut TuringSystem<2, K, FiniteDifference2D>,
        width: usize,
        height: usize,
    ) {
        let n = width * height;
        let mut rng = SimpleRng::new(12345);
        for i in 0..n {
            let [a, b] = system.kinetics.reaction_at(i, [0.0, 0.0]);
            let u_eq = a + b;
            let v_eq = if u_eq.abs() > 1e-9 {
                b / (u_eq * u_eq)
            } else {
                0.0
            };
            system.u_mut()[i] = u_eq + rng.range(-0.1, 0.1);
            system.v_mut()[i] = v_eq + rng.range(-0.1, 0.1);
        }
    }

    pub(crate) fn initialize_adapter_system<D: SpatialDiffusion<2>>(
        system: &mut TuringSystem<2, MorphogenesisKineticsAdapter, D>,
        width: usize,
        height: usize,
    ) {
        let mut rng = SimpleRng::new(12345);
        Self::initialize_adapter_system_with_rng(system, width, height, &mut rng);
    }

    pub(crate) fn initialize_adapter_system_with_rng<D: SpatialDiffusion<2>>(
        system: &mut TuringSystem<2, MorphogenesisKineticsAdapter, D>,
        width: usize,
        height: usize,
        rng: &mut SimpleRng,
    ) {
        match system.kinetics.mode {
            MorphogenesisKineticsMode::Schnakenberg => {
                let n = width * height;
                for i in 0..n {
                    let (a, b) = system.kinetics.rates_at(i);
                    let u_eq = a + b;
                    let v_eq = if u_eq.abs() > 1e-9 {
                        b / (u_eq * u_eq)
                    } else {
                        0.0
                    };
                    system.u_mut()[i] = u_eq + rng.range(-0.1, 0.1);
                    system.v_mut()[i] = v_eq + rng.range(-0.1, 0.1);
                }
            }
            MorphogenesisKineticsMode::GrayScott => {
                Self::seed_gray_scott_patches(system, width, height);
            }
        }
    }

    fn seed_gray_scott_patches<D: SpatialDiffusion<2>>(
        system: &mut TuringSystem<2, MorphogenesisKineticsAdapter, D>,
        width: usize,
        height: usize,
    ) {
        system.u_mut().fill(1.0);
        system.v_mut().fill(0.0);
        if width == 0 || height == 0 {
            return;
        }
        let mut rng = OxidizeRng::new(12345);
        let cx = width / 2;
        let cy = height / 2;
        let seeds = [
            (cx, cy, 5usize),
            (
                cx.saturating_sub(width / 5),
                cy.saturating_sub(height / 6),
                3,
            ),
            (
                (cx + width / 5).min(width - 1),
                (cy + height / 6).min(height - 1),
                3,
            ),
        ];
        for (sx, sy, half) in seeds {
            let x0 = sx.saturating_sub(half);
            let x1 = (sx + half).min(width - 1);
            let y0 = sy.saturating_sub(half);
            let y1 = (sy + half).min(height - 1);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let idx = flatten_2d_index(x, y, width);
                    let u_val = 0.50_f64 + rng.gen_range(-0.02_f64..=0.02_f64);
                    let v_val = 0.25_f64 + rng.gen_range(-0.02_f64..=0.02_f64);
                    system.u_mut()[idx] = u_val.clamp(0.0, 1.0);
                    system.v_mut()[idx] = v_val.clamp(0.0, 1.0);
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn plot_concentration(data: &[f64], width: usize, height: usize) -> ColorImage {
        Self::plot_concentration_with_contrast(data, width, height, false)
    }

    #[cfg(test)]
    pub(crate) fn plot_concentration_with_contrast(
        data: &[f64],
        width: usize,
        height: usize,
        high_contrast: bool,
    ) -> ColorImage {
        let num_pixels = width * height;
        let mut pixels = Vec::with_capacity(num_pixels);
        let (min, max) =
            data.iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &val| {
                    if val.is_finite() {
                        (min.min(val), max.max(val))
                    } else {
                        (min, max)
                    }
                });
        let (min, max) = if min.is_finite() && max.is_finite() && max >= min {
            (min, max)
        } else {
            (0.0, 1.0)
        };
        let range = max - min;
        let inv_range = if range > 1e-6 { 1.0 / range } else { 1.0 };

        for &val in data {
            let safe_val = if val.is_finite() { val } else { min };
            let norm = (safe_val - min) * inv_range;
            let safe_norm = if norm.is_finite() {
                norm.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let rgb = if high_contrast {
                heatmap_color_high_contrast(safe_norm)
            } else {
                heatmap_color(safe_norm)
            };
            pixels.push(egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
        }

        ColorImage {
            size: [width, height],
            pixels,
            ..Default::default()
        }
    }
}
