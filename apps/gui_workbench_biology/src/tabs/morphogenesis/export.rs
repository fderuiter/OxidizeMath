use crate::framework::{ExportCell, ExportTable};
use crate::math_commons::math_kernel::types::flatten_2d_index;

use super::counterfactual::{active_morphogen_slice, MorphogenesisSnapshotData};
use super::MorphogenesisTool;

impl MorphogenesisTool {
    #[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
    fn worker_morphogenesis_table(&self, width: usize, height: usize) -> Option<ExportTable> {
        let num_cells = width * height;
        let snap = self.worker.latest_snapshot()?;
        let data = snap
            .structured_data
            .as_ref()
            .and_then(|d| d.downcast_ref::<MorphogenesisSnapshotData>())
            .filter(|d| {
                d.u_data.len() == num_cells && d.step_count >= self.local_runner.step_count
            })?;
        Some(ExportTable::from_bounded_grid_2d(
            "Morphogenesis Concentration Grid",
            width,
            height,
            vec![
                "x".to_string(),
                "y".to_string(),
                "active_species".to_string(),
                "cell_role".to_string(),
            ],
            |x, y| {
                let idx = flatten_2d_index(x, y, width);
                vec![
                    ExportCell::Int(x as i64),
                    ExportCell::Int(y as i64),
                    ExportCell::Float(data.u_data.get(idx).copied().unwrap_or(0.0)),
                    ExportCell::Int(i64::from(data.mask_roles.get(idx).copied().unwrap_or(0))),
                ]
            },
        ))
    }

    pub(crate) fn build_morphogenesis_export_tables(&self) -> Vec<ExportTable> {
        if self.is_forked() {
            return Vec::new();
        }
        let (width, height) = (self.width.max(1), self.height.max(1));
        if let Some(table) = self.worker_morphogenesis_table(width, height) {
            return vec![table];
        }
        let u_slice = self.local_runner.system.u();
        let v_slice = self.local_runner.system.v();
        let active_slice = active_morphogen_slice(&self.local_runner.system);
        let roles = self.local_runner.system.diffusion.mask.roles();
        let table = ExportTable::from_bounded_grid_2d(
            "Morphogenesis Concentration Grid",
            width,
            height,
            vec![
                "x".to_string(),
                "y".to_string(),
                "u".to_string(),
                "v".to_string(),
                "active_species".to_string(),
                "cell_role".to_string(),
            ],
            |x, y| {
                let idx = flatten_2d_index(x, y, width);
                vec![
                    ExportCell::Int(x as i64),
                    ExportCell::Int(y as i64),
                    ExportCell::Float(u_slice.get(idx).copied().unwrap_or(0.0)),
                    ExportCell::Float(v_slice.get(idx).copied().unwrap_or(0.0)),
                    ExportCell::Float(active_slice.get(idx).copied().unwrap_or(0.0)),
                    ExportCell::Int(i64::from(roles.get(idx).copied().unwrap_or(0))),
                ]
            },
        );
        vec![table]
    }

    pub(crate) fn build_morphogenesis_compute_shader_wgsl(&self) -> Result<String, String> {
        use crate::framework::shader_foundry::{
            emit_pde_stencil_compute_wgsl, PdeComputeKinetics, PdeStencilComputeSpec,
        };
        use crate::presets::MorphogenesisKineticsMode;
        let ks = *self
            .kinetics_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let p = self.params.read().unwrap_or_else(|e| e.into_inner());
        let (kinetics, rate_primary, rate_secondary) = match ks.mode {
            MorphogenesisKineticsMode::Schnakenberg => (PdeComputeKinetics::Schnakenberg, p.a, p.b),
            MorphogenesisKineticsMode::GrayScott => (PdeComputeKinetics::GrayScott, ks.f, ks.k),
        };
        emit_pde_stencil_compute_wgsl(&PdeStencilComputeSpec {
            grid_dims: [self.width.max(4) as u32, self.height.max(4) as u32],
            dt: p.dt,
            d_u: p.d_u,
            d_v: p.d_v,
            rate_primary,
            rate_secondary,
            kinetics,
        })
    }

    /// Returns `(peclet, courant, cfl_limit, combined_cfl)` for the active morphogenesis parameters.
    #[must_use]
    pub fn advection_diagnostics(&self) -> (f64, f64, f64, f64) {
        super::advection::advection_diagnostics(self)
    }

    pub(crate) fn clamp_advection_and_cfl(&self, d_u: f64, d_v: f64, dt: &mut f64) {
        super::advection::clamp_advection_and_cfl(self, d_u, d_v, dt);
    }

    /// Returns `true` when the latest active concentration grid (`u` or Gray-Scott `v`) is washed out.
    #[must_use]
    pub fn is_active_grid_washed_out(&self) -> bool {
        super::atlas_bridge::is_active_grid_washed_out(self)
    }

    /// Re-seeds deterministic spatial perturbations or Gray-Scott catalyst patches if washed out.
    pub fn reseed_if_washed_out_entering_pattern(&mut self) -> bool {
        super::atlas_bridge::reseed_if_washed_out_entering_pattern(self)
    }

    /// Applies an [`crate::async_sim::atlas::AtlasTeleportEvent`] while preserving the active kinetics mode (`Schnakenberg` or `GrayScott`).
    pub fn apply_atlas_teleport(&mut self, ev: crate::async_sim::atlas::AtlasTeleportEvent) {
        super::atlas_bridge::apply_atlas_teleport(self, ev);
    }

    /// Applies a [`crate::framework::RasterBrushStroke`] to the local spatial mask mirror and dispatches to the worker.
    pub fn apply_brush_stroke(
        &mut self,
        stroke: crate::framework::RasterBrushStroke,
        ctx: Option<&eframe::egui::Context>,
    ) {
        super::brush::apply_brush_stroke(self, stroke, ctx);
    }

    /// Clears all spatial `(a, b)` reaction mask overrides on both UI and worker threads.
    pub fn clear_spatial_mask(&mut self, ctx: Option<&eframe::egui::Context>) {
        super::brush::clear_spatial_mask(self, ctx);
    }

    pub(crate) fn invalidate_scalar_field_cache(&mut self) {
        super::dataflow::invalidate_scalar_field_cache(self);
    }

    pub(crate) fn apply_microfluidic_raster_stroke(
        &mut self,
        stroke: crate::framework::RasterBrushStroke,
        ctx: Option<&eframe::egui::Context>,
    ) {
        super::sculpt::apply_microfluidic_raster_stroke(self, stroke, ctx);
    }

    /// Dispatches a [`crate::framework::BrushStroke`] to UI-side RLE state, local twin runner, and background worker.
    pub fn dispatch_brush_stroke(
        &mut self,
        stroke: crate::framework::BrushStroke,
        ctx: Option<&eframe::egui::Context>,
    ) {
        super::sculpt::dispatch_brush_stroke(self, stroke, ctx);
    }

    pub(crate) fn apply_sculpt_quick_action(&mut self, cmd: &str, ctx: &eframe::egui::Context) {
        super::sculpt::apply_sculpt_quick_action(self, cmd, ctx);
    }

    #[cfg(test)]
    pub(crate) fn apply_minimap_selection(
        &mut self,
        mode: crate::presets::MorphogenesisKineticsMode,
        nx: f64,
        ny: f64,
    ) {
        super::minimap::apply_minimap_selection(self, mode, nx, ny);
    }
}
