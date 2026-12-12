//! `PaneDataflowBus` 2D scalar field publishing for [`super::MorphogenesisTool`].

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::runner::MorphoSnapshotData;
use super::MorphogenesisTool;
use crate::app::bus::{publish_pane_scalar_field, ScalarField2DPayload};
use crate::async_sim::StateSnapshot;
use eframe::egui;

const DEFAULT_FIELD_DOMAIN: [f64; 2] = [-2.0, 2.0];

/// Tracks downsampled concentration grids published by `MorphogenesisTool` onto `PaneDataflowBus`.
#[derive(Default, Clone)]
pub(crate) struct MorphoFieldStreamState {
    revision: u64,
    latest: Option<ScalarField2DPayload>,
}

impl MorphoFieldStreamState {
    pub(crate) fn record_snapshot(&mut self, snapshot: &StateSnapshot) {
        let Some(data) = snapshot
            .structured_data
            .as_ref()
            .and_then(|d| d.downcast_ref::<MorphoSnapshotData>())
        else {
            return;
        };
        let next_rev = self.revision.wrapping_add(1).max(1);
        if let Some(payload) = ScalarField2DPayload::from_grid_downsampled(
            next_rev,
            snapshot.width,
            snapshot.height,
            &data.u_data,
            DEFAULT_FIELD_DOMAIN,
            DEFAULT_FIELD_DOMAIN,
        ) {
            self.revision = next_rev;
            self.latest = Some(payload);
        }
    }

    pub(crate) fn invalidate(&mut self) {
        self.latest = None;
    }
}

pub(super) fn ensure_seeded_scalar_field(tool: &mut MorphogenesisTool) {
    if tool.field_stream.latest.is_some() {
        return;
    }
    if let Some(snap) = tool.worker.latest_snapshot() {
        tool.field_stream.record_snapshot(snap);
        if tool.field_stream.latest.is_some() {
            return;
        }
    }
    let runner = tool.create_live_runner();
    let snap = crate::async_sim::SimulationRunner::get_snapshot(&runner);
    tool.field_stream.record_snapshot(&snap);
}

pub(super) fn publish_bus_scalar_field(tool: &mut MorphogenesisTool, ctx: &egui::Context) {
    ensure_seeded_scalar_field(tool);
    if let Some(ref payload) = tool.field_stream.latest {
        publish_pane_scalar_field(ctx, payload.clone());
    }
}

pub(super) fn invalidate_scalar_field_cache(tool: &mut MorphogenesisTool) {
    tool.field_stream.invalidate();
}

pub(super) fn advance_morpho_step(tool: &mut MorphogenesisTool) {
    if tool.is_forked() {
        tool.step_lockstep(5);
        let snap = crate::async_sim::SimulationRunner::get_snapshot(&tool.local_runner);
        tool.field_stream.record_snapshot(&snap);
        return;
    }
    let runner = tool.step_runner.get_or_insert_with(|| {
        super::runner::MorphogenesisKineticsRunner::new_with_advection_and_cfl(
            &tool.params,
            &tool.kinetics_state,
            &tool.advection_state,
            &tool.auto_dt,
            &tool.mask_rle,
            (tool.width, tool.height),
        )
    });
    for _ in 0..5 {
        crate::async_sim::SimulationRunner::step(runner);
    }
    tool.live_velocity_peaks = [runner.wind_tunnel.max_abs_ux, runner.wind_tunnel.max_abs_uy];
    let snap = crate::async_sim::SimulationRunner::get_snapshot(runner);
    tool.field_stream.record_snapshot(&snap);
    let px = snap.pixels.read().unwrap_or_else(|e| e.into_inner());
    tool.stepped_pixels = Some((snap.width, snap.height, px.clone()));
}

pub(super) fn export_morpho_raster_image(tool: &MorphogenesisTool) -> Option<egui::ColorImage> {
    if tool.is_forked() {
        return Some(tool.render_current_heatmap_image());
    }
    if let Some((w, h, ref px)) = tool.stepped_pixels {
        if w > 0 && h > 0 && px.len() == w * h {
            return Some(egui::ColorImage {
                size: [w, h],
                pixels: px.clone(),
                ..Default::default()
            });
        }
    }
    if !tool.dirty && tool.pixels.len() == tool.width * tool.height && !tool.pixels.is_empty() {
        return Some(egui::ColorImage {
            size: [tool.width, tool.height],
            pixels: tool.pixels.clone(),
            ..Default::default()
        });
    }
    let snapshot = tool.worker.latest_snapshot()?;
    let px = snapshot.pixels.read().unwrap_or_else(|e| e.into_inner());
    if snapshot.width == 0 || snapshot.height == 0 || px.len() != snapshot.width * snapshot.height {
        return None;
    }
    Some(egui::ColorImage {
        size: [snapshot.width, snapshot.height],
        pixels: px.clone(),
        ..Default::default()
    })
}
