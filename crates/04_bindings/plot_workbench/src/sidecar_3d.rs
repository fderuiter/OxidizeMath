//! World-coordinate 3D series sidecar helpers for [`egui_plot::Plot`] viewports.
//!
//! Re-exports the canonical [`Plot3DSeries`] and [`Plot3DSeriesSidecar`] types from [`egui_plot`]
//! and provides [`egui::Context`]-scoped capture helpers backed by [`egui_plot::PlotFrameCapture`].

pub use egui_plot::{Plot3DSeries, Plot3DSeriesSidecar, format_world_coord};

/// Clears the 3D plot datasets recorded for `ctx` during the current frame.
pub fn clear_last_plot_datasets_3d(ctx: &egui::Context) {
    egui_plot::PlotFrameCapture::clear_3d(ctx);
}

/// Appends a shared [`Plot3DSeriesSidecar`] handle without cloning vertex arrays during the frame.
pub fn append_last_plot_sidecar_3d(ctx: &egui::Context, sidecar: &Plot3DSeriesSidecar) {
    egui_plot::PlotFrameCapture::append_sidecar_3d(ctx, sidecar);
}

/// Appends 3D world-coordinate datasets rendered during the current frame.
pub fn append_last_plot_datasets_3d(ctx: &egui::Context, datasets: &[(String, Vec<[f64; 3]>)]) {
    egui_plot::PlotFrameCapture::append_datasets_3d(ctx, datasets);
}

/// Returns all 3D world-coordinate datasets rendered during the current frame.
#[must_use]
pub fn get_last_plot_datasets_3d(ctx: &egui::Context) -> Vec<(String, Vec<[f64; 3]>)> {
    egui_plot::PlotFrameCapture::datasets_3d(ctx)
}

#[cfg(test)]
#[path = "sidecar_3d_tests.rs"]
mod tests;
