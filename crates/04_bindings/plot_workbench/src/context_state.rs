//! `egui::Context`-scoped workbench frame capture and host services.
//!
//! Stores per-frame 3D sidecar datasets, offscreen export primitives, and
//! application-injected custom regression callbacks inside [`egui::Context`]
//! temporary memory rather than process-global statics or `thread_local!` slots.

use egui::{Context, Id};
use egui_plot::export_types::DeferredPlotPrimitive;

use crate::{fit::CustomFitCallback, sidecar_3d::DeferredDatasets3DEntry};

const WORKBENCH_FRAME_CAPTURE_KEY: &str = "PLOT_WORKBENCH_FRAME_CAPTURE";
const WORKBENCH_HOST_SERVICES_KEY: &str = "PLOT_WORKBENCH_HOST_SERVICES";

/// Per-context workbench frame captures for 3D sidecar datasets and offscreen export primitives.
#[derive(Clone, Default)]
pub struct PlotFrameCapture {
    pub(crate) datasets_3d: Vec<DeferredDatasets3DEntry>,
    pub(crate) primitives: Vec<DeferredPlotPrimitive>,
}

impl PlotFrameCapture {
    /// Returns the number of deferred 3D dataset entries recorded in this capture.
    #[must_use]
    pub fn dataset_3d_count(&self) -> usize {
        self.datasets_3d.len()
    }

    /// Returns the number of deferred offscreen primitive entries recorded in this capture.
    #[must_use]
    pub fn primitive_count(&self) -> usize {
        self.primitives.len()
    }

    /// Reads a snapshot of the [`PlotFrameCapture`] stored on `ctx`.
    #[must_use]
    pub fn load(ctx: &Context) -> Self {
        ctx.data(|d| {
            d.get_temp::<Self>(Id::unique(WORKBENCH_FRAME_CAPTURE_KEY))
                .unwrap_or_default()
        })
    }

    /// Mutates the [`PlotFrameCapture`] stored on `ctx` in place.
    pub fn with_mut<R>(ctx: &Context, f: impl FnOnce(&mut Self) -> R) -> R {
        ctx.data_mut(|d| {
            let state: &mut Self =
                d.get_temp_mut_or_default(Id::unique(WORKBENCH_FRAME_CAPTURE_KEY));
            f(state)
        })
    }
}

/// Per-context workbench host services injected by the embedding application.
#[derive(Clone, Default)]
pub struct PlotHostServices {
    /// Optional application-level custom curve-fit formula compiler callback.
    pub custom_fit_callback: Option<CustomFitCallback>,
}

impl PlotHostServices {
    /// Reads the [`PlotHostServices`] stored on `ctx`.
    #[must_use]
    pub fn load(ctx: &Context) -> Self {
        ctx.data(|d| {
            d.get_temp::<Self>(Id::unique(WORKBENCH_HOST_SERVICES_KEY))
                .unwrap_or_default()
        })
    }

    /// Mutates the [`PlotHostServices`] stored on `ctx` in place.
    pub fn with_mut<R>(ctx: &Context, f: impl FnOnce(&mut Self) -> R) -> R {
        ctx.data_mut(|d| {
            let state: &mut Self =
                d.get_temp_mut_or_default(Id::unique(WORKBENCH_HOST_SERVICES_KEY));
            f(state)
        })
    }
}
