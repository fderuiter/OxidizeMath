//! `egui::Context`-scoped per-frame plot captures and host services.
//!
//! Replaces global `static` and `thread_local!` side-channels with typed structs
//! stored in [`egui::Context`] temporary memory so multi-pane layouts and parallel
//! headless tests remain isolated per context.

use std::collections::HashMap;
use std::hash::{Hash as _, Hasher as _};

use egui::{Context, Id};

use crate::{CanvasCallout, DeferredDatasetEntry, SharedPoints, hooks};

const PLOT_FRAME_CAPTURE_KEY: &str = "EGUI_PLOT_FRAME_CAPTURE";
const PLOT_HOST_SERVICES_KEY: &str = "EGUI_PLOT_HOST_SERVICES";
const ACTION_ANNOUNCEMENT_ACTIVE_KEY: &str = "PLOT_ACTION_ANNOUNCEMENT_ACTIVE";

/// Callback signature invoked whenever `egui_plot` dispatches a polite or assertive live announcement.
pub type PlotLiveRegionAnnouncer = fn(&Context, &str, bool);

/// Per-context plot dataset and canvas callout capture state for the active frame.
#[derive(Clone, Default)]
pub struct PlotFrameCapture {
    datasets: Vec<DeferredDatasetEntry>,
    capture_hash: u64,
    pending_callouts: HashMap<Id, Vec<CanvasCallout>>,
}

impl PlotFrameCapture {
    /// Returns the number of deferred dataset entries recorded in this capture.
    #[must_use]
    pub fn dataset_count(&self) -> usize {
        self.datasets.len()
    }

    /// Returns the non-zero fingerprint for the captured datasets (`0` when empty).
    #[must_use]
    pub const fn capture_hash(&self) -> u64 {
        self.capture_hash
    }

    /// Returns the number of plots currently holding queued canvas callouts.
    #[must_use]
    pub fn pending_callout_plot_count(&self) -> usize {
        self.pending_callouts.len()
    }

    /// Reads a snapshot of the [`PlotFrameCapture`] stored on `ctx`.
    #[must_use]
    pub fn load(ctx: &Context) -> Self {
        ctx.data(|d| {
            d.get_temp::<Self>(Id::unique(PLOT_FRAME_CAPTURE_KEY))
                .unwrap_or_default()
        })
    }

    /// Mutates the [`PlotFrameCapture`] stored on `ctx` in place.
    pub fn with_mut<R>(ctx: &Context, f: impl FnOnce(&mut Self) -> R) -> R {
        ctx.data_mut(|d| {
            let state: &mut Self = d.get_temp_mut_or_default(Id::unique(PLOT_FRAME_CAPTURE_KEY));
            f(state)
        })
    }
}

/// Per-context host service callbacks injected by the embedding GUI application.
#[derive(Clone, Default)]
pub struct PlotHostServices {
    /// Optional application-level live-region announcer callback.
    pub live_region_announcer: Option<PlotLiveRegionAnnouncer>,
}

impl PlotHostServices {
    /// Reads the [`PlotHostServices`] stored on `ctx`.
    #[must_use]
    pub fn load(ctx: &Context) -> Self {
        ctx.data(|d| {
            d.get_temp::<Self>(Id::unique(PLOT_HOST_SERVICES_KEY))
                .unwrap_or_default()
        })
    }

    /// Mutates the [`PlotHostServices`] stored on `ctx` in place.
    pub fn with_mut<R>(ctx: &Context, f: impl FnOnce(&mut Self) -> R) -> R {
        ctx.data_mut(|d| {
            let state: &mut Self = d.get_temp_mut_or_default(Id::unique(PLOT_HOST_SERVICES_KEY));
            f(state)
        })
    }
}

/// Registers an application-level live-region announcer callback on `ctx`.
pub fn set_live_region_announcer(ctx: &Context, announcer: PlotLiveRegionAnnouncer) {
    PlotHostServices::with_mut(ctx, |services| {
        services.live_region_announcer = Some(announcer);
    });
}

/// Returns the live-region announcer callback registered on `ctx`, if any.
#[must_use]
pub fn live_region_announcer(ctx: &Context) -> Option<PlotLiveRegionAnnouncer> {
    PlotHostServices::load(ctx).live_region_announcer
}

/// Marks whether an explicit plot action live announcement was emitted in the current frame.
pub fn set_action_announcement_active(ctx: &Context, active: bool) {
    ctx.data_mut(|d| d.insert_temp(Id::unique(ACTION_ANNOUNCEMENT_ACTIVE_KEY), active));
}

/// Returns `true` if an explicit plot action live announcement is active in the current frame.
#[must_use]
pub fn is_action_announcement_active(ctx: &Context) -> bool {
    ctx.data(|d| {
        d.get_temp::<bool>(Id::unique(ACTION_ANNOUNCEMENT_ACTIVE_KEY))
            .unwrap_or(false)
    })
}

/// Dispatches a polite (`assertive = false`) or assertive (`assertive = true`) plot live message.
pub fn emit_plot_live_message(ctx: &Context, message: String, assertive: bool) {
    set_action_announcement_active(ctx, true);
    if let Some(callback) = live_region_announcer(ctx) {
        callback(ctx, &message, assertive);
    } else {
        let key = if assertive {
            "aria_live_assertive_message"
        } else {
            "aria_live_message"
        };
        ctx.data_mut(|d| d.insert_temp(Id::unique(key), message));
    }
}

/// Dispatches a polite tooltip live announcement without clobbering the action-announcement flag.
pub fn emit_plot_tooltip_message(ctx: &Context, message: String) {
    let prev = is_action_announcement_active(ctx);
    if let Some(callback) = live_region_announcer(ctx) {
        callback(ctx, &message, false);
    } else {
        ctx.data_mut(|d| d.insert_temp(Id::unique("aria_live_message"), message));
    }
    set_action_announcement_active(ctx, prev);
}

/// Clears `egui::Context`-scoped plot dataset captures for the current frame.
pub fn clear_last_plot_datasets(ctx: &Context) {
    PlotFrameCapture::with_mut(ctx, |capture| {
        capture.datasets.clear();
        capture.capture_hash = 0;
    });
    hooks::plot_chrome_hooks().clear_frame_captures(ctx);
}

fn hash_shared_series(hasher: &mut ahash::AHasher, name: &str, pts: &SharedPoints) {
    name.hash(hasher);
    pts.len().hash(hasher);
    (pts.as_slice().as_ptr() as usize).hash(hasher);
    if let Some(first) = pts.first() {
        first[0].to_bits().hash(hasher);
        first[1].to_bits().hash(hasher);
    }
    if let Some(last) = pts.last() {
        last[0].to_bits().hash(hasher);
        last[1].to_bits().hash(hasher);
    }
}

/// Appends shared datasets captured from an `egui_plot::Plot` widget without cloning coordinates.
pub fn append_last_plot_shared_datasets(ctx: &Context, datasets: &[(String, SharedPoints)]) {
    if datasets.is_empty() {
        return;
    }
    PlotFrameCapture::with_mut(ctx, |capture| {
        let mut hasher = ahash::AHasher::default();
        capture.capture_hash.hash(&mut hasher);
        for (name, pts) in datasets {
            hash_shared_series(&mut hasher, name, pts);
            capture.datasets.push(DeferredDatasetEntry::SharedCoords {
                name: name.clone(),
                points: pts.clone(),
            });
        }
        capture.capture_hash = hasher.finish().max(1);
    });
}

/// Appends owned datasets captured from an `egui_plot::Plot` widget onto `ctx`.
pub fn append_last_plot_datasets(ctx: &Context, datasets: &[(String, Vec<[f64; 2]>)]) {
    if datasets.is_empty() {
        return;
    }
    PlotFrameCapture::with_mut(ctx, |capture| {
        let mut hasher = ahash::AHasher::default();
        capture.capture_hash.hash(&mut hasher);
        for (name, pts) in datasets {
            let shared = SharedPoints::from_slice(pts);
            hash_shared_series(&mut hasher, name, &shared);
            capture.datasets.push(DeferredDatasetEntry::SharedCoords {
                name: name.clone(),
                points: shared,
            });
        }
        capture.capture_hash = hasher.finish().max(1);
    });
}

/// Appends deferred dataset entries captured during plot rendering onto `ctx`.
#[doc(hidden)]
pub fn append_deferred_plot_datasets(
    ctx: &Context,
    entries: Vec<DeferredDatasetEntry>,
    hash_mix: u64,
) {
    if entries.is_empty() {
        return;
    }
    PlotFrameCapture::with_mut(ctx, |capture| {
        let mut hasher = ahash::AHasher::default();
        capture.capture_hash.hash(&mut hasher);
        hash_mix.hash(&mut hasher);
        entries.len().hash(&mut hasher);
        capture.datasets.extend(entries);
        capture.capture_hash = hasher.finish().max(1);
    });
}

/// Returns a non-zero fingerprint when datasets were captured in the active frame (`0` if empty).
#[must_use]
pub fn last_plot_capture_hash(ctx: &Context) -> u64 {
    PlotFrameCapture::load(ctx).capture_hash
}

/// Checks captured plot datasets on `ctx` for non-finite coordinates without cloning point buffers.
///
/// # Errors
/// Returns `Err((series_name, axis, index, bad_value))` when any coordinate is `NaN` or infinite.
pub fn check_last_plot_datasets_finite(ctx: &Context) -> Result<bool, (String, char, usize, f64)> {
    check_last_plot_datasets_finite_skipping(ctx, &[])
}

/// Checks captured plot datasets on `ctx` for non-finite coordinates without cloning point buffers,
/// skipping any [`SharedPoints`] entry whose underlying `Arc` pointer matches `already_verified`.
///
/// # Errors
/// Returns `Err((series_name, axis, index, bad_value))` when any coordinate is `NaN` or infinite.
pub fn check_last_plot_datasets_finite_skipping(
    ctx: &Context,
    already_verified: &[(String, SharedPoints)],
) -> Result<bool, (String, char, usize, f64)> {
    let capture = PlotFrameCapture::load(ctx);
    if capture.datasets.is_empty() {
        return Ok(false);
    }
    for entry in &capture.datasets {
        if let DeferredDatasetEntry::SharedCoords { points, .. } = entry
            && already_verified
                .iter()
                .any(|(_, valid)| points.ptr_eq(valid))
        {
            continue;
        }
        if let Err((name, axis, idx, bad)) = entry.check_finite() {
            return Err((name.to_owned(), axis, idx, bad));
        }
    }
    Ok(true)
}

/// Retrieves all shared plot datasets captured on `ctx` in the active frame.
#[must_use]
pub fn get_last_plot_shared_datasets(ctx: &Context) -> Vec<(String, SharedPoints)> {
    PlotFrameCapture::load(ctx)
        .datasets
        .iter()
        .map(DeferredDatasetEntry::materialize_shared)
        .collect()
}

/// Retrieves all plot datasets captured on `ctx` in the active frame.
#[must_use]
pub fn get_last_plot_datasets(ctx: &Context) -> Vec<(String, Vec<[f64; 2]>)> {
    PlotFrameCapture::load(ctx)
        .datasets
        .iter()
        .map(DeferredDatasetEntry::materialize)
        .collect()
}

/// Queues a callout created from canvas interactions for `plot_id` on `ctx`.
pub fn push_pending_callout(ctx: &Context, plot_id: Id, callout: CanvasCallout) {
    PlotFrameCapture::with_mut(ctx, |capture| {
        capture
            .pending_callouts
            .entry(plot_id)
            .or_default()
            .push(callout);
    });
}

/// Drains any pending canvas callouts created for `plot_id` on `ctx`.
#[must_use]
pub fn drain_pending_callouts(ctx: &Context, plot_id: Id) -> Vec<CanvasCallout> {
    PlotFrameCapture::with_mut(ctx, |capture| {
        capture
            .pending_callouts
            .remove(&plot_id)
            .unwrap_or_default()
    })
}

/// Clears all pending canvas callouts stored on `ctx`.
pub fn clear_pending_callouts(ctx: &Context) {
    PlotFrameCapture::with_mut(ctx, |capture| {
        capture.pending_callouts.clear();
    });
}
