//! `egui::Context`-scoped plot frame capture and host service registries.
//!
//! Replaces process-global `static` and `thread_local!` side-channels with typed
//! [`PlotFrameCapture`] and [`PlotHostServices`] structs stored in `egui::Context`
//! temporary data so multi-pane and multi-context workbenches remain isolated and deterministic.

use std::collections::HashMap;
use std::hash::{Hash as _, Hasher as _};
use std::sync::Arc;

use egui::{Context, Id};

use crate::DeferredDatasetEntry;
use crate::hooks::{NoopPlotChromeHooks, PlotChromeHooks};
use crate::items::SharedPoints;
use crate::memory::CanvasCallout;

const PLOT_FRAME_CAPTURE_KEY: &str = "EGUI_PLOT_FRAME_CAPTURE";
const PLOT_HOST_SERVICES_KEY: &str = "EGUI_PLOT_HOST_SERVICES";
const ACTION_ANNOUNCEMENT_ACTIVE_KEY: &str = "PLOT_ACTION_ANNOUNCEMENT_ACTIVE";

/// Callback signature invoked whenever `egui_plot` dispatches a polite or assertive live announcement.
pub type PlotLiveRegionAnnouncer = fn(&Context, &str, bool);

/// Per-`egui::Context` capture of plot datasets and pending canvas callouts for the active frame.
#[derive(Clone, Default)]
pub struct PlotFrameCapture {
    /// Deferred 2D plot datasets captured during the active frame.
    pub(crate) datasets: Vec<DeferredDatasetEntry>,
    /// Non-zero fingerprint hash when datasets were captured (`0` when empty).
    pub(crate) datasets_hash: u64,
    /// Pending canvas callouts queued per plot widget ID.
    pub(crate) pending_callouts: HashMap<Id, Vec<CanvasCallout>>,
}

/// Per-`egui::Context` host services (live-region announcer and workbench chrome hooks).
#[derive(Clone, Default)]
pub struct PlotHostServices {
    /// Optional application-level live-region announcer callback.
    pub(crate) live_announcer: Option<PlotLiveRegionAnnouncer>,
    /// Optional workbench [`PlotChromeHooks`] implementation.
    pub(crate) chrome_hooks: Option<Arc<dyn PlotChromeHooks>>,
}

/// Registers an application-level live-region announcer callback on `ctx`.
pub fn set_live_region_announcer(ctx: &Context, announcer: PlotLiveRegionAnnouncer) {
    ctx.data_mut(|d| {
        let services =
            d.get_temp_mut_or_default::<PlotHostServices>(Id::new(PLOT_HOST_SERVICES_KEY));
        services.live_announcer = Some(announcer);
    });
}

/// Clears any registered live-region announcer callback on `ctx`.
pub fn clear_live_region_announcer(ctx: &Context) {
    ctx.data_mut(|d| {
        if let Some(services) = d
            .get_temp_mut_or_default::<PlotHostServices>(Id::new(PLOT_HOST_SERVICES_KEY))
            .live_announcer
            .take()
        {
            let _ = services;
        }
    });
}

/// Installs a [`PlotChromeHooks`] implementation scoped to `ctx`.
pub fn register_plot_chrome_hooks(ctx: &Context, hooks: Arc<dyn PlotChromeHooks>) {
    ctx.data_mut(|d| {
        let services =
            d.get_temp_mut_or_default::<PlotHostServices>(Id::new(PLOT_HOST_SERVICES_KEY));
        services.chrome_hooks = Some(hooks);
    });
}

/// Returns `true` if a [`PlotChromeHooks`] implementation is currently installed on `ctx`.
#[must_use]
pub fn has_plot_chrome_hooks(ctx: &Context) -> bool {
    ctx.data(|d| {
        d.get_temp::<PlotHostServices>(Id::new(PLOT_HOST_SERVICES_KEY))
            .is_some_and(|services| services.chrome_hooks.is_some())
    })
}

/// Returns the [`PlotChromeHooks`] installed on `ctx`, or [`NoopPlotChromeHooks`] if none is set.
#[must_use]
pub fn plot_chrome_hooks(ctx: &Context) -> Arc<dyn PlotChromeHooks> {
    ctx.data(|d| {
        d.get_temp::<PlotHostServices>(Id::new(PLOT_HOST_SERVICES_KEY))
            .and_then(|services| services.chrome_hooks)
    })
    .unwrap_or_else(|| Arc::new(NoopPlotChromeHooks))
}

/// Marks whether an explicit plot action live announcement was emitted in the current frame.
pub fn set_action_announcement_active(ctx: &Context, active: bool) {
    ctx.data_mut(|d| d.insert_temp(Id::new(ACTION_ANNOUNCEMENT_ACTIVE_KEY), active));
}

/// Returns `true` if an explicit plot action live announcement is active in the current frame.
#[must_use]
pub fn is_action_announcement_active(ctx: &Context) -> bool {
    ctx.data(|d| {
        d.get_temp::<bool>(Id::new(ACTION_ANNOUNCEMENT_ACTIVE_KEY))
            .unwrap_or(false)
    })
}

fn active_live_announcer(ctx: &Context) -> Option<PlotLiveRegionAnnouncer> {
    ctx.data(|d| {
        d.get_temp::<PlotHostServices>(Id::new(PLOT_HOST_SERVICES_KEY))
            .and_then(|services| services.live_announcer)
    })
}

/// Dispatches a polite (`assertive = false`) or assertive (`assertive = true`) plot live message.
pub fn emit_plot_live_message(ctx: &Context, message: String, assertive: bool) {
    set_action_announcement_active(ctx, true);
    if let Some(callback) = active_live_announcer(ctx) {
        callback(ctx, &message, assertive);
    } else {
        let key = if assertive {
            "aria_live_assertive_message"
        } else {
            "aria_live_message"
        };
        ctx.data_mut(|d| d.insert_temp(Id::new(key), message));
    }
}

/// Dispatches a polite tooltip live announcement without clobbering the action-announcement flag.
pub fn emit_plot_tooltip_message(ctx: &Context, message: String) {
    let prev = is_action_announcement_active(ctx);
    if let Some(callback) = active_live_announcer(ctx) {
        callback(ctx, &message, false);
    } else {
        ctx.data_mut(|d| d.insert_temp(Id::new("aria_live_message"), message));
    }
    set_action_announcement_active(ctx, prev);
}

/// Clears the `egui::Context`-scoped record of plot datasets for the active frame.
pub fn clear_last_plot_datasets(ctx: &Context) {
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
        capture.datasets.clear();
        capture.datasets_hash = 0;
    });
    plot_chrome_hooks(ctx).clear_frame_captures(ctx);
}

fn mix_shared_dataset(hasher: &mut ahash::AHasher, name: &str, pts: &SharedPoints) {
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

/// Appends shared datasets captured from an `egui_plot::Plot` widget without cloning coordinate slices.
pub fn append_last_plot_shared_datasets(ctx: &Context, datasets: &[(String, SharedPoints)]) {
    if datasets.is_empty() {
        return;
    }
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
        let mut hasher = ahash::AHasher::default();
        capture.datasets_hash.hash(&mut hasher);
        for (name, pts) in datasets {
            mix_shared_dataset(&mut hasher, name, pts);
            capture.datasets.push(DeferredDatasetEntry::SharedCoords {
                name: name.clone(),
                points: pts.clone(),
            });
        }
        capture.datasets_hash = hasher.finish().max(1);
    });
}

/// Appends datasets captured from an `egui_plot::Plot` widget.
pub fn append_last_plot_datasets(ctx: &Context, datasets: &[(String, Vec<[f64; 2]>)]) {
    if datasets.is_empty() {
        return;
    }
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
        let mut hasher = ahash::AHasher::default();
        capture.datasets_hash.hash(&mut hasher);
        for (name, pts) in datasets {
            let shared = SharedPoints::from_slice(pts);
            mix_shared_dataset(&mut hasher, name, &shared);
            capture.datasets.push(DeferredDatasetEntry::SharedCoords {
                name: name.clone(),
                points: shared,
            });
        }
        capture.datasets_hash = hasher.finish().max(1);
    });
}

/// Appends deferred plot datasets captured during a plot render pass.
#[doc(hidden)]
pub fn append_deferred_plot_datasets(
    ctx: &Context,
    entries: Vec<DeferredDatasetEntry>,
    hash_mix: u64,
) {
    if entries.is_empty() {
        return;
    }
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
        let mut hasher = ahash::AHasher::default();
        capture.datasets_hash.hash(&mut hasher);
        hash_mix.hash(&mut hasher);
        entries.len().hash(&mut hasher);
        capture.datasets.extend(entries);
        capture.datasets_hash = hasher.finish().max(1);
    });
}

/// Returns a non-zero fingerprint when datasets were captured in the active frame (`0` if empty).
#[must_use]
pub fn last_plot_capture_hash(ctx: &Context) -> u64 {
    ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY))
            .datasets_hash
    })
}

/// Checks captured plot datasets for non-finite coordinates without cloning point buffers.
///
/// # Errors
/// Returns `Err((series_name, axis, index, bad_value))` if any captured point contains `NaN` or `Inf`.
pub fn check_last_plot_datasets_finite(ctx: &Context) -> Result<bool, (String, char, usize, f64)> {
    check_last_plot_datasets_finite_skipping(ctx, &[])
}

/// Checks captured plot datasets for non-finite coordinates without cloning point buffers,
/// skipping any [`SharedPoints`] entry whose underlying `Arc` pointer matches `already_verified`.
///
/// # Errors
/// Returns `Err((series_name, axis, index, bad_value))` if any captured point contains `NaN` or `Inf`.
pub fn check_last_plot_datasets_finite_skipping(
    ctx: &Context,
    already_verified: &[(String, SharedPoints)],
) -> Result<bool, (String, char, usize, f64)> {
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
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
    })
}

/// Retrieves all shared plot datasets captured across `egui_plot::Plot` widgets in `ctx`.
#[must_use]
pub fn get_last_plot_shared_datasets(ctx: &Context) -> Vec<(String, SharedPoints)> {
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
        capture
            .datasets
            .iter()
            .map(DeferredDatasetEntry::materialize_shared)
            .collect()
    })
}

/// Retrieves all plot datasets captured across `egui_plot::Plot` widgets in `ctx`.
#[must_use]
pub fn get_last_plot_datasets(ctx: &Context) -> Vec<(String, Vec<[f64; 2]>)> {
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
        capture
            .datasets
            .iter()
            .map(DeferredDatasetEntry::materialize)
            .collect()
    })
}

/// Queues a callout created from canvas interactions for a specific plot inside `ctx`.
pub fn push_pending_callout(ctx: &Context, plot_id: Id, callout: CanvasCallout) {
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
        capture
            .pending_callouts
            .entry(plot_id)
            .or_default()
            .push(callout);
    });
}

/// Drains any pending canvas callouts created for a specific plot inside `ctx`.
#[must_use]
pub fn drain_pending_callouts(ctx: &Context, plot_id: Id) -> Vec<CanvasCallout> {
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
        capture
            .pending_callouts
            .remove(&plot_id)
            .unwrap_or_default()
    })
}

/// Clears all pending canvas callouts stored on `ctx`.
pub fn clear_pending_callouts(ctx: &Context) {
    ctx.data_mut(|d| {
        let capture =
            d.get_temp_mut_or_default::<PlotFrameCapture>(Id::new(PLOT_FRAME_CAPTURE_KEY));
        capture.pending_callouts.clear();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record_announcement(ctx: &Context, msg: &str, assertive: bool) {
        ctx.data_mut(|d| {
            d.get_temp_mut_or_default::<Vec<(String, bool)>>(Id::new("test_announce_log"))
                .push((msg.to_owned(), assertive));
        });
    }

    #[test]
    fn context_state_isolates_datasets_callouts_and_announcers_across_contexts() {
        let ctx_a = Context::default();
        let ctx_b = Context::default();
        let plot_id = Id::new("shared_plot_id");

        append_last_plot_datasets(&ctx_a, &[("A".to_owned(), vec![[0.0, 1.0]])]);
        append_last_plot_datasets(&ctx_b, &[("B".to_owned(), vec![[2.0, 3.0], [4.0, 5.0]])]);

        assert_eq!(get_last_plot_datasets(&ctx_a).len(), 1);
        assert_eq!(get_last_plot_datasets(&ctx_a)[0].0, "A");
        assert_eq!(get_last_plot_datasets(&ctx_b).len(), 1);
        assert_eq!(get_last_plot_datasets(&ctx_b)[0].0, "B");

        push_pending_callout(
            &ctx_a,
            plot_id,
            CanvasCallout {
                target_point: [0.0, 1.0],
                label_offset: [10.0, -10.0],
                text: "Callout A".to_owned(),
            },
        );
        assert!(drain_pending_callouts(&ctx_b, plot_id).is_empty());
        assert_eq!(drain_pending_callouts(&ctx_a, plot_id).len(), 1);

        set_live_region_announcer(&ctx_a, record_announcement);
        if let Some(announcer) = active_live_announcer(&ctx_a) {
            announcer(&ctx_a, "Hello A", false);
        }
        assert!(active_live_announcer(&ctx_b).is_none());

        let log_a = ctx_a
            .data(|d| d.get_temp::<Vec<(String, bool)>>(Id::new("test_announce_log")))
            .unwrap_or_default();
        let log_b = ctx_b
            .data(|d| d.get_temp::<Vec<(String, bool)>>(Id::new("test_announce_log")))
            .unwrap_or_default();
        assert_eq!(log_a, vec![("Hello A".to_owned(), false)]);
        assert!(log_b.is_empty());

        clear_last_plot_datasets(&ctx_a);
        assert!(get_last_plot_datasets(&ctx_a).is_empty());
        assert_eq!(get_last_plot_datasets(&ctx_b)[0].0, "B");
    }
}
