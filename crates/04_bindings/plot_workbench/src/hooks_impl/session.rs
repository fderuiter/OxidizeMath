//! Per-frame workbench session state and pre-paint lifecycle orchestration.

use std::any::Any;
use std::hash::{Hash as _, Hasher as _};
use std::sync::Arc;

use egui::{Color32, Id, Ui};
use egui_plot::{
    PlotItem, PlotMemory, SharedPoints,
    commands::CommandRegistryData,
    hooks::{AfterLegendParams, FocusedPlotPoint, PrepareItemsParams, PreparedSessionOutput},
};

use crate::{
    a11y::{self, PointTooltipState},
    callout_interaction,
    fit_overlay::{self, DispatchedPlotUiAction, FitInjectionContext, FitOverlayStatus},
    hooks_impl::keyboard,
    poi::{self, CriticalPoint},
    runtime_cache::{CachedItemSeries, PlotRuntimeCache},
    sidecar_3d::{self, Plot3DSeriesSidecar},
    state::AccessState,
};

/// Opaque per-frame session state threaded across [`egui_plot::hooks::PlotChromeHooks`] phases.
pub(crate) struct WorkbenchFrameSession {
    pub(crate) access_state: AccessState,
    pub(crate) persisted_tooltip: Option<PointTooltipState>,
    pub(crate) item_shared_points: Vec<SharedPoints>,
    pub(crate) base_series_for_menu: Vec<CachedItemSeries>,
    pub(crate) fit_status: FitOverlayStatus,
    pub(crate) critical_points: Arc<[CriticalPoint]>,
    pub(crate) items_hash: u64,
    pub(crate) lazy_accessible_datasets: Option<Vec<(String, SharedPoints, Color32)>>,
}

/// Downcasts an opaque 3D sidecar reference into [`Plot3DSeriesSidecar`].
pub(crate) fn downcast_sidecar(
    sidecar: Option<&(dyn Any + Send + Sync)>,
) -> Option<&Plot3DSeriesSidecar> {
    sidecar.and_then(|any| any.downcast_ref::<Plot3DSeriesSidecar>())
}

/// Peeks the [`PlotRuntimeCache`] stored inside [`PlotMemory`], if initialized.
pub(crate) fn peek_runtime_cache(mem: &PlotMemory) -> Option<&PlotRuntimeCache> {
    mem.runtime_cache_slot()
        .and_then(|any| any.downcast_ref::<PlotRuntimeCache>())
}

/// Mutably accesses the [`PlotRuntimeCache`] stored inside [`PlotMemory`], initializing or
/// detaching via copy-on-write as needed.
pub(crate) fn with_runtime_cache_mut<R>(
    mem: &mut PlotMemory,
    f: impl FnOnce(&mut PlotRuntimeCache) -> R,
) -> R {
    let slot = mem.runtime_cache_slot_mut();
    let needs_init = slot
        .as_deref()
        .and_then(|any| any.downcast_ref::<PlotRuntimeCache>())
        .is_none();
    if needs_init {
        *slot = Some(Arc::new(PlotRuntimeCache::default()));
    }
    let arc = slot.as_mut().expect("runtime cache slot initialized");
    if Arc::get_mut(arc).is_none() {
        let cloned = arc
            .downcast_ref::<PlotRuntimeCache>()
            .cloned()
            .unwrap_or_default();
        *arc = Arc::new(cloned);
    }
    let cache = Arc::get_mut(arc)
        .expect("runtime cache uniquely owned")
        .downcast_mut::<PlotRuntimeCache>()
        .expect("runtime cache type verified");
    f(cache)
}

fn load_frame_access_state(ui: &mut Ui, plot_id: Id, mem: &PlotMemory) -> AccessState {
    let mut access_state = ui
        .data_mut(|d| d.get_temp::<AccessState>(plot_id))
        .unwrap_or_else(|| AccessState {
            show_settings_modal: mem.show_settings_modal,
            log_x: mem.log_x,
            log_y: mem.log_y,
            grid_density: mem.grid_density,
            show_x_labels: mem.show_x_labels,
            show_y_labels: mem.show_y_labels,
            show_hover: mem.show_hover,
            clamp_grid: mem.clamp_grid,
            ..Default::default()
        });
    access_state.log_x = mem.log_x;
    access_state.log_y = mem.log_y;
    access_state.show_x_labels = mem.show_x_labels;
    access_state.show_y_labels = mem.show_y_labels;
    access_state.show_hover = mem.show_hover;
    access_state
}

fn apply_dispatched_ui_actions(
    ui: &Ui,
    allow_2d_analysis: bool,
    scene_3d_mode: bool,
    mem: &mut PlotMemory,
    access_state: &mut AccessState,
) {
    let Some(ui_action) = fit_overlay::take_dispatched_plot_ui_action(ui.ctx()) else {
        return;
    };
    match ui_action {
        DispatchedPlotUiAction::SetFit(Some(ft)) if allow_2d_analysis => {
            access_state.fit_model = Some(ft);
            access_state.show_fit_overlay = true;
        }
        DispatchedPlotUiAction::SetFit(None) => {
            access_state.fit_model = None;
            access_state.show_fit_overlay = false;
        }
        DispatchedPlotUiAction::ToggleFitResiduals if allow_2d_analysis => {
            access_state.show_fit_residuals = !access_state.show_fit_residuals;
        }
        DispatchedPlotUiAction::ToggleDataTable => {
            access_state.show_table = !access_state.show_table;
        }
        DispatchedPlotUiAction::OpenPlotSettings if !scene_3d_mode => {
            access_state.show_settings_modal = true;
            mem.show_settings_modal = true;
        }
        _ => {}
    }
    ui.ctx().request_repaint();
}

/// Prepares the per-frame workbench session, injecting curve-fit items when active.
pub(crate) fn prepare_session<'a>(
    ui: &mut Ui,
    params: &PrepareItemsParams<'_>,
    mem: &mut PlotMemory,
    items: &mut Vec<Box<dyn PlotItem + 'a>>,
) -> PreparedSessionOutput {
    let sidecar_3d = downcast_sidecar(params.sidecar_3d);
    let persisted_tooltip = if params.allow_2d_analysis || sidecar_3d.is_some() {
        a11y::preprocess_point_tooltip_frame(
            params.response,
            params.response.hovered() || params.response.has_focus(),
        )
    } else {
        None
    };

    let mut access_state = load_frame_access_state(ui, params.plot_id, mem);
    apply_dispatched_ui_actions(
        ui,
        params.allow_2d_analysis,
        params.scene_3d_mode,
        mem,
        &mut access_state,
    );
    if params.scene_3d_mode {
        access_state.log_x = false;
        access_state.log_y = false;
        access_state.show_settings_modal = false;
    }
    if !params.allow_2d_analysis {
        access_state.show_add_callout_modal = false;
        access_state.show_edit_callout_modal = false;
        access_state.focused_poi = None;
        with_runtime_cache_mut(mem, PlotRuntimeCache::clear_fit);
    }
    if let Some(sidecar) = sidecar_3d {
        sidecar_3d::append_last_plot_sidecar_3d(ui.ctx(), sidecar);
    }

    let (item_shared_points, base_series_for_menu, fit_status) =
        resolve_series_and_fit(ui, params.allow_2d_analysis, mem, items, &mut access_state);

    let has_persisted_tooltip = persisted_tooltip.is_some();
    let has_focused_poi = params.allow_2d_analysis
        && params.response.has_focus()
        && access_state.focused_poi.is_some();

    let session = WorkbenchFrameSession {
        access_state,
        persisted_tooltip,
        item_shared_points,
        base_series_for_menu,
        fit_status,
        critical_points: Arc::from(&[][..]),
        items_hash: 0,
        lazy_accessible_datasets: None,
    };
    PreparedSessionOutput {
        session: Box::new(session),
        has_persisted_tooltip,
        has_focused_poi,
    }
}

fn resolve_series_and_fit<'a>(
    ui: &Ui,
    allow_2d_analysis: bool,
    mem: &mut PlotMemory,
    items: &mut Vec<Box<dyn PlotItem + 'a>>,
    access_state: &mut AccessState,
) -> (Vec<SharedPoints>, Vec<CachedItemSeries>, FitOverlayStatus) {
    if !allow_2d_analysis {
        access_state.last_fit_error_announced = None;
        return (Vec::new(), Vec::new(), FitOverlayStatus::Inactive);
    }
    let base_count = items.len();
    let mut item_shared_points = Vec::with_capacity(base_count + 2);
    let mut base_series_for_menu = Vec::new();
    let transform = mem.transform();
    let log_x = mem.log_x;
    let log_y = mem.log_y;
    let hidden_items = mem.hidden_items.clone();

    let fit_status = with_runtime_cache_mut(mem, |cache| {
        let resolved = cache.resolve_base_series(items);
        for entry in resolved {
            item_shared_points.push(entry.points.clone());
            if !entry.companion_visual_only && !hidden_items.contains(&entry.id) {
                base_series_for_menu.push(entry.clone());
            }
        }
        if access_state.fit_model.is_some() {
            let ctx = FitInjectionContext {
                base_series: &base_series_for_menu,
                transform: &transform,
                log_x,
                log_y,
            };
            fit_overlay::compute_and_inject_fit_items(ui, items, &ctx, cache, access_state)
        } else {
            access_state.custom_fit_error = None;
            access_state.last_fit_error_announced = None;
            cache.clear_fit();
            FitOverlayStatus::Inactive
        }
    });

    for item in &items[base_count..] {
        item_shared_points.push(item.extract_shared_points());
    }
    (item_shared_points, base_series_for_menu, fit_status)
}

/// Resolves critical points and runs dataset/POI/callout keyboard navigation after legend filtering.
pub(crate) fn run_after_legend_filter(
    ui: &mut Ui,
    session: &mut WorkbenchFrameSession,
    params: &AfterLegendParams<'_>,
    mem: &mut PlotMemory,
    items: &[Box<dyn PlotItem + '_>],
) -> Option<FocusedPlotPoint> {
    let sidecar_3d = downcast_sidecar(params.sidecar_3d);
    session.items_hash = hash_plot_items(items);
    session.critical_points = if !params.allow_2d_analysis {
        Arc::from(&[][..])
    } else {
        with_runtime_cache_mut(mem, |cache| {
            cache.resolve_critical_points(items, &session.item_shared_points, params.transform)
        })
    };

    register_navigation_commands(ui, session, params, mem, items, sidecar_3d);

    let has_a11y_dispatch =
        CommandRegistryData::has_pending_dispatch(ui.ctx(), "Plot Accessibility");
    if has_a11y_dispatch {
        params.response.request_focus();
    }
    let focused_or_dispatched = params.response.has_focus() || has_a11y_dispatch;
    session.lazy_accessible_datasets = (focused_or_dispatched || session.access_state.show_table)
        .then(|| build_accessible_datasets(items, &session.item_shared_points, sidecar_3d));

    dispatch_focus_keyboard_navigation(
        ui,
        session,
        params.allow_2d_analysis,
        focused_or_dispatched,
        sidecar_3d,
        mem,
    );

    if params.response.has_focus() && session.access_state.focused_poi.is_none() {
        session.lazy_accessible_datasets.as_ref().and_then(|ds| {
            keyboard::resolve_focused_plot_point(items, ds, sidecar_3d, &mut session.access_state)
        })
    } else {
        None
    }
}

fn register_navigation_commands(
    ui: &Ui,
    session: &mut WorkbenchFrameSession,
    params: &AfterLegendParams<'_>,
    mem: &PlotMemory,
    items: &[Box<dyn PlotItem + '_>],
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
) {
    keyboard::register_plot_dataset_commands(
        ui.ctx(),
        items,
        sidecar_3d,
        session.access_state.focused_item,
    );
    if !session.critical_points.is_empty() {
        CommandRegistryData::register_poi_navigation(ui.ctx());
    }
    if params.allow_2d_analysis {
        CommandRegistryData::register_callout_commands(
            ui.ctx(),
            !session.critical_points.is_empty(),
            !mem.callouts.is_empty(),
        );
    } else {
        session.access_state.focused_callout = None;
    }
}

fn build_accessible_datasets(
    items: &[Box<dyn PlotItem + '_>],
    item_shared_points: &[SharedPoints],
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
) -> Vec<(String, SharedPoints, Color32)> {
    if let Some(sidecar) = sidecar_3d {
        let ds = sidecar.accessible_shared_datasets_2d();
        if !ds.is_empty() {
            return ds;
        }
    }
    keyboard::collect_shared_accessible_datasets(items, item_shared_points)
}

fn dispatch_focus_keyboard_navigation(
    ui: &Ui,
    session: &mut WorkbenchFrameSession,
    allow_2d_analysis: bool,
    focused_or_dispatched: bool,
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
    mem: &mut PlotMemory,
) {
    if focused_or_dispatched {
        if allow_2d_analysis {
            let poi_step =
                egui_plot::commands::CommandRegistryData::check_poi_navigation_step(ui.ctx(), ui);
            poi::handle_focused_plot_poi_keys(
                ui,
                &session.critical_points,
                &mut session.access_state.focused_poi,
                poi_step,
            );
            callout_interaction::handle_focused_plot_callout_keys(
                ui,
                &session.critical_points,
                session.lazy_accessible_datasets.as_deref(),
                mem,
                &mut session.access_state,
            );
        }
        if let Some(ref ds) = session.lazy_accessible_datasets {
            keyboard::handle_focused_plot_dataset_keys(
                ui,
                ds,
                sidecar_3d,
                &mut session.access_state,
            );
        }
    } else {
        if session
            .access_state
            .focused_poi
            .is_some_and(|idx| idx >= session.critical_points.len())
        {
            session.access_state.focused_poi = None;
        }
        callout_interaction::clamp_focused_callout(&mut session.access_state, mem.callouts.len());
    }
}

fn hash_plot_items(items: &[Box<dyn PlotItem + '_>]) -> u64 {
    let mut hasher = ahash::AHasher::default();
    items.len().hash(&mut hasher);
    for item in items {
        item.id().hash(&mut hasher);
        item.name().hash(&mut hasher);
    }
    hasher.finish()
}
