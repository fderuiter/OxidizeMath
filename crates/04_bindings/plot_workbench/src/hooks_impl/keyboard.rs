//! Keyboard dataset navigation and accessible series extraction helpers for plot hooks.

use egui::{Color32, Context, Id, Ui};
use egui_plot::{
    PlotItem, PlotPoint, SharedPoints,
    commands::{CommandRegistryData, CommandTrigger},
    emit_plot_live_message,
    format::{format_readout_value, format_world_coord},
    hooks::FocusedPlotPoint,
};

use crate::{sidecar_3d::Plot3DSeriesSidecar, state::AccessState};

/// Collects non-companion series with shared points and colors for keyboard navigation and tables.
pub(crate) fn collect_shared_accessible_datasets(
    items: &[Box<dyn PlotItem + '_>],
    cached_points: &[SharedPoints],
) -> Vec<(String, SharedPoints, Color32)> {
    items
        .iter()
        .enumerate()
        .filter(|(_, item)| !item.is_companion_visual_only())
        .map(|(idx, item)| {
            let pts = match cached_points.get(idx).filter(|p| !p.is_empty()) {
                Some(shared) => shared.clone(),
                None if item.line_segments().is_some() => SharedPoints::from(item.extract_points()),
                None => item.extract_shared_points(),
            };
            (item.name().to_owned(), pts, item.color())
        })
        .collect()
}

/// Collects non-companion series into owned `Vec<[f64; 2]>` datasets for CSV/JSON/image export.
pub(crate) fn collect_export_datasets(
    items: &[Box<dyn PlotItem + '_>],
    cached_points: &[SharedPoints],
) -> Vec<(String, Vec<[f64; 2]>)> {
    items
        .iter()
        .enumerate()
        .filter(|(_, item)| !item.is_companion_visual_only())
        .filter_map(|(idx, item)| {
            let pts = match cached_points.get(idx).filter(|p| !p.is_empty()) {
                Some(shared) => shared.to_vec(),
                None => item.extract_points(),
            };
            (!pts.is_empty()).then(|| (item.name().to_owned(), pts))
        })
        .collect()
}

/// Registers arrow-key dataset and point navigation commands in the command palette.
pub(crate) fn register_plot_dataset_commands(
    ctx: &Context,
    items: &[Box<dyn PlotItem + '_>],
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
    focused_item: usize,
) {
    let has_series = sidecar_3d.filter(|s| !s.series().is_empty()).is_some() || !items.is_empty();
    if !has_series {
        return;
    }
    CommandRegistryData::register(
        ctx,
        "Next Dataset",
        "Navigate to the next dataset",
        CommandTrigger::Key(egui::Key::ArrowDown),
        false,
        "Plot Accessibility",
    );
    CommandRegistryData::register(
        ctx,
        "Previous Dataset",
        "Navigate to the previous dataset",
        CommandTrigger::Key(egui::Key::ArrowUp),
        false,
        "Plot Accessibility",
    );
    let focused_has_points = if let Some(sidecar) = sidecar_3d.filter(|s| !s.series().is_empty()) {
        sidecar
            .series()
            .get(focused_item)
            .or_else(|| sidecar.series().first())
            .is_some_and(|s| !s.projected.is_empty())
    } else {
        items
            .get(focused_item)
            .or_else(|| items.first())
            .is_some_and(|it| it.has_any_points())
    };
    if focused_has_points {
        CommandRegistryData::register(
            ctx,
            "Next Point",
            "Navigate to the next point in the dataset",
            CommandTrigger::Key(egui::Key::ArrowRight),
            false,
            "Plot Accessibility",
        );
        CommandRegistryData::register(
            ctx,
            "Previous Point",
            "Navigate to the previous point in the dataset",
            CommandTrigger::Key(egui::Key::ArrowLeft),
            false,
            "Plot Accessibility",
        );
    }
}

/// Handles Up/Down dataset switching and Left/Right point stepping on a focused plot.
pub(crate) fn handle_focused_plot_dataset_keys(
    ui: &Ui,
    accessible_datasets: &[(String, SharedPoints, Color32)],
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
    access_state: &mut AccessState,
) {
    let num_items = accessible_datasets.len();
    let has_dispatch = CommandRegistryData::has_pending_dispatch(ui.ctx(), "Plot Accessibility");
    if num_items == 0
        || (!has_dispatch
            && ui.input(|i| {
                i.modifiers.shift || i.modifiers.alt || i.modifiers.ctrl || i.modifiers.command
            }))
    {
        return;
    }

    let mut changed = step_focused_dataset_index(ui, num_items, access_state);
    if let Some((_, pts, _)) = accessible_datasets.get(access_state.focused_item)
        && !pts.is_empty()
    {
        changed |= step_focused_point_index(ui, pts.len(), &mut access_state.focused_point);
    }
    if changed {
        access_state.focused_poi = None;
        announce_focused_dataset_point(
            ui.ctx(),
            accessible_datasets,
            sidecar_3d,
            access_state.focused_item,
            access_state.focused_point,
        );
    }
}

fn step_focused_dataset_index(ui: &Ui, num_items: usize, access_state: &mut AccessState) -> bool {
    let mut changed = false;
    if CommandRegistryData::register_and_check(
        ui.ctx(),
        "Next Dataset",
        "Navigate to the next dataset",
        CommandTrigger::Key(egui::Key::ArrowDown),
        false,
        "Plot Accessibility",
        Some(ui),
        None,
    ) && access_state.focused_item + 1 < num_items
    {
        access_state.focused_item += 1;
        access_state.focused_point = 0;
        changed = true;
    }
    if CommandRegistryData::register_and_check(
        ui.ctx(),
        "Previous Dataset",
        "Navigate to the previous dataset",
        CommandTrigger::Key(egui::Key::ArrowUp),
        false,
        "Plot Accessibility",
        Some(ui),
        None,
    ) && access_state.focused_item > 0
    {
        access_state.focused_item -= 1;
        access_state.focused_point = 0;
        changed = true;
    }
    changed
}

fn step_focused_point_index(ui: &Ui, num_pts: usize, focused_point: &mut usize) -> bool {
    let mut changed = false;
    if CommandRegistryData::register_and_check(
        ui.ctx(),
        "Next Point",
        "Navigate to the next point in the dataset",
        CommandTrigger::Key(egui::Key::ArrowRight),
        false,
        "Plot Accessibility",
        Some(ui),
        None,
    ) && *focused_point + 1 < num_pts
    {
        *focused_point += 1;
        changed = true;
    }
    if CommandRegistryData::register_and_check(
        ui.ctx(),
        "Previous Point",
        "Navigate to the previous point in the dataset",
        CommandTrigger::Key(egui::Key::ArrowLeft),
        false,
        "Plot Accessibility",
        Some(ui),
        None,
    ) && *focused_point > 0
    {
        *focused_point -= 1;
        changed = true;
    }
    changed
}

fn announce_focused_dataset_point(
    ctx: &Context,
    accessible_datasets: &[(String, SharedPoints, Color32)],
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
    focused_item: usize,
    focused_point: usize,
) {
    if let Some((name, w)) = sidecar_3d
        .and_then(|s| s.series().get(focused_item))
        .and_then(|s| s.world.get(focused_point).map(|w| (&s.name, *w)))
    {
        let x_str = format_world_coord(w[0]);
        let y_str = format_world_coord(w[1]);
        let z_str = format_world_coord(w[2]);
        emit_plot_live_message(
            ctx,
            format!("Dataset {name}, Point X: {x_str}, Y: {y_str}, Z: {z_str}"),
            false,
        );
    } else if let Some((name, pts, _)) = accessible_datasets.get(focused_item)
        && let Some(p) = pts.get(focused_point)
    {
        let x_str = format_readout_value(p[0], 4, 4);
        let y_str = format_readout_value(p[1], 4, 4);
        emit_plot_live_message(
            ctx,
            format!("Dataset {name}, Point X: {x_str}, Y: {y_str}"),
            false,
        );
    }
}

/// Resolves the currently keyboard-focused data point from accessible datasets.
pub(crate) fn resolve_focused_plot_point<'a>(
    items: &[Box<dyn PlotItem + 'a>],
    accessible_datasets: &[(String, SharedPoints, Color32)],
    sidecar_3d: Option<&Plot3DSeriesSidecar>,
    access_state: &mut AccessState,
) -> Option<FocusedPlotPoint> {
    if accessible_datasets.is_empty() {
        return None;
    }
    if access_state.focused_item >= accessible_datasets.len() {
        access_state.focused_item = 0;
    }
    let (_, pts, _) = accessible_datasets.get(access_state.focused_item)?;
    if pts.is_empty() {
        let fallback_idx = accessible_datasets
            .iter()
            .position(|(_, p, _)| !p.is_empty())?;
        access_state.focused_item = fallback_idx;
        access_state.focused_point = 0;
    }
    let (name, pts, color) = accessible_datasets.get(access_state.focused_item)?;
    if access_state.focused_point >= pts.len() {
        access_state.focused_point = pts.len().saturating_sub(1);
    }
    let pt = *pts.get(access_state.focused_point)?;
    let world_point = sidecar_3d
        .and_then(|s| s.series().get(access_state.focused_item))
        .and_then(|s| s.world.get(access_state.focused_point).copied());
    let item_id = items
        .get(access_state.focused_item)
        .map_or_else(|| Id::unique(name.as_str()), |it| it.id());
    Some(FocusedPlotPoint {
        item_id,
        series_name: name.clone(),
        point: PlotPoint::new(pt[0], pt[1]),
        world_point,
        color: *color,
    })
}
