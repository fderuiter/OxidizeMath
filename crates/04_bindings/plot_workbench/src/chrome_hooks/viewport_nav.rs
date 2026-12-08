//! Viewport and dataset keyboard navigation command registration and dispatch.

use egui::{Color32, Id, Ui, Vec2b};
use egui_plot::{
    FocusedPlotPoint, Plot3DSeriesSidecar, PlotItem, PlotPoint, SharedPoints,
    emit_plot_live_message, format_world_coord,
};

use crate::{
    chrome_hooks::AccessState,
    commands::{CommandRegistryData, CommandTrigger},
    format,
};

pub(super) fn register_plot_viewport_commands(
    ctx: &egui::Context,
    zoom_enabled: bool,
    pan_axes: Vec2b,
    reset_enabled: bool,
) {
    if zoom_enabled {
        for key in [egui::Key::Plus, egui::Key::Equals] {
            CommandRegistryData::register(
                ctx,
                "Zoom In",
                "Zoom into the plot canvas",
                CommandTrigger::Key(key),
                false,
                "Plot Viewport",
            );
        }
        CommandRegistryData::register(
            ctx,
            "Zoom Out",
            "Zoom out from the plot canvas",
            CommandTrigger::Key(egui::Key::Minus),
            false,
            "Plot Viewport",
        );
    }
    if reset_enabled {
        CommandRegistryData::register(
            ctx,
            "Reset Bounds",
            "Restore default plot bounds to fit all data",
            CommandTrigger::Key(egui::Key::Home),
            false,
            "Plot Viewport",
        );
    }
    register_plot_pan_commands(ctx, pan_axes);
}

fn register_plot_pan_commands(ctx: &egui::Context, pan_axes: Vec2b) {
    if pan_axes.x {
        for (name, desc, key) in [
            ("Pan Left", "Pan plot viewport left", egui::Key::ArrowLeft),
            (
                "Pan Right",
                "Pan plot viewport right",
                egui::Key::ArrowRight,
            ),
        ] {
            CommandRegistryData::register(
                ctx,
                name,
                desc,
                CommandTrigger::Shortcut(egui::Modifiers::SHIFT, key),
                false,
                "Plot Viewport",
            );
        }
    }
    if pan_axes.y {
        for (name, desc, key) in [
            ("Pan Up", "Pan plot viewport up", egui::Key::ArrowUp),
            ("Pan Down", "Pan plot viewport down", egui::Key::ArrowDown),
        ] {
            CommandRegistryData::register(
                ctx,
                name,
                desc,
                CommandTrigger::Shortcut(egui::Modifiers::SHIFT, key),
                false,
                "Plot Viewport",
            );
        }
    }
}

pub(super) fn check_viewport_key_command(ui: &Ui, name: &str, desc: &str, key: egui::Key) -> bool {
    CommandRegistryData::register_and_check(
        ui.ctx(),
        name,
        desc,
        CommandTrigger::Key(key),
        false,
        "Plot Viewport",
        crate::commands::CommandTarget {
            ui: Some(ui),
            response: None,
        },
    )
}

pub(super) fn check_pan_key_command(ui: &Ui, name: &str, desc: &str, key: egui::Key) -> bool {
    CommandRegistryData::register_and_check(
        ui.ctx(),
        name,
        desc,
        CommandTrigger::Shortcut(egui::Modifiers::SHIFT, key),
        false,
        "Plot Viewport",
        crate::commands::CommandTarget {
            ui: Some(ui),
            response: None,
        },
    )
}

pub(super) fn register_plot_dataset_commands_from_items(
    ctx: &egui::Context,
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

pub(super) fn handle_focused_plot_dataset_keys(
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

    let mut changed = false;
    if CommandRegistryData::register_and_check(
        ui.ctx(),
        "Next Dataset",
        "Navigate to the next dataset",
        CommandTrigger::Key(egui::Key::ArrowDown),
        false,
        "Plot Accessibility",
        crate::commands::CommandTarget {
            ui: Some(ui),
            response: None,
        },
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
        crate::commands::CommandTarget {
            ui: Some(ui),
            response: None,
        },
    ) && access_state.focused_item > 0
    {
        access_state.focused_item -= 1;
        access_state.focused_point = 0;
        changed = true;
    }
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

fn announce_focused_dataset_point(
    ctx: &egui::Context,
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
        let x_str = format::format_readout_value(p[0], 4, 4);
        let y_str = format::format_readout_value(p[1], 4, 4);
        emit_plot_live_message(
            ctx,
            format!("Dataset {name}, Point X: {x_str}, Y: {y_str}"),
            false,
        );
    }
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
        crate::commands::CommandTarget {
            ui: Some(ui),
            response: None,
        },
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
        crate::commands::CommandTarget {
            ui: Some(ui),
            response: None,
        },
    ) && *focused_point > 0
    {
        *focused_point -= 1;
        changed = true;
    }
    changed
}

pub(super) fn resolve_focused_plot_point<'a>(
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
        .map_or_else(|| Id::new(name.as_str()), |it| it.id());
    Some(FocusedPlotPoint {
        item_id,
        series_name: name.clone(),
        point: PlotPoint::new(pt[0], pt[1]),
        world_point,
        color: *color,
    })
}
