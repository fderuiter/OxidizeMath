//! Modal entry points and view-mode switching for [`crate::data_table`].

use egui::{Align, Color32, Context, Id, RichText, Ui, UiBuilder};

use crate::{
    ModalLifecycle,
    a11y::{focusable_tab_button, set_accesskit_bounds, step_tablist_on_arrow_keys},
    data_table::{
        DataTableState, DataTableViewMode, data_table_allows_csv_import,
        format::{TableSeriesRef, series_share_x},
        handle_data_table_paste_events, poi_view, poll_data_table_clipboard_status,
        view::TableView,
    },
    emit_plot_live_message,
    poi::CriticalPoint,
};

#[cfg(test)]
fn collect_nonempty_series(
    datasets: &[(String, Vec<[f64; 2]>, Color32)],
) -> Vec<TableSeriesRef<'_>> {
    datasets
        .iter()
        .filter(|(_, p, _)| !p.is_empty())
        .map(|(name, points, color)| TableSeriesRef {
            name,
            points,
            color: *color,
        })
        .collect()
}

/// Render the Data Table modal with both `Series Data` and `Critical Points` views.
#[cfg(test)]
pub(crate) fn show_data_table_modal_with_pois(
    ctx: &Context,
    plot_id: Id,
    window_title: &str,
    open: &mut bool,
    state: &mut DataTableState,
    datasets: &[(String, Vec<[f64; 2]>, Color32)],
    critical_points: &[CriticalPoint],
) {
    poll_data_table_clipboard_status(ctx, plot_id, state);
    if !*open {
        let _ = ModalLifecycle::new(plot_id.with("data_table_modal")).show(ctx, open, |_, _| {});
        return;
    }
    let series = collect_nonempty_series(datasets);
    render_data_table_modal_series(
        ctx,
        plot_id,
        window_title,
        open,
        state,
        &series,
        critical_points,
    );
}

/// Render the Data Table modal directly over shared coordinate buffers without cloning series vectors.
pub(crate) fn show_data_table_modal_with_shared_pois(
    ctx: &Context,
    plot_id: Id,
    window_title: &str,
    open: &mut bool,
    state: &mut DataTableState,
    datasets: &[(String, crate::SharedPoints, Color32)],
    critical_points: &[CriticalPoint],
) {
    poll_data_table_clipboard_status(ctx, plot_id, state);
    if !*open {
        let _ = ModalLifecycle::new(plot_id.with("data_table_modal")).show(ctx, open, |_, _| {});
        return;
    }
    let series: Vec<_> = datasets
        .iter()
        .filter(|(_, p, _)| !p.is_empty())
        .map(|(name, points, color)| TableSeriesRef {
            name,
            points: points.as_slice(),
            color: *color,
        })
        .collect();
    render_data_table_modal_series(
        ctx,
        plot_id,
        window_title,
        open,
        state,
        &series,
        critical_points,
    );
}

fn render_data_table_modal_series(
    ctx: &Context,
    plot_id: Id,
    window_title: &str,
    open: &mut bool,
    state: &mut DataTableState,
    series: &[TableSeriesRef<'_>],
    critical_points: &[CriticalPoint],
) {
    let shared_x = series.len() > 1 && series_share_x(series);
    let allow_csv_import = data_table_allows_csv_import(ctx, plot_id);
    let max_w = (ctx.content_rect().width() - 48.0).clamp(360.0, 740.0);
    ModalLifecycle::new(plot_id.with("data_table_modal"))
        .title(window_title)
        .default_width(520.0_f32.min(max_w))
        .max_width(max_w)
        .max_height(480.0)
        .show(ctx, open, |ui, frame_ctx| {
            preprocess_data_table_frame(
                ui.ctx(),
                PreprocessTableArgs {
                    plot_id,
                    state,
                    series,
                    shared_x,
                    allow_csv_import,
                    critical_points,
                    is_top_modal: frame_ctx.is_top_modal,
                },
            );
            render_mode_selector(ui, state, series.len(), critical_points.len());
            ui.separator();
            let should_close = match state.view_mode {
                DataTableViewMode::SeriesData => {
                    let mut view = TableView {
                        plot_id,
                        series,
                        shared_x,
                        allow_csv_import,
                        state,
                    };
                    view.render_body(ui)
                }
                DataTableViewMode::CriticalPoints => {
                    poi_view::render_poi_body(ui, plot_id, state, critical_points)
                }
            };
            if should_close {
                frame_ctx.close();
            }
        });
}

struct PreprocessTableArgs<'a> {
    plot_id: Id,
    state: &'a mut DataTableState,
    series: &'a [TableSeriesRef<'a>],
    shared_x: bool,
    allow_csv_import: bool,
    critical_points: &'a [CriticalPoint],
    is_top_modal: bool,
}

fn preprocess_data_table_frame(ctx: &Context, args: PreprocessTableArgs<'_>) {
    let PreprocessTableArgs {
        plot_id,
        state,
        series,
        shared_x,
        allow_csv_import,
        critical_points,
        is_top_modal,
    } = args;
    if is_top_modal {
        handle_data_table_paste_events(ctx, plot_id, state);
    }
    if series.is_empty() && !critical_points.is_empty() && state.status_message.is_none() {
        state.view_mode = DataTableViewMode::CriticalPoints;
    }
    if state.view_mode == DataTableViewMode::CriticalPoints {
        poi_view::clamp_poi_state(state, critical_points.len());
        if is_top_modal {
            poi_view::handle_poi_keys(ctx, plot_id, state, critical_points);
        }
    } else if !series.is_empty() {
        let mut view = TableView {
            plot_id,
            series,
            shared_x,
            allow_csv_import,
            state,
        };
        let idx = if shared_x || series.len() == 1 {
            0
        } else {
            view.state.selected_series.min(series.len() - 1)
        };
        let rows = series[idx].points.len();
        view.clamp(rows);
        if is_top_modal {
            view.handle_keys(ctx, rows);
        }
    }
}

fn render_mode_selector(
    ui: &mut Ui,
    state: &mut DataTableState,
    series_count: usize,
    poi_count: usize,
) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("View:").small().weak());
        ui.scope_builder(
            UiBuilder::new()
                .id_salt("data_table_mode_tablist")
                .layout(egui::Layout::left_to_right(Align::Center)),
            |ui| {
                let tablist_id = ui.unique_id();
                ui.ctx().accesskit_node_builder(tablist_id, |builder| {
                    builder.set_role(egui::accesskit::Role::TabList);
                    builder.set_label("Data table views");
                    builder.set_orientation(egui::accesskit::Orientation::Horizontal);
                });
                let modes = [
                    (
                        DataTableViewMode::SeriesData,
                        format!("Series Data ({series_count})"),
                    ),
                    (
                        DataTableViewMode::CriticalPoints,
                        format!("Critical Points ({poi_count})"),
                    ),
                ];
                let mut responses = Vec::with_capacity(modes.len());
                let mut target_idx = None;
                for (idx, (mode, lbl)) in modes.iter().enumerate() {
                    let resp = focusable_tab_button(ui, state.view_mode == *mode, lbl);
                    if resp.clicked() && state.view_mode != *mode {
                        target_idx = Some(idx);
                    }
                    responses.push(resp);
                }
                if target_idx.is_none() {
                    target_idx = step_tablist_on_arrow_keys(ui, &responses);
                }
                if let Some(idx) = target_idx {
                    let (next_mode, ref lbl) = modes[idx];
                    if state.view_mode != next_mode {
                        state.view_mode = next_mode;
                        state.scroll_to_selected = true;
                    }
                    emit_plot_live_message(ui.ctx(), format!("Selected {lbl} tab"), false);
                }
                set_accesskit_bounds(ui.ctx(), tablist_id, ui.min_rect());
            },
        );
    });
}
