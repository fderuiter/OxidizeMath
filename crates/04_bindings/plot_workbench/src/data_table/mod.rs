//! Virtualized multi-column and series-tabbed data table modal for plots.

pub(crate) mod format;
mod grid;
mod grid_cells;
mod poi_view;
mod table_3d;

pub use format::{
    TableSeriesRef, TableSeriesRef3D, format_pois_csv, format_pois_tsv, format_table_value,
    format_tsv, format_tsv_3d, series_share_x,
};
pub use table_3d::show_data_table_modal_3d;

use egui::{Align, Color32, Context, FontId, Id, Rect, RichText, Ui, UiBuilder, pos2, vec2};
use egui_plot::SharedPoints;

use crate::{
    ModalLifecycle,
    a11y::{
        emit_plot_live_message, focusable_tab_button, set_accesskit_bounds,
        step_tablist_on_arrow_keys,
    },
    export::read_text_from_clipboard_with_callback,
    file_io::enqueue_csv_text_import,
    poi::CriticalPoint,
};

use grid::TableView;

pub(crate) const ROW_H: f32 = 24.0;
pub(crate) const HDR_H: f32 = 26.0;
pub(crate) const MAX_H: f32 = 280.0;
pub(crate) const IDX_W: f32 = 56.0;
pub(crate) const COL_W: f32 = 136.0;

/// Maximum number of unshared series rendered as inline horizontal tab buttons before switching
/// to a compact, virtualized [`egui::ComboBox`] selector.
pub const MAX_INLINE_SERIES_TABS: usize = 12;

/// Active tab inside the Data Table modal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DataTableViewMode {
    /// Sampled series coordinates (`X`, `Y`).
    #[default]
    SeriesData,
    /// Detected critical points (roots, y-intercepts, extrema, intersections).
    CriticalPoints,
}

/// Persistent UI state for a plot's interactive Data Table modal.
#[derive(Clone, Default)]
pub struct DataTableState {
    /// Currently selected Data Table tab (`SeriesData` or `CriticalPoints`).
    pub view_mode: DataTableViewMode,
    /// Selected series tab index when series do not share an `X` grid.
    pub selected_series: usize,
    /// Currently highlighted row index in the series table.
    pub selected_row: usize,
    /// Currently highlighted row index in the critical-points table.
    pub selected_poi_row: usize,
    /// Flag requesting the scroll area to bring the selected row into view.
    pub scroll_to_selected: bool,
    /// Pending explicit vertical scroll offset for off-screen keyboard jumps.
    pub pending_scroll_offset: Option<f32>,
    /// Transient `(message, is_error)` status banner text.
    pub status_message: Option<(String, bool)>,
}

/// Temp storage key used to deliver asynchronous clipboard results to a plot's Data Table.
#[must_use]
pub fn data_table_clipboard_status_id(plot_id: Id) -> Id {
    plot_id.with("data_table_clipboard_status")
}

pub(crate) fn set_data_table_allow_csv_import(ctx: &Context, plot_id: Id, allow: bool) {
    ctx.data_mut(|d| d.insert_temp(plot_id.with("allow_csv_import"), allow));
}

fn data_table_allows_csv_import(ctx: &Context, plot_id: Id) -> bool {
    ctx.data(|d| {
        d.get_temp::<bool>(plot_id.with("allow_csv_import"))
            .unwrap_or(true)
    })
}

fn handle_data_table_paste_events(ctx: &Context, plot_id: Id, state: &mut DataTableState) {
    if !data_table_allows_csv_import(ctx, plot_id) {
        return;
    }
    let pasted: Vec<String> = ctx.input_mut(|i| {
        let mut collected = Vec::new();
        i.events.retain(|evt| {
            if let egui::Event::Paste(text) = evt {
                collected.push(text.clone());
                false
            } else {
                true
            }
        });
        collected
    });
    for text in pasted {
        let status = enqueue_csv_text_import(ctx, plot_id, "clipboard", &text);
        if !status.1 {
            state.view_mode = DataTableViewMode::SeriesData;
        }
        state.status_message = Some(status);
    }
}

pub(super) fn paste_from_clipboard_into_table(ctx: &Context, plot_id: Id, st: &mut DataTableState) {
    let status_id = data_table_clipboard_status_id(plot_id);
    let cb_ctx = ctx.clone();
    match read_text_from_clipboard_with_callback(move |res| {
        let status = match res {
            Ok(text) => enqueue_csv_text_import(&cb_ctx, plot_id, "clipboard", &text),
            Err(err) => (err, true),
        };
        cb_ctx.data_mut(|d| d.insert_temp(status_id, status));
        cb_ctx.request_repaint();
    }) {
        Ok(()) => {
            let fallback = ("Reading CSV/TSV from clipboard...".to_owned(), false);
            if let Some(resolved) = ctx.data_mut(|d| d.remove_temp::<(String, bool)>(status_id)) {
                if !resolved.1 {
                    st.view_mode = DataTableViewMode::SeriesData;
                }
                st.status_message = Some(resolved);
            } else {
                emit_plot_live_message(ctx, fallback.0.clone(), false);
                st.status_message = Some(fallback);
            }
        }
        Err(err) => {
            let msg = err.to_string();
            let _ = ctx.data_mut(|d| d.remove_temp::<(String, bool)>(status_id));
            emit_plot_live_message(ctx, msg.clone(), true);
            st.status_message = Some((msg, true));
        }
    }
}

/// Drain any completed asynchronous clipboard status for `plot_id` into `state`.
pub fn poll_data_table_clipboard_status(ctx: &Context, plot_id: Id, state: &mut DataTableState) {
    let id = data_table_clipboard_status_id(plot_id);
    if let Some(status) = ctx.data_mut(|d| d.remove_temp::<(String, bool)>(id)) {
        emit_plot_live_message(ctx, status.0.clone(), status.1);
        state.status_message = Some(status);
    }
}

pub(crate) fn copy_to_clipboard(
    ctx: &Context,
    plot_id: Id,
    st: &mut DataTableState,
    label: &str,
    text: String,
) {
    ctx.copy_text(text.clone());
    let id = data_table_clipboard_status_id(plot_id);
    #[cfg(test)]
    {
        let _ = ctx.data_mut(|d| d.remove_temp::<(String, bool)>(id));
        let status = (format!("Copied {label} to clipboard."), false);
        emit_plot_live_message(ctx, status.0.clone(), false);
        st.status_message = Some(status);
    }
    #[cfg(not(test))]
    {
        #[cfg(not(target_arch = "wasm32"))]
        if !crate::export::has_native_display_clipboard() {
            let _ = ctx.data_mut(|d| d.remove_temp::<(String, bool)>(id));
            let status = (format!("Copied {label} to clipboard."), false);
            emit_plot_live_message(ctx, status.0.clone(), false);
            st.status_message = Some(status);
            return;
        }
        let (cb_ctx, lbl) = (ctx.clone(), label.to_owned());
        match crate::export::copy_text_to_clipboard_with_callback(&text, move |res| {
            let msg = match res {
                Ok(()) => (format!("Copied {lbl} to clipboard."), false),
                Err(e) => (format!("Clipboard copy failed: {e}"), true),
            };
            cb_ctx.data_mut(|d| d.insert_temp(id, msg));
            cb_ctx.request_repaint();
        }) {
            Ok(()) => {
                let fallback = (format!("Copying {label} to clipboard..."), false);
                let status = ctx.data_mut(|d| d.remove_temp(id)).unwrap_or(fallback);
                emit_plot_live_message(ctx, status.0.clone(), status.1);
                st.status_message = Some(status);
            }
            Err(e) => {
                let _ = ctx.data_mut(|d| d.remove_temp::<(String, bool)>(id));
                let status = (format!("Clipboard copy failed: {e}"), true);
                emit_plot_live_message(ctx, status.0.clone(), status.1);
                st.status_message = Some(status);
            }
        }
    }
}

pub(crate) struct RowCells<'a> {
    pub(crate) ui: &'a Ui,
    pub(crate) rect: Rect,
    pub(crate) height: f32,
    pub(crate) font: FontId,
}

impl RowCells<'_> {
    pub(crate) fn paint(
        &self,
        col_idx: usize,
        text: &str,
        fg: Color32,
        dot: Option<Color32>,
    ) -> Rect {
        let (x_off, w) = if col_idx == 0 {
            (0.0, IDX_W)
        } else {
            (IDX_W + COL_W * (col_idx - 1) as f32, COL_W)
        };
        self.paint_span(x_off, w, text, fg, dot)
    }

    pub(crate) fn paint_span(
        &self,
        x_offset: f32,
        w: f32,
        text: &str,
        fg: Color32,
        dot: Option<Color32>,
    ) -> Rect {
        let cell = Rect::from_min_size(
            pos2(self.rect.min.x + x_offset, self.rect.min.y),
            vec2(w, self.height),
        );
        let clip = cell.intersect(self.ui.clip_rect());
        if clip.is_positive() {
            let painter = self.ui.painter().with_clip_rect(clip);
            let mut x = cell.min.x + 6.0;
            if let Some(c) = dot.filter(|c| *c != Color32::TRANSPARENT) {
                painter.circle_filled(pos2(x + 4.0, cell.center().y), 4.0, c);
                x += 12.0;
            }
            let job = crate::latex::parse_plot_label_with_font(text, self.font.clone(), fg);
            let galley = painter.layout_job(job);
            let text_y = cell.center().y - galley.size().y * 0.5;
            painter.galley(pos2(x, text_y), galley, fg);
        }
        cell
    }
}

pub(crate) fn consume_copy_event(ctx: &Context) -> bool {
    ctx.input_mut(|i| {
        let mut found = false;
        i.events.retain(|e| {
            if matches!(e, egui::Event::Copy) {
                found = true;
                false
            } else {
                true
            }
        });
        found
    })
}

/// Render the Data Table modal directly over shared coordinate buffers without cloning series vectors.
pub fn show_data_table_modal_with_shared_pois(
    ctx: &Context,
    plot_id: Id,
    window_title: &str,
    open: &mut bool,
    state: &mut DataTableState,
    datasets: &[(String, SharedPoints, Color32)],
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

struct FramePreprocessCtx<'a> {
    plot_id: Id,
    series: &'a [TableSeriesRef<'a>],
    shared_x: bool,
    allow_csv_import: bool,
    critical_points: &'a [CriticalPoint],
    is_top_modal: bool,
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
    let max_w = (ctx.content_rect().width() - 48.0).clamp(200.0, 740.0);
    ModalLifecycle::new(plot_id.with("data_table_modal"))
        .title(window_title)
        .default_width(520.0_f32.min(max_w))
        .max_width(max_w)
        .max_height(480.0)
        .show(ctx, open, |ui, frame_ctx| {
            let prep = FramePreprocessCtx {
                plot_id,
                series,
                shared_x,
                allow_csv_import,
                critical_points,
                is_top_modal: frame_ctx.is_top_modal,
            };
            preprocess_data_table_frame(ui.ctx(), state, &prep);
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

fn preprocess_data_table_frame(
    ctx: &Context,
    state: &mut DataTableState,
    prep: &FramePreprocessCtx<'_>,
) {
    if prep.is_top_modal {
        handle_data_table_paste_events(ctx, prep.plot_id, state);
    }
    if prep.series.is_empty() && !prep.critical_points.is_empty() && state.status_message.is_none()
    {
        state.view_mode = DataTableViewMode::CriticalPoints;
    }
    if state.view_mode == DataTableViewMode::CriticalPoints {
        poi_view::clamp_poi_state(state, prep.critical_points.len());
        if prep.is_top_modal {
            poi_view::handle_poi_keys(ctx, prep.plot_id, state, prep.critical_points);
        }
    } else if !prep.series.is_empty() {
        let mut view = TableView {
            plot_id: prep.plot_id,
            series: prep.series,
            shared_x: prep.shared_x,
            allow_csv_import: prep.allow_csv_import,
            state,
        };
        let idx = if prep.shared_x || prep.series.len() == 1 {
            0
        } else {
            view.state.selected_series.min(prep.series.len() - 1)
        };
        let rows = prep.series[idx].points.len();
        view.clamp(rows);
        if prep.is_top_modal {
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
