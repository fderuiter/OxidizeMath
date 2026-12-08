//! Virtualized multi-column and series-tabbed data table modal for [`crate::Plot`].

#[path = "data_table_format.rs"]
pub(crate) mod format;
#[path = "data_table_modal.rs"]
mod modal;
#[path = "data_table_poi.rs"]
mod poi_view;
#[path = "data_table_rows.rs"]
mod rows;
#[path = "data_table_3d.rs"]
mod table_3d;
#[path = "data_table_view.rs"]
mod view;

pub(crate) use format::{TableSeriesRef3D, format_table_value, format_tsv_3d};
#[cfg(test)]
pub(crate) use modal::show_data_table_modal_with_pois;
pub(crate) use modal::show_data_table_modal_with_shared_pois;
pub(crate) use table_3d::show_data_table_modal_3d;
pub use view::MAX_INLINE_SERIES_TABS;

use egui::{Align2, Color32, Context, FontId, Id, Rect, Ui, pos2, vec2};

use crate::{
    emit_plot_live_message, export::read_text_from_clipboard_with_callback,
    file_io::enqueue_csv_text_import,
};

pub(crate) const ROW_H: f32 = 22.0;
pub(crate) const HDR_H: f32 = 26.0;
pub(crate) const MAX_H: f32 = 280.0;
pub(crate) const IDX_W: f32 = 56.0;
pub(crate) const COL_W: f32 = 136.0;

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
    /// Active table tab (series data or critical points).
    pub view_mode: DataTableViewMode,
    /// Currently selected series index.
    pub selected_series: usize,
    /// Currently highlighted data row index.
    pub selected_row: usize,
    /// Currently highlighted critical-point row index.
    pub selected_poi_row: usize,
    /// Whether the next frame should scroll the selected row into view.
    pub scroll_to_selected: bool,
    /// Pending vertical scroll offset override.
    pub pending_scroll_offset: Option<f32>,
    /// Transient `(message, is_error)` status banner.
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
    match read_text_from_clipboard_with_callback(move |res: Result<String, String>| {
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
            let _ = ctx.data_mut(|d| d.remove_temp::<(String, bool)>(status_id));
            emit_plot_live_message(ctx, err.clone(), true);
            st.status_message = Some((err, true));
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
            painter.text(
                pos2(x, cell.center().y),
                Align2::LEFT_CENTER,
                text,
                self.font.clone(),
                fg,
            );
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

#[cfg(test)]
#[path = "data_table_tests.rs"]
mod tests;
