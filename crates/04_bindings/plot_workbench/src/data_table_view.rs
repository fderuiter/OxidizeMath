//! Series grid view and keyboard navigation inside [`crate::data_table`].

use egui::{
    Align, Color32, Context, Id, Key, Modifiers, Rect, RichText, ScrollArea, Sense, Stroke, Ui,
    UiBuilder, vec2,
};

use crate::{
    a11y::{
        composite_over, focus_ring_stroke, focusable_tab_button, modal_action_button,
        register_table_node, scope_table_row, set_accesskit_bounds, status_message_label,
        step_tablist_on_arrow_keys,
    },
    data_table::{
        COL_W, DataTableState, IDX_W, MAX_H, ROW_H, consume_copy_event, copy_to_clipboard,
        format::{self, TableSeriesRef, format_table_value, format_tsv},
        paste_from_clipboard_into_table,
        rows::{RowPaintCtx, paint_series_row_spans, register_series_row_cells, render_header_row},
    },
    emit_plot_live_message,
    export::format_csv,
};

pub(super) struct TableView<'a> {
    pub(super) plot_id: Id,
    pub(super) series: &'a [TableSeriesRef<'a>],
    pub(super) shared_x: bool,
    pub(super) allow_csv_import: bool,
    pub(super) state: &'a mut DataTableState,
}

impl TableView<'_> {
    pub(super) fn clamp(&mut self, rows: usize) {
        if self.series.is_empty() || rows == 0 {
            self.state.selected_series = 0;
            self.state.selected_row = 0;
            self.state.scroll_to_selected = false;
            self.state.pending_scroll_offset = None;
        } else {
            self.state.selected_series = self.state.selected_series.min(self.series.len() - 1);
            self.state.selected_row = self.state.selected_row.min(rows - 1);
        }
    }

    fn selected_row_tsv(&self) -> Option<String> {
        let r = self.state.selected_row;
        if self.shared_x || self.series.len() == 1 {
            let _ = self.series.first()?.points.get(r)?;
            Some(format::write_aligned_tsv(self.series, r..r + 1))
        } else {
            let s = self.series.get(self.state.selected_series)?;
            let pt = s.points.get(r)?;
            let hdr = format::sanitize_tsv_label(&s.display_name(self.state.selected_series));
            Some(format!("X\t{hdr}\n{}\t{}\n", pt[0], pt[1]))
        }
    }

    fn format_row_summary(&self, row_idx: usize, rows: usize) -> Option<String> {
        if self.shared_x {
            let first = self.series.first()?;
            let x_pt = first.points.get(row_idx)?;
            let x = format_table_value(x_pt[0]);
            let mut parts = Vec::with_capacity(self.series.len());
            for (i, s) in self.series.iter().enumerate() {
                let pt = s.points.get(row_idx)?;
                parts.push(format!(
                    "{} = {}",
                    s.display_name(i),
                    format_table_value(pt[1])
                ));
            }
            Some(format!(
                "Row {} of {rows}: X = {x}, {}",
                row_idx + 1,
                parts.join(", ")
            ))
        } else {
            let idx = if self.series.len() == 1 {
                0
            } else {
                self.state.selected_series
            };
            let s = self.series.get(idx)?;
            let pt = s.points.get(row_idx)?;
            let (x, y) = (format_table_value(pt[0]), format_table_value(pt[1]));
            let name = s.display_name(idx);
            Some(format!(
                "Row {} of {rows}: X = {x}, {name} = {y}",
                row_idx + 1
            ))
        }
    }

    pub(super) fn handle_keys(&mut self, ctx: &Context, rows: usize) {
        if rows == 0 {
            return;
        }
        let prev = self.state.selected_row;
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowDown)) {
            self.state.selected_row = (prev + 1).min(rows - 1);
            self.state.scroll_to_selected = true;
        } else if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowUp)) {
            self.state.selected_row = prev.saturating_sub(1);
            self.state.scroll_to_selected = true;
        }
        if self.state.selected_row != prev
            && let Some(msg) = self.format_row_summary(self.state.selected_row, rows)
        {
            emit_plot_live_message(ctx, msg, false);
        }
        if consume_copy_event(ctx)
            && let Some(tsv) = self.selected_row_tsv()
        {
            copy_to_clipboard(ctx, self.plot_id, self.state, "selected row (TSV)", tsv);
        }
    }

    fn paint_row_bg(
        &mut self,
        ui: &Ui,
        rect: Rect,
        resp: &egui::Response,
        row_idx: usize,
    ) -> Color32 {
        let win_bg = ui.visuals().window_fill;
        let row_bg = if row_idx == self.state.selected_row {
            let sel_bg = ui.visuals().selection.bg_fill;
            ui.painter().rect_filled(rect, 2.0_f32, sel_bg);
            let stroke = Stroke::new(1.0_f32, ui.visuals().selection.stroke.color);
            ui.painter()
                .rect_stroke(rect, 2.0_f32, stroke, egui::StrokeKind::Inside);
            if self.state.scroll_to_selected {
                resp.scroll_to_me(Some(Align::Center));
                self.state.scroll_to_selected = false;
            }
            composite_over(sel_bg, win_bg)
        } else if resp.hovered() {
            let bg = ui
                .visuals()
                .widgets
                .hovered
                .bg_fill
                .gamma_multiply(0.35_f32);
            ui.painter().rect_filled(rect, 2.0_f32, bg);
            composite_over(bg, win_bg)
        } else if row_idx % 2 == 1 {
            let faint = ui.visuals().faint_bg_color;
            ui.painter().rect_filled(rect, 0.0_f32, faint);
            composite_over(faint, win_bg)
        } else {
            win_bg
        };
        if resp.has_focus() {
            let ring = focus_ring_stroke(ui.visuals(), row_bg);
            ui.painter()
                .rect_stroke(rect, 2.0_f32, ring, egui::StrokeKind::Inside);
        }
        row_bg
    }

    fn paint_row(&mut self, ui: &mut Ui, table_id: Id, ctx: &RowPaintCtx<'_>) {
        let _ = scope_table_row(
            ui,
            table_id,
            ("series_row", ctx.row_idx),
            vec2(ctx.width, ROW_H),
            Sense::click(),
            ctx.row_idx + 1,
            |row_ui, rect, pre_resp| {
                if pre_resp.clicked() {
                    self.state.selected_row = ctx.row_idx;
                    if let Some(msg) = self.format_row_summary(ctx.row_idx, ctx.rows) {
                        emit_plot_live_message(row_ui.ctx(), msg, false);
                    }
                }
                let sel = ctx.row_idx == self.state.selected_row;
                let row_label = self
                    .format_row_summary(ctx.row_idx, ctx.rows)
                    .unwrap_or_else(|| format!("Row {} of {}", ctx.row_idx + 1, ctx.rows));
                let row_bg = self.paint_row_bg(row_ui, rect, pre_resp, ctx.row_idx);
                let x_txt = format_table_value(ctx.active[0].points[ctx.row_idx][0]);
                let y_txts: Vec<String> = ctx
                    .active
                    .iter()
                    .map(|s| format_table_value(s.points[ctx.row_idx][1]))
                    .collect();
                let (idx_rect, x_rect, y_rects) =
                    paint_series_row_spans(row_ui, rect, sel, row_bg, ctx.row_idx, &x_txt, &y_txts);
                register_series_row_cells(
                    row_ui,
                    ctx.row_idx,
                    row_bg,
                    (idx_rect, x_rect, y_rects),
                    (&x_txt, &y_txts, ctx.cols),
                );
                (row_label, Some(sel))
            },
        );
    }

    fn render_grid(
        &mut self,
        ui: &mut Ui,
        active: &[TableSeriesRef<'_>],
        cols: &[(String, Color32)],
    ) {
        let rows = active[0].points.len();
        let width = IDX_W + COL_W * (cols.len() as f32 + 1.0);
        ui.scope_builder(
            UiBuilder::new().id_salt(self.plot_id.with("series_table_a11y")),
            |ui| {
                let table_id = ui.unique_id();
                register_table_node(
                    ui.ctx(),
                    table_id,
                    "Series data table",
                    rows + 1,
                    cols.len() + 2,
                );
                ScrollArea::horizontal()
                    .id_salt(self.plot_id.with("data_table_hscroll"))
                    .max_width(ui.available_width().max(320.0))
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.set_min_width(width);
                        render_header_row(ui, table_id, cols, width);
                        ui.separator();
                        ui.style_mut().always_scroll_the_only_direction = false;
                        let mut vs = ScrollArea::vertical()
                            .id_salt(self.plot_id.with("data_table_vscroll"))
                            .max_height(MAX_H)
                            .auto_shrink([false, false]);
                        if let Some(off) = self.state.pending_scroll_offset.take() {
                            vs = vs.vertical_scroll_offset(off);
                        }
                        vs.show_rows(ui, ROW_H, rows, |ui, range| {
                            ui.set_min_width(width);
                            if self.state.scroll_to_selected
                                && !range.contains(&self.state.selected_row)
                            {
                                let pitch = ROW_H + ui.spacing().item_spacing.y;
                                let target =
                                    (self.state.selected_row as f32 * pitch - MAX_H * 0.4).max(0.0);
                                self.state.pending_scroll_offset = Some(target);
                                self.state.scroll_to_selected = false;
                                ui.ctx().request_repaint();
                            }
                            for r in range {
                                self.paint_row(
                                    ui,
                                    table_id,
                                    &RowPaintCtx {
                                        row_idx: r,
                                        rows,
                                        active,
                                        cols,
                                        width,
                                    },
                                );
                            }
                        });
                    });
                set_accesskit_bounds(ui.ctx(), table_id, ui.min_rect());
            },
        );
    }

    fn render_footer(&mut self, ui: &mut Ui, rows: usize) -> bool {
        ui.separator();
        let (mut close_clicked, has_data) = (false, !self.series.is_empty());
        let disabled_reason = "No series data points available to copy";
        ui.horizontal(|ui| {
            let copy_tsv = modal_action_button(ui, has_data, "Copy TSV", disabled_reason);
            if has_data && copy_tsv.clicked() {
                let tsv = format_tsv(self.series);
                copy_to_clipboard(ui.ctx(), self.plot_id, self.state, "TSV table", tsv);
            }
            let copy_csv = modal_action_button(ui, has_data, "Copy CSV", disabled_reason);
            if has_data && copy_csv.clicked() {
                let ds: Vec<_> = self
                    .series
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.display_name(i), s.points.to_vec()))
                    .collect();
                copy_to_clipboard(
                    ui.ctx(),
                    self.plot_id,
                    self.state,
                    "CSV dataset",
                    format_csv(&ds),
                );
            }
            if self.allow_csv_import {
                let paste_btn = modal_action_button(ui, true, "Paste Clipboard", "");
                if paste_btn.clicked() {
                    paste_from_clipboard_into_table(ui.ctx(), self.plot_id, self.state);
                }
            }
            close_clicked = ui.button("Close").clicked();
            if has_data {
                let hint = format!(
                    "Row {}/{rows} (↑/↓ to navigate)",
                    self.state.selected_row + 1
                );
                ui.label(RichText::new(hint).small().weak());
            }
        });
        if let Some((ref msg, is_err)) = self.state.status_message {
            let _ = status_message_label(ui, msg, is_err);
        }
        close_clicked
    }
}

/// Maximum number of unshared series rendered as inline horizontal tab buttons before switching
/// to a compact, virtualized [`egui::ComboBox`] selector.
pub const MAX_INLINE_SERIES_TABS: usize = 12;

impl TableView<'_> {
    fn select_series_tab(&mut self, ctx: &Context, idx: usize, label: &str) {
        if let Some(item) = self.series.get(idx) {
            self.state.selected_series = idx;
            self.state.selected_row = self.state.selected_row.min(item.points.len() - 1);
            self.state.scroll_to_selected = true;
            emit_plot_live_message(ctx, format!("Selected series tab: {label}"), false);
        }
    }

    fn render_series_selector_combo(&mut self, ui: &mut Ui) {
        let series = self.series;
        let chosen = format::render_series_selector_bar(
            ui,
            self.plot_id.with("data_table_series_selector"),
            series.len(),
            self.state.selected_series,
            |idx| {
                let item = &series[idx];
                format!("{} ({})", item.display_name(idx), item.points.len())
            },
        );
        if let Some(idx) = chosen {
            let item = &self.series[idx];
            let lbl = format!("{} ({})", item.display_name(idx), item.points.len());
            self.select_series_tab(ui.ctx(), idx, &lbl);
        }
    }

    fn render_series_tabs(&mut self, ui: &mut Ui) {
        if self.series.len() > MAX_INLINE_SERIES_TABS {
            self.render_series_selector_combo(ui);
            return;
        }
        ScrollArea::horizontal()
            .id_salt(self.plot_id.with("data_table_series_tabs"))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Series:").small().weak());
                    ui.scope_builder(
                        UiBuilder::new()
                            .id_salt(self.plot_id.with("series_tablist_a11y"))
                            .layout(egui::Layout::left_to_right(Align::Center)),
                        |ui| {
                            let tablist_id = ui.unique_id();
                            ui.ctx().accesskit_node_builder(tablist_id, |builder| {
                                builder.set_role(egui::accesskit::Role::TabList);
                                builder.set_label("Plot series");
                                builder.set_orientation(egui::accesskit::Orientation::Horizontal);
                            });
                            let mut labels = Vec::with_capacity(self.series.len());
                            let mut responses = Vec::with_capacity(self.series.len());
                            let mut clicked_idx = None;
                            for (idx, item) in self.series.iter().enumerate() {
                                let lbl =
                                    format!("{} ({})", item.display_name(idx), item.points.len());
                                let resp = focusable_tab_button(
                                    ui,
                                    self.state.selected_series == idx,
                                    &lbl,
                                );
                                if resp.clicked() {
                                    clicked_idx = Some(idx);
                                }
                                labels.push(lbl);
                                responses.push(resp);
                            }
                            if let Some(idx) = clicked_idx {
                                self.select_series_tab(ui.ctx(), idx, &labels[idx]);
                            } else if let Some(idx) = step_tablist_on_arrow_keys(ui, &responses) {
                                self.select_series_tab(ui.ctx(), idx, &labels[idx]);
                            }
                            set_accesskit_bounds(ui.ctx(), tablist_id, ui.min_rect());
                        },
                    );
                });
            });
    }
}

impl TableView<'_> {
    pub(super) fn render_body(&mut self, ui: &mut Ui) -> bool {
        if self.series.is_empty() {
            self.clamp(0);
            ui.label(
                RichText::new("No data points are currently available for this plot.").strong(),
            );
            let sub = if self.allow_csv_import {
                "Press Ctrl+V, click Paste Clipboard, or use Import CSV to plot tabular data."
            } else {
                "Run or reset the simulation, or enable a visible series to inspect values."
            };
            ui.label(RichText::new(sub).small().weak());
            return self.render_footer(ui, 0);
        }
        if self.series.len() > 1 && !self.shared_x {
            self.render_series_tabs(ui);
            ui.separator();
        }
        let multi = self.shared_x || self.series.len() == 1;
        let active = if multi {
            self.series
        } else {
            std::slice::from_ref(&self.series[self.state.selected_series])
        };
        let rows = active[0].points.len();
        self.clamp(rows);
        let cols: Vec<_> = if multi {
            self.series
                .iter()
                .enumerate()
                .map(|(i, s)| (s.display_name(i), s.color))
                .collect()
        } else {
            let s = &self.series[self.state.selected_series];
            vec![(s.display_name(self.state.selected_series), s.color)]
        };
        self.render_grid(ui, active, &cols);
        self.render_footer(ui, rows)
    }
}
