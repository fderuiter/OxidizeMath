#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Modal rendering and keyboard navigation for [`super::CommandPalette`].

use super::{
    format_domain_title, CommandPalette, PaletteItem, PaletteSelection, SEARCH_WIDGET_INFO_ID,
};
use eframe::egui;

const SEARCH_INPUT_LABEL: &str = "Search tabs and tools";
const SEARCH_HINT_TEXT: &str =
    "Search commands, tabs, tools, or presets (e.g. wave, mandelbrot, split horizontal, export)...";

fn format_search_count_status(count: usize) -> String {
    match count {
        0 => "No matching tools found".to_string(),
        1 => "1 matching result found".to_string(),
        n => format!("{n} matching results found"),
    }
}

fn announce_palette_status(ctx: &egui::Context, message: impl Into<String>) {
    crate::accessibility::announce_live_status(ctx, message);
}

fn format_palette_item_announcement(item: &PaletteItem) -> String {
    match item {
        PaletteItem::Tab { name, .. } => format!("Tab: {name}"),
        PaletteItem::Tool { name, domain, .. } => {
            format!("Tool: {name} ({})", format_domain_title(domain))
        }
        PaletteItem::Preset { preset, .. } => {
            format!(
                "Preset: {} ({})",
                preset.title,
                format_domain_title(preset.domain)
            )
        }
        PaletteItem::Command {
            title,
            category,
            shortcut,
            ..
        } => match shortcut {
            Some(sc) => format!("Command: {title}, {category}, shortcut {sc}"),
            None => format!("Command: {title}, {category}"),
        },
    }
}

impl CommandPalette {
    fn handle_navigation_and_enter(
        &mut self,
        ctx: &egui::Context,
        filtered_items: &[PaletteItem],
    ) -> Option<PaletteSelection> {
        if filtered_items.is_empty() {
            return None;
        }
        let prev = self.selected_index;
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown)) {
            self.selected_index = (self.selected_index + 1) % filtered_items.len();
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp)) {
            self.selected_index = self
                .selected_index
                .checked_sub(1)
                .unwrap_or(filtered_items.len() - 1);
        }
        if self.selected_index != prev {
            if let Some(item) = filtered_items.get(self.selected_index) {
                announce_palette_status(
                    ctx,
                    format!(
                        "{} ({} of {})",
                        format_palette_item_announcement(item),
                        self.selected_index + 1,
                        filtered_items.len()
                    ),
                );
            }
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)) {
            return filtered_items
                .get(self.selected_index)
                .map(PaletteItem::to_selection);
        }
        None
    }

    fn render_header_and_search(
        &mut self,
        ui: &mut egui::Ui,
        prev_query: &str,
        lifecycle_just_opened: bool,
    ) -> (bool, egui::Id) {
        let mut close_clicked = false;
        ui.horizontal(|ui| {
            ui.heading("🔍 Command Palette");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Close").clicked() {
                    close_clicked = true;
                }
            });
        });
        ui.separator();

        let text_edit_response = crate::accessibility::labeled_controls::attach_accessible_label(
            ui.add(
                egui::TextEdit::singleline(&mut self.query)
                    .hint_text(SEARCH_HINT_TEXT)
                    .desired_width(f32::INFINITY),
            ),
            SEARCH_INPUT_LABEL,
        );
        let search_info = egui::WidgetInfo {
            label: Some(SEARCH_INPUT_LABEL.to_string()),
            ..egui::WidgetInfo::text_edit(
                ui.is_enabled(),
                prev_query,
                &self.query,
                SEARCH_HINT_TEXT,
            )
        };
        text_edit_response.widget_info({
            let search_info = search_info.clone();
            move || search_info.clone()
        });
        ui.ctx().data_mut(|d| {
            d.insert_temp(egui::Id::unique(SEARCH_WIDGET_INFO_ID), search_info);
        });

        if lifecycle_just_opened {
            text_edit_response.request_focus();
            self.just_opened = false;
        }
        (close_clicked, text_edit_response.id)
    }

    fn render_palette_row(
        ui: &mut egui::Ui,
        is_selected: bool,
        item: &PaletteItem,
    ) -> egui::Response {
        match item {
            PaletteItem::Tab { name, .. } => ui.selectable_label(
                is_selected,
                egui::RichText::new(format!("📁 [Tab] {name}"))
                    .size(14.0)
                    .strong(),
            ),
            PaletteItem::Tool { name, domain, .. } => ui.selectable_label(
                is_selected,
                egui::RichText::new(format!("🔧 {name} ({})", format_domain_title(domain)))
                    .size(14.0),
            ),
            PaletteItem::Preset { preset, .. } => ui.selectable_label(
                is_selected,
                egui::RichText::new(format!(
                    "{} [Preset] {} ({})",
                    preset.icon,
                    preset.title,
                    format_domain_title(preset.domain)
                ))
                .size(14.0),
            ),
            PaletteItem::Command {
                title,
                category,
                shortcut,
                ..
            } => {
                let label = match shortcut {
                    Some(sc) => format!("⚡ {title}  [{category}]  ({sc})"),
                    None => format!("⚡ {title}  [{category}]"),
                };
                ui.selectable_label(is_selected, egui::RichText::new(label).size(14.0))
            }
        }
    }

    fn render_results_list(
        &mut self,
        ui: &mut egui::Ui,
        filtered_items: &[PaletteItem],
    ) -> (Option<PaletteSelection>, Option<egui::Id>) {
        let mut clicked_selection = None;
        let mut active_option_id = None;
        ui.scope_builder(
            egui::UiBuilder::new().id_salt("command_palette_results_listbox"),
            |ui| {
                let listbox_id = ui.unique_id();
                ui.ctx().accesskit_node_builder(listbox_id, |builder| {
                    builder.set_role(egui::accesskit::Role::ListBox);
                    builder.set_label("Command palette results");
                });
                let scroll_out = egui::ScrollArea::vertical()
                    .max_height(280.0)
                    .show(ui, |ui| {
                        if filtered_items.is_empty() {
                            ui.label(
                                egui::RichText::new(
                                    "No matching commands, tabs, tools, or starter presets found.",
                                )
                                .italics(),
                            );
                        } else {
                            for (list_idx, item) in filtered_items.iter().enumerate() {
                                let is_selected = list_idx == self.selected_index;
                                let response = Self::render_palette_row(ui, is_selected, item);
                                ui.ctx().accesskit_node_builder(response.id, |builder| {
                                    builder.set_role(egui::accesskit::Role::ListBoxOption);
                                    builder.set_selected(is_selected);
                                });
                                if is_selected {
                                    active_option_id = Some(response.id);
                                    response.scroll_to_me(Some(egui::Align::Center));
                                }
                                if response.clicked() {
                                    clicked_selection = Some(item.to_selection());
                                }
                            }
                        }
                    });
                crate::accessibility::labeled_controls::register_scroll_area_a11y(
                    ui.ctx(),
                    scroll_out.id,
                    "Command palette results",
                    true,
                    false,
                );
            },
        );
        (clicked_selection, active_option_id)
    }

    fn render_footer(&self, ui: &mut egui::Ui) {
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new("↑↓ Navigate • Enter Run / Open • Esc Close")
                    .small()
                    .weak(),
            );
        });
    }

    fn render_modal_body(
        &mut self,
        ui: &mut egui::Ui,
        frame_ctx: &mut crate::ModalFrameContext,
        tabs: &[Box<dyn crate::tabs::ExplorerTab>],
        prev_query: &str,
        filtered_items: &mut Vec<PaletteItem>,
        query_changed: &mut bool,
    ) -> Option<PaletteSelection> {
        let mut selected_item = if frame_ctx.is_top_modal {
            self.handle_navigation_and_enter(ui.ctx(), filtered_items)
        } else {
            None
        };
        ui.set_width(ui.available_width().min(560.0));
        let mut close_clicked = false;
        ui.vertical(|ui| {
            let (closed, search_id) =
                self.render_header_and_search(ui, prev_query, frame_ctx.just_opened);
            close_clicked = closed;
            if self.query != self.last_query {
                *filtered_items = self.filter_items_with_ctx(Some(ui.ctx()), tabs);
                *query_changed |= self.sync_selection_with_results(filtered_items.len());
            }
            ui.add_space(8.0);
            let (clicked, active_opt_id) = self.render_results_list(ui, filtered_items);
            if let Some(opt_id) = active_opt_id {
                ui.ctx().accesskit_node_builder(search_id, |builder| {
                    builder.set_active_descendant(egui::accesskit::NodeId::from(opt_id.value()));
                });
            }
            if let Some(clicked) = clicked {
                selected_item = Some(clicked);
            }
            ui.add_space(4.0);
            self.render_footer(ui);
        });
        if close_clicked || selected_item.is_some() {
            frame_ctx.close();
        }
        selected_item
    }

    /// Renders the command palette modal overlay if open.
    pub fn show(
        &mut self,
        ctx: &egui::Context,
        tabs: &[Box<dyn crate::tabs::ExplorerTab>],
    ) -> Option<PaletteSelection> {
        let modal_id = egui::Id::unique("command_palette_modal");
        if !self.is_open {
            let _ = crate::ModalLifecycle::new(modal_id).show(ctx, &mut self.is_open, |_, _| {});
            if let Some(prev_id) = self.prior_focus.take() {
                ctx.memory_mut(|m| m.request_focus(prev_id));
            }
            return None;
        }

        let prev_query = self.last_query.clone();
        let mut filtered_items = self.filter_items_with_ctx(Some(ctx), tabs);
        let mut query_changed = self.sync_selection_with_results(filtered_items.len());
        let mut selected_item = None;
        let mut open = self.is_open;

        crate::ModalLifecycle::new(modal_id)
            .accessible_name("Command Palette")
            .backdrop_color(egui::Color32::from_black_alpha(150))
            .default_width(560.0)
            .max_width(560.0)
            .max_height(410.0)
            .show(ctx, &mut open, |ui, frame_ctx| {
                selected_item = self.render_modal_body(
                    ui,
                    frame_ctx,
                    tabs,
                    &prev_query,
                    &mut filtered_items,
                    &mut query_changed,
                );
            });

        if !open {
            self.prior_focus = None;
            self.close();
            if selected_item.is_none() {
                announce_palette_status(ctx, "Command palette closed");
            }
        } else if query_changed {
            announce_palette_status(ctx, format_search_count_status(filtered_items.len()));
        }

        selected_item
    }

    fn sync_selection_with_results(&mut self, item_count: usize) -> bool {
        if self.query != self.last_query {
            self.selected_index = 0;
            self.last_query = self.query.clone();
            true
        } else {
            if item_count == 0 {
                self.selected_index = 0;
            } else if self.selected_index >= item_count {
                self.selected_index = item_count - 1;
            }
            false
        }
    }
}
