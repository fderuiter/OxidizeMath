#![cfg_attr(any(), verified(opt_out = "gui_tool"))]
use super::*;
use eframe::egui;

fn has_interactive_ui_input(ctx: &egui::Context) -> bool {
    ctx.input(|i| {
        i.pointer.any_down()
            || i.pointer.any_pressed()
            || i.pointer.any_released()
            || i.any_touches()
            || i.smooth_scroll_delta() != egui::Vec2::ZERO
            || (i.zoom_delta() - 1.0).abs() > f32::EPSILON
            || i.events.iter().any(|e| {
                !matches!(
                    e,
                    egui::Event::PointerMoved(_)
                        | egui::Event::PointerGone
                        | egui::Event::WindowFocused(_)
                )
            })
    })
}

impl SimulationFramework {
    pub(super) fn render_search_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let text_edit = egui::TextEdit::singleline(&mut self.session.search_query)
                .hint_text("🔍 Filter tools...");
            let response = crate::accessibility::labeled_controls::attach_accessible_label(
                ui.add(text_edit),
                "Filter tools",
            );
            if !self.session.search_query.is_empty()
                && ui
                    .button("❌")
                    .accessible_hover_text("Clear search")
                    .clicked()
            {
                self.session.search_query.clear();
            }
            if !self.session.search_query.is_empty()
                && response.has_focus()
                && ui
                    .ctx()
                    .input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
            {
                self.session.search_query.clear();
            }
        });
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn render_filtered_tools(&mut self, ui: &mut egui::Ui) {
        let query = self.session.search_query.trim().to_lowercase();
        let filtered_tools: Vec<(usize, &&'static ToolMetadata)> = if query.is_empty() {
            self.available_tools.iter().enumerate().collect()
        } else {
            let mut scored: Vec<(usize, usize, &&'static ToolMetadata)> = self
                .available_tools
                .iter()
                .enumerate()
                .filter_map(|(idx, meta)| {
                    crate::command_palette::score_tool_metadata(meta, &query)
                        .map(|score| (score, idx, meta))
                })
                .collect();
            scored.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            scored
                .into_iter()
                .map(|(_, idx, meta)| (idx, meta))
                .collect()
        };
        let count = filtered_tools.len();
        if self.session.last_announced_count != Some(count)
            || self.session.last_announced_query != query
        {
            if !query.is_empty() {
                let msg = if count == 1 {
                    "1 tool matches filter".to_string()
                } else {
                    format!("{} tools match filter", count)
                };
                crate::accessibility::announce_live_status(ui.ctx(), msg);
            }
            self.session.last_announced_count = Some(count);
            self.session.last_announced_query = query;
        }
        if filtered_tools.is_empty() {
            ui.label(format!("No tools match '{}'", self.session.search_query));
            if ui.button("Clear search").clicked() {
                self.session.search_query.clear();
            }
        } else {
            let mut tool_to_select = None;
            let mut open_portal_for_tool = None;
            for &(i, meta) in &filtered_tools {
                ui.horizontal_wrapped(|ui| {
                    let is_selected = self.session.selected_tool_index == Some(i);
                    if ui
                        .selectable_label(is_selected, meta.display_name)
                        .clicked()
                    {
                        tool_to_select = Some(i);
                    }
                    super::maturity_badge::render_maturity_badge(
                        ui,
                        meta.maturity_tier(),
                        true,
                        meta.display_name,
                    );
                    let tool_help_btn = ui
                        .add(egui::Button::new("❓").min_size(egui::vec2(24.0, 24.0)))
                        .accessible_hover_text_with(|| {
                            format!("Open Theory Context Portal for {}", meta.display_name)
                        });
                    if tool_help_btn.clicked() {
                        open_portal_for_tool = Some((i, tool_help_btn.id));
                    }
                });
            }
            if let Some((idx, btn_id)) = open_portal_for_tool {
                self.select_tool(idx);
                self.show_theory_portal = true;
                super::overlay_sync::record_theory_portal_toggle(ui.ctx(), btn_id, true);
            } else if let Some(idx) = tool_to_select {
                self.select_tool(idx);
            }
        }
    }

    pub(super) fn show_side_panel(&mut self, ui: &mut egui::Ui, id_source: &str) {
        if self.available_tools.len() <= 1 {
            return;
        }
        let ctx = ui.ctx().clone();
        let panel_id = scoped_panel_id(ui, format!("{id_source}_tool_selector"));
        PaneSidePanel::right(panel_id)
            .resizable(false)
            .show_inside(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.heading("Tools");
                    let help_btn = ui
                        .add(egui::Button::new("❓").min_size(egui::vec2(24.0, 24.0)))
                        .accessible_hover_text("Toggle Theory Context Portal");
                    if help_btn.clicked() {
                        self.show_theory_portal = !self.show_theory_portal;
                        super::overlay_sync::record_theory_portal_toggle(
                            &ctx,
                            help_btn.id,
                            self.show_theory_portal,
                        );
                    }
                });
                self.render_search_bar(ui);
                ui.separator();
                self.render_filtered_tools(ui);
                ui.separator();
                let cb = ui.checkbox(&mut self.show_theory_portal, "Theory Context Portal");
                if cb.changed() {
                    super::overlay_sync::record_theory_portal_toggle(
                        &ctx,
                        cb.id,
                        self.show_theory_portal,
                    );
                }
            });
    }

    pub(crate) fn apply_starter_gallery_outcome(
        &mut self,
        ctx: &egui::Context,
        id_source: &str,
        is_open: bool,
        selected: Option<crate::starter_gallery::StarterCard>,
    ) {
        let sel = selected.map(crate::starter_gallery::GallerySelection::Starter);
        self.apply_starter_gallery_selection(ctx, id_source, is_open, sel);
    }

    pub(crate) fn apply_starter_gallery_selection(
        &mut self,
        ctx: &egui::Context,
        id_source: &str,
        mut is_open: bool,
        selected: Option<crate::starter_gallery::GallerySelection>,
    ) {
        match selected {
            Some(crate::starter_gallery::GallerySelection::Starter(card)) => {
                let _ = self.launch_starter_card(&card);
                is_open = false;
                ctx.request_repaint();
            }
            Some(crate::starter_gallery::GallerySelection::Story(story)) => {
                let _ = crate::framework::story_hud::launch_story(self, story, 0);
                crate::framework::story_hud::flush_hud_announcements(self, ctx);
                is_open = false;
                ctx.request_repaint();
            }
            Some(crate::starter_gallery::GallerySelection::Challenge(ch)) => {
                let _ = crate::framework::challenge::launch_challenge_by_id(self, ch.id, Some(ctx));
                is_open = false;
                ctx.request_repaint();
            }
            Some(crate::starter_gallery::GallerySelection::GoalChallenge(goal)) => {
                let _ = crate::framework::story_hud::launch_challenge(self, goal);
                crate::framework::story_hud::flush_hud_announcements(self, ctx);
                is_open = false;
                ctx.request_repaint();
            }
            None => {}
        }
        self.show_starter_gallery = is_open;
        crate::framework::overlay_sync::sync_starter_gallery_state(self, ctx, id_source);
    }

    pub(super) fn show_starter_gallery_if_open(&mut self, ctx: &egui::Context, id_source: &str) {
        let modal_source = format!("{id_source}_{}", self.session.instance_id);
        if !self.show_starter_gallery {
            let modal_id = egui::Id::unique(format!("{modal_source}_starter_gallery_overlay"));
            let mut closed = false;
            crate::ModalLifecycle::new(modal_id).show(ctx, &mut closed, |_, _| {});
            crate::starter_gallery::filter_ui::clear_gallery_filter_state(ctx, modal_id);
            return;
        }
        let (cards, challenges) =
            if crate::starter_gallery::is_root_starter_gallery_scope_active(ctx) {
                (
                    crate::starter_gallery::get_all_starter_cards_with_tools(&self.available_tools),
                    crate::starter_gallery::get_all_challenge_cards(),
                )
            } else {
                (
                    crate::starter_gallery::get_starter_cards_for_domain(
                        id_source,
                        &self.available_tools,
                    ),
                    crate::starter_gallery::get_challenge_cards_for_domain(id_source),
                )
            };
        if crate::starter_gallery::try_defer_starter_gallery(
            ctx,
            id_source,
            &modal_source,
            cards.clone(),
            challenges.clone(),
        ) {
            return;
        }
        let mut is_open = self.show_starter_gallery;
        let selected = crate::starter_gallery::show_starter_gallery_with_challenges(
            ctx,
            &modal_source,
            &cards,
            &challenges,
            &mut is_open,
        );
        self.apply_starter_gallery_selection(ctx, id_source, is_open, selected);
    }

    /// Binds an `egui::Context` to the framework session so headless callers and tests
    /// can inspect or reset `egui::Context`-scoped plot captures before the first frame.
    pub fn attach_context(&mut self, ctx: &egui::Context) {
        self.session.last_ctx = Some(ctx.clone());
    }

    #[allow(missing_docs)]
    pub fn show(&mut self, ctx: &egui::Context, id_source: &str) {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
                .show(root_ui, |ui| {
                    self.show_inside(ui, id_source);
                })
        });
    }

    #[allow(missing_docs, clippy::too_many_lines)]
    pub fn show_inside(&mut self, ui: &mut egui::Ui, id_source: &str) {
        let ctx = ui.ctx().clone();
        self.session.last_ctx = Some(ctx.clone());
        if egui_plot::live_region_announcer(&ctx).is_none() {
            crate::accessibility::ensure_plot_live_bridge(&ctx);
        }
        if !plot_workbench::has_custom_fit_callback(&ctx) {
            crate::framework::ensure_custom_fit_bridge(&ctx);
        }
        egui_plot::clear_last_plot_datasets(&ctx);
        plot_workbench::clear_last_plot_primitives(&ctx);
        let interactive_input = has_interactive_ui_input(&ctx);
        if interactive_input {
            self.url_sync.rev_cache.untracked_tool_revision = self
                .url_sync
                .rev_cache
                .untracked_tool_revision
                .wrapping_add(1);
        }
        let sweep_mut_before = crate::reflective_ui::slider::live_sweep_mutation_count(&ctx);

        // Display recovery banner when solver divergence is detected
        if self.recovery.is_diverged {
            let banner_id = scoped_panel_id(ui, format!("{id_source}_recovery_banner"));
            egui::Panel::top(banner_id).show(ui, |ui| {
                if let Some(action) = render_state_guard_banner(
                    ui,
                    self.recovery.diagnostic_report.as_ref(),
                    self.recovery.last_valid_snapshot.is_some(),
                ) {
                    self.handle_state_guard_action(action);
                    super::recovery_alerts::announce_recovery_action(
                        &ctx,
                        action,
                        &mut self.recovery.last_announced_fault,
                    );
                    ui.ctx().request_repaint();
                }
            });
        }

        // Update global input mode
        ctx.input(|i| {
            if i.any_touches() || i.multi_touch().is_some() {
                self.session.input_mode = InputMode::Touch;
            } else if i.pointer.is_moving() && !i.any_touches() {
                self.session.input_mode = InputMode::Mouse;
            }
        });
        let inst_portal = egui::Id::unique((
            "SHOW_THEORY_PORTAL_INST",
            id_source,
            self.session.instance_id,
        ));
        let challenge_active = self.challenge.active_challenge.is_some()
            || matches!(
                self.challenge.challenge_hud.mode,
                ChallengeHudMode::Challenge { .. }
            );
        let is_touch = self.session.input_mode == InputMode::Touch;
        ctx.data_mut(|d| {
            d.insert_temp(egui::Id::unique("INPUT_MODE"), self.session.input_mode);
            d.insert_temp(egui::Id::unique("INPUT_MODE_TOUCH"), is_touch);
            d.insert_temp(
                egui::Id::unique("CURRENT_THEORY_PORTAL_INST_ID"),
                inst_portal,
            );
            d.insert_temp(
                egui::Id::unique("SCOPED_ANIMATED_SLIDER_OWNER"),
                self.session.instance_id,
            );
            d.insert_temp(
                egui::Id::unique("FRAMEWORK_CHALLENGE_ACTIVE"),
                challenge_active,
            );
        });

        crate::framework::overlay_sync::sync_overlays_before_frame(self, &ctx, id_source);
        crate::framework::export_gif_job::poll_active_gif_export(self, &ctx);
        crate::framework::audio_sync::begin_frame_audio_bridge(self, &ctx);
        crate::framework::export_ui::show_export_action_bar(self, ui, id_source);
        crate::framework::challenge_hud::show_challenge_hud(self, ui, id_source);
        crate::framework::story_hud::banner::render_challenge_hud_panel(self, ui, &ctx, id_source);
        self.show_side_panel(ui, id_source);
        crate::framework::theory_portal::show_theory_portal(self, ui, id_source);
        crate::framework::atlas_host::show_framework_atlas_panel(self, ui, id_source);
        crate::framework::plot_persistence::begin_plot_scope(self, &ctx);
        super::recovery_alerts::run_active_tool_with_state_guard(self, ui, &ctx);
        crate::framework::plot_persistence::end_plot_scope(self, &ctx);
        if !interactive_input
            && crate::reflective_ui::slider::live_sweep_mutation_count(&ctx) > sweep_mut_before
        {
            self.url_sync.rev_cache.untracked_tool_revision = self
                .url_sync
                .rev_cache
                .untracked_tool_revision
                .wrapping_add(1);
        }
        ctx.data_mut(|d| {
            d.remove::<egui::Id>(egui::Id::unique("CURRENT_THEORY_PORTAL_INST_ID"));
            d.remove::<u64>(egui::Id::unique("SCOPED_ANIMATED_SLIDER_OWNER"));
            d.remove::<bool>(egui::Id::unique("FRAMEWORK_CHALLENGE_ACTIVE"));
        });
        crate::framework::export_modal_host::show_export_modal_dialog(self, &ctx, id_source);
        crate::framework::code_export_modal::show_code_export_modal_dialog(self, &ctx, id_source);
        self.show_starter_gallery_if_open(&ctx, id_source);
        crate::framework::overlay_sync::sync_overlays_after_frame(self, &ctx, id_source);
        crate::framework::audio_sync::finish_frame_audio_bridge(self, &ctx);

        self.dispatch_pending_exports_with_ctx(&ctx);
    }

    pub fn new(domain: &str) -> Self {
        plot_workbench::install_plot_chrome_hooks();
        super::overlay_sync::new(domain)
    }

    pub fn set_suspended(&mut self, suspended: bool) {
        super::overlay_sync::set_suspended(self, suspended);
    }

    #[must_use]
    pub const fn is_suspended(&self) -> bool {
        super::overlay_sync::is_suspended(self)
    }

    pub fn sync_counterfactual_snapshot(&mut self) {
        super::overlay_sync::sync_counterfactual_snapshot(self);
    }

    pub fn dispatch_branch_action(&mut self, action: super::BranchControlAction) -> bool {
        super::overlay_sync::dispatch_branch_action(self, action)
    }

    pub fn active_tool_supports_atlas(&self) -> bool {
        super::atlas_host::active_tool_supports_atlas(self)
    }

    pub fn set_parameter_atlas_visible(&mut self, visible: bool) {
        super::atlas_host::set_parameter_atlas_visible(self, visible);
    }

    #[must_use]
    pub const fn is_audio_muted(&self) -> bool {
        super::audio_sync::is_audio_muted(self)
    }

    pub fn unmute_audio_with_gesture(&mut self) {
        super::audio_sync::unmute_audio_with_gesture(self);
    }

    pub fn mute_audio(&mut self) {
        super::audio_sync::mute_audio(self);
    }

    pub fn set_acoustic_settings(&mut self, settings: crate::audio::AcousticSettings) {
        super::audio_sync::set_acoustic_settings(self, settings);
    }

    pub fn state_revision(&self) -> u64 {
        super::history_ui::state_revision(self)
    }

    pub fn history_revision(&self) -> u64 {
        super::history_ui::history_revision(self)
    }

    pub fn restore_overlay_chrome(&mut self, portal: bool, gallery: bool) {
        super::history_ui::restore_overlay_chrome(self, portal, gallery);
    }

    pub fn reset_active_tool_manual_bounds(&mut self) {
        super::plot_persistence::reset_active_tool_manual_bounds(self);
    }

    pub fn clear_challenge_hud(&mut self) {
        super::story_hud::clear_challenge_hud(self);
    }

    pub fn open_ast_sandbox(&mut self, formula: &str) {
        super::story_hud::open_ast_sandbox(self, formula);
    }

    pub fn resync_active_hud_callouts(&mut self) {
        super::story_hud::resync_active_hud_callouts(self);
    }

    pub fn launch_story(
        &mut self,
        story: &'static crate::starter_gallery::PresetStoryMetadata,
        step_index: usize,
    ) -> Result<(), String> {
        (super::story_hud::launch_story(self, story, step_index)).map_err(String::from)
    }

    pub fn step_story(&mut self, step_index: usize) -> Result<(), String> {
        (super::story_hud::step_story(self, step_index)).map_err(String::from)
    }

    pub fn launch_challenge(
        &mut self,
        challenge: &'static crate::starter_gallery::GoalChallengeMetadata,
    ) -> Result<(), String> {
        (super::story_hud::launch_challenge(self, challenge)).map_err(String::from)
    }

    pub fn reset_active_challenge(&mut self) -> Result<(), String> {
        (super::story_hud::reset_active_challenge(self)).map_err(String::from)
    }

    pub fn evaluate_challenge_predicates(&mut self, ctx: Option<&egui::Context>) -> Option<bool> {
        super::story_hud::evaluate_challenge_predicates(self, ctx)
    }

    pub fn flush_hud_announcements(&mut self, ctx: &egui::Context) {
        super::story_hud::flush_hud_announcements(self, ctx);
    }
}
