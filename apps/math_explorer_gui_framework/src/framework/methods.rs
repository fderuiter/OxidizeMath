#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::SimulationFramework;
use eframe::egui;

impl SimulationFramework {
    pub(super) fn render_search_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            let text_edit = egui::TextEdit::singleline(&mut self.session.search_query)
                .hint_text("🔍 Filter tools...");
            let response = ui.add(text_edit);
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
                        .add(egui::Button::new("❓").small())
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
                        .add(egui::Button::new("❓").small())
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
                let _ = crate::framework::state_guard::rollback::launch_starter_card(self, &card);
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
        if !self.show_starter_gallery {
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
        let modal_source = format!("{id_source}_{}", self.session.instance_id);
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

    /// Handles `show` (show).
    pub fn show(&mut self, ctx: &egui::Context, id_source: &str) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                self.show_inside(ui, id_source);
            });
    }

    /// Handles `show_inside` (show inside).
    #[allow(clippy::too_many_lines)]
    pub fn show_inside(&mut self, ui: &mut egui::Ui, id_source: &str) {
        let ctx = ui.ctx().clone();
        egui_plot::clear_last_plot_datasets();
        egui_plot::clear_last_plot_primitives();
        let interactive_input = has_interactive_ui_input(&ctx);
        if interactive_input {
            self.session.rev_cache.untracked_tool_revision = self
                .session
                .rev_cache
                .untracked_tool_revision
                .wrapping_add(1);
        }
        let sweep_mut_before = crate::reflective_ui::slider::live_sweep_mutation_count(&ctx);

        // Display recovery banner when solver divergence is detected
        if self.is_diverged {
            let banner_id = scoped_panel_id(ui, format!("{id_source}_recovery_banner"));
            egui::TopBottomPanel::top(banner_id).show_inside(ui, |ui| {
                if let Some(action) = render_state_guard_banner(
                    ui,
                    self.recovery.diagnostic_report.as_ref(),
                    self.recovery.last_valid_snapshot.is_some(),
                ) {
                    crate::framework::state_guard::rollback::handle_state_guard_action(
                        self, action,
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
        let inst_portal = egui::Id::new((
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
            d.insert_temp(egui::Id::new("INPUT_MODE"), self.session.input_mode);
            d.insert_temp(egui::Id::new("INPUT_MODE_TOUCH"), is_touch);
            d.insert_temp(egui::Id::new("CURRENT_THEORY_PORTAL_INST_ID"), inst_portal);
            d.insert_temp(
                egui::Id::new("SCOPED_ANIMATED_SLIDER_OWNER"),
                self.session.instance_id,
            );
            d.insert_temp(
                egui::Id::new("FRAMEWORK_CHALLENGE_ACTIVE"),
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
        if !self.is_diverged {
            self.cache_valid_snapshot();
            if let Some(tool) = &mut self.active_tool {
                tool.show_inside(ui);
            }
            let _ = self.inspect_runtime_state();
            if self.is_diverged {
                crate::audio::notify_solver_diverged();
                ctx.request_repaint();
            } else {
                let _ =
                    crate::framework::story_hud::evaluate_challenge_predicates(self, Some(&ctx));
            }
        } else if let Some(tool) = &mut self.active_tool {
            // Solver execution halted: keep last valid plot data active in egui_plot
            if let Some(ref snapshot) = self.recovery.last_valid_snapshot {
                egui_plot::clear_last_plot_datasets();
                egui_plot::clear_last_plot_primitives();
                egui_plot::append_last_plot_shared_datasets(&snapshot.plot_datasets);
            }
            tool.show_inside(ui);
        }
        crate::framework::plot_persistence::end_plot_scope(self, &ctx);
        if !interactive_input
            && crate::reflective_ui::slider::live_sweep_mutation_count(&ctx) > sweep_mut_before
        {
            self.session.rev_cache.untracked_tool_revision = self
                .session
                .rev_cache
                .untracked_tool_revision
                .wrapping_add(1);
        }
        ctx.data_mut(|d| {
            d.remove::<egui::Id>(egui::Id::new("CURRENT_THEORY_PORTAL_INST_ID"));
            d.remove::<u64>(egui::Id::new("SCOPED_ANIMATED_SLIDER_OWNER"));
            d.remove::<bool>(egui::Id::new("FRAMEWORK_CHALLENGE_ACTIVE"));
        });
        crate::framework::export_modal_host::show_export_modal_dialog(self, &ctx, id_source);
        crate::framework::code_export_modal::show_code_export_modal_dialog(self, &ctx, id_source);
        self.show_starter_gallery_if_open(&ctx, id_source);
        crate::framework::overlay_sync::sync_overlays_after_frame(self, &ctx, id_source);
        crate::framework::audio_sync::finish_frame_audio_bridge(self, &ctx);

        self.dispatch_pending_exports_with_ctx(&ctx);
    }

    /// Handles `new` (new).
    pub fn new(domain: &str) -> Self {
        super::overlay_sync::new(domain)
    }

    /// Handles `set_suspended` (set suspended).
    pub fn set_suspended(&mut self, suspended: bool) {
        super::overlay_sync::set_suspended(self, suspended);
    }

    /// Handles `is_suspended` (is suspended).
    #[must_use]
    pub const fn is_suspended(&self) -> bool {
        super::overlay_sync::is_suspended(self)
    }

    /// Handles `sync_counterfactual_snapshot` (sync counterfactual snapshot).
    pub fn sync_counterfactual_snapshot(&mut self) {
        super::overlay_sync::sync_counterfactual_snapshot(self);
    }

    /// Handles `dispatch_branch_action` (dispatch branch action).
    pub fn dispatch_branch_action(&mut self, action: super::BranchControlAction) -> bool {
        super::overlay_sync::dispatch_branch_action(self, action)
    }

    /// Handles `active_tool_supports_atlas` (active tool supports atlas).
    pub fn active_tool_supports_atlas(&self) -> bool {
        super::atlas_host::active_tool_supports_atlas(self)
    }

    /// Handles `set_parameter_atlas_visible` (set parameter atlas visible).
    pub fn set_parameter_atlas_visible(&mut self, visible: bool) {
        super::atlas_host::set_parameter_atlas_visible(self, visible);
    }

    /// Handles `is_audio_muted` (is audio muted).
    #[must_use]
    pub const fn is_audio_muted(&self) -> bool {
        super::audio_sync::is_audio_muted(self)
    }

    /// Handles `unmute_audio_with_gesture` (unmute audio with gesture).
    pub fn unmute_audio_with_gesture(&mut self) {
        super::audio_sync::unmute_audio_with_gesture(self);
    }

    /// Handles `mute_audio` (mute audio).
    pub fn mute_audio(&mut self) {
        super::audio_sync::mute_audio(self);
    }

    /// Handles `set_acoustic_settings` (set acoustic settings).
    pub fn set_acoustic_settings(&mut self, settings: crate::audio::AcousticSettings) {
        super::audio_sync::set_acoustic_settings(self, settings);
    }

    /// Handles `state_revision` (state revision).
    pub fn state_revision(&self) -> u64 {
        super::history_ui::state_revision(self)
    }

    /// Handles `history_revision` (history revision).
    pub fn history_revision(&self) -> u64 {
        super::history_ui::history_revision(self)
    }

    /// Handles `restore_overlay_chrome` (restore overlay chrome).
    pub fn restore_overlay_chrome(&mut self, portal: bool, gallery: bool) {
        super::history_ui::restore_overlay_chrome(self, portal, gallery);
    }

    /// Handles `reset_active_tool_manual_bounds` (reset active tool manual bounds).
    pub fn reset_active_tool_manual_bounds(&mut self) {
        super::plot_persistence::reset_active_tool_manual_bounds(self);
    }

    /// Handles `clear_challenge_hud` (clear challenge hud).
    pub fn clear_challenge_hud(&mut self) {
        super::story_hud::clear_challenge_hud(self);
    }

    /// Handles `open_ast_sandbox` (open ast sandbox).
    pub fn open_ast_sandbox(&mut self, formula: &str) {
        super::story_hud::open_ast_sandbox(self, formula);
    }

    /// Handles `resync_active_hud_callouts` (resync active hud callouts).
    pub fn resync_active_hud_callouts(&mut self) {
        super::story_hud::resync_active_hud_callouts(self);
    }

    /// Handles `launch_story` (launch story).
    pub fn launch_story(
        &mut self,
        story: &'static crate::starter_gallery::PresetStoryMetadata,
        step_index: usize,
    ) -> Result<(), String> {
        super::story_hud::launch_story(self, story, step_index)
    }

    /// Handles `step_story` (step story).
    pub fn step_story(&mut self, step_index: usize) -> Result<(), String> {
        super::story_hud::step_story(self, step_index)
    }

    /// Handles `launch_challenge` (launch challenge).
    pub fn launch_challenge(
        &mut self,
        challenge: &'static crate::starter_gallery::GoalChallengeMetadata,
    ) -> Result<(), String> {
        super::story_hud::launch_challenge(self, challenge)
    }

    /// Handles `reset_active_challenge` (reset active challenge).
    pub fn reset_active_challenge(&mut self) -> Result<(), String> {
        super::story_hud::reset_active_challenge(self)
    }

    /// Handles `evaluate_challenge_predicates` (evaluate challenge predicates).
    pub fn evaluate_challenge_predicates(&mut self, ctx: Option<&egui::Context>) -> Option<bool> {
        super::story_hud::evaluate_challenge_predicates(self, ctx)
    }

    /// Handles `flush_hud_announcements` (flush hud announcements).
    pub fn flush_hud_announcements(&mut self, ctx: &egui::Context) {
        super::story_hud::flush_hud_announcements(self, ctx);
    }
}
