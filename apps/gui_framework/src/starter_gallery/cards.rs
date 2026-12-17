#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::super::{
    goal_challenge_to_starter_card, story_to_starter_card, ChallengeCard, GallerySelection,
    GoalChallengeMetadata, PresetStoryMetadata, StarterCard,
};
use crate::app::SemanticPalette;
use eframe::egui;

pub(super) struct GalleryOverlayMetrics {
    pub max_w: f32,
    pub max_h: f32,
    pub inner_w: f32,
    pub scroll_h: f32,
    pub card_w: f32,
    pub cols: usize,
}

pub(super) fn compute_gallery_metrics(ctx: &egui::Context) -> GalleryOverlayMetrics {
    let raw_screen = ctx.content_rect();
    let avail_w = if raw_screen.width().is_finite() && raw_screen.width() > 64.0 {
        raw_screen.width()
    } else {
        1024.0
    };
    let avail_h = if raw_screen.height().is_finite() && raw_screen.height() > 64.0 {
        raw_screen.height()
    } else {
        768.0
    };
    let max_w = (avail_w - 32.0).clamp(180.0, 740.0);
    let max_h = (avail_h - 32.0).clamp(220.0, 620.0);
    let inner_w = (max_w - 36.0).max(144.0);
    let scroll_h = (max_h - 196.0).max(88.0);
    let grid_avail_w = (inner_w - 14.0).max(130.0);
    let (cols, card_w) = if grid_avail_w >= 660.0 {
        (3, ((grid_avail_w - 28.0) / 3.0 - 30.0).floor())
    } else if grid_avail_w >= 430.0 {
        (2, ((grid_avail_w - 14.0) / 2.0 - 30.0).floor().min(215.0))
    } else {
        (1, (grid_avail_w - 30.0).clamp(98.0, 215.0))
    };
    GalleryOverlayMetrics {
        max_w,
        max_h,
        inner_w,
        scroll_h,
        card_w,
        cols,
    }
}

fn render_card_header(
    ui: &mut egui::Ui,
    icon: &str,
    title: &str,
    category: &str,
    cat_color: egui::Color32,
    tier: oxidizemath::scientific_metadata::theory::MaturityTier,
    card_width: f32,
) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(icon).size(26.0));
        let text_w = (card_width - 42.0).max(56.0);
        ui.vertical(|ui| {
            ui.set_max_width(text_w);
            let title_job = plot_workbench::parse_prose_with_font(
                title,
                egui::FontId::proportional(15.0),
                ui.visuals().strong_text_color(),
            );
            ui.add(egui::Label::new(title_job).wrap());
            ui.horizontal_wrapped(|ui| {
                let cat = egui::RichText::new(format!("[{category}]"))
                    .small()
                    .color(cat_color);
                ui.add(egui::Label::new(cat).truncate());
                crate::framework::maturity_badge::render_maturity_badge(ui, tier, true, title);
            });
        });
    });
}

pub(super) fn render_starter_card(
    ui: &mut egui::Ui,
    card: &StarterCard,
    card_width: f32,
    verb: &str,
) -> bool {
    let mut launched = false;
    let tool_key = card.tool_name.unwrap_or(card.id);
    let tier =
        crate::framework::maturity_badge::resolve_tool_maturity_tier(tool_key, card.domain, None);
    egui::Frame::group(ui.style())
        .inner_margin(14.0)
        .corner_radius(8.0)
        .show(ui, |ui| {
            ui.set_width(card_width);
            ui.set_max_width(card_width);
            ui.set_min_height(150.0);
            ui.vertical(|ui| {
                ui.set_max_width(card_width);
                render_card_header(
                    ui,
                    card.icon,
                    card.title,
                    card.category,
                    ui.visuals().weak_text_color(),
                    tier,
                    card_width,
                );
                ui.add_space(8.0);
                let desc = plot_workbench::parse_prose_with_font(
                    card.description,
                    egui::FontId::proportional(12.0),
                    ui.visuals().text_color(),
                );
                ui.add(egui::Label::new(desc).wrap());
                ui.add_space(10.0);
                let launch_btn = egui::Button::new(format!("{verb} {}", card.title)).truncate();
                if ui.add_sized([card_width, 26.0], launch_btn).clicked() {
                    launched = true;
                }
            });
        });
    launched
}

pub(super) fn render_challenge_card(
    ui: &mut egui::Ui,
    card: &ChallengeCard,
    card_width: f32,
) -> bool {
    let mut launched = false;
    let palette = SemanticPalette::from_visuals(ui.visuals());
    let tier = crate::framework::maturity_badge::resolve_tool_maturity_tier(
        card.tool_name,
        card.domain,
        None,
    );
    egui::Frame::group(ui.style())
        .inner_margin(14.0)
        .corner_radius(8.0)
        .stroke(egui::Stroke::new(1.5_f32, palette.info))
        .show(ui, |ui| {
            ui.set_width(card_width);
            ui.set_max_width(card_width);
            ui.set_min_height(175.0);
            ui.vertical(|ui| {
                ui.set_max_width(card_width);
                render_card_header(
                    ui,
                    card.icon,
                    card.title,
                    card.category,
                    palette.info,
                    tier,
                    card_width,
                );
                ui.add_space(6.0);
                let desc = plot_workbench::parse_prose_with_font(
                    card.description,
                    egui::FontId::proportional(12.0),
                    ui.visuals().text_color(),
                );
                ui.add(egui::Label::new(desc).wrap());
                ui.add_space(4.0);
                let locked = plot_workbench::parse_prose_with_font(
                    &format!("🔒 {}", card.locked_inputs),
                    egui::FontId::proportional(11.0),
                    palette.muted_text,
                );
                ui.add(egui::Label::new(locked).wrap());
                let target = plot_workbench::parse_prose_with_font(
                    &format!("🎯 {}", card.target_summary),
                    egui::FontId::proportional(11.0),
                    palette.accent,
                );
                ui.add(egui::Label::new(target).wrap());
                ui.add_space(8.0);
                let launch_btn = egui::Button::new(format!("🎯 Start {}", card.title)).truncate();
                if ui.add_sized([card_width, 26.0], launch_btn).clicked() {
                    launched = true;
                }
            });
        });
    launched
}

pub(super) fn render_challenges_grid(
    ui: &mut egui::Ui,
    frame_ctx: &mut crate::ModalFrameContext,
    challenges: &[ChallengeCard],
    goal_challenges: &[&'static GoalChallengeMetadata],
    m: &GalleryOverlayMetrics,
) -> Option<GallerySelection> {
    if challenges.is_empty() && goal_challenges.is_empty() {
        ui.label(
            "No challenges are registered for this domain yet. Try Quantum Mechanics, Financial Math, Game Theory, MRI Physics, Clinical Trials, Fluid Dynamics, Medical Physics, Epidemiology, or Astrophysics.",
        );
        return None;
    }
    let mut selected = None;
    for row in challenges.chunks(m.cols.max(1)) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(14.0, 14.0);
            for ch in row {
                if render_challenge_card(ui, ch, m.card_w) {
                    selected = Some(GallerySelection::Challenge(ch.clone()));
                    frame_ctx.close();
                }
            }
        });
    }
    for row in goal_challenges.chunks(m.cols.max(1)) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(14.0, 14.0);
            for &goal in row {
                let card = goal_challenge_to_starter_card(goal);
                if render_starter_card(ui, &card, m.card_w, "🎯 Start") {
                    selected = Some(GallerySelection::GoalChallenge(goal));
                    frame_ctx.close();
                }
            }
        });
    }
    selected
}

pub(super) fn render_stories_grid(
    ui: &mut egui::Ui,
    frame_ctx: &mut crate::ModalFrameContext,
    stories: &[&'static PresetStoryMetadata],
    m: &GalleryOverlayMetrics,
) -> Option<GallerySelection> {
    if stories.is_empty() {
        ui.label(
            "No guided stories are registered for this domain yet. Try Financial Math, Game Theory, or Fluid Dynamics.",
        );
        return None;
    }
    let mut selected = None;
    for row in stories.chunks(m.cols.max(1)) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(14.0, 14.0);
            for &story in row {
                let card = story_to_starter_card(story);
                if render_starter_card(ui, &card, m.card_w, "▶ Launch") {
                    selected = Some(GallerySelection::Story(story));
                    frame_ctx.close();
                }
            }
        });
    }
    selected
}

pub(super) struct FilteredGalleryItems {
    pub starters: Vec<StarterCard>,
    pub stories: Vec<&'static PresetStoryMetadata>,
    pub challenges: Vec<ChallengeCard>,
    pub goals: Vec<&'static GoalChallengeMetadata>,
    pub has_starters: bool,
    pub has_stories: bool,
    pub has_challenges: bool,
}

impl FilteredGalleryItems {
    pub(super) fn build(
        cards: &[StarterCard],
        stories: &[&'static PresetStoryMetadata],
        challenges: &[ChallengeCard],
        goals: &[&'static GoalChallengeMetadata],
        filter_state: &crate::starter_gallery::filter_ui::GalleryFilterState,
    ) -> Self {
        use crate::starter_gallery::filter_ui::{
            filter_challenge_cards, filter_goal_challenges, filter_starter_cards, filter_stories,
        };
        let mut filtered_starters =
            filter_starter_cards(cards, &filter_state.query, filter_state.selected_domain);
        let mut filtered_stories =
            filter_stories(stories, &filter_state.query, filter_state.selected_domain);
        let mut filtered_challenges = filter_challenge_cards(
            challenges,
            &filter_state.query,
            filter_state.selected_domain,
        );
        let mut filtered_goals =
            filter_goal_challenges(goals, &filter_state.query, filter_state.selected_domain);
        if filter_state.query.trim().is_empty() {
            if let Some(slug) = filter_state.preferred_slug.as_deref() {
                filtered_starters
                    .sort_by_key(|c| !super::super::domain_matches_gallery(c.domain, slug));
                filtered_stories
                    .sort_by_key(|s| !super::super::domain_matches_gallery(s.domain, slug));
                filtered_challenges
                    .sort_by_key(|c| !super::super::domain_matches_gallery(c.domain, slug));
                filtered_goals
                    .sort_by_key(|g| !super::super::domain_matches_gallery(g.domain, slug));
            }
        }
        Self {
            starters: filtered_starters,
            stories: filtered_stories,
            challenges: filtered_challenges,
            goals: filtered_goals,
            has_starters: !cards.is_empty(),
            has_stories: !stories.is_empty(),
            has_challenges: !challenges.is_empty() || !goals.is_empty(),
        }
    }

    pub(super) fn counts(&self) -> (usize, usize, usize) {
        (
            self.starters.len(),
            self.stories.len(),
            self.challenges.len() + self.goals.len(),
        )
    }

    pub(super) fn announce_filter_update(
        &self,
        ctx: &egui::Context,
        active_tab: super::StarterGalleryTab,
        selected_domain: Option<crate::app::AcademicDomain>,
    ) {
        let counts = self.counts();
        let (count, singular, plural) = match active_tab {
            super::StarterGalleryTab::Starters => {
                (counts.0, "starter template", "starter templates")
            }
            super::StarterGalleryTab::GuidedStories => (counts.1, "guided story", "guided stories"),
            super::StarterGalleryTab::Challenges => (counts.2, "challenge", "challenges"),
        };
        let noun = if count == 1 { singular } else { plural };
        let msg = match selected_domain {
            Some(dom) => format!("{count} {noun} shown in {}", dom.name()),
            None => format!("{count} {noun} shown across all domains"),
        };
        crate::accessibility::announce_live_status(ctx, msg);
    }

    pub(super) fn render_scroll_results(
        &self,
        ui: &mut egui::Ui,
        frame_ctx: &mut crate::ModalFrameContext,
        top_y: f32,
        m: &GalleryOverlayMetrics,
        active_tab: super::StarterGalleryTab,
        filter_state: &mut crate::starter_gallery::filter_ui::GalleryFilterState,
    ) -> Option<GallerySelection> {
        ui.add_space(4.0);
        ui.separator();
        ui.add_space(6.0);
        let header_used = (ui.cursor().top() - top_y).max(0.0);
        let scroll_h = (m.max_h - 32.0 - header_used)
            .max(88.0)
            .min(m.scroll_h.max(220.0));
        let mut selected = None;
        egui::ScrollArea::vertical()
            .max_height(scroll_h)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                ui.set_max_width(m.inner_w);
                ui.spacing_mut().item_spacing = egui::vec2(14.0, 14.0);
                selected = self.render_tab(ui, frame_ctx, active_tab, filter_state, m);
            });
        selected
    }

    pub(super) fn render_tab(
        &self,
        ui: &mut egui::Ui,
        frame_ctx: &mut crate::ModalFrameContext,
        active_tab: super::StarterGalleryTab,
        filter_state: &mut crate::starter_gallery::filter_ui::GalleryFilterState,
        m: &GalleryOverlayMetrics,
    ) -> Option<GallerySelection> {
        use crate::starter_gallery::filter_ui::render_empty_filtered_state;
        match active_tab {
            super::StarterGalleryTab::Starters => {
                if self.starters.is_empty() && self.has_starters {
                    render_empty_filtered_state(ui, filter_state, "starter templates");
                    return None;
                }
                let mut selected = None;
                for row in self.starters.chunks(m.cols.max(1)) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = egui::vec2(14.0, 14.0);
                        for card in row {
                            if render_starter_card(ui, card, m.card_w, "▶ Launch") {
                                selected = Some(GallerySelection::Starter(card.clone()));
                                frame_ctx.close();
                            }
                        }
                    });
                }
                selected
            }
            super::StarterGalleryTab::GuidedStories => {
                if self.stories.is_empty() && self.has_stories {
                    render_empty_filtered_state(ui, filter_state, "guided stories");
                    return None;
                }
                render_stories_grid(ui, frame_ctx, &self.stories, m)
            }
            super::StarterGalleryTab::Challenges => {
                if self.challenges.is_empty() && self.goals.is_empty() && self.has_challenges {
                    render_empty_filtered_state(ui, filter_state, "challenges");
                    return None;
                }
                render_challenges_grid(ui, frame_ctx, &self.challenges, &self.goals, m)
            }
        }
    }
}
