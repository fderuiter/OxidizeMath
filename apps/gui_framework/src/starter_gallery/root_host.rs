#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

#[path = "cards.rs"]
mod cards;

use super::{
    goal_challenge_to_starter_card, story_to_starter_card, ChallengeCard, GallerySelection,
    GoalChallengeMetadata, PresetStoryMetadata, StarterCard,
};
use cards::{compute_gallery_metrics, FilteredGalleryItems, GalleryOverlayMetrics};
use eframe::egui;

const DEFER_STARTER_GALLERY_TO_ROOT_KEY: &str = "DEFER_STARTER_GALLERY_TO_ROOT";
const DEFERRED_STARTER_GALLERY_QUEUE_KEY: &str = "DEFERRED_STARTER_GALLERY_QUEUE";

/// Active sub-tab inside the `StarterGallery` modal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StarterGalleryTab {
    /// Guided forward simulation templates / snapshots.
    #[default]
    Starters,
    /// Multi-step narrative tours with synchronized plot callouts.
    GuidedStories,
    /// Goal-driven inverse challenges and playable AST target challenges.
    Challenges,
}

impl StarterGalleryTab {
    /// Alias for [`Self::Starters`] used by snapshot filter callers.
    #[allow(non_upper_case_globals)]
    pub const Snapshots: Self = Self::Starters;
}

#[derive(Clone)]
struct DeferredStarterGalleryRequest {
    pane_idx: usize,
    id_source: String,
    modal_source: String,
    cards: Vec<StarterCard>,
    challenges: Vec<ChallengeCard>,
}

fn is_cross_domain_gallery(
    id_source: &str,
    cards: &[StarterCard],
    challenges: &[ChallengeCard],
) -> bool {
    if id_source == "global_workspace" {
        return true;
    }
    if let Some(first) = cards.first() {
        if cards
            .iter()
            .any(|c| !super::domain_matches_gallery(c.domain, first.domain))
        {
            return true;
        }
    }
    if let Some(first_ch) = challenges.first() {
        if challenges
            .iter()
            .any(|c| !super::domain_matches_gallery(c.domain, first_ch.domain))
        {
            return true;
        }
    }
    false
}

fn resolve_gallery_domain<'a>(
    id_source: &'a str,
    cards: &'a [StarterCard],
    challenges: &'a [ChallengeCard],
) -> &'a str {
    if let Some(first) = cards.first() {
        return first.domain;
    }
    if let Some(first_ch) = challenges.first() {
        return first_ch.domain;
    }
    match id_source.rsplit_once('_') {
        Some((prefix, suffix))
            if !prefix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) =>
        {
            prefix
        }
        _ => id_source,
    }
}

fn load_gallery_stories_and_goals(
    id_source: &str,
    cards: &[StarterCard],
    challenges: &[ChallengeCard],
) -> (
    Vec<&'static PresetStoryMetadata>,
    Vec<&'static GoalChallengeMetadata>,
) {
    if is_cross_domain_gallery(id_source, cards, challenges) {
        (super::get_all_stories(), super::get_all_goal_challenges())
    } else {
        let domain = resolve_gallery_domain(id_source, cards, challenges);
        (
            super::get_stories_for_domain(domain),
            super::get_goal_challenges_for_domain(domain),
        )
    }
}

fn load_active_gallery_tab(
    ctx: &egui::Context,
    modal_id: egui::Id,
    id_source: &str,
    total_counts: (usize, usize, usize),
) -> (egui::Id, egui::Id, StarterGalleryTab) {
    let (starter_count, story_count, challenge_count) = total_counts;
    let tab_key = modal_id.with("gallery_active_tab");
    let legacy_key = egui::Id::unique((id_source, "starter_gallery_active_tab"));
    let default_tab = if starter_count == 0 && challenge_count > 0 {
        StarterGalleryTab::Challenges
    } else if starter_count == 0 && story_count > 0 {
        StarterGalleryTab::GuidedStories
    } else {
        StarterGalleryTab::Starters
    };
    let active_tab = ctx
        .data(|d| {
            d.get_temp::<StarterGalleryTab>(legacy_key)
                .or_else(|| d.get_temp::<StarterGalleryTab>(tab_key))
        })
        .unwrap_or(default_tab);
    (tab_key, legacy_key, active_tab)
}

fn render_gallery_tablist(
    ui: &mut egui::Ui,
    modal_id: egui::Id,
    filtered_counts: (usize, usize, usize),
    active_tab: &mut StarterGalleryTab,
) {
    let (starter_count, story_count, challenge_count) = filtered_counts;
    ui.scope_builder(
        egui::UiBuilder::new()
            .id_salt(modal_id.with("starter_gallery_tablist"))
            .layout(egui::Layout::left_to_right(egui::Align::Min).with_main_wrap(true)),
        |ui| {
            let tablist_id = ui.unique_id();
            ui.ctx().accesskit_node_builder(tablist_id, |builder| {
                builder.set_role(egui::accesskit::Role::TabList);
                builder.set_label("Starter gallery categories");
                builder.set_orientation(egui::accesskit::Orientation::Horizontal);
            });
            let tabs = [
                (
                    StarterGalleryTab::Starters,
                    format!("🚀 Starter Templates ({starter_count})"),
                ),
                (
                    StarterGalleryTab::GuidedStories,
                    format!("📖 Guided Stories ({story_count})"),
                ),
                (
                    StarterGalleryTab::Challenges,
                    format!("🎯 Challenges ({challenge_count})"),
                ),
            ];
            let mut responses = Vec::with_capacity(tabs.len());
            for (tab, label) in &tabs {
                let resp =
                    plot_workbench::a11y::focusable_tab_button(ui, *active_tab == *tab, label);
                if resp.clicked() {
                    *active_tab = *tab;
                }
                responses.push(resp);
            }
            if let Some(next_idx) = plot_workbench::a11y::step_tablist_on_arrow_keys(ui, &responses)
            {
                *active_tab = tabs[next_idx].0;
                crate::accessibility::announce_live_status(
                    ui.ctx(),
                    format!("Selected gallery tab: {}", tabs[next_idx].1),
                );
            }
            plot_workbench::a11y::set_accesskit_bounds(ui.ctx(), tablist_id, ui.min_rect());
        },
    );
}

fn render_gallery_header_and_tabs(
    ui: &mut egui::Ui,
    frame_ctx: &mut crate::ModalFrameContext,
    modal_id: egui::Id,
    id_source: &str,
    total_counts: (usize, usize, usize),
    filtered_counts: (usize, usize, usize),
    inner_w: f32,
) -> StarterGalleryTab {
    let (tab_key, legacy_key, mut active_tab) =
        load_active_gallery_tab(ui.ctx(), modal_id, id_source, total_counts);

    ui.horizontal(|ui| {
        ui.set_width(inner_w);
        let heading = egui::RichText::new("🚀 Starter & Challenge Gallery").heading();
        ui.add(egui::Label::new(heading).truncate());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("✖ Close Gallery").clicked() {
                frame_ctx.close();
            }
        });
    });
    ui.add_space(4.0);
    render_gallery_tablist(ui, modal_id, filtered_counts, &mut active_tab);
    ui.ctx().data_mut(|d| {
        d.insert_temp(tab_key, active_tab);
        d.insert_temp(legacy_key, active_tab);
    });
    let subtitle = match active_tab {
        StarterGalleryTab::Starters => {
            "Search or filter across domains to launch pre-configured simulation templates:"
        }
        StarterGalleryTab::GuidedStories => {
            "Walk through a multi-step mathematical paradox tour with synchronized plot callouts:"
        }
        StarterGalleryTab::Challenges => {
            "Solve an inverse boundary challenge or live AST observable target challenge:"
        }
    };
    let sub_text = egui::RichText::new(subtitle).color(ui.visuals().weak_text_color());
    ui.add(egui::Label::new(sub_text).wrap());
    ui.add_space(4.0);
    active_tab
}

struct GalleryRenderScope<'a> {
    modal_id: egui::Id,
    id_source: &'a str,
    default_domain_slug: Option<&'a str>,
    cards: &'a [StarterCard],
    challenges: &'a [ChallengeCard],
    metrics: &'a GalleryOverlayMetrics,
}

fn render_starter_gallery_body(
    ui: &mut egui::Ui,
    frame_ctx: &mut crate::ModalFrameContext,
    scope: &GalleryRenderScope<'_>,
) -> Option<GallerySelection> {
    let (stories, goals) =
        load_gallery_stories_and_goals(scope.id_source, scope.cards, scope.challenges);
    let top_y = ui.cursor().top();
    ui.set_max_width(scope.metrics.inner_w);
    ui.set_width(scope.metrics.inner_w);

    let mut filter_state = super::filter_ui::load_gallery_filter_state(
        ui.ctx(),
        scope.modal_id,
        scope.default_domain_slug,
    );
    let prev_sig = (filter_state.query.clone(), filter_state.selected_domain);
    let build_items = |st: &super::filter_ui::GalleryFilterState| {
        FilteredGalleryItems::build(scope.cards, &stories, scope.challenges, &goals, st)
    };
    let mut filtered = build_items(&filter_state);
    let total_counts = (
        scope.cards.len(),
        stories.len(),
        scope.challenges.len() + goals.len(),
    );
    let active_tab = render_gallery_header_and_tabs(
        ui,
        frame_ctx,
        scope.modal_id,
        scope.id_source,
        total_counts,
        filtered.counts(),
        scope.metrics.inner_w,
    );
    super::filter_ui::render_gallery_filter_bar(
        ui,
        frame_ctx,
        &mut filter_state,
        scope.metrics.inner_w,
    );
    if (filter_state.query.as_str(), filter_state.selected_domain)
        != (prev_sig.0.as_str(), prev_sig.1)
    {
        filtered = build_items(&filter_state);
    }
    let selected = filtered.render_scroll_results(
        ui,
        frame_ctx,
        top_y,
        scope.metrics,
        active_tab,
        &mut filter_state,
    );
    if (filter_state.query.as_str(), filter_state.selected_domain)
        != (prev_sig.0.as_str(), prev_sig.1)
    {
        build_items(&filter_state).announce_filter_update(
            ui.ctx(),
            active_tab,
            filter_state.selected_domain,
        );
    }
    super::filter_ui::store_gallery_filter_state(ui.ctx(), scope.modal_id, filter_state);
    selected
}

fn show_starter_gallery_inner(
    ctx: &egui::Context,
    id_source: &str,
    default_domain_slug: Option<&str>,
    cards: &[StarterCard],
    challenges: &[ChallengeCard],
    is_open: &mut bool,
) -> Option<GallerySelection> {
    let modal_id = egui::Id::unique(format!("{id_source}_starter_gallery_overlay"));
    let was_open = *is_open;
    if !was_open {
        super::filter_ui::clear_gallery_filter_state(ctx, modal_id);
    }
    let (stories, goal_challenges) = load_gallery_stories_and_goals(id_source, cards, challenges);
    if cards.is_empty() && challenges.is_empty() && stories.is_empty() && goal_challenges.is_empty()
    {
        return None;
    }
    let m = compute_gallery_metrics(ctx);
    let scope = GalleryRenderScope {
        modal_id,
        id_source,
        default_domain_slug,
        cards,
        challenges,
        metrics: &m,
    };
    let mut selected = None;
    let frame = egui::Frame::window(&ctx.global_style())
        .inner_margin(16)
        .corner_radius(12.0)
        .shadow(ctx.global_style().visuals.window_shadow);

    crate::ModalLifecycle::new(modal_id)
        .accessible_name("Starter Template Gallery")
        .frame(frame)
        .backdrop_color(egui::Color32::from_black_alpha(120))
        .max_width(m.max_w)
        .max_height(m.max_h)
        .show(ctx, is_open, |ui, frame_ctx| {
            selected = render_starter_gallery_body(ui, frame_ctx, &scope);
        });

    if !*is_open || selected.is_some() {
        super::filter_ui::clear_gallery_filter_state(ctx, modal_id);
        if was_open && !*is_open && selected.is_none() {
            crate::accessibility::announce_live_status(ctx, "Starter template gallery closed");
        }
    }
    selected
}

/// Renders the central canvas starter, story, & challenge gallery overlay clamped to root window bounds.
pub fn show_starter_gallery_with_challenges(
    ctx: &egui::Context,
    id_source: &str,
    cards: &[StarterCard],
    challenges: &[ChallengeCard],
    is_open: &mut bool,
) -> Option<GallerySelection> {
    show_starter_gallery_inner(ctx, id_source, None, cards, challenges, is_open)
}

/// Renders the central canvas starter gallery card overlay clamped to root window bounds.
pub fn show_starter_gallery_overlay(
    ctx: &egui::Context,
    id_source: &str,
    cards: &[StarterCard],
    is_open: &mut bool,
) -> Option<StarterCard> {
    let challenges = if is_cross_domain_gallery(id_source, cards, &[]) {
        super::get_all_challenge_cards()
    } else {
        let domain = resolve_gallery_domain(id_source, cards, &[]);
        super::get_challenge_cards_for_domain(domain)
    };
    match show_starter_gallery_with_challenges(ctx, id_source, cards, &challenges, is_open) {
        Some(GallerySelection::Starter(card)) => Some(card),
        Some(GallerySelection::Story(story)) => Some(story_to_starter_card(story)),
        Some(GallerySelection::GoalChallenge(goal)) => Some(goal_challenge_to_starter_card(goal)),
        Some(GallerySelection::Challenge(_)) | None => None,
    }
}

/// Returns whether a root-level `StarterGallery` hoisting scope is currently active on `ctx`.
pub fn is_root_starter_gallery_scope_active(ctx: &egui::Context) -> bool {
    ctx.data(|d| {
        d.get_temp::<bool>(egui::Id::unique(DEFER_STARTER_GALLERY_TO_ROOT_KEY))
            .unwrap_or(false)
    })
}

/// Enables root-level hoisting of `StarterGallery` modals rendered during pane updates.
pub fn begin_root_starter_gallery_scope(ctx: &egui::Context) {
    ctx.data_mut(|d| {
        d.insert_temp(egui::Id::unique(DEFER_STARTER_GALLERY_TO_ROOT_KEY), true);
        d.remove::<Vec<DeferredStarterGalleryRequest>>(egui::Id::unique(
            DEFERRED_STARTER_GALLERY_QUEUE_KEY,
        ));
    });
}

/// Enqueues a pane-opened `StarterGallery` for root `egui::Context` rendering if a root scope is active.
pub fn try_defer_starter_gallery(
    ctx: &egui::Context,
    id_source: &str,
    modal_source: &str,
    cards: Vec<StarterCard>,
    challenges: Vec<ChallengeCard>,
) -> bool {
    ctx.data_mut(|d| {
        let defer = d
            .get_temp::<bool>(egui::Id::unique(DEFER_STARTER_GALLERY_TO_ROOT_KEY))
            .unwrap_or(false);
        let Some(pane_idx) = d.get_temp::<usize>(egui::Id::unique(
            crate::app::viewport::focus::CURRENT_RENDERING_PANE_KEY,
        )) else {
            return false;
        };
        if !defer {
            return false;
        }
        let key = egui::Id::unique(DEFERRED_STARTER_GALLERY_QUEUE_KEY);
        let mut queue = d
            .get_temp::<Vec<DeferredStarterGalleryRequest>>(key)
            .unwrap_or_default();
        queue.push(DeferredStarterGalleryRequest {
            pane_idx,
            id_source: id_source.to_string(),
            modal_source: modal_source.to_string(),
            cards,
            challenges,
        });
        d.insert_temp(key, queue);
        true
    })
}

/// Renders all deferred `StarterGallery` modals at the root `egui::Context` level and invokes `on_selection` for each pane.
pub fn flush_deferred_starter_galleries(
    ctx: &egui::Context,
    mut on_selection: impl FnMut(&egui::Context, usize, &str, bool, Option<GallerySelection>),
) {
    let requests = ctx.data_mut(|d| {
        d.remove::<bool>(egui::Id::unique(DEFER_STARTER_GALLERY_TO_ROOT_KEY));
        let key = egui::Id::unique(DEFERRED_STARTER_GALLERY_QUEUE_KEY);
        let q = d.get_temp::<Vec<DeferredStarterGalleryRequest>>(key);
        d.remove::<Vec<DeferredStarterGalleryRequest>>(key);
        q.unwrap_or_default()
    });
    for req in requests {
        let mut is_open = true;
        let selected = show_starter_gallery_inner(
            ctx,
            &req.modal_source,
            Some(&req.id_source),
            &req.cards,
            &req.challenges,
            &mut is_open,
        );
        if selected.is_some() {
            is_open = false;
        }
        on_selection(ctx, req.pane_idx, &req.id_source, is_open, selected);
    }
}
