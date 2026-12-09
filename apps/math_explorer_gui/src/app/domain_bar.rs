#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::InteractiveToolExt;
use crate::accessibility::{announce_live_status, AccessibleHoverText};
use crate::app::MathExplorerApp;
use eframe::egui;

/// Academic domains used for categorizing simulation modules in the persistent top navigation bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AcademicDomain {
    Physics,
    PureMath,
    AppliedMath,
    Biology,
    Climate,
    Ai,
    ComputerScience,
}

impl AcademicDomain {
    /// Ordered list of all academic domains.
    pub const ALL: &'static [AcademicDomain] = &[
        AcademicDomain::Physics,
        AcademicDomain::PureMath,
        AcademicDomain::AppliedMath,
        AcademicDomain::Biology,
        AcademicDomain::Climate,
        AcademicDomain::Ai,
        AcademicDomain::ComputerScience,
    ];

    /// Returns the human-readable display name for the academic domain.
    pub fn name(&self) -> &'static str {
        match self {
            AcademicDomain::PureMath => "Pure Math",
            AcademicDomain::Physics => "Physics",
            AcademicDomain::AppliedMath => "Applied Math",
            AcademicDomain::Biology => "Biology",
            AcademicDomain::Climate => "Climate",
            AcademicDomain::Ai => "AI",
            AcademicDomain::ComputerScience => "Computer Science",
        }
    }

    /// Returns the display name prefixed with an active selection indicator.
    pub const fn active_name(&self) -> &'static str {
        match self {
            AcademicDomain::PureMath => "● Pure Math",
            AcademicDomain::Physics => "● Physics",
            AcademicDomain::AppliedMath => "● Applied Math",
            AcademicDomain::Biology => "● Biology",
            AcademicDomain::Climate => "● Climate",
            AcademicDomain::Ai => "● AI",
            AcademicDomain::ComputerScience => "● Computer Science",
        }
    }

    /// Parses an academic domain from string identifier or display name without heap allocation.
    pub fn from_str(s: &str) -> Option<Self> {
        let trimmed = s.trim();
        match trimmed {
            "Pure Math" => return Some(AcademicDomain::PureMath),
            "Physics" => return Some(AcademicDomain::Physics),
            "Applied Math" => return Some(AcademicDomain::AppliedMath),
            "Biology" => return Some(AcademicDomain::Biology),
            "Climate" => return Some(AcademicDomain::Climate),
            "AI" => return Some(AcademicDomain::Ai),
            "Computer Science" => return Some(AcademicDomain::ComputerScience),
            _ => {}
        }
        let norm = trimmed
            .bytes()
            .filter(|b| !matches!(b, b' ' | b'_' | b'&' | b'-'))
            .map(|b| b.to_ascii_lowercase());
        if norm.clone().eq(*b"puremath") || norm.clone().eq(*b"pure") {
            Some(AcademicDomain::PureMath)
        } else if norm.clone().eq(*b"physics") {
            Some(AcademicDomain::Physics)
        } else if norm.clone().eq(*b"appliedmath") || norm.clone().eq(*b"applied") {
            Some(AcademicDomain::AppliedMath)
        } else if norm.clone().eq(*b"biology") || norm.clone().eq(*b"bio") {
            Some(AcademicDomain::Biology)
        } else if norm.clone().eq(*b"climate") {
            Some(AcademicDomain::Climate)
        } else if norm.clone().eq(*b"ai") || norm.clone().eq(*b"artificialintelligence") {
            Some(AcademicDomain::Ai)
        } else if norm.clone().eq(*b"cs") || norm.eq(*b"computerscience") {
            Some(AcademicDomain::ComputerScience)
        } else {
            None
        }
    }
}

/// Selects an active tab by index, updating the focused pane and emitting accessibility announcements.
pub fn select_tab(app: &mut MathExplorerApp, ctx: &egui::Context, tab_idx: usize) {
    if tab_idx < app.tabs.len() {
        let target_pane = app.active_focused_pane();
        if target_pane == 0 {
            app.selected_tab = tab_idx;
            if !app.layout.pane_tabs.is_empty() {
                app.layout.pane_tabs[0] = tab_idx;
            }
            app.sync_viewport_visibility();
        } else {
            app.set_pane_tab(target_pane, tab_idx);
        }
        announce_tab_switch(ctx, app.tabs[tab_idx].name());
    }
}

/// Polls cross-domain handoff triggers (e.g., `AttractorPlotter -> VietorisRipsTool`, `RiemannianPdeStudio`, and elliptic torus handoffs).
pub fn poll_cross_tab_tool_handoffs(app: &mut MathExplorerApp, ctx: &egui::Context) {
    app.buses
        .sim_bus
        .install_in_context(ctx, app.layout.compare_sync.link_topology);
    #[cfg(feature = "pure_math")]
    {
        if app.buses.sim_bus.take_open_vietoris_rips_request()
            || crate::tabs::geometry_topology::vietoris_rips::handoff::take_open_vietoris_rips_request(
                ctx,
            )
        {
            if let Some(tab_idx) = app
                .tabs
                .iter()
                .position(|t| t.url_slug() == "geometry_topology")
            {
                select_primary_tab(app, ctx, tab_idx);
                let _ = app.tabs[tab_idx].select_tool_by_name("VietorisRipsTool");
            }
        }
        #[cfg(all(feature = "applied", feature = "biology"))]
        if let Some(target) =
            crate::tabs::geometry_topology::riemannian_studio::handoff::take_open_riemannian_preset(
                ctx,
            )
        {
            if let Some(tab_idx) = app
                .tabs
                .iter()
                .position(|t| t.url_slug() == "geometry_topology")
            {
                select_primary_tab(app, ctx, tab_idx);
                let preset_json =
                    crate::tabs::geometry_topology::riemannian_studio::presets::preset_json_for_target(
                        target,
                    );
                if let Some(fw) = app.tabs[tab_idx].framework_mut() {
                    let _ = fw.apply_starter_card(
                        "Riemannian PDE Studio",
                        Some("RiemannianPdeStudio"),
                        Some(preset_json),
                    );
                } else {
                    let _ = app.tabs[tab_idx].select_tool_by_name("RiemannianPdeStudio");
                }
            }
        }
        if let Some(payload) =
            crate::tabs::elliptic_curves::handoff::take_elliptic_torus_handoff(ctx)
        {
            apply_elliptic_torus_handoff(app, ctx, payload);
        }
    }
    #[cfg(not(feature = "pure_math"))]
    let _ = (app, ctx);
}

#[cfg(feature = "pure_math")]
fn apply_elliptic_torus_handoff(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    payload: crate::tabs::elliptic_curves::handoff::EllipticTorusHandoff,
) {
    use crate::tabs::elliptic_curves::chord_tangent_tool::WeierstrassPlaygroundTool;
    use crate::tabs::elliptic_curves::handoff::{
        apply_to_modular_invariants, apply_to_number_theory_torus, apply_to_weierstrass_playground,
        EllipticHandoffTarget,
    };
    use crate::tabs::elliptic_curves::modular_invariants_tool::ModularInvariantsTool;
    use crate::tabs::number_theory::elliptic_curve_playground::EllipticCurvePlayground;

    let Some(tab_idx) = app
        .tabs
        .iter()
        .position(|t| t.url_slug() == payload.target.tab_slug())
    else {
        return;
    };
    select_primary_tab(app, ctx, tab_idx);
    let _ = app.tabs[tab_idx].select_tool_by_name(payload.target.tool_id());
    if let Some(fw) = app.tabs[tab_idx].framework_mut() {
        if let Some(any_tool) = fw.active_tool.as_mut().and_then(|t| t.as_any_mut()) {
            match payload.target {
                EllipticHandoffTarget::WeierstrassPlayground => {
                    if let Some(t) = any_tool.downcast_mut::<WeierstrassPlaygroundTool>() {
                        apply_to_weierstrass_playground(t, payload);
                    }
                }
                EllipticHandoffTarget::ModularInvariants => {
                    if let Some(t) = any_tool.downcast_mut::<ModularInvariantsTool>() {
                        apply_to_modular_invariants(t, payload);
                    }
                }
                EllipticHandoffTarget::NumberTheoryTorus => {
                    if let Some(t) = any_tool.downcast_mut::<EllipticCurvePlayground>() {
                        apply_to_number_theory_torus(t, payload);
                    }
                }
            }
        }
        fw.sync_active_tool_saved_state();
    }
}

/// Explicitly updates Pane 0's primary simulation module (used by `View -> Primary Module`).
pub fn select_primary_tab(app: &mut MathExplorerApp, ctx: &egui::Context, tab_idx: usize) {
    if tab_idx < app.tabs.len() {
        app.selected_tab = tab_idx;
        if !app.layout.pane_tabs.is_empty() {
            app.layout.pane_tabs[0] = tab_idx;
        }
        app.sync_viewport_visibility();
        announce_tab_switch(ctx, app.tabs[tab_idx].name());
    }
}

fn announce_tab_switch(ctx: &egui::Context, tab_name: &str) {
    let status_msg = format!("Switched to tab {}", tab_name);
    announce_live_status(ctx, status_msg);
}

/// Assigns a simulation module to a specific viewport pane, synchronizing state and emitting accessibility announcements.
pub fn select_pane_tab(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    pane_idx: usize,
    tab_idx: usize,
) {
    if pane_idx < app.layout.pane_tabs.len() && tab_idx < app.tabs.len() {
        app.set_pane_tab(pane_idx, tab_idx);
        let tab_name = app.tabs[tab_idx].name();
        let pane_label = app
            .viewport_layout
            .pane_labels()
            .get(pane_idx)
            .copied()
            .unwrap_or("Pane");
        let status_msg = format!("Assigned {} to {}", tab_name, pane_label);
        announce_live_status(ctx, status_msg);
    }
}

pub(crate) fn attach_hover_hint(
    resp: egui::Response,
    hint_fn: impl FnOnce() -> String,
) -> egui::Response {
    resp.accessible_hover_text_with(hint_fn)
}

/// Renders hierarchical academic domain submenus for selecting a simulation module.
///
/// Returns `Some(tab_idx)` when a simulation module is clicked.
pub fn render_domain_module_submenus(
    ui: &mut egui::Ui,
    tabs: &[Box<dyn crate::tabs::ExplorerTab>],
    active_tab_idx: usize,
) -> Option<usize> {
    let active_domain = tabs
        .get(active_tab_idx)
        .and_then(|t| AcademicDomain::from_str(t.academic_domain()));
    let mut selected_idx = None;

    for &domain in AcademicDomain::ALL {
        if let Some(chosen) =
            render_single_domain_submenu(ui, tabs, domain, active_domain, active_tab_idx)
        {
            selected_idx = Some(chosen);
        }
    }

    selected_idx
}

pub(super) fn render_single_domain_submenu(
    ui: &mut egui::Ui,
    tabs: &[Box<dyn crate::tabs::ExplorerTab>],
    domain: AcademicDomain,
    active_domain: Option<AcademicDomain>,
    active_tab_idx: usize,
) -> Option<usize> {
    let has_modules = tabs
        .iter()
        .any(|t| AcademicDomain::from_str(t.academic_domain()) == Some(domain));
    if !has_modules {
        return None;
    }

    let domain_label = if active_domain == Some(domain) {
        domain.active_name()
    } else {
        domain.name()
    };

    let mut chosen_idx = None;
    let menu_resp = ui.menu_button(domain_label, |sub_ui| {
        sub_ui.set_min_width(180.0);
        for (tab_idx, tab) in tabs.iter().enumerate() {
            if AcademicDomain::from_str(tab.academic_domain()) != Some(domain) {
                continue;
            }
            let tab_name = tab.name();
            let is_active = tab_idx == active_tab_idx;
            let resp = if is_active {
                sub_ui.selectable_label(true, ("✓", tab_name))
            } else {
                sub_ui.selectable_label(false, tab_name)
            };
            let resp = attach_hover_hint(resp, || format!("Open {} simulation", tab_name));
            if resp.clicked() {
                chosen_idx = Some(tab_idx);
                sub_ui.close();
            }
        }
    });

    if menu_resp.inner.is_none() {
        attach_hover_hint(menu_resp.response, || {
            format!("{} domain simulations", domain.name())
        });
    }

    chosen_idx
}

/// Renders the persistent categorized domain switcher bar below the main menu.
pub fn render_domain_switcher_bar(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
) {
    ui.horizontal(|ui| {
        let available_width = ui.available_width();
        let spacing = if available_width < 420.0 { 4.0 } else { 8.0 };
        ui.spacing_mut().item_spacing.x = spacing;

        let focused_tab_idx = app.focused_tab_index();
        let active_domain = app
            .tabs
            .get(focused_tab_idx)
            .and_then(|t| AcademicDomain::from_str(t.academic_domain()));
        let active_tab_name = app
            .tabs
            .get(focused_tab_idx)
            .map(|t| t.name())
            .unwrap_or("");

        let populated_domains = super::domain_bar_overflow::populated_domains(app);

        let plan = super::domain_bar_overflow::compute_domain_bar_layout(
            ui,
            &populated_domains,
            active_domain,
            available_width,
            spacing,
        );

        for domain in plan.visible_domains {
            render_domain_button(app, ctx, ui, domain, active_domain);
        }

        if plan.show_explore_inline {
            render_explore_catalog_button(app, ctx, ui);
        } else if plan.show_more_menu {
            super::domain_bar_overflow::render_more_domains_menu(
                app,
                ctx,
                ui,
                &plan.overflow_domains,
                active_domain,
                focused_tab_idx,
            );
        }

        super::domain_bar_overflow::render_right_bar_controls(
            app,
            ctx,
            ui,
            active_domain,
            active_tab_name,
        );
    });
}

fn render_explore_catalog_button(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
) {
    let shortcut = if cfg!(target_os = "macos") {
        "Cmd+Shift+G"
    } else {
        "Ctrl+Shift+G"
    };
    let resp = ui.add(egui::Button::new("🧭 Explore Catalog").min_size(egui::vec2(24.0, 24.0)));
    let clicked = resp.clicked();
    attach_hover_hint(resp, || format!("Explore Catalog ({shortcut})"));
    if clicked {
        app.open_starter_gallery(ctx);
    }
}

fn render_domain_button(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    domain: AcademicDomain,
    active_domain: Option<AcademicDomain>,
) {
    let mut first_module_idx = None;
    let mut module_count = 0usize;
    for (idx, tab) in app.tabs.iter().enumerate() {
        if AcademicDomain::from_str(tab.academic_domain()) == Some(domain) {
            if first_module_idx.is_none() {
                first_module_idx = Some(idx);
            }
            module_count += 1;
        }
    }

    // Adapt cleanly when users disable optional Cargo features
    if module_count == 0 {
        return;
    }

    let is_active_domain = active_domain == Some(domain);
    let domain_button = if is_active_domain {
        let label = egui::RichText::new(domain.active_name())
            .strong()
            .color(ui.visuals().selection.stroke.color);
        egui::Button::new(label)
            .fill(ui.visuals().selection.bg_fill)
            .min_size(egui::vec2(24.0, 24.0))
    } else {
        egui::Button::new(egui::RichText::new(domain.name())).min_size(egui::vec2(24.0, 24.0))
    };

    let mut chosen_tab = None;
    let (button_resp, menu_inner) = egui::containers::menu::MenuButton::from_button(domain_button)
        .ui(ui, |ui| {
            ui.set_min_width(180.0);
            for (tab_idx, tab) in app.tabs.iter().enumerate() {
                if AcademicDomain::from_str(tab.academic_domain()) != Some(domain) {
                    continue;
                }
                let tab_name = tab.name();
                let is_active_module = tab_idx == app.focused_tab_index();
                let resp = if is_active_module {
                    ui.selectable_label(true, ("✓", tab_name))
                } else {
                    ui.selectable_label(false, tab_name)
                };
                let resp = attach_hover_hint(resp, || format!("Open {} simulation", tab_name));
                if resp.clicked() {
                    chosen_tab = Some(tab_idx);
                    ui.close();
                }
            }
        });

    if let Some(tab_idx) = chosen_tab {
        select_tab(app, ctx, tab_idx);
    }

    let is_clicked = button_resp.clicked();
    if menu_inner.is_none() {
        attach_hover_hint(button_resp, || {
            format!("{} domain simulations", domain.name())
        });
    }

    // Direct switch for single-module domains on domain button click
    if module_count == 1 && is_clicked {
        if let Some(first_idx) = first_module_idx {
            select_tab(app, ctx, first_idx);
        }
    }
}
