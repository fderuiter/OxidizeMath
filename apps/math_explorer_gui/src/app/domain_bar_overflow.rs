#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::domain_bar::{
    attach_hover_hint, render_single_domain_submenu, select_tab, AcademicDomain,
};
use crate::app::MathExplorerApp;
use eframe::egui;

/// Computed visibility plan for controls in the persistent domain switcher bar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct DomainBarLayoutPlan {
    pub visible_domains: Vec<AcademicDomain>,
    pub overflow_domains: Vec<AcademicDomain>,
    pub show_explore_inline: bool,
    pub show_more_menu: bool,
}

/// Measures the rendered horizontal width of a domain-bar button with a 24px minimum target floor.
pub(super) fn measure_button_width(ui: &egui::Ui, text: &str, strong: bool) -> f32 {
    let rich = if strong {
        egui::RichText::new(text).strong()
    } else {
        egui::RichText::new(text)
    };
    let galley = egui::WidgetText::from(rich).into_galley(
        ui,
        Some(egui::TextWrapMode::Extend),
        f32::INFINITY,
        egui::TextStyle::Button,
    );
    let pad = ui.spacing().button_padding.x * 2.0;
    (galley.size().x + pad + 2.0).max(24.0)
}

fn domain_button_width(
    ui: &egui::Ui,
    domain: AcademicDomain,
    active_domain: Option<AcademicDomain>,
) -> f32 {
    let is_active = active_domain == Some(domain);
    let label = if is_active {
        domain.active_name()
    } else {
        domain.name()
    };
    measure_button_width(ui, label, is_active)
}

/// Computes which academic domains fit inline and which overflow into `More Domains`.
pub(super) fn compute_domain_bar_layout(
    ui: &egui::Ui,
    populated_domains: &[AcademicDomain],
    active_domain: Option<AcademicDomain>,
    available_width: f32,
    spacing: f32,
) -> DomainBarLayoutPlan {
    let accessibility_w = measure_button_width(ui, "Accessibility", false);
    let explore_w = measure_button_width(ui, "🧭 Explore Catalog", false);
    let domain_widths: Vec<(AcademicDomain, f32)> = populated_domains
        .iter()
        .map(|&d| (d, domain_button_width(ui, d, active_domain)))
        .collect();

    let total_domains_w: f32 = domain_widths.iter().map(|(_, w)| *w).sum();
    let gaps_all = (populated_domains.len() + 1) as f32 * spacing;
    if total_domains_w + explore_w + accessibility_w + gaps_all <= available_width {
        return DomainBarLayoutPlan {
            visible_domains: populated_domains.to_vec(),
            overflow_domains: Vec::new(),
            show_explore_inline: true,
            show_more_menu: false,
        };
    }

    let more_w = measure_button_width(ui, "More Domains", false);
    let budget = (available_width - accessibility_w - more_w - spacing * 2.0).max(0.0);

    let mut ordered: Vec<(AcademicDomain, f32)> = Vec::with_capacity(domain_widths.len());
    if let Some(active) = active_domain {
        if let Some(&pair) = domain_widths.iter().find(|(d, _)| *d == active) {
            ordered.push(pair);
        }
    }
    for &pair in &domain_widths {
        if Some(pair.0) != active_domain {
            ordered.push(pair);
        }
    }

    let mut visible_domains = Vec::new();
    let mut overflow_domains = Vec::new();
    let mut used = 0.0_f32;
    for (domain, w) in ordered {
        let gap = if visible_domains.is_empty() {
            0.0
        } else {
            spacing
        };
        if used + gap + w <= budget {
            used += gap + w;
            visible_domains.push(domain);
        } else {
            overflow_domains.push(domain);
        }
    }

    DomainBarLayoutPlan {
        visible_domains,
        overflow_domains,
        show_explore_inline: false,
        show_more_menu: true,
    }
}

/// Returns all academic domains that have at least one instantiated module tab.
pub(super) fn populated_domains(app: &MathExplorerApp) -> Vec<AcademicDomain> {
    AcademicDomain::ALL
        .iter()
        .copied()
        .filter(|&domain| {
            app.tabs
                .iter()
                .any(|t| AcademicDomain::from_str(t.academic_domain()) == Some(domain))
        })
        .collect()
}

/// Renders the right-aligned `Accessibility` button and optional active-module breadcrumb.
pub(super) fn render_right_bar_controls(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    active_domain: Option<AcademicDomain>,
    active_tab_name: &str,
) {
    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        crate::accessibility::popover::render_domain_bar_accessibility_button(
            ui,
            &mut app.chrome.show_accessibility_popover,
            ctx,
        );
        if let Some(active_dom) = active_domain {
            if ui.available_width() > 140.0 {
                let text = egui::RichText::new(format!(
                    "Active: {} › {}",
                    active_dom.name(),
                    active_tab_name
                ))
                .weak();
                ui.add(egui::Label::new(text).truncate());
            }
        }
    });
}

/// Renders the `More Domains` overflow menu button containing hidden domains and `Explore Catalog`.
pub(super) fn render_more_domains_menu(
    app: &mut MathExplorerApp,
    ctx: &egui::Context,
    ui: &mut egui::Ui,
    overflow_domains: &[AcademicDomain],
    active_domain: Option<AcademicDomain>,
    focused_tab_idx: usize,
) {
    let more_button = egui::Button::new("More Domains").min_size(egui::vec2(24.0, 24.0));
    let mut chosen_tab = None;
    let mut open_catalog = false;

    let (button_resp, menu_inner) = egui::containers::menu::MenuButton::from_button(more_button)
        .ui(ui, |sub_ui| {
            sub_ui.set_min_width(180.0);
            for &domain in overflow_domains {
                if let Some(tab_idx) = render_single_domain_submenu(
                    sub_ui,
                    &app.tabs,
                    domain,
                    active_domain,
                    focused_tab_idx,
                ) {
                    chosen_tab = Some(tab_idx);
                }
            }
            if !overflow_domains.is_empty() {
                sub_ui.separator();
            }
            let catalog_btn =
                egui::Button::new("🧭 Explore Catalog").min_size(egui::vec2(24.0, 24.0));
            let catalog_resp = sub_ui.add(catalog_btn);
            let clicked = catalog_resp.clicked();
            attach_hover_hint(catalog_resp, || "Open Explore Catalog gallery".to_string());
            if clicked {
                open_catalog = true;
                sub_ui.close();
            }
        });

    if let Some(tab_idx) = chosen_tab {
        select_tab(app, ctx, tab_idx);
    }
    if open_catalog {
        app.open_starter_gallery(ctx);
    }
    if menu_inner.is_none() {
        attach_hover_hint(button_resp, || {
            "More academic domains and Explore Catalog".to_string()
        });
    }
}
