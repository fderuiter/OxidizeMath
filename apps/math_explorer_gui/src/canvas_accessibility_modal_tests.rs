use super::screen_raw;
use crate::framework::InteractiveToolExt;
use eframe::egui::{self, Context, Event, Key, Modifiers, RawInput};

fn node_has_accessible_name(
    node: &egui::accesskit::Node,
    nodes: &std::collections::HashMap<egui::accesskit::NodeId, &egui::accesskit::Node>,
) -> bool {
    if node.label().is_some_and(|s| !s.trim().is_empty()) {
        return true;
    }
    node.labelled_by().iter().any(|lbl_id| {
        nodes.get(lbl_id).is_some_and(|lbl| {
            lbl.label()
                .or_else(|| lbl.value())
                .is_some_and(|s| !s.trim().is_empty())
        })
    })
}

fn collect_focusable_a11y_violations(update: &egui::accesskit::TreeUpdate) -> Vec<String> {
    let root_id = egui::accesskit::NodeId::from(egui::accesskit_root_id().value());
    let map: std::collections::HashMap<_, _> =
        update.nodes.iter().map(|(id, n)| (*id, n)).collect();
    let mut violations = Vec::new();
    for (id, node) in &update.nodes {
        if *id == root_id || node.is_hidden() {
            continue;
        }
        if !node.supports_action(egui::accesskit::Action::Focus) {
            continue;
        }
        if node.role() == egui::accesskit::Role::Unknown {
            violations.push(format!(
                "Role::Unknown focusable node (label={:?}, val={:?}, bounds={:?})",
                node.label(),
                node.value(),
                node.bounds()
            ));
        } else if !node_has_accessible_name(node, &map) {
            violations.push(format!(
                "Unnamed focusable {:?} (val={:?})",
                node.role(),
                node.value()
            ));
        }
    }
    violations
}

#[test]
fn test_all_registered_tools_have_zero_unnamed_or_unknown_focusable_controls() {
    let mut tool_count = 0usize;
    let mut all_violations = Vec::new();

    for meta in inventory::iter::<crate::framework::ToolMetadata>() {
        tool_count += 1;
        let mut tool = (meta.build)();
        let ctx = Context::default();
        ctx.enable_accesskit();
        let _ = gui_framework::headless::run(&ctx, screen_raw(), |ctx| tool.show(ctx));
        let out = gui_framework::headless::run(&ctx, screen_raw(), |ctx| tool.show(ctx));
        let Some(update) = out.platform_output.accesskit_update else {
            all_violations.push(format!("{}: missing AccessKit update", meta.id));
            continue;
        };
        let tool_violations = collect_focusable_a11y_violations(&update);
        if !tool_violations.is_empty() {
            all_violations.push(format!(
                "{} ({} issues): {}",
                meta.id,
                tool_violations.len(),
                tool_violations.join("; ")
            ));
        }
    }

    assert!(
        tool_count >= 100,
        "Expected full registered tool inventory, found {tool_count}"
    );
    assert!(
        all_violations.is_empty(),
        "Found AccessKit violations across {}/{tool_count} tools:\n{}",
        all_violations.len(),
        all_violations.join("\n")
    );
}

fn key_press_raw(key: Key) -> RawInput {
    let mut raw = screen_raw();
    raw.events.push(Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    });
    raw
}

fn assert_background_hidden(upd: &egui::accesskit::TreeUpdate, bg_label: &str, modal_name: &str) {
    let bg = upd
        .nodes
        .iter()
        .find(|(_, n)| n.label() == Some(bg_label))
        .map(|(_, n)| n)
        .expect("background button must exist");
    assert!(
        bg.is_hidden(),
        "background node must be hidden by {modal_name}"
    );
    assert!(!bg.supports_action(egui::accesskit::Action::Focus));
}

fn selected_tab_labels(upd: &egui::accesskit::TreeUpdate) -> Vec<String> {
    upd.nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::accesskit::Role::Tab && n.is_selected() == Some(true))
        .filter_map(|(_, n)| n.label().map(str::to_string))
        .collect()
}

#[test]
fn test_command_palette_modal_isolation_active_descendant_and_arrow_announcements() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    let mut palette = crate::command_palette::CommandPalette::default();
    palette.open();
    let tabs: Vec<Box<dyn crate::tabs::ExplorerTab>> = Vec::new();
    let run = |raw: RawInput, palette: &mut crate::command_palette::CommandPalette| {
        gui_framework::headless::run(&ctx, raw, |ctx| {
            ctx.root_ui(|root_ui| {
                egui::CentralPanel::default().show(root_ui, |ui| {
                    let _ = ui.button("Background Behind Palette");
                })
            });
            let _ = palette.show(ctx, &tabs);
        })
    };

    let _ = run(screen_raw(), &mut palette);
    let upd1 = run(screen_raw(), &mut palette)
        .platform_output
        .accesskit_update
        .unwrap();
    assert_background_hidden(&upd1, "Background Behind Palette", "CommandPalette");

    let first_descendant = upd1
        .nodes
        .iter()
        .find(|(_, n)| n.label() == Some("Search tabs and tools"))
        .expect("search input must be labeled")
        .1
        .active_descendant();

    let upd2 = run(key_press_raw(Key::ArrowDown), &mut palette)
        .platform_output
        .accesskit_update
        .unwrap();
    let search2 = &upd2
        .nodes
        .iter()
        .find(|(_, n)| n.label() == Some("Search tabs and tools"))
        .expect("search input must remain labeled")
        .1;
    if first_descendant.is_some() {
        assert_ne!(
            search2.active_descendant(),
            first_descendant,
            "ArrowDown must update active_descendant"
        );
    }
    let live_msg = ctx.data(|d| {
        d.get_temp::<String>(egui::Id::unique("aria_live_message"))
            .unwrap_or_default()
    });
    assert!(
        !live_msg.is_empty(),
        "ArrowDown in CommandPalette must emit a live announcement"
    );
}

fn focus_node_raw(target: egui::accesskit::NodeId) -> RawInput {
    let mut raw = screen_raw();
    raw.events.push(Event::AccessKitActionRequest(
        egui::accesskit::ActionRequest {
            action: egui::accesskit::Action::Focus,
            target_tree: eframe::egui::accesskit::TreeId::ROOT,
            target_node: target,
            data: None,
        },
    ));
    raw
}

fn run_starter_gallery_frame(
    ctx: &Context,
    raw: RawInput,
    open: &mut bool,
) -> egui::accesskit::TreeUpdate {
    gui_framework::headless::run(ctx, raw, |ctx| {
        ctx.root_ui(|root_ui| {
            egui::CentralPanel::default().show(root_ui, |ui| {
                let _ = ui.button("Background Behind Gallery");
            })
        });
        let _ = crate::starter_gallery::show_starter_gallery_overlay(
            ctx,
            "global_workspace",
            &[],
            open,
        );
    })
    .platform_output
    .accesskit_update
    .unwrap()
}

#[test]
fn test_starter_gallery_modal_isolation_and_tablist_arrow_roving() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    let mut open = true;

    let _ = run_starter_gallery_frame(&ctx, screen_raw(), &mut open);
    let upd = run_starter_gallery_frame(&ctx, screen_raw(), &mut open);
    assert_background_hidden(&upd, "Background Behind Gallery", "StarterGallery");
    assert!(
        upd.nodes
            .iter()
            .any(|(_, n)| n.role() == egui::accesskit::Role::TabList),
        "StarterGallery must expose Role::TabList"
    );
    let tabs: Vec<_> = upd
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::accesskit::Role::Tab)
        .collect();
    assert_eq!(
        tabs.len(),
        3,
        "StarterGallery must expose 3 Role::Tab nodes"
    );

    let starter_tab_id = tabs
        .iter()
        .find(|(_, n)| n.label().is_some_and(|l| l.contains("Starter Templates")))
        .map(|(id, _)| *id)
        .expect("Starter Templates tab must exist");
    let _ = run_starter_gallery_frame(&ctx, focus_node_raw(starter_tab_id), &mut open);

    let _ = run_starter_gallery_frame(&ctx, key_press_raw(Key::ArrowRight), &mut open);
    let after_right =
        selected_tab_labels(&run_starter_gallery_frame(&ctx, screen_raw(), &mut open));
    assert!(
        after_right.iter().any(|l| l.contains("Guided Stories")),
        "ArrowRight must rove StarterGallery tab to Guided Stories, got {after_right:?}"
    );

    let _ = run_starter_gallery_frame(&ctx, key_press_raw(Key::ArrowLeft), &mut open);
    let after_left = selected_tab_labels(&run_starter_gallery_frame(&ctx, screen_raw(), &mut open));
    assert!(
        after_left.iter().any(|l| l.contains("Starter Templates")),
        "ArrowLeft must rove StarterGallery tab back to Starter Templates, got {after_left:?}"
    );
}

#[test]
fn test_issues_panel_exposes_splitter_role_and_no_unknown_focusables() {
    let ctx = Context::default();
    ctx.enable_accesskit();
    let mut events = Vec::new();
    let (mut e, mut w, mut i, mut show) = (true, true, true, true);
    let _ = gui_framework::headless::run(&ctx, screen_raw(), |ctx| {
        ctx.root_ui(|ui| {
            crate::app::ui_panels::render_issues_panel(
                ui,
                &mut events,
                &mut e,
                &mut w,
                &mut i,
                &mut show,
            )
        });
    });
    let out = gui_framework::headless::run(&ctx, screen_raw(), |ctx| {
        ctx.root_ui(|ui| {
            crate::app::ui_panels::render_issues_panel(
                ui,
                &mut events,
                &mut e,
                &mut w,
                &mut i,
                &mut show,
            )
        });
    });
    let upd = out.platform_output.accesskit_update.unwrap();
    assert!(
        upd.nodes
            .iter()
            .any(|(_, n)| n.role() == egui::accesskit::Role::Splitter),
        "issues_panel must expose Role::Splitter"
    );
    let violations = collect_focusable_a11y_violations(&upd);
    assert!(
        violations.is_empty(),
        "issues_panel must have zero focusable a11y violations: {violations:?}"
    );
}
