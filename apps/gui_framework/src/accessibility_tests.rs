#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use eframe::egui;
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingWidgetText<'a>(&'a str, &'a AtomicUsize);

impl From<CountingWidgetText<'_>> for WidgetText {
    fn from(value: CountingWidgetText<'_>) -> Self {
        value.1.fetch_add(1, Ordering::SeqCst);
        WidgetText::from(value.0)
    }
}

#[test]
fn test_twin_slot_alternation() {
    let polite_toggle = std::sync::atomic::AtomicBool::new(false);
    let assertive_toggle = std::sync::atomic::AtomicBool::new(false);

    assert_eq!(next_live_slot(&polite_toggle), 0);
    assert_eq!(next_live_slot(&polite_toggle), 1);
    assert_eq!(next_live_slot(&polite_toggle), 0);
    assert_eq!(next_live_slot(&polite_toggle), 1);

    assert_eq!(next_live_slot(&assertive_toggle), 0);
    assert_eq!(next_live_slot(&assertive_toggle), 1);
    assert_eq!(next_live_slot(&assertive_toggle), 0);

    let mut region = TwinSlotLiveRegion::new();
    assert_eq!(region.active_slot, 0);
    assert_eq!(region.dispatch("First"), 1);
    assert_eq!(region.slots, ["".to_string(), "First".to_string()]);
    assert_eq!(region.dispatch("First"), 0);
    assert_eq!(region.slots, ["First".to_string(), "".to_string()]);
}

#[test]
fn test_announcement_dispatch_on_native() {
    clear_test_announcements();
    assert!(all_announcements().is_empty());
    assert_eq!(with_live_region(|r| r.active_slot), 0);

    announce_status("Simulation paused");
    assert_eq!(with_live_region(|r| r.active_slot), 1);

    announce_status_with_priority("Syntax Error: missing operand", "assertive");
    assert_eq!(with_live_region(|r| r.active_slot), 0);

    let announcements = all_announcements();
    assert_eq!(announcements.len(), 2);
    assert_eq!(
        announcements[0],
        ("Simulation paused".to_string(), "polite".to_string())
    );
    assert_eq!(
        announcements[1],
        (
            "Syntax Error: missing operand".to_string(),
            "assertive".to_string()
        )
    );

    clear_test_announcements();
    assert!(all_announcements().is_empty());
    assert_eq!(with_live_region(|r| r.active_slot), 0);
}

#[test]
fn test_accessible_hover_text_zero_conversion_on_inactive_frame() {
    let ctx = egui::Context::default();
    let conversions = AtomicUsize::new(0);
    let screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(800.0, 600.0),
    ));
    clear_test_announcements();

    let _ = crate::headless::run_central(
        &ctx,
        egui::RawInput {
            screen_rect,
            ..Default::default()
        },
        |ui| {
            ui.button("Action")
                .accessible_hover_text(CountingWidgetText("Helpful guidance", &conversions));
        },
    );
    assert_eq!(
        conversions.load(Ordering::SeqCst),
        0,
        "Standard inactive frame updates must not convert or heap-allocate tooltip text"
    );
    assert!(all_announcements().is_empty());
}

fn run_action_frame(
    ctx: &egui::Context,
    focused: bool,
    events: Vec<egui::Event>,
) -> (egui::Id, bool) {
    let mut out = (egui::Id::NULL, false);
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        focused,
        events,
        ..Default::default()
    };
    let _ = crate::headless::run_central(ctx, input, |ui| {
        let resp = ui
            .button("Action")
            .accessible_hover_text("Helpful guidance");
        out = (resp.id, resp.has_focus());
    });
    out
}

#[test]
fn test_accessible_hover_text_focus_escape_preserves_focus() {
    let ctx = egui::Context::default();
    clear_test_announcements();

    let (btn_id, _) = run_action_frame(&ctx, false, Vec::new());
    ctx.memory_mut(|m| m.request_focus(btn_id));
    let (_, focused_on_tab) = run_action_frame(&ctx, true, Vec::new());
    assert!(focused_on_tab);
    assert!(all_announcements()
        .iter()
        .any(|(msg, prio)| msg == "Helpful guidance" && prio == "polite"));

    clear_test_announcements();
    let esc = vec![egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }];
    let (_, focused_after_escape) = run_action_frame(&ctx, true, esc);
    assert!(
        focused_after_escape,
        "Escape dismissal must preserve keyboard focus"
    );
    assert!(ctx
        .data(|d| d.get_temp::<bool>(btn_id.with("tooltip_dismissed")))
        .unwrap_or(false));
    assert!(all_announcements().is_empty());
}

struct CountingTheory<'a> {
    visual: &'a str,
    phonetic: &'a str,
    visual_calls: &'a AtomicUsize,
    phonetic_calls: &'a AtomicUsize,
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for CountingTheory<'_> {
    fn theory_description(&self) -> String {
        self.visual_calls.fetch_add(1, Ordering::SeqCst);
        self.visual.to_string()
    }

    fn phonetic_description(&self) -> String {
        self.phonetic_calls.fetch_add(1, Ordering::SeqCst);
        self.phonetic.to_string()
    }

    fn theory_citation(&self) -> String {
        "Test (2026)".to_string()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

fn raw_frame_input(hover_pos: Option<egui::Pos2>, events: Vec<egui::Event>) -> egui::RawInput {
    let mut all_events = events;
    if let Some(pos) = hover_pos {
        all_events.insert(0, egui::Event::PointerMoved(pos));
    }
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        focused: true,
        events: all_events,
        ..Default::default()
    }
}

fn run_hover_button_frame(
    ctx: &egui::Context,
    hover_pos: Option<egui::Pos2>,
    events: Vec<egui::Event>,
) -> egui::Response {
    let mut out = None;
    let _ = crate::headless::run_central(ctx, raw_frame_input(hover_pos, events), |ui| {
        let resp = ui
            .button("Action")
            .accessible_hover_text("Helpful guidance");
        out = Some(resp);
    });
    out.expect("button rendered")
}

#[test]
fn test_accessible_hover_text_120_frames_focus_and_hover_single_shot() {
    let ctx = egui::Context::default();
    clear_test_announcements();

    let init = run_hover_button_frame(&ctx, None, Vec::new());
    ctx.memory_mut(|m| m.request_focus(init.id));
    for _ in 0..120 {
        let resp = run_hover_button_frame(&ctx, None, Vec::new());
        assert!(resp.has_focus());
    }
    assert!(egui::Tooltip::was_tooltip_open_last_frame(&ctx, init.id));
    assert_eq!(
        all_announcements(),
        vec![("Helpful guidance".to_string(), "polite".to_string())],
        "120 focused frames must emit exactly one entry announcement"
    );

    ctx.memory_mut(|m| m.surrender_focus(init.id));
    let _ = run_hover_button_frame(&ctx, Some(egui::pos2(750.0, 550.0)), Vec::new());
    assert!(!ctx
        .data(|d| d.get_temp::<bool>(init.id.with(TOOLTIP_ANNOUNCED_KEY)))
        .unwrap_or(false));

    clear_test_announcements();
    let center = init.rect.center();
    for _ in 0..120 {
        let _ = run_hover_button_frame(&ctx, Some(center), Vec::new());
    }
    assert_eq!(
        all_announcements(),
        vec![("Helpful guidance".to_string(), "polite".to_string())],
        "120 hovered frames must emit exactly one entry announcement"
    );
}

#[test]
fn test_accessible_theory_hover_zero_inactive_and_120_frame_phonetic_speech() {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let visual_calls = AtomicUsize::new(0);
    let phonetic_calls = AtomicUsize::new(0);
    let theory = CountingTheory {
        visual: "∂u/∂t = α∇²u",
        phonetic: "partial u over partial t equals alpha del squared u",
        visual_calls: &visual_calls,
        phonetic_calls: &phonetic_calls,
    };
    clear_test_announcements();

    let mut btn_id = egui::Id::NULL;
    let mut btn_center = egui::Pos2::ZERO;
    let _ = crate::headless::run_central(&ctx, raw_frame_input(None, Vec::new()), |ui| {
        let r = ui.button("Heat PDE").accessible_theory_hover(&theory);
        btn_id = r.id;
        btn_center = r.rect.center();
    });
    assert_eq!(visual_calls.load(Ordering::SeqCst), 0);
    assert_eq!(phonetic_calls.load(Ordering::SeqCst), 0);
    assert!(all_announcements().is_empty());

    ctx.memory_mut(|m| m.request_focus(btn_id));
    let mut last_out = egui::FullOutput::default();
    for _ in 0..120 {
        last_out = crate::headless::run_central(
            &ctx,
            raw_frame_input(Some(btn_center), Vec::new()),
            |ui| {
                ui.button("Heat PDE").accessible_theory_hover(&theory);
            },
        );
    }
    assert!(egui::Tooltip::was_tooltip_open_last_frame(&ctx, btn_id));
    let has_visual_popup = last_out
        .platform_output
        .accesskit_update
        .as_ref()
        .is_some_and(|ak| {
            ak.nodes
                .iter()
                .any(|(_, n)| n.value().is_some_and(|v| v.contains("∂u/∂t = α∇²u")))
        });
    assert!(
        has_visual_popup,
        "Visual popup must render theory_description"
    );
    assert_eq!(
        all_announcements(),
        vec![(
            "partial u over partial t equals alpha del squared u".to_string(),
            "polite".to_string()
        )]
    );
}

#[test]
fn test_disabled_control_hover_shows_popup_and_speaks_once() {
    let ctx = egui::Context::default();
    clear_test_announcements();
    let mut btn_id = egui::Id::NULL;
    let mut center = egui::Pos2::ZERO;
    let _ = crate::headless::run_central(&ctx, raw_frame_input(None, Vec::new()), |ui| {
        let r = ui
            .add_enabled(false, egui::Button::new("Log Fit"))
            .accessible_hover_text("Requires positive Y values");
        btn_id = r.id;
        center = r.rect.center();
    });

    for _ in 0..15 {
        let _ =
            crate::headless::run_central(&ctx, raw_frame_input(Some(center), Vec::new()), |ui| {
                ui.add_enabled(false, egui::Button::new("Log Fit"))
                    .accessible_hover_text("Requires positive Y values");
            });
    }
    assert!(egui::Tooltip::was_tooltip_open_last_frame(&ctx, btn_id));
    assert_eq!(
        all_announcements(),
        vec![(
            "Requires positive Y values".to_string(),
            "polite".to_string()
        )]
    );
}

#[test]
fn test_scr39_pointer_hover_persistence_on_popup_without_reannouncement() {
    let ctx = egui::Context::default();
    clear_test_announcements();

    let init = run_hover_button_frame(&ctx, None, Vec::new());
    let _ = run_hover_button_frame(&ctx, Some(init.rect.center()), Vec::new());
    let _ = run_hover_button_frame(&ctx, Some(init.rect.center()), Vec::new());
    assert!(egui::Tooltip::was_tooltip_open_last_frame(&ctx, init.id));

    let tooltip_id = egui::Tooltip::tooltip_id(init.id, 0);
    let area = egui::AreaState::load(&ctx, tooltip_id).expect("tooltip area state must exist");
    let popup_pos = area.rect().center();
    assert!(!init.rect.contains(popup_pos));

    for _ in 0..12 {
        let _ = run_hover_button_frame(&ctx, Some(popup_pos), Vec::new());
        assert!(
            egui::Tooltip::was_tooltip_open_last_frame(&ctx, init.id),
            "Moving pointer onto tooltip popup must keep popup open per SCR39"
        );
    }
    let margin_pos = egui::pos2(area.rect().center().x, area.rect().max.y + 5.0);
    let _ = run_hover_button_frame(&ctx, Some(margin_pos), Vec::new());
    assert!(egui::Tooltip::was_tooltip_open_last_frame(&ctx, init.id));
    assert_eq!(all_announcements().len(), 1);

    let _ = run_hover_button_frame(&ctx, Some(egui::pos2(760.0, 560.0)), Vec::new());
    let _ = run_hover_button_frame(&ctx, Some(egui::pos2(760.0, 560.0)), Vec::new());
    assert!(!egui::Tooltip::was_tooltip_open_last_frame(&ctx, init.id));
    assert!(!ctx
        .data(|d| d.get_temp::<bool>(init.id.with(TOOLTIP_ANNOUNCED_KEY)))
        .unwrap_or(false));
}

#[test]
fn test_twin_slot_live_region_verbalizes_tex_and_preserves_snake_case() {
    clear_test_announcements();
    announce_status(r"Snapped to \Delta = \tau^2 / 4 at x = 1.2000");
    let polite_tex = with_live_region(|r| r.active_polite_message().to_owned());
    assert!(
        polite_tex.contains("Delta = tau squared / 4"),
        "TwinSlotLiveRegion must verbalize TeX commands, got: {polite_tex}"
    );
    assert!(!polite_tex.contains('\\') && !polite_tex.contains('^'));

    announce_status("Target 2^{F_{n+1}} with prime_p = 7");
    let polite_nested = with_live_region(|r| r.active_polite_message().to_owned());
    assert!(
        polite_nested.contains("prime_p = 7"),
        "TwinSlotLiveRegion must preserve snake-case identifiers, got: {polite_nested}"
    );
    assert!(
        !polite_nested.contains('{')
            && !polite_nested.contains('}')
            && !polite_nested.contains('^')
    );
}

#[test]
fn test_canvas_focus_visible_tokens_meet_wcag_3_to_1_contrast() {
    fn rel_lum(hex: &str) -> f64 {
        let hex = hex.trim_start_matches('#');
        let r = u8::from_str_radix(&hex[0..2], 16).unwrap() as f64 / 255.0;
        let g = u8::from_str_radix(&hex[2..4], 16).unwrap() as f64 / 255.0;
        let b = u8::from_str_radix(&hex[4..6], 16).unwrap() as f64 / 255.0;
        let lin = |c: f64| {
            if c <= 0.03928 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        };
        0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    }

    fn contrast(a: &str, b: &str) -> f64 {
        let (la, lb) = (rel_lum(a), rel_lum(b));
        let (hi, lo) = if la > lb { (la, lb) } else { (lb, la) };
        (hi + 0.05) / (lo + 0.05)
    }

    let pairs = [
        ("Dark", "#121214", "#facc38"),
        ("Light", "#f8f8f8", "#985200"),
        ("HighContrast", "#000000", "#ffe600"),
    ];
    for (theme, bg, ring) in pairs {
        let ratio = contrast(bg, ring);
        assert!(
            ratio >= 3.0,
            "{theme} canvas focus outline {ring} vs {bg} must meet >= 3:1 contrast (got {ratio:.2}:1)"
        );
    }
}

#[path = "accessibility_live_and_overlay_tests.rs"]
mod live_and_overlay_tests;

#[cfg(target_arch = "wasm32")]
#[path = "accessibility_wasm_tests.rs"]
mod wasm_tests;
