#![cfg_attr(any(), verified(opt_out = "tests"))]

use eframe::egui;

mod accessibility_modal_tests;
mod accessibility_status_tests;
mod callout_overlay_tests;
mod challenge_hud_tests;
mod deferred_export_tests;
mod export_clipboard_tests;
mod export_gif_job_tests;
mod export_queue_tests;
mod maturity_badge_tests;
mod panel_splitter_tests;
mod persistence_extras_tests;
mod plot_persistence_session_tests;
mod state_guard_tests;
mod state_revision_audit_tests;
#[cfg(not(target_arch = "wasm32"))]
mod theory_links_coverage_tests;
mod theory_links_tests;
mod traceability_tests;
mod url_state_tests;

pub(super) fn raw_frame_input(
    hover_pos: Option<egui::Pos2>,
    events: Vec<egui::Event>,
) -> egui::RawInput {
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

pub(super) fn escape_key_events() -> Vec<egui::Event> {
    vec![egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }]
}

pub(super) struct MockUrlTool {
    pub(super) url_payload: Option<String>,
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for MockUrlTool {
    fn theory_description(&self) -> String {
        "Mock URL tool".into()
    }
    fn phonetic_description(&self) -> String {
        "Mock URL tool".into()
    }
    fn theory_citation(&self) -> String {
        "Mock (2026)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        Default::default()
    }
}

impl crate::framework::InteractiveTool for MockUrlTool {
    fn name(&self) -> &'static str {
        "MockUrlTool"
    }
    fn domain(&self) -> &'static str {
        "chaos"
    }
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for MockUrlTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for MockUrlTool {
    fn save_state(&self) -> Option<String> {
        self.url_payload.clone()
    }
}
