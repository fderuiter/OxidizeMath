#![cfg_attr(any(), verified(opt_out = "tests"))]

use crate::framework::{
    InteractiveTool, SimulationFramework, ToolCapabilities, ToolCapabilitiesMut, ToolExporter,
};
use std::sync::Arc;

struct EmptyTool;
impl oxidizemath::scientific_metadata::theory::TheoryDescribable for EmptyTool {
    fn theory_description(&self) -> String {
        "Empty".to_string()
    }
    fn phonetic_description(&self) -> String {
        "Empty".to_string()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
    fn theory_citation(&self) -> String {
        "None".to_string()
    }
}
impl InteractiveTool for EmptyTool {
    fn name(&self) -> &'static str {
        "Empty Tool"
    }
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn capabilities(&self) -> ToolCapabilities<'_> {
        ToolCapabilities {
            exporter: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn ToolCapabilitiesMut> {
        Some(self)
    }
}
impl ToolCapabilitiesMut for EmptyTool {
    fn exporter_mut(&mut self) -> Option<&mut dyn ToolExporter> {
        Some(self)
    }
}
impl ToolExporter for EmptyTool {
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        Vec::new()
    }
}

#[test]
fn test_clipboard_empty_and_no_tool_edge_cases() {
    let ctx = eframe::egui::Context::default();
    let mut framework = SimulationFramework::new("analysis");
    framework.active_tool = None;
    framework.queue_clipboard_export();
    framework.dispatch_pending_exports_with_ctx(&ctx);
    let msg_none = framework.export.status_message.clone().unwrap();
    assert!(msg_none.contains("No active simulation tool"));

    framework.active_tool = Some(Box::new(EmptyTool));
    framework.queue_clipboard_export();
    framework.dispatch_pending_exports_with_ctx(&ctx);
    let msg_empty = framework.export.status_message.clone().unwrap();
    assert!(msg_empty.contains("No dataset points available"));
    assert!(framework.export.queue.last_clipboard_content.is_none());
}

#[test]
fn test_clipboard_unavailable_and_confirmation_timeout() {
    let mut fw_err = SimulationFramework::new("analysis");
    fw_err.export.queue.custom_clipboard_writer = Some(Arc::new(|_| {
        Err(crate::GuiError::io("display unavailable"))
    }));
    fw_err.queue_clipboard_export();
    let ctx = eframe::egui::Context::default();
    let _ = gui_framework::headless::run(&ctx, eframe::egui::RawInput::default(), |ctx| {
        fw_err.show(ctx, "test_cb_err");
    });
    let err_status = fw_err.export.queue.status.as_ref().unwrap();
    assert!(err_status.is_error);
    assert!(err_status.message.contains("Export CSV"));

    let mut fw_ok = SimulationFramework::new("analysis");
    fw_ok.queue_clipboard_export();
    for (time, expect_visible) in [(1.0, true), (2.0, true), (6.0, false)] {
        let input = eframe::egui::RawInput {
            time: Some(time),
            ..Default::default()
        };
        let _ = gui_framework::headless::run(&ctx, input, |ctx| fw_ok.show(ctx, "test_cb_timeout"));
        assert_eq!(fw_ok.export.queue.status.is_some(), expect_visible);
    }
}
