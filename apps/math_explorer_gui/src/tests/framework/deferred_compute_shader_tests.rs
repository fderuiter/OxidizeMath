//! Audit and end-to-end deferred dispatch tests for [`ExportFormat::WgslCompute`].

use super::super::*;
use crate::math_commons::ast::MAX_GLSL_OUTPUT_BYTES;
use eframe::egui;
use std::sync::{Arc, Mutex};

pub(super) fn verify_compute_shader_capability(
    meta_id: &str,
    tool: &dyn InteractiveTool,
    caps: ExportCapabilities,
) -> bool {
    if !caps.compute_shader {
        assert!(
            !caps.compute_shader_disabled_reason.is_empty(),
            "{meta_id} disables compute_shader export without an explanatory reason"
        );
        return false;
    }
    assert!(
        caps.compute_shader_disabled_reason.is_empty(),
        "{meta_id} advertises compute_shader export but has non-empty disabled reason"
    );
    let wgsl = tool
        .export_compute_shader_wgsl()
        .unwrap_or_else(|e| panic!("Compute WGSL failed for {meta_id}: {e}"));
    assert!(
        wgsl.contains("@compute")
            && wgsl.contains("@workgroup_size(")
            && wgsl.contains("fn cs_main(")
            && wgsl.len() <= MAX_GLSL_OUTPUT_BYTES,
        "Invalid or oversized Compute WGSL entrypoint for {meta_id}"
    );
    true
}

fn assert_compute_wgsl_clipboard_export(
    ctx: &egui::Context,
    raw_input: &egui::RawInput,
    tool_id: &str,
    fw: &mut SimulationFramework,
    captured_clip: &Arc<Mutex<Vec<String>>>,
    file_wgsl: &str,
) {
    let _ = gui_framework::headless::run(ctx, raw_input.clone(), |ctx| {
        fw.queue_shader_clipboard_export(ExportFormat::WgslCompute);
        fw.show(ctx, "compute_wgsl_clip_audit");
    });
    assert_eq!(
        fw.export.status_severity,
        ExportStatusSeverity::Success,
        "Clipboard WGSL export failed for {tool_id}: {:?}",
        fw.export.status_message
    );
    let clip_wgsl = fw
        .export
        .queue
        .last_clipboard_content
        .as_deref()
        .unwrap_or_else(|| {
            panic!(
                "clipboard compute wgsl not recorded for {tool_id}: {:?}",
                fw.export.status_message
            )
        });
    assert_eq!(
        clip_wgsl, file_wgsl,
        "Recorded clipboard WGSL mismatch for {tool_id}: {:?}",
        fw.export.status_message
    );
    let writes = captured_clip.lock().unwrap();
    assert_eq!(
        writes.as_slice(),
        &[file_wgsl.to_owned()],
        "Captured clipboard WGSL mismatch for {tool_id}: {:?}",
        fw.export.status_message
    );
    assert!(
        clip_wgsl.contains("fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>)"),
        "Missing compute entry point in clipboard WGSL for {tool_id}: {:?}",
        fw.export.status_message
    );
}

fn verify_compute_shader_tool_export(
    ctx: &egui::Context,
    raw_input: &egui::RawInput,
    tool_id: &str,
    expected_filename: &str,
) {
    let meta = inventory::iter::<crate::framework::ToolMetadata>
        .into_iter()
        .find(|m| m.id == tool_id)
        .unwrap_or_else(|| panic!("Missing registered compute_shader tool {tool_id}"));
    let tool = (meta.build)();
    assert!(
        tool.export_capabilities().compute_shader,
        "{tool_id} must advertise compute_shader"
    );

    let mut fw = SimulationFramework::new("__audit_compute_wgsl__");
    let captured_clip = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&captured_clip);
    fw.export.queue.custom_clipboard_writer = Some(Arc::new(move |text| {
        sink.lock().unwrap().push(text.to_owned());
        Ok(())
    }));
    fw.active_tool = Some(tool);

    let _ = gui_framework::headless::run(ctx, raw_input.clone(), |ctx| {
        fw.queue_export(ExportFormat::WgslCompute);
        fw.show(ctx, "compute_wgsl_file_audit");
    });
    assert_eq!(
        fw.export.status_severity,
        ExportStatusSeverity::Success,
        "File WGSL export failed for {tool_id}: {:?}",
        fw.export.status_message
    );
    assert_eq!(
        fw.export.queue.last_exported_filename.as_deref(),
        Some(expected_filename)
    );
    let file_wgsl = fw
        .export
        .queue
        .last_exported_content
        .clone()
        .unwrap_or_else(|| {
            panic!(
                "compute wgsl content not recorded for {tool_id}: {:?}",
                fw.export.status_message
            )
        });
    assert!(file_wgsl.contains("@compute") && file_wgsl.contains("@workgroup_size("));

    assert_compute_wgsl_clipboard_export(
        ctx,
        raw_input,
        tool_id,
        &mut fw,
        &captured_clip,
        &file_wgsl,
    );
}

#[test]
fn test_deferred_wgsl_compute_file_and_clipboard_exports_across_five_domain_tools() {
    let compute_ids = [
        (
            "VolumetricFieldStudioTool",
            "volumetric_field_studio_compute.wgsl",
        ),
        ("MorphogenesisTool", "turing_morphogenesis_compute.wgsl"),
        ("WaveSimulator", "wave_simulator_compute.wgsl"),
        ("OdeSolverTool", "ode_solvers_compute.wgsl"),
        (
            "MonteCarloWorkbenchTool",
            "monte_carlo___bootstrap_workbench_compute.wgsl",
        ),
    ];
    let ctx = egui::Context::default();
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::Vec2::new(1024.0, 768.0),
        )),
        ..Default::default()
    };

    for (tool_id, expected_filename) in compute_ids {
        verify_compute_shader_tool_export(&ctx, &raw_input, tool_id, expected_filename);
    }
}
