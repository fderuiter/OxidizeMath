//! Deferred end-of-frame 3D mesh and Gaussian splat export dispatch and action-bar buttons.

#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::export_ui::export_action_button;
use super::*;
use crate::oxidize_core::mesh::{
    export_colored_mesh_to_ply_binary, export_mesh_to_obj_string, export_mesh_to_ply_binary,
    export_mesh_to_stl_binary, Mesh,
};
use eframe::egui;

fn resolve_solid_mesh(tool: &dyn InteractiveTool) -> Option<Result<Mesh, crate::GuiError>> {
    if let Some(mesh_res) = tool.export_mesh_3d() {
        return Some(mesh_res);
    }
    tool.export_colored_mesh_3d()
        .map(|res| res.map(|cm| cm.mesh))
}

/// Renders `Export STL`, `Export PLY`, and `Export OBJ` toolbar/menu buttons for 3D-capable tools.
pub(in crate::framework) fn render_3d_export_action_items(
    fw: &mut SimulationFramework,
    ui: &mut egui::Ui,
    caps: ExportCapabilities,
    close_on_click: bool,
) {
    if !caps.has_3d_export() {
        return;
    }
    let stl_tip = if caps.stl {
        "Export watertight binary STL 3D mesh for 3D printing"
    } else {
        caps.stl_disabled_reason
    };
    if export_action_button(ui, caps.stl, "Export STL", stl_tip, close_on_click) {
        fw.queue_export(ExportFormat::Stl);
    }

    let ply_tip = if caps.ply {
        "Export binary PLY 3D model (colored mesh or 3DGS splat scene)"
    } else {
        caps.ply_disabled_reason
    };
    if export_action_button(ui, caps.ply, "Export PLY", ply_tip, close_on_click) {
        fw.queue_export(ExportFormat::Ply);
    }

    let obj_tip = if caps.obj {
        "Export Wavefront OBJ 3D triangle mesh"
    } else {
        caps.obj_disabled_reason
    };
    if export_action_button(ui, caps.obj, "Export OBJ", obj_tip, close_on_click) {
        fw.queue_export(ExportFormat::Obj);
    }
}

/// Dispatches a queued `Stl`, `Ply`, or `Obj` 3D export request at end-of-frame.
pub(in crate::framework) fn dispatch_3d_export(
    fw: &mut SimulationFramework,
    format: ExportFormat,
    target: ExportTarget,
    _ctx: Option<&egui::Context>,
) {
    if target == ExportTarget::Clipboard {
        fw.set_export_status(
            ExportStatusSeverity::Warning,
            "Clipboard export is unavailable for 3D models; save STL, PLY, or OBJ to disk.",
        );
        return;
    }
    let Some(tool) = &fw.active_tool else {
        return;
    };
    let caps = tool.export_capabilities();
    let tool_name = tool.name().to_string();
    match format {
        ExportFormat::Stl => dispatch_stl_file(fw, &tool_name, caps),
        ExportFormat::Ply => dispatch_ply_file(fw, &tool_name, caps),
        ExportFormat::Obj => dispatch_obj_file(fw, &tool_name, caps),
        _ => {}
    }
}

pub(in crate::framework) fn dispatch_stl_file(
    fw: &mut SimulationFramework,
    tool_name: &str,
    caps: ExportCapabilities,
) {
    if !caps.stl {
        fw.set_export_status(ExportStatusSeverity::Warning, caps.stl_disabled_reason);
        return;
    }
    let Some(mesh_res) = fw.active_tool.as_deref().and_then(resolve_solid_mesh) else {
        fw.set_export_status(
            ExportStatusSeverity::Error,
            format!("No 3D mesh available to export as STL from {tool_name}."),
        );
        return;
    };
    match mesh_res.and_then(|mesh| {
        (export_mesh_to_stl_binary(&mesh).map_err(|e| e.to_string())).map_err(crate::GuiError::from)
    }) {
        Ok(bytes) => {
            let filename = crate::framework::export_persistence::build_export_filename(
                tool_name,
                ExportFormat::Stl,
            );
            crate::framework::export_persistence::complete_file_export(
                fw,
                ExportFormat::Stl,
                &filename,
                &bytes,
                None,
                ExportFormat::Stl.filter_name(),
                "3D STL export failed",
            );
        }
        Err(err) => fw.set_export_status(
            ExportStatusSeverity::Error,
            format!("3D STL export failed: {err}"),
        ),
    }
}

pub(in crate::framework) fn dispatch_ply_file(
    fw: &mut SimulationFramework,
    tool_name: &str,
    caps: ExportCapabilities,
) {
    if !caps.ply {
        fw.set_export_status(ExportStatusSeverity::Warning, caps.ply_disabled_reason);
        return;
    }
    let Some(bytes_res) = serialize_active_tool_ply(fw) else {
        fw.set_export_status(
            ExportStatusSeverity::Error,
            format!("No 3D PLY geometry available to export from {tool_name}."),
        );
        return;
    };
    match bytes_res {
        Ok(bytes) => {
            let filename = crate::framework::export_persistence::build_export_filename(
                tool_name,
                ExportFormat::Ply,
            );
            crate::framework::export_persistence::complete_file_export(
                fw,
                ExportFormat::Ply,
                &filename,
                &bytes,
                None,
                ExportFormat::Ply.filter_name(),
                "3D PLY export failed",
            );
        }
        Err(err) => fw.set_export_status(
            ExportStatusSeverity::Error,
            format!("3D PLY export failed: {err}"),
        ),
    }
}

pub(in crate::framework) fn serialize_active_tool_ply(
    fw: &SimulationFramework,
) -> Option<Result<Vec<u8>, crate::GuiError>> {
    let tool = fw.active_tool.as_deref()?;
    if let Some(splat_res) = tool.export_splat_ply_3d() {
        return Some(splat_res);
    }
    if let Some(colored_res) = tool.export_colored_mesh_3d() {
        return Some(colored_res.and_then(|cm| {
            (export_colored_mesh_to_ply_binary(&cm).map_err(|e| e.to_string()))
                .map_err(crate::GuiError::from)
        }));
    }
    tool.export_mesh_3d().map(|res| {
        res.and_then(|m| {
            (export_mesh_to_ply_binary(&m).map_err(|e| e.to_string()))
                .map_err(crate::GuiError::from)
        })
    })
}

pub(in crate::framework) fn dispatch_obj_file(
    fw: &mut SimulationFramework,
    tool_name: &str,
    caps: ExportCapabilities,
) {
    if !caps.obj {
        fw.set_export_status(ExportStatusSeverity::Warning, caps.obj_disabled_reason);
        return;
    }
    let Some(mesh_res) = fw.active_tool.as_deref().and_then(resolve_solid_mesh) else {
        fw.set_export_status(
            ExportStatusSeverity::Error,
            format!("No 3D mesh available to export as OBJ from {tool_name}."),
        );
        return;
    };
    match mesh_res.and_then(|mesh| {
        (export_mesh_to_obj_string(&mesh).map_err(|e| e.to_string())).map_err(crate::GuiError::from)
    }) {
        Ok(obj_text) => {
            let filename = crate::framework::export_persistence::build_export_filename(
                tool_name,
                ExportFormat::Obj,
            );
            let bytes = obj_text.as_bytes().to_vec();
            crate::framework::export_persistence::complete_file_export(
                fw,
                ExportFormat::Obj,
                &filename,
                &bytes,
                Some(obj_text),
                ExportFormat::Obj.filter_name(),
                "3D OBJ export failed",
            );
        }
        Err(err) => fw.set_export_status(
            ExportStatusSeverity::Error,
            format!("3D OBJ export failed: {err}"),
        ),
    }
}
