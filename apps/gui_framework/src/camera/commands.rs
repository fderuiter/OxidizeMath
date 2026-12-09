#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

//! Command-palette registration and dispatch for [`super::Camera3D`].

use eframe::egui;

use super::{Camera3D, CAMERA_3D_MAX_ANGLE_RAD, CAMERA_3D_ZOOM_MAX, CAMERA_3D_ZOOM_MIN};

const CAMERA_3D_CONTEXT: &str = "Camera 3D";
const PAN_DISPATCH_STEP_PX: f32 = 12.0_f32;

#[derive(Clone, Copy)]
enum CameraTriggerSpec {
    Key(egui::Key),
    ShiftKey(egui::Key),
}

impl CameraTriggerSpec {
    fn into_trigger(self) -> egui_plot::commands::CommandTrigger {
        match self {
            Self::Key(key) => egui_plot::commands::CommandTrigger::Key(key),
            Self::ShiftKey(key) => {
                egui_plot::commands::CommandTrigger::Shortcut(egui::Modifiers::SHIFT, key)
            }
        }
    }
}

struct CameraCommandDef {
    name: &'static str,
    description: &'static str,
    trigger: CameraTriggerSpec,
    apply: fn(&mut Camera3D),
}

const CAMERA_COMMANDS: &[CameraCommandDef] = &[
    CameraCommandDef {
        name: "Pitch Up",
        description: "Rotate camera pitch upwards",
        trigger: CameraTriggerSpec::Key(egui::Key::W),
        apply: |cam| {
            cam.pitch =
                (cam.pitch - 0.1_f32).clamp(-CAMERA_3D_MAX_ANGLE_RAD, CAMERA_3D_MAX_ANGLE_RAD);
        },
    },
    CameraCommandDef {
        name: "Pitch Down",
        description: "Rotate camera pitch downwards",
        trigger: CameraTriggerSpec::Key(egui::Key::S),
        apply: |cam| {
            cam.pitch =
                (cam.pitch + 0.1_f32).clamp(-CAMERA_3D_MAX_ANGLE_RAD, CAMERA_3D_MAX_ANGLE_RAD);
        },
    },
    CameraCommandDef {
        name: "Yaw Left",
        description: "Rotate camera yaw left",
        trigger: CameraTriggerSpec::Key(egui::Key::A),
        apply: |cam| {
            cam.yaw = (cam.yaw - 0.1_f32).clamp(-CAMERA_3D_MAX_ANGLE_RAD, CAMERA_3D_MAX_ANGLE_RAD);
        },
    },
    CameraCommandDef {
        name: "Yaw Right",
        description: "Rotate camera yaw right",
        trigger: CameraTriggerSpec::Key(egui::Key::D),
        apply: |cam| {
            cam.yaw = (cam.yaw + 0.1_f32).clamp(-CAMERA_3D_MAX_ANGLE_RAD, CAMERA_3D_MAX_ANGLE_RAD);
        },
    },
    CameraCommandDef {
        name: "Zoom Out",
        description: "Zoom camera out",
        trigger: CameraTriggerSpec::Key(egui::Key::Q),
        apply: |cam| {
            cam.zoom = (cam.zoom / 1.15_f32).clamp(CAMERA_3D_ZOOM_MIN, CAMERA_3D_ZOOM_MAX);
        },
    },
    CameraCommandDef {
        name: "Zoom In",
        description: "Zoom camera in",
        trigger: CameraTriggerSpec::Key(egui::Key::E),
        apply: |cam| {
            cam.zoom = (cam.zoom * 1.15_f32).clamp(CAMERA_3D_ZOOM_MIN, CAMERA_3D_ZOOM_MAX);
        },
    },
    CameraCommandDef {
        name: "Snap to X-Axis View",
        description: "Orient camera along X-axis (YZ plane)",
        trigger: CameraTriggerSpec::Key(egui::Key::Num1),
        apply: Camera3D::snap_to_yz,
    },
    CameraCommandDef {
        name: "Snap to Y-Axis View",
        description: "Orient camera along Y-axis (XZ plane)",
        trigger: CameraTriggerSpec::Key(egui::Key::Num2),
        apply: Camera3D::snap_to_xz,
    },
    CameraCommandDef {
        name: "Snap to Z-Axis View",
        description: "Orient camera along Z-axis (XY plane)",
        trigger: CameraTriggerSpec::Key(egui::Key::Num3),
        apply: Camera3D::snap_to_xy,
    },
    CameraCommandDef {
        name: "Snap to Isometric View",
        description: "Orient camera to isometric 3D pose",
        trigger: CameraTriggerSpec::Key(egui::Key::Num4),
        apply: Camera3D::snap_to_iso,
    },
    CameraCommandDef {
        name: "Toggle Projection",
        description: "Switch between parallel and perspective 3D projection",
        trigger: CameraTriggerSpec::Key(egui::Key::P),
        apply: |cam| {
            cam.projection = cam.projection.toggle();
        },
    },
    CameraCommandDef {
        name: "Reset View",
        description: "Reset camera orientation, pan, projection, and zoom",
        trigger: CameraTriggerSpec::Key(egui::Key::R),
        apply: Camera3D::reset,
    },
    CameraCommandDef {
        name: "Pan Up",
        description: "Pan 3D viewport upwards",
        trigger: CameraTriggerSpec::ShiftKey(egui::Key::W),
        apply: |cam| cam.pan_by_pixels(egui::vec2(0.0, -PAN_DISPATCH_STEP_PX)),
    },
    CameraCommandDef {
        name: "Pan Down",
        description: "Pan 3D viewport downwards",
        trigger: CameraTriggerSpec::ShiftKey(egui::Key::S),
        apply: |cam| cam.pan_by_pixels(egui::vec2(0.0, PAN_DISPATCH_STEP_PX)),
    },
    CameraCommandDef {
        name: "Pan Left",
        description: "Pan 3D viewport left",
        trigger: CameraTriggerSpec::ShiftKey(egui::Key::A),
        apply: |cam| cam.pan_by_pixels(egui::vec2(-PAN_DISPATCH_STEP_PX, 0.0)),
    },
    CameraCommandDef {
        name: "Pan Right",
        description: "Pan 3D viewport right",
        trigger: CameraTriggerSpec::ShiftKey(egui::Key::D),
        apply: |cam| cam.pan_by_pixels(egui::vec2(PAN_DISPATCH_STEP_PX, 0.0)),
    },
];

impl Camera3D {
    pub(super) fn apply_dispatched_camera_commands(&mut self, ctx: &egui::Context) {
        use egui_plot::commands::CommandRegistryData;
        if !CommandRegistryData::has_pending_dispatch(ctx, CAMERA_3D_CONTEXT) {
            return;
        }
        for cmd in CAMERA_COMMANDS {
            if CommandRegistryData::take_dispatched(ctx, cmd.name, CAMERA_3D_CONTEXT) {
                (cmd.apply)(self);
                return;
            }
        }
    }

    pub(super) fn register_camera_commands(&self, ui: &egui::Ui) {
        use egui_plot::commands::CommandRegistryData;
        let ctx = ui.ctx();
        for cmd in CAMERA_COMMANDS {
            CommandRegistryData::register(
                ctx,
                cmd.name,
                cmd.description,
                cmd.trigger.into_trigger(),
                true,
                CAMERA_3D_CONTEXT,
            );
        }
    }
}

#[cfg(test)]
#[path = "commands_tests.rs"]
mod commands_tests;
