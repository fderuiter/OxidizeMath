#![cfg_attr(any(), verified(opt_out = "tests"))]

use egui_plot::commands::CommandRegistryData;

use super::*;

fn screen_input() -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 600.0),
        )),
        ..Default::default()
    }
}

#[test]
fn test_dispatched_snap_commands_match_camera_snap_methods() {
    type SnapFn = fn(&mut Camera3D);
    let cases: [(&str, SnapFn); 4] = [
        ("Snap to X-Axis View", Camera3D::snap_to_yz),
        ("Snap to Y-Axis View", Camera3D::snap_to_xz),
        ("Snap to Z-Axis View", Camera3D::snap_to_xy),
        ("Snap to Isometric View", Camera3D::snap_to_iso),
    ];

    for (cmd_name, snap_fn) in cases {
        let ctx = egui::Context::default();
        let mut dispatched_cam = Camera3D::new(0.9_f32, -0.7_f32, 1.4_f32);
        let mut direct_cam = dispatched_cam;
        snap_fn(&mut direct_cam);

        CommandRegistryData::dispatch(&ctx, cmd_name, CAMERA_3D_CONTEXT);
        dispatched_cam.apply_dispatched_camera_commands(&ctx);

        assert!(
            !CommandRegistryData::has_pending_dispatch(&ctx, CAMERA_3D_CONTEXT),
            "Command '{cmd_name}' must be consumed by apply_dispatched_camera_commands"
        );
        assert_eq!(
            dispatched_cam.pitch, direct_cam.pitch,
            "pitch mismatch for '{cmd_name}'"
        );
        assert_eq!(
            dispatched_cam.yaw, direct_cam.yaw,
            "yaw mismatch for '{cmd_name}'"
        );
    }
}

#[test]
fn test_every_registered_camera_command_is_handled_by_dispatch() {
    let ctx = egui::Context::default();
    let cam = Camera3D::default();
    let _ = ctx.run(screen_input(), |sub_ctx| {
        egui::CentralPanel::default().show(sub_ctx, |ui| {
            cam.register_camera_commands(ui);
        });
    });

    let registered = ctx
        .data(|d| d.get_temp::<CommandRegistryData>(egui::Id::new("CMD_REGISTRY")))
        .expect("CMD_REGISTRY must be populated by register_camera_commands");
    let camera_cmds: Vec<String> = registered
        .commands
        .into_iter()
        .filter(|c| c.context == CAMERA_3D_CONTEXT)
        .map(|c| c.name)
        .collect();

    assert_eq!(
        camera_cmds.len(),
        CAMERA_COMMANDS.len(),
        "All CAMERA_COMMANDS entries must be registered"
    );

    for name in camera_cmds {
        let mut target = Camera3D::new(0.3_f32, -0.4_f32, 1.2_f32);
        CommandRegistryData::dispatch(&ctx, &name, CAMERA_3D_CONTEXT);
        assert!(
            CommandRegistryData::has_pending_dispatch(&ctx, CAMERA_3D_CONTEXT),
            "Dispatch must be pending before applying '{name}'"
        );
        target.apply_dispatched_camera_commands(&ctx);
        assert!(
            !CommandRegistryData::has_pending_dispatch(&ctx, CAMERA_3D_CONTEXT),
            "Registered Camera 3D command '{name}' was NOT consumed by apply_dispatched_camera_commands"
        );
    }
}
