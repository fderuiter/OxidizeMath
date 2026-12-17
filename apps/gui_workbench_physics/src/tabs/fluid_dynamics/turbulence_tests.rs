use super::*;
use crate::app::{theme, MotionPreference};
use crate::framework::{scoped_panel_id, InteractiveTool, PaneSidePanel};

#[test]
fn test_turbulence_auto_pauses_on_frame_1_when_collapsed_under_reduced_motion() {
    let ctx = egui::Context::default();
    theme::publish_input_and_motion_preferences(&ctx, true, MotionPreference::Reduced);

    let mut tool = TurbulenceTool::default();
    assert!(
        !tool.paused,
        "TurbulenceTool::default() should start unpaused"
    );

    let mut collapsed_after = false;
    let _ = ctx.run(egui::RawInput::default(), |ctx| {
        egui::CentralPanel::default().show(ctx, |ui| {
            let panel_id = scoped_panel_id(ui, "turbulence_controls");
            PaneSidePanel::set_collapsed(ctx, panel_id, true);
            tool.show_inside(ui);
            collapsed_after = PaneSidePanel::is_collapsed(ctx, panel_id);
        });
    });

    assert!(collapsed_after, "side panel should remain collapsed");
    assert!(
        tool.paused,
        "TurbulenceTool must auto-pause on frame 1 when reduced motion is active and its side panel starts collapsed"
    );
    assert!(
        tool.time.abs() < f64::EPSILON,
        "TurbulenceTool must not advance simulation time on frame 1 when auto-paused (got {})",
        tool.time
    );
}
