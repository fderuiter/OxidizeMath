use super::*;

#[test]
fn test_tabs_focused_canvas_id_keyboard_sculpt_and_tab_escape() {
    for (tool_id, tag) in [
        ("LatticeBoltzmannTool", "lbm_kb"),
        ("PotentialFlowTool", "pflow_kb"),
    ] {
        let mut tab = FluidDynamicsTab::default();
        assert!(tab.focused_canvas_id().is_none());
        let fw = tab.framework_mut().unwrap();
        fw.import_url_preset_json(Some(tool_id), None).unwrap();
        verify_canvas_keyboard_sculpt_and_escape(fw, tag);
    }
    let mut morpho = MorphogenesisTab::default();
    assert!(morpho.focused_canvas_id().is_none());
    verify_canvas_keyboard_sculpt_and_escape(morpho.framework_mut().unwrap(), "morpho_kb");
    let mut quantum = QuantumTab::default();
    assert!(quantum.focused_canvas_id().is_none());
    let qfw = quantum.framework_mut().unwrap();
    qfw.import_url_preset_json(Some("WaveSimulator"), None)
        .unwrap();
    verify_canvas_keyboard_sculpt_and_escape(qfw, "quantum_kb");
}
