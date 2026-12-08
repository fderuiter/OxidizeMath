#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use crate::framework::SimulationFramework;
use crate::framework::ToolExporter as _;
use crate::framework::ToolPersistence as _;
use crate::presets::{serialize_compact_preset_envelope, PresetDialogState};
use federated_registry::Severity;
use std::sync::mpsc::channel;

#[test]
fn test_serialized_graph_state_rejects_near_u32_max_and_stale_counter() {
    let valid_boundary = SerializedGraphState {
        node_positions: BTreeMap::new(),
        edges: Vec::new(),
        selected_node: None,
        next_node_id: snapshot::MAX_NEXT_NODE_ID,
        edge_latencies: Vec::new(),
        congestion: BraessCongestionConfig::default(),
    };
    assert!(valid_boundary.validate().is_ok());

    for bad_next in [
        snapshot::MAX_NEXT_NODE_ID + 1,
        (u32::MAX - 1) as usize,
        u32::MAX as usize,
    ] {
        let near_max = SerializedGraphState {
            node_positions: BTreeMap::new(),
            edges: Vec::new(),
            selected_node: None,
            next_node_id: bad_next,
            edge_latencies: Vec::new(),
            congestion: BraessCongestionConfig::default(),
        };
        assert!(
            near_max.validate().is_err(),
            "expected next_node_id {bad_next} to fail headroom check"
        );
    }

    let mut positions = BTreeMap::new();
    positions.insert(5, (10.0, 20.0));
    for stale_next in [0, 3, 5] {
        let stale = SerializedGraphState {
            node_positions: positions.clone(),
            edges: Vec::new(),
            selected_node: Some(5),
            next_node_id: stale_next,
            edge_latencies: Vec::new(),
            congestion: BraessCongestionConfig::default(),
        };
        assert!(
            stale.validate().is_err(),
            "expected next_node_id {stale_next} <= max node ID 5 to be rejected"
        );
    }
}

fn assert_graph_import_rejected(
    framework: &mut SimulationFramework,
    bad_cfg: &serde_json::Value,
    baseline: &str,
) {
    let raw_str = bad_cfg.to_string();
    assert!(framework
        .active_tool
        .as_mut()
        .unwrap()
        .try_load_state(&raw_str)
        .is_err());
    assert_eq!(
        framework
            .active_tool
            .as_ref()
            .unwrap()
            .save_state()
            .as_deref(),
        Some(baseline)
    );

    let env = serialize_compact_preset_envelope("Graph Editor", "graph_theory", bad_cfg)
        .expect("envelope");
    let mut dialog = PresetDialogState::default();
    let (tx, rx) = channel();
    dialog.import_rx = Some(rx);
    tx.send(Ok(("bad_graph.json".to_string(), env.clone())))
        .unwrap();
    let loaded = dialog.poll_pending_import(|js| {
        framework
            .active_tool
            .as_mut()
            .unwrap()
            .import_preset_json(js)
    });
    assert!(!loaded);
    assert!(dialog.toast_error.is_some());
    let events = crate::telemetry::poll_app_telemetry();
    assert!(events
        .iter()
        .any(|e| e.source == "PresetSerialization" && e.severity == Severity::Warning));

    assert!(framework
        .import_url_preset_json(Some("GraphEditorTool"), Some(&env))
        .is_err());
    assert_eq!(
        framework
            .active_tool
            .as_ref()
            .unwrap()
            .save_state()
            .as_deref(),
        Some(baseline)
    );
}

#[test]
fn test_graph_editor_loader_and_url_preset_fail_fast_preserve_state() {
    let _ = crate::telemetry::poll_app_telemetry();
    let mut framework = SimulationFramework::new("graph_theory");
    assert!(framework.select_tool_by_name("Graph Editor"));
    {
        let tool = framework
            .active_tool
            .as_mut()
            .unwrap()
            .as_any_mut()
            .unwrap()
            .downcast_mut::<GraphEditorTool>()
            .unwrap();
        tool.click_add_node(Pos2::new(120.0, 140.0));
    }
    let baseline = framework
        .active_tool
        .as_ref()
        .unwrap()
        .save_state()
        .unwrap();

    let overflow_cfg = serde_json::json!({
        "node_positions": {"0": [10.0, 20.0]},
        "edges": [],
        "selected_node": 0,
        "next_node_id": u32::MAX
    });
    let stale_cfg = serde_json::json!({
        "node_positions": {"4": [10.0, 20.0]},
        "edges": [],
        "selected_node": 4,
        "next_node_id": 4
    });

    assert_graph_import_rejected(&mut framework, &overflow_cfg, &baseline);
    assert_graph_import_rejected(&mut framework, &stale_cfg, &baseline);
}

#[test]
fn test_click_and_keyboard_node_insertion_saturate_cleanly_at_u32_max() {
    let mut tool = GraphEditorTool::default();
    let viewport = egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(800.0, 600.0));

    tool.next_node_id = (u32::MAX as usize) - 1;
    tool.click_add_node(Pos2::new(50.0, 60.0));
    assert_eq!(tool.node_positions.len(), 1);
    assert!(tool.node_positions.contains_key(&((u32::MAX as usize) - 1)));
    assert_eq!(tool.next_node_id, u32::MAX as usize);
    assert_eq!(tool.undo_stack.len(), 1);

    for capped_id in [u32::MAX as usize, usize::MAX] {
        tool.next_node_id = capped_id;
        crate::accessibility::clear_test_announcements();
        let undo_len_before = tool.undo_stack.len();

        tool.click_add_node(Pos2::new(200.0, 220.0));
        assert_eq!(tool.node_positions.len(), 1);
        assert_eq!(tool.graph.graph.node_count(), 1);
        assert_eq!(tool.undo_stack.len(), undo_len_before);

        tool.insert_node_from_keyboard(viewport);
        assert_eq!(tool.node_positions.len(), 1);
        assert_eq!(tool.graph.graph.node_count(), 1);
        assert_eq!(tool.undo_stack.len(), undo_len_before);

        let msgs = crate::accessibility::all_announcements();
        assert_eq!(
            msgs.iter()
                .filter(|(m, _)| m.contains("node identifier limit reached"))
                .count(),
            2
        );
    }
}

fn build_bounded_state(node_count: usize, edge_count: usize) -> SerializedGraphState {
    let mut node_positions = BTreeMap::new();
    for i in 0..node_count {
        node_positions.insert(i, ((i % 25) as f32 * 18.0, (i / 25) as f32 * 18.0));
    }
    let mut edges = Vec::with_capacity(edge_count);
    'outer: for step in 1..node_count.max(2) {
        for u in 0..node_count {
            if edges.len() >= edge_count {
                break 'outer;
            }
            let v = (u + step) % node_count;
            if u < v {
                edges.push((u, v, 1.0));
            }
        }
    }
    SerializedGraphState {
        node_positions,
        edges,
        selected_node: (node_count > 0).then_some(0),
        next_node_id: node_count,
        edge_latencies: Vec::new(),
        congestion: BraessCongestionConfig::default(),
    }
}

#[test]
fn test_serialized_graph_state_enforces_max_nodes_and_max_edges() {
    let max_valid = build_bounded_state(MAX_GRAPH_NODES, MAX_GRAPH_EDGES);
    assert_eq!(max_valid.node_positions.len(), MAX_GRAPH_NODES);
    assert_eq!(max_valid.edges.len(), MAX_GRAPH_EDGES);
    assert!(max_valid.validate().is_ok());

    let mut tool = GraphEditorTool::default();
    let max_json = serde_json::to_string(&max_valid).unwrap();
    assert!(tool.try_load_state(&max_json).is_ok());
    assert!(tool.has_finite_parameters());
    let layout = math_explorer::pure_math::graph_theory::layout::force_directed_layout(
        &tool.graph,
        (100.0, 100.0, 700.0, 500.0),
        100,
    );
    assert_eq!(layout.len(), MAX_GRAPH_NODES);
    assert!(layout.values().all(|(x, y)| x.is_finite() && y.is_finite()));
    tool.apply_layout(&layout);
    let opts = egui_plot::export::ExportOptions::default();
    let img = egui_plot::export_primitives::render_primitives_image(
        &tool.export_plot_primitives(),
        &opts,
    )
    .expect("bounded graph primitives render");
    let png = egui_plot::export::color32_image_to_png(&img).expect("encode PNG");
    assert!(!png.is_empty());
    if let Ok(out_path) = std::env::var("OXIDIZE_CAPTURE_GRAPH_PNG") {
        std::fs::write(out_path, &png).expect("write verification PNG");
    }

    let too_many_nodes = build_bounded_state(MAX_GRAPH_NODES + 1, 0);
    assert!(too_many_nodes.validate().is_err());

    let too_many_edges = build_bounded_state(80, MAX_GRAPH_EDGES + 1);
    assert_eq!(too_many_edges.edges.len(), MAX_GRAPH_EDGES + 1);
    assert!(too_many_edges.validate().is_err());

    let mut fw = SimulationFramework::new("graph_theory");
    assert!(fw.select_tool_by_name("GraphEditorTool"));
    let baseline = fw.active_tool.as_ref().unwrap().save_state().unwrap();
    assert_graph_import_rejected(
        &mut fw,
        &serde_json::to_value(&too_many_nodes).unwrap(),
        &baseline,
    );
    assert_graph_import_rejected(
        &mut fw,
        &serde_json::to_value(&too_many_edges).unwrap(),
        &baseline,
    );
}

#[test]
fn test_interactive_node_and_edge_handlers_enforce_caps_without_orphan_undo() {
    let viewport = egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(800.0, 600.0));
    let mut tool = GraphEditorTool::default();
    let near_cap_json =
        serde_json::to_string(&build_bounded_state(MAX_GRAPH_NODES - 2, 0)).unwrap();
    tool.try_load_state(&near_cap_json).unwrap();

    // Hub stamp requesting 5 spokes with 2 slots left stamps hub + 1 spoke = MAX_GRAPH_NODES
    tool.stamp_hub_at(Pos2::new(300.0, 300.0));
    assert_eq!(tool.node_positions.len(), MAX_GRAPH_NODES);
    let undo_at_node_cap = tool.undo_stack.len();

    crate::accessibility::clear_test_announcements();
    tool.click_add_node(Pos2::new(40.0, 40.0));
    tool.insert_node_from_keyboard(viewport);
    tool.stamp_hub_at(Pos2::new(400.0, 300.0));
    assert_eq!(tool.node_positions.len(), MAX_GRAPH_NODES);
    assert_eq!(tool.undo_stack.len(), undo_at_node_cap);

    // Edge cap: existing weight updates still work, new edge insertions are blocked cleanly
    let edge_cap_json = serde_json::to_string(&build_bounded_state(80, MAX_GRAPH_EDGES)).unwrap();
    tool.try_load_state(&edge_cap_json).unwrap();
    let (u0, v0, _) = tool.edges[0];
    assert!(tool.upsert_signed_edge(u0, v0, -2.5));
    assert!(!tool.upsert_signed_edge(0, 79, 1.0));
    let undo_at_edge_cap = tool.undo_stack.len();

    tool.selected_node = Some(0);
    tool.hovered_node = Some(79);
    tool.handle_edge_click_selection();
    tool.selected_node = Some(0);
    tool.hovered_node = Some(79);
    tool.click_add_edge();
    tool.selected_node = Some(79);
    tool.connect_selected_node_to_next();
    assert_eq!(tool.edges.len(), MAX_GRAPH_EDGES);
    assert_eq!(tool.undo_stack.len(), undo_at_edge_cap);
}

#[test]
fn test_shared_bus_and_topology_hydration_clamp_to_graph_caps() {
    use crate::app::data_bus::{SharedGraph, SharedNode};
    use crate::tabs::graph_theory::shared_topology::SharedGraphTopology;

    let nodes: Vec<SharedNode> = (0..(MAX_GRAPH_NODES + 40))
        .map(|id| SharedNode {
            id,
            norm_pos: [0.25, 0.5],
        })
        .collect();
    let edges: Vec<(usize, usize, f64)> = (0..(MAX_GRAPH_EDGES + 50))
        .map(|i| (i % MAX_GRAPH_NODES, (i + 1) % MAX_GRAPH_NODES, 1.0))
        .collect();
    let shared = SharedGraph {
        revision: 1,
        nodes,
        edges: edges.clone(),
    };

    let mut tool = GraphEditorTool::default();
    tool.hydrate_from_shared_graph(&shared);
    assert_eq!(tool.node_positions.len(), MAX_GRAPH_NODES);
    assert_eq!(tool.edges.len(), MAX_GRAPH_EDGES);
    assert!(tool.has_finite_parameters());

    let mut topo_nodes = BTreeMap::new();
    for id in 0..(MAX_GRAPH_NODES + 20) {
        topo_nodes.insert(id, (10.0, 20.0));
    }
    let topo = SharedGraphTopology {
        nodes: topo_nodes,
        edges,
        directed: false,
        source_node: None,
        sink_node: None,
        edge_latencies: Vec::new(),
        revision: 2,
    };
    tool.apply_shared_topology(&topo);
    assert_eq!(tool.node_positions.len(), MAX_GRAPH_NODES);
    assert_eq!(tool.edges.len(), MAX_GRAPH_EDGES);
    assert!(tool.has_finite_parameters());
}
