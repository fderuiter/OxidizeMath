#![cfg_attr(any(), verified(opt_out = "tests"))]

use super::*;
use crate::tabs::graph_theory::graph_editor::GraphEditorTool;

#[test]
fn test_braess_paradox_latency_jump_150_to_200_and_nash_trap_callout() {
    let mut tool = GraphEditorTool::default();
    tool.load_braess_preset(false);

    let summary_without = tool.braess.status.expect("Wardrop without shortcut");
    assert!(
        (summary_without.commuter_latency - 1.50).abs() < 1e-6,
        "Expected 1.50 latency without u->v shortcut, got {}",
        summary_without.commuter_latency
    );
    assert!((summary_without.beckmann_potential - 1.25).abs() < 1e-6);

    tool.set_braess_shortcut(true);
    let summary_with = tool.braess.status.expect("Wardrop with shortcut");
    assert!(
        (summary_with.commuter_latency - 2.00).abs() < 1e-6,
        "Expected 2.00 latency with zero-cost u->v shortcut, got {}",
        summary_with.commuter_latency
    );
    assert!((summary_with.beckmann_potential - 1.00).abs() < 1e-6);
    assert_eq!(tool.braess.without_shortcut_latency, Some(1.50));

    let trap_callout = tool
        .braess
        .callout_manager
        .callouts()
        .iter()
        .find(|c| c.tag.as_deref() == Some("nash_trap"))
        .expect("nash_trap callout must be set");
    assert!(trap_callout.text.contains("Nash Trap"));
    assert!(trap_callout.text.contains("1.50 -> 2.00"));
}

#[test]
fn test_frank_wolfe_zero_heap_allocations_under_verified_allocator() {
    let mut tool = GraphEditorTool::default();
    tool.load_braess_preset(true);

    let mut flows = vec![0.0; tool.edges.len()];
    let mut lats = vec![0.0; tool.edges.len()];
    let _ = solve_wardrop_in_place(
        &mut tool.braess.scratch,
        0,
        3,
        1.0,
        None,
        &mut flows,
        &mut lats,
    )
    .unwrap();

    let summary = {
        let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (res, _) = crate::verified_engine::engine::VerifiedEngine::run_verified(|| {
            solve_wardrop_in_place(
                &mut tool.braess.scratch,
                0,
                3,
                1.0,
                None,
                &mut flows,
                &mut lats,
            )
        });
        res.unwrap()
    };
    assert!((summary.commuter_latency - 2.00).abs() < 1e-6);
}

#[test]
fn test_unreachable_pair_and_negative_latency_clamping() {
    let clamped = AffineLatency::clamped(-3.5, -1.2);
    assert_eq!(clamped, AffineLatency { a: 0.0, b: 0.0 });

    let mut tool = GraphEditorTool::default();
    tool.load_braess_preset(false);
    // Remove all outgoing edges from source node 0 so sink 3 becomes unreachable.
    tool.edges.retain(|&(u, _, _)| u != 0);
    tool.braess.edge_latencies.truncate(tool.edges.len());
    tool.recompute_braess();
    assert_eq!(tool.braess.status, Err(WardropError::Unreachable));
}

#[test]
fn test_undirected_editor_routes_symmetric_wardrop_flow_and_restores_snapshot() {
    let mut tool = GraphEditorTool::default();
    assert!(!tool.directed_edges);
    let n0 = tool.insert_node_at(eframe::egui::Pos2::new(100.0, 200.0));
    let n1 = tool.insert_node_at(eframe::egui::Pos2::new(250.0, 200.0));
    let n2 = tool.insert_node_at(eframe::egui::Pos2::new(400.0, 200.0));
    // Insert edges oriented opposite to s=0 -> t=2; undirected mode must expand them symmetrically.
    assert!(tool.upsert_weighted_edge(n1, n0, 1.0));
    assert!(tool.upsert_weighted_edge(n2, n1, 1.0));
    tool.braess.edge_latencies = vec![
        AffineLatency { a: 1.0, b: 1.0 },
        AffineLatency { a: 0.5, b: 1.0 },
    ];
    tool.braess.config.enabled = true;
    tool.braess.config.source_node = n0;
    tool.braess.config.sink_node = n2;
    tool.braess.config.total_demand = 1.0;
    tool.recompute_braess();

    let summary = tool
        .braess
        .status
        .expect("undirected path s=0 -- 1 -- t=2 must be routable");
    assert!((summary.commuter_latency - 3.5).abs() < 1e-6);
    assert!((tool.braess.equilibrium_flows[0] - 1.0).abs() < 1e-6);
    assert!((tool.braess.equilibrium_flows[1] - 1.0).abs() < 1e-6);

    tool.push_undo_snapshot();
    tool.directed_edges = true;
    tool.recompute_braess();
    assert_eq!(tool.braess.status, Err(WardropError::Unreachable));

    tool.undo();
    assert!(!tool.directed_edges);
    assert!(tool.braess.status.is_ok());
}

// [cite:dijkstra]
