use crate::framework::InteractiveTool;
use crate::framework::InteractiveToolExt;
use eframe::egui::{self, vec2, Context, Event, Key, Modifiers, Pos2, RawInput, Rect};

fn screen_raw() -> RawInput {
    RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 800.0))),
        ..Default::default()
    }
}

fn tab_raw() -> RawInput {
    let mut raw = screen_raw();
    raw.events.push(Event::Key {
        key: Key::Tab,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    });
    raw
}

fn assert_tool_canvas_tab_focus_and_accesskit_label(
    tool: &mut dyn InteractiveTool,
    expected_label_substring: &str,
) {
    let ctx = Context::default();
    ctx.enable_accesskit();

    let _ = gui_framework::headless::run(&ctx, screen_raw(), |ctx| tool.show(ctx));
    let out = gui_framework::headless::run(&ctx, screen_raw(), |ctx| tool.show(ctx));
    let update = out
        .platform_output
        .accesskit_update
        .unwrap_or_else(|| panic!("{} must emit AccessKit update", tool.name()));

    let matching_nodes: Vec<egui::accesskit::NodeId> = update
        .nodes
        .iter()
        .filter_map(|(id, node)| {
            let is_canvas_or_image = matches!(
                node.role(),
                egui::accesskit::Role::GraphicsDocument | egui::accesskit::Role::Image
            );
            let label = node.label().unwrap_or_default();
            let supports_focus = node.supports_action(egui::accesskit::Action::Focus);
            (is_canvas_or_image
                && !label.trim().is_empty()
                && label.contains(expected_label_substring)
                && supports_focus)
                .then_some(*id)
        })
        .collect();

    assert!(
        !matching_nodes.is_empty(),
        "Tool '{}' must expose a focusable GraphicsDocument/Image AccessKit node containing '{}'",
        tool.name(),
        expected_label_substring
    );

    // Step Tab across all controls until keyboard focus lands on one of the target canvas/image nodes.
    let mut reached_via_tab = false;
    for _ in 0..80 {
        let tab_out = gui_framework::headless::run(&ctx, tab_raw(), |ctx| tool.show(ctx));
        if let Some(upd) = tab_out.platform_output.accesskit_update {
            if matching_nodes.contains(&upd.focus) {
                reached_via_tab = true;
                break;
            }
        }
    }

    assert!(
        reached_via_tab,
        "Tool '{}' canvas/image widget must be reachable via Key::Tab traversal",
        tool.name()
    );
}

#[cfg(feature = "ai")]
#[test]
fn test_ai_custom_canvases_receive_tab_focus_and_accesskit_labels() {
    let mut attention = crate::tabs::ai::attention_maps::AttentionMapsTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut attention, "Attention Weights");

    let mut q_table = crate::tabs::ai::q_table_inspector::QTableInspectorTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut q_table, "Q-Table Heatmap Visualization");

    let mut grid_world = crate::tabs::ai::grid_world::GridWorldTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut grid_world, "Grid World Visualization");

    #[cfg(all(feature = "applied", feature = "epidemiology", feature = "physics"))]
    {
        let mut closed_loop =
            crate::tabs::ai::closed_loop_control::ClosedLoopControlTool::default();
        assert_tool_canvas_tab_focus_and_accesskit_label(
            &mut closed_loop,
            "Closed-Loop Phase & Perturbation Visualization",
        );
    }
}

#[cfg(feature = "pure_math")]
#[test]
fn test_pure_math_custom_canvases_and_rasters_receive_tab_focus_and_labels() {
    let mut editor = crate::tabs::graph_theory::graph_editor::GraphEditorTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut editor, "Graph Editor Canvas");

    let mut algo =
        crate::tabs::graph_theory::algorithm_visualizer::AlgorithmVisualizerTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut algo,
        "Graph Theory Algorithm Visualization",
    );

    let mut metrics = crate::tabs::graph_theory::network_metrics::NetworkMetricsTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut metrics, "Network Metrics Visualization");

    let mut spiral = crate::tabs::number_theory::prime_spiral::PrimeSpiralWidget::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut spiral, "Ulam Prime Spiral");

    let mut hyp_disk = crate::tabs::hyperbolic_geometry::disk_tool::HyperbolicDiskTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut hyp_disk,
        "Hyperbolic Disk Tessellation Canvas",
    );

    let mut hyp_billiards =
        crate::tabs::hyperbolic_geometry::billiards_tool::HyperbolicBilliardsTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut hyp_billiards,
        "Hyperbolic Geodesic Billiards Canvas",
    );

    let mut fractran = crate::tabs::number_theory::fractran_machine::FractranMachineTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut fractran,
        "FRACTRAN Minsky Counter-Machine Graph",
    );

    let mut chladni = crate::tabs::analysis::chladni_wave_tank::ChladniWaveTankTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut chladni,
        "2D Chladni Plate & Wave Tank Visualization",
    );

    let mut knot =
        crate::tabs::geometry_topology::knot_braid_studio::KnotBraidStudioTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut knot, "2D Planar Link Diagram Canvas");
}

#[cfg(feature = "biology")]
#[test]
fn test_neuroscience_canvas_receives_tab_focus_and_accesskit_label() {
    let mut neuro = crate::tabs::neuroscience::neural_network_viz::NeuralNetworkVizTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut neuro, "Neural Network Visualization");

    let mut lenia = crate::tabs::morphogenesis::LeniaTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut lenia,
        "Lenia Studio Continuous Automaton Canvas",
    );

    let mut botanical = crate::tabs::morphogenesis::PhyllotaxisLSystemTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut botanical,
        "Botanical Phyllotaxis and L-System Morphogenesis Canvas",
    );
}

#[cfg(feature = "epidemiology")]
#[test]
fn test_epidemiology_canvas_receives_tab_focus_and_accesskit_label() {
    let mut prop =
        crate::tabs::epidemiology::network_propagation::NetworkPropagationTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut prop,
        "Network Propagation Visualization",
    );
}

#[cfg(feature = "physics")]
#[test]
fn test_physics_raster_tools_receive_tab_focus_and_alt_text() {
    let mut hamiltonian = crate::tabs::chaos::hamiltonian::HamiltonianChaosLab::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut hamiltonian,
        "Poincare Surface of Section",
    );

    let mut fractals = crate::tabs::chaos::fractals::FractalViewer::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut fractals, "Mandelbrot");

    #[cfg(feature = "quantum")]
    {
        let mut ising = crate::tabs::solid_state::ising::IsingModelTool::default();
        // Allow background Ising worker to publish its initial spin lattice snapshot.
        for _ in 0..40 {
            if ising.worker.latest_snapshot().is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_tool_canvas_tab_focus_and_accesskit_label(&mut ising, "2D Ising Model spin lattice");
    }

    let mut optics = crate::tabs::optics_waves::OpticsWaveTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut optics, "2D Wave & Caustics Playground");

    #[cfg(all(feature = "engineering", feature = "medical_physics"))]
    {
        let mut radar = crate::tabs::medical::radar_gating::RadarGatingTool::default();
        assert_tool_canvas_tab_focus_and_accesskit_label(
            &mut radar,
            "60 GHz MIMO Radar Room Visualization",
        );
    }

    let mut sandpile = crate::tabs::solid_state::sandpile::AbelianSandpileStudio::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut sandpile,
        "2D Abelian Sandpile Lattice & Recurrent Crystal",
    );
}

#[path = "canvas_accessibility_modal_tests.rs"]
mod modal_and_tool_audit_tests;

fn verify_registered_tool_canvas_coverage(meta: &crate::framework::ToolMetadata) {
    let mut tool = (meta.build)();
    let ctx = Context::default();
    ctx.enable_accesskit();

    let _ = gui_framework::headless::run(&ctx, screen_raw(), |ctx| tool.show(ctx));
    let out = gui_framework::headless::run(&ctx, screen_raw(), |ctx| tool.show(ctx));
    let update = out
        .platform_output
        .accesskit_update
        .unwrap_or_else(|| panic!("{} ({}) must emit AccessKit update", meta.id, tool.name()));

    let canvas_role_nodes: Vec<_> = update
        .nodes
        .iter()
        .filter(|(_, n)| n.role() == egui::accesskit::Role::Canvas)
        .collect();
    assert!(
        canvas_role_nodes.is_empty(),
        "Tool '{}' ({}) emitted forbidden Role::Canvas nodes: {}",
        meta.id,
        tool.name(),
        canvas_role_nodes.len()
    );

    let matching_nodes: Vec<egui::accesskit::NodeId> = update
        .nodes
        .iter()
        .filter_map(|(id, node)| {
            let is_graphic = matches!(
                node.role(),
                egui::accesskit::Role::GraphicsDocument | egui::accesskit::Role::Image
            );
            let label = node.label().unwrap_or_default();
            let supports_focus = node.supports_action(egui::accesskit::Action::Focus);
            (is_graphic && !label.trim().is_empty() && supports_focus).then_some(*id)
        })
        .collect();

    assert!(
        !matching_nodes.is_empty(),
        "Tool '{}' ({}) must expose at least one labeled focusable GraphicsDocument/Image node",
        meta.id,
        tool.name()
    );

    let mut reached_via_tab = false;
    for _ in 0..160 {
        let tab_out = gui_framework::headless::run(&ctx, tab_raw(), |ctx| tool.show(ctx));
        if let Some(upd) = tab_out.platform_output.accesskit_update {
            if matching_nodes.contains(&upd.focus) {
                reached_via_tab = true;
                break;
            }
        }
    }
    assert!(
        reached_via_tab,
        "Tool '{}' ({}) canvas/image widget must be reachable via Key::Tab traversal",
        meta.id,
        tool.name()
    );
}

#[test]
fn test_all_registered_tools_expose_tab_focusable_graphics_canvas_and_zero_role_canvas() {
    let tools: Vec<&crate::framework::ToolMetadata> =
        inventory::iter::<crate::framework::ToolMetadata>
            .into_iter()
            .collect();
    #[cfg(all(
        feature = "pure_math",
        feature = "applied",
        feature = "ai",
        feature = "biology",
        feature = "climate",
        feature = "engineering",
        feature = "epidemiology",
        feature = "physics"
    ))]
    assert!(
        tools.len() >= 113,
        "Expected at least 113 registered ToolMetadata entries under full domain features, got {}",
        tools.len()
    );

    for meta in tools {
        verify_registered_tool_canvas_coverage(meta);
    }
}

#[cfg(feature = "climate")]
#[test]
fn test_cera_cold_start_and_try_load_state_expose_tab_focusable_plot() {
    let mut tool = crate::tabs::climate::cera::CeraTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut tool, "Interactive Plot");

    tool.try_load_state(
        r#"{"in_channels":3,"latent_channels":6,"aligned_channels":3,"num_levels":8,"output_size":4}"#,
    )
    .expect("CeraTool preset loads cleanly");
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut tool, "Interactive Plot");
}

#[cfg(feature = "ai")]
#[test]
fn test_tokenization_heatmap_keyboard_navigation_and_live_announcements() {
    let mut tool = crate::tabs::ai::tokenization::TokenizationTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(&mut tool, "Token Embedding Matrix Heatmap");

    let ctx = Context::default();
    ctx.enable_accesskit();
    let _ = gui_framework::headless::run(&ctx, screen_raw(), |c| tool.show(c));
    let out = gui_framework::headless::run(&ctx, screen_raw(), |c| tool.show(c));
    let canvas_node = out
        .platform_output
        .accesskit_update
        .as_ref()
        .and_then(|u| {
            u.nodes.iter().find(|(_, n)| {
                n.role() == egui::accesskit::Role::GraphicsDocument
                    && n.label() == Some("Token Embedding Matrix Heatmap")
            })
        })
        .expect("Token Embedding Matrix Heatmap node must exist");
    let canvas_id = canvas_node.0;

    for _ in 0..80 {
        let tab_out = gui_framework::headless::run(&ctx, tab_raw(), |c| tool.show(c));
        if tab_out
            .platform_output
            .accesskit_update
            .as_ref()
            .is_some_and(|u| u.focus == canvas_id)
        {
            break;
        }
    }

    crate::accessibility::clear_test_announcements();
    let mut right_raw = screen_raw();
    right_raw.events.push(Event::Key {
        key: Key::ArrowRight,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: Modifiers::NONE,
    });
    let _ = gui_framework::headless::run(&ctx, right_raw, |c| tool.show(c));
    let announced = crate::accessibility::all_announcements();
    assert!(
        announced.iter().any(|(msg, _)| msg.contains("Dim 1")),
        "ArrowRight on TokenizationTool heatmap must announce Dim 1, got: {announced:?}"
    );
}

#[cfg(feature = "pure_math")]
#[test]
fn test_factorization_and_ualbf_diagrams_expose_tab_focusable_graphics_document() {
    let mut fact = crate::tabs::number_theory::factorization::FactorizationTool::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut fact,
        "Prime Factorization Power Diagram",
    );

    let mut ualbf = crate::tabs::number_theory::ualbf_widget::UalbfWidget::default();
    assert_tool_canvas_tab_focus_and_accesskit_label(
        &mut ualbf,
        "UALBF Search Bounds & Phase Pipeline Diagram",
    );
}

#[cfg(all(
    not(target_arch = "wasm32"),
    feature = "ai",
    feature = "climate",
    feature = "pure_math"
))]
#[test]
fn test_seeded_plots_and_inline_diagrams_rasterize_cleanly() {
    let out_dir = std::env::temp_dir();
    let cases: [(&str, Box<dyn InteractiveTool>); 4] = [
        (
            "tokenization_heatmap_dark.png",
            Box::new(crate::tabs::ai::tokenization::TokenizationTool::default()),
        ),
        (
            "factorization_seeded_42_dark.png",
            Box::new(crate::tabs::number_theory::factorization::FactorizationTool::default()),
        ),
        (
            "ualbf_diagram_dark.png",
            Box::new(crate::tabs::number_theory::ualbf_widget::UalbfWidget::default()),
        ),
        (
            "cera_cold_start_plot_dark.png",
            Box::new(crate::tabs::climate::cera::CeraTool::default()),
        ),
    ];
    for (filename, mut tool) in cases {
        let path = out_dir.join(filename);
        crate::test_rasterizer::render_ui_to_png(
            crate::app::ThemeMode::Dark,
            [1100, 680],
            &path,
            |ui| tool.show_inside(ui),
        );
        assert!(path.is_file(), "Expected screenshot at {}", path.display());
    }
}
