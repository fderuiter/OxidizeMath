#![doc = include_str!("../README.md")]

//! Math Explorer desktop and WASM GUI library crate hosting all 32 domain tabs
//! on top of [`math_explorer_gui_framework`] and [`oxidizemath`].

pub use math_explorer_gui_framework::{
    accessibility, async_sim, camera, csv_parser, framework, macros, plot3d_viewport, presets,
    reflective_ui, sensitivity, starter_gallery, tab_metadata, telemetry, url_state, web_io,
    FileDialogChannel, ModalFrameContext, ModalLifecycle,
};
pub use oxidizemath::{
    diagnostics, engine_linalg, engine_opt, engine_symbolic, scientific_metadata, verified_engine,
};

pub(crate) mod app;
pub(crate) mod audio;
mod command_palette;
pub(crate) mod tabs;
#[cfg(all(
    feature = "ai",
    feature = "applied",
    feature = "biology",
    feature = "physics"
))]
pub(crate) mod volumetric_scene;
mod wasm_startup;
pub(crate) mod web_shell_contract;
#[cfg(target_arch = "wasm32")]
mod webgl_recovery;

#[cfg(test)]
mod camera_3d_optout_tests;
#[cfg(all(
    test,
    any(
        feature = "ai",
        feature = "biology",
        feature = "epidemiology",
        feature = "physics",
        feature = "pure_math"
    )
))]
mod canvas_accessibility_tests;
#[cfg(test)]
mod framework_tests;
#[cfg(test)]
mod interactive_tools_tests;
#[cfg(all(
    test,
    feature = "applied",
    feature = "engineering",
    feature = "physics",
    feature = "epidemiology"
))]
mod inverse_challenges_tests;
#[cfg(all(test, feature = "physics", feature = "applied"))]
mod inverse_solvers_tests;
#[cfg(all(test, target_arch = "wasm32"))]
mod main_wasm_tests;
#[cfg(test)]
mod markup_tests;
#[cfg(test)]
mod modal_accessibility_tests;
#[cfg(all(test, feature = "pure_math", feature = "applied"))]
mod paradox_atlas_and_challenge_tests;
#[cfg(test)]
mod plot_chrome_tests;
#[cfg(test)]
mod walkthrough_tool_tests;

pub use app::MathExplorerApp;
pub(crate) use wasm_startup::*;

#[cfg(test)]
pub(crate) mod test_alloc;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod test_rasterizer;

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: test_alloc::CountingVerifiedAllocator =
    test_alloc::CountingVerifiedAllocator;

#[cfg(test)]
pub(crate) static VERIFIED_ALLOC_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Registers host-application bibliography, traceability, and domain snapshot hooks into
/// [`math_explorer_gui_framework`]. Safe to call multiple times (backed by `OnceLock`).
///
/// # Example
///
/// ```rust
/// math_explorer_gui::init_framework_hooks();
/// ```
pub fn init_framework_hooks() {
    const RAW_BIB: &str = include_str!(concat!(env!("OUT_DIR"), "/references.bib"));
    math_explorer_gui_framework::framework::theory_links::register_references_bib(RAW_BIB);
    math_explorer_gui_framework::framework::theory_links::register_paper_link_resolver(
        resolve_host_paper_links,
    );
    #[cfg(feature = "physics")]
    {
        math_explorer_gui_framework::async_sim::snapshot_history::register_structured_snapshot_hooks(
            clone_host_structured_snapshot,
            estimate_host_structured_snapshot_bytes,
        );
        math_explorer_gui_framework::async_sim::unified::export::register_snapshot_metrics_hook(
            build_host_lbm_metrics_table,
        );
        math_explorer_gui_framework::async_sim::unified::register_snapshot_datasets_hook(
            build_host_wave_datasets,
        );
    }
}

fn resolve_host_paper_links(
    tool_id: &str,
    domain: &str,
) -> Vec<math_explorer_gui_framework::framework::theory_links::ResolvedPaperLink> {
    use crate::tabs::traceability::{embedded_traceability_report, paper_tex_url, TraceabilityTab};
    use std::collections::BTreeSet;

    let Ok(report) = embedded_traceability_report() else {
        return Vec::new();
    };
    let tool_tokens =
        math_explorer_gui_framework::framework::theory_links::tool_module_tokens(tool_id);
    let domain_tokens =
        math_explorer_gui_framework::framework::theory_links::domain_module_tokens(domain);
    let mut primary = Vec::new();
    let mut secondary = Vec::new();

    for (paper_name, modules) in &report.paper_coverage {
        if paper_name.starts_with("spec:") || paper_name.starts_with("registry:") {
            continue;
        }
        let matches_tool = modules
            .iter()
            .any(|m| tool_tokens.iter().any(|t| m.eq_ignore_ascii_case(t)));
        let matches_domain = modules
            .iter()
            .any(|m| domain_tokens.iter().any(|d| m.eq_ignore_ascii_case(d)));
        if matches_tool {
            primary.push(paper_name.clone());
        } else if matches_domain {
            secondary.push(paper_name.clone());
        }
    }
    primary.sort();
    secondary.sort();

    let mut seen = BTreeSet::new();
    primary
        .into_iter()
        .chain(secondary)
        .filter(|name| seen.insert(name.clone()))
        .filter_map(|paper_name| {
            let pdf_url = TraceabilityTab::paper_url(&paper_name);
            let tex_url = paper_tex_url(&paper_name);
            (pdf_url.is_some() || tex_url.is_some()).then_some(
                math_explorer_gui_framework::framework::theory_links::ResolvedPaperLink {
                    paper_name,
                    pdf_url,
                    tex_url,
                },
            )
        })
        .collect()
}

#[cfg(feature = "physics")]
fn clone_host_structured_snapshot(
    any: &(dyn std::any::Any + Send),
) -> Option<Box<dyn std::any::Any + Send>> {
    any.downcast_ref::<crate::tabs::chaos::attractors::AttractorSnapshot>()
        .map(|attr| Box::new(attr.clone()) as Box<dyn std::any::Any + Send>)
}

#[cfg(feature = "physics")]
fn estimate_host_structured_snapshot_bytes(any: &(dyn std::any::Any + Send)) -> Option<usize> {
    any.downcast_ref::<crate::tabs::chaos::attractors::AttractorSnapshot>()
        .map(crate::tabs::chaos::attractors::AttractorSnapshot::estimated_heap_bytes)
}

#[cfg(feature = "physics")]
fn build_host_wave_datasets(
    snapshot: &crate::async_sim::StateSnapshot,
) -> Option<Vec<(String, Vec<[f64; 2]>)>> {
    snapshot
        .structured_data
        .as_ref()
        .and_then(|d| d.downcast_ref::<crate::tabs::quantum::wave_sim::WaveData>())
        .map(crate::tabs::quantum::wave_sim::presets::build_wave_datasets)
}

#[cfg(feature = "physics")]
fn build_host_lbm_metrics_table(
    snapshot: &crate::async_sim::StateSnapshot,
) -> Option<crate::framework::ExportTable> {
    use crate::framework::{ExportCell, ExportTable};
    let lbm = snapshot
        .structured_data
        .as_ref()
        .and_then(|d| {
            d.downcast_ref::<crate::tabs::fluid_dynamics::lattice_boltzmann::LbmSnapshotMetrics>()
        })
        .filter(|_| snapshot.custom_data.len() >= 6)?;
    Some(ExportTable::new(
        "Hydrodynamic Metrics",
        vec![
            "f_drag".to_string(),
            "f_lift".to_string(),
            "drag_coeff".to_string(),
            "lift_coeff".to_string(),
            "max_vorticity".to_string(),
            "solid_cells".to_string(),
            "core_intact".to_string(),
            "step_count".to_string(),
        ],
        vec![vec![
            ExportCell::Float(snapshot.custom_data[0]),
            ExportCell::Float(snapshot.custom_data[1]),
            ExportCell::Float(snapshot.custom_data[2]),
            ExportCell::Float(lbm.lift_coeff),
            ExportCell::Float(lbm.max_vorticity),
            ExportCell::Int(snapshot.custom_data[3].round() as i64),
            ExportCell::Bool(snapshot.custom_data[4] >= 0.5),
            ExportCell::Int(snapshot.custom_data[5].round() as i64),
        ]],
    ))
}

/// Launches the native desktop `eframe` application.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_native() -> eframe::Result {
    init_framework_hooks();
    crate::diagnostics::init_panic_hook();
    let _ = federated_registry::global_registry();
    accessibility::init_accessibility_bridge();
    let native_options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_inner_size([1200.0, 800.0])
            .with_min_inner_size([800.0, 600.0])
            .with_title("Math Explorer"),
        ..Default::default()
    };

    eframe::run_native(
        "Math Explorer",
        native_options,
        Box::new(|cc| {
            cc.egui_ctx.options_mut(|o| o.screen_reader = true);
            Ok(Box::new(MathExplorerApp::new(cc)))
        }),
    )
}

/// Launches the WebAssembly `eframe::WebRunner` application.
#[cfg(target_arch = "wasm32")]
pub fn run_wasm() {
    init_framework_hooks();
    let initial_window = web_sys::window();
    if let Some(doc) = initial_window.as_ref().and_then(web_sys::Window::document) {
        mark_boot_initialized(&doc);
        bind_fallback_reload_listener(&doc);
        if is_error_boundary_active(&doc) {
            clear_global_wasm_bindings(initial_window.as_ref());
            return;
        }
    }

    console_error_panic_hook::set_once();
    crate::diagnostics::init_panic_hook();
    let _ = federated_registry::global_registry();
    accessibility::init_accessibility_bridge();
    wasm_bindgen_futures::spawn_local(async {
        use wasm_bindgen::JsCast;

        let window = web_sys::window();
        let document = window.as_ref().and_then(web_sys::Window::document);

        let Some(ref doc) = document else {
            eprintln!("Failed to obtain DOM Document during initialization.");
            return;
        };

        if is_error_boundary_active(doc) {
            clear_global_wasm_bindings(window.as_ref());
            return;
        }

        let canvas_el = doc.get_element_by_id(web_shell_contract::DOM_ID_CANVAS);
        let canvas = match canvas_el.and_then(|el| el.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        {
            Some(canvas) => canvas,
            None => {
                eprintln!("Canvas element with id 'the_canvas_id' not found or invalid.");
                handle_webgl_failure(
                    Some(doc),
                    "Canvas element 'the_canvas_id' not found in DOM.",
                );
                return;
            }
        };

        let runner = eframe::WebRunner::new();
        let web_options = eframe::WebOptions::default();

        let start_res = runner
            .start(
                canvas.clone(),
                web_options,
                Box::new(|cc| {
                    cc.egui_ctx.options_mut(|o| o.screen_reader = true);
                    Ok(Box::new(MathExplorerApp::new(cc)))
                }),
            )
            .await;

        finish_wasm_startup(doc, window.as_ref(), &canvas, runner, start_res);
    });
}
