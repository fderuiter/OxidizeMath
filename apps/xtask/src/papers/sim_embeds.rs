//! Verified interactive simulation sandbox metadata and HTML renderer for compiled papers.
//!
//! Links every manuscript stem to a verified `(tab, tool)` pair in `math_explorer_gui`
//! derived from `traceability.toml`, and supports custom `\oxidizesim` directives in `.tex`.

use super::html_compiler::HOSTED_MATH_EXPLORER_URL;
use super::index_html::{IndexTarget, encode_uri_component, escape_html};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct SimEmbedSpec {
    pub tab: String,
    pub tool: String,
    pub preset: String,
    pub state: String,
    pub title: String,
    pub caption: String,
}

const FALLBACK_EMBEDS: &[(&str, &str, &str, &str, &str)] = &[
    (
        "actuarial_mathematics",
        "actuarial",
        "ActuarialWorkbenchTool",
        "Interactive Actuarial Risk & Reserve Workbench",
        "Explore mortality tables, ruin probability, and credibility premiums inline.",
    ),
    (
        "advanced_linear_algebra",
        "optimization",
        "QpActiveSetTool",
        "Interactive Linear Algebra & Quadratic Programming Lab",
        "Inspect matrix decompositions, conditioning, and active-set optimization.",
    ),
    (
        "algorithmic_information_rust",
        "algorithmic_information",
        "AlgorithmicFractranTool",
        "Interactive Algorithmic Information & FRACTRAN Lab",
        "Execute universal prefix programs and inspect Kolmogorov complexity bounds.",
    ),
    (
        "attention_is_all_you_need_rust",
        "ai",
        "AttentionMapsTool",
        "Interactive Scaled Dot-Product Attention Explorer",
        "Vary temperature, head count, and query-key spectra in real time.",
    ),
    (
        "cannibalism",
        "cannibalism",
        "PopulationStructureTool",
        "Interactive Size-Structured Population Dynamics",
        "Simulate age-structured cannibalism equilibria and stability bifurcations.",
    ),
    (
        "cera_framework",
        "climate",
        "CeraTool",
        "Interactive CERA Climate-Invariant Alignment Lab",
        "Inspect representation alignment and Earth Mover's Distance under climate shifts.",
    ),
    (
        "chaos_theory",
        "chaos",
        "AttractorPlotter",
        "Interactive Lorenz & Strange Attractor Simulator",
        "Vary Rayleigh, Prandtl, and geometric parameters to observe chaotic divergence.",
    ),
    (
        "clinical_trials_statistics",
        "clinical_trials",
        "SurvivalAnalysisTool",
        "Interactive Clinical Trials & Survival Analysis Lab",
        "Explore Kaplan-Meier curves, log-rank power, and hazard ratio confidence bands.",
    ),
    (
        "computational_biology",
        "biochemical",
        "BiochemicalDynamicsTool",
        "Interactive Biochemical Reaction-Diffusion Simulator",
        "Explore Michaelis-Menten kinetics and coupled biochemical oscillators.",
    ),
    (
        "dijkstra",
        "graph_theory",
        "AlgorithmVisualizerTool",
        "Interactive Dijkstra Shortest-Path Visualizer",
        "Step through priority-queue relaxations on weighted directed graphs.",
    ),
    (
        "dwarf_galaxy_empirical_dependencies",
        "astrophysics",
        "RotationCurveExplorer",
        "Interactive Dwarf Galaxy Rotation Curve Explorer",
        "Compare baryonic and dark-matter halo profiles against empirical scaling laws.",
    ),
    (
        "essay",
        "analysis",
        "RiemannIntegrationTool",
        "Interactive Mathematical Analysis Workbench",
        "Explore verified numerical quadrature and convergence bounds inline.",
    ),
    (
        "favorite_child",
        "favoritism",
        "FavoritismTool",
        "Interactive Social Favoritism & Resource Allocation Model",
        "Simulate preferential allocation dynamics and fairness metrics.",
    ),
    (
        "freesurfer",
        "neuroscience",
        "CorticalMorphometryTool",
        "Interactive Cortical Morphometry & Surface Workbench",
        "Inspect cortical parcellation, geodesic curvature, and surface topology.",
    ),
    (
        "gaussian_splatting",
        "ai",
        "Gaussian Splatting",
        "Interactive 3D Gaussian Splatting Radiance Field Lab",
        "Explore EWA covariance projection, anisotropic splats, and alpha compositing.",
    ),
    (
        "general_relativity_geodesics",
        "relativity",
        "GeodesicPlaygroundTool",
        "Interactive Relativistic Geodesic & Spacetime Playground",
        "Integrate Schwarzschild and Kerr geodesics across curved spacetime manifolds.",
    ),
    (
        "generative_turbulence",
        "fluid_dynamics",
        "TurbulenceTool",
        "Interactive Turbulence & Fluid Cascade Simulator",
        "Inspect vorticity evolution, energy spectra, and multi-scale flow fields.",
    ),
    (
        "geometric_optics_and_caustics",
        "optics",
        "CausticsRayBenchTool",
        "Interactive Geometric Optics & Caustics Ray Bench",
        "Trace Snell refraction, Fresnel reflection, and caustic envelope formation.",
    ),
    (
        "graph_parameters_rust",
        "graph_theory",
        "NetworkMetricsTool",
        "Interactive Graph Parameters & Network Metrics Lab",
        "Inspect degeneracy, connectivity, centrality, and structural graph invariants.",
    ),
    (
        "grpo",
        "ai",
        "RewardPlotsTool",
        "Interactive GRPO Policy Optimization & Reward Explorer",
        "Explore group-relative advantage normalization and KL-regularized policy updates.",
    ),
    (
        "hurwitz_kronecker",
        "elliptic_curves",
        "ModularInvariantsTool",
        "Interactive Hurwitz-Kronecker Class Number & Modular Invariants Lab",
        "Compute j-invariants, class polynomials, and Kronecker relations inline.",
    ),
    (
        "isosurface_extraction",
        "geometry_topology",
        "SurfaceViewer",
        "Interactive Isosurface Extraction & 3D Mesh Viewer",
        "Inspect marching-cubes isosurfaces, normal fields, and mesh topology.",
    ),
    (
        "knot_braid_topology",
        "geometry_topology",
        "KnotBraidStudio",
        "Interactive Knot & Artin Braid Topology Studio",
        "Construct braid closures, Jones polynomials, and 3D knot embeddings.",
    ),
    (
        "lorahub",
        "ai",
        "TrainingMonitorTool",
        "Interactive LoRA Composition & Training Monitor Lab",
        "Track low-rank adaptation weights, loss trajectories, and convergence dynamics.",
    ),
    (
        "mmwave_radiotherapy_setup",
        "medical",
        "RadarGatingTool",
        "Interactive mmWave Radiotherapy Radar Gating Lab",
        "Simulate respiratory phase tracking and millimeter-wave setup verification.",
    ),
    (
        "modular_polynomials_review",
        "elliptic_curves",
        "ModularInvariantsTool",
        "Interactive Modular Polynomials & Isogeny Invariants Lab",
        "Explore classical modular polynomials, p-adic valuations, and j-invariants.",
    ),
    (
        "partitions_implementation",
        "number_theory",
        "PartitionsWidget",
        "Interactive Integer Partitions & Pentagonal Recurrence Lab",
        "Compute exact partition counts, Ferrers diagrams, and asymptotic growth.",
    ),
    (
        "quantitative_finance",
        "financial_math",
        "DerivativesRoughVolTool",
        "Interactive Quantitative Finance & Derivatives Surface Lab",
        "Explore implied volatility smiles, CIR/Heston dynamics, and option pricing.",
    ),
    (
        "quantum_mechanics",
        "quantum",
        "WaveSimulator",
        "Interactive Quantum Wavepacket & Tunneling Simulator",
        "Evolve Schrödinger wavepackets across potential barriers via Crank-Nicolson.",
    ),
    (
        "quasiperfect_alcf",
        "number_theory",
        "UalbfWidget",
        "Interactive Quasiperfect Number & ALCF Bound Explorer",
        "Inspect abundancy index constraints and prime-base divisibility bounds.",
    ),
    (
        "self_calibration_paper",
        "ai",
        "CalibrationWorkbenchTool",
        "Interactive Probability & Self-Calibration Workbench",
        "Analyze reliability diagrams, expected calibration error, and recalibration maps.",
    ),
    (
        "tensors",
        "relativity",
        "ChristoffelInspectorTool",
        "Interactive Tensor Calculus & Christoffel Symbol Inspector",
        "Inspect metric tensors, covariant derivatives, and curvature contractions.",
    ),
    (
        "ualbf_quasiperfect",
        "number_theory",
        "UalbfWidget",
        "Interactive Quasiperfect Number & UALBF Search Lab",
        "Inspect divisor-sum bounds and odd quasiperfect divisibility constraints.",
    ),
    (
        "win_ratio",
        "clinical_trials",
        "WinRatioWorkbenchTool",
        "Interactive Hierarchical Composite Win Ratio Workbench",
        "Evaluate generalized pairwise comparisons, win ratios, and confidence intervals.",
    ),
];

/// Returns the verified fallback `(tab, tool, title, caption)` in `math_explorer_gui`
/// for any manuscript stem in `papers/*.tex`.
pub(super) fn fallback_embed_for_stem(stem: &str) -> SimEmbedSpec {
    let (_, tab, tool, title, caption) = FALLBACK_EMBEDS
        .iter()
        .copied()
        .find(|(s, ..)| *s == stem)
        .unwrap_or((
            stem,
            "traceability",
            "traceability",
            "Interactive OxidizeMath Verification & Simulation Explorer",
            "Launch the verified WebAssembly solver inline.",
        ));

    SimEmbedSpec {
        tab: tab.to_string(),
        tool: tool.to_string(),
        preset: "default".to_string(),
        state: String::new(),
        title: title.to_string(),
        caption: caption.to_string(),
    }
}

/// Parses a custom `\oxidizesim{tab}{tool}{preset}{state}` macro invocation if present on `line`.
pub(super) fn parse_custom_sim_macro(line: &str) -> Option<SimEmbedSpec> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix("\\oxidizesim")?;
    let (tab, r1) = take_braced(rest)?;
    let (tool, r2) = take_braced(r1)?;
    let (preset, r3) = take_braced(r2).unwrap_or(("default", r2));
    let (state, r4) = take_braced(r3).unwrap_or(("", r3));
    let (caption, _) = take_braced(r4).unwrap_or((
        "Interactive same-origin WebAssembly simulation linked to this derivation.",
        r4,
    ));
    Some(SimEmbedSpec {
        tab: tab.trim().to_string(),
        tool: tool.trim().to_string(),
        preset: preset.trim().to_string(),
        state: state.trim().to_string(),
        title: format!("Interactive Simulation: {}", tool.trim()),
        caption: caption.trim().to_string(),
    })
}

fn take_braced(s: &str) -> Option<(&str, &str)> {
    let s = s.trim_start();
    let rest = s.strip_prefix('{')?;
    let mut depth = 1usize;
    for (i, ch) in rest.char_indices() {
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                return Some((&rest[..i], &rest[i + 1..]));
            }
        }
    }
    None
}

/// Builds the hosted Math Explorer deep-link URL matching `buildSameOriginEmbedUrl` in `paper-embed.js`.
pub(super) fn build_hosted_explorer_url(spec: &SimEmbedSpec) -> String {
    let mut params = Vec::new();
    let tab = spec.tab.trim();
    let tool = spec.tool.trim();
    let preset = spec.preset.trim();
    let state = spec.state.trim();
    if !tab.is_empty() {
        params.push(format!("tab={}", encode_uri_component(tab)));
    }
    if !tool.is_empty() {
        params.push(format!("tool={}", encode_uri_component(tool)));
    }
    if !preset.is_empty() && preset != "default" {
        params.push(format!("preset={}", encode_uri_component(preset)));
    }
    if !state.is_empty() {
        params.push(format!("state={}", encode_uri_component(state)));
    }
    if params.is_empty() {
        HOSTED_MATH_EXPLORER_URL.to_string()
    } else {
        format!("{HOSTED_MATH_EXPLORER_URL}#{}", params.join("&"))
    }
}

/// Renders an accessible `<figure class="sim-sandbox">` element for the given compilation target.
pub(super) fn render_sim_sandbox_figure(
    spec: &SimEmbedSpec,
    figure_index: usize,
    target: IndexTarget,
) -> String {
    match target {
        IndexTarget::GitHubPages => render_pages_sim_sandbox_figure(spec, figure_index),
        IndexTarget::Archive => render_archive_sim_sandbox_figure(spec, figure_index),
    }
}

fn render_pages_sim_sandbox_figure(spec: &SimEmbedSpec, figure_index: usize) -> String {
    let tab = escape_html(&spec.tab);
    let tool = escape_html(&spec.tool);
    let preset = escape_html(&spec.preset);
    let state = escape_html(&spec.state);
    let title = escape_html(&spec.title);
    let caption = escape_html(&spec.caption);
    let fig_id = format!("sim-figure-{figure_index}");

    format!(
        r#"<figure id="{fig_id}" class="sim-sandbox" data-tab="{tab}" data-tool="{tool}" data-preset="{preset}" data-state="{state}" data-app-base="..">
  <div class="sim-header">
    <div>
      <span class="sim-badge">Interactive WebAssembly Simulation</span>
      <h3 class="sim-title">{title}</h3>
      <div class="sim-meta">Tab: <code>{tab}</code> &bull; Tool: <code>{tool}</code> &bull; Preset: <code>{preset}</code></div>
    </div>
    <div class="sim-controls">
      <button type="button" class="sim-btn sim-launch-btn" aria-expanded="false" aria-controls="{fig_id}-viewport">Launch Simulation</button>
      <button type="button" class="sim-btn sim-close-btn" hidden>Close Simulation</button>
    </div>
  </div>
  <div id="{fig_id}-viewport" class="sim-viewport" data-sim-viewport="true">
    <p class="sim-placeholder">Simulation stays dormant until launched to conserve WebGL contexts (at most one active frame per page).</p>
  </div>
  <figcaption class="sim-caption">{caption}</figcaption>
</figure>
"#
    )
}

fn render_archive_sim_sandbox_figure(spec: &SimEmbedSpec, figure_index: usize) -> String {
    let tab = escape_html(&spec.tab);
    let tool = escape_html(&spec.tool);
    let preset = escape_html(&spec.preset);
    let state = escape_html(&spec.state);
    let title = escape_html(&spec.title);
    let caption = escape_html(&spec.caption);
    let hosted_href = escape_html(&build_hosted_explorer_url(spec));
    let fig_id = format!("sim-figure-{figure_index}");

    format!(
        r#"<figure id="{fig_id}" class="sim-sandbox" data-tab="{tab}" data-tool="{tool}" data-preset="{preset}" data-state="{state}">
  <div class="sim-header">
    <div>
      <span class="sim-badge">Hosted Math Explorer Simulation</span>
      <h3 class="sim-title">{title}</h3>
      <div class="sim-meta">Tab: <code>{tab}</code> &bull; Tool: <code>{tool}</code> &bull; Preset: <code>{preset}</code></div>
    </div>
    <div class="sim-controls">
      <a class="sim-btn sim-external-link" href="{hosted_href}" target="_blank" rel="noopener noreferrer">Open in Hosted Math Explorer</a>
    </div>
  </div>
  <div id="{fig_id}-viewport" class="sim-viewport" data-sim-viewport="true">
    <p class="sim-placeholder">Archive snapshots omit the WebAssembly bundle to keep downloads compact. Use &ldquo;Open in Hosted Math Explorer&rdquo; to run this pre-configured simulation online.</p>
  </div>
  <figcaption class="sim-caption">{caption}</figcaption>
</figure>
"#
    )
}
