//! Verified interactive simulation sandbox metadata and HTML renderer for compiled papers.
//!
//! Links every manuscript stem to a verified `(tab, tool)` pair in `math_explorer_gui`
//! derived from `traceability.toml`, and supports custom `\oxidizesim` directives in `.tex`.

use super::index_html::escape_html;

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
        "neuroimaging",
        "NeuroimagingWorkbenchTool",
        "Interactive Neuroimaging Cortical Surface Workbench",
        "Inspect cortical parcellation, geodesic curvature, and surface topology.",
    ),
    (
        "game_theory",
        "game_theory",
        "GameTheoryWorkbench",
        "Interactive Strategic Game Theory & Nash Equilibrium Lab",
        "Compute mixed-strategy equilibria and replicator dynamics interactively.",
    ),
    (
        "graph_theory",
        "graph_theory",
        "GraphTheoryTool",
        "Interactive Graph Theory & Spectral Connectivity Lab",
        "Inspect spanning trees, Laplacian spectra, and network flow invariants.",
    ),
    (
        "grpo",
        "ai",
        "GrpoTool",
        "Interactive GRPO Policy Optimization Simulator",
        "Explore group-relative advantage normalization and KL-regularized policy updates.",
    ),
    (
        "information_theory",
        "information_theory",
        "InformationTheoryWorkbench",
        "Interactive Shannon Entropy & Channel Capacity Lab",
        "Compute mutual information, KL divergence, and Blahut-Arimoto capacities.",
    ),
    (
        "insurance_risk_management",
        "actuarial",
        "ActuarialWorkbenchTool",
        "Interactive Insurance Risk & Solvency Simulator",
        "Analyze Cramér-Lundberg ruin bounds and aggregate loss distributions.",
    ),
    (
        "knights_and_knaves",
        "logic",
        "LogicWorkbench",
        "Interactive Formal Logic & Knights-and-Knaves Solver",
        "Evaluate propositional tableaux and SAT models in real time.",
    ),
    (
        "machine_learning_algorithms",
        "machine_learning",
        "MachineLearningWorkbench",
        "Interactive Machine Learning & Decision Boundary Lab",
        "Experiment with gradient descent, kernel methods, and regularization.",
    ),
    (
        "mathematical_analysis",
        "analysis",
        "RiemannIntegrationTool",
        "Interactive Real Analysis & Convergence Explorer",
        "Inspect Riemann sums, series convergence, and uniform continuity bounds.",
    ),
    (
        "mathematical_foundations_deep_learning",
        "deep_learning",
        "DeepLearningWorkbench",
        "Interactive Deep Learning & Neural Optimization Lab",
        "Explore backpropagation landscapes, loss curvature, and generalization.",
    ),
    (
        "monte_carlo",
        "monte_carlo",
        "MonteCarloTool",
        "Interactive Monte Carlo & Variance Reduction Simulator",
        "Compare crude, antithetic, and quasi-Monte Carlo convergence rates.",
    ),
    (
        "nlp_embeddings",
        "nlp",
        "NlpWorkbenchTool",
        "Interactive NLP Embeddings & Vector Semantics Explorer",
        "Inspect cosine geometry, tokenization, and semantic similarity projections.",
    ),
    (
        "non_euclidean_geometry",
        "non_euclidean",
        "PoincareDiskTool",
        "Interactive Poincaré Disk & Hyperbolic Geometry Lab",
        "Construct hyperbolic geodesics, horocycles, and tessellations inline.",
    ),
    (
        "particle_physics",
        "particle_physics",
        "ParticlePhysicsWorkbench",
        "Interactive Particle Physics & Feynman Kinematics Lab",
        "Simulate relativistic scattering cross-sections and invariant mass spectra.",
    ),
    (
        "quantum_mechanics",
        "quantum",
        "WavePacketTool",
        "Interactive Quantum Wavepacket & Tunneling Simulator",
        "Evolve Schrödinger wavepackets across potential barriers via Crank-Nicolson.",
    ),
    (
        "quantum_measurement_decoherence",
        "quantum",
        "DecoherenceLabTool",
        "Interactive Quantum Measurement & Decoherence Lab",
        "Track Lindblad density-matrix purity decay and pointer-state emergence.",
    ),
    (
        "signal_processing",
        "signal_processing",
        "SignalProcessingWorkbench",
        "Interactive Signal Processing & Spectral FFT Lab",
        "Filter waveforms and inspect windowing, spectrograms, and aliasing.",
    ),
    (
        "solaris_astrophysics",
        "astrophysics",
        "SolarisAstrophysicsTool",
        "Interactive Stellar Structure & Orbital Astrophysics Lab",
        "Explore stellar equilibrium profiles and gravitational N-body orbits.",
    ),
    (
        "statistical_mechanics",
        "statistical_mechanics",
        "IsingModelTool",
        "Interactive Statistical Mechanics & Ising Phase Transition Lab",
        "Vary temperature near Tc to observe magnetization and susceptibility scaling.",
    ),
    (
        "stochastic_processes",
        "stochastic",
        "StochasticWorkbench",
        "Interactive Stochastic Processes & Ito SDE Simulator",
        "Generate Brownian paths, Ornstein-Uhlenbeck trajectories, and hitting times.",
    ),
    (
        "ualbf_quasiperfect",
        "number_theory",
        "QuasiperfectExplorerTool",
        "Interactive Quasiperfect Number & UALBF Search Lab",
        "Inspect divisor-sum bounds and odd quasiperfect divisibility constraints.",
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
            "TraceabilityTab",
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

/// Renders an accessible lazy-loaded same-origin `<figure class="sim-sandbox">` element.
pub(super) fn render_sim_sandbox_figure(spec: &SimEmbedSpec, figure_index: usize) -> String {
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
