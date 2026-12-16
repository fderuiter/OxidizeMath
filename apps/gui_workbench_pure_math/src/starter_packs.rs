#![cfg(feature = "pure_math")]
//! Domain-scoped guided story tours (`PresetStoryMetadata`) and playable AST challenges (`GoalChallengeMetadata`).

use crate::framework::CalloutSpec;
use crate::starter_gallery::{GoalChallengeMetadata, PresetStoryMetadata, StoryStep};

#[oxidizemath::verified_engine::verified]
const fn pin(
    tag: &'static str,
    target_point: [f64; 2],
    label_offset: [f32; 2],
    text: &'static str,
) -> CalloutSpec {
    CalloutSpec {
        tag,
        target_point,
        label_offset,
        text,
    }
}

mod parrondo_kelly_packs {
    use super::*;

    const KELLY_DEEP_LOSS: &str = r#"{"metadata":{"schema_version":"1.0","title":"Deep Bias Collapse","domain":"financial_math","timestamp":"2026-11-23T00:00:00Z"},"config":{"p_a_base":0.5,"p_b0_base":0.1,"p_b1_base":0.75,"epsilon":0.038,"modulus":3,"schedule":"ABB","num_walkers":512,"num_steps":240,"seed":42,"view_mode":"SplitOverview"}}"#;
    const KELLY_WEDGE: &str = r#"{"metadata":{"schema_version":"1.0","title":"Harmer-Abbott Paradox Wedge","domain":"financial_math","timestamp":"2026-11-23T00:00:00Z"},"config":{"p_a_base":0.5,"p_b0_base":0.1,"p_b1_base":0.75,"epsilon":0.005,"modulus":3,"schedule":"ABB","num_walkers":512,"num_steps":240,"seed":42,"view_mode":"SplitOverview"}}"#;
    const KELLY_AABB: &str = r#"{"metadata":{"schema_version":"1.0","title":"AABB Ratchet Schedule","domain":"financial_math","timestamp":"2026-11-23T00:00:00Z"},"config":{"p_a_base":0.5,"p_b0_base":0.1,"p_b1_base":0.75,"epsilon":0.004,"modulus":3,"schedule":"AABB","num_walkers":512,"num_steps":240,"seed":42,"view_mode":"SplitOverview"}}"#;

    const KELLY_RATCHET_STEPS: &[StoryStep] = &[
        StoryStep {
            title: "Excessive Bias Crushes Every Schedule",
            narrative: "At bias ε = 0.038, standalone Game A (E[ΔW_A] = -0.076) and Game B (E[ΔW_B] < -0.06) drag down even the ABB ratchet: every Kelly badge reports NoEdge.",
            preset_generator: || KELLY_DEEP_LOSS,
            callouts: &[pin(
                "parrondo_kelly_step",
                [180.0, -9.0],
                [-24.0, 22.0],
                "ε = 0.038: ABB ratchet overwhelmed",
            )],
            focus_observables: &["gain_a", "gain_b", "gain_mix", "gain_schedule"],
        },
        StoryStep {
            title: "Entering the Harmer-Abbott Paradox Wedge",
            narrative: "Lowering bias to ε = 0.005 keeps Game A (-0.010) and Game B (-0.0087) individually losing, yet Game A agitates walkers out of the W mod 3 = 0 trap so ABB compounds at +0.0176/step!",
            preset_generator: || KELLY_WEDGE,
            callouts: &[pin(
                "parrondo_kelly_step",
                [180.0, 3.2],
                [-28.0, -24.0],
                "ABB synthesizes Kelly f* > 0 from two NoEdge games",
            )],
            focus_observables: &["gain_a", "gain_b", "gain_mix", "gain_schedule"],
        },
        StoryStep {
            title: "Comparing Periodic Schedules (AABB vs ABB)",
            narrative: "Switching to AABB at ε = 0.004 reshapes stationary modulo-3 occupancy π_sched, demonstrating how non-commuting Markov operators P_A and P_B rectify asymmetric traps.",
            preset_generator: || KELLY_AABB,
            callouts: &[pin(
                "parrondo_kelly_step",
                [180.0, 3.6],
                [-28.0, -24.0],
                "Broken detailed balance rectifies Z/3Z trap",
            )],
            focus_observables: &["gain_a", "gain_b", "gain_mix", "gain_schedule"],
        },
    ];

    inventory::submit! {
        PresetStoryMetadata {
            id: "parrondo_kelly_ratchet_tour",
            title: "Parrondo's Kelly Ratchet Tour",
            description: "Discover how alternating two Kelly-NoEdge games breaks detailed balance on Z/3Z to synthesize positive stationary drift.",
            category: "Guided Story",
            icon: "📖",
            domain: "financial_math",
            tool_name: "ParrondoParadoxTool",
            steps: KELLY_RATCHET_STEPS,
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "parrondo_kelly_wedge_hunt",
            title: "Unlock the Parrondo Kelly Wedge",
            description: "Keep standalone Game A and Game B strictly losing while tuning into the modulo-M paradox wedge where both random mixing and periodic scheduling win.",
            category: "Challenge",
            icon: "🎯",
            domain: "financial_math",
            tool_name: "ParrondoParadoxTool",
            initial_preset_generator: || KELLY_DEEP_LOSS,
            goal_summary: "Keep Game A and Game B losing (gain_a < -0.002, gain_b < -0.002) while achieving gain_mix > 0.008 and gain_schedule > 0.012.",
            predicate_expr: "gain_a < -0.002 && gain_b < -0.002 && gain_mix > 0.008 && gain_schedule > 0.012",
            hint: "Open the 2D Regime Atlas on (p_a_base, epsilon) and teleport into the 'Full Paradox Wedge' near p_A = 0.50, ε ≈ 0.005.",
            win_message: "Challenge solved! Standalone Game A and Game B remain losing (Kelly NoEdge), yet broken detailed balance yields positive ratchet growth.",
            callouts: &[pin(
                "parrondo_kelly_challenge",
                [160.0, 0.0],
                [16.0, -22.0],
                "Break-even threshold E[ΔW] = 0",
            )],
            focus_observables: &["gain_a", "gain_b", "gain_mix", "gain_schedule"],
        }
    }
}

mod kelly_packs {
    use super::*;

    const STEP_HALF: &str = r#"{"metadata":{"schema_version":"1.0","title":"Half Kelly Stability","domain":"financial_math","timestamp":"2026-11-21T00:00:00Z"},"config":{"initial_bankroll":1000.0,"probability":0.6,"odds":1.0,"num_bets":200,"stake_multiplier":0.5}}"#;
    const STEP_FULL: &str = r#"{"metadata":{"schema_version":"1.0","title":"Full Kelly Optimum","domain":"financial_math","timestamp":"2026-11-21T00:00:00Z"},"config":{"initial_bankroll":1000.0,"probability":0.6,"odds":1.0,"num_bets":200}}"#;
    const STEP_RUIN: &str = r#"{"metadata":{"schema_version":"1.0","title":"Overbetting Ruin","domain":"financial_math","timestamp":"2026-11-21T00:00:00Z"},"config":{"initial_bankroll":1000.0,"probability":0.6,"odds":1.0,"num_bets":200,"stake_multiplier":2.5}}"#;

    const KELLY_STEPS: &[StoryStep] = &[
        StoryStep {
            title: "Half-Kelly Cushion",
            narrative: "A 60% coin at even-money (net odds b = 1.0) has f* = 20%. Betting 0.5f* (10%) compounds steadily with low volatility.",
            preset_generator: || STEP_HALF,
            callouts: &[pin("kelly_step", [140.0, 2200.0], [-20.0, -28.0], "0.5f* retains 75% log-growth")],
            focus_observables: &["kelly_fraction", "stake_multiplier", "expected_growth_rate"],
        },
        StoryStep {
            title: "Optimal Full Kelly Peak",
            narrative: "At 1.0f* (20% stake), expected logarithmic growth g = p ln(1+bf) + q ln(1-f) reaches its global maximum (+0.0201/bet).",
            preset_generator: || STEP_FULL,
            callouts: &[pin("kelly_step", [140.0, 4500.0], [-24.0, -28.0], "Optimal f* = 20% maximizes g > 0")],
            focus_observables: &["kelly_fraction", "stake_multiplier", "expected_growth_rate"],
        },
        StoryStep {
            title: "Overbetting Past 2f* Triggers Ruin",
            narrative: "Above 2f* (40% stake), volatility drag overwhelms positive expected value: g turns negative (-0.0340 at 2.5f*) and wealth decays toward zero.",
            preset_generator: || STEP_RUIN,
            callouts: &[pin("kelly_step", [140.0, 120.0], [18.0, -26.0], "2.5f* overbet: EV > 0 yet g < 0")],
            focus_observables: &["expected_value", "stake_multiplier", "expected_growth_rate"],
        },
    ];

    inventory::submit! {
        PresetStoryMetadata {
            id: "kelly_paradox_tour",
            title: "Kelly Overbetting Ruin Tour",
            description: "Why wagering past 2f* on a favorable coin destroys wealth despite positive expected value.",
            category: "Guided Story",
            icon: "📖",
            domain: "financial_math",
            tool_name: "BankrollGrowthTool",
            steps: KELLY_STEPS,
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "kelly_ruin_trap",
            title: "Kelly Ruin Trap",
            description: "Keep positive EV while pushing stake size past 2f* until expected log-growth turns negative.",
            category: "Challenge",
            icon: "🎯",
            domain: "financial_math",
            tool_name: "BankrollGrowthTool",
            initial_preset_generator: || STEP_FULL,
            goal_summary: "Keep a positive-edge bet (expected_value > 0.05) while raising Stake Multiplier above 2.0f* so expected_growth_rate drops below -0.01.",
            predicate_expr: "expected_value > 0.05 && stake_multiplier > 2.0 && expected_growth_rate < -0.01",
            hint: "Drag the 'Stake Multiplier (× f*)' slider above 2.2 while keeping Win Probability at 0.60 and Net Odds at 1.0.",
            win_message: "Challenge solved: Kelly Ruin Trap! Even with positive expected value, betting above 2f* yields negative logarithmic growth.",
            callouts: &[pin("kelly_challenge_baseline", [0.0, 1000.0], [36.0, -24.0], "Initial bankroll W₀ = 1000")],
            focus_observables: &["expected_value", "stake_multiplier", "expected_growth_rate"],
        }
    }
}

mod chladni_wave_tank_packs {
    use super::*;

    const PLATE_NODAL_DETUNED: &str = r#"{"metadata":{"schema_version":"1.0","title":"Detuned Nodal Forcing","domain":"analysis","timestamp":"2026-11-23T00:00:00Z"},"config":{"preset":"SquareChladniPlate","medium":"BiharmonicPlate","boundary":"Neumann","clamp_layout":"CenterPin","colormap":"PerceptualThermal","secondary_plot":"RadialFftSpectrum","wave_speed":0.0,"plate_stiffness":0.0004,"damping":0.08,"time_step":0.002,"driver_enabled":true,"line_source":false,"driver_x":0.22,"driver_y":0.5,"driver_frequency":0.56,"driver_amplitude":65.0,"barrier_enabled":false,"slit_count":2,"slit_width":3,"slit_separation":32.0,"barrier_x":28,"detector_x":96,"lens_enabled":false,"refractive_index":1.6,"lens_aperture":34.0,"show_nodal_contours":true,"show_sand_particles":true,"rng_seed":3290092062}}"#;
    const PLATE_RESONANT_13: &str = r#"{"metadata":{"schema_version":"1.0","title":"Resonant Chladni Mode (1, 3)","domain":"analysis","timestamp":"2026-11-23T00:00:00Z"},"config":{"preset":"SquareChladniPlate","medium":"BiharmonicPlate","boundary":"Neumann","clamp_layout":"CenterPin","colormap":"PerceptualThermal","secondary_plot":"RadialFftSpectrum","wave_speed":0.0,"plate_stiffness":0.0004,"damping":0.08,"time_step":0.002,"driver_enabled":true,"line_source":false,"driver_x":0.35,"driver_y":0.08,"driver_frequency":0.3142,"driver_amplitude":65.0,"barrier_enabled":false,"slit_count":2,"slit_width":3,"slit_separation":32.0,"barrier_x":28,"detector_x":96,"lens_enabled":false,"refractive_index":1.6,"lens_aperture":34.0,"show_nodal_contours":true,"show_sand_particles":true,"rng_seed":3290092062}}"#;
    const LENS_BICONVEX_BASE: &str = r#"{"metadata":{"schema_version":"1.0","title":"Biconvex Baseline Lens","domain":"analysis","timestamp":"2026-11-23T00:00:00Z"},"config":{"preset":"AcousticLens","medium":"AcousticWave","boundary":"Sponge","clamp_layout":"None","colormap":"PerceptualThermal","secondary_plot":"DetectorCrossSection","wave_speed":1.0,"plate_stiffness":0.0,"damping":0.002,"time_step":0.4,"driver_enabled":true,"line_source":true,"driver_x":0.12598425196850394,"driver_y":0.5,"driver_frequency":0.14,"driver_amplitude":2.8,"barrier_enabled":false,"slit_count":2,"slit_width":3,"slit_separation":32.0,"barrier_x":28,"detector_x":92,"lens_enabled":true,"refractive_index":1.65,"lens_aperture":38.0,"show_nodal_contours":true,"show_sand_particles":false,"rng_seed":505802944}}"#;
    const LENS_LUNEBURG_AST: &str = r#"{"metadata":{"schema_version":"1.0","title":"Luneburg Metamaterial Focus","domain":"analysis","timestamp":"2026-11-23T00:00:00Z"},"config":{"preset":"AcousticLens","medium":"AcousticWave","boundary":"Sponge","clamp_layout":"None","colormap":"PerceptualThermal","secondary_plot":"DetectorCrossSection","wave_speed":1.0,"plate_stiffness":0.0,"damping":0.002,"time_step":0.4,"driver_enabled":true,"line_source":true,"driver_x":0.12598425196850394,"driver_y":0.5,"driver_frequency":0.14,"driver_amplitude":2.8,"barrier_enabled":false,"slit_count":2,"slit_width":3,"slit_separation":32.0,"barrier_x":28,"detector_x":92,"lens_enabled":true,"refractive_index":1.65,"lens_aperture":38.0,"show_nodal_contours":true,"show_sand_particles":false,"rng_seed":505802944,"refractive_mode":"Formula","refractive_expr":"sqrt(1 + a * max(0, 1 - ((x - 0.45)^2 + (y - 0.5)^2) / r^2))","refractive_params":{"a":1.0,"r":0.31}}}"#;

    const CHLADNI_STEPS: &[StoryStep] = &[
        StoryStep {
            title: "Detuned Nodal Forcing Scatters Sand",
            narrative: "Driving (0.22, 0.50) along a nodal symmetry axis at detuned 0.56 Hz starves the (1, 3) cosine mode and leaves sand grains agitated.",
            preset_generator: || PLATE_NODAL_DETUNED,
            callouts: &[pin("chladni_fft", [3.0, 0.02], [28.0, -22.0], "Detuned forcing splits modal energy")],
            focus_observables: &["driver_frequency", "sand_nodal_energy", "dominant_k"],
        },
        StoryStep {
            title: "Resonant Mode (1, 3) Antinode Lock",
            narrative: "Clicking mode (1, 3) moves the driver to antinode (0.35, 0.08) at f₁,₃ = 0.3142 Hz, locking crisp fourfold Chladni nodal contours.",
            preset_generator: || PLATE_RESONANT_13,
            callouts: &[pin("chladni_fft", [3.16, 0.05], [28.0, -24.0], "Sharp |k| peak at mode (1, 3)")],
            focus_observables: &["driver_frequency", "sand_nodal_energy", "dominant_k"],
        },
        StoryStep {
            title: "Continuous Luneburg GRIN Focusing",
            narrative: "Replacing a sharp biconvex boundary with n(x, y) = √(1 + a(1 - r²/R²)) bends wavefronts without spherical aberration into a >= 3.3x focal peak.",
            preset_generator: || LENS_LUNEBURG_AST,
            callouts: &[pin("lens_focus", [63.5, 1.5], [32.0, -24.0], "Aberration-free Luneburg focus at y = 63.5")],
            focus_observables: &["focal_gain", "focal_fwhm", "effective_courant"],
        },
    ];

    inventory::submit! {
        PresetStoryMetadata {
            id: "chladni_resonance_and_metamaterial_tour",
            title: "Chladni Eigenmodes & Luneburg Lenses",
            description: "Compare detuned nodal forcing against resonant (1, 3) Chladni modes and sculpt aberration-free 2D GRIN acoustic lenses.",
            category: "Guided Story",
            icon: "🔔",
            domain: "analysis",
            tool_name: "ChladniWaveTankTool",
            steps: CHLADNI_STEPS,
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "chladni_nodal_resonance",
            title: "Pin & Lock a Chladni Eigenmode",
            description: "Select a resonant eigenmode off the nodal line, place a custom nodal pin, and settle the 4,000 sand grains.",
            category: "Challenge",
            icon: "🎯",
            domain: "analysis",
            tool_name: "ChladniWaveTankTool",
            initial_preset_generator: || PLATE_NODAL_DETUNED,
            goal_summary: "Click mode (1, 3) in the 6x6 lattice, Shift+Click at least one nodal clamp pin on a dark contour, and let sand_nodal_energy settle below 0.22.",
            predicate_expr: "abs(driver_frequency - 0.3142) < 0.02 && custom_pin_count >= 1.0 && sand_nodal_energy > 0.001 && sand_nodal_energy < 0.22",
            hint: "Click '1,3' in the Eigenmode Lattice to tune 0.3142 Hz at (0.35, 0.08), then Shift+Click on a nodal contour line on the plate.",
            win_message: "Challenge solved: Resonant antinode forcing and nodal pinning locked the (1, 3) Chladni sand figure!",
            callouts: &[pin("chladni_goal", [3.16, 0.04], [28.0, -22.0], "Lock mode (1, 3) & Shift+Click a nodal pin")],
            focus_observables: &["driver_frequency", "custom_pin_count", "sand_nodal_energy"],
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "metamaterial_luneburg_focus",
            title: "Sculpt a 3.3x Metamaterial Focus",
            description: "Replace the biconvex lens (~2.49x gain) with a continuous 2D n(x, y) Luneburg or GRIN profile reaching >= 3.3x focal gain.",
            category: "Challenge",
            icon: "🔍",
            domain: "analysis",
            tool_name: "ChladniWaveTankTool",
            initial_preset_generator: || LENS_BICONVEX_BASE,
            goal_summary: "Switch Acoustic Lens to '2D Formula n(x, y)' with a Luneburg or Parabolic GRIN expression so focal_gain >= 3.3 and focal_fwhm <= 20.",
            predicate_expr: "focal_gain >= 3.3 && focal_fwhm <= 20.0",
            hint: "Select '2D Formula n(x, y)' under Acoustic Lens and pick the 'Luneburg' or 'Parabolic GRIN' preset, then let wavefronts reach x = 92.",
            win_message: "Challenge solved: Your continuous 2D refractive-index profile beat spherical aberration with >= 3.3x focal gain!",
            callouts: &[pin("lens_goal", [63.5, 1.2], [32.0, -24.0], "Raise focal_gain >= 3.3x & narrow FWHM <= 20")],
            focus_observables: &["focal_gain", "focal_fwhm", "effective_courant"],
        }
    }
}

// [cite:paradox_lab]
