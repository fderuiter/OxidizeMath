#![cfg(feature = "applied")]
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

mod parrondo_jump_packs {
    use super::*;

    const JUMP_UNSOLVED: &str = r#"{"metadata":{"schema_version":"1.0","title":"Over-Biased Jump Chain","domain":"paradox_lab","timestamp":"2026-11-23T00:00:00Z"},"config":{"bias_epsilon":0.038,"mix_gamma":0.05,"jump_switch_rate":1.2,"variant":"CapitalDependent","focus_schedule":"PeriodicABB","steps":120,"walkers":256,"seed":42}}"#;
    const JUMP_CAPITAL_WEDGE: &str = r#"{"metadata":{"schema_version":"1.0","title":"Capital-Dependent Ratchet","domain":"paradox_lab","timestamp":"2026-11-23T00:00:00Z"},"config":{"bias_epsilon":0.005,"mix_gamma":0.5,"jump_switch_rate":1.2,"variant":"CapitalDependent","focus_schedule":"PeriodicABB","steps":120,"walkers":256,"seed":42}}"#;
    const JUMP_HISTORY_WEDGE: &str = r#"{"metadata":{"schema_version":"1.0","title":"History-Dependent Parrondo Chain","domain":"paradox_lab","timestamp":"2026-11-23T00:00:00Z"},"config":{"bias_epsilon":0.004,"mix_gamma":0.5,"jump_switch_rate":2.0,"variant":"HistoryDependent","focus_schedule":"RandomMix","steps":120,"walkers":256,"seed":42}}"#;

    const JUMP_STEPS: &[StoryStep] = &[
        StoryStep {
            title: "Starved Mixture & Heavy Bias",
            narrative: "With ε = 0.038 and mixture weight γ = 0.05, walkers rarely invoke Game A to escape bad modulo-3 states: discrete chains and Gillespie jumps drift downward.",
            preset_generator: || JUMP_UNSOLVED,
            callouts: &[pin(
                "parrondo_jump_step",
                [90.0, -4.5],
                [-24.0, 20.0],
                "ε = 0.038, γ = 0.05: all schedules lose",
            )],
            focus_observables: &["drift_a", "drift_b", "drift_abb", "drift_mix"],
        },
        StoryStep {
            title: "Capital-Dependent ABB & Gillespie SSA",
            narrative: "At ε = 0.005 and γ = 0.50, Pure A (-0.010) and Pure B (-0.0087) still lose, while Periodic ABB (+0.0176) and continuous-time Poisson switching climb steadily.",
            preset_generator: || JUMP_CAPITAL_WEDGE,
            callouts: &[pin(
                "parrondo_jump_step",
                [90.0, 1.6],
                [-26.0, -24.0],
                "ABB & SSA rectify modulo-3 trap",
            )],
            focus_observables: &["drift_a", "drift_b", "drift_abb", "drift_mix"],
        },
        StoryStep {
            title: "History-Dependent 4-State Parrondo Chain",
            narrative: "Switching to HistoryDependent replaces modulo-3 capital traps with 2-step memory states {LL, LW, WL, WW}, proving memory coupling alone suffices for Parrondo's paradox.",
            preset_generator: || JUMP_HISTORY_WEDGE,
            callouts: &[pin(
                "parrondo_jump_step",
                [90.0, 1.4],
                [-26.0, -24.0],
                "2-step memory {LL,LW,WL,WW} ratchet",
            )],
            focus_observables: &["drift_a", "drift_b", "drift_abb", "drift_mix"],
        },
    ];

    inventory::submit! {
        PresetStoryMetadata {
            id: "parrondo_jump_ratchet_tour",
            title: "Parrondo's Jump & Memory Ratchet Tour",
            description: "Compare capital-dependent, history-dependent, and continuous-time Gillespie SSA switching ratchets.",
            category: "Guided Story",
            icon: "📖",
            domain: "paradox_lab",
            tool_name: "ParrondoJumpRatchetTool",
            steps: JUMP_STEPS,
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "parrondo_jump_ratchet_challenge",
            title: "Tune the Stochastic Jump Ratchet",
            description: "Keep Pure Game A and Pure Game B strictly losing while tuning bias ε and mixing weight γ so both Periodic ABB and Random Mix drift upward.",
            category: "Challenge",
            icon: "🎯",
            domain: "paradox_lab",
            tool_name: "ParrondoJumpRatchetTool",
            initial_preset_generator: || JUMP_UNSOLVED,
            goal_summary: "Keep Pure A and Pure B losing (drift_a < -0.002, drift_b < -0.002) while raising drift_abb > 0.012 and drift_mix > 0.010.",
            predicate_expr: "drift_a < -0.002 && drift_b < -0.002 && drift_abb > 0.012 && drift_mix > 0.010",
            hint: "Open the 2D Regime Atlas on (bias_epsilon, mix_gamma) or set ε ≈ 0.005 and γ ≈ 0.50.",
            win_message: "Challenge solved! Both discrete periodic ABB and stochastic γ-mixing synthesize positive drift out of two losing Markov chains.",
            callouts: &[pin(
                "parrondo_jump_challenge",
                [80.0, 0.0],
                [16.0, -20.0],
                "Zero-drift break-even line",
            )],
            focus_observables: &["drift_a", "drift_b", "drift_abb", "drift_mix"],
        }
    }
}

mod braess_and_simpson_packs {
    use super::*;

    const BRAESS_CLOSED: &str = r#"{"metadata":{"schema_version":"1.0","title":"Parallel Highways (Closed Shortcut)","domain":"paradox_lab","timestamp":"2026-11-23T00:00:00Z"},"config":{"demand":1.0,"congestion_slope":1.0,"bypass_latency":1.0,"shortcut_cost":0.0,"shortcut_toll":0.0,"shortcut_open":false,"continuum_mfg_mode":false,"mfg_viscosity":0.08,"mfg_grid_points":33}}"#;
    const BRAESS_GRIDLOCK: &str = r#"{"metadata":{"schema_version":"1.0","title":"Selfish Shortcut Gridlock","domain":"paradox_lab","timestamp":"2026-11-23T00:00:00Z"},"config":{"demand":1.0,"congestion_slope":1.0,"bypass_latency":1.0,"shortcut_cost":0.0,"shortcut_toll":0.0,"shortcut_open":true,"continuum_mfg_mode":false,"mfg_viscosity":0.08,"mfg_grid_points":33}}"#;
    const BRAESS_PIGOU: &str = r#"{"metadata":{"schema_version":"1.0","title":"Pigouvian Externality Pricing","domain":"paradox_lab","timestamp":"2026-11-23T00:00:00Z"},"config":{"demand":0.8,"congestion_slope":1.0,"bypass_latency":1.0,"shortcut_cost":0.0,"shortcut_toll":0.5,"shortcut_open":true,"continuum_mfg_mode":false,"mfg_viscosity":0.08,"mfg_grid_points":33}}"#;
    const BRAESS_CHALLENGE_INIT: &str = r#"{"metadata":{"schema_version":"1.0","title":"Untolled Wheatstone Slowdown","domain":"paradox_lab","timestamp":"2026-11-23T00:00:00Z"},"config":{"demand":0.8,"congestion_slope":1.0,"bypass_latency":1.0,"shortcut_cost":0.0,"shortcut_toll":0.0,"shortcut_open":true,"continuum_mfg_mode":false,"mfg_viscosity":0.08,"mfg_grid_points":33}}"#;

    const BRAESS_STEPS: &[StoryStep] = &[
        StoryStep {
            title: "Symmetric Parallel Split (Shortcut Closed)",
            narrative: "When central link A→B is closed at demand D = 1.0, commuters split 50/50 across upper and lower routes for an average latency of 1.50 (PoA = 1.00).",
            preset_generator: || BRAESS_CLOSED,
            callouts: &[pin(
                "braess_step",
                [1.0, 1.5],
                [18.0, -24.0],
                "Closed A→B: L = 1.50 (PoA = 1.00)",
            )],
            focus_observables: &["wardrop_latency", "closed_latency", "pigou_latency", "price_of_anarchy"],
        },
        StoryStep {
            title: "Opening Zero-Cost Shortcut Triggers Braess Slowdown",
            narrative: "Opening zero-cost link A→B makes zig-zag S→A→B→T a dominant strategy: 100% of drivers pile onto congested links S→A and B→T, raising everyone's travel time from 1.50 to 2.00 (PoA = 4/3)!",
            preset_generator: || BRAESS_GRIDLOCK,
            callouts: &[pin(
                "braess_step",
                [1.0, 2.0],
                [-36.0, -24.0],
                "Braess Paradox: L_Wardrop = 2.00 > 1.50!",
            )],
            focus_observables: &["wardrop_latency", "closed_latency", "pigou_latency", "price_of_anarchy"],
        },
        StoryStep {
            title: "Pigouvian Marginal-Externality Toll Restores Optimum",
            narrative: "At D = 0.8, charging Pigouvian toll τ* = 0.50 internalizes congestion externalities so Wardrop equilibrium matches the Pigou social optimum (L = 1.375 < L_closed = 1.40, PoA = 1.00).",
            preset_generator: || BRAESS_PIGOU,
            callouts: &[pin(
                "braess_step",
                [0.8, 1.375],
                [18.0, -24.0],
                "Pigou toll τ* = 0.50 achieves L = 1.375 < L_closed",
            )],
            focus_observables: &["wardrop_latency", "closed_latency", "pigou_latency", "price_of_anarchy"],
        },
    ];

    inventory::submit! {
        PresetStoryMetadata {
            id: "braess_wheatstone_paradox_tour",
            title: "Braess's Wheatstone Congestion Tour",
            description: "Why adding a zero-cost road slows down every commuter—and how Pigouvian congestion pricing eliminates the Price of Anarchy.",
            category: "Guided Story",
            icon: "📖",
            domain: "paradox_lab",
            tool_name: "BraessNetworkParadoxTool",
            steps: BRAESS_STEPS,
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "braess_pigou_pricing_challenge",
            title: "Eliminate the Price of Anarchy",
            description: "At demand D = 0.8, untolled selfish routing suffers L_Wardrop = 1.60 > L_closed = 1.40. Price the shortcut to match the Pigou social optimum (1.375)!",
            category: "Challenge",
            icon: "🎯",
            domain: "paradox_lab",
            tool_name: "BraessNetworkParadoxTool",
            initial_preset_generator: || BRAESS_CHALLENGE_INIT,
            goal_summary: "Beat closed-road latency (wardrop_latency < closed_latency - 0.015) and drive Price of Anarchy to social optimality (price_of_anarchy <= 1.008).",
            predicate_expr: "wardrop_latency < closed_latency - 0.015 && wardrop_latency <= pigou_latency + 0.01 && price_of_anarchy <= 1.008",
            hint: "Merely closing the shortcut only reaches L = 1.40 (PoA = 1.018). Keep A→B open and tune Shortcut Toll τ (or use the (demand, shortcut_toll) 2D Atlas) until selfish routing internalizes marginal congestion!",
            win_message: "Challenge solved! Your Pigouvian toll internalized congestion externalities, beating closed-road travel time and driving PoA to 1.00!",
            callouts: &[pin(
                "braess_challenge",
                [0.8, 1.375],
                [18.0, -24.0],
                "Target Pigou optimum L* = 1.375 at D = 0.8",
            )],
            focus_observables: &["wardrop_latency", "closed_latency", "pigou_latency", "price_of_anarchy"],
        }
    }

    const SIMPSON_CONFOUNDED: &str = r#"{"metadata":{"schema_version":"1.0","title":"Confounded Observational Trial","domain":"clinical_trials","timestamp":"2026-11-23T00:00:00Z"},"config":{"randomization_type":"Stratified","n_subjects":24,"block_size":4}}"#;
    const SIMPSON_WASHOUT: &str = r#"{"metadata":{"schema_version":"1.0","title":"Confounded Null Washout","domain":"clinical_trials","timestamp":"2026-11-23T00:00:00Z"},"config":{"randomization_type":"Stratified","n_subjects":24,"block_size":4,"simpson_config":{"mild_treatment_share":0.33,"severe_treatment_share":0.67,"stratum_size":400,"mild_counts":{"treat_event":13,"treat_no_event":119,"ctrl_event":40,"ctrl_no_event":228},"severe_counts":{"treat_event":80,"treat_no_event":188,"ctrl_event":53,"ctrl_no_event":79}}}}"#;
    const SIMPSON_BALANCED: &str = r#"{"metadata":{"schema_version":"1.0","title":"Balanced Stratified Trial","domain":"clinical_trials","timestamp":"2026-11-23T00:00:00Z"},"config":{"randomization_type":"Stratified","n_subjects":24,"block_size":4,"simpson_config":{"mild_treatment_share":0.5,"severe_treatment_share":0.5,"stratum_size":400,"mild_counts":{"treat_event":20,"treat_no_event":180,"ctrl_event":30,"ctrl_no_event":170},"severe_counts":{"treat_event":60,"treat_no_event":140,"ctrl_event":80,"ctrl_no_event":120}}}}"#;

    const SIMPSON_STEPS: &[StoryStep] = &[
        StoryStep {
            title: "Severity Confounding Flips Pooled Relative Risk",
            narrative: "Treatment lowers adverse events in Mild (10% vs 15%, RR₁ = 0.67) AND Severe (30% vs 40%, RR₂ = 0.75) patients—yet routing 80% of Severe cases to Treatment inflates Pooled RR = 1.22!",
            preset_generator: || SIMPSON_CONFOUNDED,
            callouts: &[pin(
                "simpson_step",
                [1.22, 1.0],
                [18.0, 18.0],
                "Confounded 20%/80% split: Pooled RR = 1.22 > 1",
            )],
            focus_observables: &["mild_rr", "severe_rr", "pooled_rr", "simpson_reversal"],
        },
        StoryStep {
            title: "Moderate Imbalance Masks Protective Signal",
            narrative: "At a 33% Mild / 67% Severe allocation split, severity confounding cancels out the true drug benefit, producing a false null Pooled RR ≈ 0.99.",
            preset_generator: || SIMPSON_WASHOUT,
            callouts: &[pin(
                "simpson_step",
                [0.99, 1.0],
                [18.0, 18.0],
                "33%/67% split washes out efficacy (RR ≈ 1.0)",
            )],
            focus_observables: &["mild_rr", "severe_rr", "pooled_rr", "simpson_reversal"],
        },
        StoryStep {
            title: "Equalized Stratum Shares Restore True Causal Effect",
            narrative: "Balancing Mild and Severe treatment shares at 50%/50% orthogonalizes treatment assignment from baseline severity, aligning Pooled RR = 0.73 with within-stratum efficacy.",
            preset_generator: || SIMPSON_BALANCED,
            callouts: &[pin(
                "simpson_step",
                [0.73, 1.0],
                [18.0, 18.0],
                "Balanced 50%/50% arms: Pooled RR = 0.73 < 1",
            )],
            focus_observables: &["mild_rr", "severe_rr", "pooled_rr", "simpson_reversal"],
        },
    ];

    inventory::submit! {
        PresetStoryMetadata {
            id: "simpson_confounding_reversal_tour",
            title: "Simpson's Paradox Clinical Confounding Tour",
            description: "See how unequal severity allocation flips a protective drug into an apparent hazard—and how stratified balancing restores causal validity.",
            category: "Guided Story",
            icon: "📖",
            domain: "clinical_trials",
            tool_name: "RandomizationTool",
            steps: SIMPSON_STEPS,
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "simpson_deconfounding_challenge",
            title: "Resolve Simpson's Clinical Reversal",
            description: "Eliminate severity confounding by tuning Mild and Severe treatment shares until Pooled RR aligns with the protective within-stratum effect.",
            category: "Challenge",
            icon: "🎯",
            domain: "clinical_trials",
            tool_name: "RandomizationTool",
            initial_preset_generator: || SIMPSON_CONFOUNDED,
            goal_summary: "Preserve protective stratum risks (mild_rr < 0.85, severe_rr < 0.85) while lowering pooled_rr < 0.80 and clearing simpson_reversal < 0.5.",
            predicate_expr: "mild_rr < 0.85 && severe_rr < 0.85 && pooled_rr < 0.80 && simpson_reversal < 0.5",
            hint: "Adjust the Mild and Severe Treatment Share sliders toward equal allocation (or click the 'Balanced Protective' diagonal in the 2D Regime Atlas).",
            win_message: "Challenge solved! Balancing treatment shares across prognostic strata eliminated Simpson's Paradox and revealed Pooled RR < 0.80.",
            callouts: &[pin(
                "simpson_challenge",
                [1.0, 1.0],
                [16.0, 18.0],
                "Null threshold RR = 1.0",
            )],
            focus_observables: &["mild_rr", "severe_rr", "pooled_rr", "simpson_reversal"],
        }
    }
}

#[cfg(feature = "economics")]
mod replicator_packs {
    use super::*;

    const PD_COOP: &str = r#"{"metadata":{"schema_version":"1.0","title":"Prisoner's Dilemma Collapse","domain":"game_theory","timestamp":"2026-11-21T00:00:00Z"},"config":{"payoff_matrix":[[3.0,0.0],[5.0,1.0]],"initial_population":[0.9,0.1],"time_horizon":10.0,"dt":0.05,"strategy_names":["Cooperate","Defect"]}}"#;
    const STAG_LOW: &str = r#"{"metadata":{"schema_version":"1.0","title":"Stag Hunt Below Threshold","domain":"game_theory","timestamp":"2026-11-21T00:00:00Z"},"config":{"payoff_matrix":[[4.0,0.0],[3.0,2.0]],"initial_population":[0.55,0.45],"time_horizon":12.0,"dt":0.05,"strategy_names":["Stag","Hare"]}}"#;
    const STAG_HIGH: &str = r#"{"metadata":{"schema_version":"1.0","title":"Stag Hunt Coordination","domain":"game_theory","timestamp":"2026-11-21T00:00:00Z"},"config":{"payoff_matrix":[[4.0,0.0],[3.0,2.0]],"initial_population":[0.75,0.25],"time_horizon":12.0,"dt":0.05,"strategy_names":["Stag","Hare"]}}"#;
    const PD_INIT: &str = r#"{"metadata":{"schema_version":"1.0","title":"Mild Harmony Baseline","domain":"game_theory","timestamp":"2026-11-21T00:00:00Z"},"config":{"payoff_matrix":[[3.0,2.0],[2.5,1.5]],"initial_population":[0.9,0.1],"time_horizon":10.0,"dt":0.05,"strategy_names":["Cooperate","Defect"]}}"#;
    const RPS_NEUTRAL: &str = r#"{"metadata":{"schema_version":"1.0","title":"Neutral RPS Cycle","domain":"game_theory","timestamp":"2026-11-21T00:00:00Z"},"config":{"payoff_matrix":[[0.0,-1.0,1.0],[1.0,0.0,-1.0],[-1.0,1.0,0.0]],"initial_population":[0.5,0.3,0.2],"time_horizon":40.0,"dt":0.05,"strategy_names":["Rock","Paper","Scissors"]}}"#;
    const RPS_INWARD: &str = r#"{"metadata":{"schema_version":"1.0","title":"Damped Spiral RPS","domain":"game_theory","timestamp":"2026-11-21T00:00:00Z"},"config":{"payoff_matrix":[[0.0,-0.7,1.0],[1.0,0.0,-0.7],[-0.7,1.0,0.0]],"initial_population":[0.55,0.25,0.2],"time_horizon":40.0,"dt":0.05,"strategy_names":["Rock","Paper","Scissors"]}}"#;
    const RPS_OUTWARD: &str = r#"{"metadata":{"schema_version":"1.0","title":"Heteroclinic Spiral RPS","domain":"game_theory","timestamp":"2026-11-21T00:00:00Z"},"config":{"payoff_matrix":[[0.0,-1.3,1.0],[1.0,0.0,-1.3],[-1.3,1.0,0.0]],"initial_population":[0.4,0.32,0.28],"time_horizon":45.0,"dt":0.05,"strategy_names":["Rock","Paper","Scissors"]}}"#;

    const DILEMMA_STEPS: &[StoryStep] = &[
        StoryStep {
            title: "Prisoner's Dilemma Fitness Collapse",
            narrative: "Starting with 90% Cooperators gives high mean fitness xᵀAx = 2.89, yet individual selection favors Defectors until xᵀAx plunges to 1.00.",
            preset_generator: || PD_COOP,
            callouts: &[
                pin("pd_start", [0.3, 2.89], [36.0, -18.0], "Initial xᵀAx = 2.89"),
                pin("pd_end", [7.5, 1.0], [-24.0, -26.0], "Defection lowers xᵀAx to 1.00"),
            ],
            focus_observables: &["initial_mean_fitness", "final_mean_fitness", "fitness_change"],
        },
        StoryStep {
            title: "Stag Hunt Trust Breakdown",
            narrative: "In Stag Hunt, when initial Stag trust (55%) sits below the unstable 2/3 invasion threshold, risk-dominant Hare wins (xᵀAx = 2.0).",
            preset_generator: || STAG_LOW,
            callouts: &[pin("stag_low", [6.0, 2.0], [10.0, -24.0], "Below x* = 2/3: Hare basin (xᵀAx = 2.0)")],
            focus_observables: &["x0_initial", "x0_final", "final_mean_fitness"],
        },
        StoryStep {
            title: "Stag Hunt Cooperative Escape",
            narrative: "Crossing x₀ = 0.75 > 2/3 flips the replicator vector field into the payoff-dominant Stag basin, doubling mean fitness to 4.0.",
            preset_generator: || STAG_HIGH,
            callouts: &[pin("stag_high", [6.0, 4.0], [10.0, -24.0], "Above x* = 2/3: Stag optimum (xᵀAx = 4.0)")],
            focus_observables: &["x0_initial", "x0_final", "final_mean_fitness"],
        },
    ];

    const SPIRAL_RPS_STEPS: &[StoryStep] = &[
        StoryStep {
            title: "Zero-Sum Neutral Cycle",
            narrative: "Symmetric zero-sum Rock-Paper-Scissors conserves a Hamiltonian invariant, locking strategies into closed periodic orbits with xᵀAx = 0.",
            preset_generator: || RPS_NEUTRAL,
            callouts: &[pin("rps_step", [20.0, 0.33], [12.0, -24.0], "Closed neutral oscillations around 1/3")],
            focus_observables: &["final_mean_fitness", "oscillation_span"],
        },
        StoryStep {
            title: "Positive-Sum Inward Spiral",
            narrative: "Softening loss penalties to -0.7 makes coexistence (1/3, 1/3, 1/3) a stable spiral attractor with positive mean fitness (+0.10).",
            preset_generator: || RPS_INWARD,
            callouts: &[pin("rps_step", [30.0, 0.33], [12.0, -24.0], "Damped spiral converges to coexistence")],
            focus_observables: &["final_mean_fitness", "oscillation_span"],
        },
        StoryStep {
            title: "Negative-Sum Heteroclinic Spiral",
            narrative: "Harsher loss penalties (-1.3) destabilize coexistence, flinging the population outward toward boundary dominance eras.",
            preset_generator: || RPS_OUTWARD,
            callouts: &[pin("rps_step", [35.0, 0.90], [-20.0, -24.0], "Expanding heteroclinic boundary waves")],
            focus_observables: &["final_mean_fitness", "oscillation_span"],
        },
    ];

    inventory::submit! {
        PresetStoryMetadata {
            id: "prisoners_dilemma_tragedy",
            title: "Social Dilemma Fitness Paradox",
            description: "Watch natural selection lower population fitness xᵀAx in Prisoner's Dilemma and cross the Stag Hunt tipping point.",
            category: "Guided Story",
            icon: "🤝",
            domain: "game_theory",
            tool_name: "ReplicatorDynamicsTool",
            steps: DILEMMA_STEPS,
        }
    }

    inventory::submit! {
        PresetStoryMetadata {
            id: "spiral_rps_tour",
            title: "Rock-Paper-Scissors Spiral Regimes",
            description: "Compare neutral Hamiltonian cycles, damped coexistence spirals, and outward heteroclinic waves.",
            category: "Guided Story",
            icon: "🌀",
            domain: "game_theory",
            tool_name: "ReplicatorDynamicsTool",
            steps: SPIRAL_RPS_STEPS,
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "prisoners_dilemma_fitness_drop",
            title: "Trigger Fitness Decline",
            description: "Construct a Prisoner's Dilemma payoff matrix where Defectors win yet population mean fitness xᵀAx drops by over 1.0.",
            category: "Challenge",
            icon: "🎯",
            domain: "game_theory",
            tool_name: "ReplicatorDynamicsTool",
            initial_preset_generator: || PD_INIT,
            goal_summary: "Click 'Prisoner's Dilemma' or edit payoffs (and click 'Run Simulation') so Defectors fixate (x1_final > 0.95) and fitness_change < -1.0.",
            predicate_expr: "x1_final > 0.95 && fitness_change < -1.0",
            hint: "Set Defect-vs-Cooperate > Cooperate-vs-Cooperate (5 > 3) and Defect-vs-Defect > Cooperate-vs-Defect (1 > 0), or click 'Prisoner's Dilemma'.",
            win_message: "Challenge solved: Frequency-dependent selection drove Defectors to fixation while slashing mean population fitness!",
            callouts: &[pin("pd_goal", [5.0, 1.5], [12.0, -22.0], "Drive Mean Fitness (xᵀAx) down while Defect -> 1.0")],
            focus_observables: &["initial_mean_fitness", "final_mean_fitness", "fitness_change", "x1_final"],
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "stag_hunt_tipping_point",
            title: "Escape the Hare Basin",
            description: "Cross the unstable Stag Hunt invasion threshold to reach full cooperative Stag coordination.",
            category: "Challenge",
            icon: "🦌",
            domain: "game_theory",
            tool_name: "ReplicatorDynamicsTool",
            initial_preset_generator: || STAG_LOW,
            goal_summary: "Raise initial Stag share above the 2/3 threshold and click 'Run Simulation' so x0_final > 0.95 and final_mean_fitness > 3.8.",
            predicate_expr: "x0_final > 0.95 && final_mean_fitness > 3.8",
            hint: "Raise Stag's initial slider above 0.70 (with Hare below 0.30) and click '▶ Run Simulation'.",
            win_message: "Challenge solved: Stag trust cleared the 2/3 separatrix and converged to the payoff-dominant equilibrium!",
            callouts: &[pin("stag_threshold", [0.2, 0.67], [36.0, -18.0], "Unstable Stag tipping threshold x* = 2/3")],
            focus_observables: &["x0_initial", "x0_final", "final_mean_fitness"],
        }
    }
}

// [cite:paradox_lab]
