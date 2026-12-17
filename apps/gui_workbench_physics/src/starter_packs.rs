#![cfg(feature = "physics")]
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

mod potential_flow_packs {
    use super::*;

    const CYL_SYM: &str = r#"{"metadata":{"schema_version":"1.0","title":"d'Alembert Symmetric Cylinder","domain":"fluid_dynamics","timestamp":"2026-11-21T00:00:00Z"},"config":{"elements":[{"element_type":"Uniform","strength":10.0,"x":0.0,"y":0.0,"angle":0.0},{"element_type":"Doublet","strength":251.32741228718345,"x":0.0,"y":0.0,"angle":0.0},{"element_type":"Vortex","strength":0.0,"x":0.0,"y":0.0,"angle":0.0}],"grid_size":22,"view_range":8.0}}"#;
    const CYL_SUB: &str = r#"{"metadata":{"schema_version":"1.0","title":"Subcritical Kutta-Joukowski Lift","domain":"fluid_dynamics","timestamp":"2026-11-21T00:00:00Z"},"config":{"elements":[{"element_type":"Uniform","strength":10.0,"x":0.0,"y":0.0,"angle":0.0},{"element_type":"Doublet","strength":251.32741228718345,"x":0.0,"y":0.0,"angle":0.0},{"element_type":"Vortex","strength":-125.66370614359172,"x":0.0,"y":0.0,"angle":0.0}],"grid_size":22,"view_range":8.0}}"#;
    const CYL_SUP: &str = r#"{"metadata":{"schema_version":"1.0","title":"Supercritical Detached Stagnation","domain":"fluid_dynamics","timestamp":"2026-11-21T00:00:00Z"},"config":{"elements":[{"element_type":"Uniform","strength":10.0,"x":0.0,"y":0.0,"angle":0.0},{"element_type":"Doublet","strength":251.32741228718345,"x":0.0,"y":0.0,"angle":0.0},{"element_type":"Vortex","strength":-300.0,"x":0.0,"y":0.0,"angle":0.0}],"grid_size":22,"view_range":8.0}}"#;

    const LIFT_STEPS: &[StoryStep] = &[
        StoryStep {
            title: "d'Alembert's Zero-Drag Cylinder",
            narrative: "Fore-and-aft streamline symmetry around an inviscid cylinder (R = 2) places stagnation points at (±2, 0), yielding zero lift and zero drag.",
            preset_generator: || CYL_SYM,
            callouts: &[
                pin("stag_front", [-2.0, 0.0], [-42.0, -26.0], "Front stagnation (-2, 0)"),
                pin("stag_rear", [2.0, 0.0], [42.0, -26.0], "Rear stagnation (+2, 0): D' = 0"),
            ],
            focus_observables: &["circulation", "kutta_joukowski_lift", "pressure_drag"],
        },
        StoryStep {
            title: "Circulation Breaks Top-Bottom Symmetry",
            narrative: "Adding clockwise circulation (Γ = -40π) accelerates streamlines over the top and shifts stagnation points downward, creating upward lift L' = -ρUΓ.",
            preset_generator: || CYL_SUB,
            callouts: &[pin("lift_peak", [0.0, 2.1], [0.0, -28.0], "Packed upper streamlines -> upward lift")],
            focus_observables: &["circulation", "kutta_joukowski_lift", "pressure_drag"],
        },
        StoryStep {
            title: "Supercritical Spin Detaches Stagnation",
            narrative: "Exceeding |Γ| = 4πRU merges surface stagnation points and detaches a saddle stagnation point into the fluid at (0, -3.69).",
            preset_generator: || CYL_SUP,
            callouts: &[pin("detached_saddle", [0.0, -3.69], [44.0, 22.0], "Detached saddle point (0, -3.69)")],
            focus_observables: &["circulation", "kutta_joukowski_lift", "stagnation_count"],
        },
    ];

    inventory::submit! {
        PresetStoryMetadata {
            id: "dalembert_to_kutta_lift",
            title: "d'Alembert's Paradox & Magnus Lift",
            description: "Tour symmetric zero-drag cylinder streamlines, Kutta-Joukowski circulation lift, and detached stagnation.",
            category: "Guided Story",
            icon: "✈️",
            domain: "fluid_dynamics",
            tool_name: "PotentialFlowTool",
            steps: LIFT_STEPS,
        }
    }

    inventory::submit! {
        GoalChallengeMetadata {
            id: "kutta_joukowski_lift",
            title: "Zero-Drag Circulation Lift",
            description: "Tune vortex circulation around a cylinder to generate upward Kutta-Joukowski lift above 1000 with zero pressure drag.",
            category: "Challenge",
            icon: "🌪️",
            domain: "fluid_dynamics",
            tool_name: "PotentialFlowTool",
            initial_preset_generator: || CYL_SYM,
            goal_summary: "Set negative (clockwise) Vortex circulation Γ so upward kutta_joukowski_lift exceeds 1000 while pressure_drag stays 0.",
            predicate_expr: "kutta_joukowski_lift > 1000.0 && pressure_drag <= 0.001",
            hint: "Drag the Vortex strength slider below -105 (clockwise spin accelerates flow over the top of the cylinder).",
            win_message: "Challenge solved: Kutta-Joukowski circulation lift L' = -ρUΓ > 1000 achieved with zero inviscid pressure drag!",
            callouts: &[pin("cylinder_top", [0.0, 2.0], [0.0, -26.0], "Accelerate upper flow (Γ < -100) for lift")],
            focus_observables: &["freestream_speed", "circulation", "kutta_joukowski_lift", "pressure_drag"],
        }
    }
}
