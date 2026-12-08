use crate::framework::story_hud::ChallengeHudMode;
use crate::framework::SimulationFramework;
use crate::starter_gallery::{ChallengeMetadata, PresetStoryMetadata};

#[test]
fn test_framework_persistence_round_trips_challenge_hud_and_atlas_host() {
    let story = inventory::iter::<PresetStoryMetadata>
        .into_iter()
        .find(|s| !s.steps.is_empty());
    let challenge = inventory::iter::<ChallengeMetadata>.into_iter().next();

    let domain = story
        .map(|s| s.domain)
        .or_else(|| challenge.map(|c| c.domain))
        .unwrap_or("ODE Solvers");

    let mut framework = SimulationFramework::new(domain);
    if let Some(ch) = challenge {
        framework.challenge.active_challenge = Some(ch);
        framework.challenge.challenge_was_passed = true;
    }
    if let Some(st) = story {
        framework.challenge.challenge_hud.mode = ChallengeHudMode::Story {
            story: st,
            step_index: st.steps.len().saturating_sub(1),
            step_state: None,
        };
    }
    framework.challenge.challenge_hud.sandbox.is_open = true;
    framework.challenge.challenge_hud.sandbox.formula = "x^2 + 2*x + 1".to_string();
    framework.session.atlas_host.set_visible(true);

    let saved = framework
        .save_state()
        .expect("SimulationFramework::save_state should serialize JSON");
    let parsed: serde_json::Value = serde_json::from_str(&saved).expect("valid framework JSON");
    if let Some(ch) = challenge {
        assert_eq!(parsed["active_challenge"], ch.id);
        assert_eq!(parsed["challenge_was_passed"], true);
    }
    assert!(parsed["challenge_hud"].is_object());
    assert!(parsed["atlas_host"].is_object());

    let mut restored = SimulationFramework::new(domain);
    restored.load_state(&saved);

    if let Some(st) = story {
        match &restored.challenge.challenge_hud.mode {
            ChallengeHudMode::Story {
                story: restored_story,
                step_index,
                ..
            } => {
                assert_eq!(restored_story.id, st.id);
                assert_eq!(*step_index, st.steps.len().saturating_sub(1));
            }
            other => panic!("expected restored Story HUD mode, got {other:?}"),
        }
    }
    assert!(restored.challenge.challenge_hud.sandbox.is_open);
    assert_eq!(
        restored.challenge.challenge_hud.sandbox.formula,
        "x^2 + 2*x + 1"
    );
    assert!(restored.session.atlas_host.is_visible());
}
