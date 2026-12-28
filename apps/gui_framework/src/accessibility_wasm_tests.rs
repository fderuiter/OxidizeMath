use super::*;
use wasm_bindgen_test::wasm_bindgen_test;

fn slot_pair_texts(doc: &web_sys::Document, prefix: &str) -> (String, String) {
    let slot0 = doc
        .get_element_by_id(&format!("{prefix}-slot-0"))
        .and_then(|el| el.text_content())
        .unwrap_or_default();
    let slot1 = doc
        .get_element_by_id(&format!("{prefix}-slot-1"))
        .and_then(|el| el.text_content())
        .unwrap_or_default();
    (slot0, slot1)
}

#[wasm_bindgen_test]
fn wasm_accessibility_bridge_creates_and_alternates_dom_live_regions() {
    let doc = web_sys::window()
        .and_then(|w| w.document())
        .expect("browser document should exist");

    if let Some(existing) = doc.get_element_by_id("aria-live-polite") {
        existing.remove();
    }
    if let Some(existing) = doc.get_element_by_id("aria-live-assertive") {
        existing.remove();
    }

    init_accessibility_bridge();

    let polite = doc
        .get_element_by_id("aria-live-polite")
        .expect("polite live container should be mounted");
    assert_eq!(polite.get_attribute("role").as_deref(), Some("status"));
    assert_eq!(polite.get_attribute("aria-live").as_deref(), Some("polite"));

    let assertive = doc
        .get_element_by_id("aria-live-assertive")
        .expect("assertive live container should be mounted");
    assert_eq!(assertive.get_attribute("role").as_deref(), Some("alert"));
    assert_eq!(
        assertive.get_attribute("aria-live").as_deref(),
        Some("assertive")
    );

    announce_status("Polite announcement A");
    let first_polite = slot_pair_texts(&doc, "aria-live-polite");
    assert!(
        first_polite == ("Polite announcement A".to_string(), String::new())
            || first_polite == (String::new(), "Polite announcement A".to_string())
    );

    announce_status("Polite announcement B");
    let second_polite = slot_pair_texts(&doc, "aria-live-polite");
    if first_polite.0.is_empty() {
        assert_eq!(
            second_polite,
            ("Polite announcement B".to_string(), String::new())
        );
    } else {
        assert_eq!(
            second_polite,
            (String::new(), "Polite announcement B".to_string())
        );
    }

    announce_status_with_priority("Critical startup error", "assertive");
    let assertive_slots = slot_pair_texts(&doc, "aria-live-assertive");
    assert!(
        assertive_slots == ("Critical startup error".to_string(), String::new())
            || assertive_slots == (String::new(), "Critical startup error".to_string())
    );
}

#[wasm_bindgen_test]
fn wasm_dom_overlay_mirrors_accesskit_controls_and_queues_actions() {
    use wasm_bindgen::JsCast;

    let doc = web_sys::window()
        .and_then(|w| w.document())
        .expect("browser document should exist");
    if let Some(prev) = doc.get_element_by_id(dom_overlay::DOM_ID_ACCESSKIT_OVERLAY) {
        prev.remove();
    }

    let ctx = eframe::egui::Context::default();
    dom_overlay::install_accesskit_dom_overlay(&ctx);
    let mut clicked = false;

    let input = eframe::egui::RawInput {
        screen_rect: Some(eframe::egui::Rect::from_min_size(
            eframe::egui::Pos2::ZERO,
            eframe::egui::vec2(800.0, 600.0),
        )),
        focused: true,
        ..Default::default()
    };

    let _ = crate::headless::run(&ctx, input.clone(), |ctx| {
        ctx.root_ui(|root_ui| {
            eframe::egui::CentralPanel::default().show(root_ui, |ui| {
                if ui.button("Run Simulation").clicked() {
                    clicked = true;
                }
            })
        });
    });

    let overlay = doc
        .get_element_by_id(dom_overlay::DOM_ID_ACCESSKIT_OVERLAY)
        .expect("AccessKit DOM overlay should be mounted");
    let mirrored_btn = overlay
        .query_selector("button[aria-label='Run Simulation']")
        .ok()
        .flatten()
        .expect("Mirrored Run Simulation button should exist")
        .dyn_into::<web_sys::HtmlElement>()
        .expect("Mirrored node should be HtmlElement");
    mirrored_btn.click();

    let _ = crate::headless::run(&ctx, input, |ctx| {
        ctx.root_ui(|root_ui| {
            eframe::egui::CentralPanel::default().show(root_ui, |ui| {
                if ui.button("Run Simulation").clicked() {
                    clicked = true;
                }
            })
        });
    });
    assert!(
        clicked,
        "Clicking mirrored DOM button must activate egui button on next frame"
    );
    overlay.remove();
}
