#![cfg_attr(any(), verified(opt_out = "tests"))]

//! Domain-agnostic mock [`InteractiveTool`] fixture tests proving `gui_framework`
//! compiles and passes with zero `crates/03_domains/*` crates enabled (Requirement 7).

use crate::csv_reader::BoundedDelimitedReader;
use crate::framework::{
    InteractiveTool, SimulationFramework, ToolCapabilities, ToolCapabilitiesMut, ToolExporter,
    ToolPersistence, ToolStepping,
};
use crate::web_io::FileDialogChannel;
use eframe::egui;
use oxidizemath::scientific_metadata::theory::TheoryDescribable;
use std::collections::HashMap;

struct MockTheory;

impl TheoryDescribable for MockTheory {
    fn theory_description(&self) -> String {
        "Domain-free fixture for gui_framework unit tests.".to_string()
    }

    fn phonetic_description(&self) -> String {
        "Mock tool theory fixture.".to_string()
    }

    fn theory_citation(&self) -> String {
        "Mock Fixture (2026)".to_string()
    }

    fn available_descriptions(&self) -> HashMap<String, String> {
        crate::theory_descriptions! {
            "gain" => "Mock scalar gain parameter.",
        }
    }
}

struct MockPhysicsFreeTool {
    name: &'static str,
    step_count: usize,
    gain: f64,
    theory: MockTheory,
}

impl MockPhysicsFreeTool {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            step_count: 0,
            gain: 1.5,
            theory: MockTheory,
        }
    }
}

impl InteractiveTool for MockPhysicsFreeTool {
    fn name(&self) -> &'static str {
        self.name
    }

    fn domain(&self) -> &'static str {
        "mock_domain"
    }

    fn theory(&self) -> &dyn TheoryDescribable {
        &self.theory
    }

    fn show_ui(&mut self, ui: &mut egui::Ui) {
        ui.label(format!("gain={:.2}", self.gain));
    }

    fn capabilities(&self) -> ToolCapabilities<'_> {
        ToolCapabilities {
            persistence: Some(self),
            exporter: Some(self),
            stepping: Some(self),
            ..ToolCapabilities::default()
        }
    }

    fn capabilities_mut(&mut self) -> Option<&mut dyn ToolCapabilitiesMut> {
        Some(self)
    }
}

impl ToolCapabilitiesMut for MockPhysicsFreeTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn ToolPersistence> {
        Some(self)
    }

    fn exporter_mut(&mut self) -> Option<&mut dyn ToolExporter> {
        Some(self)
    }

    fn stepping_mut(&mut self) -> Option<&mut dyn ToolStepping> {
        Some(self)
    }
}

impl ToolPersistence for MockPhysicsFreeTool {
    fn save_state(&self) -> Option<String> {
        Some(format!(
            "{{\"gain\":{},\"steps\":{}}}",
            self.gain, self.step_count
        ))
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let val: serde_json::Value =
            serde_json::from_str(state).map_err(|e| format!("invalid json: {e}"))?;
        if let Some(g) = val.get("gain").and_then(serde_json::Value::as_f64) {
            self.gain = g;
        }
        if let Some(s) = val.get("steps").and_then(serde_json::Value::as_u64) {
            self.step_count = usize::try_from(s).unwrap_or(0);
        }
        Ok(())
    }
}

impl ToolStepping for MockPhysicsFreeTool {
    fn step_simulation(&mut self) {
        self.step_count += 1;
    }
}

impl ToolExporter for MockPhysicsFreeTool {}

#[test]
fn test_mock_tool_framework_capabilities_and_persistence_zero_domains() {
    let mut fw = SimulationFramework::new("mock_domain");
    fw.active_tool = Some(Box::new(MockPhysicsFreeTool::new("Mock Alpha")));

    let active = fw.active_tool.as_mut().expect("active mock tool");
    assert_eq!(active.name(), "Mock Alpha");
    assert!(active.capabilities().exporter.is_some());
    assert!(active.capabilities().persistence.is_some());
    assert!(active.capabilities().stepping.is_some());

    if let Some(caps) = active.capabilities_mut() {
        if let Some(step) = caps.stepping_mut() {
            step.step_simulation();
            step.step_simulation();
        }
    }

    let saved = active
        .capabilities()
        .persistence
        .and_then(ToolPersistence::save_state)
        .expect("saved mock state");
    assert!(saved.contains("\"steps\":2"), "unexpected state: {saved}");

    let mut restored = MockPhysicsFreeTool::new("Mock Alpha");
    restored.load_state(&saved);
    assert_eq!(restored.step_count, 2);
    assert!((restored.gain - 1.5).abs() < 1e-12);
}

#[test]
fn test_file_dialog_channel_and_csv_reader_zero_domains() {
    let mut ch: FileDialogChannel<String> = FileDialogChannel::default();
    assert!(!ch.is_pending());
    let tx = ch.start();
    assert!(ch.is_pending());
    assert_eq!(ch.poll(), None);
    tx.send("hello".to_string()).expect("send payload");
    assert_eq!(ch.poll(), Some("hello".to_string()));
    assert!(!ch.is_pending());

    let rows = BoundedDelimitedReader::new()
        .parse_rows("x,y\n1.0,2.5\n3.0,4.5\n")
        .expect("valid csv");
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].fields, vec!["x", "y"]);
    assert_eq!(rows[1].fields, vec!["1.0", "2.5"]);
}

#[test]
fn test_theory_and_atlas_macros_zero_domains() {
    let desc = crate::theory_descriptions! {
        "Mock Alpha" => "Alpha theory summary",
        "Mock Beta" => "Beta theory summary",
    };
    assert_eq!(
        desc.get("Mock Alpha").map(String::as_str),
        Some("Alpha theory summary")
    );
    assert_eq!(desc.get("Unknown"), None);

    #[derive(Clone, Copy)]
    #[repr(u8)]
    enum MockRegime {
        Stable = 0,
        Chaotic = 1,
    }
    impl MockRegime {
        const fn label(self) -> &'static str {
            match self {
                Self::Stable => "Stable",
                Self::Chaotic => "Chaotic",
            }
        }
    }

    let legend = crate::atlas_legend!(false; [MockRegime::Stable, MockRegime::Chaotic]);
    assert_eq!(legend.len(), 2);
    assert_eq!(legend[0].0, "Stable");
}
