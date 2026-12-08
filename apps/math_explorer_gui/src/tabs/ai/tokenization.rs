use crate::accessibility::AccessibleHoverText;
use crate::framework::{ExportCapabilities, ExportCell, ExportTable, InteractiveTool};
use eframe::egui;
use math_explorer::ai::transformer::tokenization::{
    CharTokenizer, PseudoEmbedding, Tokenizer, WordTokenizer,
};

/// A simple struct to represent a token and its pseudo-embedding
struct TokenData {
    text: String,
    embedding: Vec<f64>,
}

pub struct TokenizationTool {
    input_text: String,
    d_model: usize,
    tokens: Vec<TokenData>,
    use_subword: bool,
}

impl Default for TokenizationTool {
    fn default() -> Self {
        let initial_text = "Attention is all you need.".to_string();
        let mut tool = Self {
            input_text: initial_text,
            d_model: 8,
            tokens: Vec::new(),
            use_subword: false,
        };
        tool.recalculate_tokens();
        tool
    }
}

impl TokenizationTool {
    fn recalculate_tokens(&mut self) {
        let raw_tokens = if self.use_subword {
            CharTokenizer.tokenize(&self.input_text)
        } else {
            WordTokenizer.tokenize(&self.input_text)
        };

        let embedder = PseudoEmbedding {
            d_model: self.d_model,
        };

        self.tokens = raw_tokens
            .into_iter()
            .map(|text| {
                let embedding = embedder.embed_token(&text);
                TokenData { text, embedding }
            })
            .collect();
    }

    fn strategy_label(&self) -> &'static str {
        if self.use_subword {
            "character"
        } else {
            "word"
        }
    }

    fn build_embedding_table(&self) -> Vec<ExportTable> {
        if self.tokens.is_empty() {
            return Vec::new();
        }
        let mut headers = Vec::with_capacity(3 + self.d_model);
        headers.push("token_index".to_string());
        headers.push("token".to_string());
        headers.push("strategy".to_string());
        for dim in 0..self.d_model {
            headers.push(format!("dim_{dim}"));
        }
        let strategy = self.strategy_label();
        let mut rows = Vec::with_capacity(self.tokens.len());
        for (idx, token) in self.tokens.iter().enumerate() {
            let mut row = Vec::with_capacity(3 + self.d_model);
            row.push(ExportCell::Int(idx as i64));
            row.push(ExportCell::text(&token.text));
            row.push(ExportCell::text(strategy));
            for dim in 0..self.d_model {
                let val = token.embedding.get(dim).copied().unwrap_or(0.0);
                row.push(ExportCell::Float(val));
            }
            rows.push(row);
        }
        vec![ExportTable::new("Token Embeddings", headers, rows)]
    }

    fn render_controls_panel(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        ui.horizontal(|ui| {
            ui.group(|ui| {
                ui.vertical(|ui| {
                    ui.label(egui::RichText::new("Input Text").strong());
                    changed |= ui
                        .add_sized(
                            [400.0, 60.0],
                            egui::TextEdit::multiline(&mut self.input_text)
                                .hint_text("Type a sentence here..."),
                        )
                        .changed();
                });
            });
            ui.group(|ui| {
                ui.vertical(|ui| {
                    ui.label(egui::RichText::new("Parameters").strong());
                    changed |= ui
                        .add(
                            egui::Slider::new(&mut self.d_model, 4..=32)
                                .text("Embedding Dimension (d_model)"),
                        )
                        .changed();
                    ui.horizontal(|ui| {
                        ui.label("Tokenizer Strategy:");
                        changed |= ui
                            .radio_value(&mut self.use_subword, false, "Word/Punctuation")
                            .changed();
                        changed |= ui
                            .radio_value(&mut self.use_subword, true, "Character-level")
                            .changed();
                    });
                });
            });
        });
        if changed {
            self.recalculate_tokens();
        }
    }

    fn render_tokens_panel(&self, ui: &mut egui::Ui) {
        ui.heading(format!("Tokens (Count: {})", self.tokens.len()));
        egui::ScrollArea::vertical()
            .id_salt("tokens_scroll")
            .max_height(100.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
                    for token in &self.tokens {
                        let rect = egui::Frame::NONE
                            .fill(ui.visuals().widgets.inactive.bg_fill)
                            .stroke(ui.visuals().widgets.inactive.bg_stroke)
                            .corner_radius(4.0)
                            .inner_margin(6.0)
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(&token.text)
                                        .monospace()
                                        .color(ui.visuals().strong_text_color()),
                                );
                            });
                        rect.response
                            .accessible_hover_text(format!("Token ID: Hash of '{}'", token.text));
                    }
                });
            });
    }

    fn render_embeddings_matrix(&self, ui: &mut egui::Ui) {
        ui.heading("Embedding Matrix");
        ui.label("Visual representation of the pseudo-embeddings mapped to each token. Red is negative, Green is positive.");
        egui::ScrollArea::both()
            .id_salt("embeddings_scroll")
            .show(ui, |ui| {
                egui::Grid::new("embeddings_grid")
                    .striped(true)
                    .num_columns(self.d_model + 1)
                    .spacing([8.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new("Token").strong());
                        for i in 0..self.d_model {
                            ui.label(egui::RichText::new(format!("Dim {i}")).strong().small());
                        }
                        ui.end_row();
                        let palette = crate::app::SemanticPalette::from_visuals(ui.visuals());
                        for token in &self.tokens {
                            ui.label(egui::RichText::new(&token.text).monospace());
                            for &val in &token.embedding {
                                let color = embedding_cell_color(val, &palette);
                                let text_color = crate::app::contrasting_text_color(color);
                                egui::Frame::NONE
                                    .fill(color)
                                    .corner_radius(2.0)
                                    .inner_margin(4.0)
                                    .show(ui, |ui| {
                                        ui.label(
                                            egui::RichText::new(format!("{val:.2}"))
                                                .color(text_color)
                                                .small(),
                                        );
                                    });
                            }
                            ui.end_row();
                        }
                    });
            });
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenizationState {
    input_text: String,
    d_model: usize,
    use_subword: bool,
}

impl crate::framework::InteractiveTool for TokenizationTool {
    fn theory(&self) -> &dyn crate::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Tokenization & Embeddings"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            ui.heading("Tokenization & Input Embeddings");
            ui.label(
                "Explore how text is broken down into discrete tokens and mapped \
                 to high-dimensional continuous vectors (embeddings) before entering a Transformer.",
            );
            ui.separator();
            self.render_controls_panel(ui);
            ui.add_space(10.0);
            ui.separator();
            self.render_tokens_panel(ui);
            ui.add_space(10.0);
            ui.separator();
            self.render_embeddings_matrix(ui);
        });
    }
}

math_explorer_gui_framework::impl_default_tool_capabilities!(TokenizationTool: input, atlas, challenge, stepping, sonifier);

impl crate::framework::ToolPersistence for TokenizationTool {
    fn domain(&self) -> &'static str {
        "ai"
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&TokenizationState {
            input_text: self.input_text.clone(),
            d_model: self.d_model,
            use_subword: self.use_subword,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        let parsed: TokenizationState =
            serde_json::from_str(state).map_err(|e| format!("Invalid tokenization state: {e}"))?;
        if !(4..=32).contains(&parsed.d_model) {
            return Err("d_model must be between 4 and 32".into());
        }
        self.input_text = parsed.input_text;
        self.d_model = parsed.d_model;
        self.use_subword = parsed.use_subword;
        self.recalculate_tokens();
        Ok(())
    }
}

impl crate::framework::ToolExporter for TokenizationTool {
    fn export_capabilities(&self) -> ExportCapabilities {
        ExportCapabilities::dataset_only()
    }
    fn export_tables(&self) -> Vec<ExportTable> {
        self.build_embedding_table()
    }
}

fn lerp_channel(a: u8, b: u8, t: f64) -> u8 {
    (f64::from(a) + (f64::from(b) - f64::from(a)) * t.clamp(0.0, 1.0)).round() as u8
}

pub(crate) fn embedding_cell_color(
    val: f64,
    palette: &crate::app::SemanticPalette,
) -> egui::Color32 {
    let base = palette.surface_fill;
    let target = if val < 0.0 {
        palette.error
    } else {
        palette.success
    };
    let t = val.abs().clamp(0.0, 1.0);
    egui::Color32::from_rgb(
        lerp_channel(base.r(), target.r(), t),
        lerp_channel(base.g(), target.g(), t),
        lerp_channel(base.b(), target.b(), t),
    )
}

// [cite:algorithmic_information_rust]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "TokenizationTool",
        display_name: "Tokenization & Embeddings",
        domain: "ai",
        tags: &["subword", "bpe", "vocabulary", "embedding", "vector space", "nlp"],
        legacy_aliases: &[],
        module_tokens: &["attention_is_all_you_need_rust"],
        default_priority: 1,
        build: || Box::new(TokenizationTool::default()),
    }
}

impl crate::scientific_metadata::theory::TheoryDescribable for TokenizationTool {
    fn theory_description(&self) -> String {
        let mode = if self.use_subword {
            "Character/subword"
        } else {
            "Word"
        };
        format!(
            "{} tokenization mapping sequence tokens $t_i$ to discrete vocabulary indices and continuous vector representations $E(t_i) \\in \\mathbb{{R}}^{{d_{{\\text{{model}}}}}}$ with dimension $d_{{\\text{{model}}}} = {}$.",
            mode, self.d_model
        )
    }
    fn phonetic_description(&self) -> String {
        "Tokenization and embedding space theory".into()
    }
    fn theory_citation(&self) -> String {
        "Attention Is All You Need (Vaswani et al., 2017)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const STARTER_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Tokenization & Embeddings",
    "domain": "ai",
    "timestamp": "2026-11-16T00:00:00Z"
  },
  "config": {
    "input_text": "Neural attention mechanisms",
    "d_model": 12,
    "use_subword": true
  }
}"#;

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "tokenization_starter",
        title: "Tokenization & Embeddings",
        description: "Word and character-level lexical segmentation mapped to d_model pseudo-embedding vectors.",
        category: "NLP",
        icon: "🔤",
        domain: "ai",
        tool_name: Some("TokenizationTool"),
        preset_generator: || STARTER_PRESET_JSON,
    }
}
