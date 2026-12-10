#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::accessibility::labeled_controls::{labeled_bounded_drag_value, labeled_drag_value};
use crate::app::theme::ThemeMode;
use crate::app::SemanticPalette;
use crate::framework::InteractiveTool;
use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};
use oxidizemath::cs::streaming::{
    BloomFilter, CountMinSketch, HyperLogLog, KllSketch, TDigest, XorFilter,
};
use oxidizemath::cs::CsScratch;

const SCRATCH_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum SketchMode {
    HyperLogLog,
    CountMin,
    BloomXor,
    Quantiles,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamingState {
    mode: SketchMode,
    stream_size: usize,
    hll_precision: u8,
    cms_width: usize,
    bloom_fpr: f64,
    quantile_k: usize,
}

/// Interactive streaming sketch workbench (`oxidizemath::cs::streaming`).
pub struct StreamingSketchesTool {
    mode: SketchMode,
    stream_size: usize,
    hll_precision: u8,
    cms_width: usize,
    bloom_fpr: f64,
    quantile_k: usize,
    scratch: CsScratch,
}

impl Default for StreamingSketchesTool {
    fn default() -> Self {
        Self {
            mode: SketchMode::HyperLogLog,
            stream_size: 400,
            hll_precision: 10,
            cms_width: 64,
            bloom_fpr: 0.02,
            quantile_k: 64,
            scratch: CsScratch::with_capacity(SCRATCH_BYTES),
        }
    }
}

struct SketchOutput {
    headline: String,
    primary_label: &'static str,
    secondary_label: &'static str,
    primary: Vec<[f64; 2]>,
    secondary: Vec<[f64; 2]>,
}

impl StreamingSketchesTool {
    fn evaluate(&mut self) -> SketchOutput {
        self.scratch.reset();
        let n = self.stream_size.clamp(32, 2000);
        match self.mode {
            SketchMode::HyperLogLog => self.eval_hll(n),
            SketchMode::CountMin => self.eval_cms(n),
            SketchMode::BloomXor => self.eval_filters(n),
            SketchMode::Quantiles => self.eval_quantiles(n),
        }
    }

    fn eval_hll(&self, n: usize) -> SketchOutput {
        let p = self.hll_precision.clamp(4, 14);
        let Ok(mut hll) = HyperLogLog::new(p) else {
            return SketchOutput {
                headline: "Invalid HLL precision".into(),
                primary_label: "True",
                secondary_label: "HLL",
                primary: Vec::new(),
                secondary: Vec::new(),
            };
        };
        let mut exact = Vec::new();
        let mut est = Vec::new();
        let step = (n / 20).max(1);
        for i in 1..=n {
            hll.insert_u64(i as u64);
            if i % step == 0 || i == n {
                exact.push([i as f64, i as f64]);
                est.push([i as f64, hll.estimate()]);
            }
        }
        let final_est = hll.estimate();
        let rel_err = ((final_est - n as f64).abs() / n as f64) * 100.0;
        SketchOutput {
            headline: format!(
                "HyperLogLog(p={p}, m={}): true={n}, est={final_est:.1} ({rel_err:.2}% err)",
                hll.num_registers()
            ),
            primary_label: "Exact Cardinality",
            secondary_label: "HLL Estimate",
            primary: exact,
            secondary: est,
        }
    }

    fn eval_cms(&self, n: usize) -> SketchOutput {
        let w = self.cms_width.clamp(16, 512);
        let Ok(mut cms) = CountMinSketch::new(w, 4) else {
            return SketchOutput {
                headline: "Invalid CMS dimensions".into(),
                primary_label: "Exact",
                secondary_label: "CMS",
                primary: Vec::new(),
                secondary: Vec::new(),
            };
        };
        let mut exact_counts = [0_u64; 16];
        for i in 0..n {
            let key = (i * i) % 16;
            cms.update_u64(key as u64, 1);
            exact_counts[key] += 1;
        }
        let exact: Vec<[f64; 2]> = exact_counts
            .iter()
            .enumerate()
            .map(|(k, &c)| [k as f64, c as f64])
            .collect();
        let est: Vec<[f64; 2]> = (0..16)
            .map(|k| [k as f64, cms.estimate_u64(k as u64) as f64])
            .collect();
        SketchOutput {
            headline: format!("Count-Min Sketch (w={w}, d=4) over {n} heavy-hitter events"),
            primary_label: "Exact Frequency",
            secondary_label: "CMS Upper Bound",
            primary: exact,
            secondary: est,
        }
    }

    fn eval_filters(&self, n: usize) -> SketchOutput {
        let fpr = self.bloom_fpr.clamp(0.001, 0.25);
        let keys: Vec<u64> = (0..n as u64).collect();
        let bloom_fp = BloomFilter::with_fpr(n, fpr).map_or(0, |mut bf| {
            for &k in &keys {
                bf.insert_u64(k);
            }
            (n as u64..(n as u64 + 200))
                .filter(|&k| bf.contains_u64(k))
                .count()
        });
        let xor_fp = XorFilter::build_from_keys(&keys).map_or(0, |xf| {
            (n as u64..(n as u64 + 200))
                .filter(|&k| xf.contains_u64(k))
                .count()
        });
        let primary = vec![[0.0, bloom_fp as f64 / 200.0], [1.0, fpr]];
        let secondary = vec![[0.0, xor_fp as f64 / 200.0], [1.0, 1.0 / 256.0]];
        SketchOutput {
            headline: format!(
                "Bloom FP={bloom_fp}/200 ({:.2}%) vs Static XorFilter FP={xor_fp}/200 ({:.2}%)",
                bloom_fp as f64 * 0.5,
                xor_fp as f64 * 0.5
            ),
            primary_label: "Bloom Empirical vs Target FPR",
            secondary_label: "XorFilter Empirical vs 1/256",
            primary,
            secondary,
        }
    }

    fn eval_quantiles(&self, n: usize) -> SketchOutput {
        let k = self.quantile_k.clamp(16, 256);
        let Ok(mut td) = TDigest::new(k as f64) else {
            return SketchOutput {
                headline: "Invalid TDigest compression".into(),
                primary_label: "TDigest",
                secondary_label: "KLL",
                primary: Vec::new(),
                secondary: Vec::new(),
            };
        };
        let Ok(mut kll) = KllSketch::new(k) else {
            return SketchOutput {
                headline: "Invalid KLL k".into(),
                primary_label: "TDigest",
                secondary_label: "KLL",
                primary: Vec::new(),
                secondary: Vec::new(),
            };
        };
        for i in 0..n {
            let v = (i as f64) / (n as f64);
            let _ = td.add(v, 1.0);
            let _ = kll.update(v);
        }
        let mut scratch_buf = vec![(0.0_f64, 0_u64); n + 16];
        let mut td_pts = Vec::new();
        let mut kll_pts = Vec::new();
        for step in 1..20 {
            let q = step as f64 / 20.0;
            if let Ok(v) = td.quantile(q) {
                td_pts.push([q, v]);
            }
            if let Ok(v) = kll.quantile_into(q, &mut scratch_buf) {
                kll_pts.push([q, v]);
            }
        }
        SketchOutput {
            headline: format!("Quantile Summaries (TDigest + KLL k={k}) over {n} samples"),
            primary_label: "t-digest Q(q)",
            secondary_label: "KLL Sketch Q(q)",
            primary: td_pts,
            secondary: kll_pts,
        }
    }

    fn draw_controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Sketch:");
            for (mode, label) in [
                (SketchMode::HyperLogLog, "HyperLogLog"),
                (SketchMode::CountMin, "Count-Min"),
                (SketchMode::BloomXor, "Bloom & XorFilter"),
                (SketchMode::Quantiles, "t-digest & KLL"),
            ] {
                if ui.selectable_label(self.mode == mode, label).clicked() {
                    self.mode = mode;
                }
            }
        });
        ui.add_space(4.0_f32);
        ui.horizontal_wrapped(|ui| {
            labeled_drag_value(
                ui,
                "Stream N:",
                egui::DragValue::new(&mut self.stream_size).range(32..=2000),
            );
            match self.mode {
                SketchMode::HyperLogLog => {
                    labeled_drag_value(
                        ui,
                        "Precision p:",
                        egui::DragValue::new(&mut self.hll_precision).range(4..=14),
                    );
                }
                SketchMode::CountMin => {
                    labeled_drag_value(
                        ui,
                        "Width w:",
                        egui::DragValue::new(&mut self.cms_width).range(16..=512),
                    );
                }
                SketchMode::BloomXor => {
                    labeled_bounded_drag_value(
                        ui,
                        "Target FPR:",
                        &mut self.bloom_fpr,
                        0.001..=0.25,
                        0.002,
                    );
                }
                SketchMode::Quantiles => {
                    labeled_drag_value(
                        ui,
                        "k / Compression:",
                        egui::DragValue::new(&mut self.quantile_k).range(16..=256),
                    );
                }
            }
        });
    }
}

impl InteractiveTool for StreamingSketchesTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Streaming Sketches"
    }

    fn domain(&self) -> &'static str {
        "cs"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let palette = SemanticPalette::for_theme(ThemeMode::from_visuals(parent_ui.visuals()));
        egui::TopBottomPanel::top("cs_streaming_controls").show_inside(parent_ui, |ui| {
            self.draw_controls(ui);
        });
        let out = self.evaluate();
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            ui.colored_label(palette.info, egui::RichText::new(&out.headline).strong());
            Plot::new("cs_streaming_plot")
                .legend(Legend::default())
                .show(ui, |plot_ui| {
                    plot_ui.line(
                        Line::new(out.primary_label, PlotPoints::new(out.primary))
                            .width(2.0_f32)
                            .color(palette.series[0]),
                    );
                    plot_ui.line(
                        Line::new(out.secondary_label, PlotPoints::new(out.secondary))
                            .width(2.0_f32)
                            .color(palette.series[2]),
                    );
                });
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for StreamingSketchesTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for StreamingSketchesTool {
    fn has_finite_parameters(&self) -> bool {
        self.bloom_fpr.is_finite()
            && (0.001..=0.25).contains(&self.bloom_fpr)
            && (32..=2000).contains(&self.stream_size)
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.mode,
            self.stream_size,
            self.hll_precision,
            self.cms_width,
            self.bloom_fpr,
            self.quantile_k,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&StreamingState {
            mode: self.mode,
            stream_size: self.stream_size,
            hll_precision: self.hll_precision,
            cms_width: self.cms_width,
            bloom_fpr: self.bloom_fpr,
            quantile_k: self.quantile_k,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let parsed: StreamingState =
            serde_json::from_str(state).map_err(|e| format!("Invalid streaming state: {e}"))?;
        if !parsed.bloom_fpr.is_finite()
            || !(0.001..=0.25).contains(&parsed.bloom_fpr)
            || !(32..=2000).contains(&parsed.stream_size)
        {
            return Err("Streaming sketch parameters out of valid range".into());
        }
        self.mode = parsed.mode;
        self.stream_size = parsed.stream_size;
        self.hll_precision = parsed.hll_precision.clamp(4, 14);
        self.cms_width = parsed.cms_width.clamp(16, 512);
        self.bloom_fpr = parsed.bloom_fpr;
        self.quantile_k = parsed.quantile_k.clamp(16, 256);
        Ok(())
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for StreamingSketchesTool {
    fn theory_description(&self) -> String {
        "Sublinear streaming algorithms: HyperLogLog cardinality, Count-Min heavy hitters, Bloom & XorFilter membership, and t-digest / KLL quantiles.".into()
    }

    fn phonetic_description(&self) -> String {
        "Sublinear streaming data structures and quantile sketches".into()
    }

    fn theory_citation(&self) -> String {
        "Flajolet et al. (2007); Cormode & Muthukrishnan (2005); Karnin et al. (2016)".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const STREAMING_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Streaming Quantiles (t-digest & KLL)",
    "domain": "cs",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "mode": "Quantiles",
    "stream_size": 800,
    "hll_precision": 10,
    "cms_width": 128,
    "bloom_fpr": 0.01,
    "quantile_k": 96
  }
}"#;

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "StreamingSketchesTool",
        display_name: "Streaming Sketches",
        domain: "cs",
        tags: &["hyperloglog", "count-min", "bloom", "xor-filter", "tdigest", "kll", "streaming"],
        legacy_aliases: &[],
        module_tokens: &["cs"],
        paper_tokens: &[],
        default_priority: 5,
        build: || Box::new(StreamingSketchesTool::default()),
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "cs_streaming_quantiles",
        title: "Streaming Quantiles (t-digest & KLL)",
        description: "Compare t-digest and KLL sketch quantile estimates over a deterministic stream.",
        category: "Algorithms & Data Structures",
        icon: "📊",
        domain: "cs",
        tool_name: Some("StreamingSketchesTool"),
        preset_generator: || STREAMING_PRESET_JSON,
    }
}

// [cite:cs]
