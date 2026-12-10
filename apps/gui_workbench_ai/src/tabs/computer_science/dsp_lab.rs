#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::accessibility::labeled_controls::{labeled_bounded_drag_value, labeled_drag_value};
use crate::app::theme::ThemeMode;
use crate::app::SemanticPalette;
use crate::framework::InteractiveTool;
use eframe::egui;
use egui_plot::{Legend, Line, Plot, PlotPoints};
use oxidizemath::cs::dsp::{
    autocorrelation_into, levinson_durbin_into, BiquadFilter, ButterworthIir, FirFilter,
    MelFilterbank, StftWorkspace,
};
use oxidizemath::cs::CsScratch;
use oxidizemath::engine_spectral::WindowKind;

const SAMPLE_RATE: f64 = 1000.0;
const SIGNAL_LEN: usize = 256;
const SCRATCH_BYTES: usize = 128 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum DspMode {
    StftMel,
    BiquadEq,
    ButterworthIir,
    FirWindow,
    LpcLevinson,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct DspLabState {
    mode: DspMode,
    freq1_hz: f64,
    freq2_hz: f64,
    cutoff_hz: f64,
    q_factor: f64,
    filter_order: usize,
    lpc_order: usize,
}

/// Interactive digital signal processing workbench (`oxidizemath::cs::dsp`).
pub struct DspLabTool {
    mode: DspMode,
    freq1_hz: f64,
    freq2_hz: f64,
    cutoff_hz: f64,
    q_factor: f64,
    filter_order: usize,
    lpc_order: usize,
    scratch: CsScratch,
}

impl Default for DspLabTool {
    fn default() -> Self {
        Self {
            mode: DspMode::ButterworthIir,
            freq1_hz: 40.0,
            freq2_hz: 240.0,
            cutoff_hz: 110.0,
            q_factor: 0.707,
            filter_order: 4,
            lpc_order: 8,
            scratch: CsScratch::with_capacity(SCRATCH_BYTES),
        }
    }
}

struct DspOutput {
    status: String,
    primary_label: &'static str,
    secondary_label: &'static str,
    primary_pts: Vec<[f64; 2]>,
    secondary_pts: Vec<[f64; 2]>,
}

impl DspLabTool {
    fn generate_signal(&self) -> Vec<f64> {
        (0..SIGNAL_LEN)
            .map(|i| {
                let t = i as f64 / SAMPLE_RATE;
                let s1 = (std::f64::consts::TAU * self.freq1_hz * t).sin();
                let s2 = 0.6 * (std::f64::consts::TAU * self.freq2_hz * t).sin();
                s1 + s2
            })
            .collect()
    }

    fn evaluate(&mut self) -> DspOutput {
        self.scratch.reset();
        let signal = self.generate_signal();
        match self.mode {
            DspMode::StftMel => self.eval_stft_mel(&signal),
            DspMode::BiquadEq => self.eval_biquad(&signal),
            DspMode::ButterworthIir => self.eval_butterworth(&signal),
            DspMode::FirWindow => self.eval_fir(&signal),
            DspMode::LpcLevinson => self.eval_lpc(&signal),
        }
    }

    fn eval_stft_mel(&self, signal: &[f64]) -> DspOutput {
        let mut stft = match StftWorkspace::new(64, 32, WindowKind::Hann) {
            Ok(w) => w,
            Err(e) => {
                return DspOutput {
                    status: format!("STFT error: {e}"),
                    primary_label: "Power",
                    secondary_label: "MFCC",
                    primary_pts: Vec::new(),
                    secondary_pts: Vec::new(),
                };
            }
        };
        let bins = stft.num_bins();
        let num_frames = stft.num_frames(signal.len()).unwrap_or(0);
        let mut power = vec![0.0_f64; num_frames * bins];
        let _ = stft.power_spectrogram_into(signal, &mut power);
        let primary_pts: Vec<[f64; 2]> = power
            .iter()
            .take(bins)
            .enumerate()
            .map(|(k, &p)| [k as f64 * SAMPLE_RATE / 64.0, (p + 1e-12).log10() * 10.0])
            .collect();
        let mut mfcc_pts = Vec::new();
        if let Ok(mel) = MelFilterbank::new(SAMPLE_RATE, 64, 12, 10.0, 480.0) {
            let mut log_mel = vec![0.0_f64; 12];
            let mut mfcc = vec![0.0_f64; 12];
            if power.len() >= bins
                && mel
                    .mfcc_into(&power[..bins], &mut log_mel, &mut mfcc)
                    .is_ok()
            {
                mfcc_pts = mfcc
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| [i as f64 * 40.0, c])
                    .collect();
            }
        }
        DspOutput {
            status: format!("STFT ({num_frames} frames, {bins} bins) + 12-band Mel MFCC"),
            primary_label: "Frame 0 Power (dB)",
            secondary_label: "MFCC Cepstrum",
            primary_pts,
            secondary_pts: mfcc_pts,
        }
    }

    fn eval_biquad(&self, signal: &[f64]) -> DspOutput {
        let mut out = vec![0.0_f64; signal.len()];
        let status = match BiquadFilter::lowpass(SAMPLE_RATE, self.cutoff_hz, self.q_factor) {
            Ok(mut f) => {
                let _ = f.process_into(signal, &mut out);
                format!(
                    "Audio EQ Biquad Lowpass (fc={:.1} Hz, Q={:.2})",
                    self.cutoff_hz, self.q_factor
                )
            }
            Err(e) => format!("Biquad error: {e}"),
        };
        DspOutput {
            status,
            primary_label: "Input x[n]",
            secondary_label: "Biquad y[n]",
            primary_pts: signal
                .iter()
                .enumerate()
                .map(|(i, &v)| [i as f64, v])
                .collect(),
            secondary_pts: out
                .iter()
                .enumerate()
                .map(|(i, &v)| [i as f64, v])
                .collect(),
        }
    }

    fn eval_butterworth(&self, signal: &[f64]) -> DspOutput {
        let mut out = vec![0.0_f64; signal.len()];
        let order = self.filter_order.clamp(1, 8);
        let status = match ButterworthIir::lowpass(order, SAMPLE_RATE, self.cutoff_hz) {
            Ok(mut f) => {
                let _ = f.process_into(signal, &mut out);
                format!(
                    "Butterworth Order-{order} IIR Lowpass (fc={:.1} Hz)",
                    self.cutoff_hz
                )
            }
            Err(e) => format!("Butterworth error: {e}"),
        };
        DspOutput {
            status,
            primary_label: "Input x[n]",
            secondary_label: "Butterworth y[n]",
            primary_pts: signal
                .iter()
                .enumerate()
                .map(|(i, &v)| [i as f64, v])
                .collect(),
            secondary_pts: out
                .iter()
                .enumerate()
                .map(|(i, &v)| [i as f64, v])
                .collect(),
        }
    }

    fn eval_fir(&self, signal: &[f64]) -> DspOutput {
        let mut out = vec![0.0_f64; signal.len()];
        let taps = (self.filter_order.clamp(1, 8) * 4) | 1;
        let status = match FirFilter::lowpass_windowed_sinc(
            taps,
            SAMPLE_RATE,
            self.cutoff_hz,
            WindowKind::Hann,
        ) {
            Ok(f) => {
                let _ = f.convolve_into(signal, &mut out);
                format!(
                    "Windowed-Sinc FIR ({taps} taps, Hann, fc={:.1} Hz)",
                    self.cutoff_hz
                )
            }
            Err(e) => format!("FIR error: {e}"),
        };
        DspOutput {
            status,
            primary_label: "Input x[n]",
            secondary_label: "FIR y[n]",
            primary_pts: signal
                .iter()
                .enumerate()
                .map(|(i, &v)| [i as f64, v])
                .collect(),
            secondary_pts: out
                .iter()
                .enumerate()
                .map(|(i, &v)| [i as f64, v])
                .collect(),
        }
    }

    fn eval_lpc(&mut self, signal: &[f64]) -> DspOutput {
        let p = self.lpc_order.clamp(2, 16);
        let mut acf = vec![0.0_f64; p + 1];
        let mut coeffs = vec![0.0_f64; p];
        let mut refl = vec![0.0_f64; p];
        let _ = autocorrelation_into(signal, &mut acf);
        let mut arena = self.scratch.as_arena();
        let status = match arena.alloc_slice::<f64>(p) {
            Ok(work) => match levinson_durbin_into(&acf, &mut coeffs, &mut refl, work) {
                Ok(res) => format!(
                    "Levinson-Durbin LPC(p={p}): prediction error E={:.4}",
                    res.prediction_error
                ),
                Err(e) => format!("LPC error: {e}"),
            },
            Err(e) => format!("Scratch arena error: {e}"),
        };
        DspOutput {
            status,
            primary_label: "AR Coeffs a[k]",
            secondary_label: "Reflection k[i]",
            primary_pts: coeffs
                .iter()
                .enumerate()
                .map(|(i, &v)| [(i + 1) as f64, v])
                .collect(),
            secondary_pts: refl
                .iter()
                .enumerate()
                .map(|(i, &v)| [(i + 1) as f64, v])
                .collect(),
        }
    }

    fn draw_controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Stage:");
            for (mode, label) in [
                (DspMode::StftMel, "STFT & MFCC"),
                (DspMode::BiquadEq, "Biquad EQ"),
                (DspMode::ButterworthIir, "Butterworth IIR"),
                (DspMode::FirWindow, "Windowed FIR"),
                (DspMode::LpcLevinson, "Levinson-Durbin LPC"),
            ] {
                if ui.selectable_label(self.mode == mode, label).clicked() {
                    self.mode = mode;
                }
            }
        });
        ui.add_space(4.0_f32);
        ui.horizontal_wrapped(|ui| {
            labeled_bounded_drag_value(ui, "f1 (Hz):", &mut self.freq1_hz, 5.0..=450.0, 1.0);
            labeled_bounded_drag_value(ui, "f2 (Hz):", &mut self.freq2_hz, 5.0..=450.0, 1.0);
            labeled_bounded_drag_value(ui, "Cutoff (Hz):", &mut self.cutoff_hz, 10.0..=450.0, 1.0);
            if self.mode == DspMode::BiquadEq {
                labeled_bounded_drag_value(ui, "Q:", &mut self.q_factor, 0.2..=10.0, 0.05);
            }
            if matches!(self.mode, DspMode::ButterworthIir | DspMode::FirWindow) {
                labeled_drag_value(
                    ui,
                    "Order:",
                    egui::DragValue::new(&mut self.filter_order).range(1..=8),
                );
            }
            if self.mode == DspMode::LpcLevinson {
                labeled_drag_value(
                    ui,
                    "LPC Order:",
                    egui::DragValue::new(&mut self.lpc_order).range(2..=16),
                );
            }
        });
    }
}

impl InteractiveTool for DspLabTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Digital Signal Processing"
    }

    fn domain(&self) -> &'static str {
        "cs"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let palette = SemanticPalette::for_theme(ThemeMode::from_visuals(parent_ui.visuals()));
        egui::TopBottomPanel::top("cs_dsp_controls").show_inside(parent_ui, |ui| {
            self.draw_controls(ui);
        });
        let output = self.evaluate();
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            ui.colored_label(palette.info, egui::RichText::new(&output.status).strong());
            Plot::new("cs_dsp_plot")
                .legend(Legend::default())
                .show(ui, |plot_ui| {
                    plot_ui.line(
                        Line::new(output.primary_label, PlotPoints::new(output.primary_pts))
                            .width(1.6_f32)
                            .color(palette.series[0]),
                    );
                    plot_ui.line(
                        Line::new(
                            output.secondary_label,
                            PlotPoints::new(output.secondary_pts),
                        )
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

impl crate::framework::ToolCapabilitiesMut for DspLabTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for DspLabTool {
    fn has_finite_parameters(&self) -> bool {
        self.freq1_hz.is_finite()
            && self.freq2_hz.is_finite()
            && self.cutoff_hz.is_finite()
            && self.q_factor.is_finite()
            && (5.0..=450.0).contains(&self.freq1_hz)
            && (5.0..=450.0).contains(&self.freq2_hz)
            && (10.0..=450.0).contains(&self.cutoff_hz)
            && (0.2..=10.0).contains(&self.q_factor)
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.mode,
            self.freq1_hz,
            self.freq2_hz,
            self.cutoff_hz,
            self.q_factor,
            self.filter_order,
            self.lpc_order,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&DspLabState {
            mode: self.mode,
            freq1_hz: self.freq1_hz,
            freq2_hz: self.freq2_hz,
            cutoff_hz: self.cutoff_hz,
            q_factor: self.q_factor,
            filter_order: self.filter_order,
            lpc_order: self.lpc_order,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let parsed: DspLabState =
            serde_json::from_str(state).map_err(|e| format!("Invalid DSP state: {e}"))?;
        if !parsed.freq1_hz.is_finite()
            || !parsed.freq2_hz.is_finite()
            || !parsed.cutoff_hz.is_finite()
            || !parsed.q_factor.is_finite()
            || !(5.0..=450.0).contains(&parsed.freq1_hz)
            || !(5.0..=450.0).contains(&parsed.freq2_hz)
            || !(10.0..=450.0).contains(&parsed.cutoff_hz)
            || !(0.2..=10.0).contains(&parsed.q_factor)
        {
            return Err("DSP parameters out of valid range".into());
        }
        self.mode = parsed.mode;
        self.freq1_hz = parsed.freq1_hz;
        self.freq2_hz = parsed.freq2_hz;
        self.cutoff_hz = parsed.cutoff_hz;
        self.q_factor = parsed.q_factor;
        self.filter_order = parsed.filter_order.clamp(1, 8);
        self.lpc_order = parsed.lpc_order.clamp(2, 16);
        Ok(())
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for DspLabTool {
    fn theory_description(&self) -> String {
        "Arena-backed STFT/MFCC spectral analysis, Audio EQ Cookbook biquads, cascaded Butterworth IIR, windowed-sinc FIR, and Levinson-Durbin LPC.".into()
    }

    fn phonetic_description(&self) -> String {
        "Digital signal processing filters, short time Fourier transform, and linear predictive coding".into()
    }

    fn theory_citation(&self) -> String {
        "Oppenheim & Schafer (2010); Bristow-Johnson Audio EQ Cookbook".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const DSP_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "STFT & Mel-Cepstrum Spectral Analysis",
    "domain": "cs",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "mode": "StftMel",
    "freq1_hz": 60.0,
    "freq2_hz": 280.0,
    "cutoff_hz": 140.0,
    "q_factor": 0.9,
    "filter_order": 4,
    "lpc_order": 10
  }
}"#;

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "DspLabTool",
        display_name: "Digital Signal Processing",
        domain: "cs",
        tags: &["stft", "mfcc", "biquad", "butterworth", "fir", "lpc", "dsp"],
        legacy_aliases: &[],
        module_tokens: &["cs"],
        paper_tokens: &[],
        default_priority: 3,
        build: || Box::new(DspLabTool::default()),
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "cs_dsp_stft_mfcc",
        title: "STFT & Mel-Cepstrum Analysis",
        description: "Inspect Hann-windowed STFT power spectrum and 12-band Mel-frequency cepstral coefficients.",
        category: "Signal Processing",
        icon: "〰️",
        domain: "cs",
        tool_name: Some("DspLabTool"),
        preset_generator: || DSP_PRESET_JSON,
    }
}

// [cite:cs]
