#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::InteractiveTool;
use eframe::egui;
use oxidizemath::cs::coding::{
    crc32_ieee, hamming_secded_decode, hamming_secded_encode, ldpc_decode_min_sum_in_place,
    rans_decode_in_place, rans_encode_in_place, reed_solomon_decode_in_place,
    reed_solomon_encode_in_place,
};
use oxidizemath::cs::CsScratch;

#[path = "coding_lab/ui.rs"]
mod ui;

const MAX_PAYLOAD_LEN: usize = 64;
const SCRATCH_BYTES: usize = 128 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum CodingMode {
    Crc32,
    HammingSecded,
    ReedSolomon,
    LdpcMinSum,
    RansEntropy,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CodingLabState {
    mode: CodingMode,
    payload: String,
    hamming_nibble: u8,
    flip_bit_mask: u8,
    rs_nsym: usize,
    rs_errors: usize,
    ldpc_snr_db: f64,
    ldpc_max_iters: usize,
}

/// Interactive workbench for channel error correction and entropy codecs (`oxidizemath::cs::coding`).
pub struct CodingLabTool {
    pub(super) mode: CodingMode,
    pub(super) payload: String,
    pub(super) hamming_nibble: u8,
    pub(super) flip_bit_mask: u8,
    pub(super) rs_nsym: usize,
    pub(super) rs_errors: usize,
    pub(super) ldpc_snr_db: f64,
    pub(super) ldpc_max_iters: usize,
    scratch: CsScratch,
}

impl Default for CodingLabTool {
    fn default() -> Self {
        Self {
            mode: CodingMode::ReedSolomon,
            payload: "OxidizeMath-CS".into(),
            hamming_nibble: 0x0A,
            flip_bit_mask: 0x10,
            rs_nsym: 6,
            rs_errors: 2,
            ldpc_snr_db: 2.5,
            ldpc_max_iters: 20,
            scratch: CsScratch::with_capacity(SCRATCH_BYTES),
        }
    }
}

pub(super) struct CodingSummary {
    pub(super) headline: String,
    pub(super) ok: bool,
    pub(super) metrics: Vec<(String, String)>,
    pub(super) bars: Vec<(String, f64)>,
}

fn finish_reed_solomon(
    data: &[u8],
    codeword: &mut [u8],
    nsym: usize,
    max_err: usize,
    scratch: &mut CsScratch,
) -> CodingSummary {
    match reed_solomon_decode_in_place(codeword, nsym, scratch) {
        Ok(report) => {
            let recovered = &codeword[..data.len()] == data;
            CodingSummary {
                headline: format!(
                    "RS({}, {}) corrected {} symbol(s)",
                    data.len() + nsym,
                    data.len(),
                    report.errors_corrected
                ),
                ok: recovered,
                metrics: vec![
                    ("Message Symbols k".into(), data.len().to_string()),
                    ("Parity Symbols 2t".into(), nsym.to_string()),
                    ("Injected Errors".into(), max_err.to_string()),
                    (
                        "Corrected Errors".into(),
                        report.errors_corrected.to_string(),
                    ),
                    ("Exact Recovery".into(), recovered.to_string()),
                ],
                bars: vec![
                    ("Data k".into(), data.len() as f64),
                    ("Parity 2t".into(), nsym as f64),
                    ("Capacity t".into(), (nsym / 2) as f64),
                    ("Corrected".into(), report.errors_corrected as f64),
                ],
            }
        }
        Err(e) => CodingSummary {
            headline: format!("RS decode exceeded t={}: {e}", nsym / 2),
            ok: false,
            metrics: vec![
                ("Capacity t".into(), (nsym / 2).to_string()),
                ("Injected Errors".into(), max_err.to_string()),
            ],
            bars: vec![
                ("Capacity t".into(), (nsym / 2) as f64),
                ("Injected".into(), max_err as f64),
            ],
        },
    }
}

impl CodingLabTool {
    fn evaluate(&mut self) -> CodingSummary {
        self.scratch.reset();
        match self.mode {
            CodingMode::Crc32 => self.eval_crc32(),
            CodingMode::HammingSecded => self.eval_hamming(),
            CodingMode::ReedSolomon => self.eval_reed_solomon(),
            CodingMode::LdpcMinSum => self.eval_ldpc(),
            CodingMode::RansEntropy => self.eval_rans(),
        }
    }

    fn eval_crc32(&self) -> CodingSummary {
        let bytes = self.payload.as_bytes();
        let crc = crc32_ieee(bytes);
        let mut flipped = bytes.to_vec();
        if let Some(first) = flipped.first_mut() {
            *first ^= 1;
        }
        let crc_corrupt = crc32_ieee(&flipped);
        let detected = bytes.is_empty() || crc != crc_corrupt;
        let bars = bytes
            .iter()
            .take(16)
            .enumerate()
            .map(|(i, &b)| (format!("b{i}"), f64::from(b)))
            .collect();
        CodingSummary {
            headline: format!("CRC-32 IEEE 802.3: 0x{crc:08X}"),
            ok: detected,
            metrics: vec![
                ("Payload Bytes".into(), bytes.len().to_string()),
                ("Checksum (Hex)".into(), format!("0x{crc:08X}")),
                ("1-Bit Flip Checksum".into(), format!("0x{crc_corrupt:08X}")),
                ("Corruption Detected".into(), detected.to_string()),
            ],
            bars,
        }
    }

    fn eval_hamming(&self) -> CodingSummary {
        let nibble = self.hamming_nibble & 0x0F;
        let Ok(cw) = hamming_secded_encode(nibble) else {
            return CodingSummary {
                headline: "Invalid Hamming(8,4) nibble".into(),
                ok: false,
                metrics: Vec::new(),
                bars: Vec::new(),
            };
        };
        let corrupted = cw ^ self.flip_bit_mask;
        match hamming_secded_decode(corrupted) {
            Ok(dec) => CodingSummary {
                headline: format!(
                    "Hamming(8,4) SECDED: nibble 0x{nibble:X} -> 0x{:X}",
                    dec.data
                ),
                ok: dec.data == nibble,
                metrics: vec![
                    (
                        "Input Nibble".into(),
                        format!("0x{nibble:X} ({nibble:04b})"),
                    ),
                    ("Codeword".into(), format!("0x{cw:02X} ({cw:08b})")),
                    (
                        "Channel Mask".into(),
                        format!("0x{:02X}", self.flip_bit_mask),
                    ),
                    ("Decoded Nibble".into(), format!("0x{:X}", dec.data)),
                    (
                        "Corrected Bit".into(),
                        dec.corrected_bit
                            .map_or_else(|| "None".into(), |b| format!("bit {b}")),
                    ),
                ],
                bars: (0..8)
                    .map(|bit| (format!("bit {bit}"), f64::from((corrupted >> bit) & 1)))
                    .collect(),
            },
            Err(err) => CodingSummary {
                headline: format!("Double-bit error detected: {err}"),
                ok: false,
                metrics: vec![
                    ("Codeword".into(), format!("0x{cw:02X}")),
                    ("Corrupted".into(), format!("0x{corrupted:02X}")),
                ],
                bars: (0..8)
                    .map(|bit| (format!("bit {bit}"), f64::from((corrupted >> bit) & 1)))
                    .collect(),
            },
        }
    }

    fn eval_reed_solomon(&mut self) -> CodingSummary {
        let data = if self.payload.is_empty() {
            b"CS".as_slice()
        } else {
            &self.payload.as_bytes()[..self.payload.len().min(MAX_PAYLOAD_LEN)]
        };
        let nsym = self.rs_nsym.clamp(2, 16);
        let mut codeword = vec![0_u8; data.len() + nsym];
        if let Err(e) = reed_solomon_encode_in_place(data, nsym, &mut codeword, &mut self.scratch) {
            return CodingSummary {
                headline: format!("RS encode error: {e}"),
                ok: false,
                metrics: Vec::new(),
                bars: Vec::new(),
            };
        }
        let max_err = self.rs_errors.min(codeword.len());
        for (i, byte) in codeword.iter_mut().enumerate().take(max_err) {
            *byte ^= 0x5A_u8.wrapping_add(i as u8);
        }
        self.scratch.reset();
        finish_reed_solomon(data, &mut codeword, nsym, max_err, &mut self.scratch)
    }

    fn eval_ldpc(&mut self) -> CodingSummary {
        let row_ptr = [0_usize, 3, 6, 9];
        let col_idx = [0_usize, 1, 2, 1, 3, 4, 2, 4, 5];
        let amp = (self.ldpc_snr_db * 0.8).clamp(0.4, 8.0);
        let llrs = [amp, -0.35 * amp, amp, amp, amp, amp];
        let mut decoded = [0_u8; 6];
        match ldpc_decode_min_sum_in_place(
            &llrs,
            3,
            &row_ptr,
            &col_idx,
            self.ldpc_max_iters.clamp(1, 100),
            &mut decoded,
            &mut self.scratch,
        ) {
            Ok(report) => CodingSummary {
                headline: format!(
                    "LDPC Min-Sum: converged={} in {} iter(s)",
                    report.converged, report.iterations
                ),
                ok: report.converged,
                metrics: vec![
                    ("Code Length n".into(), "6".into()),
                    ("Parity Checks m".into(), "3".into()),
                    ("Iterations".into(), report.iterations.to_string()),
                    ("Syndrome Weight".into(), report.syndrome_weight.to_string()),
                    ("Decoded Bits".into(), format!("{decoded:?}")),
                ],
                bars: llrs
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (format!("LLR[{i}]"), v))
                    .collect(),
            },
            Err(e) => CodingSummary {
                headline: format!("LDPC error: {e}"),
                ok: false,
                metrics: Vec::new(),
                bars: Vec::new(),
            },
        }
    }

    fn eval_rans(&mut self) -> CodingSummary {
        let symbols: Vec<u8> = self
            .payload
            .bytes()
            .take(MAX_PAYLOAD_LEN)
            .map(|b| b & 0x03)
            .collect();
        let input = if symbols.is_empty() {
            vec![0_u8, 0, 1, 0, 2, 0, 3, 0]
        } else {
            symbols
        };
        let freqs = [128_u16, 64, 40, 24];
        let mut out_bytes = vec![0_u8; input.len() * 4 + 16];
        match rans_encode_in_place(&input, &freqs, 8, &mut out_bytes) {
            Ok(meta) => {
                let mut decoded = vec![0_u8; input.len()];
                self.scratch.reset();
                let dec_ok = rans_decode_in_place(
                    &out_bytes[..meta.bytes_written],
                    meta,
                    &freqs,
                    8,
                    &mut decoded,
                    &mut self.scratch,
                )
                .is_ok()
                    && decoded == input;
                CodingSummary {
                    headline: format!(
                        "rANS Entropy: {} symbols -> {} byte(s)",
                        input.len(),
                        meta.bytes_written
                    ),
                    ok: dec_ok,
                    metrics: vec![
                        ("Input Symbols".into(), input.len().to_string()),
                        ("Encoded Bytes".into(), meta.bytes_written.to_string()),
                        ("Final State".into(), format!("0x{:08X}", meta.final_state)),
                        ("Lossless Round-Trip".into(), dec_ok.to_string()),
                    ],
                    bars: freqs
                        .iter()
                        .enumerate()
                        .map(|(i, &f)| (format!("sym {i}"), f64::from(f)))
                        .collect(),
                }
            }
            Err(e) => CodingSummary {
                headline: format!("rANS encode error: {e}"),
                ok: false,
                metrics: Vec::new(),
                bars: Vec::new(),
            },
        }
    }
}

impl InteractiveTool for CodingLabTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Coding & Entropy"
    }

    fn domain(&self) -> &'static str {
        "cs"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        egui::TopBottomPanel::top("cs_coding_controls").show_inside(parent_ui, |ui| {
            self.draw_controls(ui);
        });
        let summary = self.evaluate();
        self.render_workspace(parent_ui, &summary);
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

impl crate::framework::ToolCapabilitiesMut for CodingLabTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for CodingLabTool {
    fn has_finite_parameters(&self) -> bool {
        self.ldpc_snr_db.is_finite()
            && (0.1..=20.0).contains(&self.ldpc_snr_db)
            && (2..=16).contains(&self.rs_nsym)
            && (1..=100).contains(&self.ldpc_max_iters)
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.mode,
            &self.payload,
            self.hamming_nibble,
            self.flip_bit_mask,
            self.rs_nsym,
            self.rs_errors,
            self.ldpc_snr_db,
            self.ldpc_max_iters,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&CodingLabState {
            mode: self.mode,
            payload: self.payload.clone(),
            hamming_nibble: self.hamming_nibble,
            flip_bit_mask: self.flip_bit_mask,
            rs_nsym: self.rs_nsym,
            rs_errors: self.rs_errors,
            ldpc_snr_db: self.ldpc_snr_db,
            ldpc_max_iters: self.ldpc_max_iters,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        let parsed: CodingLabState =
            serde_json::from_str(state).map_err(|e| format!("Invalid coding state: {e}"))?;
        if !parsed.ldpc_snr_db.is_finite()
            || !(0.1..=20.0).contains(&parsed.ldpc_snr_db)
            || !(2..=16).contains(&parsed.rs_nsym)
            || !(1..=100).contains(&parsed.ldpc_max_iters)
        {
            return Err("Coding parameters out of valid range".into());
        }
        self.mode = parsed.mode;
        self.payload = parsed.payload;
        self.hamming_nibble = parsed.hamming_nibble & 0x0F;
        self.flip_bit_mask = parsed.flip_bit_mask;
        self.rs_nsym = parsed.rs_nsym;
        self.rs_errors = parsed.rs_errors;
        self.ldpc_snr_db = parsed.ldpc_snr_db;
        self.ldpc_max_iters = parsed.ldpc_max_iters;
        Ok(())
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for CodingLabTool {
    fn theory_description(&self) -> String {
        "Channel coding (CRC-32, Hamming SECDED, GF(2^8) Reed-Solomon, LDPC Min-Sum) and asymmetric numeral systems (rANS) entropy coding.".into()
    }

    fn phonetic_description(&self) -> String {
        "Channel error correction and asymmetric numeral systems entropy coding".into()
    }

    fn theory_citation(&self) -> String {
        "MacKay (2003); Duda (arXiv:1311.2540)".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const CODING_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "Reed-Solomon GF(256) Error Correction",
    "domain": "cs",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "mode": "ReedSolomon",
    "payload": "DeepSpaceTelemetry",
    "hamming_nibble": 10,
    "flip_bit_mask": 16,
    "rs_nsym": 8,
    "rs_errors": 3,
    "ldpc_snr_db": 3.0,
    "ldpc_max_iters": 25
  }
}"#;

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "CodingLabTool",
        display_name: "Coding & Entropy",
        domain: "cs",
        tags: &["crc32", "hamming", "reed-solomon", "ldpc", "rans", "coding", "entropy"],
        legacy_aliases: &[],
        module_tokens: &["cs"],
        paper_tokens: &[],
        default_priority: 1,
        build: || Box::new(CodingLabTool::default()),
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "cs_coding_reed_solomon",
        title: "Reed-Solomon Error Correction",
        description: "Encode telemetry with GF(2^8) parity symbols and recover injected burst errors.",
        category: "Information & Coding Theory",
        icon: "📡",
        domain: "cs",
        tool_name: Some("CodingLabTool"),
        preset_generator: || CODING_PRESET_JSON,
    }
}

// [cite:cs]
