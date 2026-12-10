#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::accessibility::labeled_controls::{labeled_drag_value, labeled_text_edit};
use crate::app::theme::ThemeMode;
use crate::app::SemanticPalette;
use crate::framework::InteractiveTool;
use crate::oxidize_core::rng::OxidizeRng;
use eframe::egui;
use egui_plot::{Bar, BarChart, Legend, Plot};
use oxidizemath::cs::cryptography::{
    ed25519_public_key, ed25519_sign, ed25519_verify, ml_dsa_keygen_in_place, ml_dsa_sign_in_place,
    ml_dsa_verify_in_place, ml_kem_decaps_in_place, ml_kem_encaps_in_place, ml_kem_keygen_in_place,
    sha3_256, tate_pairing, BilinearPairingCurve, Fp2Element, MlDsaSecurityLevel, MlKemVariant,
    PairingPoint,
};
use oxidizemath::cs::CsScratch;

const SCRATCH_BYTES: usize = 512 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum CryptoMode {
    Sha3,
    MlKem,
    MlDsa,
    Ed25519,
    TatePairing,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct CryptoLabState {
    mode: CryptoMode,
    message: String,
    seed: u64,
    security_tier: u8,
    pairing_scalar_a: u64,
    pairing_scalar_b: u64,
}

/// Interactive workbench for post-quantum & elliptic-curve cryptography (`oxidizemath::cs::cryptography`).
pub struct CryptographyLabTool {
    mode: CryptoMode,
    message: String,
    seed: u64,
    security_tier: u8,
    pairing_scalar_a: u64,
    pairing_scalar_b: u64,
    scratch: CsScratch,
}

impl Default for CryptographyLabTool {
    fn default() -> Self {
        Self {
            mode: CryptoMode::MlKem,
            message: "OxidizeMath FIPS 203/204".into(),
            seed: 42,
            security_tier: 0,
            pairing_scalar_a: 2,
            pairing_scalar_b: 3,
            scratch: CsScratch::with_capacity(SCRATCH_BYTES),
        }
    }
}

struct CryptoSummary {
    headline: String,
    verified: bool,
    rows: Vec<(String, String)>,
    size_bars: Vec<(String, f64)>,
}

fn hex_preview(bytes: &[u8], max_bytes: usize) -> String {
    let mut out = String::with_capacity(max_bytes * 2 + 3);
    for &b in bytes.iter().take(max_bytes) {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    if bytes.len() > max_bytes {
        out.push_str("...");
    }
    out
}

impl CryptographyLabTool {
    fn evaluate(&mut self) -> CryptoSummary {
        self.scratch.reset();
        match self.mode {
            CryptoMode::Sha3 => self.eval_sha3(),
            CryptoMode::MlKem => self.eval_ml_kem(),
            CryptoMode::MlDsa => self.eval_ml_dsa(),
            CryptoMode::Ed25519 => self.eval_ed25519(),
            CryptoMode::TatePairing => self.eval_tate_pairing(),
        }
    }

    fn eval_sha3(&self) -> CryptoSummary {
        let digest = sha3_256(self.message.as_bytes());
        CryptoSummary {
            headline: "FIPS 202 SHA3-256 Digest".into(),
            verified: true,
            rows: vec![
                (
                    "Input Length".into(),
                    format!("{} bytes", self.message.len()),
                ),
                ("SHA3-256".into(), hex_preview(&digest, 32)),
            ],
            size_bars: digest
                .iter()
                .take(16)
                .enumerate()
                .map(|(i, &b)| (format!("d[{i}]"), f64::from(b)))
                .collect(),
        }
    }

    fn eval_ml_kem(&mut self) -> CryptoSummary {
        let variant = match self.security_tier % 3 {
            0 => MlKemVariant::MlKem512,
            1 => MlKemVariant::MlKem768,
            _ => MlKemVariant::MlKem1024,
        };
        let sizes = variant.sizes();
        let mut rng = OxidizeRng::new(self.seed.max(1));
        let mut ek = vec![0_u8; sizes.ek_bytes];
        let mut dk = vec![0_u8; sizes.dk_bytes];
        let mut ct = vec![0_u8; sizes.ct_bytes];
        let mut ss_enc = [0_u8; 32];
        let mut ss_dec = [0_u8; 32];
        let ok = ml_kem_keygen_in_place(variant, &mut rng, &mut ek, &mut dk, &mut self.scratch)
            .and_then(|()| {
                self.scratch.reset();
                ml_kem_encaps_in_place(
                    variant,
                    &ek,
                    &mut rng,
                    &mut ct,
                    &mut ss_enc,
                    &mut self.scratch,
                )
            })
            .and_then(|()| {
                self.scratch.reset();
                ml_kem_decaps_in_place(variant, &dk, &ct, &mut ss_dec, &mut self.scratch)
            })
            .is_ok()
            && ss_enc == ss_dec;
        CryptoSummary {
            headline: format!("FIPS 203 {variant:?} Key Encapsulation"),
            verified: ok,
            rows: vec![
                (
                    "Encapsulation Key".into(),
                    format!("{} B ({})", sizes.ek_bytes, hex_preview(&ek, 12)),
                ),
                ("Decapsulation Key".into(), format!("{} B", sizes.dk_bytes)),
                (
                    "Ciphertext".into(),
                    format!("{} B ({})", sizes.ct_bytes, hex_preview(&ct, 12)),
                ),
                ("Shared Secret".into(), hex_preview(&ss_enc, 16)),
                ("Shared Secret Match".into(), ok.to_string()),
            ],
            size_bars: vec![
                ("EK (B)".into(), sizes.ek_bytes as f64),
                ("DK (B)".into(), sizes.dk_bytes as f64),
                ("CT (B)".into(), sizes.ct_bytes as f64),
            ],
        }
    }

    fn eval_ml_dsa(&mut self) -> CryptoSummary {
        let level = match self.security_tier % 3 {
            0 => MlDsaSecurityLevel::MlDsa44,
            1 => MlDsaSecurityLevel::MlDsa65,
            _ => MlDsaSecurityLevel::MlDsa87,
        };
        let sizes = level.sizes();
        let mut seed_bytes = [0_u8; 32];
        seed_bytes[..8].copy_from_slice(&self.seed.to_le_bytes());
        let mut pk = vec![0_u8; sizes.pk_bytes];
        let mut sk = vec![0_u8; sizes.sk_bytes];
        let mut sig = vec![0_u8; sizes.sig_bytes];
        let ok = ml_dsa_keygen_in_place(level, &seed_bytes, &mut pk, &mut sk, &mut self.scratch)
            .and_then(|()| {
                self.scratch.reset();
                ml_dsa_sign_in_place(
                    level,
                    &sk,
                    self.message.as_bytes(),
                    &mut sig,
                    &mut self.scratch,
                )
            })
            .and_then(|()| {
                self.scratch.reset();
                ml_dsa_verify_in_place(level, &pk, self.message.as_bytes(), &sig, &mut self.scratch)
            })
            .is_ok();
        CryptoSummary {
            headline: format!("FIPS 204 {level:?} Lattice Signature"),
            verified: ok,
            rows: vec![
                (
                    "Public Key".into(),
                    format!("{} B ({})", sizes.pk_bytes, hex_preview(&pk, 12)),
                ),
                ("Secret Key".into(), format!("{} B", sizes.sk_bytes)),
                (
                    "Signature".into(),
                    format!("{} B ({})", sizes.sig_bytes, hex_preview(&sig, 12)),
                ),
                ("Signature Valid".into(), ok.to_string()),
            ],
            size_bars: vec![
                ("PK (B)".into(), sizes.pk_bytes as f64),
                ("SK (B)".into(), sizes.sk_bytes as f64),
                ("Sig (B)".into(), sizes.sig_bytes as f64),
            ],
        }
    }

    fn eval_ed25519(&self) -> CryptoSummary {
        let scalar = [self.seed.max(1), 0x1234_5678, 0, 0];
        let res = ed25519_public_key(&scalar).and_then(|pk| {
            let sig = ed25519_sign(&scalar, self.message.as_bytes())?;
            ed25519_verify(&pk, self.message.as_bytes(), &sig)?;
            Ok((pk, sig))
        });
        match res {
            Ok((pk, sig)) => CryptoSummary {
                headline: "Ed25519 Constant-Time Signature Verified".into(),
                verified: true,
                rows: vec![
                    ("Public Key y[0]".into(), format!("0x{:016X}", pk.y[0])),
                    ("Signature R.y[0]".into(), format!("0x{:016X}", sig.ry[0])),
                    ("Signature s[0]".into(), format!("0x{:016X}", sig.s[0])),
                    ("Verification".into(), "VALID".into()),
                ],
                size_bars: vec![("PK (B)".into(), 32.0), ("Sig (B)".into(), 64.0)],
            },
            Err(e) => CryptoSummary {
                headline: format!("Ed25519 error: {e}"),
                verified: false,
                rows: Vec::new(),
                size_bars: Vec::new(),
            },
        }
    }

    fn eval_tate_pairing(&self) -> CryptoSummary {
        let curve = BilinearPairingCurve { p: 59, r: 5 };
        let pt_p = PairingPoint::Affine {
            x: Fp2Element::from_fp(25, curve.p),
            y: Fp2Element::from_fp(30, curve.p),
        };
        let pt_q = pt_p.distortion_map(curve.p);
        let a = self.pairing_scalar_a.clamp(1, 4);
        let b = self.pairing_scalar_b.clamp(1, 4);
        let lhs = tate_pairing(&curve, curve.scalar_mul(pt_p, a), curve.scalar_mul(pt_q, b));
        let rhs = tate_pairing(&curve, pt_p, pt_q).map(|e| e.pow_u128(u128::from(a * b), curve.p));
        let (ok, lhs_str, rhs_str) = match (lhs, rhs) {
            (Ok(l), Ok(r)) => (
                l == r,
                format!("({}, {})", l.c0, l.c1),
                format!("({}, {})", r.c0, r.c1),
            ),
            _ => (false, "err".into(), "err".into()),
        };
        CryptoSummary {
            headline: "Tate Pairing Bilinearity e([a]P, [b]Q) == e(P, Q)^(ab)".into(),
            verified: ok,
            rows: vec![
                ("Curve".into(), "y^2 = x^3 + x over F_{59^2}, r = 5".into()),
                ("e([a]P, [b]Q)".into(), lhs_str),
                ("e(P, Q)^(ab)".into(), rhs_str),
                ("Bilinear Identity".into(), ok.to_string()),
            ],
            size_bars: vec![("Scalar a".into(), a as f64), ("Scalar b".into(), b as f64)],
        }
    }

    fn draw_controls(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label("Primitive:");
            for (mode, label) in [
                (CryptoMode::Sha3, "SHA3-256"),
                (CryptoMode::MlKem, "ML-KEM"),
                (CryptoMode::MlDsa, "ML-DSA"),
                (CryptoMode::Ed25519, "Ed25519"),
                (CryptoMode::TatePairing, "Tate Pairing"),
            ] {
                if ui.selectable_label(self.mode == mode, label).clicked() {
                    self.mode = mode;
                }
            }
        });
        ui.add_space(4.0_f32);
        ui.horizontal_wrapped(|ui| {
            labeled_text_edit(
                ui,
                "Message:",
                egui::TextEdit::singleline(&mut self.message).desired_width(190.0_f32),
            );
            labeled_drag_value(
                ui,
                "Seed:",
                egui::DragValue::new(&mut self.seed).range(1..=100_000),
            );
            if matches!(self.mode, CryptoMode::MlKem | CryptoMode::MlDsa) {
                labeled_drag_value(
                    ui,
                    "Tier (0-2):",
                    egui::DragValue::new(&mut self.security_tier).range(0..=2),
                );
            }
            if self.mode == CryptoMode::TatePairing {
                labeled_drag_value(
                    ui,
                    "a:",
                    egui::DragValue::new(&mut self.pairing_scalar_a).range(1..=4),
                );
                labeled_drag_value(
                    ui,
                    "b:",
                    egui::DragValue::new(&mut self.pairing_scalar_b).range(1..=4),
                );
            }
        });
    }
}

impl InteractiveTool for CryptographyLabTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "Post-Quantum Cryptography"
    }

    fn domain(&self) -> &'static str {
        "cs"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        let palette = SemanticPalette::for_theme(ThemeMode::from_visuals(parent_ui.visuals()));
        egui::TopBottomPanel::top("cs_crypto_controls").show_inside(parent_ui, |ui| {
            self.draw_controls(ui);
        });
        let summary = self.evaluate();
        egui::CentralPanel::default().show_inside(parent_ui, |ui| {
            let color = if summary.verified {
                palette.success
            } else {
                palette.error
            };
            ui.colored_label(color, egui::RichText::new(&summary.headline).strong());
            ui.add_space(4.0_f32);
            egui::Grid::new("cs_crypto_table")
                .striped(true)
                .show(ui, |ui| {
                    for (k, v) in &summary.rows {
                        ui.strong(k);
                        ui.monospace(v);
                        ui.end_row();
                    }
                });
            ui.add_space(6.0_f32);
            let bars: Vec<Bar> = summary
                .size_bars
                .iter()
                .enumerate()
                .map(|(i, (lbl, val))| Bar::new(i as f64, *val).name(lbl))
                .collect();
            Plot::new("cs_crypto_size_plot")
                .legend(Legend::default())
                .show(ui, |plot_ui| {
                    plot_ui
                        .bar_chart(BarChart::new("Artifact Sizes", bars).color(palette.series[1]));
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

impl crate::framework::ToolCapabilitiesMut for CryptographyLabTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for CryptographyLabTool {
    fn has_finite_parameters(&self) -> bool {
        self.seed >= 1 && self.security_tier <= 2
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.mode,
            &self.message,
            self.seed,
            self.security_tier,
            self.pairing_scalar_a,
            self.pairing_scalar_b,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&CryptoLabState {
            mode: self.mode,
            message: self.message.clone(),
            seed: self.seed,
            security_tier: self.security_tier,
            pairing_scalar_a: self.pairing_scalar_a,
            pairing_scalar_b: self.pairing_scalar_b,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        let parsed: CryptoLabState =
            serde_json::from_str(state).map_err(|e| format!("Invalid crypto state: {e}"))?;
        if parsed.seed == 0 || parsed.security_tier > 2 {
            return Err("Seed must be >= 1 and security tier in 0..=2".into());
        }
        self.mode = parsed.mode;
        self.message = parsed.message;
        self.seed = parsed.seed;
        self.security_tier = parsed.security_tier;
        self.pairing_scalar_a = parsed.pairing_scalar_a.clamp(1, 4);
        self.pairing_scalar_b = parsed.pairing_scalar_b.clamp(1, 4);
        Ok(())
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for CryptographyLabTool {
    fn theory_description(&self) -> String {
        "Post-quantum Module-LWE key encapsulation (FIPS 203 ML-KEM), lattice signatures (FIPS 204 ML-DSA), SHA3-256, Ed25519, and bilinear Tate pairings.".into()
    }

    fn phonetic_description(&self) -> String {
        "Post quantum lattice cryptography and elliptic curve bilinear pairings".into()
    }

    fn theory_citation(&self) -> String {
        "NIST FIPS 202, FIPS 203, FIPS 204; RFC 8032".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const CRYPTO_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "ML-DSA-65 Post-Quantum Signature",
    "domain": "cs",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "mode": "MlDsa",
    "message": "Signed by OxidizeMath Lattice Engine",
    "seed": 1337,
    "security_tier": 1,
    "pairing_scalar_a": 2,
    "pairing_scalar_b": 3
  }
}"#;

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "CryptographyLabTool",
        display_name: "Post-Quantum Cryptography",
        domain: "cs",
        tags: &["sha3", "ml-kem", "ml-dsa", "ed25519", "pairing", "cryptography", "pqc"],
        legacy_aliases: &[],
        module_tokens: &["cs"],
        paper_tokens: &[],
        default_priority: 2,
        build: || Box::new(CryptographyLabTool::default()),
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "cs_crypto_ml_dsa",
        title: "ML-DSA-65 Lattice Signatures",
        description: "Generate FIPS 204 lattice keys, sign a payload, and verify the signature in-place.",
        category: "Cryptography & Security",
        icon: "🔐",
        domain: "cs",
        tool_name: Some("CryptographyLabTool"),
        preset_generator: || CRYPTO_PRESET_JSON,
    }
}

// [cite:cs]
