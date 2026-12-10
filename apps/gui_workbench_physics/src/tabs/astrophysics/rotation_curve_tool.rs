#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use super::challenge::{
    evaluate_mystery_residuals_into, MYSTERY_DWARF_TARGETS, NUM_MYSTERY_TARGETS,
};
use super::rotation_curve_relativity::RotationRelativityConfig;
use super::{clamp_finite, HaloKindChoice};
use crate::framework::InteractiveToolExt;
use crate::framework::{CalloutManager, FiniteStateGuard, InteractiveTool, TraceSnapshotManager};
use eframe::egui;
use oxidizemath::physics::astrophysics::{
    sample_rotation_curve_into, BaryonicDiskConfig, DwarfMorphology, Magnitude, Mpc,
    ThinLensSample, VelocityDecomposition,
};

const CURVE_SAMPLES: usize = 96;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RotationCurveState {
    pub(crate) distance_mpc: f64,
    pub(crate) abs_magnitude_v: f64,
    pub(crate) use_absolute_magnitude: bool,
    pub(crate) morphology: DwarfMorphology,
    pub(crate) gas_fraction: f64,
    pub(crate) disk_scale_kpc: f64,
    pub(crate) halo_kind: HaloKindChoice,
    pub(crate) halo_log10_mass: f64,
    pub(crate) halo_scale_kpc: f64,
    pub(crate) halo_concentration: f64,
    pub(crate) max_radius_kpc: f64,
    pub(crate) compare_counterpart: bool,
    #[serde(default, skip_serializing_if = "RotationRelativityConfig::is_default")]
    pub(crate) relativity: RotationRelativityConfig,
    #[serde(default, skip_serializing_if = "TraceSnapshotManager::is_empty")]
    pub(crate) snapshot_manager: TraceSnapshotManager,
}

/// Interactive Tillaboev (2025) dwarf-galaxy scaling & core-versus-cusp rotation curve explorer.
pub struct RotationCurveExplorer {
    pub(crate) cfg: RotationCurveState,
    pub(super) samples: Vec<VelocityDecomposition>,
    pub(super) counterpart_samples: Vec<VelocityDecomposition>,
    pub(super) nfw_lens_samples: Vec<ThinLensSample>,
    pub(super) burkert_lens_samples: Vec<ThinLensSample>,
    pub(super) dilation_samples: Vec<[f64; 2]>,
    pub(super) nfw_crit_kpc: Option<f64>,
    pub(super) burkert_crit_kpc: Option<f64>,
    pub(crate) target_residuals_kms: [f64; NUM_MYSTERY_TARGETS],
    pub(crate) rmse_kms: f64,
    pub(crate) reduced_chi_sq: f64,
    pub(crate) counterpart_rmse_kms: f64,
    pub(crate) counterpart_reduced_chi_sq: f64,
    pub(crate) active_challenge: Option<&'static str>,
    pub(crate) callout_manager: CalloutManager,
    pub(super) sensitivity_engine: crate::sensitivity::SensitivityEngine,
    pub(super) revision: u64,
}

impl Default for RotationCurveExplorer {
    fn default() -> Self {
        let mut tool = Self {
            cfg: RotationCurveState {
                distance_mpc: 12.0,
                abs_magnitude_v: -15.5,
                use_absolute_magnitude: false,
                morphology: DwarfMorphology::TypeCode10,
                gas_fraction: 0.60,
                disk_scale_kpc: 0.80,
                halo_kind: HaloKindChoice::BurkertCore,
                halo_log10_mass: 10.0,
                halo_scale_kpc: 2.2,
                halo_concentration: 12.0,
                max_radius_kpc: 12.0,
                compare_counterpart: true,
                relativity: RotationRelativityConfig::default(),
                snapshot_manager: TraceSnapshotManager::new(),
            },
            samples: vec![VelocityDecomposition::default(); CURVE_SAMPLES],
            counterpart_samples: vec![VelocityDecomposition::default(); CURVE_SAMPLES],
            nfw_lens_samples: vec![ThinLensSample::default(); CURVE_SAMPLES],
            burkert_lens_samples: vec![ThinLensSample::default(); CURVE_SAMPLES],
            dilation_samples: vec![[0.0; 2]; CURVE_SAMPLES],
            nfw_crit_kpc: None,
            burkert_crit_kpc: None,
            target_residuals_kms: [0.0; NUM_MYSTERY_TARGETS],
            rmse_kms: 0.0,
            reduced_chi_sq: 0.0,
            counterpart_rmse_kms: 0.0,
            counterpart_reduced_chi_sq: 0.0,
            active_challenge: None,
            callout_manager: CalloutManager::new(),
            sensitivity_engine: crate::sensitivity::SensitivityEngine::new(),
            revision: 1,
        };
        tool.recalculate();
        tool
    }
}

impl RotationCurveExplorer {
    pub(crate) fn current_baryons(&self) -> BaryonicDiskConfig {
        let c = &self.cfg;
        if c.use_absolute_magnitude {
            c.morphology.baryonic_config_from_magnitude(
                Magnitude(c.abs_magnitude_v),
                c.gas_fraction,
                c.disk_scale_kpc,
            )
        } else {
            c.morphology.baryonic_config_from_distance(
                Mpc(c.distance_mpc),
                c.gas_fraction,
                c.disk_scale_kpc,
            )
        }
    }

    pub(super) const fn counterpart_halo_choice(&self) -> HaloKindChoice {
        match self.cfg.halo_kind {
            HaloKindChoice::BurkertCore => HaloKindChoice::NfwCusp,
            HaloKindChoice::NfwCusp | HaloKindChoice::BaryonicOnly => HaloKindChoice::BurkertCore,
        }
    }

    /// Recomputes curve samples and 16-target residuals into preallocated buffers with zero heap allocations.
    pub(crate) fn recalculate_zero_alloc(&mut self) {
        self.revision = self.revision.wrapping_add(1).max(1);
        let baryons = self.current_baryons();
        let (m, rs, c) = (
            self.cfg.halo_log10_mass,
            self.cfg.halo_scale_kpc,
            self.cfg.halo_concentration,
        );
        let r_max = self.cfg.max_radius_kpc.clamp(2.0, 25.0);
        let halo = self.cfg.halo_kind.build_profile(m, rs, c);
        sample_rotation_curve_into(0.05, r_max, &baryons, &halo, &mut self.samples);
        let (rmse, chi_sq) =
            evaluate_mystery_residuals_into(&baryons, &halo, &mut self.target_residuals_kms);
        self.rmse_kms = rmse;
        self.reduced_chi_sq = chi_sq;

        let alt = self.counterpart_halo_choice().build_profile(m, rs, c);
        sample_rotation_curve_into(0.05, r_max, &baryons, &alt, &mut self.counterpart_samples);
        let mut alt_res = [0.0; NUM_MYSTERY_TARGETS];
        let (alt_rmse, alt_chi) = evaluate_mystery_residuals_into(&baryons, &alt, &mut alt_res);
        self.counterpart_rmse_kms = alt_rmse;
        self.counterpart_reduced_chi_sq = alt_chi;
        self.recalculate_relativity_profiles(r_max);
    }

    pub(crate) fn recalculate(&mut self) {
        if self.samples.len() != CURVE_SAMPLES {
            self.samples
                .resize(CURVE_SAMPLES, VelocityDecomposition::default());
        }
        if self.counterpart_samples.len() != CURVE_SAMPLES {
            self.counterpart_samples
                .resize(CURVE_SAMPLES, VelocityDecomposition::default());
        }
        if self.nfw_lens_samples.len() != CURVE_SAMPLES {
            self.nfw_lens_samples
                .resize(CURVE_SAMPLES, ThinLensSample::default());
        }
        if self.burkert_lens_samples.len() != CURVE_SAMPLES {
            self.burkert_lens_samples
                .resize(CURVE_SAMPLES, ThinLensSample::default());
        }
        if self.dilation_samples.len() != CURVE_SAMPLES {
            self.dilation_samples.resize(CURVE_SAMPLES, [0.0; 2]);
        }
        self.recalculate_zero_alloc();
    }

    fn apply_loaded_state(
        &mut self,
        mut s: RotationCurveState,
        keep_snaps: bool,
    ) -> Result<(), String> {
        let valid = [
            (s.distance_mpc, 0.5, 250.0),
            (s.abs_magnitude_v, -22.0, -8.0),
            (s.gas_fraction, 0.0, 0.95),
            (s.disk_scale_kpc, 0.2, 5.0),
            (s.halo_log10_mass, 8.0, 12.0),
            (s.halo_scale_kpc, 0.3, 10.0),
            (s.halo_concentration, 4.0, 25.0),
            (s.max_radius_kpc, 2.0, 25.0),
        ]
        .into_iter()
        .all(|(v, lo, hi)| v.is_finite() && (lo..=hi).contains(&v));
        if !valid || !s.relativity.is_valid() {
            return Err("Rotation curve parameters out of valid physical bounds".into());
        }
        if keep_snaps {
            s.snapshot_manager = std::mem::take(&mut self.cfg.snapshot_manager);
        }
        if self.is_challenge_locked() {
            Self::enforce_challenge_locks_on_state(&mut s);
        }
        self.cfg = s;
        self.recalculate();
        Ok(())
    }
}

impl FiniteStateGuard for RotationCurveExplorer {
    fn is_finite_state(&self) -> bool {
        let c = &self.cfg;
        [
            c.distance_mpc,
            c.abs_magnitude_v,
            c.gas_fraction,
            c.disk_scale_kpc,
            c.halo_log10_mass,
            c.halo_scale_kpc,
            c.halo_concentration,
            c.max_radius_kpc,
        ]
        .into_iter()
        .all(f64::is_finite)
            && c.relativity.is_valid()
            && self.samples.iter().all(|s| s.v_circ_kms.is_finite())
    }

    fn clamp_parameters(&mut self) {
        let c = &mut self.cfg;
        c.distance_mpc = clamp_finite(c.distance_mpc, 0.5, 250.0, 12.0);
        c.abs_magnitude_v = clamp_finite(c.abs_magnitude_v, -22.0, -8.0, -15.5);
        c.gas_fraction = clamp_finite(c.gas_fraction, 0.0, 0.95, 0.60);
        c.disk_scale_kpc = clamp_finite(c.disk_scale_kpc, 0.2, 5.0, 0.80);
        c.halo_log10_mass = clamp_finite(c.halo_log10_mass, 8.0, 12.0, 10.0);
        c.halo_scale_kpc = clamp_finite(c.halo_scale_kpc, 0.3, 10.0, 2.2);
        c.halo_concentration = clamp_finite(c.halo_concentration, 4.0, 25.0, 12.0);
        c.max_radius_kpc = clamp_finite(c.max_radius_kpc, 2.0, 25.0, 12.0);
        c.relativity.clamp_in_place();
        if self.is_challenge_locked() {
            Self::enforce_challenge_locks_on_state(&mut self.cfg);
        }
        self.recalculate();
    }
}

impl InteractiveTool for RotationCurveExplorer {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }
    fn name(&self) -> &'static str {
        "Rotation Curve Explorer"
    }
    fn domain(&self) -> &'static str {
        "astrophysics"
    }

    fn show_inside(&mut self, ui: &mut egui::Ui) {
        if !self.has_finite_parameters() {
            FiniteStateGuard::clamp_parameters(self);
        }
        let panel_id = crate::framework::scoped_panel_id(ui, "rotation_curve_controls");
        crate::framework::PaneSidePanel::left(panel_id).show_inside(ui, |ui| {
            let scroll_out = egui::ScrollArea::vertical().show(ui, |ui| {
                let baryons_before = self.current_baryons();
                self.render_tillaboev_readouts(ui, &baryons_before);
                ui.separator();
                if self.render_controls(ui) {
                    self.recalculate();
                }
                ui.separator();
                self.render_sensitivity_and_snapshots(ui);
            });
            crate::accessibility::labeled_controls::register_scroll_area_a11y(
                ui.ctx(),
                scroll_out.id,
                "Rotation curve controls",
                true,
                false,
            );
        });

        egui::CentralPanel::default().show_inside(ui, |ui| {
            ui.heading("Dwarf-Galaxy Rotation Curve Decomposition");
            ui.label("Compare Keplerian baryonic falloff against cored (Burkert) and cuspy (NFW) dark-matter halos.");
            self.sync_rotation_callouts();
            if self.cfg.relativity.enabled {
                let scroll_out = egui::ScrollArea::vertical().show(ui, |ui| {
                    self.render_curve_plot(ui);
                    self.render_relativity_plot(ui);
                });
                crate::accessibility::labeled_controls::register_scroll_area_a11y(
                    ui.ctx(),
                    scroll_out.id,
                    "Rotation curve plots",
                    true,
                    false,
                );
            } else {
                self.render_curve_plot(ui);
            }
        });
    }

    fn capabilities(&self) -> crate::framework::ToolCapabilities<'_> {
        crate::framework::ToolCapabilities {
            persistence: Some(self),
            challenge: Some(self),
            exporter: Some(self),
            any: Some(self),
            ..Default::default()
        }
    }
    fn capabilities_mut(&mut self) -> Option<&mut dyn crate::framework::ToolCapabilitiesMut> {
        Some(self)
    }
}

impl crate::framework::ToolCapabilitiesMut for RotationCurveExplorer {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
    fn challenge_mut(&mut self) -> Option<&mut dyn crate::framework::ToolChallengeHost> {
        Some(self)
    }
    fn exporter_mut(&mut self) -> Option<&mut dyn crate::framework::ToolExporter> {
        Some(self)
    }
    fn any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for RotationCurveExplorer {
    fn state_revision(&self) -> u64 {
        self.revision
    }
    fn has_finite_parameters(&self) -> bool {
        let c = &self.cfg;
        [
            c.distance_mpc,
            c.abs_magnitude_v,
            c.gas_fraction,
            c.disk_scale_kpc,
            c.halo_log10_mass,
            c.halo_scale_kpc,
            c.halo_concentration,
            c.max_radius_kpc,
        ]
        .into_iter()
        .all(f64::is_finite)
            && c.relativity.is_valid()
    }
    fn runtime_divergence_status(&self) -> Option<crate::framework::DiagnosticReport> {
        crate::framework::guard_divergence_status(self)
    }
    fn apply_runtime_recovery(&mut self, action: crate::framework::RecoveryAction) -> bool {
        crate::framework::apply_guard_recovery(self, action)
    }
    fn clamp_parameters(&mut self) -> bool {
        FiniteStateGuard::clamp_parameters(self);
        true
    }
    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&self.cfg).ok()
    }
    fn save_recovery_state(&self) -> Option<String> {
        let mut recovery_cfg = RotationCurveState {
            snapshot_manager: TraceSnapshotManager::new(),
            ..self.cfg
        };
        let _ = &mut recovery_cfg;
        serde_json::to_string(&recovery_cfg).ok()
    }
    fn try_load_recovery_state(&mut self, state: &str) -> Result<(), String> {
        crate::framework::ToolPersistence::state_bounds(self).validate_json(state)?;
        let parsed: RotationCurveState = serde_json::from_str(state)
            .map_err(|e| format!("Invalid rotation curve recovery state: {e}"))?;
        self.apply_loaded_state(parsed, true)
    }
    fn try_load_state(&mut self, state: &str) -> Result<(), String> {
        let parsed: RotationCurveState = serde_json::from_str(state)
            .map_err(|e| format!("Invalid rotation curve state: {e}"))?;
        self.apply_loaded_state(parsed, false)
    }
}

impl crate::framework::ToolChallengeHost for RotationCurveExplorer {
    fn apply_challenge(&mut self, challenge_id: Option<&str>) -> Result<(), String> {
        self.set_astro_challenge(challenge_id)
    }
    fn active_challenge_id(&self) -> Option<&'static str> {
        self.active_challenge
    }
    fn evaluate_challenge(&self) -> Option<crate::framework::ChallengeEvaluation> {
        self.eval_astro_challenge()
    }
}

impl crate::framework::ToolExporter for RotationCurveExplorer {
    fn export_datasets(&self) -> Vec<(String, Vec<[f64; 2]>)> {
        let datasets = egui_plot::get_last_plot_datasets();
        if !datasets.is_empty() {
            return datasets;
        }
        let mut out = vec![
            (
                "Total v_circ (km/s)".into(),
                self.samples
                    .iter()
                    .map(|s| [s.radius_kpc, s.v_circ_kms])
                    .collect(),
            ),
            (
                "Stellar Disk v_disk".into(),
                self.samples
                    .iter()
                    .map(|s| [s.radius_kpc, s.v_disk_kms])
                    .collect(),
            ),
            (
                "HI Gas v_gas".into(),
                self.samples
                    .iter()
                    .map(|s| [s.radius_kpc, s.v_gas_kms])
                    .collect(),
            ),
            (
                "Dark Halo v_halo".into(),
                self.samples
                    .iter()
                    .map(|s| [s.radius_kpc, s.v_halo_kms])
                    .collect(),
            ),
            (
                "Observed Dwarf v_obs (km/s)".into(),
                MYSTERY_DWARF_TARGETS
                    .iter()
                    .map(|o| [o.radius_kpc, o.v_obs_kms])
                    .collect(),
            ),
        ];
        self.append_relativity_export_datasets(&mut out);
        out
    }
}

// [cite:dwarf_galaxy_empirical_dependencies]

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "RotationCurveExplorer",
        display_name: "Rotation Curve Explorer",
        domain: "astrophysics",
        tags: &["astrophysics", "dark-matter", "rotation-curves", "galaxies"],
        legacy_aliases: &[],
        module_tokens: &["dwarf_galaxy_empirical_dependencies", "engine_diffeq"],
        paper_tokens: &["dwarf_galaxy_empirical_dependencies"],
        default_priority: 1,
        build: || Box::new(RotationCurveExplorer::default()),
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for RotationCurveExplorer {
    fn theory_description(&self) -> String {
        format!(
            "Irregular dwarf-galaxy circular velocity decomposition $v_{{\\text{{circ}}}}(r) = \\sqrt{{v_{{\\text{{disk}}}}^2(r) + v_{{\\text{{gas}}}}^2(r) + v_{{\\text{{halo}}}}^2(r)}}$ pairing empirical baryonic scaling laws ({}) with {} halo kinematics ($\\log_{{10}} M_{{200}} = {:.2}$, $r_s = {:.2}\\,\\text{{kpc}}$).",
            self.cfg.morphology.label(), self.cfg.halo_kind.label(), self.cfg.halo_log10_mass, self.cfg.halo_scale_kpc
        )
    }
    fn phonetic_description(&self) -> String {
        "Dwarf galaxy baryonic and dark matter halo rotation curve decomposition".into()
    }
    fn theory_citation(&self) -> String {
        "Tillaboev, Tadjibaev & Otojanova (2025), Empirical dependencies for irregular dwarf galaxies (tillaboev2025); Burkert (1995); Navarro, Frenk & White (1997)".into()
    }
    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const PRESET_CORE_VS_CUSP: &str = concat!(
    r#"{"metadata":{"schema_version":"1.0","title":"Dwarf Core vs. Cusp Curve","domain":"astrophysics","timestamp":"2026-11-21T00:00:00Z"},"#,
    r#""config":{"distance_mpc":18.0,"abs_magnitude_v":-16.0,"use_absolute_magnitude":false,"morphology":"TypeCode10","gas_fraction":0.65,"#,
    r#""disk_scale_kpc":0.75,"halo_kind":"BurkertCore","halo_log10_mass":10.2,"halo_scale_kpc":2.0,"halo_concentration":13.0,"max_radius_kpc":14.0,"compare_counterpart":true}}"#
);

const PRESET_KEPLERIAN_FALLOFF: &str = concat!(
    r#"{"metadata":{"schema_version":"1.0","title":"Keplerian Baryonic Falloff","domain":"astrophysics","timestamp":"2026-11-21T00:00:00Z"},"#,
    r#""config":{"distance_mpc":9.5,"abs_magnitude_v":-17.2,"use_absolute_magnitude":true,"morphology":"GeneralIrregular","gas_fraction":0.45,"#,
    r#""disk_scale_kpc":0.65,"halo_kind":"BaryonicOnly","halo_log10_mass":9.8,"halo_scale_kpc":2.5,"halo_concentration":10.0,"max_radius_kpc":16.0,"compare_counterpart":true}}"#
);

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "astrophysics_core_vs_cusp_starter",
        title: "Dwarf Core vs. Cusp Curve",
        description: "Compare cored Burkert (1995) and cuspy NFW dark-matter halos over Tillaboev (2025) Type 10 dwarf baryons.",
        category: "Galactic Dynamics",
        icon: "🌌",
        domain: "astrophysics",
        tool_name: Some("RotationCurveExplorer"),
        preset_generator: || PRESET_CORE_VS_CUSP,
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "astrophysics_keplerian_falloff_starter",
        title: "Keplerian Baryonic Falloff",
        description: "Inspect pure stellar + HI gas r^(-1/2) Keplerian rotation falloff without a dark-matter halo.",
        category: "Galactic Dynamics",
        icon: "🪐",
        domain: "astrophysics",
        tool_name: Some("RotationCurveExplorer"),
        preset_generator: || PRESET_KEPLERIAN_FALLOFF,
    }
}
