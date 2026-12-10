#![cfg_attr(any(), verified(opt_out = "gui_tool"))]

use crate::framework::InteractiveTool;
use eframe::egui;
use oxidizemath::cs::geometry::FlatBvh;
use oxidizemath::cs::vision::{
    calibrate_pinhole_dlt_into, estimate_homography_ransac_into, icp_point_to_plane_into,
    kabsch_umeyama_into, triangulate_points_into, HomographyRansacConfig, IcpConfig,
    RigidTransform3D,
};
use oxidizemath::cs::CsScratch;

#[path = "vision_registration/ui.rs"]
mod ui;

const SCRATCH_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) enum VisionMode {
    KabschUmeyama,
    IcpPointToPlane,
    PinholeDlt,
    HomographyRansac,
    Triangulation,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct VisionState {
    mode: VisionMode,
    yaw_deg: f64,
    tx: f64,
    scale: f64,
    estimate_scale: bool,
    ransac_iters: usize,
}

/// Interactive 3D registration & multi-view vision workbench (`oxidizemath::cs::vision`).
pub struct VisionRegistrationTool {
    pub(super) mode: VisionMode,
    pub(super) yaw_deg: f64,
    pub(super) tx: f64,
    pub(super) scale: f64,
    pub(super) estimate_scale: bool,
    pub(super) ransac_iters: usize,
    scratch: CsScratch,
}

impl Default for VisionRegistrationTool {
    fn default() -> Self {
        Self {
            mode: VisionMode::KabschUmeyama,
            yaw_deg: 25.0,
            tx: 0.6,
            scale: 1.15,
            estimate_scale: true,
            ransac_iters: 64,
            scratch: CsScratch::with_capacity(SCRATCH_BYTES),
        }
    }
}

pub(super) struct VisionOutput {
    pub(super) headline: String,
    pub(super) rows: Vec<(String, String)>,
    pub(super) src_pts: Vec<[f64; 2]>,
    pub(super) dst_pts: Vec<[f64; 2]>,
}

fn rotate_yaw_3d(p: [f64; 3], rad: f64, tx: f64, scale: f64) -> [f64; 3] {
    let (s, c) = rad.sin_cos();
    [
        scale * (c * p[0] - s * p[1]) + tx,
        scale * (s * p[0] + c * p[1]) + 0.25,
        scale * p[2] + 0.1,
    ]
}

impl VisionRegistrationTool {
    fn evaluate(&mut self) -> VisionOutput {
        self.scratch.reset();
        match self.mode {
            VisionMode::KabschUmeyama => self.eval_kabsch(),
            VisionMode::IcpPointToPlane => self.eval_icp(),
            VisionMode::PinholeDlt => self.eval_pinhole(),
            VisionMode::HomographyRansac => self.eval_homography(),
            VisionMode::Triangulation => self.eval_triangulation(),
        }
    }

    fn eval_kabsch(&mut self) -> VisionOutput {
        let src = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.2],
            [1.0, 1.0, -0.1],
            [0.0, 1.0, 0.3],
            [0.5, 0.5, 0.8],
            [-0.4, 0.8, 0.1],
        ];
        let rad = self.yaw_deg.to_radians();
        let target: Vec<[f64; 3]> = src
            .iter()
            .map(|&p| rotate_yaw_3d(p, rad, self.tx, self.scale))
            .collect();
        match kabsch_umeyama_into(&src, &target, self.estimate_scale, &mut self.scratch) {
            Ok(tf) => VisionOutput {
                headline: format!(
                    "Kabsch-Umeyama: scale={:.3}, t=({:.2}, {:.2}, {:.2})",
                    tf.scale, tf.translation[0], tf.translation[1], tf.translation[2]
                ),
                rows: vec![
                    ("Recovered Scale".into(), format!("{:.4}", tf.scale)),
                    (
                        "Translation".into(),
                        format!(
                            "[{:.3}, {:.3}, {:.3}]",
                            tf.translation[0], tf.translation[1], tf.translation[2]
                        ),
                    ),
                    (
                        "R[0,0..2]".into(),
                        format!(
                            "[{:.3}, {:.3}, {:.3}]",
                            tf.rotation[0], tf.rotation[1], tf.rotation[2]
                        ),
                    ),
                ],
                src_pts: src.iter().map(|p| [p[0], p[1]]).collect(),
                dst_pts: target.iter().map(|p| [p[0], p[1]]).collect(),
            },
            Err(e) => VisionOutput {
                headline: format!("Kabsch error: {e}"),
                rows: Vec::new(),
                src_pts: Vec::new(),
                dst_pts: Vec::new(),
            },
        }
    }

    fn eval_icp(&mut self) -> VisionOutput {
        let target: Vec<[f64; 3]> = (0..16)
            .map(|i| {
                let x = (i % 4) as f64 * 0.5;
                let y = (i / 4) as f64 * 0.5;
                [x, y, 0.0]
            })
            .collect();
        let normals = vec![[0.0, 0.0, 1.0]; target.len()];
        let mut bvh = FlatBvh::default();
        bvh.build_in_place(&target);
        let source: Vec<[f64; 3]> = target
            .iter()
            .map(|&p| [p[0] + self.tx * 0.1, p[1] - 0.05, p[2] + 0.08])
            .collect();
        let cfg = IcpConfig {
            max_iterations: 20,
            tolerance: 1e-6,
            max_correspondence_dist: f64::INFINITY,
            damping: 1e-9,
        };
        match icp_point_to_plane_into(
            &source,
            &bvh,
            &normals,
            RigidTransform3D::identity(),
            cfg,
            &mut self.scratch,
        ) {
            Ok(res) => VisionOutput {
                headline: format!(
                    "Point-to-Plane ICP: {} iters, {} inliers",
                    res.iterations, res.inliers
                ),
                rows: vec![
                    ("Iterations".into(), res.iterations.to_string()),
                    ("Inliers".into(), res.inliers.to_string()),
                    ("Converged".into(), res.converged.to_string()),
                ],
                src_pts: source.iter().map(|p| [p[0], p[1]]).collect(),
                dst_pts: target.iter().map(|p| [p[0], p[1]]).collect(),
            },
            Err(e) => VisionOutput {
                headline: format!("ICP error: {e}"),
                rows: Vec::new(),
                src_pts: Vec::new(),
                dst_pts: Vec::new(),
            },
        }
    }

    fn eval_pinhole(&mut self) -> VisionOutput {
        let world = [
            [-1.0, -1.0, 4.0],
            [1.0, -1.0, 4.2],
            [1.0, 1.0, 4.5],
            [-1.0, 1.0, 4.1],
            [0.0, 0.5, 5.0],
            [0.5, -0.5, 5.2],
            [-0.5, 0.2, 4.8],
        ];
        let f = 500.0;
        let img: Vec<[f64; 2]> = world
            .iter()
            .map(|p| [f * p[0] / p[2] + 320.0, f * p[1] / p[2] + 240.0])
            .collect();
        match calibrate_pinhole_dlt_into(&world, &img, &mut self.scratch) {
            Ok(cal) => VisionOutput {
                headline: format!(
                    "Pinhole DLT Calibration: reproj RMSE={:.4} px",
                    cal.reprojection_rmse
                ),
                rows: vec![
                    (
                        "fx, fy".into(),
                        format!("{:.1}, {:.1}", cal.camera.fx, cal.camera.fy),
                    ),
                    (
                        "cx, cy".into(),
                        format!("{:.1}, {:.1}", cal.camera.cx, cal.camera.cy),
                    ),
                    (
                        "Reprojection RMSE".into(),
                        format!("{:.5} px", cal.reprojection_rmse),
                    ),
                ],
                src_pts: img,
                dst_pts: world
                    .iter()
                    .map(|p| [p[0] * 100.0 + 320.0, p[1] * 100.0 + 240.0])
                    .collect(),
            },
            Err(e) => VisionOutput {
                headline: format!("Pinhole DLT error: {e}"),
                rows: Vec::new(),
                src_pts: Vec::new(),
                dst_pts: Vec::new(),
            },
        }
    }

    fn eval_homography(&mut self) -> VisionOutput {
        let src = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.2],
            [0.2, 0.8],
        ];
        let (s, c) = self.yaw_deg.to_radians().sin_cos();
        let dst: Vec<[f64; 2]> = src
            .iter()
            .map(|p| [c * p[0] - s * p[1] + self.tx, s * p[0] + c * p[1] + 0.2])
            .collect();
        let cfg = HomographyRansacConfig {
            iterations: self.ransac_iters.clamp(8, 256),
            inlier_threshold: 0.05,
            seed: 7,
        };
        match estimate_homography_ransac_into(&src, &dst, cfg, &mut self.scratch) {
            Ok(res) => VisionOutput {
                headline: format!("RANSAC Homography: {}/{} inliers", res.inliers, src.len()),
                rows: vec![
                    ("Inliers".into(), format!("{}/{}", res.inliers, src.len())),
                    ("Inlier RMSE".into(), format!("{:.5}", res.inlier_rmse)),
                    (
                        "H[0..3]".into(),
                        format!(
                            "[{:.3}, {:.3}, {:.3}]",
                            res.matrix[0], res.matrix[1], res.matrix[2]
                        ),
                    ),
                ],
                src_pts: src.to_vec(),
                dst_pts: dst,
            },
            Err(e) => VisionOutput {
                headline: format!("Homography error: {e}"),
                rows: Vec::new(),
                src_pts: Vec::new(),
                dst_pts: Vec::new(),
            },
        }
    }

    fn eval_triangulation(&mut self) -> VisionOutput {
        let p1 = [
            500.0, 0.0, 320.0, 0.0, 0.0, 500.0, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let p2 = [
            500.0,
            0.0,
            320.0,
            -500.0 * self.tx,
            0.0,
            500.0,
            240.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ];
        let world = [[0.0, 0.0, 5.0], [0.8, -0.4, 6.0], [-0.5, 0.6, 4.5]];
        let pts1: Vec<[f64; 2]> = world
            .iter()
            .map(|p| [500.0 * p[0] / p[2] + 320.0, 500.0 * p[1] / p[2] + 240.0])
            .collect();
        let pts2: Vec<[f64; 2]> = world
            .iter()
            .map(|p| {
                [
                    500.0 * (p[0] - self.tx) / p[2] + 320.0,
                    500.0 * p[1] / p[2] + 240.0,
                ]
            })
            .collect();
        let mut out = [[0.0_f64; 3]; 3];
        match triangulate_points_into(&p1, &p2, &pts1, &pts2, &mut out, &mut self.scratch) {
            Ok(n) => VisionOutput {
                headline: format!("Linear DLT Triangulation: {n} 3D points reconstructed"),
                rows: out
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        (
                            format!("X[{i}]"),
                            format!("[{:.3}, {:.3}, {:.3}]", p[0], p[1], p[2]),
                        )
                    })
                    .collect(),
                src_pts: world.iter().map(|p| [p[0], p[2]]).collect(),
                dst_pts: out.iter().map(|p| [p[0], p[2]]).collect(),
            },
            Err(e) => VisionOutput {
                headline: format!("Triangulation error: {e}"),
                rows: Vec::new(),
                src_pts: Vec::new(),
                dst_pts: Vec::new(),
            },
        }
    }
}

impl InteractiveTool for VisionRegistrationTool {
    fn theory(&self) -> &dyn oxidizemath::scientific_metadata::theory::TheoryDescribable {
        self
    }

    fn name(&self) -> &'static str {
        "3D Vision & Registration"
    }

    fn domain(&self) -> &'static str {
        "cs"
    }

    fn show_inside(&mut self, parent_ui: &mut egui::Ui) {
        egui::TopBottomPanel::top("cs_vision_controls").show_inside(parent_ui, |ui| {
            self.draw_controls(ui);
        });
        let out = self.evaluate();
        self.render_workspace(parent_ui, out);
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

impl crate::framework::ToolCapabilitiesMut for VisionRegistrationTool {
    fn persistence_mut(&mut self) -> Option<&mut dyn crate::framework::ToolPersistence> {
        Some(self)
    }
}

impl crate::framework::ToolPersistence for VisionRegistrationTool {
    fn has_finite_parameters(&self) -> bool {
        self.yaw_deg.is_finite()
            && self.tx.is_finite()
            && self.scale.is_finite()
            && (-180.0..=180.0).contains(&self.yaw_deg)
            && (0.1..=5.0).contains(&self.tx)
            && (0.25..=4.0).contains(&self.scale)
    }

    fn state_revision(&self) -> u64 {
        crate::framework::hash_state_revision(&(
            self.mode,
            self.yaw_deg,
            self.tx,
            self.scale,
            self.estimate_scale,
            self.ransac_iters,
        ))
    }

    fn save_state(&self) -> Option<String> {
        serde_json::to_string(&VisionState {
            mode: self.mode,
            yaw_deg: self.yaw_deg,
            tx: self.tx,
            scale: self.scale,
            estimate_scale: self.estimate_scale,
            ransac_iters: self.ransac_iters,
        })
        .ok()
    }

    fn try_load_state(&mut self, state: &str) -> Result<(), crate::GuiError> {
        let parsed: VisionState =
            serde_json::from_str(state).map_err(|e| format!("Invalid vision state: {e}"))?;
        if !parsed.yaw_deg.is_finite()
            || !parsed.tx.is_finite()
            || !parsed.scale.is_finite()
            || !(-180.0..=180.0).contains(&parsed.yaw_deg)
            || !(0.1..=5.0).contains(&parsed.tx)
            || !(0.25..=4.0).contains(&parsed.scale)
        {
            return Err("Vision parameters out of valid range".into());
        }
        self.mode = parsed.mode;
        self.yaw_deg = parsed.yaw_deg;
        self.tx = parsed.tx;
        self.scale = parsed.scale;
        self.estimate_scale = parsed.estimate_scale;
        self.ransac_iters = parsed.ransac_iters.clamp(8, 256);
        Ok(())
    }
}

impl oxidizemath::scientific_metadata::theory::TheoryDescribable for VisionRegistrationTool {
    fn theory_description(&self) -> String {
        "3D point-cloud registration (Kabsch-Umeyama SVD, FlatBvh point-to-plane ICP) and multi-view projective geometry (DLT calibration, RANSAC homography, triangulation).".into()
    }

    fn phonetic_description(&self) -> String {
        "Three dimensional point cloud registration and multi view computer vision".into()
    }

    fn theory_citation(&self) -> String {
        "Umeyama (1991); Hartley & Zisserman (2004)".into()
    }

    fn available_descriptions(&self) -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }
}

const VISION_PRESET_JSON: &str = r#"{
  "metadata": {
    "schema_version": "1.0",
    "title": "RANSAC Homography Estimation",
    "domain": "cs",
    "timestamp": "2026-12-09T00:00:00Z"
  },
  "config": {
    "mode": "HomographyRansac",
    "yaw_deg": 35.0,
    "tx": 1.2,
    "scale": 1.0,
    "estimate_scale": false,
    "ransac_iters": 128
  }
}"#;

inventory::submit! {
    crate::framework::ToolMetadata {
        id: "VisionRegistrationTool",
        display_name: "3D Vision & Registration",
        domain: "cs",
        tags: &["kabsch", "umeyama", "icp", "pinhole", "homography", "triangulation", "vision"],
        legacy_aliases: &[],
        module_tokens: &["cs"],
        paper_tokens: &[],
        default_priority: 7,
        build: || Box::new(VisionRegistrationTool::default()),
    }
}

inventory::submit! {
    crate::starter_gallery::StarterPresetMetadata {
        id: "cs_vision_homography",
        title: "RANSAC Homography Estimation",
        description: "Estimate a 2D projective homography with RANSAC inlier consensus in-place.",
        category: "Computer Vision",
        icon: "📷",
        domain: "cs",
        tool_name: Some("VisionRegistrationTool"),
        preset_generator: || VISION_PRESET_JSON,
    }
}

// [cite:cs]
