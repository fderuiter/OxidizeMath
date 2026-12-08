use eframe::egui::{Color32, ColorImage};
use math_commons::math_kernel::types::flatten_2d_index;

use crate::async_sim::StateSnapshot;
use crate::framework::{ExportCell, ExportTable};

use super::{UnifiedModel, UnifiedSimTool};

type SnapshotMetricsTableHook = fn(&StateSnapshot) -> Option<ExportTable>;
static SNAPSHOT_METRICS_HOOK: std::sync::OnceLock<SnapshotMetricsTableHook> =
    std::sync::OnceLock::new();

/// Registers a domain-specific structured snapshot metrics table builder.
pub fn register_snapshot_metrics_hook(hook: SnapshotMetricsTableHook) {
    let _ = SNAPSHOT_METRICS_HOOK.set(hook);
}

type SnapshotDatasetsHook = fn(&StateSnapshot) -> Option<Vec<(String, Vec<[f64; 2]>)>>;
static SNAPSHOT_DATASETS_HOOK: std::sync::OnceLock<SnapshotDatasetsHook> =
    std::sync::OnceLock::new();

/// Registers a domain-specific structured snapshot 2D dataset builder.
pub fn register_snapshot_datasets_hook(hook: SnapshotDatasetsHook) {
    let _ = SNAPSHOT_DATASETS_HOOK.set(hook);
}

pub(crate) fn snapshot_datasets_via_hook(
    snapshot: &StateSnapshot,
) -> Option<Vec<(String, Vec<[f64; 2]>)>> {
    SNAPSHOT_DATASETS_HOOK.get().and_then(|hook| hook(snapshot))
}

fn build_snapshot_metrics_table(snapshot: &StateSnapshot) -> Option<ExportTable> {
    if let Some(table) = SNAPSHOT_METRICS_HOOK.get().and_then(|hook| hook(snapshot)) {
        return Some(table);
    }

    if snapshot.custom_data.is_empty() {
        return None;
    }
    let headers = (0..snapshot.custom_data.len())
        .map(|i| format!("metric_{i}"))
        .collect();
    let row = snapshot
        .custom_data
        .iter()
        .map(|&v| ExportCell::Float(v))
        .collect();
    Some(ExportTable::new("Snapshot Metrics", headers, vec![row]))
}

fn build_snapshot_raster_table(snapshot: &StateSnapshot) -> Option<ExportTable> {
    if snapshot.width == 0 || snapshot.height == 0 {
        return None;
    }
    let pixels = snapshot.pixels.read().unwrap_or_else(|e| e.into_inner());
    if pixels.len() != snapshot.width * snapshot.height {
        return None;
    }
    Some(ExportTable::from_bounded_grid_2d(
        "Raster Field",
        snapshot.width,
        snapshot.height,
        vec![
            "x".to_string(),
            "y".to_string(),
            "r".to_string(),
            "g".to_string(),
            "b".to_string(),
            "luminance".to_string(),
        ],
        |x, y| {
            let c = pixels
                .get(flatten_2d_index(x, y, snapshot.width))
                .copied()
                .unwrap_or(Color32::BLACK);
            let lum =
                (0.2126 * f64::from(c.r()) + 0.7152 * f64::from(c.g()) + 0.0722 * f64::from(c.b()))
                    / 255.0;
            vec![
                ExportCell::Int(x as i64),
                ExportCell::Int(y as i64),
                ExportCell::Int(i64::from(c.r())),
                ExportCell::Int(i64::from(c.g())),
                ExportCell::Int(i64::from(c.b())),
                ExportCell::Float(lum),
            ]
        },
    ))
}

impl<M: UnifiedModel> UnifiedSimTool<M> {
    fn fallback_model_snapshot(&self) -> StateSnapshot {
        let p = self.params.read().unwrap_or_else(|e| e.into_inner());
        M::new(&p).get_snapshot()
    }

    pub(super) fn build_unified_raster_export(&self) -> Option<ColorImage> {
        let owned_fallback;
        let snapshot = if let Some(ref s) = self.stepped_snapshot {
            s
        } else if let Some(s) = self.controller.latest_snapshot() {
            s
        } else {
            owned_fallback = self.fallback_model_snapshot();
            &owned_fallback
        };
        let guard = snapshot.pixels.read().unwrap_or_else(|e| e.into_inner());
        if guard.is_empty() || snapshot.width == 0 || snapshot.height == 0 {
            return None;
        }
        Some(ColorImage::new(
            [snapshot.width, snapshot.height],
            guard.clone(),
        ))
    }

    pub(super) fn build_unified_export_tables(&self) -> Vec<ExportTable> {
        if !M::is_raster_model() {
            return Vec::new();
        }
        let owned_fallback;
        let snapshot = if let Some(ref s) = self.stepped_snapshot {
            s
        } else if let Some(s) = self.controller.latest_snapshot() {
            s
        } else {
            owned_fallback = self.fallback_model_snapshot();
            &owned_fallback
        };
        let mut tables = Vec::with_capacity(2);
        if let Some(metrics) = build_snapshot_metrics_table(snapshot) {
            tables.push(metrics);
        }
        if let Some(grid) = build_snapshot_raster_table(snapshot) {
            tables.push(grid);
        }
        tables
    }
}
